// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

// One process and one HCCL communicator per expansion mode. The same eight
// ranks participate in every collective. Only the selected star carries data.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr unsigned kWorld = 8;
constexpr unsigned kFirstF = 4;
constexpr size_t kMaxBytes = 256ULL << 20;
constexpr size_t kCheckChunk = 1ULL << 20;
using Counts = std::array<uint64_t, kWorld>;

void Check(int code, const char* operation, int line)
{
    if (code != 0) {
        std::fprintf(stderr, "line %d: %s failed (%d)\n", line, operation, code);
        // Other threads may be blocked inside this collective.
        std::_Exit(EXIT_FAILURE);
    }
}
#define CHECK_CALL(expr) Check(static_cast<int>(expr), #expr, __LINE__)

class Barrier {
    std::mutex mutex_;
    std::condition_variable ready_;
    unsigned count_ = 0;
    unsigned generation_ = 0;

public:
    void Wait()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto current = generation_;
        if (++count_ == kWorld) {
            count_ = 0;
            ++generation_;
            ready_.notify_all();
        } else {
            ready_.wait(lock, [&] { return generation_ != current; });
        }
    }
};

struct Case {
    unsigned mask;
    unsigned reverse;
    uint64_t bytes;
    unsigned repeats;
};

struct Layout {
    Counts send{}, recv{}, src{}, dst{};
    size_t sendBytes = 0;
    size_t recvBytes = 0;

    Layout(unsigned rank, const Case& test)
    {
        for (unsigned f = kFirstF; f < kWorld; ++f) {
            if (!(test.mask & (1U << f))) {
                continue;
            }
            const unsigned from = test.reverse ? f : 0;
            const unsigned to = test.reverse ? 0 : f;
            if (rank == from) {
                src[to] = sendBytes;
                send[to] = test.bytes;
                sendBytes += test.bytes;
            }
            if (rank == to) {
                dst[from] = recvBytes;
                recv[from] = test.bytes;
                recvBytes += test.bytes;
            }
        }
    }
};

struct Sample {
    int64_t startUs;
    int64_t endUs;
    float elapsedMs;
};

int64_t WallUs()
{
    using namespace std::chrono;
    return duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();
}

void PrintLayers(HcclComm comm)
{
    uint32_t* layers = nullptr;
    uint32_t count = 0;
    if (HcclRankGraphGetLayers(comm, &layers, &count) != HCCL_SUCCESS) {
        std::cerr << "RankGraph unavailable\n";
        return;
    }
    for (unsigned i = 0; i < count; ++i) {
        CommTopo topo{};
        const auto rc = HcclRankGraphGetTopoTypeByLayer(comm, layers[i], &topo);
        std::cout << "A0 layers[" << i << "]=" << layers[i] << " CommTopo="
                  << (rc == HCCL_SUCCESS ? std::to_string(static_cast<int>(topo)) : "unknown")
                  << std::endl;
    }
}

struct Run {
    std::vector<Case> cases;
    unsigned warmup;
    unsigned rounds;
    Barrier barrier;
    std::array<Sample, kWorld> samples{};
    std::ofstream output;
};

uint8_t Pattern(unsigned from, unsigned to, unsigned round)
{
    return static_cast<uint8_t>(1 + from * kWorld + to + (round % 3) * kWorld * kWorld);
}

void Verify(uint8_t* recv, const Layout& layout, unsigned rank, unsigned round)
{
    std::vector<uint8_t> chunk(kCheckChunk);
    for (unsigned peer = 0; peer < kWorld; ++peer) {
        const auto expected = Pattern(peer, rank, round);
        for (size_t offset = 0; offset < layout.recv[peer]; offset += chunk.size()) {
            const size_t len = std::min<size_t>(chunk.size(), layout.recv[peer] - offset);
            CHECK_CALL(aclrtMemcpy(chunk.data(), len, recv + layout.dst[peer] + offset, len,
                                   ACL_MEMCPY_DEVICE_TO_HOST));
            const auto bad = std::find_if(chunk.begin(), chunk.begin() + len,
                                          [expected](uint8_t byte) { return byte != expected; });
            if (bad != chunk.begin() + len) {
                std::fprintf(stderr, "Data mismatch %u->%u offset=%zu round=%u\n", peer, rank,
                             offset + static_cast<size_t>(bad - chunk.begin()), round);
                std::_Exit(EXIT_FAILURE);
            }
        }
    }
}

void Measure(Run& run, unsigned rank, HcclComm comm)
{
    CHECK_CALL(aclrtSetDevice(rank));
    aclrtStream stream{};
    aclrtEvent begin{}, end{};
    CHECK_CALL(aclrtCreateStream(&stream));
    CHECK_CALL(aclrtCreateEvent(&begin));
    CHECK_CALL(aclrtCreateEvent(&end));
    // Some ranks have zero counts everywhere. Always pass valid device pointers.
    size_t maxSend = 512, maxRecv = 512;
    for (const Case& test : run.cases) {
        const Layout layout(rank, test);
        maxSend = std::max(maxSend, layout.sendBytes);
        maxRecv = std::max(maxRecv, layout.recvBytes);
    }
    void *input = nullptr, *output = nullptr;
    CHECK_CALL(aclrtMalloc(&input, maxSend, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_CALL(aclrtMalloc(&output, maxRecv, ACL_MEM_MALLOC_HUGE_FIRST));
    auto* send = static_cast<uint8_t*>(input);
    auto* recv = static_cast<uint8_t*>(output);

    for (unsigned index = 0; index < run.cases.size(); ++index) {
        const auto& test = run.cases[index];
        const Layout layout(rank, test);
        const auto issue = [&] {
            CHECK_CALL(HcclAlltoAllV(send, layout.send.data(), layout.src.data(), HCCL_DATA_TYPE_UINT8,
                                    recv, layout.recv.data(), layout.dst.data(), HCCL_DATA_TYPE_UINT8,
                                    comm, stream));
        };
        for (unsigned round = 0; round <= run.rounds; ++round) {
            for (unsigned peer = 0; peer < kWorld; ++peer) {
                if (layout.send[peer]) {
                    CHECK_CALL(aclrtMemset(send + layout.src[peer], layout.send[peer],
                                           Pattern(rank, peer, round), layout.send[peer]));
                }
            }
            CHECK_CALL(aclrtMemset(recv, maxRecv, 0, std::max<size_t>(layout.recvBytes, 1)));
            CHECK_CALL(aclrtSynchronizeDevice());
            run.barrier.Wait();
            const auto start = WallUs();
            CHECK_CALL(aclrtRecordEvent(begin, stream));
            const unsigned count = round == 0 ? run.warmup : test.repeats;
            for (unsigned i = 0; i < count; ++i) {
                issue();
            }
            CHECK_CALL(aclrtRecordEvent(end, stream));
            CHECK_CALL(aclrtSynchronizeStream(stream));
            const auto stop = WallUs();
            float ms = 0;
            CHECK_CALL(aclrtEventElapsedTime(&ms, begin, end));
            run.samples[rank] = {start, stop, ms};
            run.barrier.Wait();
            Verify(recv, layout, rank, round);
            run.barrier.Wait();
            if (rank == 0 && round != 0) {
                for (unsigned r = 0; r < kWorld; ++r) {
                    const auto& s = run.samples[r];
                    run.output << index << ',' << round << ',' << r << ',' << s.startUs << ','
                               << s.endUs << ',' << s.elapsedMs << '\n';
                }
                run.output.flush();
                CHECK_CALL(!run.output);
                float slowest = run.samples[0].elapsedMs;
                unsigned peers = 0;
                for (unsigned f = kFirstF; f < kWorld; ++f) {
                    if (test.mask & (1U << f)) {
                        ++peers;
                        slowest = std::max(slowest, run.samples[f].elapsedMs);
                    }
                }
                std::cout << "case=" << index << " round=" << round << " data=ok payload_GB_s="
                          << (test.bytes * peers * count) / (1e6 * slowest) << std::endl;
            }
        }
    }
    CHECK_CALL(aclrtFree(input));
    CHECK_CALL(aclrtFree(output));
    CHECK_CALL(aclrtDestroyEvent(begin));
    CHECK_CALL(aclrtDestroyEvent(end));
    CHECK_CALL(aclrtDestroyStream(stream));
    run.barrier.Wait();
    CHECK_CALL(HcclCommDestroy(comm));
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        return EXIT_FAILURE;
    }
    Run run;
    std::ifstream plan(argv[1]);
    if (!(plan >> run.warmup >> run.rounds) || !run.warmup || !run.rounds) {
        return EXIT_FAILURE;
    }
    Case test{};
    while (plan >> test.mask >> test.reverse >> test.bytes >> test.repeats) {
        if (!test.mask || (test.mask & ~0xf0U) || test.reverse > 1 || !test.bytes ||
            test.bytes > kMaxBytes || !test.repeats) {
            return EXIT_FAILURE;
        }
        run.cases.push_back(test);
    }
    if (!plan.eof() || run.cases.empty()) {
        return EXIT_FAILURE;
    }
    run.output.open(argv[2]);
    run.output << "case,round,rank,start_us,end_us,ms\n";
    CHECK_CALL(!run.output);
    CHECK_CALL(aclInit(nullptr));
    int32_t devices[kWorld]{};
    HcclComm comms[kWorld]{};
    for (unsigned rank = 0; rank < kWorld; ++rank) {
        devices[rank] = rank;
        CHECK_CALL(aclrtSetDevice(rank));
    }
    CHECK_CALL(HcclCommInitAll(kWorld, devices, comms));
    CHECK_CALL(aclrtSetDevice(0));
    PrintLayers(comms[0]);
    std::vector<std::thread> workers;
    for (unsigned rank = 0; rank < kWorld; ++rank) {
        workers.emplace_back(Measure, std::ref(run), rank, comms[rank]);
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (auto device : devices) {
        CHECK_CALL(aclrtResetDevice(device));
    }
    CHECK_CALL(aclFinalize());
}
