// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// CCU bootstrap adapted from lqy16/afd-plugin 41e950e4, deep_gemm/aicpu/ccu.cpp.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hcomm/hcomm_res.h>
#include <hccl/hccl_res.h>
#include <ccu/ccu_primitives.hpp>
#include <ccu/ccu_launch.h>
#include <ccu/ccu_res.h>
#include <hccl/hccl_ccu_res.h>
#include <cstdio>
#include <cstring>
#include <memory>

namespace {
constexpr unsigned world = 8;
constexpr unsigned lanes = 32;
constexpr unsigned words = 8;

#define CHECK(expr) do { int rc = (expr); if (rc) { \
    std::fprintf(stderr, "DG CCU %s rc=%d\n", #expr, rc); return rc; } } while (0)
#define EMIT(expr) do { auto rc = (expr); if (rc != CCU_SUCCESS) return rc; } while (0)

// One mission per F. Each iteration transfers the same 32 routes as one
// sweep across the DG AIV1s. Each event represents 16 separate requests.
template <bool dispatch>
CcuResult transfer(CcuKernelArg arg) {
    namespace ccu = hcomm::ccu;
    constexpr unsigned groups = dispatch ? 4 : 2;
    const auto channel = *static_cast<const ChannelHandle*>(arg);
    ccu::Variable cursor, left, local_key, remote_key, data_bytes, sf_bytes, delta, pair_bytes;
    ccu::Array<ccu::Variable> pairs(32);
    ccu::LocalAddr local;
    ccu::RemoteAddr remote;
    ccu::Event done[groups];
    EMIT(ccu::LoadArg(cursor, 0));
    EMIT(ccu::LoadArg(left, 1));
    EMIT(ccu::LoadArg(local_key, 2));
    EMIT(ccu::LoadArg(remote_key, 3));
    EMIT(ccu::LoadArg(data_bytes, 4));
    EMIT(ccu::LoadArg(sf_bytes, 5));
    // A5 CCU V1 supports variable-variable add only; pass all-ones as -1.
    EMIT(ccu::LoadArg(delta, 6));
    EMIT(ccu::LoadArg(pair_bytes, 7));
    local.token = local_key;
    remote.token = remote_key;
    CCU_WHILE(left != 0) {
        for (unsigned g = 0; g < groups; ++g) {
            // Pairs are in local, remote order, including the separate SF read.
            EMIT(ccu::Load(cursor, pairs, 32));
            cursor += pair_bytes;
            for (unsigned i = 0; i < 16; ++i) {
                local.addr = pairs[2 * i];
                remote.addr = pairs[2 * i + 1];
                const uint16_t mask = 1u << i;
                if constexpr (dispatch) {
                    EMIT(ccu::Read(channel, local, remote, i % 2 ? sf_bytes : data_bytes, done[g], mask));
                } else {
                    EMIT(ccu::Write(channel, remote, local, data_bytes, done[g], mask));
                }
            }
        }
        for (auto& event : done)
            EMIT(ccu::EventWait(event, 0xffff));
        left += delta;
    }
    return CCU_SUCCESS;
}

struct Service {
    HcclComm comm{};
    ThreadHandle thread{};
    ChannelHandle channels[4]{};
    CcuKernelHandle read{}, write{};
    uint64_t base{}, bytes{}, key{}, remote_key{};
    unsigned rank{}, layer{}, order[4]{};
    EndpointDesc source[4]{}, target[4]{};
    ~Service() { if (comm) HcclCommDestroy(comm); }
};

struct DeviceTemp {
    void* ptr = nullptr;
    ~DeviceTemp() { if (ptr) aclrtFree(ptr); }
};

template <class T>
int gather(HcclComm comm, aclrtStream stream, T& local, T (&all)[world]) {
    DeviceTemp tmp;
    constexpr size_t stride = (sizeof(T) + 255) & ~size_t(255);
    CHECK(aclrtMalloc(&tmp.ptr, (world + 1) * stride, ACL_MEM_MALLOC_NORMAL_ONLY));
    auto dst = static_cast<unsigned char*>(tmp.ptr) + stride;
    CHECK(aclrtMemcpy(tmp.ptr, sizeof(T), &local, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(HcclAllGather(tmp.ptr, dst, sizeof(T), HCCL_DATA_TYPE_UINT8, comm, stream));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(all, sizeof(all), dst, sizeof(all), ACL_MEMCPY_DEVICE_TO_HOST));
    return 0;
}

int connect_peer(Service& svc, uint32_t layer, unsigned x) {
    const unsigned other = svc.rank ^ x;
    CommLink* links = nullptr;
    uint32_t count = 0;
    CHECK(HcclRankGraphGetLinks(svc.comm, layer, svc.rank, other, &links, &count));
    unsigned j = 0;
    while (j < count && links[j].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP)
        ++j;
    if (j == count) {
        std::fprintf(stderr, "No CCU UBC_CTP link %u -> %u on layer %u\n", svc.rank, other, layer);
        return -4;
    }
    HcclChannelDesc desc{};
    CHECK(HcclChannelDescInit(&desc, 1));
    desc.remoteRank = other;
    desc.notifyNum = 8;
    desc.channelProtocol = COMM_PROTOCOL_UBC_CTP;
    desc.localEndpoint = links[j].srcEndpointDesc;
    desc.remoteEndpoint = links[j].dstEndpointDesc;
    svc.layer = layer;
    svc.order[x - 4] = j;
    svc.source[x - 4] = desc.localEndpoint;
    svc.target[x - 4] = desc.remoteEndpoint;
    CHECK(HcclChannelAcquire(svc.comm, COMM_ENGINE_CCU, &desc, 1, &svc.channels[x - 4]));
    return 0;
}
} // namespace

extern "C" int DgCommOpen(Service** out, const char* name, unsigned rank, aclrtStream stream,
                          uint64_t base, uint64_t bytes, uint64_t* a0, unsigned layer_idx) {
    if (!out || !name || rank >= world || !stream || !base || !bytes || !a0)
        return -1;
    auto svc = std::make_unique<Service>();
    svc->rank = rank;
    svc->base = base;
    svc->bytes = bytes;
    HcclComm bootstrap{};
    CHECK(HcclCommGetHandleWithName(name, &bootstrap));
    HcclRootInfo root{}, roots[world]{};
    if (!rank)
        CHECK(HcclGetRootInfo(&root));
    CHECK(gather(bootstrap, stream, root, roots));
    HcclCommConfig config{};
    HcclCommConfigInit(&config);
    config.hcclOpExpansionMode = 6; // HcclAccelerator CCU_SCHED
    config.hcclBufferSize = 48;
    CHECK(HcclCommInitRootInfoConfig(world, &roots[0], rank, &config, &svc->comm));
    CcuInsHandle instance{};
    uint32_t instances = 0;
    CHECK(HcclCommQueryCcuIns(svc->comm, &instance, &instances));
    if (instances != 1)
        return -5;
    CHECK(HcommCcuGetMemToken(base, bytes, &svc->key));
    uint64_t local[] = {base, svc->key}, remote[world][2]{};
    CHECK(gather(bootstrap, stream, local, remote));
    *a0 = remote[0][0];
    svc->remote_key = remote[0][1];
    uint32_t* layers = nullptr;
    uint32_t count = 0;
    CHECK(HcclRankGraphGetLayers(svc->comm, &layers, &count));
    if (layer_idx >= count)
        return -6;
    CHECK(HcclThreadAcquireWithStream(svc->comm, COMM_ENGINE_CCU, stream, 0, &svc->thread));
    // Symmetric acquisition order. For F rank r the link to A0 is x == r.
    for (unsigned x = 4; x < world; ++x)
        CHECK(connect_peer(*svc, layers[layer_idx], x));
    if (rank >= 4) {
        const void* args[] = {&svc->channels[rank - 4]};
        CHECK(HcommCcuKernelRegisterStart(instance));
        CHECK(HcommCcuKernelRegister(instance, 0, "DgReadRows",
              reinterpret_cast<void*>(transfer<true>), args, 1, &svc->read));
        CHECK(HcommCcuKernelRegister(instance, 0, "DgWriteRows",
              reinterpret_cast<void*>(transfer<false>), args, 1, &svc->write));
        CHECK(HcommCcuKernelRegisterEnd(instance));
        std::printf("CCU F%u -> A0 layer=%u UBC_CTP, 32 rows per group\n", rank, layers[layer_idx]);
    }
    *out = svc.release();
    return 0;
}

extern "C" int DgCommIssue(Service* svc, int dispatch, uint64_t table, uint32_t rows, uint32_t repeats) {
    const uint64_t size = uint64_t{rows} * (dispatch ? 4 : 2) * sizeof(uint64_t);
    if (!svc || svc->rank < 4 || !rows || rows % lanes || !repeats ||
        size > svc->bytes || table > svc->bytes - size)
        return -1;
    uint64_t packet[words] = {svc->base + table, rows / lanes, svc->key, svc->remote_key,
                              dispatch ? 5120u : 10240u, 160, ~uint64_t{0}, 32u * sizeof(uint64_t)};
    for (unsigned i = 0; i < repeats; ++i)
        CHECK(HcommCcuKernelLaunch(svc->thread, dispatch ? svc->read : svc->write, packet, words));
    return 0;
}

extern "C" void DgCommClose(Service* svc) { delete svc; }

// The CCU worker owns a separate communicator. Read its actual descriptors.
extern "C" int DgCommRoute(Service* svc, unsigned x, unsigned* layer, unsigned* order,
                           unsigned char* src, unsigned char* dst) {
    if (!svc || x < 4 || x >= world || !layer || !order || !src || !dst)
        return -1;
    *layer = svc->layer;
    *order = svc->order[x - 4];
    const auto& a = svc->source[x - 4].commAddr;
    const auto& b = svc->target[x - 4].commAddr;
    const auto is_eid = [](CommAddrType type) {
        return type == COMM_ADDR_TYPE_EID || type == COMM_ADDR_TYPE_IP_V6;
    };
    if (!is_eid(a.type) || !is_eid(b.type))
        return -2;
    std::memcpy(src, a.eid, COMM_ADDR_EID_LEN);
    std::memcpy(dst, b.eid, COMM_ADDR_EID_LEN);
    return 0;
}
