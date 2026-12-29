// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Opt-in, process-local tracing for DG benchmark workers. No device calls are added.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>
#include <dlfcn.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

namespace {
std::atomic<bool> active{false};
std::mutex guard;
FILE* output = nullptr;
// Keep the actual IPC keys inside this worker. Give repeated calls the same local ID.
std::unordered_map<std::string, size_t> keys;

using Clock = std::chrono::steady_clock;
long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

const char* library(const void* address) {
    Dl_info info{};
    return dladdr(address, &info) && info.dli_fname ? info.dli_fname : "";
}

template<class T>
T resolve(const char* name, const void* caller) {
    auto real = dlsym(RTLD_NEXT, name);
    // Python extensions may keep their dependencies RTLD_LOCAL. Only search
    // the caller's already-loaded dependency tree, never load another runtime.
    if (!real) {
        if (auto handle = dlopen(library(caller), RTLD_LAZY | RTLD_NOLOAD)) {
            real = dlsym(handle, name);
            dlclose(handle);
        }
    }
    if (!real || std::strcmp(library(real), library(reinterpret_cast<void*>(&now))) == 0) {
        std::fprintf(stderr, "DG IPC trace could not resolve %s from %s\n", name, library(caller));
        std::fflush(stderr);
        std::_Exit(EXIT_FAILURE);
    }
    return reinterpret_cast<T>(real);
}

struct Call {
    const char* api;
    const void* caller;
    const void* provider;
    long long start = active.load() ? now() : 0;

    void record(int rc, const char* key = nullptr, int type = -1, uint64_t arg = 0,
                const void* address = nullptr, ChannelHandle channel = 0,
                int peer = -1, int mode = -1, uint64_t bytes = 0) const {
        if (!start) return;
        const int saved = errno;
        const auto end = now();
        const auto tid = std::hash<std::thread::id>{}(std::this_thread::get_id());
        const char* source = library(caller);
        const char* target = library(provider);
        {
            std::lock_guard<std::mutex> lock(guard);
            if (output) {
                const size_t id = key ? keys.try_emplace(key, keys.size() + 1).first->second : 0;
                std::fprintf(output, "%lld\t%lld\t%zu\t%s\t%zu\t%d\t%llu\t%d\t0x%llx\t%llu\t%d\t%d\t%llu\t%s\t%s\n",
                             start, end, tid, api, id, type, static_cast<unsigned long long>(arg), rc,
                             static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(address)),
                             static_cast<unsigned long long>(channel), peer, mode,
                             static_cast<unsigned long long>(bytes), source, target);
                std::fflush(output);
            }
        }
        errno = saved;
    }
};
} // namespace

extern "C" int afd_dg_ipc_access_link() {
    return static_cast<int>(ACL_RT_IPC_MEM_ATTR_ACCESS_LINK);
}

extern "C" int afd_dg_ipc_begin(const char* file) {
    std::lock_guard<std::mutex> lock(guard);
    if (output) return -1;
    output = std::fopen(file, "wx");
    if (!output) return -1;
    std::fprintf(output, "start_ns\tend_ns\tthread\tapi\tkey_id\ttype\targ\trc\taddress\tchannel\tpeer\tmode\tbytes\tcaller\tprovider\n");
    std::fflush(output);
    active.store(true);
    return 0;
}

extern "C" void afd_dg_ipc_end() {
    active.store(false);
    std::lock_guard<std::mutex> lock(guard);
    if (output) std::fclose(output);
    output = nullptr;
    keys.clear();
}

#define DG_CALL(api) \
    const auto caller = __builtin_return_address(0); \
    static const auto real = resolve<decltype(&api)>(#api, caller); \
    const Call call{#api, caller, reinterpret_cast<const void*>(real)}

extern "C" aclError aclrtIpcMemSetAttr(const char* key, aclrtIpcMemAttrType type, uint64_t attr) {
    DG_CALL(aclrtIpcMemSetAttr);
    const auto rc = real(key, type, attr);
    call.record(rc, key, static_cast<int>(type), attr);
    return rc;
}

extern "C" aclError aclrtIpcMemImportByKey(void** ptr, const char* key, uint64_t flags) {
    DG_CALL(aclrtIpcMemImportByKey);
    const auto rc = real(ptr, key, flags);
    call.record(rc, key, -1, flags, rc == ACL_SUCCESS && ptr ? *ptr : nullptr);
    return rc;
}

extern "C" HcclResult HcclChannelAcquire(HcclComm comm, CommEngine engine, const HcclChannelDesc* desc,
                                          uint32_t count, ChannelHandle* channels) {
    DG_CALL(HcclChannelAcquire);
    const auto rc = real(comm, engine, desc, count, channels);
    if (call.start && desc && engine == COMM_ENGINE_AIV) {
        for (uint32_t i = 0; i < count; ++i) {
            if (desc[i].channelProtocol == COMM_PROTOCOL_UB_MEM)
                call.record(rc, nullptr, -1, i, nullptr, rc == HCCL_SUCCESS && channels ? channels[i] : 0,
                            desc[i].remoteRank, desc[i].ubMemAttr.pathMode);
        }
    }
    return rc;
}

extern "C" HcclResult HcclChannelGetRemoteMems(HcclComm comm, ChannelHandle channel, uint32_t* count,
                                                CommMem** mem, char*** tags) {
    DG_CALL(HcclChannelGetRemoteMems);
    const auto rc = real(comm, channel, count, mem, tags);
    if (call.start && rc == HCCL_SUCCESS && count && mem && *mem && tags && *tags) {
        constexpr char prefix[] = "deep_gemm_mega_moe_";
        for (uint32_t i = 0; i < *count; ++i) {
            if ((*tags)[i] && std::strncmp((*tags)[i], prefix, sizeof(prefix) - 1) == 0)
                call.record(rc, nullptr, -1, i, (*mem)[i].addr, channel, -1, -1, (*mem)[i].size);
        }
    } else if (rc != HCCL_SUCCESS) {
        call.record(rc, nullptr, -1, 0, nullptr, channel);
    }
    return rc;
}
#undef DG_CALL
