#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/driver.hpp>
#include "urma.hpp"

#define DG_HCCL_CHECK(cmd) \
do { \
    const auto result = (cmd); \
    DJ_HOST_ASSERT(result == HCCL_SUCCESS, "{} failed: {} ({})", \
                   #cmd, static_cast<int>(result), HcclGetErrorString(result)); \
} while (0)

namespace deep_gemm {

// Leases one process-lifetime HCCL-registered segment and resolves every peer's UBMEM VA
class HCCLSymmetricBuffer {
public:
    void* buffer = nullptr;
    std::vector<uint64_t> peer_ptrs;
    std::unique_ptr<UrmaChannels> urma;
    std::unique_ptr<UrmaChannels> urma_p1;
    // Each direct edge has its own local EID and remote registration.
    std::vector<std::unique_ptr<UrmaChannels>> mesh_reads;
    void* dispatch_routes = nullptr;

private:
    std::string group_name;
    HcclComm comm = nullptr;
    std::array<HcclMemHandle, 3> memory_handles{};
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint64_t num_bytes;
    bool leased = false;
    std::vector<uint64_t> direct_ptrs, switched_ptrs;
    std::vector<std::string> mapped_eids;
    std::string memory_tag;

    struct Pool {
        std::mutex mutex;
        std::vector<HCCLSymmetricBuffer*> buffers;
    };

public:
    void init_urma(uint32_t num_jetties, const UrmaChannels::ExchangePorts& exchange_ports,
                   const std::vector<std::string>& plane_eids = {}, bool secondary = false) {
        auto& bank = secondary ? urma_p1 : urma;
        if (bank != nullptr)
            return;
        DJ_HOST_ASSERT(!secondary || (urma && !plane_eids.empty()));
        const auto links = plane_eids.empty() ? std::vector<CommLink>{} : switched_links(plane_eids);
        bank = std::make_unique<UrmaChannels>(comm, buffer, num_bytes, rank_idx, num_ranks, num_jetties,
                                               secondary ? memory_tag + "_p1" : memory_tag, exchange_ports, links);
    }

    void init_mesh_reads(uint32_t attention, uint32_t readers,
                         const std::function<std::vector<uint16_t>(uint32_t, uint16_t)>& exchange) {
        DJ_HOST_ASSERT(mesh_reads.empty() && attention * 2 == num_ranks && readers > 0);
        uint32_t* layers = nullptr;
        uint32_t count = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
        DJ_HOST_ASSERT(count >= 2);
        std::vector<uint64_t> routes(attention);
        const uint32_t local = rank_idx < attention ? 0 : 1;
        // A_i pairs with F_(i+r) in round r. All ranks enter one port
        // exchange per round, including when using the union TCPStore.
        for (uint32_t r = 0; r < attention; ++r) {
            const uint32_t a = local ? (rank_idx - r) % attention : rank_idx;
            const uint32_t f = attention + (a + r) % attention;
            const uint32_t peer = local ? a : f;
            CommLink* links = nullptr;
            uint32_t n = 0, found = 0;
            DG_HCCL_CHECK(HcclRankGraphGetLinks(comm, layers[0], rank_idx, peer, &links, &n));
            std::vector<CommLink> pair(2);
            for (uint32_t j = 0; j < n; ++j) {
                if (links[j].linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP && links[j].linkAttr.hop == 1) {
                    pair[1 - local] = links[j];
                    ++found;
                }
            }
            DJ_HOST_ASSERT(found == 1, "Expected a unique direct CTP to rank {}, got {}", peer, found);
            auto ports = [&](uint16_t port) {
                const auto all = exchange(r, port);
                DJ_HOST_ASSERT(all.size() == num_ranks);
                return std::vector<uint16_t>{all[a], all[f]};
            };
            const auto tag = memory_tag + "_mesh_" + std::to_string(a) + "_" + std::to_string(f);
            mesh_reads.push_back(std::make_unique<UrmaChannels>(
                comm, buffer, num_bytes, local, 2, readers, tag, ports, pair));
            if (local)
                routes[a] = reinterpret_cast<uint64_t>(mesh_reads.back()->device_channels);
        }
        if (local)
            upload_routes(routes);
    }

    void init_mte_reads(uint32_t attention, bool direct, const std::vector<std::string>& switched) {
        DJ_HOST_ASSERT(attention * 2 == num_ranks && (direct || !switched.empty()));
        if (direct && direct_ptrs.empty())
            direct_ptrs = map_peers(1);
        if (!switched.empty() && switched_ptrs.empty()) {
            switched_ptrs = map_peers(2, switched);
            mapped_eids = switched;
        }
        DJ_HOST_ASSERT(switched.empty() || switched == mapped_eids);
        // Require two independently addressable mappings for a split. A
        // collapsed IPC mapping cannot express a per-core path preference.
        std::vector<uint64_t> routes(2 * attention);
        for (uint32_t i = 0; i < attention; ++i) {
            const uint32_t peer = rank_idx < attention ? attention + i : i;
            if (direct)
                routes[i] = direct_ptrs[peer];
            if (!switched.empty())
                routes[attention + i] = switched_ptrs[peer];
            DJ_HOST_ASSERT(!direct || switched.empty() || routes[i] != routes[attention + i],
                           "Mesh and P2 share one IPC address for peer {}. Cannot split MTE reads", peer);
        }
        if (rank_idx >= attention)
            upload_routes(routes);
    }

    static std::shared_ptr<HCCLSymmetricBuffer> acquire(
        const std::string& group_name,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0);
        DJ_HOST_ASSERT(num_ranks > 0 and rank_idx < num_ranks);

        HcclComm comm = nullptr;
        DG_HCCL_CHECK(HcclCommGetHandleWithName(group_name.c_str(), &comm));
        auto& pool = get_pool();
        std::lock_guard lock(pool.mutex);
        HCCLSymmetricBuffer* selected = nullptr;
        for (auto candidate : pool.buffers) {
            if (candidate->leased or candidate->group_name != group_name or candidate->comm != comm or
                candidate->rank_idx != rank_idx or candidate->num_ranks != num_ranks or
                candidate->num_bytes < num_bytes)
                continue;
            if (selected == nullptr or candidate->num_bytes < selected->num_bytes)
                selected = candidate;
        }
        if (selected == nullptr) {
            selected = new HCCLSymmetricBuffer(group_name, comm, rank_idx, num_ranks, num_bytes);
            pool.buffers.push_back(selected);
        } else {
            DJ_ACL_CHECK(aclrtMemset(selected->buffer, num_bytes, 0, num_bytes));
        }
        selected->leased = true;
        return std::shared_ptr<HCCLSymmetricBuffer>(selected, [](HCCLSymmetricBuffer* symmetric_buffer) {
            auto& pool = HCCLSymmetricBuffer::get_pool();
            std::lock_guard lock(pool.mutex);
            DJ_HOST_ASSERT(symmetric_buffer->leased);
            // Release URMA queues with the lease; keep HCCL registrations and peer mappings
            if (symmetric_buffer->dispatch_routes)
                aclrtFree(symmetric_buffer->dispatch_routes);
            symmetric_buffer->dispatch_routes = nullptr;
            symmetric_buffer->mesh_reads.clear();
            symmetric_buffer->urma_p1.reset();
            symmetric_buffer->urma.reset();
            symmetric_buffer->leased = false;
        });
    }

    HCCLSymmetricBuffer(const HCCLSymmetricBuffer&) = delete;
    HCCLSymmetricBuffer& operator=(const HCCLSymmetricBuffer&) = delete;

private:
    HCCLSymmetricBuffer(
        const std::string& group_name,
        HcclComm comm,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint64_t num_bytes):
        group_name(group_name),
        comm(comm),
        rank_idx(rank_idx),
        num_ranks(num_ranks),
        num_bytes(num_bytes) {
        DJ_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

        // NOTES: Ranks must match process-wide registration order, including subgroup allocations
        static std::atomic<uint32_t> next_tag_idx = 0;
        memory_tag = "deep_gemm_mega_moe_" + std::to_string(next_tag_idx.fetch_add(1));

        peer_ptrs = map_peers(0);
    }

    void upload_routes(const std::vector<uint64_t>& routes) {
        DJ_HOST_ASSERT(!dispatch_routes);
        const size_t size = routes.size() * sizeof(uint64_t);
        DJ_ACL_CHECK(aclrtMalloc(&dispatch_routes, size, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemcpy(dispatch_routes, size, routes.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Mode 0 keeps the original mapping for control and MTE Combine.
    // Modes 1 and 2 open read-only aliases of the same input slots.
    std::vector<uint64_t> map_peers(uint32_t mode, const std::vector<std::string>& eids = {}) {
        // HCCL can cache channels by memory handle without pathMode in
        // the key. Give each IPC policy a distinct tag on the same GM.
        const auto tag = memory_tag + (mode == 0 ? "" : mode == 1 ? "_direct" : "_switched");
        auto& memory_handle = memory_handles.at(mode);
        if (!memory_handle) {
            CommMem memory{};
            memory.type = COMM_MEM_TYPE_DEVICE;
            memory.addr = buffer;
            memory.size = num_bytes;
            DG_HCCL_CHECK(HcclCommMemReg(comm, tag.c_str(), &memory, &memory_handle));
        }
        std::vector<uint64_t> addresses(num_ranks);
        addresses[rank_idx] = reinterpret_cast<uint64_t>(buffer);
        if (num_ranks == 1)
            return addresses;
        const bool mesh = mode == 1;
        const auto switched = mode == 2 ? switched_links(eids, COMM_PROTOCOL_UB_MEM) : std::vector<CommLink>{};

        uint32_t* layers = nullptr;
        uint32_t num_layers = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
        DJ_HOST_ASSERT(num_layers > 1, "UBMEM requires network layer 1; got {} layers", num_layers);
        const uint32_t layer = layers[mesh ? 0 : 1];

        std::vector<HcclChannelDesc> descriptors;
        descriptors.reserve(num_ranks - 1);
        for (uint32_t peer_rank_idx = 0; peer_rank_idx < num_ranks; ++peer_rank_idx) {
            if (peer_rank_idx == rank_idx)
                continue;
            descriptors.push_back(make_peer_descriptor(
                comm, layer, rank_idx, peer_rank_idx, &memory_handle, mesh,
                switched.empty() ? nullptr : &switched[peer_rank_idx]));
        }

        std::vector<ChannelHandle> channels(descriptors.size(), 0);
        DG_HCCL_CHECK(HcclChannelAcquire(
            comm,
            CommEngine::COMM_ENGINE_AIV,
            descriptors.data(),
            static_cast<uint32_t>(descriptors.size()),
            channels.data()));

        for (uint32_t idx = 0; idx < descriptors.size(); ++idx) {
            uint32_t num_remote_memories = 0;
            CommMem* remote_memories = nullptr;
            char** memory_tags = nullptr;
            DG_HCCL_CHECK(HcclChannelGetRemoteMems(
                comm,
                channels[idx],
                &num_remote_memories,
                &remote_memories,
                &memory_tags));
            DJ_HOST_ASSERT(num_remote_memories > 0 and remote_memories != nullptr and memory_tags != nullptr);
            bool found = false;
            for (uint32_t memory_idx = 0; memory_idx < num_remote_memories; ++memory_idx) {
                if (memory_tags[memory_idx] == nullptr or tag != memory_tags[memory_idx])
                    continue;
                DJ_HOST_ASSERT(remote_memories[memory_idx].size == num_bytes);
                addresses[descriptors[idx].remoteRank] =
                    reinterpret_cast<uint64_t>(remote_memories[memory_idx].addr);
                found = true;
                break;
            }
            DJ_HOST_ASSERT(found);
        }
        return addresses;
    }

    // HcclCommMemReg has no matching HCCL unregister API. Keep registered allocations alive
    // for the process lifetime and reuse them; freeing one leaves stale remote mappings
    static Pool& get_pool() {
        static auto* pool = new Pool;
        return *pool;
    }

    // Match both endpoints to the same rootinfo plane. The candidate order
    // can differ across hosts and rank pairs. Never fall back to another plane.
    std::vector<CommLink> switched_links(const std::vector<std::string>& eids,
                                         CommProtocol protocol = COMM_PROTOCOL_UBC_CTP) const {
        uint32_t* layers = nullptr;
        uint32_t count = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
        DJ_HOST_ASSERT(count > 1);
        const auto matches = [&](const EndpointDesc& ep) {
            const auto& addr = ep.commAddr;
            if (addr.type != COMM_ADDR_TYPE_EID && addr.type != COMM_ADDR_TYPE_IP_V6)
                return false;
            const std::string eid(reinterpret_cast<const char*>(addr.eid), 16);
            return std::find(eids.begin(), eids.end(), eid) != eids.end();
        };
        std::vector<CommLink> selected(num_ranks);
        for (uint32_t peer = 0; peer < num_ranks; ++peer) {
            if (peer == rank_idx)
                continue;
            CommLink* links = nullptr;
            uint32_t n = 0, found = 0;
            DG_HCCL_CHECK(HcclRankGraphGetLinks(comm, layers[1], rank_idx, peer, &links, &n));
            for (uint32_t i = 0; i < n; ++i) {
                const auto& link = links[i];
                if (link.linkAttr.linkProtocol == protocol && link.linkAttr.hop > 1 &&
                        matches(link.srcEndpointDesc) && matches(link.dstEndpointDesc)) {
                    selected[peer] = link;
                    ++found;
                }
            }
            DJ_HOST_ASSERT(found == 1, "Expected a unique switched link to rank {}, got {}", peer, found);
        }
        return selected;
    }

    static HcclChannelDesc make_peer_descriptor(
        HcclComm comm,
        uint32_t layer,
        uint32_t rank_idx,
        uint32_t peer_rank_idx,
        HcclMemHandle* memory_handle, bool mesh, const CommLink* switched = nullptr) {
        CommLink* links = nullptr;
        uint32_t num_links = 0;
        const CommLink* selected = switched;
        if (!selected) {
            DG_HCCL_CHECK(HcclRankGraphGetLinks(
                comm, layer, rank_idx, peer_rank_idx, &links, &num_links));
            for (uint32_t i = 0; i < num_links; ++i) {
                const auto& attr = links[i].linkAttr;
                if (attr.linkProtocol == COMM_PROTOCOL_UB_MEM && (!mesh || attr.hop == 1)) {
                    selected = &links[i];
                    break;
                }
            }
        }
        DJ_HOST_ASSERT(selected, "No UBMEM link from rank {} to peer {} on layer {}", rank_idx, peer_rank_idx, layer);
        HcclChannelDesc descriptor;
        DG_HCCL_CHECK(HcclChannelDescInit(&descriptor, 1));
        descriptor.remoteRank = peer_rank_idx;
        descriptor.channelProtocol = COMM_PROTOCOL_UB_MEM;
        descriptor.localEndpoint = selected->srcEndpointDesc;
        descriptor.remoteEndpoint = selected->dstEndpointDesc;
        if (mesh || switched)
            descriptor.ubMemAttr.pathMode = mesh ? 1 : 2;
        descriptor.notifyNum = 3;
        descriptor.memHandles = memory_handle;
        descriptor.memHandleNum = 1;
        return descriptor;
    }
};

} // namespace deep_gemm
