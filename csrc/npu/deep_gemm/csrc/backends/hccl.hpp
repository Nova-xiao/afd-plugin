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
    std::vector<std::unique_ptr<UrmaChannels>> mesh_channels;
    void* dispatch_routes = nullptr;
    void* combine_routes = nullptr;

private:
    std::string group_name;
    HcclComm comm = nullptr;
    HcclMemHandle memory_handle{};
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint64_t num_bytes;
    bool leased = false;
    uint32_t paired_attention;
    std::vector<uint64_t> alternate;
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

    void init_mesh_channels(uint32_t attention, uint32_t readers, uint32_t writers,
                         const std::function<std::vector<uint16_t>(uint32_t, uint16_t)>& exchange) {
        DJ_HOST_ASSERT(mesh_channels.empty() && attention * 2 == num_ranks && readers + writers > 0);
        uint32_t* layers = nullptr;
        uint32_t count = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
        DJ_HOST_ASSERT(count >= 2);
        std::vector<uint64_t> routes(attention), writes(attention);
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
            mesh_channels.push_back(std::make_unique<UrmaChannels>(
                comm, buffer, num_bytes, local, 2, readers + writers, tag, ports, pair));
            if (local) {
                // Each two-rank table contains only this A-F pair. Keep separate SQ/CQs
                // for READ and WRITE, including when both use the same AIV1.
                routes[a] = reinterpret_cast<uint64_t>(mesh_channels.back()->device_channels);
                writes[a] = routes[a] + readers * sizeof(uint64_t);
            }
        }
        if (local && readers)
            upload_routes(routes, dispatch_routes);
        if (local && writers)
            upload_routes(writes, combine_routes);
    }

    // The pooled registration owns both aliases. Each F lease gets its own
    // device table, including the explicit zero and all-primary controls.
    void init_mte_reads() {
        DJ_HOST_ASSERT(paired_attention);
        if (rank_idx < paired_attention)
            return;
        std::vector<uint64_t> routes(peer_ptrs.begin(), peer_ptrs.begin() + paired_attention);
        routes.insert(routes.end(), alternate.begin(), alternate.begin() + paired_attention);
        upload_routes(routes, dispatch_routes);
    }

    static std::shared_ptr<HCCLSymmetricBuffer> acquire(
        const std::string& group_name,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint64_t num_bytes, uint32_t paired_attention = 0) {
        DJ_HOST_ASSERT(num_bytes > 0);
        DJ_HOST_ASSERT(num_ranks > 0 and rank_idx < num_ranks);

        HcclComm comm = nullptr;
        DG_HCCL_CHECK(HcclCommGetHandleWithName(group_name.c_str(), &comm));
        auto& pool = get_pool();
        std::lock_guard lock(pool.mutex);
        HCCLSymmetricBuffer* selected = nullptr;
        for (auto candidate : pool.buffers) {
            if (candidate->group_name != group_name || candidate->comm != comm)
                continue;
            DJ_HOST_ASSERT(candidate->paired_attention == paired_attention,
                           "Use a fresh communicator to change the UB_MEM registration policy");
            if (candidate->leased or
                candidate->rank_idx != rank_idx or candidate->num_ranks != num_ranks or
                candidate->num_bytes < num_bytes)
                continue;
            if (selected == nullptr or candidate->num_bytes < selected->num_bytes)
                selected = candidate;
        }
        if (selected == nullptr) {
            selected = new HCCLSymmetricBuffer(group_name, comm, rank_idx, num_ranks, num_bytes, paired_attention);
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
            if (symmetric_buffer->combine_routes)
                aclrtFree(symmetric_buffer->combine_routes);
            symmetric_buffer->combine_routes = nullptr;
            symmetric_buffer->mesh_channels.clear();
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
        uint64_t num_bytes, uint32_t paired_attention):
        group_name(group_name),
        comm(comm),
        rank_idx(rank_idx),
        num_ranks(num_ranks),
        num_bytes(num_bytes), paired_attention(paired_attention) {
        if (paired_attention) {
            DJ_HOST_ASSERT(num_ranks == 8 && paired_attention == 4);
            alternate.resize(num_ranks);
        }
        DJ_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

        // NOTES: Ranks must match process-wide registration order, including subgroup allocations
        static std::atomic<uint32_t> next_tag_idx = 0;
        memory_tag = "deep_gemm_mega_moe_" + std::to_string(next_tag_idx.fetch_add(1));

        peer_ptrs = map_peers();
    }

    static void upload_routes(const std::vector<uint64_t>& routes, void*& table) {
        DJ_HOST_ASSERT(!table);
        const size_t size = routes.size() * sizeof(uint64_t);
        DJ_ACL_CHECK(aclrtMalloc(&table, size, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemcpy(table, size, routes.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // Control always uses the primary mapping. Paired MTE data can use either alias.
    std::vector<uint64_t> map_peers() {
        CommMem memory{};
        memory.type = COMM_MEM_TYPE_DEVICE;
        memory.addr = buffer;
        memory.size = num_bytes;
        DG_HCCL_CHECK(HcclCommMemReg(comm, memory_tag.c_str(), &memory, &memory_handle));
        std::vector<uint64_t> addresses(num_ranks);
        addresses[rank_idx] = reinterpret_cast<uint64_t>(buffer);
        if (num_ranks == 1)
            return addresses;

        uint32_t* layers = nullptr;
        uint32_t num_layers = 0;
        DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
        DJ_HOST_ASSERT(num_layers > 1, "UBMEM requires network layer 1; got {} layers", num_layers);
        const uint32_t layer = layers[1];

        std::vector<HcclChannelDesc> descriptors;
        descriptors.reserve(num_ranks - 1 + paired_attention);
        for (uint32_t peer_rank_idx = 0; peer_rank_idx < num_ranks; ++peer_rank_idx) {
            if (peer_rank_idx == rank_idx)
                continue;
            descriptors.push_back(make_peer_descriptor(
                comm, layer, rank_idx, peer_rank_idx, &memory_handle));
            if (paired_attention) {
                // Acquire both aliases together on the same layer-1 endpoints,
                // tag and window. A mirrors F's slots but only F uses multi-path.
                descriptors.back().ubMemAttr.pathMode = 1;
                if ((rank_idx < paired_attention) != (peer_rank_idx < paired_attention)) {
                    auto second = descriptors.back();
                    if (rank_idx >= paired_attention)
                        second.ubMemAttr.pathMode = 2;
                    descriptors.push_back(second);
                }
            }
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
                if (memory_tags[memory_idx] == nullptr or memory_tag != memory_tags[memory_idx])
                    continue;
                DJ_HOST_ASSERT(remote_memories[memory_idx].size == num_bytes);
                const auto peer = descriptors[idx].remoteRank;
                const auto addr = reinterpret_cast<uint64_t>(remote_memories[memory_idx].addr);
                DJ_HOST_ASSERT(addr != 0);
                if (paired_attention && idx && descriptors[idx - 1].remoteRank == peer) {
                    DJ_HOST_ASSERT(channels[idx] != channels[idx - 1], "Duplicate MTE channel to peer {}", peer);
                    DJ_HOST_ASSERT(rank_idx < paired_attention || addr != addresses[peer],
                                   "Missing multi-path UB_MEM alias to peer {}", peer);
                    alternate[peer] = addr;
                } else {
                    addresses[peer] = addr;
                }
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
    std::vector<CommLink> switched_links(const std::vector<std::string>& eids) const {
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
                if (link.linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP && link.linkAttr.hop > 1 &&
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
        HcclMemHandle* memory_handle) {
        CommLink* links = nullptr;
        uint32_t num_links = 0;
        const CommLink* selected = nullptr;
        DG_HCCL_CHECK(HcclRankGraphGetLinks(
            comm, layer, rank_idx, peer_rank_idx, &links, &num_links));
        for (uint32_t i = 0; i < num_links; ++i) {
            if (links[i].linkAttr.linkProtocol == COMM_PROTOCOL_UB_MEM) {
                selected = &links[i];
                break;
            }
        }
        DJ_HOST_ASSERT(selected, "No UBMEM link from rank {} to peer {} on layer {}", rank_idx, peer_rank_idx, layer);
        HcclChannelDesc descriptor;
        DG_HCCL_CHECK(HcclChannelDescInit(&descriptor, 1));
        descriptor.remoteRank = peer_rank_idx;
        descriptor.channelProtocol = COMM_PROTOCOL_UB_MEM;
        descriptor.localEndpoint = selected->srcEndpointDesc;
        descriptor.remoteEndpoint = selected->dstEndpointDesc;
        descriptor.notifyNum = 3;
        descriptor.memHandles = memory_handle;
        descriptor.memHandleNum = 1;
        return descriptor;
    }
};

} // namespace deep_gemm
