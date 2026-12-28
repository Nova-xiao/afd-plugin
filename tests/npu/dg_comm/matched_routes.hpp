// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <deep_jit/utils/exception.hpp>

namespace matched {

// One process per transport, requested path and IPC mode. Link ordinals
// belong to a particular rank pair and layer, never to a protocol globally.
struct Candidates {
    CommLink* links = nullptr;
    uint32_t count = 0;

    Candidates(HcclComm comm, uint32_t rank, uint32_t peer, uint32_t layer) {
        DJ_HOST_ASSERT(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &count) == HCCL_SUCCESS);
        DJ_HOST_ASSERT(links && count > 0);
    }

    CommLink get(uint32_t index, CommProtocol protocol, uint32_t layer) const {
        DJ_HOST_ASSERT(index < count);
        const auto& link = links[index];
        DJ_HOST_ASSERT(link.linkAttr.linkProtocol == protocol);
        DJ_HOST_ASSERT(layer == 0 ? link.linkAttr.hop == 1 : link.linkAttr.hop > 1);
        return link;
    }
};

inline pybind11::list candidates(const std::string& group, uint32_t rank, uint32_t layer) {
    HcclComm comm{};
    DJ_HOST_ASSERT(HcclCommGetHandleWithName(group.c_str(), &comm) == HCCL_SUCCESS);
    uint32_t *ids = nullptr, count = 0;
    DJ_HOST_ASSERT(HcclRankGraphGetLayers(comm, &ids, &count) == HCCL_SUCCESS);
    DJ_HOST_ASSERT(std::find(ids, ids + count, layer) != ids + count);
    uint32_t size = 0;
    DJ_HOST_ASSERT(HcclGetRankSize(comm, &size) == HCCL_SUCCESS);
    pybind11::list result;
    auto eid = [](const EndpointDesc& desc) {
        const auto& addr = desc.commAddr;
        DJ_HOST_ASSERT(addr.type == COMM_ADDR_TYPE_EID || addr.type == COMM_ADDR_TYPE_IP_V6);
        return pybind11::bytes(reinterpret_cast<const char*>(addr.eid), 16);
    };
    for (uint32_t peer = 0; peer < size; ++peer) {
        if (peer == rank) continue;
        const Candidates choices(comm, rank, peer, layer);
        for (uint32_t i = 0; i < choices.count; ++i) {
            const auto& link = choices.links[i];
            const auto protocol = link.linkAttr.linkProtocol;
            if (protocol != COMM_PROTOCOL_UB_MEM && protocol != COMM_PROTOCOL_UBC_CTP) continue;
            result.append(pybind11::make_tuple(peer, i, protocol == COMM_PROTOCOL_UB_MEM ? "mte" : "urma",
                static_cast<uint32_t>(link.linkAttr.hop), eid(link.srcEndpointDesc), eid(link.dstEndpointDesc)));
        }
    }
    return result;
}

// HCCL constructs the mapped window inside AsyncMegaBuffer, before a
// benchmark kernel exists. Only the MTE worker sets these process-local keys.
inline auto acquire(HcclComm comm, CommEngine engine, HcclChannelDesc* descs,
                    uint32_t count, ChannelHandle* channels) {
    if (const char* mode = std::getenv("DG_TEST_IPC_MODE")) {
        const auto value = std::stoul(mode);
        const char* layer_id = std::getenv("DG_TEST_IPC_LAYER");
        DJ_HOST_ASSERT(value <= 2 && layer_id);
        const uint32_t layer = std::stoul(layer_id);
        uint32_t rank = 0;
        DJ_HOST_ASSERT(HcclGetRankId(comm, &rank) == HCCL_SUCCESS);
        for (uint32_t i = 0; i < count; ++i) {
            auto& d = descs[i];
            DJ_HOST_ASSERT(d.channelProtocol == COMM_PROTOCOL_UB_MEM);
            const auto key = "DG_TEST_IPC_ORDER_" + std::to_string(d.remoteRank);
            const char* order = std::getenv(key.c_str());
            DJ_HOST_ASSERT(order);
            const auto link = Candidates(comm, rank, d.remoteRank, layer).get(
                std::stoul(order), COMM_PROTOCOL_UB_MEM, layer);
            d.localEndpoint = link.srcEndpointDesc;
            d.remoteEndpoint = link.dstEndpointDesc;
            d.ubMemAttr.pathMode = static_cast<uint8_t>(value);
        }
    }
    return HcclChannelAcquire(comm, engine, descs, count, channels);
}
} // namespace matched

#define HcclChannelAcquire matched::acquire
#include "backends/hccl.hpp"
#undef HcclChannelAcquire
