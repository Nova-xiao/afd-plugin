// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#pragma once

#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <deep_jit/utils/exception.hpp>

namespace {
// Only the isolated hybrid build includes this hook. URMA still acquires the
// normal DG CTP endpoint on layer 1 via HcommChannelCreate.
auto acquire_mesh(HcclComm comm, CommEngine engine, HcclChannelDesc* descs,
                  uint32_t count, ChannelHandle* channels) {
    uint32_t rank = 0, n = 0;
    uint32_t* layers = nullptr;
    DJ_HOST_ASSERT(HcclGetRankId(comm, &rank) == HCCL_SUCCESS);
    DJ_HOST_ASSERT(HcclRankGraphGetLayers(comm, &layers, &n) == HCCL_SUCCESS && n >= 2);
    for (uint32_t i = 0; i < count; ++i) {
        auto& d = descs[i];
        DJ_HOST_ASSERT(d.channelProtocol == COMM_PROTOCOL_UB_MEM);
        CommLink* links = nullptr;
        uint32_t length = 0;
        // Check the actual first CTP link picked by DG for this pair. A
        // topology label alone cannot distinguish direct and switched paths.
        DJ_HOST_ASSERT(HcclRankGraphGetLinks(comm, layers[1], rank, d.remoteRank,
                                            &links, &length) == HCCL_SUCCESS);
        uint32_t ctp = 0;
        while (ctp < length && links[ctp].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP)
            ++ctp;
        DJ_HOST_ASSERT(ctp < length && links[ctp].linkAttr.hop > 1,
                       "Expected a switched CTP link from {} to {}", rank, d.remoteRank);
        DJ_HOST_ASSERT(HcclRankGraphGetLinks(comm, layers[0], rank, d.remoteRank,
                                            &links, &length) == HCCL_SUCCESS);
        // A5 may report the direct layer as CUSTOM. Require an actual
        // one-hop UB_MEM link and explicitly request single-port IPC.
        bool found = false;
        for (uint32_t j = 0; j < length; ++j) {
            const auto& link = links[j];
            if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM || link.linkAttr.hop != 1)
                continue;
            d.localEndpoint = link.srcEndpointDesc;
            d.remoteEndpoint = link.dstEndpointDesc;
            d.ubMemAttr.pathMode = 1;
            found = true;
            break;
        }
        DJ_HOST_ASSERT(found, "Missing direct UB_MEM link from {} to {}", rank, d.remoteRank);
    }
    return HcclChannelAcquire(comm, engine, descs, count, channels);
}
} // namespace

#define HcclChannelAcquire acquire_mesh
#include "backends/hccl.hpp"
#undef HcclChannelAcquire
