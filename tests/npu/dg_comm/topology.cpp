// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Test-only host probe. Observe descriptors passed by the bundled DG backend.
#include <cstdint>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace {
constexpr uint32_t kRanks = 8;

std::string eid(const EndpointDesc& ep) {
    // Rank-graph link descriptors carry the same 16-byte A5 EID with the
    // generic IPv6 address type instead of COMM_ADDR_TYPE_EID.
    if (ep.commAddr.type != COMM_ADDR_TYPE_EID && ep.commAddr.type != COMM_ADDR_TYPE_IP_V6)
        return {};
    constexpr char hex[] = "0123456789abcdef";
    std::string value;
    for (uint8_t b : ep.commAddr.eid) {
        value += hex[b >> 4];
        value += hex[b & 15];
    }
    return value;
}

std::string protocol(CommProtocol p) {
    if (p == COMM_PROTOCOL_UBC_CTP) return "UBC_CTP";
    if (p == COMM_PROTOCOL_UB_MEM) return "UB_MEM";
    return std::to_string(static_cast<int>(p));
}

// Only this translation unit includes the DG constructors through these hooks.
// Forward the original descriptors unmodified. Do not export handles or keys.
struct Binding {
    uint32_t peer;
    std::string local, remote;
    uint32_t port;
};
struct Capture {
    std::vector<Binding> mte, urma;
    uint32_t rank = 0;
    std::string local;
};
thread_local Capture captured;

auto trace_endpoint(const EndpointDesc* desc, EndpointHandle* endpoint) {
    captured.local = eid(*desc);
    return HcommEndpointCreate(desc, endpoint);
}

auto trace_acquire(HcclComm comm, CommEngine engine, HcclChannelDesc* descs,
                   uint32_t count, ChannelHandle* channels) {
    for (uint32_t i = 0; i < count; ++i) {
        auto& d = descs[i];
        captured.mte.push_back({d.remoteRank, eid(d.localEndpoint), eid(d.remoteEndpoint), 0});
    }
    return HcclChannelAcquire(comm, engine, descs, count, channels);
}

auto trace_channels(EndpointHandle endpoint, CommEngine engine, HcommChannelDesc* descs,
                    uint32_t count, ChannelHandle* channels) {
    for (uint32_t i = 0; i < count; ++i) {
        auto& d = descs[i];
        // DG names each connection <buffer>/<lower rank>-<higher rank>/<group>.
        std::string name(d.channelName);
        auto end = name.rfind('/');
        auto pair = name.substr(name.rfind('/', end - 1) + 1);
        uint32_t lo = std::stoul(pair);
        uint32_t hi = std::stoul(pair.substr(pair.find('-') + 1));
        uint32_t peer = captured.rank == lo ? hi : lo;
        captured.urma.push_back({peer, captured.local, eid(d.remoteEndpoint), static_cast<uint32_t>(d.port)});
    }
    return HcommChannelCreate(endpoint, engine, descs, count, channels);
}
}  // namespace

#define HcommEndpointCreate trace_endpoint
#define HcclChannelAcquire trace_acquire
#define HcommChannelCreate trace_channels
#include "backends/hccl.hpp"
#undef HcommChannelCreate
#undef HcclChannelAcquire
#undef HcommEndpointCreate

namespace {
py::dict graph(const std::string& name, uint32_t rank, int device) {
    HcclComm comm{};
    DG_HCCL_CHECK(HcclCommGetHandleWithName(name.c_str(), &comm));
    py::list endpoints, layers, pairs, links;
    uint32_t n = 0;
    auto rc = HcommEndpointGetDescNum(device, &n);
    if (rc == 0 && n) {
        std::vector<EndpointDesc> descs(n);
        rc = EndpointDescInit(descs.data(), n);
        if (rc == 0) rc = HcommEndpointGetDescs(device, &n, descs.data());
        if (rc == 0) {
            for (uint32_t i = 0; i < n; ++i) {
                endpoints.append(py::dict("protocol"_a=protocol(descs[i].protocol), "eid"_a=eid(descs[i])));
            }
        }
    }
    uint32_t* ids = nullptr;
    DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &ids, &n));
    for (uint32_t i = 0; i < n; ++i) {
        CommTopo type{};
        auto status = HcclRankGraphGetTopoTypeByLayer(comm, ids[i], &type);
        layers.append(py::dict("index"_a=i, "layer"_a=ids[i], "type"_a=static_cast<int>(type),
                               "rc"_a=static_cast<int>(status)));
        for (uint32_t peer = 0; peer < kRanks; ++peer) {
            if (peer == rank) continue;
            CommLink* paths = nullptr;
            uint32_t count = 0;
            auto result = HcclRankGraphGetLinks(comm, ids[i], rank, peer, &paths, &count);
            pairs.append(py::dict("index"_a=i, "peer"_a=peer, "count"_a=count,
                                  "rc"_a=static_cast<int>(result)));
            if (result != HCCL_SUCCESS) continue;
            for (uint32_t j = 0; j < count; ++j) {
                const auto& p = paths[j];
                links.append(py::dict("index"_a=i, "peer"_a=peer, "order"_a=j,
                                      "protocol"_a=protocol(p.linkAttr.linkProtocol),
                                      "hop"_a=static_cast<int>(p.linkAttr.hop),
                                      "src"_a=eid(p.srcEndpointDesc), "dst"_a=eid(p.dstEndpointDesc)));
            }
        }
    }
    return py::dict("endpoints"_a=endpoints, "endpoint_rc"_a=static_cast<int>(rc),
                    "layers"_a=layers, "pairs"_a=pairs, "links"_a=links);
}

py::dict bind_dg(const std::string& name, uint32_t rank, uint32_t queues,
                 const deep_gemm::UrmaChannels::ExchangePorts& exchange, const py::function& ready) {
    captured = {};
    captured.rank = rank;
    auto buf = deep_gemm::HCCLSymmetricBuffer::acquire(name, rank, kRanks, 2ULL << 20);
    buf->init_urma(queues, exchange);
    ready();  // Keep the lease alive until all ranks finish channel setup.
    py::list mte, urma;
    for (const auto& b : captured.mte) {
        mte.append(py::dict("peer"_a=b.peer, "src"_a=b.local, "dst"_a=b.remote));
    }
    for (const auto& b : captured.urma) {
        urma.append(py::dict("peer"_a=b.peer, "src"_a=b.local, "dst"_a=b.remote,
                             "socket_port"_a=b.port));
    }
    return py::dict("mte"_a=mte, "urma"_a=urma);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("graph", &graph);
    m.def("bind_dg", &bind_dg);
}
