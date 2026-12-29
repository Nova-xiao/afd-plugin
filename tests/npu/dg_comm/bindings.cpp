// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Test-only replacement for the bundled DG python_api.cpp in an isolated build.
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>
#include <deep_jit/python_api.hpp>
#if __has_include("matched_routes.hpp")
#include "matched_routes.hpp"
#endif
#include "apis/runtime.hpp"
#include "apis/mega_moe.hpp"
#include "apis/async_mega.hpp"

aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

namespace deep_gemm {
using namespace mega_moe::split;

#if __has_include("matched_routes.hpp")
// One switched endpoint reaches every peer. Direct A0-F links each
// require a different local EID on A0, so create separate two-rank banks.
static std::shared_ptr<UrmaChannels> path_channels(
        Endpoint& ep, const std::string& group, uint32_t layer, uint32_t f_rank,
        const std::vector<uint32_t>& orders, const UrmaChannels::ExchangePorts& exchange) {
    HcclComm comm{};
    DG_HCCL_CHECK(HcclCommGetHandleWithName(group.c_str(), &comm));
    const bool direct = layer == 0;
    DJ_HOST_ASSERT(ep.width == 1 && !ep.channels && orders.size() == kWorld);
    DJ_HOST_ASSERT(!direct || (f_rank >= kAttention && f_rank < kWorld &&
                              (ep.rank == 0 || ep.rank == f_rank)));
    const auto size = direct ? 2u : kWorld;
    const auto local = direct && ep.rank != 0 ? 1u : ep.rank;
    std::vector<CommLink> links(size);
    for (uint32_t i = 0; i < size; ++i) {
        if (i == local) continue;
        const auto peer = direct && i == 1 ? f_rank : i;
        links[i] = matched::Candidates(comm, ep.rank, peer, layer).get(
            orders.at(peer), COMM_PROTOCOL_UBC_CTP, layer);
    }
    auto bank = std::make_shared<UrmaChannels>(
        comm, ep.handle.registration->buffer, kBytes, local, size, kNumAICores,
        "dg_path_" + std::to_string(f_rank), exchange, links);
    // Only F launches kernels. For direct pairs every queue targets A0,
    // which is slot zero in both the pair and the original world table.
    if (ep.rank >= kAttention)
        ep.channels = bank->device_channels;
    return bank;
}
#endif

static std::string source(const std::string& direction, bool urma, bool hybrid, bool urma_combine) {
    const bool dispatch = direction != "combine";
    const bool writes = direction != "dispatch" && urma_combine;
    DJ_HOST_ASSERT(direction == "combine" || direction == "dispatch" ||
                   (hybrid && direction == "duplex"));
    return fmt::format(R"(
#define AFD_DG_DISPATCH_DEDUP 0
#define AFD_DG_URMA_DISPATCH {}
#define AFD_DG_URMA_COMBINE {}
#define AFD_DG_URMA_MESH {}
#define AFD_DG_URMA_MESH_WRITE {}
#define AFD_DG_FFN_PROFILE 0
#define AFD_DG_DISPATCH_ROWS_PER_STEP 2
#define AFD_DG_COMBINE_ROWS_PER_STEP 2
#define AFD_DG_COMBINE_INFLIGHT_GROUPS 1
#include <deep_gemm/async_mega_ffn.hpp>

namespace deep_gemm::mega_moe::async_mega_ffn {{
template <CommPath path>
__global__ __mix__(1, 2) void dg_comm_rows(layout::SymBuffer sym, __gm__ void* channels, uint32_t mesh_aivs,
                                          __gm__ void* plane1, uint32_t p1_aivs, __gm__ void* routes,
                                          __gm__ void* write_routes, uint32_t p1_readers, uint32_t mesh_writers) {{
    asc_init();
    if ASCEND_IS_AIC {{
        return;
    }}
    if (asc_get_sub_block_id() == 1) {{
        const auto core = static_cast<uint32_t>(block_idx);
        const auto base = local_base(sym) + kStart;
        run_aiv1<1, path>(base, kCapacity, sym, 0.0f, core, 0, 0, 0, channels, plane1, nullptr,
                          path == CommPath::CombineOnly && AFD_DG_URMA_COMBINE ? nullptr : routes,
                          write_routes, mesh_aivs, p1_aivs, p1_readers, mesh_writers);
    }}
}}
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&dg_comm_rows<CommPath::{}>);
}}
}}
)", int(dispatch && urma), int(writes), int(hybrid && dispatch && urma), int(hybrid && writes),
        direction == "duplex" ? "Duplex" : dispatch ? "DispatchOnly" : "CombineOnly");
}

static pybind11::cpp_function prepare(Endpoint& ep, const std::string& direction, bool hybrid) {
    DJ_HOST_ASSERT(ep.rank >= kAttention && ep.width == 1);
    const bool urma = hybrid ? ep.urma_dispatch : ep.channels != nullptr;
    const auto kernel = jit->compile("dg_comm_rows", source(direction, urma, hybrid, hybrid ? ep.urma_combine : urma));
    const auto stream = get_current_npu_stream();
    const auto sym = ep.address();
    // Resolve the JIT cache and stream before the timing events. Retain the
    // root tensor so the mapped peer offsets and queue lease stay live.
    return pybind11::cpp_function([kernel, stream, sym, channels = ep.channels,
                                   lease = ep.handle.buffer, plane1 = ep.p1_channels,
                                   routes = ep.handle.registration->dispatch_routes,
                                   write_routes = ep.handle.registration->combine_routes,
                                   max_mesh = ep.mesh_aivs, max_writers = ep.mesh_writers,
                                   max_p1 = ep.p1_aivs, max_readers = ep.p1_readers](
                                   int repeats, uint32_t mesh_aivs, uint32_t p1_aivs,
                                   uint32_t p1_readers, uint32_t mesh_writers) {
        DJ_HOST_ASSERT(lease.defined() && repeats > 0 && mesh_aivs <= max_mesh && mesh_writers <= max_writers);
        DJ_HOST_ASSERT(p1_aivs <= max_p1 && p1_readers <= max_readers);
        for (int i = 0; i < repeats; ++i)
            jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores}, sym, channels, mesh_aivs,
                        plane1, p1_aivs, routes, write_routes, p1_readers, mesh_writers);
    });
}

static pybind11::dict offsets() {
    // Both transports use the same offsets, including the input and output rings.
    constexpr auto& f = kF<1>;
    static_assert(kCapacity == 16384 && kSources<1> == 1 && kLocal == 96 && kHidden == 5120);
    static_assert(kTopK == 6 && kNumAICores == 32 && mega_moe::layout::BLOCK_M == 256);
    static_assert(f.config.num_input_sf_pairs * sizeof(int16_t) == 160);
    static_assert(f.config.get_num_ring_blocks() * 2 == kLocal);
    pybind11::dict d;
    d["x"] = slot_offset(0) + kA.input.acts.data.offset;
    d["sf"] = slot_offset(0) + kA.input.acts.sf.offset;
    d["y"] = slot_offset(0) + kA.combine_input.offset;
    d["inbox"] = kInboxOffset<1> + offsetof(Inbox, record);
    d["ends"] = kStart + f.expert_src_m_end.offset;
    d["stride"] = f.config.src_m_end_gm_stride;
    d["blocks"] = kStart + f.routed_m_block_count.offset;
    d["input"] = kStart + f.routed.l1_acts.data.offset;
    d["scale"] = kStart + f.routed.l1_acts.sf.offset;
    d["output"] = kStart + f.routed.output.offset;
    d["metadata"] = kStart + f.routed.src_metadata.offset;
    d["table"] = kStart + f.combine_input.offset; // Unused on F, in the registered window.
    return d;
}
} // namespace deep_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    using namespace deep_gemm;
    config::register_apis(m);
    mega_moe::register_apis(m);
    mega_moe::split::register_apis(m);
    deep_jit::register_python_api(m, jit);
    m.def("_comm_buffer", [](mega_moe::split::Endpoint& ep) { return ep.handle.buffer; });
    m.def("_comm_offsets", &offsets);
    m.attr("_comm_readers") = kNumAICores;
    pybind11::class_<UrmaChannels, std::shared_ptr<UrmaChannels>>(m, "_CommPlane", pybind11::module_local());
#if __has_include("matched_routes.hpp")
    m.def("_comm_candidates", &matched::candidates);
    m.def("_comm_path_channels", &path_channels);
#endif
    m.def("_comm_prepare", &prepare);
    m.def("_comm_compile", [](const std::string& version, const std::string& root,
                              const std::string& direction, bool urma, bool hybrid, bool urma_combine) {
        auto compiler = make_jit(version, root, 3510);
        return compiler->compile_without_load("dg_comm_rows", source(direction, urma, hybrid, urma_combine)).string();
    });
}
