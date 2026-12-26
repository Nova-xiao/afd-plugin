// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Test-only replacement for the bundled DG python_api.cpp in an isolated build.
#include <hccl/hccl.h>
#include <pybind11/pybind11.h>
#include <torch/python.h>
#include <deep_jit/python_api.hpp>
#include "apis/runtime.hpp"
#include "apis/mega_moe.hpp"
#include "apis/async_mega.hpp"

aclrtStream deep_gemm::get_current_npu_stream() {
    return c10_npu::getCurrentNPUStream();
}

namespace deep_gemm {
using namespace mega_moe::split;

static std::string source(bool dispatch, bool urma) {
    return fmt::format(R"(
#define AFD_DG_DISPATCH_DEDUP 0
#define AFD_DG_URMA_DISPATCH {}
#define AFD_DG_URMA_COMBINE {}
#define AFD_DG_FFN_PROFILE 0
#define AFD_DG_DISPATCH_ROWS_PER_STEP 2
#define AFD_DG_COMBINE_ROWS_PER_STEP 2
#define AFD_DG_COMBINE_INFLIGHT_GROUPS 1
#include <deep_gemm/async_mega_ffn.hpp>

namespace deep_gemm::mega_moe::async_mega_ffn {{
template <CommPath path>
__global__ __mix__(1, 2) void dg_comm_rows(layout::SymBuffer sym, __gm__ void* channels) {{
    asc_init();
    if ASCEND_IS_AIC {{
        return;
    }}
    if (asc_get_sub_block_id() == 1) {{
        aiv1_epilogue_comm<1, false, path>(local_base(sym) + kStart, kCapacity, sym.rank_idx,
            0.0f, static_cast<uint32_t>(block_idx), sym, 0, 0, 0, channels, nullptr);
    }}
}}
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&dg_comm_rows<CommPath::{}>);
}}
}}
)", int(dispatch && urma), int(!dispatch && urma), dispatch ? "DispatchOnly" : "CombineOnly");
}

static pybind11::cpp_function prepare(Endpoint& ep, bool dispatch) {
    DJ_HOST_ASSERT(ep.rank >= kAttention && ep.width == 1);
    const auto kernel = jit->compile("dg_comm_rows", source(dispatch, ep.channels != nullptr));
    const auto stream = get_current_npu_stream();
    const auto sym = ep.address();
    // Resolve the JIT cache and stream before the timing events. Retain the
    // root tensor so the mapped peer offsets and queue lease stay live.
    return pybind11::cpp_function([kernel, stream, sym, channels = ep.channels,
                                   lease = ep.handle.buffer](int repeats) {
        DJ_HOST_ASSERT(lease.defined() && repeats > 0);
        for (int i = 0; i < repeats; ++i)
            jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores}, sym, channels);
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
    m.def("_comm_prepare", &prepare);
    m.def("_comm_compile", [](const std::string& version, const std::string& root, bool dispatch, bool urma) {
        auto compiler = make_jit(version, root, 3510);
        return compiler->compile_without_load("dg_comm_rows", source(dispatch, urma)).string();
    });
}
