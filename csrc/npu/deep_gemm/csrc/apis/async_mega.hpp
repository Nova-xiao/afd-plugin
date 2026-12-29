#pragma once

#include "async_attn_send.hpp"
#include "async_mega_ffn.hpp"
#include "async_attn_recv.hpp"

namespace deep_gemm::mega_moe::split {

static void register_apis(py::module_& m) {
    m.attr("_async_paired_mte") = true;
    m.attr("_async_three_routes") = true;
    py::class_<Endpoint>(m, "_AsyncEndpoint", py::module_local())
        .def(py::init<uint32_t, const std::string&, float, uint32_t>())
        .def(py::init<uint32_t, const std::string&, float, uint32_t, uint32_t>())
        .def(py::init<uint32_t, const std::string&, float, uint32_t, uint32_t, bool>())
        .def("init_mesh", &Endpoint::init_mesh)
        .def("init_p1", &Endpoint::init_p1)
        .def("init_urma", &Endpoint::init_urma, py::arg("exchange_ports"),
             py::arg("dispatch") = false, py::arg("combine") = true, py::arg("p2_eids") = std::vector<std::string>{})
        .def_readonly("urma_dispatch", &Endpoint::urma_dispatch)
        .def("inputs", &Endpoint::inputs)
        .def("combine_flags", &Endpoint::combine_flags)
        .def("bind", &Endpoint::bind)
        .def("send", &async_attn_send::send)
        .def("detail_profile_words", &Endpoint::detail_profile_words)
        .def("set_early_reduce", &Endpoint::set_early_reduce)
        .def("set_combine_compress", &Endpoint::set_combine_compress)
        .def("set_send_bucket", &Endpoint::set_send_bucket)
        .def("set_dispatch_dedup", &Endpoint::set_dispatch_dedup)
        .def("set_comm_rows", &Endpoint::set_comm_rows)
        .def("set_combine_inflight_groups", &Endpoint::set_combine_inflight_groups)
        .def("set_merge_limit", &Endpoint::set_merge_limit)
        .def_readwrite("interleaved", &Endpoint::interleaved)
        .def("ffn", &async_mega_ffn::step, py::arg("serial"), py::arg("receipt"), py::arg("profile") = py::none())
        .def("recv", &async_attn_recv::recv);
    m.attr("_async_dims") = py::make_tuple(kAttention, kOwners, kSlots, kCapacity, kLayers,
                                           kHidden, kTopK, kLocal, kBytes, kTicketWords);
    m.attr("_async_profile_words") = kProfileWords;
    m.attr("_async_combine_compress_min_tokens") = kCombineCompressMinTokens;
    m.attr("_async_send_bucket_min_tokens") = kSendBucketMinTokens;
    m.attr("_async_max_mbt") = kMaxMbt;
    m.attr("_async_merge_capacity") = kMergeCapacity;
    m.attr("_async_return_on_idle") = kReturnOnIdle;
    m.attr("_async_workspace_bytes") = py::make_tuple(kABytes, kFBytes<1>, kFBytes<2>, kFBytes<4>);
    m.def("_async_ticket", &ticket);
    m.def("_precompile_async", [](const std::string& version, const std::string& root, int arch, uint32_t width,
                                   bool dispatch, bool combine, uint32_t profile, uint32_t dispatch_rows,
                                   uint32_t combine_rows, uint32_t combine_groups, bool dedup, bool mesh_urma,
                                   bool bucket, bool mesh_write, bool early_reduce, bool combine_compress) {
        DJ_HOST_ASSERT(arch > 0 && valid_width(width));
        auto compiler = make_jit(version, root, arch);
        py::dict entries;
        for (const auto& [name, code] : {
                std::pair{"async_attn_send", async_attn_send_source(width, dedup, bucket)},
                std::pair{"async_mega_ffn", async_mega_ffn_source(width, dispatch, combine, profile, dispatch_rows,
                                                                   combine_rows, combine_groups, dedup, mesh_urma, mesh_write, early_reduce, combine_compress)},
                std::pair{"async_attn_recv", async_attn_recv_source(width, early_reduce, combine_compress, combine)}}) {
            try {
                entries[name] = compiler->compile_without_load(name, code).string();
            } catch (const std::exception& e) {
                entries[name] = py::none();
                std::fprintf(stderr, "COMPILE_FAILED %s %s\n", name, e.what());
            }
        }
        for (const auto& entry : entries)
            DJ_HOST_ASSERT(!entry.second.is_none(), "One or more split kernels failed, see COMPILE_FAILED");
        return entries;
    });
}

} // namespace deep_gemm::mega_moe::split
