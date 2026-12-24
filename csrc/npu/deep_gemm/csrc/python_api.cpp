// DeepGEMM-Ascend fd5d22d, see LICENSE.
// ### PATCH START: standalone MegaMoE extension and compile-only entry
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    deep_gemm::config::register_apis(m);
    deep_gemm::mega_moe::register_apis(m);
    deep_gemm::mega_moe::split::register_apis(m);
    deep_jit::register_python_api(m, deep_gemm::jit);
    m.def("_precompile", [](const std::string& version, const std::string& root, int arch,
                            uint32_t ranks, uint32_t experts, uint32_t capacity, uint32_t topk,
                            uint32_t hidden, uint32_t intermediate, uint32_t shared,
                            std::optional<bool> low_latency, bool fp32, bool fused_rms, bool urma) {
        DJ_HOST_ASSERT(arch > 0);
        const auto workspace = deep_gemm::mega_moe::get_workspace(
            ranks, experts, capacity, topk, hidden, intermediate, shared);
        auto compiler = deep_gemm::make_jit(version, root, arch);
        const auto source = deep_gemm::mega_moe_source(workspace, capacity, low_latency, fp32, fused_rms, urma);
        return compiler->compile_without_load("mega_moe", source).string();
    });
}
// ### PATCH END: standalone MegaMoE extension and compile-only entry
