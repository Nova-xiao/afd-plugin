#pragma once

#include "async_common.hpp"
#include "../jit_kernels/async_mega_ffn.hpp"

namespace deep_gemm::mega_moe::async_mega_ffn {

static void step(split::Endpoint& ep, uint64_t serial, const std::optional<torch::Tensor>& receipt,
                 const std::optional<torch::Tensor>& profile) {
    DJ_HOST_ASSERT(ep.rank >= split::kAttention && serial > 0 && !ep.layers.empty());
    if (receipt) {
        DJ_HOST_ASSERT(receipt->device() == ep.handle.buffer.device() && receipt->scalar_type() == torch::kInt32);
        const auto records = ep.width == 1 ? split::kMergeCapacity : 1u;
        DJ_HOST_ASSERT(receipt->is_contiguous() && receipt->numel() == records * split::kTicketWords);
    }
    uint32_t level = 0;
    if (profile) {
        DJ_HOST_ASSERT(profile->device() == ep.handle.buffer.device() && profile->scalar_type() == torch::kInt64);
        level = profile->numel() == split::kProfileWords ? 1u : 2u;
        DJ_HOST_ASSERT(profile->is_contiguous() && (level == 1 || profile->numel() == ep.detail_profile_words()));
    }
    launch_async_mega_ffn(ep.width, ep.address(), ep.pointers.data_ptr<int64_t>(), ep.layers.size(),
                          serial, ep.clamp, receipt ? receipt->data_ptr<int32_t>() : nullptr,
                          ep.merge_limit, ep.interleaved, ep.channels, ep.p1_channels, ep.handle.registration->dispatch_routes,
                          ep.handle.registration->combine_routes, ep.mesh_aivs, ep.p1_aivs, ep.p1_readers, ep.mesh_writers,
                          ep.urma_dispatch, ep.urma_combine,
                          ep.dispatch_rows, ep.combine_rows, ep.combine_groups, ep.dispatch_dedup, ep.early_reduce, ep.combine_compress, level,
                          profile ? profile->data_ptr<int64_t>() : nullptr);
}

} // namespace deep_gemm::mega_moe::async_mega_ffn
