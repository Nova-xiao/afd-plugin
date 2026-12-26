#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::async_attn_send::comm {
using namespace split;

// A single vector core owns each expert counter. A record retains the exact
// FP32 score and the original token/TopK slot, independent of insertion order.
constexpr uint32_t kPerCore = kExperts / kNumAIVs;
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
inline void build_metadata(GM buffer, __gm__ Inbox* remote,
#if AFD_DG_DISPATCH_DEDUP
                           __gm__ RepeatList* list,
#endif
                           uint32_t num_tokens, uint32_t core_idx) {
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t first = core_idx * kPerCore;
#if AFD_DG_DISPATCH_DEDUP
    constexpr uint32_t num_counts = kPerCore + 2;
#else
    constexpr uint32_t num_counts = kPerCore;
#endif
    __ubuf__ uint32_t counts[num_counts];
    if (thread_idx < num_counts)
        counts[thread_idx] = 0;
    asc_syncthreads();

    for (uint32_t pos = thread_idx; pos < num_tokens * kTopK; pos += layout::kNumDispatchThreads) {
        const int64_t id = *kA.input.topk_idx.get_ptr(buffer, pos);
        assert(id == -1 || (id >= 0 && id < kExperts));
        if (core_idx == 0)
            *kA.token_dst_metadata.get_ptr(buffer, pos) = id == -1 ? ~0u : 0u;
        const uint32_t index = static_cast<uint32_t>(id) - first;
        if (index >= kPerCore)
            continue;
        const uint32_t slot = asc_atomic_add(counts + index, 1u);
        const uint32_t weight = *kA.input.topk_weights.get_ptr<uint32_t>(buffer, pos);
        uint32_t route = pos;
#if AFD_DG_DISPATCH_DEDUP
        // Each matching thread can identify the same first TopK slot locally.
        // Only its owning VF appends the token. No cross-core test-and-set.
        const uint32_t token = pos / kTopK;
        const uint32_t owner_begin = first / kLocal * kLocal;
        uint32_t hits = 0, leader = kTopK;
        #pragma unroll
        for (uint32_t k = 0; k < kTopK; ++k) {
            const auto other = *kA.input.topk_idx.get_ptr(buffer, token * kTopK + k);
            if (static_cast<uint32_t>(other) - owner_begin < kLocal) {
                if (hits == 0)
                    leader = k;
                ++hits;
            }
        }
        if (hits > 1) {
            route |= kRepeated;
            if (pos % kTopK == leader) {
                const uint32_t offset = asc_atomic_add(counts + kPerCore, 1u);
                asc_stcg(&list->token[offset], token);
                asc_atomic_add(counts + kPerCore + 1, hits - 1);
            }
        }
#endif
        asc_stcg(&remote->record[first % kLocal + index][slot], (uint64_t{weight} << 32) | route);
    }
    asc_threadfence();
    asc_syncthreads();
#if AFD_DG_DISPATCH_DEDUP
    if (thread_idx == 0) {
        asc_stcg(&list->count, counts[kPerCore]);
        asc_stcg(&list->saved, counts[kPerCore + 1]);
    }
#endif
    if (thread_idx < kPerCore)
        asc_stcg(&remote->count[first % kLocal + thread_idx], counts[thread_idx]);
    asc_threadfence();
}
} // namespace deep_gemm::mega_moe::async_attn_send::comm
