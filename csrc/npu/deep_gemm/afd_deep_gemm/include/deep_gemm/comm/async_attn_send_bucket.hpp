// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Adapted from puxiaokun3721's dual_mte_bucket.patch in lqy16/afd-urma-a5-handoff#1
// (55dc4a62). Generalized for CP groups, independent transports and token deduplication.
#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <utils/debug/asc_assert.h>

namespace deep_gemm::mega_moe::async_attn_send::bucket {
using namespace split;

constexpr uint32_t kThreads = layout::kNumDispatchThreads;
constexpr uint32_t kWarp = 32;
constexpr uint32_t kExpertsPerCore = kExperts / kNumAIVs;
// Keep all TopK positions for a token on the same core, even for uneven tails.
constexpr uint32_t kStripeTokens = (kCapacity + kNumAIVs - 1) / kNumAIVs;
constexpr uint32_t kStripe = kStripeTokens * kTopK;
constexpr uint32_t kGrid = kNumAIVs * kExperts;
constexpr uint32_t kOrdinalBits = 20;
constexpr uint32_t kOrdinalMask = (1u << kOrdinalBits) - 1;
constexpr uint32_t kMasked = ~0u;
static_assert(kNumAIVs == 2 * kWarp && kExperts == 384 && kThreads == 512);
static_assert(kOwners == 4 && kExpertsPerCore * kNumAIVs == kExperts);
static_assert(kRoutes <= kOrdinalMask && kExperts < (kRepeated >> kOrdinalBits));
constexpr uint32_t kRepeatWords = 2 * kOwners;
constexpr uint32_t kScratchWords = 2 * kGrid + (AFD_DG_DISPATCH_DEDUP ? kNumAIVs * kRepeatWords : 0);
static_assert(kScratchWords * sizeof(uint32_t) <= uint64_t{kRoutes} * kHidden * sizeof(uint16_t));

// Word offsets in one UB allocation shared by the VFs. Prefix can
// overwrite the counts and warp sums, but the bucket starts and ordinals live on.
constexpr uint32_t kWarpSums = kExperts;
constexpr uint32_t kStartAt = kWarpSums + kWarp;
constexpr uint32_t kValid = kStartAt + kExperts;
constexpr uint32_t kLocalIndex = kValid + kWarp;
constexpr uint32_t kDestination = kLocalIndex + kStripe;
constexpr uint32_t kPosition = kDestination + kStripe;
constexpr uint32_t kWeight = kPosition + kStripe;
constexpr uint32_t kRepeatTokens = kWeight + kStripe;
constexpr uint32_t kWorkWords = kRepeatTokens + (AFD_DG_DISPATCH_DEDUP ? kOwners * kStripeTokens : 0);
static_assert(kWorkWords * sizeof(uint32_t) <= UBSizeBytes);

__simt_callee__ __aicore__ inline uint32_t inclusive(uint32_t x, uint32_t lane) {
    #pragma unroll
    for (uint32_t distance = 1; distance < kWarp; distance *= 2) {
        const uint32_t lower = asc_shfl_up(x, distance);
        if (lane >= distance)
            x += lower;
    }
    return x;
}

#if AFD_DG_DISPATCH_DEDUP
// Every token belongs to exactly one thread here. Mark every repeated route,
// including duplicate expert IDs, but cache the token just once per owner.
__simt_callee__ __aicore__ inline void collect_repeats(__gm__ uint32_t* scratch, __ubuf__ uint32_t* work,
                                                       uint32_t begin, uint32_t end, uint32_t core) {
    const uint32_t tid = threadIdx.x;
    // Histogram no longer needs the first kExperts words. Prefix will reuse them.
    if (tid < kRepeatWords)
        work[tid] = 0;
    asc_syncthreads();
    for (uint32_t i = tid; i < (end - begin) / kTopK; i += kThreads) {
        auto codes = work + kLocalIndex + i * kTopK;
        // One byte per F fits in a register and cannot carry across owners.
        static_assert(kOwners == 4 && kTopK < 256);
        uint32_t hits = 0;
        #pragma unroll
        for (uint32_t k = 0; k < kTopK; ++k) {
            const uint32_t code = codes[k];
            if (code != kMasked)
                hits += 1u << (8 * ((code >> kOrdinalBits) / kLocal));
        }
        #pragma unroll
        for (uint32_t k = 0; k < kTopK; ++k) {
            const uint32_t code = codes[k];
            if (code == kMasked)
                continue;
            const uint32_t owner = (code >> kOrdinalBits) / kLocal;
            if (((hits >> (8 * owner)) & 0xffu) > 1)
                codes[k] = code | kRepeated;
        }
        #pragma unroll
        for (uint32_t owner = 0; owner < kOwners; ++owner) {
            const uint32_t count = (hits >> (8 * owner)) & 0xffu;
            if (count > 1) {
                const auto index = asc_atomic_add(work + owner, 1u);
                work[kRepeatTokens + owner * kStripeTokens + index] = begin / kTopK + i;
                asc_atomic_add(work + kOwners + owner, count - 1);
            }
        }
    }
    asc_syncthreads();
    if (tid < kRepeatWords)
        asc_stcg(scratch + 2 * kGrid + core * kRepeatWords + tid, work[tid]);
}

// The FFN consumes 16 lists per owner. Four adjacent stripes share one list.
// A stripe contains disjoint tokens, so the list cannot exceed kCapacity.
// Reuse the histogram barrier to read all counts and the Send fence to publish.
constexpr uint32_t kWriters = kNumAIVs / kListsPerOwner;
static_assert(kWriters * kListsPerOwner == kNumAIVs);
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void emit_repeats(__gm__ uint32_t* scratch, __ubuf__ uint32_t* work, uint32_t core,
                         __gm__ RepeatList* f0, __gm__ RepeatList* f1, __gm__ RepeatList* f2, __gm__ RepeatList* f3) {
    const uint32_t tid = threadIdx.x;
    const uint32_t list = core / kWriters;
    if (tid < kOwners) {
        uint32_t offset = 0, saved = 0;
        for (uint32_t writer = list * kWriters; writer <= core; ++writer) {
            const auto stats = scratch + 2 * kGrid + writer * kRepeatWords;
            const uint32_t count = asc_ldcg(stats + tid);
            if (writer == core) {
                work[tid] = offset;
                work[kOwners + tid] = count;
            }
            offset += count;
            saved += asc_ldcg(stats + kOwners + tid);
        }
        if (core % kWriters == kWriters - 1) {
            auto dst = tid < 2 ? (tid == 0 ? f0 : f1) : (tid == 2 ? f2 : f3);
            asc_stcg(&dst[list].count, offset);
            asc_stcg(&dst[list].saved, saved);
        }
    }
    asc_syncthreads();
    #pragma unroll
    for (uint32_t owner = 0; owner < kOwners; ++owner) {
        auto dst = owner < 2 ? (owner == 0 ? f0 : f1) : (owner == 2 ? f2 : f3);
        for (uint32_t i = tid; i < work[kOwners + owner]; i += kThreads)
            asc_stcg(&dst[list].token[work[owner] + i], work[kRepeatTokens + owner * kStripeTokens + i]);
    }
    asc_threadfence();
}
#endif

// Split whole tokens across cores. Each occurrence gets a unique
// ordinal, even when one token selects the same expert more than once.
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void histogram(GM buffer, __gm__ uint32_t* scratch, __ubuf__ uint32_t* work,
                      uint32_t tokens, uint32_t core) {
    const uint32_t tid = threadIdx.x;
    if (tid < kExperts)
        work[tid] = 0;
    asc_syncthreads();
    const uint32_t begin = (tokens * core / kNumAIVs) * kTopK;
    const uint32_t end = (tokens * (core + 1) / kNumAIVs) * kTopK;
    for (uint32_t pos = begin + tid; pos < end; pos += kThreads) {
        const int64_t id = *kA.input.topk_idx.get_ptr(buffer, pos);
        assert(id == -1 || (id >= 0 && id < kExperts));
        uint32_t code = kMasked;
        if (static_cast<uint64_t>(id) < kExperts) {
            const uint32_t expert = static_cast<uint32_t>(id);
            const uint32_t ordinal = asc_atomic_add(work + expert, 1u);
            code = (expert << kOrdinalBits) | ordinal;
        }
        work[kLocalIndex + pos - begin] = code;
    }
    asc_syncthreads();
    const uint32_t count = tid < kExperts ? work[tid] : 0u;
    if (tid < kExperts)
        asc_stcg(scratch + core * kExperts + tid, count);

    // Scan local counts for the UB buckets. Inactive lanes contribute zero.
    const uint32_t lane = tid % kWarp;
    const uint32_t sum = inclusive(count, lane);
    if (lane == kWarp - 1)
        work[kWarpSums + tid / kWarp] = sum;
    asc_syncthreads();
    if (tid < kWarp) {
        const uint32_t subtotal = tid < kThreads / kWarp ? work[kWarpSums + tid] : 0u;
        const uint32_t base = inclusive(subtotal, tid) - subtotal;
        if (tid < kThreads / kWarp)
            work[kWarpSums + tid] = base;
    }
    asc_syncthreads();
    if (tid < kExperts) {
        const uint32_t cursor = work[kWarpSums + tid / kWarp] + sum;
        work[kStartAt + tid] = cursor - count;
        if (tid == kExperts - 1)
            work[kValid] = cursor;
    }
    asc_syncthreads();
#if AFD_DG_DISPATCH_DEDUP
    collect_repeats(scratch, work, begin, end, core);
#endif
    asc_threadfence();
}

// Each core scans six experts across all input stripes. Transpose in UB so
// the two warps for an expert see consecutive stripe counts.
__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void prefix(__gm__ uint32_t* scratch, __ubuf__ uint32_t* work, uint32_t core,
                   __gm__ Inbox* f0, __gm__ Inbox* f1, __gm__ Inbox* f2, __gm__ Inbox* f3) {
    const uint32_t tid = threadIdx.x;
    const uint32_t stripe = tid / kExpertsPerCore;
    const uint32_t within = tid % kExpertsPerCore;
    const uint32_t cell = stripe * kExperts + core * kExpertsPerCore + within;
    const uint32_t transposed = within * kNumAIVs + stripe;
    if (tid < kExperts)
        work[transposed] = asc_ldcg(scratch + cell);
    asc_syncthreads();

    const uint32_t offset = tid % kNumAIVs;
    const uint32_t value = tid < kExperts ? work[tid] : 0u;
    const uint32_t sum = inclusive(value, tid % kWarp);
    if (tid < kExperts && offset == kWarp - 1)
        work[kWarpSums + tid / kNumAIVs] = sum;
    asc_syncthreads();
    if (tid < kExperts) {
        const uint32_t through = sum + (offset >= kWarp ? work[kWarpSums + tid / kNumAIVs] : 0u);
        work[tid] = through - value;
        if (offset == kNumAIVs - 1) {
            const uint32_t expert = core * kExpertsPerCore + tid / kNumAIVs;
            const uint32_t owner = expert / kLocal;
            auto remote = owner < 2 ? (owner == 0 ? f0 : f1) : (owner == 2 ? f2 : f3);
            asc_stcg(&remote->count[expert % kLocal], through);
        }
    }
    asc_syncthreads();
    if (tid < kExperts)
        asc_stcg(scratch + kGrid + cell, work[transposed]);
    asc_threadfence();
}

__simt_vf__ __aicore__ __launch_bounds__(kThreads)
inline void scatter(GM buffer, __gm__ uint32_t* scratch, __ubuf__ uint32_t* work,
                    uint32_t tokens, uint32_t core,
                    __gm__ Inbox* f0, __gm__ Inbox* f1, __gm__ Inbox* f2, __gm__ Inbox* f3) {
    const uint32_t tid = threadIdx.x;
    if (tid < kExperts)
        work[tid] = asc_ldcg(scratch + kGrid + core * kExperts + tid);
    asc_syncthreads();
    const uint32_t begin = (tokens * core / kNumAIVs) * kTopK;
    const uint32_t end = (tokens * (core + 1) / kNumAIVs) * kTopK;
    for (uint32_t pos = begin + tid; pos < end; pos += kThreads) {
        const uint32_t code = work[kLocalIndex + pos - begin];
        if (code == kMasked) {
            asc_stcg(kA.token_dst_metadata.get_ptr(buffer, pos), ~0u);
            continue;
        }
        const uint32_t expert = (code & ~kRepeated) >> kOrdinalBits;
        const uint32_t local = code & kOrdinalMask;
        const uint32_t ordinal = work[expert] + local;
        const uint32_t weight = *kA.input.topk_weights.get_ptr<uint32_t>(buffer, pos);
        asc_stcg(kA.token_dst_metadata.get_ptr(buffer, pos), 0u);
        const uint32_t i = work[kStartAt + expert] + local;
        work[kDestination + i] = (expert << kOrdinalBits) | ordinal;
        work[kPosition + i] = pos | (code & kRepeated);
        work[kWeight + i] = weight;
    }
    asc_syncthreads();

    // Preserve the wire format: FP32 weight bits and the original TopK position.
    const uint32_t n = work[kValid];
    for (uint32_t i = tid; i < n; i += kThreads) {
        const uint32_t code = work[kDestination + i];
        const uint32_t expert = code >> kOrdinalBits;
        const uint32_t ordinal = code & kOrdinalMask;
        const uint32_t owner = expert / kLocal;
        auto remote = owner < 2 ? (owner == 0 ? f0 : f1) : (owner == 2 ? f2 : f3);
        asc_stcg(&remote->record[expert % kLocal][ordinal],
                 (uint64_t{work[kWeight + i]} << 32) | work[kPosition + i]);
    }
    asc_threadfence();
}

template <uint32_t CP>
__aicore__ __forceinline__ void build_metadata(layout::SymBuffer sym, uint32_t slot, uint32_t lane,
                                              uint32_t tokens, uint32_t core) {
    // Slot acquisition waits for its previous Recv. Until the caller publishes
    // this ticket, the first two grids of the slot's return area are scratch.
    const auto buffer = local_base(sym) + slot_offset(slot);
    auto scratch = reinterpret_cast<__gm__ uint32_t*>(kA.combine_input.get_ptr(buffer));
    alignas(32) __ubuf__ uint32_t work[kWorkWords];
    const auto threads = dim3(kThreads, 1, 1);
    asc_vf_call<histogram>(threads, buffer, scratch, work, tokens, core);
    constexpr uint32_t kCounted = 11;
    asc_sync_inter_arrive(PIPE_V, kCounted);
    asc_sync_inter_wait(PIPE_S, kCounted);
    asc_sync_data_barrier(DSB_DDR);

    const auto f0 = inbox<CP>(peer(sym, kAttention), lane);
    const auto f1 = inbox<CP>(peer(sym, kAttention + 1), lane);
    const auto f2 = inbox<CP>(peer(sym, kAttention + 2), lane);
    const auto f3 = inbox<CP>(peer(sym, kAttention + 3), lane);
    asc_vf_call<prefix>(threads, scratch, work, core, f0, f1, f2, f3);
    constexpr uint32_t kScanned = 10;
    asc_sync_inter_arrive(PIPE_V, kScanned);
    asc_sync_inter_wait(PIPE_S, kScanned);
    asc_sync_data_barrier(DSB_DDR);
#if AFD_DG_DISPATCH_DEDUP
    asc_vf_call<emit_repeats>(threads, scratch, work, core,
        repeats<CP>(peer(sym, kAttention) + kStart, lane),
        repeats<CP>(peer(sym, kAttention + 1) + kStart, lane),
        repeats<CP>(peer(sym, kAttention + 2) + kStart, lane),
        repeats<CP>(peer(sym, kAttention + 3) + kStart, lane));
#endif
    asc_vf_call<scatter>(threads, buffer, scratch, work, tokens, core, f0, f1, f2, f3);
}
} // namespace deep_gemm::mega_moe::async_attn_send::bucket
