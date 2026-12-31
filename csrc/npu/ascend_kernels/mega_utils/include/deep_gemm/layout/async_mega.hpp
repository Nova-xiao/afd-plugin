/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * Description: Define AsyncMega slot addresses, ticket fields and per-rank workspaces.
 * Create: 2026-12-22
 * Note: MIT covers this AsyncMega code. See the repository LICENSE.
 * History: 2026-12-30 document AsyncMega source attribution.
 */

#pragma once

#include <deep_gemm/layout/async_capacity.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::split {

// Keep the control offsets and ticket format common to both topologies.
// Only the active lanes get inboxes, participate in claims and wait for acks.
constexpr uint32_t kMaxRanksPerRole = 4, kSlots = 2;
constexpr uint32_t kMaxLanes = kMaxRanksPerRole * kSlots;
// Apply the bucketing threshold per A slot, before any FFN merge.
constexpr uint32_t kSendBucketMinTokens = 5120;
constexpr uint32_t kBucketWarp = 32;
constexpr uint32_t kBucketOrdinalBits = 20;
constexpr uint32_t kBucketOrdinalMask = (1u << kBucketOrdinalBits) - 1;
constexpr uint32_t kTicketWords = 5;
constexpr uint32_t kProfileWords = 32;  // Separate int64 record, never part of the peer window.
// Keep the production 4K ticket layout. Wider builds also encode the merged
// group row count, up to 8 * 65536. Generation always occupies bits 32..63.
constexpr uint32_t kMaxRows = kCapacity * kMaxLanes;
constexpr uint32_t kRowBits = kMaxRows <= UINT16_MAX ? 16 : (kMaxRows < (1u << 19) ? 19 : 20);
constexpr uint32_t kRowMask = (1u << kRowBits) - 1;
static_assert(kCapacity > 0 && kCapacity <= 65536 && kMaxRows <= kRowMask);
// Dense weight-table indices occupy all the tag bits between rows and generation.
constexpr uint32_t kMaxLayers = 1u << (32 - kRowBits);

// Lane identity is implicit in each doorbell. Exact equality includes the
// layer and row count, even when the two DBO slots issue the same generation.
constexpr __aicore__ uint64_t ticket(uint32_t generation, uint32_t layer, uint32_t rows) {
    return (uint64_t{generation} << 32) | (layer << kRowBits) | rows;
}
constexpr __aicore__ uint32_t generation(uint64_t value) { return value >> 32; }
constexpr __aicore__ uint32_t layer(uint64_t value) { return static_cast<uint32_t>(value) >> kRowBits; }
constexpr __aicore__ uint32_t rows(uint64_t value) { return value & kRowMask; }

// Each A slot already reserves one Native DG prefix array. One cache sector
// per F avoids shared writes. The low bits hold an exclusive local expert
// bound instead of rows. Generation and layer identify the original member.
static_assert(kMaxRanksPerRole <= layout::kNumMaxRanks);
constexpr __aicore__ uint64_t expert_prefix(uint64_t tag, uint32_t end) {
    return (tag & ~uint64_t{kRowMask}) | end;
}

// Logical queue order: (DP, slot). Physical order: (A rank, slot).
template <uint32_t CP>
constexpr __aicore__ uint32_t physical_lane(uint32_t logical, uint32_t member) {
    return ((logical / kSlots) * CP + member) * kSlots + logical % kSlots;
}

struct alignas(kL2SectorBytes) Flag { uint64_t value; };

struct Control {
    Flag done[kSlots][kMaxRanksPerRole];  // A: all writes and input reads retired
    Flag posted[kMaxLanes];        // F: producer owns one cell until its matching done
    Flag closed[kMaxRanksPerRole];
    Flag consumed[kMaxLanes];      // F: physical tags retained for per-member acknowledgements
    Flag claim_step;
    uint64_t selected;          // anchor generation, common layer, sum of member rows
    uint32_t lane;              // logical CP queue or packed dynamic selection
    uint32_t next;
};

constexpr uint64_t kStart = aligned(sizeof(Control), 512ull);

// Construct the same layout at endpoint creation and in the specialized kernel.
// The A and F workspaces share one registration size across all widths.
struct Geometry {
    uint32_t hidden, intermediate, experts, topk, ranks_per_role;

    constexpr __aicore__ uint32_t lanes() const { return ranks_per_role * kSlots; }
    constexpr __aicore__ uint32_t local() const { return experts / ranks_per_role; }
    constexpr __aicore__ uint32_t merge_capacity() const { return kMaxMbt ? lanes() : 1; }
    constexpr __aicore__ uint32_t sources(uint32_t width) const {
        return width == 1 ? merge_capacity() : width;
    }
    constexpr __aicore__ bool valid_width(uint32_t width) const {
        return width > 0 && ranks_per_role % width == 0;
    }

    // Send reserves metadata for the full compiled slot, even for short batches.
    constexpr __aicore__ uint32_t bucket_stripe() const {
        return ((kCapacity + kNumAIVs - 1) / kNumAIVs) * topk;
    }
    constexpr __aicore__ uint32_t bucket_words() const {
        // Two expert arrays, two warp arrays and four per-route arrays per AIV.
        return 2 * (experts + kBucketWarp) + 4 * bucket_stripe();
    }
    constexpr __aicore__ bool valid() const {
        const auto max_sources = kMaxMbt ? lanes() : ranks_per_role;
        return (ranks_per_role == 2 || ranks_per_role == 4) &&
               experts > 0 && experts % kNumAIVs == 0 && experts <= layout::kNumDispatchThreads &&
               max_sources * local() <= layout::kNumMaxExperts &&
               hidden > 0 && hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0 &&
               intermediate >= 512 && intermediate % layout::BLOCK_N == 0 &&
               topk > 0 && topk <= 32 && uint64_t{max_sources} * kCapacity * topk <= layout::kCountValueMask &&
               uint64_t{2} * (topk + 1) * hidden * sizeof(uint16_t) <= UBSizeBytes;
    }
    constexpr __aicore__ layout::Workspace attention() const {
        return layout::Workspace{{1, 1, 1, kCapacity, topk, hidden, intermediate}};
    }
    constexpr __aicore__ layout::Workspace ffn(uint32_t width) const {
        const auto n = sources(width);
        return layout::Workspace{{n, n * local(), 0, kCapacity, topk, hidden, intermediate}};
    }
    constexpr __aicore__ uint64_t inbox_bytes() const {
        return aligned(local() * sizeof(uint32_t), kL2SectorBytes) +
               aligned(uint64_t{local()} * kCapacity * topk * sizeof(uint64_t), kL2SectorBytes);
    }
    constexpr __aicore__ uint64_t a_bytes() const {
        return kStart + kSlots * attention().num_aligned_bytes;
    }
    constexpr __aicore__ uint64_t f_bytes(uint32_t width) const {
        return kStart + ffn(width).num_aligned_bytes + lanes() * inbox_bytes();
    }
    constexpr __aicore__ uint64_t bytes() const {
        const auto merged = f_bytes(1), grouped = f_bytes(ranks_per_role);
        const auto f = merged > grouped ? merged : grouped;
        return aligned(a_bytes() > f ? a_bytes() : f, 2ull << 20);
    }
};

// The generated source names the shape before including any operator header.
// There is no process-global model shape in the host extension.
#ifdef AFD_DG_GEOMETRY
constexpr Geometry kGeometry{AFD_DG_GEOMETRY};
static_assert(kGeometry.valid());
constexpr uint32_t kAttention = kGeometry.ranks_per_role, kOwners = kAttention;
constexpr uint32_t kWorld = kAttention + kOwners, kLanes = kGeometry.lanes();
constexpr uint32_t kMergeCapacity = kGeometry.merge_capacity();
static_assert(kNumAIVs % kOwners == 0 && kLanes <= kMaxLanes);
template <uint32_t CP>
inline constexpr uint32_t kSources = kGeometry.sources(CP);
constexpr uint32_t kLocal = kGeometry.local(), kExperts = kGeometry.experts;
constexpr uint32_t kHidden = kGeometry.hidden, kIntermediate = kGeometry.intermediate;
constexpr uint32_t kTopK = kGeometry.topk, kRoutes = kCapacity * kTopK;
constexpr auto kA = kGeometry.attention();
template <uint32_t CP>
inline constexpr auto kF = kGeometry.ffn(CP);

// Separate per-lane metadata from F's reusable computation scratch. Even a
// duplicate expert in every slot of every row fits (masked -1 is not routed).
struct Inbox {
    alignas(kL2SectorBytes) uint32_t count[kLocal];
    alignas(kL2SectorBytes) uint64_t record[kLocal][kRoutes];
};

static_assert(sizeof(Inbox) == kGeometry.inbox_bytes());
template <uint32_t CP>
inline constexpr uint64_t kInboxOffset = kStart + kF<CP>.num_aligned_bytes;
static_assert(kGeometry.f_bytes(1) <= kGeometry.bytes() &&
              kGeometry.f_bytes(2) <= kGeometry.bytes() &&
              kGeometry.f_bytes(kAttention) <= kGeometry.bytes());
constexpr __aicore__ uint64_t slot_offset(uint32_t slot) {
    return kStart + slot * kA.num_aligned_bytes;
}

#ifdef __CCE__
using GM = __gm__ uint8_t*;
__aicore__ inline GM local_base(layout::SymBuffer sym) {
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base));
}
__aicore__ inline GM peer(layout::SymBuffer sym, uint32_t rank) {
    const auto offset = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(sym.offsets) + rank);
    return __builtin_bit_cast(GM, static_cast<uint64_t>(sym.base) + offset);
}
__aicore__ inline __gm__ Control* control(GM base) {
    return reinterpret_cast<__gm__ Control*>(base);
}
template <uint32_t CP>
__aicore__ inline __gm__ Inbox* inbox(GM base, uint32_t lane) {
    return reinterpret_cast<__gm__ Inbox*>(base + kInboxOffset<CP>) + lane;
}
#endif
#endif // AFD_DG_GEOMETRY

} // namespace deep_gemm::mega_moe::split
