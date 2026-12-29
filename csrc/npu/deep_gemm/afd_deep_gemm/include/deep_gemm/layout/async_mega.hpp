#pragma once

#include <deep_gemm/layout/async_capacity.hpp>
#include <deep_gemm/layout/mega_moe.hpp>

namespace deep_gemm::mega_moe::split {

// The HCCL address space has eight endpoints. The GEMM cursor sees the CP
// sources of one logical DP, while expert ownership remains fixed at EP4.
constexpr uint32_t kAttention = 4, kOwners = 4, kWorld = kAttention + kOwners;
constexpr uint32_t kSlots = 2, kLanes = kAttention * kSlots;
constexpr uint32_t kLayers = 40, kLocal = 96, kExperts = kLocal * kOwners;
constexpr uint32_t kTopK = 6, kHidden = 5120, kIntermediate = 2304;
constexpr uint32_t kRoutes = kCapacity * kTopK;
// Use the handoff patch's 950DT threshold per A slot, before any F-side merge.
constexpr uint32_t kSendBucketMinTokens = 5120;
constexpr uint32_t kCombineCompressMinTokens = 4096;
constexpr uint32_t kTicketWords = 5;
constexpr uint32_t kProfileWords = 32;  // Separate int64 record, never part of the peer window.
constexpr uint32_t kDetailHeader = 72, kGroupWords = 32;
constexpr uint32_t kDedupWords = 3;  // Optional v3 trailer after the last active group.
// Reserve for every route landing on this F, plus one partial block per expert.
// The device writes only the observed groups. No peer window or ticket changes.
constexpr uint32_t detail_words(uint32_t sources) {
    const uint32_t blocks = (sources * kRoutes + layout::BLOCK_M - 1) / layout::BLOCK_M + kLocal;
    const uint32_t groups = (blocks + layout::kNumCompletionMBlocks - 1) / layout::kNumCompletionMBlocks;
    return kDetailHeader + groups * kGroupWords;
}
// VA035 CP1 reserves all eight sources even when a launch claims fewer.
constexpr uint32_t kMergeCapacity = kMaxMbt ? kLanes : 1;
template <uint32_t CP>
inline constexpr uint32_t kSources = CP == 1 ? kMergeCapacity : CP;
constexpr uint32_t kMaxSources = kMergeCapacity > kAttention ? kMergeCapacity : kAttention;
static_assert(kMaxSources * kLocal <= layout::kNumMaxExperts);
static_assert(kMaxSources * kRoutes <= layout::kCountValueMask);
constexpr layout::Workspace kA{{1, 1, 1, kCapacity, kTopK, kHidden, kIntermediate}};
// num_ranks controls prefix width. The scheduler derives local experts via
// num_experts / num_ranks. Preserve the per-source capacity for reverse indices.
template <uint32_t CP>
inline constexpr layout::Workspace kF{{kSources<CP>, kSources<CP> * kLocal, 0, kCapacity, kTopK, kHidden, kIntermediate}};
constexpr bool valid_width(uint32_t width) { return width == 1 || width == 2 || width == 4; }
// Keep the production 4K ticket layout. Wider builds also encode the merged
// group row count, up to 8 * 65536. Generation always occupies bits 32..63.
constexpr uint32_t kMaxRows = kCapacity * kMaxSources;
constexpr uint32_t kRowBits = kMaxRows <= UINT16_MAX ? 16 : (kMaxRows < (1u << 19) ? 19 : 20);
constexpr uint32_t kRowMask = (1u << kRowBits) - 1;
static_assert(kCapacity > 0 && kCapacity <= 65536 && kMaxRows <= kRowMask);
static_assert(kLayers <= (1u << (32 - kRowBits)));
static_assert(kRoutes < (1u << 24) && kLayers <= UINT16_MAX);
static_assert(kExperts % kNumAIVs == 0 && kNumAIVs % kOwners == 0);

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
static_assert(kOwners <= layout::kNumMaxRanks);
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
    Flag done[kSlots][kOwners];  // A: all writes and input reads retired
    Flag posted[kLanes];        // F: producer owns one cell until its matching done
    Flag closed[kAttention];
    Flag consumed[kLanes];      // F: physical tags retained for per-member acknowledgements
    Flag claim_step;
    uint64_t selected;          // anchor generation, common layer, sum of member rows
    uint32_t lane;              // logical CP queue or packed dynamic selection
    uint32_t next;
};

// Separate per-lane metadata from F's reusable computation scratch. Even a
// duplicate expert in every slot of every row fits (masked -1 is not routed).
struct Inbox {
    alignas(kL2SectorBytes) uint32_t count[kLocal];
    alignas(kL2SectorBytes) uint64_t record[kLocal][kRoutes];
};

// The high bit applies only to the low (token, TopK) word. Preserve all
// 32 score bits and every route, including equal expert IDs in different slots.
constexpr uint32_t kRepeated = 1u << 31;
constexpr uint32_t kListsPerOwner = kNumAIVs / kOwners;
struct alignas(kL2SectorBytes) RepeatList {
    uint32_t count;
    uint32_t saved;
    uint32_t token[kCapacity];
};

// F uses Inbox instead of the synchronous kernel's src_token_metadata, and
// sends results directly to A instead of using F's own combine_input. Reuse
// these disjoint ranges. Lists live per physical lane until its done tag.
// Payloads only live for one serialized claim and use its dense member index.
template <uint32_t CP>
constexpr bool fits_dedup() {
    constexpr auto& w = kF<CP>;
    constexpr uint64_t row_bytes = kHidden + w.config.num_input_sf_pairs * sizeof(int16_t);
    return w.config.num_shared_experts == 0 &&
           w.src_token_metadata.offset + kLanes * kListsPerOwner * sizeof(RepeatList) <= w.expert_token_topk_idx.offset &&
           w.expert_token_topk_idx.offset + kNumAICores * kL2SectorBytes <= w.input.acts.data.offset &&
           w.combine_input.offset + uint64_t{kSources<CP>} * kCapacity * row_bytes <= w.token_dst_metadata.offset;
}
static_assert(fits_dedup<1>() && fits_dedup<2>() && fits_dedup<4>());

constexpr uint64_t kStart = aligned(sizeof(Control), 512ull);
template <uint32_t CP>
inline constexpr uint64_t kInboxOffset = kStart + kF<CP>.num_aligned_bytes;
template <uint32_t CP>
inline constexpr uint64_t kFBytes = kInboxOffset<CP> + kLanes * sizeof(Inbox);
constexpr uint64_t kABytes = kStart + kSlots * kA.num_aligned_bytes;
constexpr uint64_t kMaxFBytes = kFBytes<1> > kFBytes<4> ? kFBytes<1> : kFBytes<4>;
constexpr uint64_t kBytes = aligned(kABytes > kMaxFBytes ? kABytes : kMaxFBytes, 2ull << 20);
static_assert(kFBytes<1> <= kBytes && kFBytes<2> <= kBytes && kFBytes<4> <= kBytes);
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
__aicore__ inline __gm__ RepeatList* repeats(GM scratch, uint32_t lane) {
    return reinterpret_cast<__gm__ RepeatList*>(scratch + kF<CP>.src_token_metadata.offset) + lane * kListsPerOwner;
}
template <uint32_t CP>
__aicore__ inline __gm__ Inbox* inbox(GM base, uint32_t lane) {
    return reinterpret_cast<__gm__ Inbox*>(base + kInboxOffset<CP>) + lane;
}
#endif

} // namespace deep_gemm::mega_moe::split
