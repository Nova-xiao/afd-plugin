// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
// Adapted from puxiaokun3721's dynamic-only-tight12front.patch in
// lqy16/afd-urma-a5-handoff#1 (55dc4a62). Keep compact MTE fronts and
// tails. Use the original GM stride for one URMA write per route.
#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/layout/async_mega.hpp>

namespace deep_gemm::mega_moe::combine_codec {

// Four 12-bit codes in three words, then two 4-bit exceptions per vector lane.
// All lengths here are in 16-bit words. The UB status never crosses the link.
constexpr uint32_t kRowWords = 5120;
constexpr uint32_t kPackedWords = kRowWords * 3 / 4 + 64;
constexpr uint32_t kStatusWords = 64;
constexpr uint32_t kTailWords = kRowWords - kPackedWords;
constexpr uint64_t kTailBase = static_cast<uint64_t>(split::kRoutes) * kPackedWords;
constexpr __aicore__ uint64_t tail_offset(uint64_t row) {
    return kTailBase + row * kTailWords;
}
static_assert(tail_offset(split::kRoutes) == static_cast<uint64_t>(split::kRoutes) * kRowWords);
static_assert(kPackedWords % 64 == 0 && kTailWords % 64 == 0);
constexpr uint32_t kPacked = 0, kRaw = 1;
static_assert(kPackedWords * sizeof(uint16_t) == 7808);

// All three regions are disjoint. A nonzero status requires the original row.
__simd_vf__ inline void encode(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst,
                               __ubuf__ uint16_t* flag) {
    constexpr uint32_t L = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(L == 128 && 40 * L == 5120);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t bias, keep, escape, holes;
    asc_duplicate_scalar(bias, uint16_t{0x3c00});
    asc_duplicate_scalar(keep, uint16_t{0x87ff});
    asc_duplicate_scalar(escape, uint16_t{0x0780});
    asc_duplicate_scalar(holes, uint16_t{0x7800});

    // Two exceptions per lane. A third forces a raw row. Reverse order makes q0 the
    // first outlier seen by the forward decoder. A zero delta is never exceptional.
    vector_uint16_t q0, q1, overflow;
    asc_duplicate_scalar(q0, uint16_t{0});
    asc_duplicate_scalar(q1, uint16_t{0});
    asc_duplicate_scalar(overflow, uint16_t{0});
    for (uint32_t step = 0; step < 10; ++step) {
        const uint32_t g = 9 - step;
        auto in = src + g * 4 * L;
        auto out = dst + g * 3 * L;
        vector_uint16_t code[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t i = 3 - j;
            vector_uint16_t d, twice, body, marked;
            vector_bool special;
            asc_loadalign(d, in + i * L);
            asc_sub(d, d, bias, all);
            // (d << 1) discards the *rebased* sign. Its high byte now holds
            // delta = (exponent - 120) mod 256. Keep bit 15 of d until decode:
            // it includes the borrow when exponent < 120, even for +/-zero.
            asc_shiftleft_scalar(twice, d, 1, all);
            asc_ge_scalar(special, twice, uint16_t{0x0f00}, all);
            asc_and(body, d, keep, all);
            asc_or(marked, body, escape, all);
            asc_select(code[i], marked, body, special);
            asc_select(overflow, q1, overflow, special);
            asc_select(q1, q0, q1, special);
            asc_select(q0, d, q0, special);
        }
        // Insert code[3]'s low 11 bits and sign into the four free bits of
        // each of codes 0..2. The last carrier gets bits 8..10 and bit 15.
        // Keep all three shifts literal. On the measured build the unrolled
        // version emitted the low nibble in all three carriers.
        vector_uint16_t h0, h1, h2, sign;
        asc_shiftleft_scalar(h0, code[3], 11, all);
        asc_shiftleft_scalar(h1, code[3], 7, all);
        asc_shiftleft_scalar(h2, code[3], 3, all);
        asc_shiftright_scalar(sign, code[3], 1, all);
        asc_or(h2, h2, sign, all);
        asc_and(h0, h0, holes, all);
        asc_and(h1, h1, holes, all);
        asc_and(h2, h2, holes, all);
        asc_or(h0, h0, code[0], all);
        asc_or(h1, h1, code[1], all);
        asc_or(h2, h2, code[2], all);
        asc_storealign(out, h0, all);
        asc_storealign(out + L, h1, all);
        asc_storealign(out + 2 * L, h2, all);
    }

    vector_uint16_t lo, hi, tail;
    asc_shiftleft_scalar(lo, q0, 1, all);
    asc_shiftright_scalar(lo, lo, 8, all);
    asc_shiftleft_scalar(hi, q1, 1, all);
    // A tighter table covers exponents 105..119 (codes 1..15) and 135
    // (code 0). Delta zero is an unused queue entry. Any delta in 16..240
    // is unrepresentable in this mode, so request the complete raw row.
    asc_shiftright_scalar(hi, hi, 8, all);
    vector_uint16_t delta[2], nibble[2], start, four;
    asc_duplicate_scalar(start, uint16_t{16});
    asc_duplicate_scalar(four, uint16_t{15});
    delta[0] = lo;
    delta[1] = hi;
    #pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        vector_bool invalid, low_exp;
        vector_uint16_t distance;
        asc_sub(distance, delta[i], start, all);
        asc_lt_scalar(invalid, distance, uint16_t{225}, all);
        asc_select(overflow, delta[i], overflow, invalid);
        asc_ge_scalar(low_exp, delta[i], uint16_t{241}, all);
        vector_uint16_t idx, zero;
        asc_duplicate_scalar(zero, uint16_t{0});
        asc_and(idx, delta[i], four, all);
        asc_select(nibble[i], idx, zero, low_exp);
    }
    asc_shiftleft_scalar(tail, nibble[1], 4, all);
    asc_or(tail, tail, nibble[0], all);
    asc_storealign_pack(dst + 30 * L, tail, all);
    vector_uint16_t invalid;
    asc_reduce_max(invalid, overflow, all);
    asc_storealign_1st(flag, invalid);
}

// Packed inputs are consecutive in UB. Each output row holds 5120
// words. Per-lane exception state is consumed once per marked word, in order.
__simd_vf__ inline void decode_rows(__ubuf__ uint16_t* first, __ubuf__ uint16_t* output, uint32_t rows) {
    constexpr uint32_t L = sizeof(vector_uint16_t) / sizeof(uint16_t);
    static_assert(L == 128 && 40 * L == 5120);
    const auto all = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t bias, keep, escape, holes;
    asc_duplicate_scalar(bias, uint16_t{0x3c00});
    asc_duplicate_scalar(keep, uint16_t{0x87ff});
    asc_duplicate_scalar(escape, uint16_t{0x0780});
    asc_duplicate_scalar(holes, uint16_t{0x7800});

    #pragma unroll 1
    for (uint32_t row = 0; row < rows; ++row) {
        auto src = first + row * kPackedWords;
        auto dst = output + row * 5120;
        // Precompute the two additions for each lane. Escape codes already
        // contain exponent 15, so add (120 + delta - 15) << 7 modulo 65536.
        vector_uint16_t tail, q0, q1;
        asc_loadalign_unpack(reinterpret_cast<vector_uint8_t&>(tail),
                             reinterpret_cast<__ubuf__ uint8_t*>(src + 30 * L));
        vector_uint16_t nibble[2], adjustment[2], low;
        asc_duplicate_scalar(low, uint16_t{15});
        asc_and(nibble[0], tail, low, all);
        asc_shiftright_scalar(nibble[1], tail, 4, all);
        #pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            vector_bool low_exp;
            asc_ne_scalar(low_exp, nibble[i], uint16_t{0}, all);
            asc_add_scalar(adjustment[i], nibble[i], uint16_t{345}, all);
            asc_shiftleft_scalar(adjustment[i], adjustment[i], 7, all);
            asc_select(adjustment[i], adjustment[i], bias, low_exp);
        }
        q0 = adjustment[0];
        q1 = adjustment[1];
        for (uint32_t g = 0; g < 10; ++g) {
            auto in = src + g * 3 * L;
            auto out = dst + g * 4 * L;
            vector_uint16_t code[4], extra[3], sign;
            #pragma unroll
            for (uint32_t i = 0; i < 3; ++i) {
                asc_loadalign(code[i], in + i * L);
                asc_and(extra[i], code[i], holes, all);
            }
            asc_shiftleft_scalar(sign, extra[2], 1, all);
            asc_shiftright_scalar(extra[0], extra[0], 11, all);
            asc_shiftright_scalar(extra[1], extra[1], 7, all);
            asc_shiftright_scalar(extra[2], extra[2], 3, all);
            asc_or(code[3], extra[0], extra[1], all);
            asc_or(sign, sign, extra[2], all);
            asc_or(code[3], code[3], sign, all);
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                vector_uint16_t exponent, payload, addend;
                vector_bool special;
                asc_and(exponent, code[i], escape, all);
                asc_and(payload, code[i], keep, all);
                asc_eq_scalar(special, exponent, uint16_t{0x0780}, all);
                asc_select(addend, q0, bias, special);
                asc_select(q0, q1, q0, special);
                asc_add(payload, payload, addend, all);
                asc_storealign(out + i * L, payload, all);
            }
        }
    }
}

} // namespace deep_gemm::mega_moe::combine_codec
