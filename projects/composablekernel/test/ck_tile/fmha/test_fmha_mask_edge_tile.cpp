// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host test of IsEdgeTileForValidRows (SimplifiedGenericAttentionMask and GenericAttentionMask).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "ck_tile/ops/fmha/block/block_masking.hpp"
#include <hip/hip_runtime.h>
#include "gtest/gtest.h"

namespace {

// IsEdgeTileForValidRows may report "no per-pixel mask needed" only for tiles in which no valid
// row (row < y_total) has a masked pixel, must agree with IsEdgeTile on full query tiles, and
// must never report an edge where IsEdgeTile does not. Brute force over small tiles, causal and
// windowed masks, both alignments.
TEST(FmhaMask, EdgeTileForValidRows)
{
    using Mask = ck_tile::SimplifiedGenericAttentionMask<true>;
    using ck_tile::index_t;
    constexpr index_t kH = 8;
    constexpr index_t kW = 8;
    std::size_t narrowed = 0;
    for(index_t y_total = 1; y_total <= 40; y_total += 3)
        for(index_t x_total = 1; x_total <= 48; x_total += 5)
            for(index_t left : {-1,
                                0,
                                3,
                                17,
                                1 << 29,
                                std::numeric_limits<index_t>::max() / 2,
                                std::numeric_limits<index_t>::max() - 64})
                for(index_t right : {-1, 0, 5, 1 << 29})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 0, y_total, x_total, top_left);
                        for(index_t i_y = 0; i_y < y_total; i_y += kH)
                        {
                            // Like the pipeline, visit only the key tiles in the mask's range.
                            const auto [x_start, x_end] = mask.GetTileRangeAlongX(
                                i_y, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                            for(index_t i_x = x_start; i_x < x_end; i_x += kW)
                            {
                                const bool edge = mask.IsEdgeTileForValidRows(
                                    i_y, i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                                const bool old = mask.IsEdgeTile(
                                    i_y, i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                                ASSERT_TRUE(!edge || old) << "new edge where IsEdgeTile had none";
                                if(i_y + kH <= y_total)
                                    ASSERT_EQ(edge, old) << "full query tile differs";
                                narrowed += old && !edge;
                                if(edge)
                                    continue;
                                for(index_t r = i_y; r < std::min(i_y + kH, y_total); ++r)
                                    for(index_t c = i_x; c < i_x + kW; ++c)
                                        ASSERT_FALSE(mask.IsOutOfBound(r, c))
                                            << "skipped tile has a masked valid pixel y_total="
                                            << y_total << " x_total=" << x_total << " left=" << left
                                            << " right=" << right << " r=" << r << " c=" << c;
                            }
                        }
                    }
    EXPECT_GT(narrowed, 0u) << "the partial-tile case was not exercised";
}

// The scheduled TDM pipelines call IsEdgeTileForValidRows on whichever mask the codegen selects,
// including GenericAttentionMask (generate.py -m generic). That mask keeps the IsEdgeTile answer.
template <typename Mask>
void CheckGenericMaskEdgeTileForValidRows()
{
    using ck_tile::index_t;
    constexpr index_t kH   = 8;
    constexpr index_t kW   = 8;
    constexpr index_t kMax = std::numeric_limits<index_t>::max();
    for(index_t y_total = 1; y_total <= 40; y_total += 3)
        for(index_t x_total = 1; x_total <= 48; x_total += 5)
            for(index_t left : {-1, 0, 3, 17, kMax - 64, kMax})
                for(index_t right : {-1, 0, 5, kMax - 64, kMax})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 4, y_total, x_total, top_left);
                        for(index_t i_y = 0; i_y < y_total; i_y += kH)
                        {
                            const auto [x_start, x_end] = mask.GetTileRangeAlongX(
                                i_y, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                            for(index_t i_x = x_start; i_x < x_end; i_x += kW)
                                ASSERT_EQ(
                                    mask.IsEdgeTileForValidRows(
                                        i_y, i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{}),
                                    mask.IsEdgeTile(
                                        i_y, i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{}));
                            if constexpr(Mask::IsMasking)
                            {
                                for(index_t c = 0; c < x_total; ++c)
                                    if(!mask.IsOutOfBound(i_y, c))
                                    {
                                        ASSERT_GE(c, x_start);
                                        ASSERT_LT(c, x_end);
                                        ASSERT_FALSE(mask.IsOutOfSinkBound(i_y, c));
                                    }
                            }
                        }
                        for(index_t i_x = 0; i_x < x_total; i_x += kW)
                        {
                            const auto [y_start, y_end] = mask.GetTileRangeAlongY(
                                i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                            ASSERT_GE(y_start, 0);
                            ASSERT_GE(y_end, 0);
                            bool block_any_valid = false;
                            const index_t c_lim  = std::min(x_total, i_x + kW);
                            for(index_t r = 0; r < y_total; ++r)
                            {
                                bool any_valid = false;
                                for(index_t c = i_x; c < c_lim; ++c)
                                    any_valid = any_valid || !mask.IsOutOfBound(r, c);
                                if(any_valid)
                                {
                                    block_any_valid = true;
                                    ASSERT_GE(r, y_start);
                                    ASSERT_LT(r, y_end);
                                }
                            }
                            if constexpr(Mask::IsMasking)
                            {
                                if(!block_any_valid)
                                {
                                    ASSERT_GE(y_start, y_end)
                                        << "y_total=" << y_total << " x_total=" << x_total
                                        << " left=" << left << " right=" << right
                                        << " top_left=" << top_left << " i_x=" << i_x;
                                }
                            }
                        }
                        const auto [y_oob_start, y_oob_end] = mask.GetTileRangeAlongY(
                            x_total, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                        ASSERT_GE(y_oob_start, 0);
                        ASSERT_GE(y_oob_end, 0);
                    }

    // Unmasked IsEdgeTile near INT32_MAX must stay 64-bit, and sink > x_total must never unmask
    // padded key columns i_x >= x_total on host or device.
    if constexpr(!Mask::IsMasking)
    {
        const Mask huge_unmasked{0, 0, 0, kMax, kMax};
        EXPECT_TRUE(
            huge_unmasked.IsEdgeTile(0, kMax - 4, ck_tile::number<kH>{}, ck_tile::number<kW>{}));
        EXPECT_EQ(
            huge_unmasked.IsEdgeTile(0, kMax - 4, ck_tile::number<kH>{}, ck_tile::number<kW>{}),
            huge_unmasked.IsEdgeTileForValidRows(
                0, kMax - 4, ck_tile::number<kH>{}, ck_tile::number<kW>{}));
    }
    else
    {
        const auto wide_sink =
            ck_tile::make_generic_attention_mask_from_lr_window<Mask>(2, 8, 16, 12, 8, true);
        EXPECT_TRUE(wide_sink.IsOutOfSinkBound(4, 8));
        EXPECT_TRUE(wide_sink.IsOutOfSinkBound(4, 10));
    }
}

template <typename Mask>
void CheckRowRangeUnsignedMatchesIsOutOfBound()
{
    using ck_tile::index_t;
    for(index_t y_total = 1; y_total <= 40; y_total += 3)
        for(index_t x_total = 1; x_total <= 48; x_total += 5)
        {
            for(index_t left : {-1, 0, 3, 17})
                for(index_t right : {-1, 0, 5})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 0, y_total, x_total, top_left);
                        for(index_t r = 0; r < y_total + 9; ++r)
                        {
                            const auto range      = mask.GetRowRangeUnsigned(r);
                            const index_t x_start = range.at(ck_tile::number<0>{});
                            const uint32_t width  = range.at(ck_tile::number<1>{});
                            for(index_t c = 0; c < x_total + 9; ++c)
                                ASSERT_EQ(uint32_t(c) - uint32_t(x_start) >= width,
                                          mask.IsOutOfBound(r, c))
                                    << "y_total=" << y_total << " x_total=" << x_total
                                    << " left=" << left << " right=" << right << " r=" << r
                                    << " c=" << c;
                        }
                    }
            for(index_t y : {-3, -1, 0, 1, 5})
                for(index_t x : {-3, -1, 0, 1, 4})
                {
                    const Mask mask{y, x, 0, y_total, x_total};
                    for(index_t r = 0; r < y_total + 9; ++r)
                    {
                        const auto range      = mask.GetRowRangeUnsigned(r);
                        const index_t x_start = range.at(ck_tile::number<0>{});
                        const uint32_t width  = range.at(ck_tile::number<1>{});
                        for(index_t c = 0; c < x_total + 9; ++c)
                            ASSERT_EQ(uint32_t(c) - uint32_t(x_start) >= width,
                                      mask.IsOutOfBound(r, c))
                                << "y_total=" << y_total << " x_total=" << x_total << " y=" << y
                                << " x=" << x << " r=" << r << " c=" << c;
                    }
                }
        }
}

// The scheduled TDM pipeline masks an edge tile with the per-row range of GetRowRangeUnsigned;
// it must mark exactly the pixels IsOutOfBound marks, including rows at or beyond y_total and
// empty/shifted rows, for both SimplifiedGenericAttentionMask and GenericAttentionMask.
TEST(FmhaMask, RowRangeUnsignedMatchesIsOutOfBound)
{
    CheckRowRangeUnsignedMatchesIsOutOfBound<ck_tile::SimplifiedGenericAttentionMask<true>>();
    CheckRowRangeUnsignedMatchesIsOutOfBound<ck_tile::GenericAttentionMask<true, false>>();
    CheckRowRangeUnsignedMatchesIsOutOfBound<ck_tile::GenericAttentionMask<true, true>>();
}

TEST(FmhaMask, GenericMaskEdgeTileForValidRows)
{
    CheckGenericMaskEdgeTileForValidRows<ck_tile::GenericAttentionMask<false>>();
    CheckGenericMaskEdgeTileForValidRows<ck_tile::GenericAttentionMask<true, false>>();
    CheckGenericMaskEdgeTileForValidRows<ck_tile::GenericAttentionMask<true, true>>();
}

// IsOutOfBoundUnsignedStoredRowNonNegKey must equal IsOutOfBound on every stored row
// (0 <= row < y_total) and non-negative key column (c >= 0), including columns left of the
// sliding window and past x_total.
TEST(FmhaMask, OutOfBoundUnsignedStoredRow)
{
    using Mask = ck_tile::SimplifiedGenericAttentionMask<true>;
    using ck_tile::index_t;
    constexpr index_t kMax = std::numeric_limits<index_t>::max();
    for(index_t y_total = 1; y_total <= 40; y_total += 3)
        for(index_t x_total = 1; x_total <= 48; x_total += 5)
            for(index_t left : {-1, 0, 3, 17, kMax - 64, kMax})
                for(index_t right : {-1, 0, 5, kMax - 64, kMax})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 0, y_total, x_total, top_left);
                        for(index_t r = 0; r < y_total; ++r)
                            for(index_t c = 0; c < x_total + 8; ++c)
                            {
                                ASSERT_EQ(mask.IsOutOfBoundUnsignedStoredRowNonNegKey(r, c),
                                          mask.IsOutOfBound(r, c))
                                    << "y_total=" << y_total << " x_total=" << x_total
                                    << " left=" << left << " right=" << right << " r=" << r
                                    << " c=" << c;
                            }
                    }
}

// GetInteriorTileRangeForValidRows must match !IsEdgeTileForValidRows on every visited key tile
// using the pipeline's unsigned range check, and must not overflow signed 32-bit arithmetic on
// large finite window_size_left / window_size_right values.
TEST(FmhaMask, InteriorTileRangeForValidRows)
{
    using Mask = ck_tile::SimplifiedGenericAttentionMask<true>;
    using ck_tile::index_t;
    constexpr index_t kH      = 8;
    constexpr index_t kW      = 8;
    constexpr index_t kMax    = std::numeric_limits<index_t>::max();
    std::size_t interior_hits = 0;
    for(index_t y_total : {1, 13, 40, 128})
        for(index_t x_total : {1, 16, 46, 128})
            for(index_t left : {-1, 0, 3, 17, kMax / 2, kMax - 64, kMax})
                for(index_t right : {-1, 0, 5, 1 << 29, kMax - 64, kMax})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 0, y_total, x_total, top_left);
                        for(index_t i_y = 0; i_y < y_total; i_y += kH)
                        {
                            const auto interior = mask.GetInteriorTileRangeForValidRows(
                                i_y, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                            const index_t first = interior.at(ck_tile::number<0>{});
                            const index_t width = interior.at(ck_tile::number<1>{});
                            ASSERT_GE(first, 0);
                            ASSERT_GE(width, 0);
                            const auto [x_start, x_end] = mask.GetTileRangeAlongX(
                                i_y, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                            for(index_t i_x = x_start; i_x < x_end; i_x += kW)
                            {
                                const bool fast_edge = (static_cast<std::uint32_t>(i_x) -
                                                        static_cast<std::uint32_t>(first)) >=
                                                       static_cast<std::uint32_t>(width);
                                const bool ref_edge = mask.IsEdgeTileForValidRows(
                                    i_y, i_x, ck_tile::number<kH>{}, ck_tile::number<kW>{});
                                ASSERT_EQ(fast_edge, ref_edge)
                                    << "y_total=" << y_total << " x_total=" << x_total
                                    << " left=" << left << " right=" << right
                                    << " top_left=" << top_left << " i_y=" << i_y << " i_x=" << i_x
                                    << " first=" << first << " width=" << width;
                                interior_hits += !fast_edge;
                            }
                        }
                    }
    EXPECT_GT(interior_hits, 0u);
}

TEST(FmhaMask, TileRangeAlongYAndSplitSinkNearInt32Max)
{
    using Mask = ck_tile::SimplifiedGenericAttentionMask<true>;
    using ck_tile::index_t;
    constexpr index_t kYTile = 16;
    constexpr index_t kXTile = 128;
    constexpr index_t kMax   = std::numeric_limits<index_t>::max();
    for(index_t y_total : {1, 19, 64})
        for(index_t x_total : {1, 33, 256})
            for(index_t left : {-1, 0, 17, kMax - 64, kMax})
                for(index_t right : {-1, 0, 17, kMax - 64, kMax})
                    for(bool top_left : {true, false})
                    {
                        const auto mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                            left, right, 0, y_total, x_total, top_left);
                        for(index_t i_x = 0; i_x < x_total; i_x += kXTile)
                        {
                            const auto [y_start, y_end] = mask.GetTileRangeAlongY(
                                i_x, ck_tile::number<kYTile>{}, ck_tile::number<kXTile>{});
                            ASSERT_GE(y_start, 0);
                            ASSERT_GE(y_end, 0);
                            bool block_any_valid = false;
                            for(index_t r = 0; r < y_total; ++r)
                            {
                                bool any_valid      = false;
                                const index_t c_lim = std::min(x_total, i_x + kXTile);
                                for(index_t c = i_x; c < c_lim; ++c)
                                    any_valid = any_valid || !mask.IsOutOfBound(r, c);
                                if(any_valid)
                                {
                                    block_any_valid = true;
                                    EXPECT_GE(r, y_start);
                                    EXPECT_LT(r, y_end);
                                }
                            }
                            if(!block_any_valid)
                            {
                                EXPECT_GE(y_start, y_end)
                                    << "y_total=" << y_total << " x_total=" << x_total
                                    << " left=" << left << " right=" << right
                                    << " top_left=" << top_left << " i_x=" << i_x;
                            }
                        }
                    }

    // Direct extreme negative window y: x_start in GetTileRangeAlongX and 3-arg
    // GetSinkTileRangeAlongX must clamp to INT32_MAX rather than wrapping negative.
    const Mask neg_y_mask{-(1 << 30), kMax, 16, kMax, kMax};
    const auto [xs_clamp, xe_clamp] =
        neg_y_mask.GetTileRangeAlongX(kMax - 16, ck_tile::number<16>{}, ck_tile::number<128>{});
    EXPECT_EQ(xs_clamp, kMax);
    EXPECT_EQ(xe_clamp, kMax);
    const auto [sink_c, s_clamp, e_clamp] =
        neg_y_mask.GetSinkTileRangeAlongX(kMax - 16, ck_tile::number<16>{}, ck_tile::number<128>{});
    EXPECT_EQ(sink_c, 128);
    EXPECT_EQ(s_clamp, kMax);
    EXPECT_EQ(e_clamp, kMax);

    // 5-arg GetSinkTileRangeAlongX must not overflow 32-bit signed arithmetic on large
    // sink/x_total.
    const auto sink_mask = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
        0, 100, 2147483600, 2147483632, kMax, true);
    const auto [sink_off, s0, e0] = sink_mask.GetSinkTileRangeAlongX(
        2147483616, ck_tile::number<16>{}, ck_tile::number<100>{}, 4, 3);
    EXPECT_EQ(sink_off, 2147483600);
    EXPECT_EQ(s0, 2147483600);
    EXPECT_EQ(e0, kMax);

    const ck_tile::SimplifiedGenericAttentionMask<false> huge_unmasked{kMax, kMax};
    EXPECT_TRUE(
        huge_unmasked.IsEdgeTile(0, kMax - 4, ck_tile::number<16>{}, ck_tile::number<128>{}));
    EXPECT_EQ(huge_unmasked.IsEdgeTile(0, kMax - 4, ck_tile::number<16>{}, ck_tile::number<128>{}),
              huge_unmasked.IsEdgeTileForValidRows(
                  0, kMax - 4, ck_tile::number<16>{}, ck_tile::number<128>{}));
}


struct DeviceMaskCase
{
    ck_tile::SimplifiedGenericAttentionMask<true> mask;
    ck_tile::index_t y_total;
    ck_tile::index_t i_y;
    ck_tile::index_t i_x;
    ck_tile::index_t valid_rows;
};

struct DeviceMaskOut
{
    uint8_t is_edge;
    uint8_t is_edge_valid;
    uint8_t is_oob;
    uint8_t is_oob_sink;
    uint8_t is_oob_unsigned;
    uint8_t is_oob_row_range;
    uint8_t is_oob_nonneg;
    ck_tile::index_t interior_first;
    ck_tile::index_t interior_width;
};

template <bool IsLocal>
struct GenericDeviceMaskCase
{
    ck_tile::GenericAttentionMask<true, IsLocal> mask;
    ck_tile::index_t i_y;
    ck_tile::index_t i_x;
};

struct GenericDeviceMaskOut
{
    uint8_t is_oob;
    uint8_t is_oob_sink;
};

__global__ void EvalDeviceMaskKernel(const DeviceMaskCase* cases, DeviceMaskOut* out, int n)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(idx >= n)
        return;
    const auto c     = cases[idx];
    const auto& mask = c.mask;
    const bool stored_nonneg = (c.i_y >= 0 && c.i_y < c.y_total && c.i_x >= 0);
    const auto [first, width] =
        stored_nonneg
            ? mask.GetInteriorTileRangeForValidRows(c.i_y, c.valid_rows, ck_tile::number<64>{})
            : ck_tile::make_tuple(ck_tile::index_t{0}, ck_tile::index_t{0});
    out[idx].is_edge = static_cast<uint8_t>(
        mask.IsEdgeTile(c.i_y, c.i_x, ck_tile::number<128>{}, ck_tile::number<64>{}));
    out[idx].is_edge_valid = static_cast<uint8_t>(
        stored_nonneg
            ? mask.IsEdgeTileForValidRows(c.i_y, c.i_x, c.valid_rows, ck_tile::number<64>{})
            : false);
    // Call mask.IsOutOfBound unconditionally into its own output field so the
    // __HIP_DEVICE_COMPILE__ 32-bit branch is exercised on every single case.
    out[idx].is_oob          = static_cast<uint8_t>(mask.IsOutOfBound(c.i_y, c.i_x));
    out[idx].is_oob_sink     = static_cast<uint8_t>(mask.IsOutOfSinkBound(c.i_y, c.i_x));
    out[idx].is_oob_unsigned = static_cast<uint8_t>(mask.IsOutOfBoundUnsigned(c.i_y, c.i_x));
    const auto [rr_start, rr_width] = mask.GetRowRangeUnsigned(c.i_y);
    out[idx].is_oob_row_range =
        static_cast<uint8_t>(static_cast<uint32_t>(c.i_x) - static_cast<uint32_t>(rr_start) >=
                             rr_width);
    out[idx].is_oob_nonneg =
        stored_nonneg ? static_cast<uint8_t>(mask.IsOutOfBoundUnsignedStoredRowNonNegKey(c.i_y, c.i_x))
                      : uint8_t{2};
    out[idx].interior_first = first;
    out[idx].interior_width = width;
}

template <bool IsLocal>
__global__ void EvalGenericDeviceMaskKernel(const GenericDeviceMaskCase<IsLocal>* cases,
                                            GenericDeviceMaskOut* out,
                                            int n)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if(idx >= n)
        return;
    const auto c         = cases[idx];
    out[idx].is_oob      = static_cast<uint8_t>(c.mask.IsOutOfBound(c.i_y, c.i_x));
    out[idx].is_oob_sink = static_cast<uint8_t>(c.mask.IsOutOfSinkBound(c.i_y, c.i_x));
}

// Explicit 64-bit host reference for IsOutOfSinkBound (SimplifiedGenericAttentionMask uses 32-bit
// arithmetic on host as well, so checking against a 64-bit oracle catches any 32-bit overflow).
bool Host64BitIsOutOfSinkBound(ck_tile::index_t y,
                               ck_tile::index_t x,
                               ck_tile::index_t y_total,
                               ck_tile::index_t x_total,
                               ck_tile::index_t sink,
                               ck_tile::index_t i_y,
                               ck_tile::index_t i_x,
                               bool is_local,
                               bool check_y_oob)
{
    const int64_t x_start = static_cast<int64_t>(i_y) - static_cast<int64_t>(y) + 1;
    const int64_t x_end =
        std::min<int64_t>(static_cast<int64_t>(i_y) + static_cast<int64_t>(x),
                          static_cast<int64_t>(x_total));
    const bool in_sink = (static_cast<int64_t>(i_x) < static_cast<int64_t>(sink)) &&
                         (static_cast<int64_t>(i_x) < x_end) &&
                         (static_cast<int64_t>(y) < static_cast<int64_t>(y_total)) &&
                         (static_cast<int64_t>(i_y) < static_cast<int64_t>(x_total));
    if(in_sink)
        return false;
    if(is_local)
        return check_y_oob
                   ? (static_cast<int64_t>(i_x) < x_start || static_cast<int64_t>(i_x) >= x_end ||
                      static_cast<int64_t>(i_y) >= static_cast<int64_t>(y_total))
                   : (static_cast<int64_t>(i_x) < x_start || static_cast<int64_t>(i_x) >= x_end);
    return static_cast<int64_t>(i_x) >= x_end ||
           static_cast<int64_t>(i_y) >= static_cast<int64_t>(y_total);
}

template <bool IsLocal>
void VerifyGenericDeviceMaskMatchesHost64Bit()
{
    using Mask             = ck_tile::GenericAttentionMask<true, IsLocal>;
    using ck_tile::index_t;
    constexpr index_t kMax = std::numeric_limits<index_t>::max();
    std::vector<GenericDeviceMaskCase<IsLocal>> cases;
    for(index_t y_total : {1, 37, 128, 512})
        for(index_t x_total : {8, 64, 512, 4096})
            for(index_t left : {-1, 0, 64, 1 << 29, kMax - 64, kMax})
                for(index_t right : {-1, 0, 64, 1 << 29, kMax - 64, kMax})
                    for(index_t sink : {0, 4, 16})
                        for(bool top_left : {true, false})
                        {
                            const auto m =
                                ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                                    left, right, sink, y_total, x_total, top_left);
                            for(index_t i_y :
                                {index_t{0}, std::max<index_t>(0, y_total - 1), y_total, y_total + 4})
                                for(index_t i_x :
                                    {index_t{-1}, index_t{0}, x_total / 2, x_total, x_total + 4})
                                    cases.push_back(GenericDeviceMaskCase<IsLocal>{m, i_y, i_x});
                        }
    cases.push_back(
        GenericDeviceMaskCase<IsLocal>{Mask{kMax - 8, kMax - 8, 0, kMax, kMax}, 0, kMax - 64});
    // Direct 32-bit wrap probes: i_y + x > INT32_MAX with bounded x_total = 512 so naive
    // min(i_y + x, x_total) wraps negative while min(i_y + min(x, x_total), x_total) stays exact.
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 16, 128});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 16, 512});
    cases.push_back(
        GenericDeviceMaskCase<IsLocal>{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 512, 128});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{16, kMax - 8, 8, 512, 512}, 32, 4});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{16, kMax - 8, 8, 512, 512}, 32, 20});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{16, 16, 32, 16, 8}, 4, 8});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{16, 16, 32, 16, 8}, 4, 10});
    cases.push_back(GenericDeviceMaskCase<IsLocal>{Mask{16, 16, 32, 16, 8}, 16, 2});

    const int n = static_cast<int>(cases.size());
    GenericDeviceMaskCase<IsLocal>* d_cases = nullptr;
    GenericDeviceMaskOut* d_out             = nullptr;
    ASSERT_EQ(hipMalloc(&d_cases, cases.size() * sizeof(GenericDeviceMaskCase<IsLocal>)),
              hipSuccess);
    ASSERT_EQ(hipMalloc(&d_out, cases.size() * sizeof(GenericDeviceMaskOut)), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_cases,
                        cases.data(),
                        cases.size() * sizeof(GenericDeviceMaskCase<IsLocal>),
                        hipMemcpyHostToDevice),
              hipSuccess);
    hipLaunchKernelGGL(EvalGenericDeviceMaskKernel<IsLocal>,
                       dim3((n + 63) / 64),
                       dim3(64),
                       0,
                       nullptr,
                       d_cases,
                       d_out,
                       n);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    std::vector<GenericDeviceMaskOut> h_out(cases.size());
    ASSERT_EQ(hipMemcpy(h_out.data(),
                        d_out,
                        cases.size() * sizeof(GenericDeviceMaskOut),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(hipFree(d_cases), hipSuccess);
    EXPECT_EQ(hipFree(d_out), hipSuccess);

    for(int i = 0; i < n; ++i)
    {
        const auto c  = cases[i];
        const auto& m = c.mask;
        ASSERT_EQ(h_out[i].is_oob != 0, m.IsOutOfBound(c.i_y, c.i_x))
            << "GenericAttentionMask<true," << IsLocal << "> case " << i;
        ASSERT_EQ(h_out[i].is_oob_sink != 0,
                  Host64BitIsOutOfSinkBound(m.GetWindowY(),
                                            m.GetWindowX(),
                                            m.GetYTotal(),
                                            m.GetXTotal(),
                                            m.GetSink(),
                                            c.i_y,
                                            c.i_x,
                                            IsLocal,
                                            !IsLocal))
            << "GenericAttentionMask<true," << IsLocal << "> sink case " << i;
    }
}

// Exercises all __HIP_DEVICE_COMPILE__ 32-bit overflow-safe mask paths on GPU for both
// SimplifiedGenericAttentionMask<true> (IsOutOfBound, IsOutOfSinkBound, IsOutOfBoundUnsigned,
// GetRowRangeUnsigned, IsOutOfBoundUnsignedStoredRowNonNegKey) and
// GenericAttentionMask<true, true/false>, including i_y + x > INT32_MAX wrap cases with bounded
// x_total, i_y >= y_total, i_x < 0, and sink > x_total, against 64-bit host references.
TEST(FmhaMask, Device32BitFormulaMatchesHost64Bit)
{
    int dev_count = 0;
    const auto st = hipGetDeviceCount(&dev_count);
    if(st == hipErrorNoDevice || (st == hipSuccess && dev_count == 0))
        GTEST_SKIP() << "No HIP device available";
    ASSERT_EQ(st, hipSuccess);

    using Mask             = ck_tile::SimplifiedGenericAttentionMask<true>;
    using ck_tile::index_t;
    constexpr index_t kMax = std::numeric_limits<index_t>::max();
    std::vector<DeviceMaskCase> cases;
    for(index_t y_total : {1, 37, 128, 512})
        for(index_t x_total : {8, 64, 512, 4096})
            for(index_t left : {-1, 0, 64, 1 << 29, kMax - 64, kMax})
                for(index_t right : {-1, 0, 64, 1 << 29, kMax - 64, kMax})
                    for(index_t sink : {0, 4, 16})
                        for(bool top_left : {true, false})
                        {
                            const auto m = ck_tile::make_generic_attention_mask_from_lr_window<Mask>(
                                left, right, sink, y_total, x_total, top_left);
                            for(index_t i_y :
                                {index_t{0}, std::max<index_t>(0, y_total - 1), y_total, y_total + 4})
                                for(index_t i_x :
                                    {index_t{-1}, index_t{0}, x_total / 2, x_total, x_total + 4})
                                    cases.push_back(DeviceMaskCase{
                                        m,
                                        y_total,
                                        i_y,
                                        i_x,
                                        i_y < y_total ? std::min<index_t>(128, y_total - i_y)
                                                      : index_t{0}});
                        }
    // Probe extreme INT32_MAX-adjacent coordinates, genuine i_y + x > INT32_MAX wrap cases with
    // bounded x_total = 512 (including sink rescue under wrap), and sink > x_total.
    cases.push_back(
        DeviceMaskCase{Mask{kMax - 8, kMax - 8, 0, kMax, kMax}, kMax, 0, kMax - 64, 128});
    cases.push_back(DeviceMaskCase{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 512, 16, 128, 128});
    cases.push_back(DeviceMaskCase{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 512, 16, 512, 128});
    cases.push_back(DeviceMaskCase{Mask{kMax - 8, kMax - 8, 0, 512, 512}, 512, 512, 128, 0});
    cases.push_back(DeviceMaskCase{Mask{16, kMax - 8, 8, 512, 512}, 512, 32, 4, 128});
    cases.push_back(DeviceMaskCase{Mask{16, kMax - 8, 8, 512, 512}, 512, 32, 20, 128});
    cases.push_back(DeviceMaskCase{Mask{16, 16, 32, 16, 8}, 16, 4, 8, 12});
    cases.push_back(DeviceMaskCase{Mask{16, 16, 32, 16, 8}, 16, 4, 10, 12});
    cases.push_back(DeviceMaskCase{Mask{16, 16, 32, 16, 8}, 16, 16, 2, 0});

    const int n = static_cast<int>(cases.size());
    DeviceMaskCase* d_cases = nullptr;
    DeviceMaskOut* d_out    = nullptr;
    ASSERT_EQ(hipMalloc(&d_cases, cases.size() * sizeof(DeviceMaskCase)), hipSuccess);
    ASSERT_EQ(hipMalloc(&d_out, cases.size() * sizeof(DeviceMaskOut)), hipSuccess);
    ASSERT_EQ(hipMemcpy(d_cases, cases.data(), cases.size() * sizeof(DeviceMaskCase), hipMemcpyHostToDevice),
              hipSuccess);
    hipLaunchKernelGGL(EvalDeviceMaskKernel, dim3((n + 63) / 64), dim3(64), 0, nullptr, d_cases, d_out, n);
    ASSERT_EQ(hipGetLastError(), hipSuccess);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    std::vector<DeviceMaskOut> h_out(cases.size());
    ASSERT_EQ(hipMemcpy(h_out.data(), d_out, cases.size() * sizeof(DeviceMaskOut), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(hipFree(d_cases), hipSuccess);
    EXPECT_EQ(hipFree(d_out), hipSuccess);

    for(int i = 0; i < n; ++i)
    {
        const auto c             = cases[i];
        const auto& m            = c.mask;
        const bool stored_nonneg = (c.i_y >= 0 && c.i_y < c.y_total && c.i_x >= 0);
        ASSERT_EQ(h_out[i].is_edge != 0,
                  m.IsEdgeTile(c.i_y, c.i_x, ck_tile::number<128>{}, ck_tile::number<64>{}))
            << "case " << i;
        const bool host_oob = m.IsOutOfBound(c.i_y, c.i_x);
        ASSERT_EQ(h_out[i].is_oob != 0, host_oob) << "case " << i;
        ASSERT_EQ(h_out[i].is_oob_unsigned != 0, host_oob) << "case " << i;
        ASSERT_EQ(h_out[i].is_oob_row_range != 0, host_oob) << "case " << i;
        ASSERT_EQ(h_out[i].is_oob_sink != 0,
                  Host64BitIsOutOfSinkBound(m.GetWindowY(),
                                            m.GetWindowX(),
                                            m.GetYTotal(),
                                            m.GetXTotal(),
                                            m.GetSink(),
                                            c.i_y,
                                            c.i_x,
                                            true,
                                            true))
            << "case " << i;
        if(stored_nonneg)
        {
            const auto [h_first, h_width] =
                m.GetInteriorTileRangeForValidRows(c.i_y, c.valid_rows, ck_tile::number<64>{});
            ASSERT_EQ(h_out[i].is_edge_valid != 0,
                      m.IsEdgeTileForValidRows(c.i_y, c.i_x, c.valid_rows, ck_tile::number<64>{}))
                << "case " << i;
            ASSERT_EQ(h_out[i].is_oob_nonneg != 0, m.IsOutOfBound(c.i_y, c.i_x)) << "case " << i;
            ASSERT_EQ(h_out[i].interior_first, h_first) << "case " << i;
            ASSERT_EQ(h_out[i].interior_width, h_width) << "case " << i;
        }
        else
        {
            ASSERT_EQ(h_out[i].is_oob_nonneg, uint8_t{2}) << "case " << i;
        }
    }

    VerifyGenericDeviceMaskMatchesHost64Bit<true>();
    VerifyGenericDeviceMaskMatchesHost64Bit<false>();
}

} // namespace
