// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The TensileLite client stages a pre-shuffled fp6 operand in the block order of the
// kernel's Fp6PreShuffle: blocks of one 16-row tile's 128-K step, 1536 B each, the step's
// first-16-byte plane then its last-8-byte plane in MFMA lane order, either every tile of
// a K step in turn (Tile16K128) or every K step of a 16-row panel in turn (Panel16K128).

#include <gtest/gtest.h>

#include <Tensile/DataTypes.hpp>
#include <Tensile/TensorDescriptor.hpp>

#include "SwizzleStaging.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace TensileLite;
namespace detail = TensileLite::Client::detail;
using Layout     = detail::Fp6PreShuffle;

namespace
{
    std::vector<uint8_t> pattern(size_t n, uint32_t seed)
    {
        std::vector<uint8_t> v(n);
        uint32_t             x = seed;
        for(auto& b : v)
        {
            x = x * 1664525u + 1013904223u;
            b = uint8_t(x >> 24);
        }
        return v;
    }

    size_t tile16(size_t row, size_t kGroup, size_t j, size_t rows)
    {
        return detail::preShuffledFp6Offset(Layout::Tile16K128, row, kGroup, j, rows, 256);
    }

    size_t panel16(size_t row, size_t kGroup, size_t j, size_t k)
    {
        return detail::preShuffledFp6Offset(Layout::Panel16K128, row, kGroup, j, 32, k);
    }
}

TEST(SwizzleFp6PreShuffle, Tile16K128OffsetsByHand)
{
    // 32 rows: two tiles per K step, 1536 B each; the c1 plane starts 1 KB into a tile.
    EXPECT_EQ(tile16(0, 0, 0, 32), 0u);
    EXPECT_EQ(tile16(1, 0, 0, 32), 16u); // next lane
    EXPECT_EQ(tile16(0, 1, 0, 32), 256u); // K group 1 -> lane 16
    EXPECT_EQ(tile16(0, 0, 15, 32), 15u);
    EXPECT_EQ(tile16(0, 0, 16, 32), 1024u); // first c1 byte
    EXPECT_EQ(tile16(1, 0, 16, 32), 1024u + 8u);
    EXPECT_EQ(tile16(16, 0, 0, 32), 1536u); // next tile, same K step
    EXPECT_EQ(tile16(0, 4, 0, 32), 2u * 1536u); // next K step, all rows first
    EXPECT_EQ(tile16(16, 4, 23, 32), 3u * 1536u + 1024u + 7u);
}

TEST(SwizzleFp6PreShuffle, Panel16K128OffsetsByHand)
{
    // K = 256: two K steps per panel, 1536 B each; the c1 plane starts 1 KB into a block.
    EXPECT_EQ(panel16(0, 0, 0, 256), 0u);
    EXPECT_EQ(panel16(1, 0, 0, 256), 16u); // next lane
    EXPECT_EQ(panel16(0, 1, 0, 256), 256u); // K group 1 -> lane 16
    EXPECT_EQ(panel16(0, 0, 15, 256), 15u);
    EXPECT_EQ(panel16(0, 0, 16, 256), 1024u); // first c1 byte
    EXPECT_EQ(panel16(1, 0, 16, 256), 1024u + 8u);
    EXPECT_EQ(panel16(0, 4, 0, 256), 1536u); // next K step, same panel
    EXPECT_EQ(panel16(16, 0, 0, 256), 2u * 1536u); // next panel
    EXPECT_EQ(panel16(16, 4, 23, 256), 3u * 1536u + 1024u + 7u);
}

TEST(SwizzleFp6PreShuffle, Tile16K128KStepOfAnyRunOfTilesIsContiguous)
{
    // Rows [r0, r0 + 48) of K step 1 of a 320-row operand: one range of 48 * 96 bytes.
    const size_t         rows = 320, r0 = 96, n = 48;
    std::vector<uint8_t> hit(rows * 96, 0);
    for(size_t r = r0; r < r0 + n; ++r)
        for(size_t g = 4; g < 8; ++g)
            for(size_t j = 0; j < 24; ++j)
                hit.at(tile16(r, g, j, rows) - rows * 96) += 1;
    for(size_t b = 0; b < hit.size(); ++b)
        EXPECT_EQ(hit[b], (b >= r0 * 96 && b < (r0 + n) * 96) ? 1 : 0) << b;
}

TEST(SwizzleFp6PreShuffle, Panel16K128PanelIsContiguous)
{
    // Panel 2 of a 512-K operand: one range of 12 * K bytes.
    const size_t         k = 512, panel = 2;
    std::vector<uint8_t> hit(12 * k, 0);
    for(size_t r = panel * 16; r < panel * 16 + 16; ++r)
        for(size_t g = 0; g < k / 32; ++g)
            for(size_t j = 0; j < 24; ++j)
                hit.at(panel16(r, g, j, k) - panel * 12 * k) += 1;
    for(size_t b = 0; b < hit.size(); ++b)
        EXPECT_EQ(hit[b], 1) << b;
}

TEST(SwizzleFp6PreShuffle, StagedPerBatchWithLeadingDimension)
{
    const size_t     k = 256, rows = 48, ld = 288, batches = 2, bs = rows * ld + 64;
    TensorDescriptor desc("a", rocisa::DataType::Float6, {k, rows, batches}, {1, ld, bs});
    const auto       src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 5);

    for(auto layout : {Layout::Tile16K128, Layout::Panel16K128})
    {
        auto staged = detail::stagePreShuffledFp6(desc, src.data(), layout);
        ASSERT_EQ(staged.getNumBytes(), src.size());
        for(size_t b = 0; b < batches; ++b)
        {
            const size_t off = b * bs * 6 / 8;
            for(size_t r = 0; r < rows; ++r)
                for(size_t g = 0; g < k / 32; ++g)
                    for(size_t j = 0; j < 24; ++j)
                        ASSERT_EQ(staged.as<uint8_t>()[off
                                                       + detail::preShuffledFp6Offset(
                                                           layout, r, g, j, rows, k)],
                                  src[off + r * ld * 6 / 8 + g * 24 + j])
                            << "layout " << static_cast<int>(layout) << " batch " << b
                            << " row " << r << " group " << g << " byte " << j;
        }
    }
}

TEST(SwizzleFp6PreShuffle, ShapeChecks)
{
    TensorDescriptor     badRows("a", rocisa::DataType::Float6, {128, 40}, {1, 128});
    TensorDescriptor     badK("a", rocisa::DataType::Float6, {96, 32}, {1, 96});
    std::vector<uint8_t> src(128 * 40);
    for(auto layout : {Layout::Tile16K128, Layout::Panel16K128})
    {
        EXPECT_THROW(detail::stagePreShuffledFp6(badRows, src.data(), layout),
                     std::invalid_argument);
        EXPECT_THROW(detail::stagePreShuffledFp6(badK, src.data(), layout), std::invalid_argument);
    }
}

TEST(SwizzleFp6PreShuffle, Col256R128MatchesHipblasltOrder)
{
    // hipblaslt.h HIPBLASLT_ORDER_COL256_R128_EXT, the operand's rows as its columns c and its
    // K as its rows: o = 64 * ((c % 256) / 16) + 16 * kg + c % 16 in tile
    // (c / 256) * (K / 128) + K / 128 of 24576 B, c0 at 16 * o and c1 at 16384 + 8 * o.
    const size_t k = 384, rows = 512;
    for(size_t c = 0; c < rows; ++c)
        for(size_t g = 0; g < k / 32; ++g)
            for(size_t j = 0; j < 24; ++j)
            {
                const size_t kg    = g % 4;
                const size_t o     = 64 * ((c % 256) / 16) + 16 * kg + c % 16;
                const size_t start = ((c / 256) * (k / 128) + g / 4) * 24576;
                const size_t want  = j < 16 ? start + 16 * o + j : start + 16384 + 8 * o + (j - 16);
                ASSERT_EQ(detail::preShuffledFp6Offset(Layout::Col256R128, c, g, j, rows, k), want)
                    << "row " << c << " group " << g << " byte " << j;
            }
}

TEST(SwizzleFp6PreShuffle, Col256R128Staged)
{
    const size_t     k = 256, rows = 512, ld = 320;
    TensorDescriptor desc("a", rocisa::DataType::Float6, {k, rows}, {1, ld});
    const auto       src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 9);

    auto staged = detail::stagePreShuffledFp6(desc, src.data(), Layout::Col256R128);
    ASSERT_EQ(staged.getNumBytes(), src.size());
    for(size_t r = 0; r < rows; ++r)
        for(size_t g = 0; g < k / 32; ++g)
            for(size_t j = 0; j < 24; ++j)
                ASSERT_EQ(staged.as<uint8_t>()[detail::preShuffledFp6Offset(
                              Layout::Col256R128, r, g, j, rows, k)],
                          src[r * ld * 6 / 8 + g * 24 + j])
                    << "row " << r << " group " << g << " byte " << j;
}

TEST(SwizzleFp6PreShuffle, Col256R128NeedsWholeBlocks)
{
    TensorDescriptor     rows48("a", rocisa::DataType::Float6, {128, 48}, {1, 128});
    std::vector<uint8_t> src(128 * 48);
    EXPECT_TRUE(detail::canPreShuffleFp6(rows48, Layout::Panel16K128));
    EXPECT_FALSE(detail::canPreShuffleFp6(rows48, Layout::Col256R128));
    EXPECT_THROW(detail::stagePreShuffledFp6(rows48, src.data(), Layout::Col256R128),
                 std::invalid_argument);
}

TEST(SwizzleFp6PreShuffle, AllocatesNoExtra)
{
    TensorDescriptor desc("a", rocisa::DataType::BFloat6, {256, 48}, {1, 256});
    EXPECT_EQ(detail::swizzledTensorNumAllocatedElements(desc, true), desc.totalAllocatedElements());
}
