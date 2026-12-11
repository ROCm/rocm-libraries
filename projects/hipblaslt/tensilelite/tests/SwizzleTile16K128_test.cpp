// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The TensileLite client stages a pre-shuffled fp6 operand in the Tile16K128 layout the
// gfx950 subtile kernels read: for each 128-K step, every 16-row tile in turn, each 1536 B,
// its first-16-byte plane then its last-8-byte plane in MFMA lane order.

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
}

TEST(SwizzleTile16K128, OffsetsByHand)
{
    // 32 rows: two tiles per K step, 1536 B each; the c1 plane starts 1 KB into a tile.
    EXPECT_EQ(detail::tile16K128Offset(0, 0, 0, 32), 0u);
    EXPECT_EQ(detail::tile16K128Offset(1, 0, 0, 32), 16u); // next lane
    EXPECT_EQ(detail::tile16K128Offset(0, 1, 0, 32), 256u); // K group 1 -> lane 16
    EXPECT_EQ(detail::tile16K128Offset(0, 0, 15, 32), 15u);
    EXPECT_EQ(detail::tile16K128Offset(0, 0, 16, 32), 1024u); // first c1 byte
    EXPECT_EQ(detail::tile16K128Offset(1, 0, 16, 32), 1024u + 8u);
    EXPECT_EQ(detail::tile16K128Offset(16, 0, 0, 32), 1536u); // next tile, same K step
    EXPECT_EQ(detail::tile16K128Offset(0, 4, 0, 32), 2u * 1536u); // next K step, all rows first
    EXPECT_EQ(detail::tile16K128Offset(16, 4, 23, 32), 3u * 1536u + 1024u + 7u);
}

TEST(SwizzleTile16K128, KStepOfAnyRunOfTilesIsContiguous)
{
    // Rows [r0, r0 + 48) of K step 1 of a 320-row operand: one range of 48 * 96 bytes.
    const size_t         rows = 320, r0 = 96, n = 48;
    std::vector<uint8_t> hit(rows * 96, 0);
    for(size_t r = r0; r < r0 + n; ++r)
        for(size_t g = 4; g < 8; ++g)
            for(size_t j = 0; j < 24; ++j)
                hit.at(detail::tile16K128Offset(r, g, j, rows) - rows * 96) += 1;
    for(size_t b = 0; b < hit.size(); ++b)
        EXPECT_EQ(hit[b], (b >= r0 * 96 && b < (r0 + n) * 96) ? 1 : 0) << b;
}

TEST(SwizzleTile16K128, StagedPerBatchWithLeadingDimension)
{
    const size_t     k = 256, rows = 48, ld = 288, batches = 2, bs = rows * ld + 64;
    TensorDescriptor desc("a", rocisa::DataType::Float6, {k, rows, batches}, {1, ld, bs});
    const auto       src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 5);

    auto staged = detail::stageTile16K128Fp6(desc, src.data());
    ASSERT_EQ(staged.getNumBytes(), src.size());
    for(size_t b = 0; b < batches; ++b)
    {
        const size_t off = b * bs * 6 / 8;
        for(size_t r = 0; r < rows; ++r)
            for(size_t g = 0; g < k / 32; ++g)
                for(size_t j = 0; j < 24; ++j)
                    ASSERT_EQ(staged.as<uint8_t>()[off + detail::tile16K128Offset(r, g, j, rows)],
                              src[off + r * ld * 6 / 8 + g * 24 + j])
                        << "batch " << b << " row " << r << " group " << g << " byte " << j;
    }
}

TEST(SwizzleTile16K128, ShapeChecks)
{
    TensorDescriptor badRows("a", rocisa::DataType::Float6, {128, 40}, {1, 128});
    TensorDescriptor badK("a", rocisa::DataType::Float6, {96, 32}, {1, 96});
    std::vector<uint8_t> src(128 * 40);
    EXPECT_THROW(detail::stageTile16K128Fp6(badRows, src.data()), std::invalid_argument);
    EXPECT_THROW(detail::stageTile16K128Fp6(badK, src.data()), std::invalid_argument);
}

TEST(SwizzleTile16K128, AllocatesNoExtra)
{
    TensorDescriptor desc("a", rocisa::DataType::BFloat6, {256, 48}, {1, 256});
    EXPECT_EQ(detail::swizzledTensorNumAllocatedElements(desc, true), desc.totalAllocatedElements());
}
