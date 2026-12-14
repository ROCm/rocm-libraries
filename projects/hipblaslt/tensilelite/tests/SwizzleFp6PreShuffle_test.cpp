// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The TensileLite client stages a pre-shuffled fp6 operand in the layout the gfx950
// subtile kernels read: for each 16-row panel, its 128-K steps in turn, each 1536 B,
// the step's first-16-byte plane then its last-8-byte plane in MFMA lane order.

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

TEST(SwizzleFp6PreShuffle, OffsetsByHand)
{
    // K = 256: two K steps per panel, 1536 B each; the c1 plane starts 1 KB into a block.
    EXPECT_EQ(detail::preShuffledFp6Offset(0, 0, 0, 256), 0u);
    EXPECT_EQ(detail::preShuffledFp6Offset(1, 0, 0, 256), 16u); // next lane
    EXPECT_EQ(detail::preShuffledFp6Offset(0, 1, 0, 256), 256u); // K group 1 -> lane 16
    EXPECT_EQ(detail::preShuffledFp6Offset(0, 0, 15, 256), 15u);
    EXPECT_EQ(detail::preShuffledFp6Offset(0, 0, 16, 256), 1024u); // first c1 byte
    EXPECT_EQ(detail::preShuffledFp6Offset(1, 0, 16, 256), 1024u + 8u);
    EXPECT_EQ(detail::preShuffledFp6Offset(0, 4, 0, 256), 1536u); // next K step, same panel
    EXPECT_EQ(detail::preShuffledFp6Offset(16, 0, 0, 256), 2u * 1536u); // next panel
    EXPECT_EQ(detail::preShuffledFp6Offset(16, 4, 23, 256), 3u * 1536u + 1024u + 7u);
}

TEST(SwizzleFp6PreShuffle, PanelIsContiguous)
{
    // Panel 2 of a 512-K operand: one range of 12 * K bytes.
    const size_t         k = 512, panel = 2;
    std::vector<uint8_t> hit(12 * k, 0);
    for(size_t r = panel * 16; r < panel * 16 + 16; ++r)
        for(size_t g = 0; g < k / 32; ++g)
            for(size_t j = 0; j < 24; ++j)
                hit.at(detail::preShuffledFp6Offset(r, g, j, k) - panel * 12 * k) += 1;
    for(size_t b = 0; b < hit.size(); ++b)
        EXPECT_EQ(hit[b], 1) << b;
}

TEST(SwizzleFp6PreShuffle, StagedPerBatchWithLeadingDimension)
{
    const size_t     k = 256, rows = 48, ld = 288, batches = 2, bs = rows * ld + 64;
    TensorDescriptor desc("a", rocisa::DataType::Float6, {k, rows, batches}, {1, ld, bs});
    const auto       src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 5);

    auto staged = detail::stagePreShuffledFp6(desc, src.data());
    ASSERT_EQ(staged.getNumBytes(), src.size());
    for(size_t b = 0; b < batches; ++b)
    {
        const size_t off = b * bs * 6 / 8;
        for(size_t r = 0; r < rows; ++r)
            for(size_t g = 0; g < k / 32; ++g)
                for(size_t j = 0; j < 24; ++j)
                    ASSERT_EQ(staged.as<uint8_t>()[off + detail::preShuffledFp6Offset(r, g, j, k)],
                              src[off + r * ld * 6 / 8 + g * 24 + j])
                        << "batch " << b << " row " << r << " group " << g << " byte " << j;
    }
}

TEST(SwizzleFp6PreShuffle, ShapeChecks)
{
    TensorDescriptor badRows("a", rocisa::DataType::Float6, {128, 40}, {1, 128});
    TensorDescriptor badK("a", rocisa::DataType::Float6, {96, 32}, {1, 96});
    std::vector<uint8_t> src(128 * 40);
    EXPECT_THROW(detail::stagePreShuffledFp6(badRows, src.data()), std::invalid_argument);
    EXPECT_THROW(detail::stagePreShuffledFp6(badK, src.data()), std::invalid_argument);
}

TEST(SwizzleFp6PreShuffle, AllocatesNoExtra)
{
    TensorDescriptor desc("a", rocisa::DataType::BFloat6, {256, 48}, {1, 256});
    EXPECT_EQ(detail::swizzledTensorNumAllocatedElements(desc, true), desc.totalAllocatedElements());
}
