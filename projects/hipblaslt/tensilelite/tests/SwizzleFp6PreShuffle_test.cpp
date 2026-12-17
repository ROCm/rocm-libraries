// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The TensileLite client stages a pre-shuffled fp6 operand through the generic swizzle
// (SwizzleStaging.hpp) in the layout the gfx950 subtile kernels read: for each 16-row panel,
// its 128-K steps in turn, each every MFMA lane's 24 B in lane order.

#include <gtest/gtest.h>

#include <Tensile/DataTypes.hpp>
#include <Tensile/TensorDescriptor.hpp>

#include "SwizzleStaging.hpp"

#include <cstdint>
#include <cstring>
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

    // Byte j of the 24-byte group (row, kGroup) of an operand with k K: lane
    // 16 * (kGroup % 4) + row % 16 of the 1536 B block (panel row / 16, K step kGroup / 4).
    size_t laneOrderOffset(size_t row, size_t kGroup, size_t j, size_t k)
    {
        const size_t block = (row / 16) * (k / 128) + kGroup / 4;
        const size_t lane  = 16 * (kGroup % 4) + row % 16;
        return block * 1536 + 24 * lane + j;
    }
}

TEST(SwizzleFp6PreShuffle, GeometryIsOneLanesOperandPerKI)
{
    TensorDescriptor desc("a", rocisa::DataType::Float6, {256, 32}, {1, 256});
    const auto       g = detail::swizzleStageGeometry(desc, /*padTo64Bytes=*/true);
    EXPECT_EQ(g.effMiKv * g.effPackK, 24u);
    EXPECT_EQ(g.effMiK / g.effMiKv, 4u);
    EXPECT_EQ(g.padUnitK, 96u); // bytes: one 128-K step, so K % 128 == 0 is not padded
}

TEST(SwizzleFp6PreShuffle, StagedPerBatchInLaneOrder)
{
    const size_t     k = 256, rows = 48, batches = 2, bs = rows * k + 128;
    TensorDescriptor desc("a", rocisa::DataType::BFloat6, {k, rows, batches}, {1, k, bs});
    const auto       src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 5);

    const auto g      = detail::swizzleStageGeometry(desc, /*padTo64Bytes=*/true);
    auto       staged = detail::stageSwizzledTensor(desc, src.data(), g);
    for(size_t b = 0; b < batches; ++b)
    {
        const size_t off = b * bs * 6 / 8;
        for(size_t r = 0; r < rows; ++r)
            for(size_t grp = 0; grp < k / 32; ++grp)
                for(size_t j = 0; j < 24; ++j)
                    ASSERT_EQ(staged.as<uint8_t>()[off + laneOrderOffset(r, grp, j, k)],
                              src[off + (r * k / 32 + grp) * 24 + j])
                        << "batch " << b << " row " << r << " group " << grp << " byte " << j;
    }
}

TEST(SwizzleFp6PreShuffle, WholePanelsAllocateNoExtra)
{
    TensorDescriptor desc("a", rocisa::DataType::Float6, {256, 48, 1}, {1, 256, 256 * 48});
    EXPECT_EQ(detail::swizzledTensorNumAllocatedElements(desc, true), desc.totalAllocatedElements());
}

TEST(SwizzleFp6PreShuffle, PartialPanelsPadLikeTheOtherTypes)
{
    TensorDescriptor desc("a", rocisa::DataType::Float6, {128, 40, 1}, {1, 128, 128 * 40});
    EXPECT_EQ(detail::swizzledTensorNumAllocatedElements(desc, true), 48u * 128u);
}
