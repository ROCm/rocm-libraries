// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The TensileLite client stages HIPBLASLT_ORDER_COL256_R128_EXT fp6 data and
// BLK32_UE8M0_128_4 scales with its own copy of the byte formulas; they must stay
// byte-identical to hipBLASLt's clients/common/include/mx_tile128x4.hpp.

#include <gtest/gtest.h>

#include <Tensile/DataTypes.hpp>
#include <Tensile/TensorDescriptor.hpp>

#include "SwizzleStaging.hpp"
#include "mx_tile128x4.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace TensileLite;
namespace tl = TensileLite::Client::mx_tile128x4;
namespace hb = ::mx_tile128x4;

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

TEST(SwizzleTiled128x4, DataOffsetsByHand)
{
    // K = 256: two 128-K tiles per 256-row block, 24576 B each, low plane 16 KB.
    EXPECT_EQ(tl::tiledGroupLowOffset(0, 0, 256), 0u);
    EXPECT_EQ(tl::tiledGroupLowOffset(1, 0, 256), 16u); // next lane
    EXPECT_EQ(tl::tiledGroupLowOffset(0, 1, 256), 256u); // K group 1 -> lane 16
    EXPECT_EQ(tl::tiledGroupLowOffset(16, 0, 256), 1024u); // next 16-row MFMA tile
    EXPECT_EQ(tl::tiledGroupLowOffset(0, 4, 256), 24576u); // next 128-K tile
    EXPECT_EQ(tl::tiledGroupLowOffset(256, 0, 256), 2u * 24576u); // next row block
    EXPECT_EQ(tl::tiledGroupHighOffset(0, 0, 256), 16384u);
    EXPECT_EQ(tl::tiledGroupHighOffset(1, 0, 256), 16384u + 8u);
    EXPECT_EQ(tl::tiledGroupHighOffset(0, 4, 256), 24576u + 16384u);
}

TEST(SwizzleTiled128x4, DataOffsetsMatchHipblaslt)
{
    for(size_t k : {128u, 384u})
        for(size_t r = 0; r < 512; ++r)
            for(size_t g = 0; g < k / 32; ++g)
            {
                ASSERT_EQ(tl::tiledGroupLowOffset(r, g, k), hb::tiledGroupLowOffset(r, g, k));
                ASSERT_EQ(tl::tiledGroupHighOffset(r, g, k), hb::tiledGroupHighOffset(r, g, k));
            }
}

TEST(SwizzleTiled128x4, StagedFp6MatchesHipblasltPerBatch)
{
    const size_t k = 256, rows = 512, batches = 2;
    const size_t rowBytes   = k * 6 / 8;
    const size_t batchElems = rows * k + 1024; // padded batch stride, a multiple of 4
    TensorDescriptor desc("a", rocisa::DataType::Float6, {k, rows, batches}, {1, k, batchElems});
    const auto src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 7);

    auto staged = Client::detail::stageTiled128x4Fp6(desc, src.data());
    ASSERT_EQ(staged.getNumBytes(), src.size());

    for(size_t b = 0; b < batches; ++b)
    {
        const size_t         off = b * batchElems * 6 / 8;
        std::vector<uint8_t> expect(rows * rowBytes);
        hb::tileFp6Data(expect.data(), src.data() + off, rows, k);
        EXPECT_EQ(0, memcmp(staged.as<uint8_t>() + off, expect.data(), expect.size()))
            << "batch " << b;
    }
}

TEST(SwizzleTiled128x4, StagedFp6HonorsLeadingDimension)
{
    const size_t k = 128, rows = 256, ld = 160;
    TensorDescriptor desc("a", rocisa::DataType::BFloat6, {k, rows}, {1, ld});
    const auto src = pattern(multiplyElementSize(desc.totalAllocatedElements(), 0.75f), 11);

    std::vector<uint8_t> packed(rows * k * 6 / 8);
    for(size_t r = 0; r < rows; ++r)
        memcpy(packed.data() + r * k * 6 / 8, src.data() + r * ld * 6 / 8, k * 6 / 8);
    std::vector<uint8_t> expect(packed.size());
    hb::tileFp6Data(expect.data(), packed.data(), rows, k);

    auto staged = Client::detail::stageTiled128x4Fp6(desc, src.data());
    EXPECT_EQ(0, memcmp(staged.as<uint8_t>(), expect.data(), expect.size()));
}

TEST(SwizzleTiled128x4, Fp6ShapeChecks)
{
    TensorDescriptor badRows("a", rocisa::DataType::Float6, {128, 128}, {1, 128});
    TensorDescriptor badK("a", rocisa::DataType::Float6, {96, 256}, {1, 96});
    std::vector<uint8_t> src(256 * 128);
    EXPECT_THROW(Client::detail::stageTiled128x4Fp6(badRows, src.data()), std::invalid_argument);
    EXPECT_THROW(Client::detail::stageTiled128x4Fp6(badK, src.data()), std::invalid_argument);
}

TEST(SwizzleTiled128x4, SwizzledFp6AllocatesNoExtra)
{
    TensorDescriptor desc("a", rocisa::DataType::Float6, {256, 256}, {1, 256});
    EXPECT_EQ(Client::detail::swizzledTensorNumAllocatedElements(desc, true),
              desc.totalAllocatedElements());
}

TEST(SwizzleTiled128x4, ScaleOffsetsByHand)
{
    EXPECT_EQ(tl::shuffledScaleOffset(0, 0, 128), 0u);
    EXPECT_EQ(tl::shuffledScaleOffset(16, 0, 128), 1u); // 8 MFMA tiles share one 8 B word
    EXPECT_EQ(tl::shuffledScaleOffset(1, 0, 128), 8u); // next lane
    EXPECT_EQ(tl::shuffledScaleOffset(0, 1, 128), 128u); // K block 1 -> lane 16
    EXPECT_EQ(tl::shuffledScaleOffset(128, 0, 256), 512u); // next 128-row group
    EXPECT_EQ(tl::shuffledScaleOffset(0, 4, 256), 1024u); // next 4-block step, all rows first
}

TEST(SwizzleTiled128x4, ScalesMatchHipblaslt)
{
    const size_t rows = 256, kBlocks = 8;
    const auto   canon = pattern(rows * kBlocks, 3);
    const auto   expect = hb::shuffleScales(canon, rows, kBlocks);

    // K blocks contiguous: sizes [kBlocks, rows].
    TensorDescriptor kFast("s", rocisa::DataType::E8, {kBlocks, rows}, {1, kBlocks});
    EXPECT_EQ(Client::detail::shuffleScales128x4(kFast, canon.data(), true), expect);

    // Rows contiguous: sizes [rows, kBlocks]; same logical scales, transposed in memory.
    std::vector<uint8_t> transposed(canon.size());
    for(size_t r = 0; r < rows; ++r)
        for(size_t kb = 0; kb < kBlocks; ++kb)
            transposed[kb * rows + r] = canon[r * kBlocks + kb];
    TensorDescriptor rowFast("s", rocisa::DataType::E8, {rows, kBlocks}, {1, rows});
    EXPECT_EQ(Client::detail::shuffleScales128x4(rowFast, transposed.data(), false), expect);
}

TEST(SwizzleTiled128x4, ScaleShapeChecks)
{
    std::vector<uint8_t> src(256 * 8);
    TensorDescriptor badRows("s", rocisa::DataType::E8, {8, 96}, {1, 8});
    TensorDescriptor badK("s", rocisa::DataType::E8, {6, 128}, {1, 6});
    EXPECT_THROW(Client::detail::shuffleScales128x4(badRows, src.data(), true), std::invalid_argument);
    EXPECT_THROW(Client::detail::shuffleScales128x4(badK, src.data(), true), std::invalid_argument);
}
