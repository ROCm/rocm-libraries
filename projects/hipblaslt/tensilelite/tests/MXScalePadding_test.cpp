// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/Utils.hpp>

#include "MXScale2DTestUtils.hpp"

#include <algorithm>
#include <tuple>

using namespace TensileLite;

// ============================================================================
// MX Scale Padding Tests
//
// Verify that setMXScaleA/B pads scale tensor dimensions so kernels that
// process data in fixed-size blocks always have valid scale entries:
//   - Bound dimension (K): ceil(K/mxBlock) rounded up to multiple of 8
//     (covers K in 256-element blocks: 8 scale entries * 32 data/scale = 256)
//   - Free dimension (M or N): rounded up to multiple of 32
//     (covers M/N in 32-element blocks)
//   - Batch dimension: unchanged
// ============================================================================

// Helper: create a ContractionProblemGemm with given M, N, K and set MX scales
static ContractionProblemGemm makeMXProblem(size_t M,
                                            size_t N,
                                            size_t K,
                                            int    mxBlock,
                                            size_t batch                 = 1,
                                            bool   transA                = true,
                                            bool   transB                = false,
                                            bool   padScaleTensorFreeDim = true,
                                            int    mxBlockFree           = 1)
{
    auto problem = ContractionProblemGemm::GEMM_Strides(
        transA,
        transB,
        rocisa::DataType::Float4,
        rocisa::DataType::Float4,
        rocisa::DataType::BFloat16,
        rocisa::DataType::BFloat16,
        M, N, K, batch,
        transA ? K : M,
        transA ? K * M : M * K,
        transB ? N : K,
        transB ? N * K : K * N,
        M, M * N,
        M, M * N,
        0.0);

    problem.setMXScaleA(rocisa::DataType::E8, mxBlock, {}, padScaleTensorFreeDim, mxBlockFree);
    problem.setMXScaleB(rocisa::DataType::E8, mxBlock, {}, padScaleTensorFreeDim, mxBlockFree);
    return problem;
}

// Params: M, N, K, expectedPaddedScaleK, expectedPaddedM, expectedPaddedN
class MXScalePaddingTest
    : public ::testing::TestWithParam<
          std::tuple<size_t, size_t, size_t, size_t, size_t, size_t>>
{
};

TEST_P(MXScalePaddingTest, ScaleDimensionsPaddedCorrectly)
{
    auto [M, N, K, expectedScaleK, expectedM, expectedN] = GetParam();
    const int mxBlock = 32;

    auto problem = makeMXProblem(M, N, K, mxBlock);

    auto const& sa = problem.mxsa().sizes();
    auto const& sb = problem.mxsb().sizes();

    // transA=true: scaleA = {K/mxBlock_padded, M_padded, batch}
    EXPECT_EQ(sa[0], expectedScaleK);
    EXPECT_EQ(sa[1], expectedM);
    EXPECT_EQ(sa[2], 1u);

    // transB=false: scaleB = {K/mxBlock_padded, N_padded, batch}
    EXPECT_EQ(sb[0], expectedScaleK);
    EXPECT_EQ(sb[1], expectedN);
    EXPECT_EQ(sb[2], 1u);

    // Alignment invariants
    EXPECT_EQ(sa[0] % 8, 0u);
    EXPECT_EQ(sa[1] % 32, 0u);
    EXPECT_EQ(sb[0] % 8, 0u);
    EXPECT_EQ(sb[1] % 32, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    ScalePadding,
    MXScalePaddingTest,
    ::testing::Values(
        //        M,    N,    K,  scaleK, padM, padN
        // Aligned: no padding needed
        std::make_tuple(128u, 256u, 256u,  8u, 128u, 256u),
        std::make_tuple(64u,  128u, 512u, 16u,  64u, 128u),
        // Unaligned M only
        std::make_tuple(80u,   64u, 256u,  8u,  96u,  64u),
        std::make_tuple(1u,    64u, 256u,  8u,  32u,  64u),
        // Unaligned N only
        std::make_tuple(128u,  50u, 256u,  8u, 128u,  64u),
        // Unaligned K only (ceil(300/32)=10 -> 16)
        std::make_tuple(128u, 128u, 300u, 16u, 128u, 128u),
        // K=32: ceil(32/32)=1 -> 8
        std::make_tuple(128u, 128u,  32u,  8u, 128u, 128u),
        // All unaligned: M=80->96, N=50->64, K=300->scaleK=16
        std::make_tuple(80u,   50u, 300u, 16u,  96u,  64u),
        // Non-multiple-of-32 M,N (multiples of 16): M=16->32, N=48->64
        std::make_tuple(16u,   48u, 256u,  8u,  32u,  64u),
        // M=48->64, N=16->32
        std::make_tuple(48u,   16u, 256u,  8u,  64u,  32u),
        // M=48->64, N=48->64 (both non-mult-of-32, mult-of-16)
        std::make_tuple(48u,   48u, 256u,  8u,  64u,  64u),
        // M=112->128, N=176->192 (larger mult-of-16 values)
        std::make_tuple(112u, 176u, 256u,  8u, 128u, 192u),
        // M=240->256, N=112->128 (just below 32-boundary)
        std::make_tuple(240u, 112u, 512u, 16u, 256u, 128u),
        // Odd M,N
        std::make_tuple(17u,   33u, 256u,  8u,  32u,  64u),
        std::make_tuple(33u,   17u, 256u,  8u,  64u,  32u),
        std::make_tuple(63u,   63u, 256u,  8u,  64u,  64u),
        std::make_tuple(97u,  129u, 256u,  8u, 128u, 160u),
        std::make_tuple(3u,     5u, 256u,  8u,  32u,  32u),
        // Even non-multiple-of-16: M=10->32, N=34->64
        std::make_tuple(10u,   34u, 256u,  8u,  32u,  64u),
        // Even non-multiple-of-16: M=50->64, N=100->128
        std::make_tuple(50u,  100u, 256u,  8u,  64u, 128u),
        // Even non-multiple-of-16: M=66->96, N=2->32
        std::make_tuple(66u,    2u, 256u,  8u,  96u,  32u),
        // Mixed odd M, even non-mult-of-16 N
        std::make_tuple(7u,    26u, 256u,  8u,  32u,  32u),
        std::make_tuple(99u,   50u, 256u,  8u, 128u,  64u)
    )
);

// ============================================================================
// gfx1250 path (padScaleTensorFreeDim = false)
//
// The free dimension is never padded. The bound dimension holds
// ceil(K/mxBlock) entries rounded up to a multiple of dimk = 128/mxBlock, so
// that the scale entries tile the 128-element K step of the scaled WMMA. At
// mxBlock == 128 a single scale already spans the whole step, dimk collapses
// to 1, and no rounding happens at all.
// ============================================================================

// Params: mxBlock, M, N, K, expectedScaleK
class MXScalePaddingGFX1250Test
    : public ::testing::TestWithParam<std::tuple<int, size_t, size_t, size_t, size_t>>
{
};

TEST_P(MXScalePaddingGFX1250Test, BoundDimensionPaddedFreeDimensionUntouched)
{
    auto [mxBlock, M, N, K, expectedScaleK] = GetParam();

    auto problem = makeMXProblem(
        M, N, K, mxBlock, /*batch=*/1, /*transA=*/true, /*transB=*/false,
        /*padScaleTensorFreeDim=*/false);

    auto const& sa = problem.mxsa().sizes();
    auto const& sb = problem.mxsb().sizes();

    EXPECT_EQ(sa[0], expectedScaleK);
    EXPECT_EQ(sb[0], expectedScaleK);

    // Free dimensions carry through verbatim on this path.
    EXPECT_EQ(sa[1], M);
    EXPECT_EQ(sb[1], N);
    EXPECT_EQ(sa[2], 1u);
    EXPECT_EQ(sb[2], 1u);

    // There must be at least one scale per K block, and the padded count must
    // tile the 128-element K step.
    const size_t dimk = std::max<size_t>(1, 128 / (size_t)mxBlock);
    EXPECT_GE(sa[0], CeilDivide(K, (size_t)mxBlock));
    EXPECT_EQ(sa[0] % dimk, 0u);
}

INSTANTIATE_TEST_SUITE_P(
    ScalePaddingGFX1250,
    MXScalePaddingGFX1250Test,
    ::testing::Values(
        //          mxBlock,    M,    N,    K, scaleK
        // mxBlock=16 -> dimk=8: ceil(K/16) rounded up to a multiple of 8
        std::make_tuple( 16, 256u, 256u, 2048u, 128u),
        std::make_tuple( 16, 256u, 256u, 2064u, 136u), // ceil(2064/16)=129 -> 136
        std::make_tuple( 16, 257u, 256u,  128u,   8u),
        // mxBlock=32 -> dimk=4: ceil(K/32) rounded up to a multiple of 4
        std::make_tuple( 32, 256u, 256u, 2048u,  64u),
        std::make_tuple( 32, 256u, 256u, 2080u,  68u), // ceil(2080/32)=65 -> 68
        std::make_tuple( 32, 256u, 257u,  128u,   4u),
        // mxBlock=128 -> dimk=1: ceil(K/128) exactly, no rounding
        std::make_tuple(128, 256u, 256u, 2048u,  16u),
        std::make_tuple(128, 256u, 256u, 2176u,  17u), // tail: 2176/128 = 17
        std::make_tuple(128, 256u, 256u,  128u,   1u),
        std::make_tuple(128, 257u, 256u,  384u,   3u),
        std::make_tuple(128, 256u, 257u,  896u,   7u),
        // mxBlock=128 with K not a multiple of 128 still rounds up to cover K
        std::make_tuple(128, 256u, 256u,  300u,   3u)
    )
);

// dimk must never collapse to zero for blocks at or beyond the 128-element K
// step, which would make the scale tensor unusable.
TEST(MXScalePaddingGFX1250, LargeBlocksDoNotProduceEmptyScaleTensor)
{
    for(int mxBlock : {128, 256})
    {
        auto problem = makeMXProblem(
            256, 256, 2048, mxBlock, 1, true, false, /*padScaleTensorFreeDim=*/false);

        EXPECT_EQ(problem.mxsa().sizes()[0], CeilDivide((size_t)2048, (size_t)mxBlock))
            << "mxBlock=" << mxBlock;
        EXPECT_GT(problem.mxsa().totalAllocatedElements(), 0u) << "mxBlock=" << mxBlock;
        EXPECT_GT(problem.mxsb().totalAllocatedElements(), 0u) << "mxBlock=" << mxBlock;
    }
}

// Batch dimension must not be padded; strides and total size must be consistent
TEST(MXScalePadding, BatchAndStridesCorrect)
{
    auto problem = makeMXProblem(80, 50, 300, 32, /*batch=*/3);

    auto const& sa = problem.mxsa().sizes();
    auto const& sb = problem.mxsb().sizes();

    // Batch unchanged
    EXPECT_EQ(sa[2], 3u);
    EXPECT_EQ(sb[2], 3u);

    // Free dims still padded
    EXPECT_EQ(sa[1], 96u);  // M=80 -> 96
    EXPECT_EQ(sb[1], 64u);  // N=50 -> 64

    // Column-major strides
    auto const& saStr = problem.mxsa().strides();
    EXPECT_EQ(saStr[0], 1u);
    EXPECT_EQ(saStr[1], sa[0]);
    EXPECT_EQ(saStr[2], sa[0] * sa[1]);

    // totalAllocatedElements includes padding
    EXPECT_EQ(problem.mxsa().totalAllocatedElements(), sa[0] * sa[1] * sa[2]);
    EXPECT_GT(problem.mxsa().totalAllocatedElements(), (size_t)(300 / 32) * 80 * 3);
}

// ============================================================================
// 2D scaling tile (MXBlockFreeA / MXBlockFreeB)
//
// mxBlockFree is the extent of one scale along the free dimension: M for A,
// N for B. mxBlockFree == 1 is the original 1xmxBlock layout, one scale per
// (row, K-block); mxBlockFree == 128 with mxBlock == 128 gives a 128x128 tile.
// setMXScaleA/B divide the free dimension with CeilDivide, so a partial last
// tile still gets a scale even though kernels require alignment through
// AssertFree{0,1}ElementMultiple.
// ============================================================================

// Params: mxBlockFree, M, N, K, expectedScaleM, expectedScaleN
class MXScaleFreeTileTest
    : public ::testing::TestWithParam<
          std::tuple<int, size_t, size_t, size_t, size_t, size_t>>
{
};

TEST_P(MXScaleFreeTileTest, FreeDimensionDividedByTileExtent)
{
    auto [mxBlockFree, M, N, K, expectedScaleM, expectedScaleN] = GetParam();
    const int mxBlock = 128;

    auto problem = makeMXProblem(M, N, K, mxBlock, /*batch=*/1, /*transA=*/true,
                                 /*transB=*/false, /*padScaleTensorFreeDim=*/false,
                                 mxBlockFree);

    auto const& sa = problem.mxsa().sizes();
    auto const& sb = problem.mxsb().sizes();

    EXPECT_EQ(sa[1], expectedScaleM);
    EXPECT_EQ(sb[1], expectedScaleN);

    // The bound dimension is unaffected by the free-dimension tiling.
    EXPECT_EQ(sa[0], CeilDivide(K, (size_t)mxBlock));
    EXPECT_EQ(sb[0], CeilDivide(K, (size_t)mxBlock));

    // Batch untouched.
    EXPECT_EQ(sa[2], 1u);
    EXPECT_EQ(sb[2], 1u);

    // The problem must report back what it was built with.
    EXPECT_EQ(problem.mxBlockFreeA(), (size_t)mxBlockFree);
    EXPECT_EQ(problem.mxBlockFreeB(), (size_t)mxBlockFree);
}

INSTANTIATE_TEST_SUITE_P(
    ScaleFreeTile,
    MXScaleFreeTileTest,
    ::testing::Values(
        //   mxBlockFree,    M,    N,     K, scaleM, scaleN
        // Default: free dimension carries through verbatim (regression guard).
        std::make_tuple(  1, 256u, 256u, 2048u, 256u, 256u),
        std::make_tuple(  1, 257u, 256u, 2048u, 257u, 256u),
        // 128x128, aligned M and N.
        std::make_tuple(128, 256u, 256u, 2048u,   2u,   2u),
        std::make_tuple(128, 128u, 128u,  128u,   1u,   1u),
        std::make_tuple(128, 384u, 256u, 2048u,   3u,   2u),
        // Partial last tile: CeilDivide still allocates a scale for it.
        std::make_tuple(128, 257u, 256u, 2048u,   3u,   2u),
        std::make_tuple(128, 256u, 129u, 2048u,   2u,   2u),
        std::make_tuple(128,   1u,   1u,  128u,   1u,   1u),
        // Other tile extents divide the same way.
        std::make_tuple( 32, 256u, 256u, 2048u,   8u,   8u),
        std::make_tuple( 32, 100u, 256u, 2048u,   4u,   8u)
    )
);

// mxBlockFree == 0 would be a division by zero for every reader; setMXScaleA/B
// clamp it to 1, which is the no-tiling layout.
TEST(MXScaleFreeTile, ZeroTileExtentClampsToOne)
{
    auto problem = makeMXProblem(256, 256, 2048, 128, 1, true, false,
                                 /*padScaleTensorFreeDim=*/false, /*mxBlockFree=*/0);

    EXPECT_EQ(problem.mxBlockFreeA(), 1u);
    EXPECT_EQ(problem.mxBlockFreeB(), 1u);
    EXPECT_EQ(problem.mxsa().sizes()[1], 256u);
    EXPECT_EQ(problem.mxsb().sizes()[1], 256u);
}

// On the padded (non-gfx1250) path the tile divide happens first and the
// round-up to 32 applies to the already-divided count, not to M/N.
TEST(MXScaleFreeTile, TileDivideHappensBeforeFreeDimensionPadding)
{
    auto problem = makeMXProblem(256, 512, 2048, 128, 1, true, false,
                                 /*padScaleTensorFreeDim=*/true, /*mxBlockFree=*/128);

    // ceil(256/128) = 2 -> 32, ceil(512/128) = 4 -> 32
    EXPECT_EQ(problem.mxsa().sizes()[1], 32u);
    EXPECT_EQ(problem.mxsb().sizes()[1], 32u);
}

// Only the 32x32 A scale loses the free-dimension padding: B with the same
// tile is padded like a 1D scale, after the tile divide.
TEST(MXScaleFreeTile, BTileOf32x32IsPaddedLikeA1DScale)
{
    ContractionProblemGemm problem = makeMXProblem(96, 48, 224, 32, 1, true, false,
                                 /*padScaleTensorFreeDim=*/true, /*mxBlockFree=*/32);

    // ceil(48/32) = 2 -> 32, and 7 K blocks -> 8.
    EXPECT_EQ(problem.mxsb().sizes()[0], 8u);
    EXPECT_EQ(problem.mxsb().sizes()[1], 32u);
    // The 32x32 A is exact: ceil(96/32) = 3 rows.
    EXPECT_EQ(problem.mxsa().sizes()[1], 3u);
}

TEST(MXScaleFreeTile, ATileOf32xKBlock128IsPadded)
{
    ContractionProblemGemm problem = makeMXProblem(96, 48, 512, 128, 1, true, false,
                                 /*padScaleTensorFreeDim=*/true, /*mxBlockFree=*/32);

    // ceil(96/32) = 3 -> 32.
    EXPECT_EQ(problem.mxsa().sizes()[1], 32u);
}

TEST(MXScaleFreeTile, ATileOf64x32IsPadded)
{
    ContractionProblemGemm problem = makeMXProblem(192, 96, 256, 32, 1, true, false,
                                 /*padScaleTensorFreeDim=*/true, /*mxBlockFree=*/64);

    // ceil(192/64) = 3 -> 32.
    EXPECT_EQ(problem.mxsa().sizes()[1], 32u);
}

// ============================================================================
// gfx950 2D A scale (A=[32,32], B=[1,32]): the canonical A scale is the dense
// layout S[ceil(M/32)][Kbp] with Kbp = roundUp(ceil(K/32), 8), no free padding.
// B keeps the 1D padding (free to 32, K blocks to 8).
// ============================================================================

class MX2DAScaleSizingTest : public ::testing::TestWithParam<std::tuple<size_t, size_t>>
{
};

TEST_P(MX2DAScaleSizingTest, DenseLayoutHasNoFreePadding)
{
    auto [M, K] = GetParam();
    const size_t N       = 48;
    const size_t batch   = 3;
    const size_t rows    = CeilDivide(M, (size_t)32);
    const size_t kbp     = RoundUpToMultiple(CeilDivide(K, (size_t)32), (size_t)8);
    ContractionProblemGemm problem = makeMX2DAProblem(
        M, N, K, batch, rocisa::DataType::BFloat16, /*pad=*/true, /*mxBlockFreeA=*/32);

    EXPECT_EQ(problem.mxBlockA(), 32u);
    EXPECT_EQ(problem.mxBlockFreeA(), 32u);

    TensorDescriptor const& sa = problem.mxsa();
    ASSERT_EQ(sa.sizes().size(), 3u);
    EXPECT_EQ(sa.sizes()[0], kbp);
    EXPECT_EQ(sa.sizes()[1], rows);
    EXPECT_EQ(sa.sizes()[2], batch);
    EXPECT_EQ(sa.strides()[0], 1u);
    EXPECT_EQ(sa.strides()[1], kbp);
    EXPECT_EQ(sa.strides()[2], kbp * rows);
    EXPECT_EQ(sa.totalAllocatedBytes(), rows * kbp * batch);

    // B is the unchanged 1D layout: free padded to 32, K blocks to 8.
    TensorDescriptor const& sb = problem.mxsb();
    EXPECT_EQ(sb.sizes()[0], kbp);
    EXPECT_EQ(sb.sizes()[1], RoundUpToMultiple(N, (size_t)32));
    EXPECT_EQ(sb.sizes()[2], batch);
}

// M that is not a multiple of 32 leaves a partial last row group, which still gets
// exactly one scale row.
INSTANTIATE_TEST_SUITE_P(
    Dense2D,
    MX2DAScaleSizingTest,
    ::testing::Combine(::testing::Values(1u, 16u, 32u, 33u, 40u, 64u, 96u, 100u, 160u, 1000u),
                       ::testing::Values(32u, 224u, 256u, 288u, 1024u)));

class MX1DAPartialMTest : public ::testing::TestWithParam<std::tuple<size_t, size_t>>
{
};

// Regression guard: the 1D A scale keeps padding the free dimension to 32.
TEST_P(MX1DAPartialMTest, OneDimensionalAPadsPartialFreeDimension)
{
    auto [M, K]          = GetParam();
    const size_t kbp     = RoundUpToMultiple(CeilDivide(K, (size_t)32), (size_t)8);
    ContractionProblemGemm problem
        = makeMX2DAProblem(
            M, 48, K, 3, rocisa::DataType::BFloat16, /*pad=*/true, /*mxBlockFreeA=*/1);

    TensorDescriptor const& sa = problem.mxsa();
    EXPECT_EQ(sa.sizes()[0], kbp);
    EXPECT_EQ(sa.sizes()[1], RoundUpToMultiple(M, (size_t)32));
    EXPECT_EQ(sa.sizes()[2], 3u);
}

INSTANTIATE_TEST_SUITE_P(PartialM1D,
                         MX1DAPartialMTest,
                         ::testing::Combine(::testing::Values(1u, 16u, 33u, 40u, 100u, 1000u),
                                            ::testing::Values(224u, 256u, 288u)));

TEST(MX2DAScaleSizing, Gfx1250LayoutIsUnchanged)
{
    // No free padding and K blocks tile the 128-element K step (dimk = 4).
    ContractionProblemGemm problem = makeMX2DAProblem(
        96, 48, 224, 1, rocisa::DataType::BFloat16, /*pad=*/false, /*mxBlockFreeA=*/32);
    EXPECT_EQ(problem.mxsa().sizes()[0], 8u); // 7 blocks -> multiple of 4
    EXPECT_EQ(problem.mxsa().sizes()[1], 3u);
}
