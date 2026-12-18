// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only tests of the descriptor/layout pairing used by hipBLASLt.
// The relative include avoids shadowing the clients' utility.hpp with the
// library's internal header of the same name.

#include "../../../library/src/amd_detail/rocblaslt/src/include/mx_scale_setup.hpp"

#include <gtest/gtest.h>

#include <cstddef>

namespace
{
    // A TN GEMM, the orientation in which K is the fast dim of both A and B, so
    // setMXScaleA/B's K-block padding lands in the leading scale stride where it
    // is easy to read back.
    TensileLite::ContractionProblemGemm mxProblem(size_t M, size_t N, size_t K)
    {
        auto problem = TensileLite::ContractionProblemGemm::GEMM_Strides(
            /*transA*/ true,
            /*transB*/ false,
            rocisa::DataType::Float8,
            rocisa::DataType::Float8,
            rocisa::DataType::BFloat16,
            rocisa::DataType::BFloat16,
            M,
            N,
            K,
            1,
            K,
            K * M,
            K,
            K * N,
            M,
            M * N,
            M,
            M * N,
            0.0);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }
}

// The declaration hipBLASLt owes generateCustomCall arrives with the descriptor,
// for A and for B, and it is not something the problem starts out with.
TEST(HostUnitMXScaleSetup, smoke_PackedDeclarationArrivesWithTheScaleDescriptor)
{
    auto problem = mxProblem(64, 64, 128);
    ASSERT_FALSE(problem.customKernelMXScaleAIsPacked());
    ASSERT_FALSE(problem.customKernelMXScaleBIsPacked());

    rocblaslt::setHostMXScaleA(problem, rocisa::DataType::E8, 32, /*padFreeDim*/ true);
    EXPECT_EQ(problem.mxBlockA(), 32u);
    EXPECT_TRUE(problem.customKernelMXScaleAIsPacked());
    EXPECT_FALSE(problem.customKernelMXScaleBIsPacked());

    auto viaB = mxProblem(64, 64, 128);
    rocblaslt::setHostMXScaleB(viaB, rocisa::DataType::E8, 32, /*padFreeDim*/ true);
    EXPECT_EQ(viaB.mxBlockB(), 32u);
    EXPECT_TRUE(viaB.customKernelMXScaleBIsPacked());
    EXPECT_FALSE(viaB.customKernelMXScaleAIsPacked());
}

// A pre-swizzled operand keeps the padded descriptor layout, and declaring one
// operand never changes what was declared for the other.
TEST(HostUnitMXScaleSetup, smoke_PreSwizzledDeclarationIsPerOperand)
{
    auto swizzledA = mxProblem(64, 64, 128);
    rocblaslt::setHostMXScaleA(
        swizzledA, rocisa::DataType::E8, 32, /*padFreeDim*/ true, /*packed*/ false);
    rocblaslt::setHostMXScaleB(
        swizzledA, rocisa::DataType::E8, 32, /*padFreeDim*/ true, /*packed*/ true);
    EXPECT_FALSE(swizzledA.customKernelMXScaleAIsPacked());
    EXPECT_TRUE(swizzledA.customKernelMXScaleBIsPacked());

    auto swizzledB = mxProblem(64, 64, 128);
    rocblaslt::setHostMXScaleA(
        swizzledB, rocisa::DataType::E8, 32, /*padFreeDim*/ true, /*packed*/ true);
    rocblaslt::setHostMXScaleB(
        swizzledB, rocisa::DataType::E8, 32, /*padFreeDim*/ true, /*packed*/ false);
    EXPECT_TRUE(swizzledB.customKernelMXScaleAIsPacked());
    EXPECT_FALSE(swizzledB.customKernelMXScaleBIsPacked());
}

// The TensileLite client uses the descriptor's padded layout by default.
TEST(HostUnitMXScaleSetup, smoke_RawSetMXScaleLeavesTheDeclarationUnset)
{
    auto problem = mxProblem(64, 64, 128);
    problem.setMXScaleA(rocisa::DataType::E8, 32, {}, /*padScaleTensorFreeDim*/ true);
    problem.setMXScaleB(rocisa::DataType::E8, 32, {}, /*padScaleTensorFreeDim*/ true);

    EXPECT_EQ(problem.mxBlockA(), 32u);
    EXPECT_EQ(problem.mxBlockB(), 32u);
    EXPECT_FALSE(problem.customKernelMXScaleAIsPacked());
    EXPECT_FALSE(problem.customKernelMXScaleBIsPacked());
}

// gfx950 pads ceil(128/32) = 4 K-blocks to 8; gfx1250 leaves this size at 4.
TEST(HostUnitMXScaleSetup, smoke_PaddingArgumentReachesTheDescriptor)
{
    auto padded = mxProblem(64, 64, 128);
    rocblaslt::setHostMXScaleA(padded, rocisa::DataType::E8, 32, /*padFreeDim*/ true);
    rocblaslt::setHostMXScaleB(padded, rocisa::DataType::E8, 32, /*padFreeDim*/ true);
    EXPECT_EQ(padded.mxsa().strides()[1], 8u);
    EXPECT_EQ(padded.mxsb().strides()[1], 8u);

    auto unpadded = mxProblem(64, 64, 128);
    rocblaslt::setHostMXScaleA(unpadded, rocisa::DataType::E8, 32, /*padFreeDim*/ false);
    rocblaslt::setHostMXScaleB(unpadded, rocisa::DataType::E8, 32, /*padFreeDim*/ false);
    EXPECT_EQ(unpadded.mxsa().strides()[1], 4u);
    EXPECT_EQ(unpadded.mxsb().strides()[1], 4u);
    EXPECT_TRUE(unpadded.customKernelMXScaleAIsPacked());
    EXPECT_TRUE(unpadded.customKernelMXScaleBIsPacked());
}

// A 32x32 A scale tile has one scale row per 32 rows of A and no free-dimension
// padding; K blocks are padded to a multiple of 8 as in the 1x32 layout.
TEST(HostUnitMXScaleSetup, smoke_Tile32x32ScaleATensorIsNaturalAndDense)
{
    struct Case
    {
        size_t M, K, kbp;
    };
    for(const Case c : {Case{64, 96, 8}, Case{96, 256, 8}, Case{32, 32, 8}, Case{128, 288, 16}})
    {
        TensileLite::ContractionProblemGemm problem = mxProblem(c.M, 64, c.K);
        rocblaslt::setHostMXScaleA(problem,
                                   rocisa::DataType::E8,
                                   32,
                                   /*padFreeDim*/ true,
                                   /*packed*/ false,
                                   /*mxBlockFree*/ 32);
        const size_t rows = c.M / 32;
        EXPECT_EQ(problem.mxBlockA(), 32u);
        EXPECT_EQ(problem.mxBlockFreeA(), 32u);
        EXPECT_FALSE(problem.customKernelMXScaleAIsPacked());
        ASSERT_EQ(problem.mxsa().sizes().size(), 3u);
        EXPECT_EQ(problem.mxsa().sizes()[0], c.kbp) << "M=" << c.M << " K=" << c.K;
        EXPECT_EQ(problem.mxsa().sizes()[1], rows) << "M=" << c.M << " K=" << c.K;
        EXPECT_EQ(problem.mxsa().sizes()[2], 1u);
        EXPECT_EQ(problem.mxsa().strides()[0], 1u);
        EXPECT_EQ(problem.mxsa().strides()[1], c.kbp);
        EXPECT_EQ(problem.mxsa().strides()[2], c.kbp * rows);
        EXPECT_EQ(problem.mxsa().totalAllocatedElements(), c.kbp * rows);
    }
}

// A partial last row group still owns one scale row: M is divided by 32 rounding up, and the
// tensor is dense, so it takes no padding in M.
TEST(HostUnitMXScaleSetup, smoke_Tile32x32PartialLastRowGroupRoundsUp)
{
    struct Case
    {
        size_t M, rows;
    };
    constexpr size_t kbp = 8;
    for(const Case c : {Case{1, 1}, Case{33, 2}, Case{63, 2}, Case{65, 3}})
    {
        TensileLite::ContractionProblemGemm problem = mxProblem(c.M, 64, 256);
        rocblaslt::setHostMXScaleA(problem,
                                   rocisa::DataType::E8,
                                   32,
                                   /*padFreeDim*/ true,
                                   /*packed*/ false,
                                   /*mxBlockFree*/ 32);
        SCOPED_TRACE(c.M);
        ASSERT_EQ(problem.mxsa().sizes().size(), 3u);
        EXPECT_EQ(problem.mxsa().sizes()[0], kbp);
        EXPECT_EQ(problem.mxsa().sizes()[1], c.rows);
        EXPECT_EQ(problem.mxsa().strides()[1], kbp);
        EXPECT_EQ(problem.mxsa().strides()[2], kbp * c.rows);
        EXPECT_EQ(problem.mxsa().totalAllocatedElements(), kbp * c.rows);
    }
}

// The default mxBlockFree keeps the 1x32 layout, whose free dimension is padded to 32 rows.
TEST(HostUnitMXScaleSetup, smoke_DefaultMXBlockFreeKeepsTheRowPerScaleLayout)
{
    TensileLite::ContractionProblemGemm problem = mxProblem(96, 64, 256);
    rocblaslt::setHostMXScaleA(problem, rocisa::DataType::E8, 32, /*padFreeDim*/ true);
    EXPECT_EQ(problem.mxBlockFreeA(), 1u);
    EXPECT_EQ(problem.mxsa().sizes()[0], 8u);
    EXPECT_EQ(problem.mxsa().sizes()[1], 96u);
    EXPECT_EQ(problem.mxsa().strides()[1], 8u);
    EXPECT_EQ(problem.mxsa().strides()[2], 8u * 96u);
}

// B has no free block: setting A's 2D tile leaves B's scale tensor on the 1x32 layout, and
// setting a 1D scale on a problem that held a 2D one resets the free block.
TEST(HostUnitMXScaleSetup, smoke_Tile32x32DoesNotAffectBAndResetsOnReuse)
{
    TensileLite::ContractionProblemGemm problem = mxProblem(96, 64, 256);
    rocblaslt::setHostMXScaleA(problem, rocisa::DataType::E8, 32, true, false, 32);
    rocblaslt::setHostMXScaleB(problem, rocisa::DataType::E8, 32, true, false);
    EXPECT_EQ(problem.mxBlockFreeA(), 32u);
    EXPECT_EQ(problem.mxBlockFreeB(), 1u);
    EXPECT_EQ(problem.mxsb().sizes()[0], 8u);
    EXPECT_EQ(problem.mxsb().sizes()[1], 64u);
    EXPECT_EQ(problem.mxsb().strides()[1], 8u);

    rocblaslt::setHostMXScaleA(problem, rocisa::DataType::E8, 32, true, false);
    EXPECT_EQ(problem.mxBlockFreeA(), 1u);
    EXPECT_EQ(problem.mxsa().sizes()[1], 96u);

    rocblaslt::setHostMXScaleA(problem, rocisa::DataType::E8, 32, true, false, 32);
    problem.setMXScaleA(rocisa::DataType::None, 0);
    EXPECT_EQ(problem.mxBlockA(), 0u);
    EXPECT_EQ(problem.mxBlockFreeA(), 1u);
}
