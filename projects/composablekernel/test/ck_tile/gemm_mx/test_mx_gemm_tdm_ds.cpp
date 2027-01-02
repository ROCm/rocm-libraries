// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
/**
 * @file
 * @brief MX FP8 GEMM (gfx1250) with a D tensor that the CShuffle epilogue adds to A * B, on
 *        comp_tdm_v1 and comp_tdm_v3: with row-major A and C, where MxGemmKernel shifts the A, D
 *        and C base pointers to each M tile, and with column-major A, where it does not.
 */

#include "test_mx_gemm_pipeline_kernel_types.hpp"
#include "test_mx_gemm_pipeline_wmma_base.hpp"
#include "gtest/gtest.h"

template <typename T>
class TestCkTileMxGemmTdmDs : public TestCkTileMxGemmPipelineWmmaBase<T, TestCkTileMxGemmTdmDs<T>>
{
    public:
    static_assert(TestCkTileMxGemmPipelineWmmaBase<T, TestCkTileMxGemmTdmDs<T>>::check_data_type(),
                  "every MX row with a D tensor must have WMMA traits");
};

#define TEST_SUITE_NAME TestCkTileMxGemmTdmDs

TYPED_TEST_SUITE(TestCkTileMxGemmTdmDs, KernelTypesMxGemmTdmDs);

#include "test_mx_gemm_pipeline_ut_cases.inc"

// The epilogue would add D to every split's partial result.
TYPED_TEST(TestCkTileMxGemmTdmDs, RejectsSplitK)
{
    EXPECT_FALSE(this->IsSupported(256, TestFixture::N_Tile, 4 * TestFixture::K_Tile, 2));
}

// Host-only: C and D one M tile past 2^31 bytes. With row-major A and C, the kernel shifts the A,
// D and C pointers to each M tile, so only one M tile of each is checked; otherwise C and D are
// checked whole.
TYPED_TEST(TestCkTileMxGemmTdmDs, LargeD)
{
    using CDataType = typename TestFixture::CDataType;
    constexpr int N = 4096;
    constexpr int M =
        static_cast<int>((std::size_t{1} << 31) / (N * sizeof(CDataType))) + TestFixture::M_Tile;
    constexpr bool shifted = std::is_same_v<typename TestFixture::ALayout, Row>;
    EXPECT_EQ(this->IsSupported(M, N, TestFixture::K_Tile), shifted);
}

#undef TEST_SUITE_NAME
