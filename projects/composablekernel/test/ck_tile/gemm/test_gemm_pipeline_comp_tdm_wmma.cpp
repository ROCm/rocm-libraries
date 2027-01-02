// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "test_gemm_pipeline_kernel_types.hpp"
#include "test_gemm_pipeline_wmma_base.hpp"
#include "gtest/gtest.h"

template <typename T>
class TestCkTileGemmPipelineCompTDMWmma
    : public TestCkTileGemmPipelineWmmaBase<T, TestCkTileGemmPipelineCompTDMWmma<T>>
{
};

#define TEST_SUITE_NAME TestCkTileGemmPipelineCompTDMWmma

TYPED_TEST_SUITE(TestCkTileGemmPipelineCompTDMWmma, KernelTypesCompTDMWmma);

#include "test_gemm_pipeline_ut_cases.inc"

#undef TEST_SUITE_NAME

// BatchedGemmKernel: every batch has its own A, B and C, in one launch. On the persistent rows two
// workgroups run the first call's 2 work items (one each) and loop over the second call's 30
// (2 x 3 tiles x 5 batches). The batched kernel launches no clusters, so the cluster rows do not
// apply. Packed types (pk_fp4) are left out: BatchedGemmKernel and reference_batched_gemm_gpu
// both advance the A/B pointers by the batch stride in values, not in packed elements, so every
// batch after the first reads the wrong data.
TYPED_TEST(TestCkTileGemmPipelineCompTDMWmma, Batched)
{
    using A = typename TestFixture::ADataType;
    using B = typename TestFixture::BDataType;
    if constexpr(TestFixture::ClusterLaunch)
    {
        GTEST_SKIP() << "BatchedGemmKernel launches no clusters";
    }
    else if constexpr(ck_tile::numeric_traits<A>::PackedSize > 1 ||
                      ck_tile::numeric_traits<B>::PackedSize > 1)
    {
        GTEST_SKIP() << "BatchedGemmKernel does not offset packed types per batch";
    }
    else if constexpr(TestFixture::check_data_type())
    {
        constexpr auto M_Tile = TestFixture::M_Tile;
        constexpr auto N_Tile = TestFixture::N_Tile;
        constexpr auto K_Tile = TestFixture::K_Tile;
        this->RunBatched(M_Tile, N_Tile, K_Tile, 2);
        this->RunBatched(2 * M_Tile, 3 * N_Tile, 4 * K_Tile, 5);
    }
}
