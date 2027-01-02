// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// comp_tdm_v3 bf16 gtest, 4096 x 4096 x 4096, and the persistent kernel's split-K over several
// tiles and batches (REGRESSION_TEST: too slow for the smoke set under the gfx1250 emulator).
// Instances (V3Bf16LargeConfigs, V3PersistentConfigs), inputs and checks:
// test_gemm_pipeline_comp_tdm_v3_util.hpp.

#include "test_gemm_pipeline_comp_tdm_v3_util.hpp"

namespace {

TYPED_TEST_SUITE(TestCkTileGemmPipelineCompTDMV3, V3Bf16LargeConfigs);

TYPED_TEST(TestCkTileGemmPipelineCompTDMV3, Int4096) { this->Run(4096, 4096, 4096, Init::Int); }
TYPED_TEST(TestCkTileGemmPipelineCompTDMV3, Random4096)
{
    this->Run(4096, 4096, 4096, Init::Random);
}
// Unaligned M and K, with odd A/B strides (unpadded kernels clip A/B in TDM; an unaligned N
// needs a padded instance, see the unaligned M/N/K smoke test).
TYPED_TEST(TestCkTileGemmPipelineCompTDMV3, IntUnaligned4111x4096x4105)
{
    this->Run(4111, 4096, 4105, Init::Int);
}

// The persistent kernel (V3PersistentConfigs: two workgroups loop over the work items) on split-K
// problems with several tiles or batches; the smoke test has its single-tile split-K.
template <typename Config>
class TestCkTileGemmPipelineCompTDMV3Persistent : public TestCkTileGemmPipelineCompTDMV3<Config>
{
};
TYPED_TEST_SUITE(TestCkTileGemmPipelineCompTDMV3Persistent, V3PersistentConfigs);

// Split-K over 4 x 3 tiles: 12 * k_batch work items, so both workgroups loop over K splits of
// several tiles and add each into C atomically. K ends inside a K tile, as in RunSplitK.
TYPED_TEST(TestCkTileGemmPipelineCompTDMV3Persistent, SplitKMultiTile)
{
    const ck_tile::index_t M = 4 * TypeParam::TileM;
    const ck_tile::index_t N = 3 * TypeParam::TileN;
    const ck_tile::index_t K = 5 * TypeParam::TileK + 32;
    int ran                  = 0;
    for(ck_tile::index_t k_batch : {2, 3, 4})
    {
        if(!this->ExpectSupported(M, N, K, k_batch))
            continue;
        this->Run(M, N, K, Init::Sparse, k_batch);
        this->Run(M, N, K, Init::Random, k_batch);
        ++ran;
    }
    EXPECT_EQ(ran > 0, this->SplitKSupported(K, 2));
}

// Split-K batched: batch and split boundaries lie between work items of one workgroup.
TYPED_TEST(TestCkTileGemmPipelineCompTDMV3Persistent, SplitKBatched)
{
    const ck_tile::index_t M = 2 * TypeParam::TileM;
    const ck_tile::index_t N = 3 * TypeParam::TileN;
    const ck_tile::index_t K = 5 * TypeParam::TileK + 32;
    int ran                  = 0;
    for(ck_tile::index_t k_batch : {2, 3})
    {
        if(!this->ExpectSupported(M, N, K, k_batch))
            continue;
        this->RunBatched(M, N, K, Init::Sparse, 3, k_batch);
        ++ran;
    }
    EXPECT_EQ(ran > 0, this->SplitKSupported(K, 2));
}

} // namespace
