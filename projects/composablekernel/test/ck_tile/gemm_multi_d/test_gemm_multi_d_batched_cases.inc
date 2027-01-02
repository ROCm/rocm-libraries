// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Cases shared by the batched multi-D GEMM tests (BatchedGemmKernel with D tensors), run for every
// type in the including file's KernelTypes. The aligned shapes are multiples of every block tile,
// so the CompV3 kernel, which runs without padding, takes them too.

TYPED_TEST(TestCkTileGemmMultiD, Batched_FullD0_256x256x128_b3)
{
    if constexpr(TestFixture::kD0RowBroadcast)
        GTEST_SKIP() << "A row-broadcast D0 must have row stride 0";
    else
        EXPECT_TRUE(this->RunBatched(256, 256, 128, 3, D0Batch::Full));
}

TYPED_TEST(TestCkTileGemmMultiD, Batched_BiasD0_256x512x128_b3)
{
    EXPECT_TRUE(this->RunBatched(256, 512, 128, 3, D0Batch::Bias));
}

TYPED_TEST(TestCkTileGemmMultiD, Batched_SharedBiasD0_512x256x128_b2)
{
    EXPECT_TRUE(this->RunBatched(512, 256, 128, 2, D0Batch::SharedBias));
}

// 64 unused elements follow each D0, so D0's batch stride is neither the packed one nor E's.
TYPED_TEST(TestCkTileGemmMultiD, Batched_PaddedD0BatchStride_256x256x128_b3)
{
    constexpr D0Batch d0_batch = TestFixture::kD0RowBroadcast ? D0Batch::Bias : D0Batch::Full;
    EXPECT_TRUE(this->RunBatched(256, 256, 128, 3, d0_batch, 1, 64));
}

// M, N and K off the block tiles (the TDM pipelines clip A/B/E; the CompV3 test kernel has no
// padding).
TYPED_TEST(TestCkTileGemmMultiD, BatchedUnaligned_BiasD0_177x48x160_b5)
{
    if constexpr(!TestFixture::kIsTdm)
        GTEST_SKIP() << "The CompV3 test kernel runs without padding";
    else
        EXPECT_TRUE(this->RunBatched(177, 48, 160, 5, D0Batch::Bias));
}

TYPED_TEST(TestCkTileGemmMultiD, BatchedUnaligned_FullD0_253x381x256_b2)
{
    if constexpr(!TestFixture::kIsTdm || TestFixture::kD0RowBroadcast)
        GTEST_SKIP() << "Needs a TDM kernel with a full D0";
    else
        EXPECT_TRUE(this->RunBatched(253, 381, 256, 2, D0Batch::Full));
}

// The D tensors are added once per output tile, so split-K is rejected.
TYPED_TEST(TestCkTileGemmMultiD, Batched_SplitKNotSupported)
{
    EXPECT_THROW(this->RunBatched(256, 256, 256, 2, D0Batch::Bias, 2), std::runtime_error);
}

// A negative D batch stride is rejected: a bias D0 (batch stride N = 256) with a pad of -512.
TYPED_TEST(TestCkTileGemmMultiD, Batched_NegativeD0BatchStrideNotSupported)
{
    EXPECT_THROW(this->RunBatched(256, 256, 128, 2, D0Batch::Bias, 1, -512), std::runtime_error);
}

// A row-broadcast D0 is read as one N-vector, so a D0 with a row stride is rejected.
TYPED_TEST(TestCkTileGemmMultiD, Batched_RowBroadcastFullD0NotSupported)
{
    if constexpr(!TestFixture::kD0RowBroadcast)
        GTEST_SKIP() << "D0 is not row-broadcast";
    else
        EXPECT_THROW(this->RunBatched(256, 256, 128, 2, D0Batch::Full), std::runtime_error);
}
