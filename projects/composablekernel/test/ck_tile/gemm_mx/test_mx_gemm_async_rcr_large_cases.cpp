// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "test_mx_gemm_pipeline_kernel_types.hpp"
#include "test_mx_gemm_pipeline_util.hpp"
#include "gtest/gtest.h"

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRCR
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRCR<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

#define TEST_SUITE_NAME TestCkTileMxGemmPipelineCompAsyncRCR

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRCR, KernelTypesMxGemmCompAsyncRCRLargeCases);

TYPED_TEST(TEST_SUITE_NAME, Large)
{
    int M = 6422528;
    int N = 6144;
    int K = 1024;

    this->RunAllGpu(M, N, K);
}

#undef TEST_SUITE_NAME

template <typename T>
class TestCkTileMxGemmPipelineCompAsyncRCRLargeB
    : public TestCkTileMxGemmPipeline<T, TestCkTileMxGemmPipelineCompAsyncRCRLargeB<T>>
{
    public:
    static constexpr bool check_data_type() { return true; }
};

TYPED_TEST_SUITE(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, KernelTypesMxGemmCompAsyncRCRLargeB);

TYPED_TEST(TestCkTileMxGemmPipelineCompAsyncRCRLargeB, BElementsOver2Pow31)
{
    // N * K = 2,181,038,080 fp4 elements of B (1.02 GiB): past 2^31, so the last N tiles start
    // past INT_MAX elements, but under the 2 GiB byte limit, so no large-tensor build is needed.
    // K = 4096 keeps the fp16 output from overflowing with RunAllGpu's fill.
    int M = 128;
    int N = 532480;
    int K = 4096;

    this->RunAllGpu(M, N, K);
}
