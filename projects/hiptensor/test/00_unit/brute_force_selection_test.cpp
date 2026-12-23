/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// Device memory handling of the brute-force kernel selection (HIPTENSOR_ALGO_DEFAULT) of
// hiptensorCreatePlan for a contraction. The selection allocates the tensors and a workspace of
// the requested limit to time the candidate kernels; a workspace limit larger than the device
// memory makes the last allocation fail. The plan creation must then return
// HIPTENSOR_STATUS_ALLOC_FAILED, free the tensors it had already allocated, and leave no HIP
// error behind for the next plan creation.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "api_test_helpers.hpp"

namespace
{
    // The selection allocates A, B and E of this many bytes each before the workspace (FP32
    // tensors of 2048 x 2048 elements), large enough for hipMemGetInfo to see a leak of them.
    constexpr int64_t     kLargeExtent = 2048;
    constexpr std::size_t kLargeTensorBytes
        = std::size_t(kLargeExtent) * std::size_t(kLargeExtent) * sizeof(float);

    class BruteForceSelectionTest : public ::testing::Test
    {
    protected:
        // The brute-force selection is the CK backend's.
        hiptensor_test::ScopedBackend mBackend{"ck"};
        hiptensor_test::ApiObjects    mApi;

        // E[m, n] = A[m, k] * B[n, k] in FP32 with every extent `extent`. Returns the status of
        // hiptensorCreateContraction.
        hiptensorStatus_t contraction(int64_t extent, hiptensorOperationDescriptor_t& op)
        {
            std::vector<int64_t> const lens      = {extent, extent};
            int32_t const              modesA[2] = {'m', 'k'};
            int32_t const              modesB[2] = {'n', 'k'};
            int32_t const              modesE[2] = {'m', 'n'};

            auto descA = mApi.tensor(lens, {}, HIPTENSOR_R_32F);
            auto descB = mApi.tensor(lens, {}, HIPTENSOR_R_32F);
            auto descE = mApi.tensor(lens, {}, HIPTENSOR_R_32F);

            op          = nullptr;
            auto status = hiptensorCreateContraction(mApi.handle,
                                                     &op,
                                                     descA,
                                                     modesA,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     descB,
                                                     modesB,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     nullptr,
                                                     nullptr,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     descE,
                                                     modesE,
                                                     HIPTENSOR_COMPUTE_DESC_32F);
            mApi.keep(op);
            return status;
        }

        // Whether the device has no kernels for the contraction. Any other failure, NOT_SUPPORTED
        // included, means the library refused a problem it must handle, and fails the test.
        static bool noKernels(hiptensorStatus_t status)
        {
            return status == HIPTENSOR_STATUS_ARCH_MISMATCH;
        }
    };
} // namespace

TEST_F(BruteForceSelectionTest, FailedWorkspaceAllocationFreesTheTensors)
{
    hiptensorOperationDescriptor_t op     = nullptr;
    auto                           status = contraction(kLargeExtent, op);
    if(noKernels(status))
    {
        GTEST_SKIP() << "The device has no contraction kernels";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    std::size_t freeBytes  = 0;
    std::size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);
    uint64_t const workspaceLimit = 2 * uint64_t(totalBytes);

    // The first call also lets the library and HIP set up whatever they keep for the process.
    hiptensorPlan_t plan = nullptr;
    status               = mApi.plan(op, plan, workspaceLimit);
    if(noKernels(status))
    {
        GTEST_SKIP() << "The device has no contraction kernels";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_ALLOC_FAILED);
    EXPECT_EQ(plan, nullptr);
    EXPECT_EQ(hipGetLastError(), hipSuccess);

    // The free memory is that of the whole device, which another process can change while it is
    // measured: the smallest loss of a few measurements counts. Each call would leak three
    // tensors (A, B and E) if they were not freed, in every measurement.
    constexpr int kCalls        = 4;
    constexpr int kMeasurements = 3;
    std::size_t   leastLost     = SIZE_MAX;
    for(int m = 0; m < kMeasurements && leastLost >= kLargeTensorBytes; m++)
    {
        std::size_t freeBefore = 0;
        ASSERT_EQ(hipMemGetInfo(&freeBefore, &totalBytes), hipSuccess);

        for(int i = 0; i < kCalls; i++)
        {
            EXPECT_EQ(mApi.plan(op, plan, workspaceLimit), HIPTENSOR_STATUS_ALLOC_FAILED);
            EXPECT_EQ(plan, nullptr);
            EXPECT_EQ(hipGetLastError(), hipSuccess);
        }

        std::size_t freeAfter = 0;
        ASSERT_EQ(hipMemGetInfo(&freeAfter, &totalBytes), hipSuccess);
        leastLost = std::min(leastLost, freeBefore > freeAfter ? freeBefore - freeAfter : 0);
    }
    EXPECT_LT(leastLost, kLargeTensorBytes)
        << kCalls << " failed plan creations lost " << leastLost << " bytes of device memory";
}

TEST_F(BruteForceSelectionTest, SelectionSucceedsAfterFailedWorkspaceAllocation)
{
    hiptensorOperationDescriptor_t large  = nullptr;
    auto                           status = contraction(kLargeExtent, large);
    if(noKernels(status))
    {
        GTEST_SKIP() << "The device has no contraction kernels";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    std::size_t freeBytes  = 0;
    std::size_t totalBytes = 0;
    ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);

    hiptensorPlan_t plan = nullptr;
    status               = mApi.plan(large, plan, 2 * uint64_t(totalBytes));
    if(noKernels(status))
    {
        GTEST_SKIP() << "The device has no contraction kernels";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_ALLOC_FAILED);

    // A small contraction then times its candidate kernels and selects one. (A sanity check: this
    // also holds without the fix, which already cleared HIP's last error.)
    hiptensorOperationDescriptor_t small = nullptr;
    ASSERT_EQ(contraction(32, small), HIPTENSOR_STATUS_SUCCESS);
    uint64_t workspaceSize = 0;
    ASSERT_EQ(mApi.estimate(small, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(mApi.plan(small, plan, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
    EXPECT_NE(plan, nullptr);
}
