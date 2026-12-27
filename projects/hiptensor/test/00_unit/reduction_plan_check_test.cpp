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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

// Shape checks of reductions.
//
// hiptensorCreateReduction rejects shapes no backend can reduce, and hands back no descriptor:
// C and D with different descriptors or modes, or a mode repeated within A or C, or a mode of C
// missing from A (HIPTENSOR_STATUS_NOT_SUPPORTED), and a mode of C whose extent differs from A's
// (HIPTENSOR_STATUS_INVALID_VALUE).
//
// hiptensorCreatePlan and hiptensorEstimateWorkspaceSize, with the CK backend, reject a reduction
// the CK reduction kernels cannot run (HIPTENSOR_STATUS_NOT_SUPPORTED), leaving the plan handle
// unchanged: an input of rank 7 (the kernels serve ranks 1 to 6), or data types the kernels do not
// serve. No tensor memory is allocated and no kernel is launched.

#include <gtest/gtest.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

#include <cstdint>
#include <vector>

namespace
{
    constexpr uint32_t alignment = 256;

    // Stored in the plan handle before hiptensorCreatePlan, to check that a failed call leaves
    // the handle unchanged. It is never destroyed.
    hiptensorPlan_t const kUnsetPlan = reinterpret_cast<hiptensorPlan_t>(0x1);

    class ReductionPlanCheckTest : public ::testing::Test
    {
    protected:
        // The plan expectations describe the CK backend's kernels, so the tests pin it.
        hiptensor_test::ScopedEnvironmentVariable mBackend{"HIPTENSOR_BACKEND", "ck"};
        hiptensor_test::ScopedEnvironmentVariable mBackendAb{"HIPTENSOR_BACKEND_AB", nullptr};

        void SetUp() override
        {
            auto status = hiptensorCreate(&mHandle);
            if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
            {
                GTEST_SKIP() << "Device not supported by hipTensor";
            }
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
            ASSERT_EQ(hiptensorCreatePlanPreference(
                          mHandle, &mPref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
                      HIPTENSOR_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(mPlan != kUnsetPlan && mPlan != nullptr)
            {
                hiptensorDestroyPlan(mPlan);
            }
            if(mOpDesc != nullptr)
            {
                hiptensorDestroyOperationDescriptor(mOpDesc);
            }
            for(auto desc : mTensors)
            {
                hiptensorDestroyTensorDescriptor(desc);
            }
            if(mPref != nullptr)
            {
                hiptensorDestroyPlanPreference(mPref);
            }
            if(mHandle != nullptr)
            {
                hiptensorDestroy(mHandle);
            }
        }

        // An FP32 tensor, packed unless `strides` is given.
        void makeTensor(std::vector<int64_t> const&  lengths,
                        hiptensorTensorDescriptor_t* desc,
                        std::vector<int64_t> const&  strides = {})
        {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(mHandle,
                                                      desc,
                                                      lengths.size(),
                                                      lengths.data(),
                                                      strides.empty() ? nullptr : strides.data(),
                                                      HIPTENSOR_R_32F,
                                                      alignment),
                      HIPTENSOR_STATUS_SUCCESS);
            mTensors.push_back(*desc);
        }

        hiptensorStatus_t createReduction(hiptensorTensorDescriptor_t  descA,
                                          std::vector<int32_t> const&  modeA,
                                          hiptensorTensorDescriptor_t  descC,
                                          std::vector<int32_t> const&  modeC,
                                          hiptensorTensorDescriptor_t  descD,
                                          std::vector<int32_t> const&  modeD,
                                          hiptensorComputeDescriptor_t compute
                                          = HIPTENSOR_COMPUTE_DESC_32F)
        {
            return hiptensorCreateReduction(mHandle,
                                            &mOpDesc,
                                            descA,
                                            modeA.data(),
                                            HIPTENSOR_OP_IDENTITY,
                                            descC,
                                            modeC.data(),
                                            HIPTENSOR_OP_IDENTITY,
                                            descD,
                                            modeD.data(),
                                            HIPTENSOR_OP_ADD,
                                            compute);
        }

        hiptensorStatus_t createPlan()
        {
            return hiptensorCreatePlan(mHandle, &mPlan, mOpDesc, mPref, 0);
        }

        hiptensorStatus_t estimateWorkspace(uint64_t& size)
        {
            return hiptensorEstimateWorkspaceSize(
                mHandle, mOpDesc, mPref, HIPTENSOR_WORKSPACE_DEFAULT, &size);
        }

        hiptensorHandle_t                        mHandle{};
        hiptensorPlanPreference_t                mPref{};
        hiptensorOperationDescriptor_t           mOpDesc{};
        hiptensorPlan_t                          mPlan = kUnsetPlan;
        std::vector<hiptensorTensorDescriptor_t> mTensors;
    };
} // namespace

// D_{n,m} = sum_k A_{m,n,k}: C and D carry a reordered subset of A's modes.
TEST_F(ReductionPlanCheckTest, SubsetOfModesIsPlanned)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 3, 4}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({3, 2}, &descCD));
    ASSERT_EQ(createReduction(descA, {'m', 'n', 'k'}, descCD, {'n', 'm'}, descCD, {'n', 'm'}),
              HIPTENSOR_STATUS_SUCCESS);

    uint64_t size = 1;
    EXPECT_EQ(estimateWorkspace(size), HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(size, 0u);
    EXPECT_EQ(createPlan(), HIPTENSOR_STATUS_SUCCESS);
    EXPECT_NE(mPlan, kUnsetPlan);
    EXPECT_NE(mPlan, nullptr);
}

TEST_F(ReductionPlanCheckTest, ModeMissingFromAReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2}, &descCD));
    EXPECT_EQ(createReduction(descA, {'m', 'k'}, descCD, {'x'}, descCD, {'x'}),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

TEST_F(ReductionPlanCheckTest, ModeRepeatedWithinAReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2}, &descCD));
    EXPECT_EQ(createReduction(descA, {'m', 'm', 'k'}, descCD, {'m'}, descCD, {'m'}),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

TEST_F(ReductionPlanCheckTest, ModeRepeatedWithinCReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2}, &descCD));
    EXPECT_EQ(createReduction(descA, {'m', 'k'}, descCD, {'m', 'm'}, descCD, {'m', 'm'}),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

TEST_F(ReductionPlanCheckTest, ExtentMismatchReturnsInvalidValue)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({4, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({5}, &descCD));
    EXPECT_EQ(createReduction(descA, {'m', 'k'}, descCD, {'m'}, descCD, {'m'}),
              HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(mOpDesc, nullptr);
}

TEST_F(ReductionPlanCheckTest, ModesOfDOtherThanCReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2}, &descCD));
    EXPECT_EQ(createReduction(descA, {'m', 'n', 'k'}, descCD, {'m', 'n'}, descCD, {'n', 'm'}),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

TEST_F(ReductionPlanCheckTest, StridesOfDOtherThanCReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descC{}, descD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2}, &descC));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2}, &descD, {1, 4}));
    EXPECT_EQ(createReduction(descA, {'m', 'n', 'k'}, descC, {'m', 'n'}, descD, {'m', 'n'}),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// The CK reduction kernels reduce inputs of rank 1 to 6.
TEST_F(ReductionPlanCheckTest, Rank7InputReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2, 2, 2, 2, 2, 2}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 2, 2, 2, 2, 2}, &descCD));
    std::vector<int32_t> const modeA{'a', 'b', 'c', 'd', 'e', 'f', 'g'};
    std::vector<int32_t> const modeCD{'a', 'b', 'c', 'd', 'e', 'f'};
    ASSERT_EQ(createReduction(descA, modeA, descCD, modeCD, descCD, modeCD),
              HIPTENSOR_STATUS_SUCCESS);

    uint64_t size = 0;
    EXPECT_EQ(estimateWorkspace(size), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(createPlan(), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mPlan, kUnsetPlan);
}

// The CK reduction kernels compute FP32 tensors in FP32 only.
TEST_F(ReductionPlanCheckTest, UnsupportedComputeTypeReturnsNotSupported)
{
    hiptensorTensorDescriptor_t descA{}, descCD{};
    ASSERT_NO_FATAL_FAILURE(makeTensor({2, 3}, &descA));
    ASSERT_NO_FATAL_FAILURE(makeTensor({2}, &descCD));
    ASSERT_EQ(createReduction(
                  descA, {'m', 'k'}, descCD, {'m'}, descCD, {'m'}, HIPTENSOR_COMPUTE_DESC_16F),
              HIPTENSOR_STATUS_SUCCESS);

    uint64_t size = 0;
    EXPECT_EQ(estimateWorkspace(size), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(createPlan(), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mPlan, kUnsetPlan);
}
