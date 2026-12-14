/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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

// An elementwise input may carry a strict subset of the output modes, in which case it is
// broadcast along the modes it lacks. What remains unsupported is an input
// mode that the output does not carry, since that would have to be reduced away.

#include <gtest/gtest.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

constexpr int32_t mMode = 'm';
constexpr int32_t nMode = 'n';

constexpr uint32_t alignment = 256;

// Runs `cleanup` when it goes out of scope, so an ASSERT_* that returns early cannot leak.
template <typename F>
struct ScopeExit
{
    F cleanup;
    ~ScopeExit()
    {
        cleanup();
    }
};
template <typename F>
ScopeExit(F) -> ScopeExit<F>;

// Fixture holding the descriptors shared by every case: a rank-2 {m,n} tensor, a rank-2 {n,m}
// tensor that only reorders those modes, a rank-1 {n} tensor holding a strict subset of them,
// and a rank-2 tensor whose extent along the second mode disagrees with the others'.
class ElementwiseModeTest : public ::testing::Test
{
protected:
    // The expectations describe the CK backend's kernels, so the tests pin it.
    hiptensor_test::ScopedEnvironmentVariable mBackend{"HIPTENSOR_BACKEND", "ck"};
    hiptensor_test::ScopedEnvironmentVariable mBackendAb{"HIPTENSOR_BACKEND_AB", nullptr};

    void SetUp() override
    {
        ASSERT_EQ(hiptensorCreate(&mHandle), HIPTENSOR_STATUS_SUCCESS);

        int64_t fullLengths[2]        = {2, 3};
        int64_t permutedLengths[2]    = {3, 2};
        int64_t subsetLengths[1]      = {3};
        int64_t wrongExtentLengths[2] = {2, 4};

        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      mHandle, &mFull, 2, fullLengths, nullptr, HIPTENSOR_R_32F, alignment),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      mHandle, &mPermuted, 2, permutedLengths, nullptr, HIPTENSOR_R_32F, alignment),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      mHandle, &mSubset, 1, subsetLengths, nullptr, HIPTENSOR_R_32F, alignment),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(
            hiptensorCreateTensorDescriptor(
                mHandle, &mWrongExtent, 2, wrongExtentLengths, nullptr, HIPTENSOR_R_32F, alignment),
            HIPTENSOR_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        hiptensorDestroyTensorDescriptor(mWrongExtent);
        hiptensorDestroyTensorDescriptor(mSubset);
        hiptensorDestroyTensorDescriptor(mPermuted);
        hiptensorDestroyTensorDescriptor(mFull);
        hiptensorDestroy(mHandle);
    }

    hiptensorHandle_t           mHandle{};
    hiptensorTensorDescriptor_t mFull{};
    hiptensorTensorDescriptor_t mPermuted{};
    hiptensorTensorDescriptor_t mSubset{};
    hiptensorTensorDescriptor_t mWrongExtent{};

    int32_t mFullModes[2]     = {mMode, nMode};
    int32_t mPermutedModes[2] = {nMode, mMode};
    int32_t mSubsetModes[1]   = {nMode};
    int32_t mRepeatedModes[2] = {nMode, nMode};
};

TEST_F(ElementwiseModeTest, PermutationWithSubsetModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         mSubset,
                                         mSubsetModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

// The output has to carry every mode of the operation, so an input mode missing from it would
// have to be reduced away rather than broadcast.
TEST_F(ElementwiseModeTest, PermutationWithModeMissingFromOutputReturnsNotSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    EXPECT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mSubset,
                                         mSubsetModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
}

// A shared mode with disagreeing extents would send the walk over the output's index space
// past the end of the input.
TEST_F(ElementwiseModeTest, PermutationWithMismatchedExtentReturnsInvalidValue)
{
    hiptensorOperationDescriptor_t opDesc{};
    EXPECT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         mWrongExtent,
                                         mFullModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_INVALID_VALUE);
}

// A tensor that names the same mode twice cannot be aligned to the output's mode order.
TEST_F(ElementwiseModeTest, PermutationWithRepeatedModeReturnsNotSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    EXPECT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         mFull,
                                         mRepeatedModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
}

TEST_F(ElementwiseModeTest, PermutationWithReorderedModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mPermuted,
                                         mPermutedModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

// Permute does not convert types, so an output whose data type differs from the input's has no
// matching kernel and is rejected when the plan is created.
TEST_F(ElementwiseModeTest, PermutationWithMismatchedOutputTypeReturnsNotSupported)
{
    int64_t                     lengths[2] = {2, 3};
    hiptensorTensorDescriptor_t bf16Desc{};
    ASSERT_EQ(hiptensorCreateTensorDescriptor(
                  mHandle, &bf16Desc, 2, lengths, nullptr, HIPTENSOR_R_16BF, alignment),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyBf16Desc{[&] { hiptensorDestroyTensorDescriptor(bf16Desc); }};

    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreatePermutation(mHandle,
                                         &opDesc,
                                         bf16Desc,
                                         mFullModes,
                                         HIPTENSOR_OP_IDENTITY,
                                         mFull,
                                         mFullModes,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyOpDesc{[&] { hiptensorDestroyOperationDescriptor(opDesc); }};

    hiptensorPlanPreference_t pref{};
    ASSERT_EQ(hiptensorCreatePlanPreference(
                  mHandle, &pref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyPref{[&] { hiptensorDestroyPlanPreference(pref); }};

    // A failed call leaves the plan handle unchanged, so the sentinel is only destroyed if a plan
    // was created after all.
    auto const      unsetPlan = reinterpret_cast<hiptensorPlan_t>(0x1);
    hiptensorPlan_t plan      = unsetPlan;
    ScopeExit       destroyPlan{[&] {
        if(plan != unsetPlan && plan != nullptr)
        {
            hiptensorDestroyPlan(plan);
        }
    }};
    EXPECT_EQ(hiptensorCreatePlan(mHandle, &plan, opDesc, pref, 0), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(plan, unsetPlan);
}

TEST_F(ElementwiseModeTest, BinaryWithSubsetModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreateElementwiseBinary(mHandle,
                                               &opDesc,
                                               mSubset,
                                               mSubsetModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mFull,
                                               mFullModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mFull,
                                               mFullModes,
                                               HIPTENSOR_OP_ADD,
                                               HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

// D carries every mode of the operation, so an input mode it lacks stays unsupported even
// though a subset is now fine.
TEST_F(ElementwiseModeTest, BinaryWithModeMissingFromOutputReturnsNotSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    EXPECT_EQ(hiptensorCreateElementwiseBinary(mHandle,
                                               &opDesc,
                                               mFull,
                                               mFullModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mSubset,
                                               mSubsetModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mSubset,
                                               mSubsetModes,
                                               HIPTENSOR_OP_ADD,
                                               HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
}

TEST_F(ElementwiseModeTest, BinaryWithReorderedModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreateElementwiseBinary(mHandle,
                                               &opDesc,
                                               mFull,
                                               mFullModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mFull,
                                               mFullModes,
                                               HIPTENSOR_OP_IDENTITY,
                                               mPermuted,
                                               mPermutedModes,
                                               HIPTENSOR_OP_ADD,
                                               HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

// The reproducer from issue(https://github.com/ROCm/ROCm/issues/6560): A{n} against B, C and D of {m,n}.
TEST_F(ElementwiseModeTest, TrinaryWithSubsetModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreateElementwiseTrinary(mHandle,
                                                &opDesc,
                                                mSubset,
                                                mSubsetModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

TEST_F(ElementwiseModeTest, TrinaryWithModeMissingFromOutputReturnsNotSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    EXPECT_EQ(hiptensorCreateElementwiseTrinary(mHandle,
                                                &opDesc,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mSubset,
                                                mSubsetModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mSubset,
                                                mSubsetModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mSubset,
                                                mSubsetModes,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_NOT_SUPPORTED);
}

TEST_F(ElementwiseModeTest, TrinaryWithReorderedModesIsSupported)
{
    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreateElementwiseTrinary(mHandle,
                                                &opDesc,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mPermuted,
                                                mPermutedModes,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    hiptensorDestroyOperationDescriptor(opDesc);
}

// D must have the same data type as C: no instance converts types on output, so a mismatch is
// rejected when the plan is created.
TEST_F(ElementwiseModeTest, TrinaryWithMismatchedOutputTypeReturnsNotSupported)
{
    int64_t                     lengths[2] = {2, 3};
    hiptensorTensorDescriptor_t f16Desc{};
    ASSERT_EQ(hiptensorCreateTensorDescriptor(
                  mHandle, &f16Desc, 2, lengths, nullptr, HIPTENSOR_R_16F, alignment),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyF16Desc{[&] { hiptensorDestroyTensorDescriptor(f16Desc); }};

    hiptensorOperationDescriptor_t opDesc{};
    ASSERT_EQ(hiptensorCreateElementwiseTrinary(mHandle,
                                                &opDesc,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                mFull,
                                                mFullModes,
                                                HIPTENSOR_OP_IDENTITY,
                                                f16Desc,
                                                mFullModes,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyOpDesc{[&] { hiptensorDestroyOperationDescriptor(opDesc); }};

    hiptensorPlanPreference_t pref{};
    ASSERT_EQ(hiptensorCreatePlanPreference(
                  mHandle, &pref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
              HIPTENSOR_STATUS_SUCCESS);
    ScopeExit destroyPref{[&] { hiptensorDestroyPlanPreference(pref); }};

    // A failed call leaves the plan handle unchanged, so the sentinel is only destroyed if a plan
    // was created after all.
    auto const      unsetPlan = reinterpret_cast<hiptensorPlan_t>(0x1);
    hiptensorPlan_t plan      = unsetPlan;
    ScopeExit       destroyPlan{[&] {
        if(plan != unsetPlan && plan != nullptr)
        {
            hiptensorDestroyPlan(plan);
        }
    }};
    EXPECT_EQ(hiptensorCreatePlan(mHandle, &plan, opDesc, pref, 0), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(plan, unsetPlan);
}
