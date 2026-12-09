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

// Mode validation of contractions. hiptensorCreateContraction and
// hiptensorCreateContractionTrinary reject modes that do not describe a contraction: a mode
// repeated within a tensor, a mode of extent above 1 carried by one tensor only, or an additive
// input (C, or D of a trinary contraction) that does not carry the output's modes return
// NOT_SUPPORTED; a mode with different extents in two tensors returns INVALID_VALUE. A mode of
// extent 1 carried by one tensor only is accepted, and plans are created for it. Contractions
// that the Composable Kernel contraction kernels cannot address (no M or no N mode, more modes in
// a group than the kernels have slots for, or a complex contraction whose C is laid out
// differently from D) are created, but hiptensorCreatePlan and hiptensorEstimateWorkspaceSize
// return NOT_SUPPORTED for them, and the plan handle is left unchanged. Creating a plan with
// HIPTENSOR_ALGO_DEFAULT times the candidate kernels on the tiny tensors of the problem, with the
// workspace that hiptensorEstimateWorkspaceSize reports.

#include <gtest/gtest.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

#include <cstdint>
#include <string>
#include <vector>

#define SKIP_ON_ARCH_MISMATCH(status)                                                  \
    if((status) == HIPTENSOR_STATUS_ARCH_MISMATCH)                                     \
    {                                                                                  \
        GTEST_SKIP() << "The device has no contraction kernels for this compute type"; \
    }

namespace
{
    constexpr uint32_t kAlignment = 256;

    // Stands in for the caller's previous plan handle. Never dereferenced or destroyed.
    char                  sentinelStorage;
    hiptensorPlan_t const kSentinelPlan = reinterpret_cast<hiptensorPlan_t>(&sentinelStorage);

    // A tensor and the modes it is given to the create function with.
    struct Operand
    {
        hiptensorTensorDescriptor_t desc = nullptr;
        std::vector<int32_t>        modes;
    };

    class ContractionModeValidationTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            ASSERT_EQ(hiptensorCreate(&mHandle), HIPTENSOR_STATUS_SUCCESS);
            ASSERT_EQ(hiptensorCreatePlanPreference(
                          mHandle, &mPref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
                      HIPTENSOR_STATUS_SUCCESS);
        }

        void TearDown() override
        {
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

        // A tensor with the given modes and extents, packed unless strides are given.
        Operand operand(std::vector<int32_t> const& modes,
                        std::vector<int64_t> const& lengths,
                        hiptensorDataType_t         type    = HIPTENSOR_R_32F,
                        std::vector<int64_t> const& strides = {})
        {
            Operand result{nullptr, modes};
            EXPECT_EQ(hiptensorCreateTensorDescriptor(mHandle,
                                                      &result.desc,
                                                      static_cast<uint32_t>(lengths.size()),
                                                      lengths.data(),
                                                      strides.empty() ? nullptr : strides.data(),
                                                      type,
                                                      kAlignment),
                      HIPTENSOR_STATUS_SUCCESS);
            if(result.desc != nullptr)
            {
                mTensors.push_back(result.desc);
            }
            return result;
        }

        // D = A * B (+ C when C is given).
        hiptensorStatus_t createContraction(Operand const&               A,
                                            Operand const&               B,
                                            Operand const*               C,
                                            Operand const&               D,
                                            hiptensorComputeDescriptor_t compute
                                            = HIPTENSOR_COMPUTE_DESC_32F)
        {
            return hiptensorCreateContraction(mHandle,
                                              &mOpDesc,
                                              A.desc,
                                              A.modes.data(),
                                              HIPTENSOR_OP_IDENTITY,
                                              B.desc,
                                              B.modes.data(),
                                              HIPTENSOR_OP_IDENTITY,
                                              C != nullptr ? C->desc : nullptr,
                                              C != nullptr ? C->modes.data() : nullptr,
                                              HIPTENSOR_OP_IDENTITY,
                                              D.desc,
                                              D.modes.data(),
                                              compute);
        }

        // E = A * B * C (+ D when D is given).
        hiptensorStatus_t createTrinary(Operand const& A,
                                        Operand const& B,
                                        Operand const& C,
                                        Operand const* D,
                                        Operand const& E)
        {
            return hiptensorCreateContractionTrinary(mHandle,
                                                     &mOpDesc,
                                                     A.desc,
                                                     A.modes.data(),
                                                     HIPTENSOR_OP_IDENTITY,
                                                     B.desc,
                                                     B.modes.data(),
                                                     HIPTENSOR_OP_IDENTITY,
                                                     C.desc,
                                                     C.modes.data(),
                                                     HIPTENSOR_OP_IDENTITY,
                                                     D != nullptr ? D->desc : nullptr,
                                                     D != nullptr ? D->modes.data() : nullptr,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     E.desc,
                                                     E.modes.data(),
                                                     HIPTENSOR_COMPUTE_DESC_32F);
        }

        hiptensorStatus_t estimateWorkspace(uint64_t* workspaceSize = nullptr)
        {
            uint64_t size   = 0;
            auto     status = hiptensorEstimateWorkspaceSize(
                mHandle, mOpDesc, mPref, HIPTENSOR_WORKSPACE_DEFAULT, &size);
            if(workspaceSize != nullptr)
            {
                *workspaceSize = size;
            }
            return status;
        }

        // Plan creation and the workspace estimate both refuse the operation in mOpDesc, and
        // the plan handle is left unchanged.
        void expectPlanNotSupported()
        {
            EXPECT_EQ(estimateWorkspace(), HIPTENSOR_STATUS_NOT_SUPPORTED);

            hiptensorPlan_t plan = kSentinelPlan;
            EXPECT_EQ(hiptensorCreatePlan(mHandle, &plan, mOpDesc, mPref, 0),
                      HIPTENSOR_STATUS_NOT_SUPPORTED);
            EXPECT_EQ(plan, kSentinelPlan);
            if(plan != kSentinelPlan && plan != nullptr)
            {
                hiptensorDestroyPlan(plan);
            }
        }

        // Plan creation and the workspace estimate both accept the operation in mOpDesc. The plan
        // is given the estimated workspace, which bounds the workspace buffer allocated while the
        // candidate kernels are timed.
        void expectPlanCreated()
        {
            uint64_t workspaceSize = 0;
            ASSERT_EQ(estimateWorkspace(&workspaceSize), HIPTENSOR_STATUS_SUCCESS);

            hiptensorPlan_t plan = nullptr;
            EXPECT_EQ(hiptensorCreatePlan(mHandle, &plan, mOpDesc, mPref, workspaceSize),
                      HIPTENSOR_STATUS_SUCCESS);
            if(plan != nullptr)
            {
                hiptensorDestroyPlan(plan);
            }
        }

        hiptensorHandle_t                        mHandle = nullptr;
        hiptensorPlanPreference_t                mPref   = nullptr;
        hiptensorOperationDescriptor_t           mOpDesc = nullptr;
        std::vector<hiptensorTensorDescriptor_t> mTensors;
    };

    // The plan expectations describe the Composable Kernel contraction kernels, so these tests
    // pin that backend.
    class ContractionCkModeLimitTest : public ContractionModeValidationTest
    {
    protected:
        hiptensor_test::ScopedBackend mBackend{"ck"};
    };
} // namespace

// D{m,n} = A{m,k,k} * B{k,n}: a diagonal of A, not a contraction.
TEST_F(ContractionModeValidationTest, RepeatedModeReturnsNotSupported)
{
    auto A = operand({'m', 'k', 'k'}, {2, 3, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto D = operand({'m', 'n'}, {2, 4});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// The modes are often small numbers, as in D{0,1} = A{0,2,2} * B{2,1}: the error message names
// mode 2 by its value (a mode printed as a character would show a control character, or end the
// message for 0).
TEST_F(ContractionModeValidationTest, ErrorMessageNamesNumericModes)
{
    static std::string sErrors;
    struct ErrorLog
    {
        ErrorLog()
        {
            sErrors.clear();
            hiptensorLoggerSetCallback([](int32_t, const char*, const char* msg) {
                sErrors += msg;
                sErrors += '\n';
            });
            hiptensorLoggerSetMask(HIPTENSOR_LOG_LEVEL_ERROR);
        }
        ~ErrorLog()
        {
            hiptensorLoggerSetMask(HIPTENSOR_LOG_LEVEL_OFF);
            hiptensorLoggerSetCallback(nullptr);
        }
    } errorLog;

    auto A = operand({0, 2, 2}, {2, 3, 3});
    auto B = operand({2, 1}, {3, 4});
    auto D = operand({0, 1}, {2, 4});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_NE(sErrors.find("mode 2 is repeated within A"), std::string::npos) << sErrors;

    // Mode 0 of D has extent 2 in D but 3 in A.
    auto A0 = operand({0, 2}, {3, 3});
    auto B0 = operand({2, 1}, {3, 4});
    auto D0 = operand({0, 1}, {2, 4});
    sErrors.clear();
    status = createContraction(A0, B0, nullptr, D0);
    EXPECT_EQ(status, HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_NE(sErrors.find("Mode 0 has a different extent"), std::string::npos) << sErrors;
}

// Mode 'p' is carried by A only and has extent 2, so it would be summed away before the
// contraction.
TEST_F(ContractionModeValidationTest, InputModeOfOneTensorReturnsNotSupported)
{
    auto A = operand({'m', 'k', 'p'}, {2, 3, 2});
    auto B = operand({'k', 'n'}, {3, 4});
    auto D = operand({'m', 'n'}, {2, 4});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// Mode 'q' of D, of extent 2, is carried by neither input.
TEST_F(ContractionModeValidationTest, OutputModeOfNoInputReturnsNotSupported)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto D = operand({'m', 'n', 'q'}, {2, 4, 2});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// Mode 'k' has extent 3 in A but 4 in B.
TEST_F(ContractionModeValidationTest, MismatchedExtentReturnsInvalidValue)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {4, 5});
    auto D = operand({'m', 'n'}, {2, 5});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(mOpDesc, nullptr);
}

// C carries mode 'k', which D does not.
TEST_F(ContractionModeValidationTest, CWithOtherModesReturnsNotSupported)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'m', 'k'}, {2, 3});
    auto D = operand({'m', 'n'}, {2, 4});

    auto status = createContraction(A, B, &C, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// Mode 'n' has extent 5 in C but 4 in D.
TEST_F(ContractionModeValidationTest, CWithMismatchedExtentReturnsInvalidValue)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'m', 'n'}, {2, 5});
    auto D = operand({'m', 'n'}, {2, 4});

    auto status = createContraction(A, B, &C, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(mOpDesc, nullptr);
}

// C may carry D's modes in another order.
TEST_F(ContractionModeValidationTest, CWithReorderedModesIsSupported)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'n', 'm'}, {4, 2});
    auto D = operand({'m', 'n'}, {2, 4});

    auto status = createContraction(A, B, &C, D);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
}

// E{m,p} = A{m,k} * B{k,n} * C{n,p}, where 'n' has extent 4 in B but 5 in C.
TEST_F(ContractionModeValidationTest, TrinaryMismatchedExtentReturnsInvalidValue)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'n', 'p'}, {5, 6});
    auto E = operand({'m', 'p'}, {2, 6});

    auto status = createTrinary(A, B, C, nullptr, E);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(mOpDesc, nullptr);
}

// Mode 'q' is carried by C only.
TEST_F(ContractionModeValidationTest, TrinaryModeOfOneTensorReturnsNotSupported)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'n', 'p', 'q'}, {4, 6, 2});
    auto E = operand({'m', 'p'}, {2, 6});

    auto status = createTrinary(A, B, C, nullptr, E);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(mOpDesc, nullptr);
}

// Mode 'p' has extent 7 in D but 6 in E.
TEST_F(ContractionModeValidationTest, TrinaryDWithMismatchedExtentReturnsInvalidValue)
{
    auto A = operand({'m', 'k'}, {2, 3});
    auto B = operand({'k', 'n'}, {3, 4});
    auto C = operand({'n', 'p'}, {4, 6});
    auto D = operand({'m', 'p'}, {2, 7});
    auto E = operand({'m', 'p'}, {2, 6});

    auto status = createTrinary(A, B, C, &D, E);
    SKIP_ON_ARCH_MISMATCH(status);
    EXPECT_EQ(status, HIPTENSOR_STATUS_INVALID_VALUE);
    EXPECT_EQ(mOpDesc, nullptr);
}

// D{m} = A{m,k} * B{k}: B carries no mode of D, so the contraction has no N mode.
TEST_F(ContractionCkModeLimitTest, NoNModeIsNotSupportedByPlan)
{
    auto A = operand({'m', 'k'}, {4, 3});
    auto B = operand({'k'}, {3});
    auto D = operand({'m'}, {4});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanNotSupported();
}

// Mode 'x' is carried by A only but has extent 1, so it moves no element and the contraction is
// D{m,n} = A{m,k} * B{k,n}.
TEST_F(ContractionCkModeLimitTest, InputModeOfExtentOneIsSupported)
{
    auto A = operand({'m', 'k', 'x'}, {8, 5, 1});
    auto B = operand({'k', 'n'}, {5, 6});
    auto D = operand({'m', 'n'}, {8, 6});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanCreated();
}

// Mode 'y' is carried by D only but has extent 1, so D{m,y,n} holds D{m,n}.
TEST_F(ContractionCkModeLimitTest, OutputModeOfExtentOneIsSupported)
{
    auto A = operand({'m', 'k'}, {8, 5});
    auto B = operand({'k', 'n'}, {5, 6});
    auto D = operand({'m', 'y', 'n'}, {8, 1, 6});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanCreated();
}

// Seven M modes, one more than the kernels address.
TEST_F(ContractionCkModeLimitTest, TooManyMModesIsNotSupportedByPlan)
{
    auto A = operand({'a', 'b', 'c', 'd', 'e', 'f', 'g', 'k'}, {2, 2, 2, 2, 2, 2, 2, 2});
    auto B = operand({'k', 'n'}, {2, 2});
    auto D = operand({'a', 'b', 'c', 'd', 'e', 'f', 'g', 'n'}, {2, 2, 2, 2, 2, 2, 2, 2});

    auto status = createContraction(A, B, nullptr, D);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanNotSupported();
}

// The complex kernels read C with D's strides, so a C laid out differently from D is refused.
TEST_F(ContractionCkModeLimitTest, ComplexCWithOtherLayoutIsNotSupportedByPlan)
{
    auto A = operand({'m', 'k'}, {4, 3}, HIPTENSOR_C_32F);
    auto B = operand({'k', 'n'}, {3, 5}, HIPTENSOR_C_32F);
    auto C = operand({'m', 'n'}, {4, 5}, HIPTENSOR_C_32F, {5, 1});
    auto D = operand({'m', 'n'}, {4, 5}, HIPTENSOR_C_32F, {1, 4});

    auto status = createContraction(A, B, &C, D, HIPTENSOR_COMPUTE_DESC_C32F);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanNotSupported();
}

// A C with D's layout, though its modes are listed in another order, is accepted.
TEST_F(ContractionCkModeLimitTest, ComplexCWithSameLayoutIsEstimated)
{
    auto A = operand({'m', 'k'}, {4, 3}, HIPTENSOR_C_32F);
    auto B = operand({'k', 'n'}, {3, 5}, HIPTENSOR_C_32F);
    auto C = operand({'n', 'm'}, {5, 4}, HIPTENSOR_C_32F, {4, 1});
    auto D = operand({'m', 'n'}, {4, 5}, HIPTENSOR_C_32F, {1, 4});

    auto status = createContraction(A, B, &C, D, HIPTENSOR_COMPUTE_DESC_C32F);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    EXPECT_EQ(estimateWorkspace(), HIPTENSOR_STATUS_SUCCESS);
}

// E{n} = A{i,k} * B{k} * C{i,n}: the first step, T{i} = A{i,k} * B{k}, has no N mode.
TEST_F(ContractionCkModeLimitTest, TrinaryStepWithoutNModeIsNotSupportedByPlan)
{
    auto A = operand({'i', 'k'}, {4, 3});
    auto B = operand({'k'}, {3});
    auto C = operand({'i', 'n'}, {4, 5});
    auto E = operand({'n'}, {5});

    auto status = createTrinary(A, B, C, nullptr, E);
    SKIP_ON_ARCH_MISMATCH(status);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    expectPlanNotSupported();
}
