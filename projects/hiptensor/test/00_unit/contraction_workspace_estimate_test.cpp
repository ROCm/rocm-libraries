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

// The workspace of contraction plans with the Composable Kernel backend:
//  - hiptensorEstimateWorkspaceSize, with a preference fresh from hiptensorCreatePlanPreference,
//    covers what a plan created with the estimate as its limit requires, and the plan is created.
//  - HIPTENSOR_PLAN_REQUIRED_WORKSPACE is what the plan's kernels need, not the limit it was
//    created with, and the plan runs with exactly that much workspace.
//  - A trinary contraction holds its intermediate tensor T in the workspace, so plan creation
//    with a limit smaller than T fails with HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE and leaves
//    the caller's plan handle unchanged.
//  - The estimate of a trinary contraction no kernel can run (C of another type than B) is T
//    alone, and plan creation returns HIPTENSOR_STATUS_NOT_SUPPORTED.
// The cases pin the Composable Kernel backend, whose kernels they describe.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "api_test_helpers.hpp"

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;

    // Stands in for the caller's previous plan handle. Never dereferenced or destroyed.
    char                  sentinelStorage;
    hiptensorPlan_t const kSentinelPlan = reinterpret_cast<hiptensorPlan_t>(&sentinelStorage);

    // More than any kernel of these small problems needs.
    constexpr uint64_t kLargeLimit = uint64_t(1) << 20;

    constexpr int64_t kM = 32, kN = 32, kJ = 32, kK = 8;

    // T[m,j] of the trinary contraction below, in f32.
    constexpr uint64_t kIntermediateBytes = kM * kJ * sizeof(float);

    bool isUnsupported(hiptensorStatus_t status)
    {
        return status == HIPTENSOR_STATUS_ARCH_MISMATCH || status == HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    struct PlanPreference
    {
        hiptensorPlanPreference_t pref = nullptr;
        ~PlanPreference()
        {
            if(pref)
            {
                static_cast<void>(hiptensorDestroyPlanPreference(pref));
            }
        }
    };

    class ContractionWorkspaceTest : public ::testing::Test
    {
    protected:
        hiptensor_test::ScopedBackend mBackend{"ck"};
        PlanPreference                mPref;
        ApiObjects                    mApi;

        void SetUp() override
        {
            ASSERT_EQ(
                hiptensorCreatePlanPreference(
                    mApi.handle, &mPref.pref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
                HIPTENSOR_STATUS_SUCCESS);
        }

        hiptensorTensorDescriptor_t tensor(std::vector<int64_t> const& lens,
                                           hiptensorDataType_t         type = HIPTENSOR_R_32F)
        {
            return mApi.tensor(lens, {}, type);
        }

        // D[m,n] = A[m,k] * B[n,k]; nullptr when the device has no contraction kernels.
        hiptensorOperationDescriptor_t contraction()
        {
            int32_t const                  modeA[] = {'m', 'k'};
            int32_t const                  modeB[] = {'n', 'k'};
            int32_t const                  modeD[] = {'m', 'n'};
            hiptensorOperationDescriptor_t op      = nullptr;
            auto                           status  = hiptensorCreateContraction(mApi.handle,
                                                     &op,
                                                     tensor({kM, kK}),
                                                     modeA,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     tensor({kN, kK}),
                                                     modeB,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     nullptr,
                                                     nullptr,
                                                     HIPTENSOR_OP_IDENTITY,
                                                     tensor({kM, kN}),
                                                     modeD,
                                                     HIPTENSOR_COMPUTE_DESC_32F);
            mApi.keep(op);
            EXPECT_TRUE(status == HIPTENSOR_STATUS_SUCCESS || isUnsupported(status)) << status;
            return status == HIPTENSOR_STATUS_SUCCESS ? op : nullptr;
        }

        // E[n,m] = A[m,k] * B[j,k] * C[n,j], through T[m,j] = A * B, with C of type typeC and the
        // others f32; nullptr when the device has no contraction kernels.
        hiptensorOperationDescriptor_t trinaryContraction(hiptensorDataType_t typeC
                                                          = HIPTENSOR_R_32F)
        {
            int32_t const                  modeA[] = {'m', 'k'};
            int32_t const                  modeB[] = {'j', 'k'};
            int32_t const                  modeC[] = {'n', 'j'};
            int32_t const                  modeE[] = {'n', 'm'};
            hiptensorOperationDescriptor_t op      = nullptr;
            auto                           status  = hiptensorCreateContractionTrinary(mApi.handle,
                                                            &op,
                                                            tensor({kM, kK}),
                                                            modeA,
                                                            HIPTENSOR_OP_IDENTITY,
                                                            tensor({kJ, kK}),
                                                            modeB,
                                                            HIPTENSOR_OP_IDENTITY,
                                                            tensor({kN, kJ}, typeC),
                                                            modeC,
                                                            HIPTENSOR_OP_IDENTITY,
                                                            nullptr,
                                                            nullptr,
                                                            HIPTENSOR_OP_IDENTITY,
                                                            tensor({kN, kM}),
                                                            modeE,
                                                            HIPTENSOR_COMPUTE_DESC_32F);
            mApi.keep(op);
            EXPECT_TRUE(status == HIPTENSOR_STATUS_SUCCESS || isUnsupported(status)) << status;
            return status == HIPTENSOR_STATUS_SUCCESS ? op : nullptr;
        }

        uint64_t estimate(hiptensorOperationDescriptor_t op, hiptensorWorksizePreference_t pref)
        {
            uint64_t workspaceSize = ~uint64_t(0);
            EXPECT_EQ(
                hiptensorEstimateWorkspaceSize(mApi.handle, op, mPref.pref, pref, &workspaceSize),
                HIPTENSOR_STATUS_SUCCESS);
            return workspaceSize;
        }

        // Creates a plan owned by mApi; plan is left as is when the creation fails.
        hiptensorStatus_t
            createPlan(hiptensorOperationDescriptor_t op, uint64_t limit, hiptensorPlan_t& plan)
        {
            auto status = hiptensorCreatePlan(mApi.handle, &plan, op, mPref.pref, limit);
            if(status == HIPTENSOR_STATUS_SUCCESS)
            {
                mApi.plans.push_back(plan);
            }
            return status;
        }

        uint64_t requiredWorkspace(hiptensorPlan_t plan)
        {
            uint64_t required = ~uint64_t(0);
            EXPECT_EQ(hiptensorPlanGetAttribute(mApi.handle,
                                                plan,
                                                HIPTENSOR_PLAN_REQUIRED_WORKSPACE,
                                                &required,
                                                sizeof(required)),
                      HIPTENSOR_STATUS_SUCCESS);
            return required;
        }

        // Plans op with each estimate as its limit and checks that the plan requires at most the
        // estimate; then with a limit above every estimate, and checks that the plan still
        // requires at most the largest estimate. Returns that last plan.
        hiptensorPlan_t checkEstimatesCoverRequiredWorkspace(hiptensorOperationDescriptor_t op,
                                                             uint64_t                       minimum)
        {
            uint64_t const least   = estimate(op, HIPTENSOR_WORKSPACE_MIN);
            uint64_t const typical = estimate(op, HIPTENSOR_WORKSPACE_DEFAULT);
            uint64_t const most    = estimate(op, HIPTENSOR_WORKSPACE_MAX);
            EXPECT_GE(least, minimum);
            EXPECT_LE(least, typical);
            EXPECT_LE(typical, most);

            for(uint64_t limit : {least, typical, most})
            {
                hiptensorPlan_t plan   = nullptr;
                auto            status = createPlan(op, limit, plan);
                if(isUnsupported(status))
                {
                    return nullptr;
                }
                EXPECT_EQ(status, HIPTENSOR_STATUS_SUCCESS) << "limit " << limit;
                if(status == HIPTENSOR_STATUS_SUCCESS)
                {
                    auto required = requiredWorkspace(plan);
                    EXPECT_GE(required, minimum) << "limit " << limit;
                    EXPECT_LE(required, limit);
                }
            }

            hiptensorPlan_t plan   = nullptr;
            auto            status = createPlan(op, most + kLargeLimit, plan);
            EXPECT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
            if(status != HIPTENSOR_STATUS_SUCCESS)
            {
                return nullptr;
            }
            auto required = requiredWorkspace(plan);
            EXPECT_GE(required, minimum);
            EXPECT_LE(required, most) << "the plan reports its limit, not what its kernels need";
            return plan;
        }

        std::unique_ptr<DeviceBuffer<unsigned char>> allocate(uint64_t bytes)
        {
            if(bytes == 0)
            {
                return nullptr;
            }
            return std::make_unique<DeviceBuffer<unsigned char>>(std::vector<unsigned char>(bytes));
        }
    };
} // namespace

TEST_F(ContractionWorkspaceTest, EstimateCoversRequiredWorkspace)
{
    auto op = contraction();
    if(op == nullptr)
    {
        GTEST_SKIP() << "This contraction is not supported on this device";
    }

    hiptensorPlan_t plan = nullptr;
    ASSERT_NO_FATAL_FAILURE(plan = checkEstimatesCoverRequiredWorkspace(op, 0));
    if(plan == nullptr)
    {
        if(!HasFailure())
        {
            GTEST_SKIP() << "No kernel for this contraction on this device";
        }
        return;
    }

    // The plan runs with exactly the workspace it requires.
    auto const          required = requiredWorkspace(plan);
    float const         alpha    = 1.0f;
    DeviceBuffer<float> a(std::vector<float>(kM * kK, 1.0f));
    DeviceBuffer<float> b(std::vector<float>(kN * kK, 1.0f));
    DeviceBuffer<float> d(std::vector<float>(kM * kN, 0.0f));
    auto                workspace = allocate(required);
    EXPECT_EQ(hiptensorContract(mApi.handle,
                                plan,
                                &alpha,
                                a.ptr,
                                b.ptr,
                                nullptr,
                                nullptr,
                                d.ptr,
                                workspace ? workspace->ptr : nullptr,
                                required,
                                nullptr),
              HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for(float value : d.read())
    {
        ASSERT_EQ(value, static_cast<float>(kK));
    }
}

TEST_F(ContractionWorkspaceTest, TrinaryEstimateCoversRequiredWorkspace)
{
    auto op = trinaryContraction();
    if(op == nullptr)
    {
        GTEST_SKIP() << "This contraction is not supported on this device";
    }

    hiptensorPlan_t plan = nullptr;
    ASSERT_NO_FATAL_FAILURE(plan = checkEstimatesCoverRequiredWorkspace(op, kIntermediateBytes));
    if(plan == nullptr)
    {
        if(!HasFailure())
        {
            GTEST_SKIP() << "No kernel for this contraction on this device";
        }
        return;
    }

    // The plan runs with exactly the workspace it requires, which holds T.
    auto const          required = requiredWorkspace(plan);
    float const         alpha    = 1.0f;
    DeviceBuffer<float> a(std::vector<float>(kM * kK, 1.0f));
    DeviceBuffer<float> b(std::vector<float>(kJ * kK, 1.0f));
    DeviceBuffer<float> c(std::vector<float>(kN * kJ, 1.0f));
    DeviceBuffer<float> e(std::vector<float>(kN * kM, 0.0f));
    auto                workspace = allocate(required);
    ASSERT_TRUE(workspace != nullptr);
    EXPECT_EQ(hiptensorContractTrinary(mApi.handle,
                                       plan,
                                       &alpha,
                                       a.ptr,
                                       b.ptr,
                                       c.ptr,
                                       nullptr,
                                       nullptr,
                                       e.ptr,
                                       workspace->ptr,
                                       required,
                                       nullptr),
              HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for(float value : e.read())
    {
        ASSERT_EQ(value, static_cast<float>(kK * kJ));
    }
}

TEST_F(ContractionWorkspaceTest, TrinaryLimitSmallerThanIntermediateIsRefused)
{
    auto op = trinaryContraction();
    if(op == nullptr)
    {
        GTEST_SKIP() << "This contraction is not supported on this device";
    }

    hiptensorPlan_t plan   = nullptr;
    auto            status = createPlan(op, estimate(op, HIPTENSOR_WORKSPACE_DEFAULT), plan);
    if(isUnsupported(status))
    {
        GTEST_SKIP() << "No kernel for this contraction on this device";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    for(uint64_t limit : {uint64_t(0), kIntermediateBytes - 1})
    {
        plan = kSentinelPlan;
        EXPECT_EQ(createPlan(op, limit, plan), HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE)
            << "limit " << limit;
        EXPECT_EQ(plan, kSentinelPlan) << "limit " << limit;
    }
}

TEST_F(ContractionWorkspaceTest, TrinaryEstimateWithoutRunnableKernelIsIntermediate)
{
    auto op = trinaryContraction(HIPTENSOR_R_16F);
    if(op == nullptr)
    {
        GTEST_SKIP() << "This contraction is not supported on this device";
    }

    for(auto pref : {HIPTENSOR_WORKSPACE_MIN, HIPTENSOR_WORKSPACE_DEFAULT, HIPTENSOR_WORKSPACE_MAX})
    {
        EXPECT_EQ(estimate(op, pref), kIntermediateBytes) << "preference " << pref;
    }

    hiptensorPlan_t plan = kSentinelPlan;
    EXPECT_EQ(createPlan(op, kLargeLimit, plan), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(plan, kSentinelPlan);
}
