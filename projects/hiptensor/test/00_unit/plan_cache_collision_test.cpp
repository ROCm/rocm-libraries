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

// Problems that the plan cache key must keep apart get their own plan cache entries. Each test
// runs two small Composable Kernel elementwise problems on one handle, which caches the kernel of
// each, then counts the handle's cache lines by writing them to a file and reading it back.
// Problems that shared a key would leave one line, and the second problem would be served the
// kernel cached for the first one.

#include <cstdint>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"
#include "util.hpp"

namespace
{
    using hiptensor_test::DeviceBuffer;

    // A tensor: lengths, strides and modes.
    struct Tensor
    {
        std::vector<int64_t> lengths;
        std::vector<int64_t> strides;
        std::vector<int32_t> modes;
    };

    // The objects of one operation, released on destruction, including through a failed
    // ASSERT_* or GTEST_SKIP, which return early.
    struct Operation
    {
        hiptensorHandle_t                        handle = nullptr;
        std::vector<hiptensorTensorDescriptor_t> descs;
        hiptensorOperationDescriptor_t           opDesc = nullptr;
        hiptensorPlanPreference_t                pref   = nullptr;
        hiptensorPlan_t                          plan   = nullptr;

        explicit Operation(hiptensorHandle_t h)
            : handle(h)
        {
        }
        ~Operation()
        {
            if(plan)
                hiptensorDestroyPlan(plan);
            if(pref)
                hiptensorDestroyPlanPreference(pref);
            if(opDesc)
                hiptensorDestroyOperationDescriptor(opDesc);
            for(auto desc : descs)
                hiptensorDestroyTensorDescriptor(desc);
        }
        Operation(Operation const&)            = delete;
        Operation& operator=(Operation const&) = delete;

        // Call it through ASSERT_NO_FATAL_FAILURE.
        void describe(Tensor const& tensor, hiptensorTensorDescriptor_t* desc)
        {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(handle,
                                                      desc,
                                                      static_cast<uint32_t>(tensor.lengths.size()),
                                                      tensor.lengths.data(),
                                                      tensor.strides.data(),
                                                      HIPTENSOR_R_32F,
                                                      128),
                      HIPTENSOR_STATUS_SUCCESS);
            descs.push_back(*desc);
        }

        // Sets *created to false only on a device without kernels for the operation
        // (ARCH_MISMATCH); any other failure, NOT_SUPPORTED included, means the library refused
        // a problem it must plan, and fails the test.
        // Call it through ASSERT_NO_FATAL_FAILURE.
        void createPlan(bool* created)
        {
            ASSERT_EQ(hiptensorCreatePlanPreference(
                          handle, &pref, HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_JIT_MODE_NONE),
                      HIPTENSOR_STATUS_SUCCESS);
            auto const status = hiptensorCreatePlan(handle, &plan, opDesc, pref, 0);
            *created          = status != HIPTENSOR_STATUS_ARCH_MISMATCH;
            if(*created)
            {
                ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
            }
        }
    };

    std::size_t elements(Tensor const& tensor)
    {
        std::size_t span = 1;
        for(std::size_t i = 0; i < tensor.lengths.size(); i++)
        {
            span += (tensor.lengths[i] - 1) * tensor.strides[i];
        }
        return span;
    }

    // Runs B = op(A) on a fresh plan. Sets *ran to false when no kernel runs the problem.
    // Call it through ASSERT_NO_FATAL_FAILURE.
    void runPermute(hiptensorHandle_t   handle,
                    Tensor const&       a,
                    hiptensorOperator_t opA,
                    Tensor const&       b,
                    bool*               ran)
    {
        Operation                   op(handle);
        hiptensorTensorDescriptor_t descA = nullptr, descB = nullptr;
        ASSERT_NO_FATAL_FAILURE(op.describe(a, &descA));
        ASSERT_NO_FATAL_FAILURE(op.describe(b, &descB));
        ASSERT_EQ(hiptensorCreatePermutation(handle,
                                             &op.opDesc,
                                             descA,
                                             a.modes.data(),
                                             opA,
                                             descB,
                                             b.modes.data(),
                                             HIPTENSOR_COMPUTE_DESC_32F),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(op.createPlan(ran));
        if(!*ran)
            return;

        DeviceBuffer<float> dA(std::vector<float>(elements(a), 1.0f));
        DeviceBuffer<float> dB(std::vector<float>(elements(b), 0.0f));
        float               alpha = 1.0f;
        ASSERT_EQ(hiptensorPermute(handle, op.plan, &alpha, dA.ptr, dB.ptr, nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    // Runs D = A + C on a fresh plan. Sets *ran to false when no kernel runs the problem.
    // Call it through ASSERT_NO_FATAL_FAILURE.
    void runBinary(
        hiptensorHandle_t handle, Tensor const& a, Tensor const& c, Tensor const& d, bool* ran)
    {
        Operation                   op(handle);
        hiptensorTensorDescriptor_t descA = nullptr, descC = nullptr, descD = nullptr;
        ASSERT_NO_FATAL_FAILURE(op.describe(a, &descA));
        ASSERT_NO_FATAL_FAILURE(op.describe(c, &descC));
        ASSERT_NO_FATAL_FAILURE(op.describe(d, &descD));
        ASSERT_EQ(hiptensorCreateElementwiseBinary(handle,
                                                   &op.opDesc,
                                                   descA,
                                                   a.modes.data(),
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descC,
                                                   c.modes.data(),
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descD,
                                                   d.modes.data(),
                                                   HIPTENSOR_OP_ADD,
                                                   HIPTENSOR_COMPUTE_DESC_32F),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(op.createPlan(ran));
        if(!*ran)
            return;

        DeviceBuffer<float> dA(std::vector<float>(elements(a), 1.0f));
        DeviceBuffer<float> dC(std::vector<float>(elements(c), 1.0f));
        DeviceBuffer<float> dD(std::vector<float>(elements(d), 0.0f));
        float               alpha = 1.0f, gamma = 1.0f;
        ASSERT_EQ(hiptensorElementwiseBinaryExecute(
                      handle, op.plan, &alpha, dA.ptr, &gamma, dC.ptr, dD.ptr, nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    class PlanCacheCollisionTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            if(hiptensor::checkEnvironmentVariableEnabled("HIPTENSOR_DISABLE_PLAN_CACHE"))
            {
                GTEST_SKIP() << "plan cache disabled by HIPTENSOR_DISABLE_PLAN_CACHE";
            }
            ASSERT_EQ(hiptensorCreate(&mHandle), HIPTENSOR_STATUS_SUCCESS);
        }

        void TearDown() override
        {
            if(mHandle)
                hiptensorDestroy(mHandle);
            std::remove(mFile.c_str());
        }

        // The number of lines in the handle's plan cache.
        // Call it through ASSERT_NO_FATAL_FAILURE.
        void countCachelines(uint32_t* count)
        {
            std::ostringstream name;
            name << ::testing::TempDir() << "hiptensor_"
                 << ::testing::UnitTest::GetInstance()->current_test_info()->name() << "_"
                 << std::hex << std::random_device{}() << std::random_device{}() << ".bin";
            mFile = name.str();
            ASSERT_EQ(hiptensorHandleWritePlanCacheToFile(mHandle, mFile.c_str()),
                      HIPTENSOR_STATUS_SUCCESS);
            ASSERT_EQ(hiptensorHandleReadPlanCacheFromFile(mHandle, mFile.c_str(), count),
                      HIPTENSOR_STATUS_SUCCESS);
        }

        // The plan cache keys of the Composable Kernel backend are tested.
        hiptensor_test::ScopedBackend mBackend{"ck"};
        hiptensorHandle_t             mHandle = nullptr;
        std::string                   mFile;
    };
} // namespace

// The same permutation with two unary operators on A.
TEST_F(PlanCacheCollisionTest, UnaryOperatorsGetTheirOwnEntries)
{
    Tensor const a{{4, 5}, {1, 4}, {0, 1}};
    Tensor const b{{5, 4}, {1, 5}, {1, 0}};

    bool ran = false;
    ASSERT_NO_FATAL_FAILURE(runPermute(mHandle, a, HIPTENSOR_OP_IDENTITY, b, &ran));
    if(!ran)
        GTEST_SKIP() << "the device has no kernel for the identity permutation";
    ASSERT_NO_FATAL_FAILURE(runPermute(mHandle, a, HIPTENSOR_OP_SQRT, b, &ran));
    if(!ran)
        GTEST_SKIP() << "the device has no kernel for the square root permutation";

    uint32_t count = 0;
    ASSERT_NO_FATAL_FAILURE(countCachelines(&count));
    EXPECT_EQ(count, 2u);
}

// D(m, n) = A(m, n) + C(m) and D(m, n) = A(m) + C(n, m). Over A, C and D in turn, their lengths
// (4 5 4 4 5), strides (1 4 1 1 4) and modes (m n m m n) are the same; only the ranks of A and C
// differ.
TEST_F(PlanCacheCollisionTest, RanksGetTheirOwnEntries)
{
    constexpr int32_t m = 0, n = 1;
    Tensor const      d{{4, 5}, {1, 4}, {m, n}};

    bool ran = false;
    ASSERT_NO_FATAL_FAILURE(runBinary(mHandle, {{4, 5}, {1, 4}, {m, n}}, {{4}, {1}, {m}}, d, &ran));
    if(!ran)
        GTEST_SKIP() << "the device has no kernel for D(m, n) = A(m, n) + C(m)";
    ASSERT_NO_FATAL_FAILURE(runBinary(mHandle, {{4}, {1}, {m}}, {{5, 4}, {4, 1}, {n, m}}, d, &ran));
    if(!ran)
        GTEST_SKIP() << "the device has no kernel for D(m, n) = A(m) + C(n, m)";

    uint32_t count = 0;
    ASSERT_NO_FATAL_FAILURE(countCachelines(&count));
    EXPECT_EQ(count, 2u);
}
