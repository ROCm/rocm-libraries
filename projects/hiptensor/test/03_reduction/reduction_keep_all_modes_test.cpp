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

// A reduction whose output D (and C) keeps every mode of A has nothing to reduce:
// D = alpha * opA(A) + beta * opC(C), element by element, whatever the reduction operator. These
// tests run such reductions of rank 1, which the elementwise kernels do not serve, and of rank 8
// with the output's modes in another order than A's, and check the result exactly: the inputs
// are small integers and the scalars 2 and 3, so every value is exactly representable. An output
// of more than 8 modes, or a combination of data and compute types the reduction kernels don't
// serve, is refused when the plan is created.

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <vector>

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;
    using hiptensor_test::packedStrides;

    constexpr float kAlpha = 2.0f;
    constexpr float kBeta  = 3.0f;

    class ReductionKeepAllModesTest : public ::testing::Test
    {
    protected:
        // The expectations describe the CK backend, so the tests pin it.
        hiptensor_test::ScopedBackend mBackend{"ck"};

        // Lengths of an output that carries the modes `modesD`, all of them modes of A.
        static std::vector<int64_t> outputLengths(std::vector<int64_t> const& lensA,
                                                  std::vector<int32_t> const& modesA,
                                                  std::vector<int32_t> const& modesD)
        {
            std::vector<int64_t> lensD;
            for(auto mode : modesD)
            {
                auto it = std::find(modesA.cbegin(), modesA.cend(), mode);
                lensD.push_back(lensA[std::distance(modesA.cbegin(), it)]);
            }
            return lensD;
        }

        // Creates the reduction of the packed f32 tensor A (modes `modesA`) into the packed
        // tensors C and D (modes `modesD`, the same modes as A in any order), runs it and checks
        // D = alpha * opA(A) + beta * C. opA is HIPTENSOR_OP_IDENTITY or HIPTENSOR_OP_NEG.
        void checkKeepsEveryMode(std::vector<int64_t> const& lensA,
                                 std::vector<int32_t> const& modesA,
                                 std::vector<int32_t> const& modesD,
                                 hiptensorOperator_t         opA,
                                 hiptensorOperator_t         opReduce)
        {
            auto const lensD    = outputLengths(lensA, modesA, modesD);
            auto const stridesA = packedStrides(lensA);
            auto const stridesD = packedStrides(lensD);
            int64_t    count    = 1;
            for(auto len : lensA)
            {
                count *= len;
            }

            ApiObjects api;
            auto       descA = api.tensor(lensA, stridesA, HIPTENSOR_R_32F);
            auto       descD = api.tensor(lensD, stridesD, HIPTENSOR_R_32F);

            hiptensorOperationDescriptor_t op     = nullptr;
            auto                           status = hiptensorCreateReduction(api.handle,
                                                   &op,
                                                   descA,
                                                   modesA.data(),
                                                   opA,
                                                   descD,
                                                   modesD.data(),
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descD,
                                                   modesD.data(),
                                                   opReduce,
                                                   HIPTENSOR_COMPUTE_DESC_32F);
            api.keep(op);
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

            hiptensorPlan_t plan = nullptr;
            status               = api.plan(op, plan);
            if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
            {
                GTEST_SKIP() << "The device does not support this reduction";
            }
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

            std::vector<float> a(count);
            std::vector<float> c(count);
            for(int64_t i = 0; i < count; i++)
            {
                a[i] = static_cast<float>(i % 7) - 3.0f;
                c[i] = static_cast<float>(i % 5);
            }
            DeviceBuffer<float> deviceA(a);
            DeviceBuffer<float> deviceC(c);
            DeviceBuffer<float> deviceD(std::vector<float>(count, -100.0f));

            ASSERT_EQ(hiptensorReduce(api.handle,
                                      plan,
                                      &kAlpha,
                                      deviceA.ptr,
                                      &kBeta,
                                      deviceC.ptr,
                                      deviceD.ptr,
                                      nullptr,
                                      0,
                                      nullptr),
                      HIPTENSOR_STATUS_SUCCESS);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            auto const d = deviceD.read();

            // Visit D's elements by their indices along D's modes, the first mode fastest.
            int64_t mismatches = 0;
            for(int64_t linear = 0; linear < count; linear++)
            {
                int64_t rest    = linear;
                int64_t offsetA = 0;
                int64_t offsetD = 0;
                for(std::size_t i = 0; i < modesD.size(); i++)
                {
                    auto const index = rest % lensD[i];
                    rest /= lensD[i];
                    auto const posA = std::distance(
                        modesA.cbegin(), std::find(modesA.cbegin(), modesA.cend(), modesD[i]));
                    offsetA += index * stridesA[posA];
                    offsetD += index * stridesD[i];
                }
                auto const valueA   = opA == HIPTENSOR_OP_NEG ? -a[offsetA] : a[offsetA];
                auto const expected = kAlpha * valueA + kBeta * c[offsetD];
                if(d[offsetD] != expected)
                {
                    if(mismatches == 0)
                    {
                        ADD_FAILURE()
                            << "D[" << offsetD << "] = " << d[offsetD] << ", expected " << expected;
                    }
                    mismatches++;
                }
            }
            EXPECT_EQ(mismatches, 0);
        }
    };
} // namespace

// The elementwise kernels have no rank-1 instance; the reduction operator does not apply.
TEST_F(ReductionKeepAllModesTest, Rank1)
{
    checkKeepsEveryMode({13}, {'a'}, {'a'}, HIPTENSOR_OP_IDENTITY, HIPTENSOR_OP_MAX);
}

// Eight modes, past the elementwise kernels' rank 6, with D's modes in reverse order.
TEST_F(ReductionKeepAllModesTest, Rank8WithReversedOutputModes)
{
    checkKeepsEveryMode({2, 3, 2, 2, 2, 2, 2, 2},
                        {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'},
                        {'h', 'g', 'f', 'e', 'd', 'c', 'b', 'a'},
                        HIPTENSOR_OP_NEG,
                        HIPTENSOR_OP_MIN);
}

// An output of nine modes is refused when the plan is created and its workspace estimated.
TEST_F(ReductionKeepAllModesTest, Rank9IsNotSupported)
{
    std::vector<int64_t> const lens(9, 2);
    std::vector<int32_t> const modes = {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i'};

    ApiObjects api;
    auto       desc = api.tensor(lens, packedStrides(lens), HIPTENSOR_R_32F);

    hiptensorOperationDescriptor_t op     = nullptr;
    auto                           status = hiptensorCreateReduction(api.handle,
                                           &op,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_ADD,
                                           HIPTENSOR_COMPUTE_DESC_32F);
    api.keep(op);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_NOT_SUPPORTED);

    hiptensorPlan_t plan = nullptr;
    EXPECT_EQ(api.plan(op, plan), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(plan, nullptr);
}

// The reduction kernels have no FP32 reduction with an FP16 compute type.
TEST_F(ReductionKeepAllModesTest, UnsupportedComputeTypeIsNotSupported)
{
    std::vector<int64_t> const lens  = {4, 3};
    std::vector<int32_t> const modes = {'a', 'b'};

    ApiObjects api;
    auto       desc = api.tensor(lens, packedStrides(lens), HIPTENSOR_R_32F);

    hiptensorOperationDescriptor_t op     = nullptr;
    auto                           status = hiptensorCreateReduction(api.handle,
                                           &op,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           desc,
                                           modes.data(),
                                           HIPTENSOR_OP_ADD,
                                           HIPTENSOR_COMPUTE_DESC_16F);
    api.keep(op);
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    uint64_t workspaceSize = 0;
    EXPECT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_NOT_SUPPORTED);

    hiptensorPlan_t plan = nullptr;
    EXPECT_EQ(api.plan(op, plan), HIPTENSOR_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(plan, nullptr);
}
