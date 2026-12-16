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

// hiptensorReduce computes D = alpha * opReduce(opA(A)) + beta * opC(C). A tensor whose scaling
// factor is zero is not read: with alpha 0, D = beta * opC(C) and A may be nullptr; with beta 0,
// neither C nor the previous contents of D are read and C may be nullptr; with both, D = 0. NaN
// and Inf in a tensor that is not read don't reach D. These tests check it, exactly, for a
// reduction of a 4 x 3 tensor along its second mode and for a reduction whose output keeps the
// only mode of A (nothing to reduce), with FP32 data and small integers.

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;
    using hiptensor_test::packedStrides;

    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();

    // The modes of D are the first modes of A, so that, with packed tensors, element i of D
    // reduces the elements i + j * size(D) of A.
    struct Shape
    {
        std::vector<int64_t> lensA;
        std::vector<int32_t> modesA;
        std::vector<int32_t> modesD;
    };

    // Reduces the second mode of a 4 x 3 tensor (the reduction kernels).
    Shape const kReduces{{4, 3}, {'a', 'b'}, {'a'}};
    // Keeps the only mode of A: nothing to reduce.
    Shape const kKeepsEveryMode{{13}, {'a'}, {'a'}};

    int64_t elements(std::vector<int64_t> const& lens)
    {
        int64_t count = 1;
        for(auto len : lens)
        {
            count *= len;
        }
        return count;
    }

    std::vector<int64_t> lengthsD(Shape const& shape)
    {
        return std::vector<int64_t>(shape.lensA.begin(), shape.lensA.begin() + shape.modesD.size());
    }

    // The inputs of one hiptensorReduce, with opReduce HIPTENSOR_OP_ADD.
    struct Inputs
    {
        float              alpha = 0.0f;
        std::vector<float> a; // empty: A is nullptr
        float              beta = 0.0f;
        std::vector<float> c; // empty: C is nullptr, unless cIsD
        bool               cIsD  = false; // C and D are one buffer, initialized with `c`
        float              dInit = kNaN; // every element of D before the reduction, unless cIsD
    };

    // Small integers, so that every result is exact.
    std::vector<float> valuesA(Shape const& shape)
    {
        std::vector<float> a(elements(shape.lensA));
        for(std::size_t i = 0; i < a.size(); i++)
        {
            a[i] = static_cast<float>(i % 7) - 3.0f;
        }
        return a;
    }

    std::vector<float> valuesC(Shape const& shape)
    {
        std::vector<float> c(elements(lengthsD(shape)));
        for(std::size_t i = 0; i < c.size(); i++)
        {
            c[i] = static_cast<float>(i % 5);
        }
        return c;
    }

    // NaN, Inf and -Inf in turn.
    std::vector<float> nonFinite(std::size_t count)
    {
        float const        values[] = {kNaN, kInf, -kInf};
        std::vector<float> v(count);
        for(std::size_t i = 0; i < count; i++)
        {
            v[i] = values[i % 3];
        }
        return v;
    }

    class ReductionZeroScalesTest : public ::testing::Test
    {
    protected:
        // The expectations describe the CK backend, so the tests pin it.
        hiptensor_test::ScopedBackend mBackend{"ck"};

        // Runs the reduction of `shape` with `run`'s inputs. Sets `status` to hiptensorReduce's
        // status and, when it succeeds, `d` to D.
        void reduce(Shape const&        shape,
                    Inputs const&       run,
                    hiptensorStatus_t&  status,
                    std::vector<float>& d)
        {
            auto const lensD  = lengthsD(shape);
            auto const countD = elements(lensD);

            ApiObjects api;
            auto       descA = api.tensor(shape.lensA, packedStrides(shape.lensA), HIPTENSOR_R_32F);
            auto       descD = api.tensor(lensD, packedStrides(lensD), HIPTENSOR_R_32F);

            hiptensorOperationDescriptor_t op           = nullptr;
            auto const                     createStatus = hiptensorCreateReduction(api.handle,
                                                               &op,
                                                               descA,
                                                               shape.modesA.data(),
                                                               HIPTENSOR_OP_IDENTITY,
                                                               descD,
                                                               shape.modesD.data(),
                                                               HIPTENSOR_OP_IDENTITY,
                                                               descD,
                                                               shape.modesD.data(),
                                                               HIPTENSOR_OP_ADD,
                                                               HIPTENSOR_COMPUTE_DESC_32F);
            api.keep(op);
            ASSERT_EQ(createStatus, HIPTENSOR_STATUS_SUCCESS);

            hiptensorPlan_t plan       = nullptr;
            auto const      planStatus = api.plan(op, plan);
            // Only a device without kernels for the reduction skips; any other status,
            // NOT_SUPPORTED included, fails the test.
            if(planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
            {
                GTEST_SKIP() << "The device has no kernel for this reduction";
            }
            ASSERT_EQ(planStatus, HIPTENSOR_STATUS_SUCCESS);

            std::optional<DeviceBuffer<float>> deviceA;
            std::optional<DeviceBuffer<float>> deviceC;
            if(!run.a.empty())
            {
                deviceA.emplace(run.a);
            }
            if(!run.c.empty())
            {
                deviceC.emplace(run.c);
            }
            std::optional<DeviceBuffer<float>> ownD;
            if(!run.cIsD)
            {
                ownD.emplace(std::vector<float>(countD, run.dInit));
            }
            ASSERT_TRUE(!run.cIsD || deviceC.has_value());
            auto& deviceD = run.cIsD ? *deviceC : *ownD;

            status = hiptensorReduce(api.handle,
                                     plan,
                                     &run.alpha,
                                     deviceA ? deviceA->ptr : nullptr,
                                     &run.beta,
                                     deviceC ? deviceC->ptr : nullptr,
                                     deviceD.ptr,
                                     nullptr,
                                     0,
                                     nullptr);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(status == HIPTENSOR_STATUS_SUCCESS)
            {
                d = deviceD.read();
            }
        }

        // Runs the reduction and checks that it succeeds with
        //   D[i] = alpha * sum_j A[i + j * size(D)] + beta * C[i],
        // without the A term when alpha is 0 and without the C term when beta is 0.
        void checkReduce(Shape const& shape, Inputs const& run)
        {
            hiptensorStatus_t  status = HIPTENSOR_STATUS_SUCCESS;
            std::vector<float> d;
            reduce(shape, run, status, d);
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

            auto const countD     = static_cast<int64_t>(d.size());
            auto const reduced    = elements(shape.lensA) / std::max<int64_t>(countD, 1);
            int64_t    mismatches = 0;
            for(int64_t i = 0; i < countD; i++)
            {
                float expected = 0.0f;
                if(run.alpha != 0.0f)
                {
                    float sum = 0.0f;
                    for(int64_t j = 0; j < reduced; j++)
                    {
                        sum += run.a[i + j * countD];
                    }
                    expected = run.alpha * sum;
                }
                if(run.beta != 0.0f)
                {
                    expected += run.beta * run.c[i];
                }
                if(d[i] != expected)
                {
                    if(mismatches == 0)
                    {
                        ADD_FAILURE() << "D[" << i << "] = " << d[i] << ", expected " << expected;
                    }
                    mismatches++;
                }
            }
            EXPECT_EQ(mismatches, 0);
        }
    };
} // namespace

// With alpha 0, A is not read: its NaN and Inf don't reach D = beta * C.
TEST_F(ReductionZeroScalesTest, ZeroAlphaDoesNotReadA)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");
        Inputs run;
        run.alpha = 0.0f;
        run.a     = nonFinite(elements(shape->lensA));
        run.beta  = 3.0f;
        run.c     = valuesC(*shape);
        checkReduce(*shape, run);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// With alpha 0, A may be nullptr.
TEST_F(ReductionZeroScalesTest, ZeroAlphaAcceptsNullA)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");
        Inputs run;
        run.alpha = 0.0f;
        run.beta  = 3.0f;
        run.c     = valuesC(*shape);
        checkReduce(*shape, run);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// With beta 0, C may be nullptr, and the previous contents of D (NaNs) are not read.
TEST_F(ReductionZeroScalesTest, ZeroBetaAcceptsNullC)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");
        Inputs run;
        run.alpha = 2.0f;
        run.a     = valuesA(*shape);
        run.beta  = 0.0f;
        run.dInit = kNaN;
        checkReduce(*shape, run);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// With beta 0 and C the same buffer as D, the previous contents of D (NaNs) are not read. (A
// guard: the reduction kernels already didn't read D with beta 0.)
TEST_F(ReductionZeroScalesTest, ZeroBetaDoesNotReadDInPlace)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");
        Inputs run;
        run.alpha = 2.0f;
        run.a     = valuesA(*shape);
        run.beta  = 0.0f;
        run.c     = std::vector<float>(valuesC(*shape).size(), kNaN);
        run.cIsD  = true;
        checkReduce(*shape, run);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// With alpha and beta 0, neither A nor C is read, both may be nullptr, and D is zero.
TEST_F(ReductionZeroScalesTest, ZeroAlphaAndBetaSetDToZero)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");
        Inputs run;
        run.alpha = 0.0f;
        run.beta  = 0.0f;
        run.dInit = kNaN;
        checkReduce(*shape, run);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// A tensor whose scaling factor is not zero must be given.
TEST_F(ReductionZeroScalesTest, NonzeroScaleRequiresItsTensor)
{
    for(auto const* shape : {&kReduces, &kKeepsEveryMode})
    {
        SCOPED_TRACE(shape == &kReduces ? "reduces a mode" : "keeps every mode");

        Inputs nullA;
        nullA.alpha = 2.0f;
        nullA.beta  = 3.0f;
        nullA.c     = valuesC(*shape);

        Inputs nullC;
        nullC.alpha = 2.0f;
        nullC.a     = valuesA(*shape);
        nullC.beta  = 3.0f;

        for(auto const* run : {&nullA, &nullC})
        {
            hiptensorStatus_t  status = HIPTENSOR_STATUS_SUCCESS;
            std::vector<float> d;
            reduce(*shape, *run, status, d);
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
            EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_INITIALIZED);
        }
    }
}
