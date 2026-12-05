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

// The plan cache keys (CPU only): the key of every backend, Composable Kernel included, separates
// the operators, the alignments, the scalar type, the trinary contraction's output E, the ranks
// of the operands and the backend's cache name.

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

#include "plan_cache_key.hpp"

namespace
{
    using hiptensor::planCacheKey;

    std::string const kCk = hiptensor::backend::kCkBackendName;

    hiptensorTensorDescriptor tensor(std::vector<std::size_t> lengths,
                                     std::vector<std::size_t> strides,
                                     hiptensorDataType_t      type = HIPTENSOR_R_32F)
    {
        return hiptensorTensorDescriptor{type, std::move(lengths), std::move(strides), 16};
    }

    struct Reduction
    {
        hiptensorTensorDescriptor      a = tensor({8, 6}, {1, 8}), d = tensor({8}, {1});
        hiptensorOperationDescriptor   desc{};
        hiptensorOperationDescriptor_t operator()()
        {
            desc.mOperationType = HIPTENSOR_REDUCTION;
            desc.mDescA         = &a;
            desc.mModeA         = {'m', 'n'};
            desc.mOpA           = HIPTENSOR_OP_IDENTITY;
            desc.mDescD         = &d;
            desc.mModeD         = {'m'};
            desc.mOpD           = HIPTENSOR_OP_IDENTITY;
            desc.mOpAC          = HIPTENSOR_OP_ADD;
            desc.mOpABC         = HIPTENSOR_OP_IDENTITY;
            desc.mDescCompute   = HIPTENSOR_COMPUTE_DESC_32F;
            return &desc;
        }
    };

    struct TrinaryContraction
    {
        hiptensorTensorDescriptor a = tensor({8, 5}, {1, 8}), b = tensor({5, 4}, {1, 5}),
                                  c = tensor({4, 6}, {1, 4}), d = tensor({8, 6}, {1, 8}),
                                  e = tensor({8, 6}, {1, 8});
        hiptensorOperationDescriptor   desc{};
        hiptensorOperationDescriptor_t operator()()
        {
            desc.mOperationType = HIPTENSOR_CONTRACTION_TRINARY;
            desc.mDescA         = &a;
            desc.mModeA         = {'m', 'k'};
            desc.mDescB         = &b;
            desc.mModeB         = {'k', 'u'};
            desc.mDescC         = &c;
            desc.mModeC         = {'u', 'n'};
            desc.mDescD         = &d;
            desc.mModeD         = {'m', 'n'};
            desc.mDescE         = &e;
            desc.mModeE         = {'m', 'n'};
            desc.mDescCompute   = HIPTENSOR_COMPUTE_DESC_32F;
            return &desc;
        }
    };
} // namespace

TEST(PlanCacheKey, SeparatesOperators)
{
    Reduction sum, max;
    sum();
    max();
    max.desc.mOpAC = HIPTENSOR_OP_MAX;
    EXPECT_NE(planCacheKey(&sum.desc, kCk), planCacheKey(&max.desc, kCk));

    Reduction sqrtA;
    sqrtA();
    sqrtA.desc.mOpA = HIPTENSOR_OP_SQRT;
    EXPECT_NE(planCacheKey(&sum.desc, kCk), planCacheKey(&sqrtA.desc, kCk));

    // The operator of an operand that is not given is part of the key too: kernel selection
    // reads it (for instance opC of a contraction without C).
    Reduction sqrtB;
    sqrtB();
    sqrtB.desc.mOpB = HIPTENSOR_OP_SQRT;
    EXPECT_NE(planCacheKey(&sum.desc, kCk), planCacheKey(&sqrtB.desc, kCk));
}

TEST(PlanCacheKey, SeparatesAlignmentsAndScalarTypes)
{
    Reduction sum, aligned, scalar;
    sum();
    aligned();
    aligned.a.mAlignmentRequirement = 256;
    scalar();
    scalar.desc.mScalarType = HIPTENSOR_R_64F;
    EXPECT_NE(planCacheKey(&sum.desc, kCk), planCacheKey(&aligned.desc, kCk));
    EXPECT_NE(planCacheKey(&sum.desc, kCk), planCacheKey(&scalar.desc, kCk));
}

TEST(PlanCacheKey, SeparatesTheTrinaryOutput)
{
    TrinaryContraction packed, strided, renamed, wider;
    packed();
    strided();
    strided.e.mStrides = {6, 1};
    renamed();
    renamed.desc.mModeE = {'n', 'm'};
    wider();
    wider.e.mType = HIPTENSOR_R_64F;
    for(auto* other : {&strided, &renamed, &wider})
    {
        EXPECT_NE(planCacheKey(&packed.desc, kCk), planCacheKey(&other->desc, kCk));
    }
}

// One problem reduces A(m, n) to D(m), the other has A(m) and D(n, m). Their lengths, strides and
// modes concatenated over A and D are the same (8 6 8, 1 8 1, m n m); only the ranks differ.
TEST(PlanCacheKey, SeparatesRanks)
{
    Reduction twoToOne, oneToTwo;
    twoToOne();
    oneToTwo();
    oneToTwo.a           = tensor({8}, {1});
    oneToTwo.desc.mModeA = {'m'};
    oneToTwo.d           = tensor({6, 8}, {8, 1});
    oneToTwo.desc.mModeD = {'n', 'm'};
    EXPECT_NE(planCacheKey(&twoToOne.desc, kCk), planCacheKey(&oneToTwo.desc, kCk));
}

// Problems that differ only in a few small strides get different keys: every pair of strides of
// a 64x64 operand up to 256 (65536 problems) gives its own key.
TEST(PlanCacheKey, SeparatesStrides)
{
    TrinaryContraction problem;
    problem();
    problem.a         = tensor({64, 64}, {1, 196});
    auto const key196 = planCacheKey(&problem.desc, kCk);
    problem.a         = tensor({64, 64}, {2, 131});
    EXPECT_NE(planCacheKey(&problem.desc, kCk), key196);

    std::unordered_set<std::size_t> keys;
    for(std::size_t s0 = 1; s0 <= 256; s0++)
    {
        for(std::size_t s1 = 1; s1 <= 256; s1++)
        {
            problem.a = tensor({64, 64}, {s0, s1});
            keys.insert(planCacheKey(&problem.desc, kCk));
        }
    }
    EXPECT_EQ(keys.size(), 256u * 256u);
}

TEST(PlanCacheKey, SeparatesBackends)
{
    Reduction reduction;
    auto*     desc = reduction();
    EXPECT_NE(planCacheKey(desc, kCk), planCacheKey(desc, "rocke"));
    EXPECT_NE(planCacheKey(desc, "rocke"), planCacheKey(desc, "rocke-jit"));
    EXPECT_EQ(planCacheKey(desc, kCk), planCacheKey(desc, kCk));
}
