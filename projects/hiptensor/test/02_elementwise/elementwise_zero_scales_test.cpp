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

// hiptensorPermute, hiptensorElementwiseBinaryExecute and hiptensorElementwiseTrinaryExecute
// compute
//     B = alpha * opA(A)
//     D = opAC(alpha * opA(A), gamma * opC(C))
//     D = opABC(opAB(alpha * opA(A), beta * opB(B)), gamma * opC(C)).
// An input whose scaling factor is zero is not read and its operator is not applied: its term is
// zero, so NaN or Inf in it, or produced by its operator (LOG of 0, SQRT of -1), does not reach
// D, and the input may be nullptr. These tests check it, exactly, with FP32 tensors of small
// integers and power-of-two scaling factors, against results computed on the host. D holds NaN
// before each operation, so an element left unwritten shows, and the gaps of a padded D must
// keep it.

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;

    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInf = std::numeric_limits<float>::infinity();

    // D's modes are 'm' and 'n', of extents M and N.
    constexpr int64_t M = 8;
    constexpr int64_t N = 6;

    // A tensor over some of D's modes, in any order, with any strides.
    struct Layout
    {
        std::vector<int32_t> modes;
        std::vector<int64_t> strides;

        std::vector<int64_t> lengths() const
        {
            std::vector<int64_t> lens;
            for(auto mode : modes)
            {
                lens.push_back(mode == 'm' ? M : N);
            }
            return lens;
        }

        // The number of elements from the first to the last.
        int64_t span() const
        {
            int64_t last = 0;
            auto    lens = lengths();
            for(std::size_t k = 0; k < modes.size(); k++)
            {
                last += (lens[k] - 1) * strides[k];
            }
            return last + 1;
        }

        // The offset of the element at index i along 'm' and j along 'n'; a mode the tensor
        // lacks is broadcast.
        int64_t offset(int64_t i, int64_t j) const
        {
            int64_t offset = 0;
            for(std::size_t k = 0; k < modes.size(); k++)
            {
                offset += (modes[k] == 'm' ? i : j) * strides[k];
            }
            return offset;
        }
    };

    // D's mode order, packed.
    Layout const kMN{{'m', 'n'}, {1, M}};
    // The modes swapped, packed.
    Layout const kNM{{'n', 'm'}, {1, N}};
    // Only 'n': broadcast along 'm'.
    Layout const kN{{'n'}, {1}};
    // D's mode order with two unused elements after each column.
    Layout const kPaddedMN{{'m', 'n'}, {1, M + 2}};

    using Values = std::function<float(int64_t, int64_t)>;

    float smallA(int64_t i, int64_t j)
    {
        return static_cast<float>((i + 3 * j) % 7 - 3);
    }
    float smallB(int64_t i, int64_t j)
    {
        return static_cast<float>((2 * i + j) % 5 - 2);
    }
    float smallC(int64_t i, int64_t j)
    {
        return static_cast<float>((i + 5 * j) % 9 - 4);
    }
    float nonFinite(int64_t i, int64_t j)
    {
        float const values[] = {kNaN, kInf, -kInf};
        return values[(i + j * M) % 3];
    }

    // The elements of a tensor of `layout` with `values`; its gaps hold NaN.
    std::vector<float> tensor(Layout const& layout, Values const& values)
    {
        std::vector<float> data(layout.span(), kNaN);
        for(int64_t i = 0; i < M; i++)
        {
            for(int64_t j = 0; j < N; j++)
            {
                data[layout.offset(i, j)] = values(i, j);
            }
        }
        return data;
    }

    // One input of an operation.
    struct Input
    {
        Layout              layout;
        std::vector<float>  data; // empty: nullptr
        hiptensorOperator_t op    = HIPTENSOR_OP_IDENTITY;
        float               scale = 0.0f;
    };

    Input makeInput(Layout const& layout, Values const& values, float scale, hiptensorOperator_t op)
    {
        return {layout, tensor(layout, values), op, scale};
    }

    // The inputs with a zero scaling factor that the operations must not read: non-finite values,
    // values that the operator turns into -Inf or NaN, and nullptr.
    std::vector<std::pair<char const*, Input>> unread(Layout const& layout)
    {
        return {{"NaN and Inf", makeInput(layout, nonFinite, 0.0f, HIPTENSOR_OP_IDENTITY)},
                {"LOG of 0",
                 makeInput(
                     layout, [](int64_t, int64_t) { return 0.0f; }, 0.0f, HIPTENSOR_OP_LOG)},
                {"SQRT of -1",
                 makeInput(
                     layout, [](int64_t, int64_t) { return -1.0f; }, 0.0f, HIPTENSOR_OP_SQRT)},
                {"nullptr", Input{layout, {}, HIPTENSOR_OP_IDENTITY, 0.0f}}};
    }

    float applyUnary(hiptensorOperator_t op, float x)
    {
        switch(op)
        {
        case HIPTENSOR_OP_IDENTITY:
            return x;
        case HIPTENSOR_OP_NEG:
            return -x;
        default:
            ADD_FAILURE() << "unexpected unary operator " << op << " on an input that is read";
            return 0.0f;
        }
    }

    float applyBinary(hiptensorOperator_t op, float x, float y)
    {
        switch(op)
        {
        case HIPTENSOR_OP_ADD:
            return x + y;
        case HIPTENSOR_OP_MUL:
            return x * y;
        case HIPTENSOR_OP_MAX:
            return std::max(x, y);
        case HIPTENSOR_OP_MIN:
            return std::min(x, y);
        default:
            ADD_FAILURE() << "unexpected binary operator " << op;
            return 0.0f;
        }
    }

    // D at (i, j): the term of an input whose scaling factor is zero is zero.
    float expectedAt(std::vector<Input> const&               inputs,
                     std::vector<hiptensorOperator_t> const& binaryOps,
                     int64_t                                 i,
                     int64_t                                 j)
    {
        std::vector<float> terms;
        for(auto const& in : inputs)
        {
            terms.push_back(in.scale == 0.0f
                                ? 0.0f
                                : in.scale * applyUnary(in.op, in.data[in.layout.offset(i, j)]));
        }
        switch(terms.size())
        {
        case 1:
            return terms[0];
        case 2:
            return applyBinary(binaryOps[0], terms[0], terms[1]);
        default:
            return applyBinary(
                binaryOps[1], applyBinary(binaryOps[0], terms[0], terms[1]), terms[2]);
        }
    }

    class ElementwiseZeroScalesTest : public ::testing::Test
    {
    protected:
        // The expectations describe the CK backend, so the tests pin it.
        hiptensor_test::ScopedBackend mBackend{"ck"};

        // Runs the operation of `inputs` into a D of `layoutD`: one input is a permutation, two
        // a binary operation with binaryOps {opAC}, three a trinary one with {opAB, opABC}.
        // Sets `status` to the execution's status and, when it succeeds, `d` to D.
        void run(std::vector<Input> const&               inputs,
                 std::vector<hiptensorOperator_t> const& binaryOps,
                 Layout const&                           layoutD,
                 hiptensorStatus_t&                      status,
                 std::vector<float>&                     d)
        {
            ApiObjects                               api;
            std::vector<hiptensorTensorDescriptor_t> descs;
            for(auto const& in : inputs)
            {
                descs.push_back(
                    api.tensor(in.layout.lengths(), in.layout.strides, HIPTENSOR_R_32F));
            }
            auto descD = api.tensor(layoutD.lengths(), layoutD.strides, HIPTENSOR_R_32F);

            hiptensorOperationDescriptor_t op           = nullptr;
            hiptensorStatus_t              createStatus = HIPTENSOR_STATUS_INTERNAL_ERROR;
            switch(inputs.size())
            {
            case 1:
                createStatus = hiptensorCreatePermutation(api.handle,
                                                          &op,
                                                          descs[0],
                                                          inputs[0].layout.modes.data(),
                                                          inputs[0].op,
                                                          descD,
                                                          layoutD.modes.data(),
                                                          HIPTENSOR_COMPUTE_DESC_32F);
                break;
            case 2:
                createStatus = hiptensorCreateElementwiseBinary(api.handle,
                                                                &op,
                                                                descs[0],
                                                                inputs[0].layout.modes.data(),
                                                                inputs[0].op,
                                                                descs[1],
                                                                inputs[1].layout.modes.data(),
                                                                inputs[1].op,
                                                                descD,
                                                                layoutD.modes.data(),
                                                                binaryOps[0],
                                                                HIPTENSOR_COMPUTE_DESC_32F);
                break;
            case 3:
                createStatus = hiptensorCreateElementwiseTrinary(api.handle,
                                                                 &op,
                                                                 descs[0],
                                                                 inputs[0].layout.modes.data(),
                                                                 inputs[0].op,
                                                                 descs[1],
                                                                 inputs[1].layout.modes.data(),
                                                                 inputs[1].op,
                                                                 descs[2],
                                                                 inputs[2].layout.modes.data(),
                                                                 inputs[2].op,
                                                                 descD,
                                                                 layoutD.modes.data(),
                                                                 binaryOps[0],
                                                                 binaryOps[1],
                                                                 HIPTENSOR_COMPUTE_DESC_32F);
                break;
            default:
                FAIL() << "an elementwise operation has one to three inputs";
            }
            api.keep(op);
            ASSERT_EQ(createStatus, HIPTENSOR_STATUS_SUCCESS);

            hiptensorPlan_t plan       = nullptr;
            auto const      planStatus = api.plan(op, plan);
            // Only a device without kernels for the operation skips; any other status,
            // NOT_SUPPORTED included, fails the test.
            if(planStatus == HIPTENSOR_STATUS_ARCH_MISMATCH)
            {
                GTEST_SKIP() << "The device has no kernel for this operation";
            }
            ASSERT_EQ(planStatus, HIPTENSOR_STATUS_SUCCESS);

            std::array<std::optional<DeviceBuffer<float>>, 3> buffers;
            std::array<void const*, 3>                        data{};
            std::array<float, 3>                              scales{};
            for(std::size_t k = 0; k < inputs.size(); k++)
            {
                if(!inputs[k].data.empty())
                {
                    buffers[k].emplace(inputs[k].data);
                    data[k] = buffers[k]->ptr;
                }
                scales[k] = inputs[k].scale;
            }
            DeviceBuffer<float> deviceD(std::vector<float>(layoutD.span(), kNaN));

            switch(inputs.size())
            {
            case 1:
                status
                    = hiptensorPermute(api.handle, plan, &scales[0], data[0], deviceD.ptr, nullptr);
                break;
            case 2:
                status = hiptensorElementwiseBinaryExecute(api.handle,
                                                           plan,
                                                           &scales[0],
                                                           data[0],
                                                           &scales[1],
                                                           data[1],
                                                           deviceD.ptr,
                                                           nullptr);
                break;
            default:
                status = hiptensorElementwiseTrinaryExecute(api.handle,
                                                            plan,
                                                            &scales[0],
                                                            data[0],
                                                            &scales[1],
                                                            data[1],
                                                            &scales[2],
                                                            data[2],
                                                            deviceD.ptr,
                                                            nullptr);
                break;
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(status == HIPTENSOR_STATUS_SUCCESS)
            {
                d = deviceD.read();
            }
        }

        // Runs the operation and checks that it succeeds with D as expectedAt computes it, and
        // that the gaps of D are not written.
        void check(std::vector<Input> const&               inputs,
                   std::vector<hiptensorOperator_t> const& binaryOps,
                   Layout const&                           layoutD = kMN)
        {
            hiptensorStatus_t  status = HIPTENSOR_STATUS_SUCCESS;
            std::vector<float> d;
            run(inputs, binaryOps, layoutD, status, d);
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

            std::vector<bool> isElement(d.size(), false);
            int64_t           mismatches = 0;
            for(int64_t i = 0; i < M; i++)
            {
                for(int64_t j = 0; j < N; j++)
                {
                    auto const offset   = layoutD.offset(i, j);
                    auto const expected = expectedAt(inputs, binaryOps, i, j);
                    isElement[offset]   = true;
                    if(!(d[offset] == expected))
                    {
                        if(mismatches == 0)
                        {
                            ADD_FAILURE() << "D(" << i << ", " << j << ") = " << d[offset]
                                          << ", expected " << expected;
                        }
                        mismatches++;
                    }
                }
            }
            for(std::size_t offset = 0; offset < d.size(); offset++)
            {
                if(!isElement[offset] && !std::isnan(d[offset]))
                {
                    if(mismatches == 0)
                    {
                        ADD_FAILURE() << "the gap of D at " << offset << " was written";
                    }
                    mismatches++;
                }
            }
            EXPECT_EQ(mismatches, 0);
        }
    };

    std::vector<hiptensorOperator_t> const kBinaryOps
        = {HIPTENSOR_OP_ADD, HIPTENSOR_OP_MUL, HIPTENSOR_OP_MAX, HIPTENSOR_OP_MIN};

    // {opAB, opABC} pairs of distinct operators, so that applying them in the wrong positions
    // changes the result.
    std::vector<std::vector<hiptensorOperator_t>> const kTrinaryOps
        = {{HIPTENSOR_OP_ADD, HIPTENSOR_OP_MUL},
           {HIPTENSOR_OP_MUL, HIPTENSOR_OP_MAX},
           {HIPTENSOR_OP_MIN, HIPTENSOR_OP_ADD}};
} // namespace

// With alpha 0, the permutation does not read A: B is zero.
TEST_F(ElementwiseZeroScalesTest, PermuteZeroAlphaDoesNotReadA)
{
    for(auto const& [name, a] : unread(kMN))
    {
        SCOPED_TRACE(name);
        check({a}, {});
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// The same through permuted modes and a padded output.
TEST_F(ElementwiseZeroScalesTest, PermuteZeroAlphaWritesAPaddedOutput)
{
    for(auto const& [name, a] : unread(kNM))
    {
        SCOPED_TRACE(name);
        check({a}, {}, kPaddedMN);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
}

// With alpha or gamma 0, the binary operation does not read that input: its term in opAC is zero.
TEST_F(ElementwiseZeroScalesTest, BinaryZeroScaleDoesNotReadItsInput)
{
    for(std::size_t zero = 0; zero < 2; zero++)
    {
        for(auto const& [name, unreadInput] : unread(kMN))
        {
            for(auto opAC : kBinaryOps)
            {
                SCOPED_TRACE(::testing::Message()
                             << "input " << zero << " zero-scaled (" << name << "), opAC " << opAC);
                std::vector<Input> inputs = {makeInput(kMN, smallA, 2.0f, HIPTENSOR_OP_IDENTITY),
                                             makeInput(kMN, smallC, -4.0f, HIPTENSOR_OP_NEG)};
                inputs[zero]              = unreadInput;
                check(inputs, {opAC});
                if(HasFatalFailure() || IsSkipped())
                {
                    return;
                }
            }
        }
    }
}

// With alpha, beta or gamma 0, the trinary operation does not read that input: its term in opAB
// or opABC is zero.
TEST_F(ElementwiseZeroScalesTest, TrinaryZeroScaleDoesNotReadItsInput)
{
    for(std::size_t zero = 0; zero < 3; zero++)
    {
        for(auto const& [name, unreadInput] : unread(kMN))
        {
            for(auto const& ops : kTrinaryOps)
            {
                SCOPED_TRACE(::testing::Message() << "input " << zero << " zero-scaled (" << name
                                                  << "), opAB " << ops[0] << ", opABC " << ops[1]);
                std::vector<Input> inputs = {makeInput(kMN, smallA, 2.0f, HIPTENSOR_OP_IDENTITY),
                                             makeInput(kMN, smallB, 0.5f, HIPTENSOR_OP_NEG),
                                             makeInput(kMN, smallC, -4.0f, HIPTENSOR_OP_IDENTITY)};
                inputs[zero]              = unreadInput;
                check(inputs, ops);
                if(HasFatalFailure() || IsSkipped())
                {
                    return;
                }
            }
        }
    }
}

// With every scaling factor 0, no input is read: D is opAC, or opABC, of zeros, which is zero.
TEST_F(ElementwiseZeroScalesTest, AllScalesZeroSetDToZero)
{
    for(auto const& [name, unreadInput] : unread(kMN))
    {
        for(auto opAC : kBinaryOps)
        {
            SCOPED_TRACE(::testing::Message() << "binary (" << name << "), opAC " << opAC);
            check({unreadInput, unreadInput}, {opAC});
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
        }
        for(auto const& ops : kTrinaryOps)
        {
            SCOPED_TRACE(::testing::Message()
                         << "trinary (" << name << "), opAB " << ops[0] << ", opABC " << ops[1]);
            check({unreadInput, unreadInput, unreadInput}, ops);
            if(HasFatalFailure() || IsSkipped())
            {
                return;
            }
        }
    }
}

// With a zero scaling factor, the inputs that are read are indexed along D's modes: A with its
// modes swapped, an input broadcast along 'm', and a padded D.
TEST_F(ElementwiseZeroScalesTest, ZeroScaleWithPermutedAndBroadcastInputs)
{
    {
        SCOPED_TRACE("binary, gamma 0");
        check({makeInput(kNM, smallA, 2.0f, HIPTENSOR_OP_NEG),
               makeInput(kN, nonFinite, 0.0f, HIPTENSOR_OP_IDENTITY)},
              {HIPTENSOR_OP_ADD},
              kPaddedMN);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
    {
        SCOPED_TRACE("binary, alpha 0");
        check({makeInput(kNM, nonFinite, 0.0f, HIPTENSOR_OP_IDENTITY),
               makeInput(kN, smallC, 4.0f, HIPTENSOR_OP_IDENTITY)},
              {HIPTENSOR_OP_MAX},
              kPaddedMN);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
    }
    {
        SCOPED_TRACE("trinary, beta 0");
        check({makeInput(kNM, smallA, 2.0f, HIPTENSOR_OP_IDENTITY),
               makeInput(kN, nonFinite, 0.0f, HIPTENSOR_OP_IDENTITY),
               makeInput(kMN, smallC, -0.5f, HIPTENSOR_OP_NEG)},
              {HIPTENSOR_OP_ADD, HIPTENSOR_OP_MUL},
              kPaddedMN);
    }
}

// An input whose scaling factor is not zero must be given.
TEST_F(ElementwiseZeroScalesTest, NonzeroScaleRequiresItsInput)
{
    std::vector<std::vector<Input>> const cases
        = {{Input{kMN, {}, HIPTENSOR_OP_IDENTITY, 2.0f}},
           {Input{kMN, {}, HIPTENSOR_OP_IDENTITY, 2.0f},
            makeInput(kMN, smallC, 0.0f, HIPTENSOR_OP_IDENTITY)},
           {makeInput(kMN, smallA, 0.0f, HIPTENSOR_OP_IDENTITY),
            Input{kMN, {}, HIPTENSOR_OP_IDENTITY, 2.0f}},
           {makeInput(kMN, smallA, 0.0f, HIPTENSOR_OP_IDENTITY),
            Input{kMN, {}, HIPTENSOR_OP_IDENTITY, 2.0f},
            makeInput(kMN, smallC, 0.0f, HIPTENSOR_OP_IDENTITY)}};
    for(auto const& inputs : cases)
    {
        SCOPED_TRACE(::testing::Message() << inputs.size() << " inputs");
        std::vector<hiptensorOperator_t> binaryOps(inputs.size() - 1, HIPTENSOR_OP_ADD);
        hiptensorStatus_t                status = HIPTENSOR_STATUS_SUCCESS;
        std::vector<float>               d;
        run(inputs, binaryOps, kMN, status, d);
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        EXPECT_EQ(status, HIPTENSOR_STATUS_NOT_INITIALIZED);
    }
}
