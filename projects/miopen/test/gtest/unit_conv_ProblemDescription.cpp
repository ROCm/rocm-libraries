/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2024 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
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

#include <gtest/gtest.h>
#include <miopen/conv/problem_description.hpp>
#include <miopen/db.hpp>
#include <miopen/db_disable.hpp>
#include <miopen/db_record.hpp>
#include <miopen/execution_context.hpp>
#include <miopen/ramdb.hpp>
#include <miopen/readonlyramdb.hpp>
#include <miopen/temp_file.hpp>

#include <sstream>
#include <utility>

#include "unit_TensorDescriptor.hpp"
#include "get_handle.hpp"
#include "unit_conv_ConvolutionDescriptor.hpp"

namespace {

struct TestCaseProblemDescription
{
    miopen::unit_tests::TensorDescriptorParams in;
    miopen::unit_tests::TensorDescriptorParams weights;
    miopen::unit_tests::TensorDescriptorParams out;
    miopen::unit_tests::ConvolutionDescriptorParams conv;
    miopen::conv::Direction direction;

    std::string layout_in;
    std::string layout_weights;
    std::string layout_out;

    friend std::ostream& operator<<(std::ostream& os, const TestCaseProblemDescription& tc)
    {
        os << "(";
        os << "(" << tc.in << "), ";
        os << "(" << tc.weights << "), ";
        os << "(" << tc.out << "), ";
        os << "(" << tc.conv << "), ";
        os << static_cast<int>(tc.direction) << ", ";
        os << tc.layout_in << ", ";
        os << tc.layout_weights << ", ";
        os << tc.layout_out;
        os << ")";
        return os;
    }
};

class TestLayoutCalc : public ::testing::TestWithParam<TestCaseProblemDescription>
{
public:
    static auto GetTestCases()
    {
        using TestCase = TestCaseProblemDescription;

        return std::vector{
            // clang-format off
            // 4D
            TestCase{
                {miopenHalf, miopenTensorNCHW, {1, 4, 4, 4}}, // NCHW
                {miopenHalf, miopenTensorNCHW, {1, 4, 4, 4}}, // NCHW
                {miopenHalf, miopenTensorNCHW, {1, 4, 4, 4}}, // NCHW
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {1, 1, 1, 1}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {1, 1, 1, 1}, {1000, 100, 10, 1}}, // NCHW
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, miopenTensorNHWC, {1, 4, 4, 4}}, // NHWC
                {miopenHalf, miopenTensorNHWC, {1, 4, 4, 4}}, // NHWC
                {miopenHalf, miopenTensorNHWC, {1, 4, 4, 4}}, // NHWC
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NHWC", "NHWC", "NHWC"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {1, 1, 1, 1}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {1, 1, 1, 1}, {1000, 1, 100, 10}}, // NHWC
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NHWC", "NHWC", "NHWC"
            },
            TestCase{
                {miopenHalf, miopenTensorCHWN, {1, 4, 4, 4}}, // CHWN
                {miopenHalf, miopenTensorCHWN, {1, 4, 4, 4}}, // CHWN
                {miopenHalf, miopenTensorCHWN, {1, 4, 4, 4}}, // CHWN
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "CHWN", "CHWN", "CHWN"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1, 1000, 100, 10}}, // CHWN
                {miopenHalf, {1, 1, 1, 1}, {1, 1000, 100, 10}}, // CHWN
                {miopenHalf, {1, 1, 1, 1}, {1, 1000, 100, 10}}, // CHWN
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "CHWN", "CHWN", "CHWN"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {1, 1, 1, 1}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {1, 1, 1, 1}, {1, 1000, 100, 10}}, // CHWN
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, {2, 2, 2, 2}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {2, 2, 2, 2}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {2, 2, 2, 2}, {1, 1000, 100, 10}}, // CHWN
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NHWC", "CHWN"
            },
            TestCase{
                {miopenHalf, {2, 2, 2, 2}, {1, 1000, 100, 10}}, // CHWN
                {miopenHalf, {2, 2, 2, 2}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {2, 2, 2, 2}, {1000, 1, 100, 10}}, // NHWC
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "CHWN", "NCHW", "NHWC"
            },
            TestCase{
                {miopenHalf, {2, 2, 2, 2}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {2, 2, 2, 2}, {1, 1000, 100, 10}}, // CHWN
                {miopenHalf, {2, 2, 2, 2}, {1000, 100, 10, 1}}, // NCHW
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NHWC", "CHWN", "NCHW"
            },
            TestCase{
                {miopenHalf, miopenTensorNCHWc4, {1, 16, 4, 4}}, // NCHWc4
                {miopenHalf, miopenTensorNCHWc4, {4, 16, 4, 4}}, // NCHWc4
                {miopenHalf, miopenTensorNCHWc4, {1, 16, 4, 4}}, // NCHWc4
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHWc", "NCHWc", "NCHWc"
            },
            TestCase{
                {miopenHalf, miopenTensorNCHWc8, {1, 32, 4, 4}}, // NCHWc8
                {miopenHalf, miopenTensorNCHWc8, {8, 32, 4, 4}}, // NCHWc8
                {miopenHalf, miopenTensorNCHWc8, {1, 32, 4, 4}}, // NCHWc8
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHWc", "NCHWc", "NCHWc"
            },
            TestCase{
                {miopenHalf, miopenTensorCHWNc4, {1, 16, 4, 4}}, // CHWNc4
                {miopenHalf, miopenTensorCHWNc4, {4, 16, 4, 4}}, // CHWNc4
                {miopenHalf, miopenTensorCHWNc4, {1, 16, 4, 4}}, // CHWNc4
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "CHWNc", "CHWNc", "CHWNc"
            },
            TestCase{
                {miopenHalf, miopenTensorCHWNc8, {1, 32, 4, 4}}, // CHWNc8
                {miopenHalf, miopenTensorCHWNc8, {8, 32, 4, 4}}, // CHWNc8
                {miopenHalf, miopenTensorCHWNc8, {1, 32, 4, 4}}, // CHWNc8
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "CHWNc", "CHWNc", "CHWNc"
            },
#if 1
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1, 1, 1, 1}}, // ?
                {miopenHalf, {1, 1, 1, 1}, {1, 1, 1, 1}}, // ?
                {miopenHalf, {1, 1, 1, 1}, {1, 1, 1, 1}}, // ?
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
#endif
            // 5D
            TestCase{
                {miopenHalf, miopenTensorNCDHW, {1, 4, 4, 4, 4}}, // NCDHW
                {miopenHalf, miopenTensorNCDHW, {1, 4, 4, 4, 4}}, // NCDHW
                {miopenHalf, miopenTensorNCDHW, {1, 4, 4, 4, 4}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, miopenTensorNDHWC, {1, 4, 4, 4, 4}}, // NDHWC
                {miopenHalf, miopenTensorNDHWC, {1, 4, 4, 4, 4}}, // NDHWC
                {miopenHalf, miopenTensorNDHWC, {1, 4, 4, 4, 4}}, // NDHWC
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NDHWC", "NDHWC", "NDHWC"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NDHWC", "NDHWC", "NDHWC"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, miopenTensorNCDHW, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 10, 10, 10, 10}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, {10, 10, 10, 10, 10}, {10000, 1, 1000, 100, 10}}, // NDHWC
                {miopenHalf, miopenTensorNCDHW, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NDHWC", "NDHWC", "NDHWC"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, // ?
                {miopenHalf, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, // ?
                {miopenHalf, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, // ?
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {1000, 100, 10, 1}}, // NCHW
                {miopenHalf, {1, 1, 1, 1}, {1000, 1, 100, 10}}, // NHWC
                {miopenHalf, {1, 1, 1, 1}, {1, 1000, 100, 10}}, // CHWN
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NCWH (NCHW | NHWC allowed with less restrictive checks)
                {miopenHalf, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NCWH (NCHW | NHWC allowed with less restrictive checks)
                {miopenHalf, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NCWH (NCHW | NHWC allowed with less restrictive checks)
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::BackwardData,            // Calculating output tensor with invalid input tensor layout isn't allowed.
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, miopenTensorNCHW, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NCHW
                {miopenHalf, miopenTensorNHWC, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NHWC
                {miopenHalf, {2, 1, 3, 1}, {3000, 1000, 1, 100}}, // NCWH (NCHW | NHWC allowed with less restrictive checks)
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1}, {500, 400, 300, 200}}, // NCHW
                {miopenHalf, {4, 1, 3, 3}, {36, 9, 3, 1}},        // NCHW
                {miopenHalf, {4, 4, 1, 1}, {8, 1, 1, 1}},         // NHWC | NCHW
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NCHW", "NCHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 2, 3, 4}, {24000, 12000, 12, 4, 1}}, // NCDHW
                {miopenHalf, {1, 1, 2, 3, 4}, {24000, 12000, 12, 4, 1}}, // NCDHW
                {miopenHalf, {1, 1, 2, 3, 4}, {24000, 12000, 12, 4, 1}}, // NCDHW
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            TestCase{
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1000, 100, 10, 1}}, // NCDHW strides
                {miopenHalf, {1, 1, 1, 1, 1}, {10000, 1, 1000, 100, 10}}, // NDHWC strides
                {miopenHalf, {1, 1, 1, 1, 1}, {1, 10000, 1000, 100, 10}}, // CDHWN strides
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NCDHW", "NCDHW"
            },
            // Shapes all default to their stride order no matching valid layouts
            TestCase{
                {miopenHalf, {2, 3, 4, 5}, {60, 20, 5, 1}},      // Valid NCHW
                {miopenHalf, {2, 3, 4, 5}, {120, 1, 6, 30}},     // Invalid/inconsistent stride pattern
                {miopenHalf, {2, 3, 4, 5}, {60, 20, 5, 1}},      // Valid NCHW
                {{0, 0}, {1, 1}, {1, 1}},
                miopen::conv::Direction::Forward,
                "NCHW", "NWHC", "NCHW"
            },
            TestCase{
                {miopenHalf, {2, 2, 2, 2, 2}, {10000, 1000, 100, 10, 1}}, // NCDHW strides
                {miopenHalf, {2, 2, 2, 2, 2}, {10000, 1, 1000, 100, 10}}, // NDHWC strides
                {miopenHalf, {2, 2, 2, 2, 2}, {1, 10000, 1000, 100, 10}}, // CDHWN strides
                {{0, 0, 0}, {1, 1, 1}, {1, 1, 1}},
                miopen::conv::Direction::Forward,
                "NCDHW", "NDHWC", "CDHWN"
            },
            // clang-format on
        };
    }

    void RunTest()
    {
        const auto p = GetParam();

        auto inLayoutDescriptor      = p.in.GetTensorDescriptor();
        auto weightsLayoutDescriptor = p.weights.GetTensorDescriptor();
        auto outLayoutDescriptor     = p.out.GetTensorDescriptor();
        auto convDescriptor          = p.conv.GetConvolutionDescriptor();
        const auto pd                = miopen::conv::ProblemDescription{inLayoutDescriptor,
                                                         weightsLayoutDescriptor,
                                                         outLayoutDescriptor,
                                                         convDescriptor,
                                                         p.direction};
        ASSERT_EQ(pd.GetInLayout(), p.layout_in);
        ASSERT_EQ(pd.GetWeightsLayout(), p.layout_weights);
        ASSERT_EQ(pd.GetOutLayout(), p.layout_out);

        if(p.direction == miopen::conv::Direction::Forward)
        {
            auto output = convDescriptor.GetForwardOutputTensor(
                inLayoutDescriptor, weightsLayoutDescriptor, outLayoutDescriptor.GetType());

            ASSERT_EQ(inLayoutDescriptor.GetLayoutEnum(), output.GetLayoutEnum());
            ASSERT_EQ(inLayoutDescriptor.GetLayout_str(), output.GetLayout_str());
            ASSERT_EQ(inLayoutDescriptor.GetLayoutEnum(), output.GetLayoutEnum());
        }
    }
};

} // namespace

using CPU_ConvProblemDescriptionTestLayoutCalc_NONE = TestLayoutCalc;

TEST_P(CPU_ConvProblemDescriptionTestLayoutCalc_NONE, ConvProblemDescription) { this->RunTest(); };

INSTANTIATE_TEST_SUITE_P(Standard,
                         CPU_ConvProblemDescriptionTestLayoutCalc_NONE,
                         testing::ValuesIn(TestLayoutCalc::GetTestCases()));

namespace {

struct TestCaseProblemKeys
{
    miopen::unit_tests::TensorDescriptorParams in;
    miopen::unit_tests::TensorDescriptorParams weights;
    miopen::unit_tests::TensorDescriptorParams out;
    miopen::unit_tests::ConvolutionDescriptorParams conv;
    miopen::conv::Direction direction;

    std::string find_db_key;
    std::string network_config;

    friend std::ostream& operator<<(std::ostream& os, const TestCaseProblemKeys& tc)
    {
        return os << "(" << tc.find_db_key << ", " << tc.network_config << ")";
    }
};

class TestProblemKeys : public ::testing::TestWithParam<TestCaseProblemKeys>
{
public:
    static auto GetTestCases()
    {
        using TestCase = TestCaseProblemKeys;

        return std::vector{
            // clang-format off
            // Default mode: the keys must not change, so existing find-db records stay valid.
            TestCase{
                {miopenFloat, miopenTensorNCHW, {16, 64, 400, 400}},
                {miopenFloat, miopenTensorNCHW, {64, 3, 7, 7}},
                {miopenFloat, miopenTensorNCHW, {16, 3, 800, 800}},
                {{3, 3}, {2, 2}, {1, 1}},
                miopen::conv::Direction::BackwardWeights,
                "64-400-400-7x7-3-800-800-16-3x3-2x2-1x1-0-NCHW-FP32-W",
                "64x400x400x7x7x3x800x800x16xNCHWxFP32x3x3x2x2x1x1x1xWxDefault"
            },
            // Deterministic mode: the keys must differ from the default mode.
            TestCase{
                {miopenFloat, miopenTensorNCHW, {16, 64, 400, 400}},
                {miopenFloat, miopenTensorNCHW, {64, 3, 7, 7}},
                {miopenFloat, miopenTensorNCHW, {16, 3, 800, 800}},
                {{3, 3}, {2, 2}, {1, 1}, 1, true},
                miopen::conv::Direction::BackwardWeights,
                "64-400-400-7x7-3-800-800-16-3x3-2x2-1x1-0-NCHW-FP32-W_det",
                "64x400x400x7x7x3x800x800x16xNCHWxFP32xdetx3x3x2x2x1x1x1xWxDefault"
            },
            TestCase{
                {miopenHalf, miopenTensorNCHW, {16, 72, 56, 56}},
                {miopenHalf, miopenTensorNCHW, {72, 1, 5, 5}},
                {miopenHalf, miopenTensorNCHW, {16, 72, 28, 28}},
                {{2, 2}, {2, 2}, {1, 1}, 72},
                miopen::conv::Direction::Forward,
                "72-56-56-5x5-72-28-28-16-2x2-2x2-1x1-0-NCHW-FP16-F_g72",
                "72x56x56x5x5x72x28x28x16xNCHWxFP16x2x2x2x2x1x1x72xFxDefault"
            },
            TestCase{
                {miopenHalf, miopenTensorNCHW, {16, 72, 56, 56}},
                {miopenHalf, miopenTensorNCHW, {72, 1, 5, 5}},
                {miopenHalf, miopenTensorNCHW, {16, 72, 28, 28}},
                {{2, 2}, {2, 2}, {1, 1}, 72, true},
                miopen::conv::Direction::Forward,
                "72-56-56-5x5-72-28-28-16-2x2-2x2-1x1-0-NCHW-FP16-F_g72_det",
                "72x56x56x5x5x72x28x28x16xNCHWxFP16xdetx2x2x2x2x1x1x72xFxDefault"
            },
            // clang-format on
        };
    }

    void RunTest()
    {
        // The variable overrides the deterministic attribute of the test cases.
        if(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC)
            GTEST_SKIP() << "MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC is set";

        const auto p       = GetParam();
        const auto problem = miopen::conv::ProblemDescription{p.in.GetTensorDescriptor(),
                                                              p.weights.GetTensorDescriptor(),
                                                              p.out.GetTensorDescriptor(),
                                                              p.conv.GetConvolutionDescriptor(),
                                                              p.direction};

        std::ostringstream find_db_key;
        problem.Serialize(find_db_key);
        EXPECT_EQ(find_db_key.str(), p.find_db_key);
        EXPECT_EQ(problem.MakeNetworkConfig().ToString(), p.network_config);
    }
};

} // namespace

using CPU_ConvProblemDescriptionTestKeys_NONE = TestProblemKeys;

TEST_P(CPU_ConvProblemDescriptionTestKeys_NONE, ConvProblemDescription) { this->RunTest(); }

INSTANTIATE_TEST_SUITE_P(Standard,
                         CPU_ConvProblemDescriptionTestKeys_NONE,
                         testing::ValuesIn(TestProblemKeys::GetTestCases()));

// The optional find-db key parts come in a fixed order: cast types, "_det", then strides.
using CPU_ConvProblemDescriptionKeyOrder_NONE = testing::TestWithParam<int>;

TEST_P(CPU_ConvProblemDescriptionKeyOrder_NONE, CastDeterministicStrides)
{
    if(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC)
        GTEST_SKIP() << "MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC is set";

    // Strides {512, 64, 8, 1} are not packed, so the key gets an input stride part.
    auto in = miopen::unit_tests::TensorDescriptorParams{miopenHalf, {2, 4, 8, 8}, {512, 64, 8, 1}}
                  .GetTensorDescriptor();
    auto weights = miopen::unit_tests::TensorDescriptorParams{
        miopenHalf,
        miopenTensorNCHW,
        {8, 4, 3, 3}}.GetTensorDescriptor();
    const auto out = miopen::unit_tests::TensorDescriptorParams{
        miopenHalf,
        miopenTensorNCHW,
        {2, 8, 8, 8}}.GetTensorDescriptor();
    // TensorDescriptor::SetCastType is not exported, so use the public API.
    ASSERT_EQ(miopenSetTensorCastType(&in, miopenFloat8_fnuz), miopenStatusSuccess);
    ASSERT_EQ(miopenSetTensorCastType(&weights, miopenFloat8_fnuz), miopenStatusSuccess);
    const auto conv =
        miopen::unit_tests::ConvolutionDescriptorParams{{1, 1}, {1, 1}, {1, 1}, 1, true}
            .GetConvolutionDescriptor();
    const auto problem =
        miopen::conv::ProblemDescription{in, weights, out, conv, miopen::conv::Direction::Forward};

    std::ostringstream find_db_key;
    problem.Serialize(find_db_key);
    EXPECT_EQ(find_db_key.str(),
              "4-8-8-3x3-8-8-8-2-1x1-1x1-1x1-0-NCHW-FP16-F_ciFP8_cwFP8_det_si_512-64-8-1");
    EXPECT_EQ(problem.MakeNetworkConfig().ToString(),
              "4x8x8x3x3x8x8x8x2xNCHWxFP16xciFP8cwFP8detx1x1x1x1x1x1x1xFxDefault");
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_ConvProblemDescriptionKeyOrder_NONE, testing::Values(0));

namespace {

miopen::conv::ProblemDescription MakeDeterministicPerfDbProblem(bool deterministic)
{
    return miopen::conv::ProblemDescription{
        miopen::unit_tests::TensorDescriptorParams{
            miopenFloat, miopenTensorNCHW, {16, 64, 400, 400}}
            .GetTensorDescriptor(),
        miopen::unit_tests::TensorDescriptorParams{miopenFloat, miopenTensorNCHW, {64, 3, 7, 7}}
            .GetTensorDescriptor(),
        miopen::unit_tests::TensorDescriptorParams{miopenFloat, miopenTensorNCHW, {16, 3, 800, 800}}
            .GetTensorDescriptor(),
        miopen::unit_tests::ConvolutionDescriptorParams{{3, 3}, {2, 2}, {1, 1}, 1, deterministic}
            .GetConvolutionDescriptor(),
        miopen::conv::Direction::BackwardWeights};
}

struct ScopedDetEnvOverride
{
    bool had_value = static_cast<bool>(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC);
    bool old_value = had_value ? miopen::env::value(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC) : false;

    explicit ScopedDetEnvOverride(bool val)
    {
        miopen::env::update(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC, val);
    }

    ~ScopedDetEnvOverride()
    {
        if(had_value)
            miopen::env::update(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC, old_value);
        else
            miopen::env::clear(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC);
    }
};

} // namespace

// Deterministic mode appends "DET" to the text perf-db key so deterministic tuning does not
// overwrite default-mode records. Default-mode keys and the SQLite schema stay unchanged.
using CPU_ConvProblemDescriptionPerfDbKey_NONE = testing::TestWithParam<int>;

TEST_P(CPU_ConvProblemDescriptionPerfDbKey_NONE, DeterministicModeAppendsDet)
{
    if(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC)
        GTEST_SKIP() << "MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC is set";

    const auto prob_default = MakeDeterministicPerfDbProblem(false);
    const auto prob_det     = MakeDeterministicPerfDbProblem(true);
    const auto key_default  = miopen::DbRecord(miopen::DbKinds::PerfDb, prob_default).GetKey();
    const auto key_det      = miopen::DbRecord(miopen::DbKinds::PerfDb, prob_det).GetKey();

    EXPECT_EQ(key_default, "2x64x400x400x1x7x7x1x3x16x3x3x0x2x2x0x1x1x0x0x1xNCHWxFP32xW");
    EXPECT_EQ(key_det, key_default + "xDET");

#if MIOPEN_ENABLE_SQLITE
    EXPECT_EQ(prob_det.FieldNames(), prob_default.FieldNames());
    EXPECT_EQ(prob_det.WhereClause(), prob_default.WhereClause());
    EXPECT_EQ(prob_det.CreateQuery(), prob_default.CreateQuery());
    EXPECT_EQ(prob_det.InsertQuery(), prob_default.InsertQuery());
#endif
}

TEST_P(CPU_ConvProblemDescriptionPerfDbKey_NONE, EnvVarOverridesDeterministicAttribute)
{
    const auto prob_default = MakeDeterministicPerfDbProblem(false);
    const auto prob_det     = MakeDeterministicPerfDbProblem(true);
    const std::string expected_default =
        "2x64x400x400x1x7x7x1x3x16x3x3x0x2x2x0x1x1x0x0x1xNCHWxFP32xW";

    {
        const ScopedDetEnvOverride force_det{true};
        EXPECT_EQ(miopen::DbRecord(miopen::DbKinds::PerfDb, prob_default).GetKey(),
                  expected_default + "xDET");
        EXPECT_EQ(miopen::DbRecord(miopen::DbKinds::PerfDb, prob_det).GetKey(),
                  expected_default + "xDET");
    }
    {
        const ScopedDetEnvOverride force_non_det{false};
        EXPECT_EQ(miopen::DbRecord(miopen::DbKinds::PerfDb, prob_default).GetKey(),
                  expected_default);
        EXPECT_EQ(miopen::DbRecord(miopen::DbKinds::PerfDb, prob_det).GetKey(), expected_default);
    }
}

TEST_P(CPU_ConvProblemDescriptionPerfDbKey_NONE, DeterministicModeIsolatedInMultiFileDb)
{
    if(MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC)
        GTEST_SKIP() << "MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC is set";
    if(static_cast<bool>(MIOPEN_DISABLE_USERDB) || miopen::IsUserDbDisabled())
        GTEST_SKIP() << "User db is disabled";

#if !MIOPEN_DISABLE_USERDB
    struct TestPerfConfig
    {
        std::string value;
        void Serialize(std::ostream& s) const { s << value; }
        bool Deserialize(const std::string& s)
        {
            value = s;
            return true;
        }
    };

    struct ScopedEmbedFsOverride
    {
        bool saved = std::exchange(miopen::debug::rordb_embed_fs_override(), true);
        ~ScopedEmbedFsOverride() { miopen::debug::rordb_embed_fs_override() = saved; }
    };

    const ScopedEmbedFsOverride embed_fs_override;
    const auto prob_default = MakeDeterministicPerfDbProblem(false);
    const auto prob_det     = MakeDeterministicPerfDbProblem(true);
    const miopen::TempFile sys_file{"miopen.test.conv_det_perf_db.sys"};
    const miopen::TempFile user_file{"miopen.test.conv_det_perf_db.user"};
    const std::string solver_id = "ConvHipImplicitGemmGroupWrwXdlops";

    {
        miopen::PlainTextDb sys_db{miopen::DbKinds::PerfDb, sys_file};
        ASSERT_TRUE(
            sys_db.Update(prob_default, solver_id, TestPerfConfig{"sys_default_cfg"}).has_value());
    }

    miopen::MultiFileDb<miopen::ReadonlyRamDb, miopen::RamDb, true> db{
        miopen::DbKinds::PerfDb, sys_file, user_file};

    // Before deterministic tuning, default mode reads the system record and deterministic misses.
    TestPerfConfig loaded;
    ASSERT_TRUE(db.Load(prob_default, solver_id, loaded));
    EXPECT_EQ(loaded.value, "sys_default_cfg");
    EXPECT_FALSE(db.Load(prob_det, solver_id, loaded));

    // Deterministic tuning writes to the user db without shadowing the default-mode system record.
    ASSERT_TRUE(db.Update(prob_det, solver_id, TestPerfConfig{"user_det_cfg"}).has_value());
    ASSERT_TRUE(db.Load(prob_default, solver_id, loaded));
    EXPECT_EQ(loaded.value, "sys_default_cfg");
    ASSERT_TRUE(db.Load(prob_det, solver_id, loaded));
    EXPECT_EQ(loaded.value, "user_det_cfg");

    // Removing the deterministic user record leaves the default-mode system record intact.
    ASSERT_TRUE(db.Remove(prob_det, solver_id));
    EXPECT_FALSE(db.Load(prob_det, solver_id, loaded));
    ASSERT_TRUE(db.Load(prob_default, solver_id, loaded));
    EXPECT_EQ(loaded.value, "sys_default_cfg");
#endif
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_ConvProblemDescriptionPerfDbKey_NONE, testing::Values(0));

namespace {

miopen::conv::ProblemDescription MakeSetupFloatsProblem(miopenDataType_t in_type,
                                                        miopenDataType_t out_type)
{
    return miopen::conv::ProblemDescription{
        miopen::unit_tests::TensorDescriptorParams{in_type, miopenTensorNCHW, {1, 8, 8, 8}}
            .GetTensorDescriptor(),
        miopen::unit_tests::TensorDescriptorParams{in_type, miopenTensorNCHW, {8, 8, 3, 3}}
            .GetTensorDescriptor(),
        miopen::unit_tests::TensorDescriptorParams{out_type, miopenTensorNCHW, {1, 8, 6, 6}}
            .GetTensorDescriptor(),
        miopen::unit_tests::ConvolutionDescriptorParams{{0, 0}, {1, 1}, {1, 1}}
            .GetConvolutionDescriptor(),
        miopen::conv::Direction::Forward};
}

struct TestCaseSetupFloats
{
    miopenDataType_t in_type;
    miopenDataType_t out_type;

    friend std::ostream& operator<<(std::ostream& os, const TestCaseSetupFloats& tc)
    {
        return os << "(" << miopen::GetDataTypeName(tc.in_type) << ", "
                  << miopen::GetDataTypeName(tc.out_type) << ")";
    }
};

} // namespace

using CPU_ConvProblemDescriptionSetupFloats_NONE = testing::TestWithParam<TestCaseSetupFloats>;

// SetupFloats() adds the data type defines to the kernel build options, which key the kernel
// binary cache. PrepareInvoker() calls it again on a context that already has them (after
// CompileSolution() and on the find-db hit path), so the second call must keep the options.
TEST_P(CPU_ConvProblemDescriptionSetupFloats_NONE, SecondCallKeepsBuildOptions)
{
    const auto problem = MakeSetupFloatsProblem(GetParam().in_type, GetParam().out_type);
    auto ctx           = miopen::ExecutionContext{&get_handle()};

    problem.SetupFloats(ctx);
    const auto once = ctx.general_compile_options;
    ASSERT_FALSE(once.empty());

    problem.SetupFloats(ctx);
    EXPECT_EQ(ctx.general_compile_options, once);
}

// The defines of another data type are still appended after the earlier ones, so the later
// data type takes effect. The Winograd xdlops transform sets up an fp32 problem on a copy of
// the context of the original problem.
TEST_P(CPU_ConvProblemDescriptionSetupFloats_NONE, OtherDataTypeIsAppended)
{
    const auto problem    = MakeSetupFloatsProblem(GetParam().in_type, GetParam().out_type);
    const auto other_type = GetParam().in_type == miopenHalf ? miopenFloat : miopenHalf;
    const auto other      = MakeSetupFloatsProblem(other_type, other_type);

    auto alone = miopen::ExecutionContext{&get_handle()};
    problem.SetupFloats(alone);

    auto ctx = miopen::ExecutionContext{&get_handle()};
    other.SetupFloats(ctx);
    const auto other_options = ctx.general_compile_options;
    problem.SetupFloats(ctx);
    EXPECT_EQ(ctx.general_compile_options, other_options + alone.general_compile_options);
}

INSTANTIATE_TEST_SUITE_P(Quick,
                         CPU_ConvProblemDescriptionSetupFloats_NONE,
                         testing::Values(TestCaseSetupFloats{miopenFloat, miopenFloat},
                                         TestCaseSetupFloats{miopenHalf, miopenHalf},
                                         TestCaseSetupFloats{miopenBFloat16, miopenBFloat16},
                                         TestCaseSetupFloats{miopenInt8, miopenInt32},
                                         TestCaseSetupFloats{miopenFloat8_fnuz, miopenFloat8_fnuz},
                                         TestCaseSetupFloats{miopenBFloat8_fnuz,
                                                             miopenBFloat8_fnuz}));
