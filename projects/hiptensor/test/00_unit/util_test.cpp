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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#include <cstring>
#include <gtest/gtest.h>
#include <iostream>

#include <data_types.hpp>
#include <data_types_impl.hpp>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>
#include <logger.hpp>
#include <util.hpp>

TEST(stridesFromLengthsTest, UtilTest)
{
    std::vector<int> input = {3, 4, 5};

    std::vector<int> expected = {20, 5, 1};
    auto             output   = hiptensor::stridesFromLengths(input, false); // col_major == false
    EXPECT_EQ(output, expected);

    expected = {1, 3, 12};
    output   = hiptensor::stridesFromLengths(input, true); // col_major == true
    EXPECT_EQ(output, expected);

    input    = {};
    expected = {};
    output   = hiptensor::stridesFromLengths(input);
    EXPECT_EQ(output, expected);
}

TEST(elementSpaceFromLengthsAndStridesTest, UtilTest)
{
    using V = std::vector<std::size_t>;

    // Packed strides span exactly the element count, in either order.
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4, 5}, V{1, 3, 12}), 60u);
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4, 5}, V{20, 5, 1}), 60u);

    // Padded strides span one past the offset of the last element.
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4}, V{1, 10}), 33u);
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4, 5}, V{1, 8, 64}), 3u + 24 + 256);

    // A broadcast (stride 0) mode adds nothing.
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4}, V{1, 0}), 3u);

    // An empty tensor spans nothing; a rank-0 tensor holds one element.
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 0}, V{1, 3}), 0u);
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{}, V{}), 1u);

    // Without matching strides, fall back to the packed element count.
    EXPECT_EQ(hiptensor::elementSpaceFromLengthsAndStrides(V{3, 4}, V{}), 12u);
}

TEST(elementsAreContiguousTest, UtilTest)
{
    using V = std::vector<std::size_t>;

    // Packed strides, in any mode order, and modes of extent 1 with any stride.
    EXPECT_TRUE(hiptensor::elementsAreContiguous(V{3, 4, 5}, V{1, 3, 12}));
    EXPECT_TRUE(hiptensor::elementsAreContiguous(V{3, 4, 5}, V{20, 5, 1}));
    EXPECT_TRUE(hiptensor::elementsAreContiguous(V{3, 4, 5}, V{4, 1, 12}));
    EXPECT_TRUE(hiptensor::elementsAreContiguous(V{3, 1, 4}, V{1, 100, 3}));
    EXPECT_TRUE(hiptensor::elementsAreContiguous(V{}, V{}));

    // Padded, strided or overlapping elements.
    EXPECT_FALSE(hiptensor::elementsAreContiguous(V{3, 4}, V{1, 10}));
    EXPECT_FALSE(hiptensor::elementsAreContiguous(V{4}, V{2}));
    EXPECT_FALSE(hiptensor::elementsAreContiguous(V{3, 4}, V{1, 0}));
    EXPECT_FALSE(hiptensor::elementsAreContiguous(V{3, 4}, V{1, 1}));

    // Without matching strides.
    EXPECT_FALSE(hiptensor::elementsAreContiguous(V{3, 4}, V{}));
}

TEST(hasSameLayoutTest, UtilTest)
{
    using M = std::vector<int32_t>;
    using V = std::vector<std::size_t>;

    // The output has modes a and b, lengths 3 and 4, strides 1 and 3.
    M const modesOut{'a', 'b'};
    V const lengthsOut{3, 4};
    V const stridesOut{1, 3};

    // Each mode of the output has the same stride in the input, in any mode order.
    EXPECT_TRUE(hiptensor::hasSameLayout(M{'a', 'b'}, V{1, 3}, modesOut, lengthsOut, stridesOut));
    EXPECT_TRUE(hiptensor::hasSameLayout(M{'b', 'a'}, V{3, 1}, modesOut, lengthsOut, stridesOut));
    // The same padded strides.
    EXPECT_TRUE(hiptensor::hasSameLayout(M{'b', 'a'}, V{8, 2}, modesOut, lengthsOut, V{2, 8}));
    // An input without modes carries the output's modes in the output's order.
    EXPECT_TRUE(hiptensor::hasSameLayout(M{}, V{1, 3}, modesOut, lengthsOut, stridesOut));
    // The stride of a mode of extent 1 moves no element.
    EXPECT_TRUE(hiptensor::hasSameLayout(M{'a', 'b'}, V{1, 7}, modesOut, V{3, 1}, stridesOut));

    // A mode with another stride: row-major against column-major.
    EXPECT_FALSE(hiptensor::hasSameLayout(M{'a', 'b'}, V{4, 1}, modesOut, lengthsOut, stridesOut));
    EXPECT_FALSE(hiptensor::hasSameLayout(M{}, V{4, 1}, modesOut, lengthsOut, stridesOut));
    // A mode of the output that the input does not have.
    EXPECT_FALSE(hiptensor::hasSameLayout(M{'a', 'c'}, V{1, 3}, modesOut, lengthsOut, stridesOut));
    // Modes, lengths and strides that disagree in size.
    EXPECT_FALSE(hiptensor::hasSameLayout(M{'a', 'b'}, V{1}, modesOut, lengthsOut, stridesOut));
    EXPECT_FALSE(hiptensor::hasSameLayout(M{'a', 'b'}, V{1, 3}, modesOut, V{3}, stridesOut));
    EXPECT_FALSE(hiptensor::hasSameLayout(M{'a', 'b'}, V{1, 3}, modesOut, lengthsOut, V{1}));
}

TEST(alignStridesToModesTest, UtilTest)
{
    std::vector<std::size_t> const strides = {1, 3, 12}; // packed col-major for {3, 4, 5}

    // Reference order equal to the tensor's own order leaves the strides untouched.
    EXPECT_EQ(hiptensor::alignStridesToModes({'a', 'b', 'c'}, {'a', 'b', 'c'}, strides),
              (std::vector<std::size_t>{1, 3, 12}));

    // A reordered tensor is permuted so that entry i is the stride of the reference mode i.
    EXPECT_EQ(hiptensor::alignStridesToModes({'c', 'a', 'b'}, {'a', 'b', 'c'}, strides),
              (std::vector<std::size_t>{12, 1, 3}));

    // A reference mode the tensor doesn't carry gets stride 0, broadcasting it along that mode.
    EXPECT_EQ(hiptensor::alignStridesToModes({'a', 'b', 'd'}, {'a', 'b', 'c'}, strides),
              (std::vector<std::size_t>{1, 3, 0}));

    // A tensor of lower rank than the reference is broadcast along every mode it lacks.
    EXPECT_EQ(hiptensor::alignStridesToModes<std::size_t>({'a', 'b', 'c'}, {'c'}, {1}),
              (std::vector<std::size_t>{0, 0, 1}));

    // Mode and stride counts must agree.
    EXPECT_TRUE(hiptensor::alignStridesToModes({'a', 'b'}, {'a', 'b'}, strides).empty());
}

// Modes that are printable characters show the character and the value; others, such as the
// small numbers bench configs use, show the value alone.
TEST(modeNameTest, UtilTest)
{
    EXPECT_EQ(hiptensor::modeName('m'), "'m' (109)");
    EXPECT_EQ(hiptensor::modeName('0'), "'0' (48)");
    EXPECT_EQ(hiptensor::modeName(0), "0");
    EXPECT_EQ(hiptensor::modeName(4), "4");
    EXPECT_EQ(hiptensor::modeName(' '), "32");
    EXPECT_EQ(hiptensor::modeName(127), "127");
    EXPECT_EQ(hiptensor::modeName(-1), "-1");
    EXPECT_EQ(hiptensor::modeName(1000), "1000");
}

TEST(CheckApiParamsTest, UtilTest)
{
    using hiptensor::Logger;
    auto&             logger      = Logger::instance();
    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, nullptr);
    EXPECT_EQ(checkResult, HIPTENSOR_STATUS_NOT_INITIALIZED);
}

TEST(hiptensorGetVersionTest, UtilTest)
{
    EXPECT_EQ(hiptensorGetVersion(), 2007000);
}

TEST(logLevelToStringTest, UtilTest)
{
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_OFF).c_str(),
                 "HIPTENSOR_LOG_LEVEL_OFF");
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_ERROR).c_str(),
                 "HIPTENSOR_LOG_LEVEL_ERROR");
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_PERF_TRACE).c_str(),
                 "HIPTENSOR_LOG_LEVEL_PERF_TRACE");
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_PERF_HINT).c_str(),
                 "HIPTENSOR_LOG_LEVEL_PERF_HINT");
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_HEURISTICS_TRACE).c_str(),
                 "HIPTENSOR_LOG_LEVEL_HEURISTICS_TRACE");
    EXPECT_STREQ(hiptensor::logLevelToString(HIPTENSOR_LOG_LEVEL_API_TRACE).c_str(),
                 "HIPTENSOR_LOG_LEVEL_API_TRACE");
}

TEST(opTypeToStringTest, UtilTest)
{
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_IDENTITY).c_str(), "HIPTENSOR_OP_IDENTITY");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_SQRT).c_str(), "HIPTENSOR_OP_SQRT");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_RELU).c_str(), "HIPTENSOR_OP_RELU");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_CONJ).c_str(), "HIPTENSOR_OP_CONJ");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_RCP).c_str(), "HIPTENSOR_OP_RCP");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_SIGMOID).c_str(), "HIPTENSOR_OP_SIGMOID");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_TANH).c_str(), "HIPTENSOR_OP_TANH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_EXP).c_str(), "HIPTENSOR_OP_EXP");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_LOG).c_str(), "HIPTENSOR_OP_LOG");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ABS).c_str(), "HIPTENSOR_OP_ABS");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_NEG).c_str(), "HIPTENSOR_OP_NEG");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_SIN).c_str(), "HIPTENSOR_OP_SIN");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_COS).c_str(), "HIPTENSOR_OP_COS");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_TAN).c_str(), "HIPTENSOR_OP_TAN");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_SINH).c_str(), "HIPTENSOR_OP_SINH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_COSH).c_str(), "HIPTENSOR_OP_COSH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ASIN).c_str(), "HIPTENSOR_OP_ASIN");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ACOS).c_str(), "HIPTENSOR_OP_ACOS");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ATAN).c_str(), "HIPTENSOR_OP_ATAN");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ASINH).c_str(), "HIPTENSOR_OP_ASINH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ACOSH).c_str(), "HIPTENSOR_OP_ACOSH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ATANH).c_str(), "HIPTENSOR_OP_ATANH");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_CEIL).c_str(), "HIPTENSOR_OP_CEIL");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_FLOOR).c_str(), "HIPTENSOR_OP_FLOOR");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_ADD).c_str(), "HIPTENSOR_OP_ADD");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_MUL).c_str(), "HIPTENSOR_OP_MUL");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_MAX).c_str(), "HIPTENSOR_OP_MAX");
    EXPECT_STREQ(hiptensor::opTypeToString(HIPTENSOR_OP_MIN).c_str(), "HIPTENSOR_OP_MIN");
}

TEST(convertToHipTensorDataTypeTypeToStringTest, UtilTest)
{
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_16BF), HIPTENSOR_R_16BF);
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_16F), HIPTENSOR_R_16F);
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_32F), HIPTENSOR_R_32F);
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_64F), HIPTENSOR_R_64F);
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_C32F), HIPTENSOR_C_32F);
    EXPECT_EQ(hiptensor::convertToHipTensorDataType(HIPTENSOR_COMPUTE_DESC_C64F), HIPTENSOR_C_64F);
}

TEST(readValComputeDescTest, UtilTest)
{
    hip_bfloat16 bf16Val(2.5f);
    _Float16     f16Val = 2.5;
    float        f32Val = 2.5f;
    double       f64Val = 2.5;
    EXPECT_EQ(hiptensor::readVal<float>(&bf16Val, HIPTENSOR_COMPUTE_DESC_16BF), 2.5f);
    EXPECT_EQ(hiptensor::readVal<double>(&bf16Val, HIPTENSOR_COMPUTE_DESC_16BF), 2.5);
    EXPECT_EQ(hiptensor::readVal<double>(&f16Val, HIPTENSOR_COMPUTE_DESC_16F), 2.5);
    EXPECT_EQ(hiptensor::readVal<double>(&f32Val, HIPTENSOR_COMPUTE_DESC_32F), 2.5);
    EXPECT_EQ(hiptensor::readVal<double>(&f64Val, HIPTENSOR_COMPUTE_DESC_64F), 2.5);
}

// Host scalars come from user pointers with no alignment guarantee: a complex double passed as
// double[2] is only 8-byte aligned. readVal and writeVal must work at any byte offset.
TEST(readWriteValUnalignedTest, UtilTest)
{
    alignas(16) unsigned char buffer[64] = {};
    for(size_t offset = 0; offset < 16; offset++)
    {
        unsigned char* p = buffer + offset;

        hipDoubleComplex const z = make_hipDoubleComplex(1.25, -2.5);
        std::memcpy(p, &z, sizeof(z));
        auto zr = hiptensor::readVal<hiptensor::ScalarData>(p, HIPTENSOR_COMPUTE_DESC_C64F);
        EXPECT_EQ(hipCreal(zr.mComplex), 1.25) << "offset " << offset;
        EXPECT_EQ(hipCimag(zr.mComplex), -2.5) << "offset " << offset;

        hipFloatComplex const c = make_hipFloatComplex(0.5f, 3.0f);
        std::memcpy(p, &c, sizeof(c));
        auto cr = hiptensor::readVal<hiptensor::ScalarData>(p, HIPTENSOR_COMPUTE_DESC_C32F);
        EXPECT_EQ(hipCreal(cr.mComplex), 0.5) << "offset " << offset;
        EXPECT_EQ(hipCimag(cr.mComplex), 3.0) << "offset " << offset;

        double const d = -7.75;
        std::memcpy(p, &d, sizeof(d));
        EXPECT_EQ(hiptensor::readVal<double>(p, HIPTENSOR_COMPUTE_DESC_64F), -7.75)
            << "offset " << offset;
        EXPECT_EQ(hiptensor::readVal<double>(p, HIPTENSOR_R_64F), -7.75) << "offset " << offset;
        EXPECT_EQ(hiptensor::readVal<hiptensor::ScalarData>(p, HIPTENSOR_COMPUTE_DESC_64F).mReal,
                  -7.75)
            << "offset " << offset;

        float const f = 6.5f;
        std::memcpy(p, &f, sizeof(f));
        EXPECT_EQ(hiptensor::readVal<float>(p, HIPTENSOR_COMPUTE_DESC_32F), 6.5f)
            << "offset " << offset;

        // writeVal stores exactly the bytes of the scalar at the given address.
        hiptensor::writeVal(p,
                            HIPTENSOR_COMPUTE_DESC_C64F,
                            hiptensor::ScalarData(HIPTENSOR_COMPUTE_DESC_C64F, 4.5, -1.5));
        hipDoubleComplex zw;
        std::memcpy(&zw, p, sizeof(zw));
        EXPECT_EQ(hipCreal(zw), 4.5) << "offset " << offset;
        EXPECT_EQ(hipCimag(zw), -1.5) << "offset " << offset;

        hiptensor::writeVal(p,
                            HIPTENSOR_COMPUTE_DESC_C32F,
                            hiptensor::ScalarData(HIPTENSOR_COMPUTE_DESC_C32F, 2.0, 0.25));
        hipFloatComplex cw;
        std::memcpy(&cw, p, sizeof(cw));
        EXPECT_EQ(hipCrealf(cw), 2.0f) << "offset " << offset;
        EXPECT_EQ(hipCimagf(cw), 0.25f) << "offset " << offset;

        hiptensor::writeVal(
            p, HIPTENSOR_COMPUTE_DESC_64F, hiptensor::ScalarData(HIPTENSOR_COMPUTE_DESC_64F, 9.5));
        double dw;
        std::memcpy(&dw, p, sizeof(dw));
        EXPECT_EQ(dw, 9.5) << "offset " << offset;
    }
}

TEST(algoTypeToStringTest, UtilTest)
{
    EXPECT_STREQ(hiptensor::algoTypeToString(HIPTENSOR_ALGO_ACTOR_CRITIC).c_str(),
                 "HIPTENSOR_ALGO_ACTOR_CRITIC");
    EXPECT_STREQ(hiptensor::algoTypeToString(HIPTENSOR_ALGO_DEFAULT).c_str(),
                 "HIPTENSOR_ALGO_DEFAULT");
    EXPECT_STREQ(hiptensor::algoTypeToString(HIPTENSOR_ALGO_DEFAULT_PATIENT).c_str(),
                 "HIPTENSOR_ALGO_DEFAULT_PATIENT");
}

TEST(workSizePrefToStringTest, UtilTest)
{
    EXPECT_STREQ(hiptensor::workSizePrefToString(HIPTENSOR_WORKSPACE_MIN).c_str(),
                 "HIPTENSOR_WORKSPACE_MIN");
    EXPECT_STREQ(hiptensor::workSizePrefToString(HIPTENSOR_WORKSPACE_DEFAULT).c_str(),
                 "HIPTENSOR_WORKSPACE_DEFAULT");
    EXPECT_STREQ(hiptensor::workSizePrefToString(HIPTENSOR_WORKSPACE_MAX).c_str(),
                 "HIPTENSOR_WORKSPACE_MAX");
}
