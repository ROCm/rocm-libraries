// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>

#include "ReferenceDataTypeTestUtils.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils::reference_types;
using hipdnn_test_sdk::utilities::createValidBlockScaleDequantizeGraph;
using hipdnn_test_sdk::utilities::createValidBlockScaleQuantizeGraph;
using hipdnn_test_sdk::utilities::reference_rules::acceptsBlockScaleDequantize;
using hipdnn_test_sdk::utilities::reference_rules::acceptsBlockScaleQuantize;

namespace
{

// Quantize graph tensors: x = 1, y = 2, scale = 3. Dequantize graph tensors: x = 1, scale = 2,
// y = 3.
constexpr int64_t QUANTIZE_Y_UID = 2;
constexpr int64_t QUANTIZE_SCALE_UID = 3;
constexpr int64_t DEQUANTIZE_SCALE_UID = 2;
constexpr int64_t DEQUANTIZE_Y_UID = 3;

// A sample of the storage, scale and compute types a graph can name that a reference could
// plausibly be asked about: the float types, an integer type, the fp8 types (OCP and FNUZ), fp4,
// an fp6 type, the MX scale type, BOOLEAN and UNSET. The rule test covers every enumerator.
const std::vector<DataType>& probedTypes()
{
    static const std::vector<DataType> s_types = {DataType::UNSET,
                                                  DataType::FLOAT,
                                                  DataType::HALF,
                                                  DataType::BFLOAT16,
                                                  DataType::DOUBLE,
                                                  DataType::INT8,
                                                  DataType::FP8_E4M3,
                                                  DataType::FP8_E5M2_FNUZ,
                                                  DataType::FP4_E2M1,
                                                  DataType::FP6_E3M2,
                                                  DataType::FP8_E8M0,
                                                  DataType::BOOLEAN};
    return s_types;
}

// Graphs with the default shapes of the test-sdk factories, which both executors accept whatever
// the data types, so only the data types decide. A combination is (x, y, scale, compute).
flatbuffers::FlatBufferBuilder
    quantizeGraph(DataType xType, DataType yType, DataType scaleType, DataType computeType)
{
    return createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                              {65536, 1024, 32, 1},
                                              {2, 2, 32, 32},
                                              {2048, 1024, 32, 1},
                                              32,
                                              xType,
                                              yType,
                                              scaleType,
                                              computeType);
}

// A combination is (x, scale, y, compute).
flatbuffers::FlatBufferBuilder dequantizeGraph(DataType xType,
                                               DataType scaleType,
                                               DataType yType,
                                               DataType computeType,
                                               bool isNegativeScale = false)
{
    return createValidBlockScaleDequantizeGraph({65536, 2048, 64, 1},
                                                {2, 32, 32, 64},
                                                xType,
                                                computeType,
                                                isNegativeScale,
                                                scaleType,
                                                yType);
}

} // namespace

// Both executors accept a block-scale quantize graph exactly when the shared rule accepts its
// data types, so neither can drift from the other or from the rule.
TEST(TestGpuBlockScaleDataTypeParity, QuantizeBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {probedTypes(), probedTypes(), probedTypes(), probedTypes()},
        [](const TypeCombo& combo) {
            return quantizeGraph(combo[0], combo[1], combo[2], combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsBlockScaleQuantize({combo[0], combo[1], combo[2], combo[3]});
        });

    // The probe reaches the accepted set, not only declines: x in three float types; (y, scale)
    // in nine pairs (FLOAT, HALF and BFLOAT16 with a FLOAT scale; two fp8 types with a FLOAT or
    // E8M0 scale; fp4 and fp6 with an E8M0 scale); FLOAT compute.
    EXPECT_EQ(accepted, 3U * 9U);
}

// As above for block-scale dequantize.
TEST(TestGpuBlockScaleDataTypeParity, DequantizeBothExecutorsFollowRule)
{
    const auto accepted = expectExecutorsFollowRule(
        {probedTypes(), probedTypes(), probedTypes(), probedTypes()},
        [](const TypeCombo& combo) {
            return dequantizeGraph(combo[0], combo[1], combo[2], combo[3]);
        },
        [](const TypeCombo& combo) {
            return acceptsBlockScaleDequantize({combo[0], combo[1], combo[2], combo[3]});
        });

    // (x, scale) in nine pairs as above; y in three float types; FLOAT compute.
    EXPECT_EQ(accepted, 9U * 3U);
}

// ---------------------------------------------------------------------------------------------
// CPU and GPU executors on the same random inputs
// ---------------------------------------------------------------------------------------------

namespace
{

struct QuantizeAgreementCase
{
    /// The instance name: letters and digits only.
    const char* name;
    DataType x;
    DataType y;
    DataType scale;
};

std::ostream& operator<<(std::ostream& os, const QuantizeAgreementCase& testCase)
{
    return os << "(x=" << testCase.x << ", y=" << testCase.y << ", scale=" << testCase.scale << ")";
}

struct DequantizeAgreementCase
{
    /// The instance name: letters and digits only.
    const char* name;
    DataType x;
    DataType scale;
    DataType y;
    bool isNegativeScale;
};

std::ostream& operator<<(std::ostream& os, const DequantizeAgreementCase& testCase)
{
    return os << "(x=" << testCase.x << ", scale=" << testCase.scale << ", y=" << testCase.y
              << ", negative=" << testCase.isNegativeScale << ")";
}

std::string quantizeCaseName(const ::testing::TestParamInfo<QuantizeAgreementCase>& info)
{
    return info.param.name;
}

std::string dequantizeCaseName(const ::testing::TestParamInfo<DequantizeAgreementCase>& info)
{
    return info.param.name;
}

} // namespace

class TestGpuBlockScaleQuantizeParityDevice : public ::testing::TestWithParam<QuantizeAgreementCase>
{
};

// One graph per case run on both executors; every distinct combination is one HipRTC compile.
// Both sides run the same float arithmetic and the same encoders, so y and the scale agree to
// the default tolerance.
TEST_P(TestGpuBlockScaleQuantizeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(::testing::PrintToString(testCase));

    const auto graph = quantizeGraph(testCase.x, testCase.y, testCase.scale, DataType::FLOAT);

    AgreementOptions options;
    options.low = -3.0;
    options.high = 3.0;
    expectExecutorsAgree(graph, {QUANTIZE_Y_UID, QUANTIZE_SCALE_UID}, options);
}

// The families the quantize rule opens, sampled: the float widths against each other, fp8 with
// both scale types (OCP and FNUZ), and fp4 and fp6 with the MX scale. Nine combinations. Standard
// keeps the six that cover every data type (FLOAT, HALF, BFLOAT16, each fp8, fp6 and fp4 type and
// the E8M0 scale); Comprehensive keeps the three that only pair the float widths.
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuBlockScaleQuantizeParityDevice,
    ::testing::Values(
        // fp8 with the MX scale and with a FLOAT scale.
        QuantizeAgreementCase{
            "FloatToFp8E4m3MxScale", DataType::FLOAT, DataType::FP8_E4M3, DataType::FP8_E8M0},
        QuantizeAgreementCase{
            "HalfToFp8E5m2FloatScale", DataType::HALF, DataType::FP8_E5M2, DataType::FLOAT},
        QuantizeAgreementCase{"FloatToFp8E5m2FnuzFloatScale",
                              DataType::FLOAT,
                              DataType::FP8_E5M2_FNUZ,
                              DataType::FLOAT},
        // fp4 and fp6 with the MX scale.
        QuantizeAgreementCase{
            "Bfloat16ToFp4E2m1MxScale", DataType::BFLOAT16, DataType::FP4_E2M1, DataType::FP8_E8M0},
        QuantizeAgreementCase{
            "FloatToFp6E2m3MxScale", DataType::FLOAT, DataType::FP6_E2M3, DataType::FP8_E8M0},
        QuantizeAgreementCase{
            "HalfToFp6E3m2MxScale", DataType::HALF, DataType::FP6_E3M2, DataType::FP8_E8M0}),
    quantizeCaseName);

INSTANTIATE_TEST_SUITE_P(
    Comprehensive,
    TestGpuBlockScaleQuantizeParityDevice,
    ::testing::Values(
        // Float widths, FLOAT scale: no HIP low-precision header is compiled in.
        QuantizeAgreementCase{"FloatToFloat", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT},
        QuantizeAgreementCase{
            "HalfToBfloat16", DataType::HALF, DataType::BFLOAT16, DataType::FLOAT},
        QuantizeAgreementCase{
            "Bfloat16ToHalf", DataType::BFLOAT16, DataType::HALF, DataType::FLOAT}),
    quantizeCaseName);

class TestGpuBlockScaleDequantizeParityDevice
    : public ::testing::TestWithParam<DequantizeAgreementCase>
{
};

// As above for dequantize. Scales are drawn from [0.25, 4), so an E8M0 scale holds the powers of
// two from 0.25 to 4 and a negative scale (Y = X * 2^-scale) stays in range.
TEST_P(TestGpuBlockScaleDequantizeParityDevice, ExecutorsAgree)
{
    const auto& testCase = GetParam();
    SCOPED_TRACE(::testing::PrintToString(testCase));

    const auto graph = dequantizeGraph(
        testCase.x, testCase.scale, testCase.y, DataType::FLOAT, testCase.isNegativeScale);

    AgreementOptions options;
    options.low = -1.0;
    options.high = 1.0;
    options.inputRanges[DEQUANTIZE_SCALE_UID] = {0.25, 4.0};
    expectExecutorsAgree(graph, {DEQUANTIZE_Y_UID}, options);
}

// Nine distinct combinations (the last repeats the first with a negative scale, which reuses its
// kernel build, not its arithmetic). Standard keeps the six that cover every data type (FLOAT,
// HALF, BFLOAT16, each fp8, fp6 and fp4 type and the E8M0 scale); Comprehensive keeps the three
// float-width pairings and the negative scale.
INSTANTIATE_TEST_SUITE_P(
    Standard,
    TestGpuBlockScaleDequantizeParityDevice,
    ::testing::Values(
        // fp8 with the MX scale and with a FLOAT scale (OCP and FNUZ).
        DequantizeAgreementCase{"Fp8E4m3MxScaleToFloat",
                                DataType::FP8_E4M3,
                                DataType::FP8_E8M0,
                                DataType::FLOAT,
                                false},
        DequantizeAgreementCase{
            "Fp8E5m2FloatScaleToHalf", DataType::FP8_E5M2, DataType::FLOAT, DataType::HALF, false},
        DequantizeAgreementCase{"Fp8E4m3FnuzFloatScaleToFloat",
                                DataType::FP8_E4M3_FNUZ,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                false},
        // fp4 and fp6 with the MX scale.
        DequantizeAgreementCase{"Fp4E2m1MxScaleToBfloat16",
                                DataType::FP4_E2M1,
                                DataType::FP8_E8M0,
                                DataType::BFLOAT16,
                                false},
        DequantizeAgreementCase{"Fp6E2m3MxScaleToFloat",
                                DataType::FP6_E2M3,
                                DataType::FP8_E8M0,
                                DataType::FLOAT,
                                false},
        DequantizeAgreementCase{
            "Fp6E3m2MxScaleToHalf", DataType::FP6_E3M2, DataType::FP8_E8M0, DataType::HALF, false}),
    dequantizeCaseName);

INSTANTIATE_TEST_SUITE_P(
    Comprehensive,
    TestGpuBlockScaleDequantizeParityDevice,
    ::testing::Values(
        // Float widths in and out, FLOAT scale.
        DequantizeAgreementCase{
            "FloatToFloat", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, false},
        DequantizeAgreementCase{
            "HalfToBfloat16", DataType::HALF, DataType::FLOAT, DataType::BFLOAT16, false},
        DequantizeAgreementCase{
            "Bfloat16ToHalf", DataType::BFLOAT16, DataType::FLOAT, DataType::HALF, false},
        // A negative scale: Y = X * 2^-scale.
        DequantizeAgreementCase{
            "FloatToFloatNegativeScale", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, true}),
    dequantizeCaseName);
