// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "Helpers.hpp"

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp4Tensor.hpp>
#include <hipdnn_data_sdk/utilities/PackedFp6Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/ComparisonReport.hpp>
#include <optional>
#include <regex>
#include <sstream>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using DT = hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_data_sdk::helpers::createRaggedSdpaTensor;

// =================================================================================================
// formatComparisonHeader
// =================================================================================================

TEST(TestFormatComparisonHeader, ContainsAllFields)
{
    const ComparisonContext ctx{"Bundle: /path/to/bundle",
                                "output_tensor (UID 42, output)",
                                "FLOAT",
                                1e-5f,
                                1e-4f,
                                std::nullopt};

    const Tensor<float> tensor({2, 3, 4});
    const std::string header = formatComparisonHeader(ctx, tensor);

    EXPECT_NE(header.find("Comparison FAILED"), std::string::npos);
    EXPECT_NE(header.find("Bundle: /path/to/bundle"), std::string::npos);
    EXPECT_NE(header.find("output_tensor (UID 42, output)"), std::string::npos);
    EXPECT_NE(header.find("FLOAT"), std::string::npos);
    EXPECT_NE(header.find("atol="), std::string::npos);
    EXPECT_NE(header.find("rtol="), std::string::npos);
}

TEST(TestFormatComparisonHeader, IncludesShape)
{
    const ComparisonContext ctx{"Test: MyTest.Case", "x", "HALF", 0.0f, 0.0f, std::nullopt};

    const Tensor<float> tensor({8, 16});
    const std::string header = formatComparisonHeader(ctx, tensor);

    EXPECT_NE(header.find("Shape:"), std::string::npos);
    EXPECT_NE(header.find("8, 16"), std::string::npos);
}

// A check that atol/rtol do not describe says so, instead of printing two numbers that
// had nothing to do with the verdict. The header owns the wording: callers hand over the
// threshold, never a rendered sentence.
TEST(TestFormatComparisonHeader, RmsThresholdReplacesAtolRtol)
{
    const ComparisonContext ctx{"Test: MyTest.Case", "dscale", "FLOAT", 1e-5f, 1e-4f, 1e-4f};

    const Tensor<float> tensor({8, 16});
    const std::string header = formatComparisonHeader(ctx, tensor);

    EXPECT_NE(header.find("relative RMS <= 0.0001"), std::string::npos);
    EXPECT_EQ(header.find("atol="), std::string::npos);
    EXPECT_EQ(header.find("rtol="), std::string::npos);
    // The element counts printed below an aggregate verdict are elements that differ at
    // all, not elements that failed. Saying so is the header's job, not the caller's.
    EXPECT_NE(header.find("aggregate check"), std::string::npos);
    EXPECT_NE(header.find("not elements that failed"), std::string::npos);
}

// The threshold is optional, and absent means an ordinary per-element verdict.
TEST(TestFormatComparisonHeader, NoRmsThresholdPrintsAtolRtol)
{
    const ComparisonContext ctx{"Test: MyTest.Case", "dx", "FLOAT", 1e-5f, 1e-4f, std::nullopt};

    const Tensor<float> tensor({8, 16});
    const std::string header = formatComparisonHeader(ctx, tensor);

    EXPECT_NE(header.find("atol=1e-05"), std::string::npos);
    EXPECT_NE(header.find("rtol=0.0001"), std::string::npos);
    EXPECT_EQ(header.find("relative RMS"), std::string::npos);
}

// =================================================================================================
// appendComparisonDiffByDataType — typed dispatch
// =================================================================================================

namespace
{

template <typename T>
struct DataTypeTraits;

template <>
struct DataTypeTraits<float>
{
    static constexpr DT DATA_TYPE = DT::FLOAT;
};

template <>
struct DataTypeTraits<double>
{
    static constexpr DT DATA_TYPE = DT::DOUBLE;
};

template <>
struct DataTypeTraits<hipdnn_data_sdk::types::half>
{
    static constexpr DT DATA_TYPE = DT::HALF;
};

template <>
struct DataTypeTraits<hipdnn_data_sdk::types::bfloat16>
{
    static constexpr DT DATA_TYPE = DT::BFLOAT16;
};

} // namespace

using SupportedDataTypes = ::testing::
    Types<float, double, hipdnn_data_sdk::types::half, hipdnn_data_sdk::types::bfloat16>;

template <typename T>
class ComparisonDiffByDataTypeDispatch : public ::testing::Test
{
};

TYPED_TEST_SUITE(ComparisonDiffByDataTypeDispatch, SupportedDataTypes, );

TYPED_TEST(ComparisonDiffByDataTypeDispatch, MismatchProducesSummary)
{
    using T = TypeParam;
    constexpr auto DATA_TYPE = DataTypeTraits<T>::DATA_TYPE;

    Tensor<T> ref({4});
    Tensor<T> actual({4});

    for(int64_t i = 0; i < 4; ++i)
    {
        ref.setHostValue(static_cast<T>(0.0f), std::vector<int64_t>{i});
        actual.setHostValue(static_cast<T>(0.0f), std::vector<int64_t>{i});
    }
    ref.setHostValue(static_cast<T>(1.0f), std::vector<int64_t>{2});
    actual.setHostValue(static_cast<T>(2.0f), std::vector<int64_t>{2});

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DATA_TYPE, "y", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements:"), std::string::npos);
    EXPECT_NE(output.find("Mismatched:"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TYPED_TEST(ComparisonDiffByDataTypeDispatch, MatchingTensorsShowZeroMismatches)
{
    using T = TypeParam;
    constexpr auto DATA_TYPE = DataTypeTraits<T>::DATA_TYPE;

    Tensor<T> ref({3});
    Tensor<T> actual({3});

    for(int64_t i = 0; i < 3; ++i)
    {
        ref.setHostValue(static_cast<T>(static_cast<float>(i)), std::vector<int64_t>{i});
        actual.setHostValue(static_cast<T>(static_cast<float>(i)), std::vector<int64_t>{i});
    }

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DATA_TYPE, "clean", ref, actual, 1e-5f, 1e-5f);
    const std::string output = oss.str();

    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+0\b)")));
    EXPECT_EQ(output.find("Worst mismatches:"), std::string::npos);
}

// =================================================================================================
// appendComparisonDiffByDataType — unsupported type
// =================================================================================================

TEST(TestComparisonDiffByDataTypeDispatch, UnsupportedTypeShowsMessage)
{
    Tensor<float> ref({2});
    Tensor<float> actual({2});

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::INT4, "w", ref, actual, 0.0f, 0.0f);

    EXPECT_NE(oss.str().find("no element-wise diff available for data type: INT4"),
              std::string::npos);
}

TEST(TestComparisonDiffByDataTypeDispatch, SignedByteMismatchProducesSummary)
{
    Tensor<int8_t> ref({4});
    Tensor<int8_t> actual({4});
    ref.fillTensorWithValue(1);
    actual.fillTensorWithValue(1);
    actual.setHostValue(4, 2);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::INT8, "q", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, WideSignedIntegerMismatchProducesSummary)
{
    Tensor<int64_t> ref({4});
    Tensor<int64_t> actual({4});
    ref.fillTensorWithValue(10);
    actual.fillTensorWithValue(10);
    actual.setHostValue(25, 3);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::INT64, "idx", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, LogicalFlagMismatchProducesSummary)
{
    Tensor<bool> ref({4});
    Tensor<bool> actual({4});
    ref.fillTensorWithValue(false);
    actual.fillTensorWithValue(false);
    actual.setHostValue(true, 1);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::BOOLEAN, "mask", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, EightBitFloatMismatchProducesSummary)
{
    using hipdnn_data_sdk::types::fp8_e4m3;
    Tensor<fp8_e4m3> ref({4});
    Tensor<fp8_e4m3> actual({4});
    ref.fillTensorWithValue(1.0f);
    actual.fillTensorWithValue(1.0f);
    actual.setHostValue(fp8_e4m3(2.0f), 0);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::FP8_E4M3, "fp8", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, ScaleFactorMismatchProducesSummary)
{
    using hipdnn_data_sdk::types::fp8_e8m0;
    Tensor<fp8_e8m0> ref({4});
    Tensor<fp8_e8m0> actual({4});
    ref.fillTensorWithValue(1.0f);
    actual.fillTensorWithValue(1.0f);
    actual.setHostValue(fp8_e8m0(2.0f), 2);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::FP8_E8M0, "scale", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, PackedFourBitMismatchProducesSummary)
{
    using hipdnn_data_sdk::types::fp4_e2m1;
    PackedFp4Tensor ref({4}, {1});
    Tensor<fp4_e2m1> actual({4});
    ref.fillTensorWithValue(1.0f);
    actual.fillTensorWithValue(1.0f);
    actual.setHostValue(fp4_e2m1(3.0f), 2);

    std::ostringstream oss;
    appendComparisonDiffByDataType(oss, DT::FP4_E2M1, "p4", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
}

TEST(TestComparisonDiffByDataTypeDispatch, PackedSixBitMismatchProducesSummary)
{
    using hipdnn_data_sdk::types::fp6_e2m3;
    using hipdnn_data_sdk::types::fp6_e3m2;
    {
        PackedFp6Tensor<fp6_e2m3> ref({4}, {1});
        Tensor<fp6_e2m3> actual({4});
        ref.fillTensorWithValue(1.0f);
        actual.fillTensorWithValue(1.0f);
        actual.setHostValue(fp6_e2m3(2.5f), 1);

        std::ostringstream oss;
        appendComparisonDiffByDataType(oss, DT::FP6_E2M3, "p6_e2m3", ref, actual, 0.0f, 0.0f);
        const std::string output = oss.str();

        EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
        EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
    }
    {
        PackedFp6Tensor<fp6_e3m2> ref({4}, {1});
        Tensor<fp6_e3m2> actual({4});
        ref.fillTensorWithValue(1.0f);
        actual.fillTensorWithValue(1.0f);
        actual.setHostValue(fp6_e3m2(4.0f), 3);

        std::ostringstream oss;
        appendComparisonDiffByDataType(oss, DT::FP6_E3M2, "p6_e3m2", ref, actual, 0.0f, 0.0f);
        const std::string output = oss.str();

        EXPECT_NE(output.find("Total elements: 4"), std::string::npos);
        EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
    }
}

// =================================================================================================
// appendComparisonDiff (direct template call)
// =================================================================================================

TEST(TestAppendComparisonDiff, ProducesDiffOutput)
{
    Tensor<float> ref({2, 2});
    Tensor<float> actual({2, 2});

    iterateAlongDimensions(ref.dims(), [&](const std::vector<int64_t>& idx) {
        ref.setHostValue(1.0f, idx);
        actual.setHostValue(1.0f, idx);
    });
    actual.setHostValue(5.0f, std::vector<int64_t>{0, 1});

    std::ostringstream oss;
    appendComparisonDiff<float>(oss, "t", ref, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_TRUE(std::regex_search(output, std::regex(R"(Mismatched:\s+1\b)")));
    EXPECT_NE(output.find("Worst mismatches:"), std::string::npos);
}

TEST(TestAppendComparisonDiff, RaggedLayoutMismatchIsReported)
{
    auto expected = createRaggedSdpaTensor<float>(1.0f);
    auto actual = createRaggedSdpaTensor<float>(1.0f, {0, 3, 5});

    std::ostringstream oss;
    appendComparisonDiff<float>(oss, "o", expected, actual, 0.0f, 0.0f);
    const std::string output = oss.str();

    EXPECT_NE(output.find("ragged layout mismatch"), std::string::npos) << output;
    EXPECT_EQ(output.find("Total elements:"), std::string::npos) << output;
}
