// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <limits>
#include <string>

using namespace hipdnn_data_sdk::utilities;

struct ExtractStrideOrderTestCase
{
    std::vector<int64_t> strides;
    std::vector<int64_t> order;
    bool log;
    std::vector<int64_t> dim;
};

// Outside anonymous namespace so ADL finds it for gtest printing
// NOLINTNEXTLINE(misc-use-internal-linkage)
std::ostream& operator<<(std::ostream& os, const ExtractStrideOrderTestCase& tc)
{
    os << "ExtractStrideOrderTestCase(";
    os << " strides: ";
    os << vecToString(tc.strides);
    os << " order: ";
    os << vecToString(tc.order);
    os << " log: " << tc.log;
    os << " )";
    return os;
}

using TestShapeUtilsExtractStrideOrder = ::testing::TestWithParam<ExtractStrideOrderTestCase>;

TEST(TestShapeUtils, GenerateStridesNhwcValid)
{
    const std::vector<int64_t> dim = {1, 2, 3, 4};
    const std::vector<int64_t> strideOrder = {3, 0, 2, 1};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{24, 1, 8, 2}));
}

TEST(TestShapeUtils, GenerateStridesNdhwcValid)
{
    const std::vector<int64_t> dim = {1, 2, 3, 4, 5};
    const std::vector<int64_t> strideOrder = {4, 0, 3, 2, 1};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{120, 1, 40, 10, 2}));
}

TEST(TestShapeUtils, GenerateStridesNchwValid)
{
    const std::vector<int64_t> dim = {1, 2, 3, 4};
    const std::vector<int64_t> strideOrder = {3, 2, 1, 0};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{24, 12, 4, 1}));
}

TEST(TestShapeUtils, GenerateStridesNcdhwValid)
{
    const std::vector<int64_t> dim = {1, 2, 3, 4, 5};
    const std::vector<int64_t> strideOrder = {4, 3, 2, 1, 0};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{120, 60, 20, 5, 1}));
}

TEST(TestShapeUtils, GenerateStridesBhsdValid)
{
    const std::vector<int64_t> dim = {2, 4, 128, 64};
    const auto strides = generateStrides(dim, TensorLayout::BHSD.strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{32768, 8192, 64, 1}));

    const auto nchwStrides = generateStrides(dim, TensorLayout::NCHW.strideOrder);
    EXPECT_EQ(strides, nchwStrides);
}

TEST(TestShapeUtils, GenerateStridesBshdValid)
{
    const std::vector<int64_t> dim = {2, 4, 128, 64};
    const auto strides = generateStrides(dim, TensorLayout::BSHD.strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{32768, 64, 256, 1}));

    const auto nhwcStrides = generateStrides(dim, TensorLayout::NHWC.strideOrder);
    EXPECT_NE(strides, nhwcStrides);
}

TEST(TestShapeUtils, GenerateStridesSingleDimension)
{
    const std::vector<int64_t> dim = {5};
    const std::vector<int64_t> strideOrder = {0};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{1}));
}

TEST(TestShapeUtils, StrideOrderNhwcFiveDimensions)
{
    const size_t numDims = 5;
    const auto strideOrder = strideOrderNhwc(numDims);

    EXPECT_EQ(strideOrder, (std::vector<int64_t>{4, 0, 3, 2, 1}));
}

TEST(TestShapeUtils, StrideOrderNhwcFourDimensions)
{
    const size_t numDims = 4;
    const auto strideOrder = strideOrderNhwc(numDims);

    EXPECT_EQ(strideOrder, (std::vector<int64_t>{3, 0, 2, 1}));
}

TEST(TestShapeUtils, StrideOrderNhwcThreeDimensions)
{
    const size_t numDims = 3;
    const auto strideOrder = strideOrderNhwc(numDims);

    EXPECT_EQ(strideOrder, (std::vector<int64_t>{2, 0, 1}));
}

TEST(TestShapeUtils, StrideOrderNhwcWithTwoDimensions)
{
    const size_t numDims = 2;
    const auto strideOrder = strideOrderNhwc(numDims);

    EXPECT_EQ(strideOrder, (std::vector<int64_t>{1, 0}));
}

TEST(TestShapeUtils, StrideOrderNhwcWithSingleDimension)
{
    const size_t numDims = 1;
    const auto strideOrder = strideOrderNhwc(numDims);

    EXPECT_EQ(strideOrder, (std::vector<int64_t>{0}));
}

TEST(TestShapeUtils, GenerateStridesEmptyDimensions)
{
    const std::vector<int64_t> dim = {};
    const std::vector<int64_t> strideOrder = {};
    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{}));
}

TEST(TestShapeUtils, BroadcastCompatibleExactMatch)
{
    const std::vector<int64_t> inputDims = {2, 3, 4};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleInputNon1OutputIs1Invalid)
{
    const std::vector<int64_t> inputDims = {2, 3, 4};
    const std::vector<int64_t> outputDims = {2, 1, 4};

    EXPECT_FALSE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleInputIs1OutputNon1Valid)
{
    const std::vector<int64_t> inputDims = {2, 1, 4};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleFewerInputDims)
{
    const std::vector<int64_t> inputDims = {3, 4};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleMoreInputDimsInvalid)
{
    const std::vector<int64_t> inputDims = {2, 3, 4, 5};
    const std::vector<int64_t> outputDims = {3, 4, 5};

    EXPECT_FALSE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleMismatchedDimsInvalid)
{
    const std::vector<int64_t> inputDims = {2, 3, 4};
    const std::vector<int64_t> outputDims = {2, 5, 4};

    EXPECT_FALSE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleEmptyInputValid)
{
    const std::vector<int64_t> inputDims = {};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleEmptyOutputWithNonEmptyInputInvalid)
{
    const std::vector<int64_t> inputDims = {2, 3};
    const std::vector<int64_t> outputDims = {};

    EXPECT_FALSE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleBothEmpty)
{
    const std::vector<int64_t> inputDims = {};
    const std::vector<int64_t> outputDims = {};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleScalarToTensor)
{
    const std::vector<int64_t> inputDims = {1};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleVectorToMatrix)
{
    const std::vector<int64_t> inputDims = {4};
    const std::vector<int64_t> outputDims = {3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleVectorMismatchInvalid)
{
    const std::vector<int64_t> inputDims = {5};
    const std::vector<int64_t> outputDims = {3, 4};

    EXPECT_FALSE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleComplexBroadcast)
{
    const std::vector<int64_t> inputDims = {1, 3, 1};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatiblePartialMatchWithOnes)
{
    const std::vector<int64_t> inputDims = {2, 1, 4};
    const std::vector<int64_t> outputDims = {2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleHigherDimensionalBroadcast)
{
    const std::vector<int64_t> inputDims = {1, 1, 3, 1, 5};
    const std::vector<int64_t> outputDims = {2, 4, 3, 6, 5};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleLeadingOnesImplicit)
{
    const std::vector<int64_t> inputDims = {3, 4};
    const std::vector<int64_t> outputDims = {1, 2, 3, 4};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleSingleDimToMultiDim)
{
    const std::vector<int64_t> inputDims = {5};
    const std::vector<int64_t> outputDims = {2, 3, 5};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleAllOnesInput)
{
    const std::vector<int64_t> inputDims = {1, 1, 1};
    const std::vector<int64_t> outputDims = {5, 7, 9};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, BroadcastCompatibleMixedOnesAndMatches)
{
    const std::vector<int64_t> inputDims = {2, 1, 4, 1};
    const std::vector<int64_t> outputDims = {2, 3, 4, 5};

    EXPECT_TRUE(areDimensionsBroadcastCompatible(inputDims, outputDims));
}

TEST(TestShapeUtils, GenerateStridesMoreDimsThanStridesThrows)
{
    const std::vector<int64_t> dim = {1, 2, 3, 4};
    const std::vector<int64_t> strideOrder = {2, 1, 0};

    EXPECT_THROW(generateStrides(dim, strideOrder), std::invalid_argument);
}

TEST(TestShapeUtils, GenerateStridesLessDimsThanStridesValid)
{
    const std::vector<int64_t> dim = {1, 2, 3};
    const std::vector<int64_t> strideOrder = {3, 2, 1, 0};

    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{6, 3, 1}));
}

TEST(TestShapeUtils, GenerateStridesFewerDimsNhwcOrdering)
{
    const std::vector<int64_t> dim = {2, 3, 4};
    const std::vector<int64_t> strideOrder = {2, 0, 1, 3};

    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{12, 1, 3}));
}

TEST(TestShapeUtils, GenerateStridesEmptyDimsWithNonEmptyStridesValid)
{
    const std::vector<int64_t> dim = {};
    const std::vector<int64_t> strideOrder = {3, 2, 1, 0};

    const auto strides = generateStrides(dim, strideOrder);

    EXPECT_EQ(strides, (std::vector<int64_t>{}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesEmpty)
{
    const std::vector<int64_t> dims = {};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides1D)
{
    const std::vector<int64_t> dims = {10};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides2D)
{
    const std::vector<int64_t> dims = {5, 8};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{8, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides3D)
{
    const std::vector<int64_t> dims = {4, 5, 6};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{30, 6, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides4D)
{
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{60, 20, 5, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides5D)
{
    const std::vector<int64_t> dims = {2, 3, 4, 5, 6};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{360, 120, 30, 6, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides6D)
{
    const std::vector<int64_t> dims = {1, 2, 3, 4, 5, 6};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{720, 360, 120, 30, 6, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStrides7D)
{
    const std::vector<int64_t> dims = {2, 2, 2, 2, 2, 2, 2};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{64, 32, 16, 8, 4, 2, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesWithOnes)
{
    const std::vector<int64_t> dims = {1, 1, 5, 1, 3};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{15, 15, 3, 3, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesLargeDims)
{
    const std::vector<int64_t> dims = {100, 200};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{200, 1}));
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesMatchesNchwFor4D)
{
    const std::vector<int64_t> dims = {2, 3, 4, 5};
    const auto packedStrides = generateStrides(dims);
    const auto nchwStrides = generateStrides(dims, {3, 2, 1, 0});

    EXPECT_EQ(packedStrides, nchwStrides);
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesMatchesNcdhwFor5D)
{
    const std::vector<int64_t> dims = {2, 3, 4, 5, 6};
    const auto packedStrides = generateStrides(dims);
    const auto ncdhwStrides = generateStrides(dims, {4, 3, 2, 1, 0});

    EXPECT_EQ(packedStrides, ncdhwStrides);
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesCalculation)
{
    std::vector<int64_t> dims = {3, 4, 5};
    auto strides = generateStrides(dims);

    EXPECT_EQ(strides[0], dims[1] * dims[2]);
    EXPECT_EQ(strides[1], dims[2]);
    EXPECT_EQ(strides[2], 1);
}

TEST(TestShapeUtils, GenerateDefaultPackedStridesAllOnes)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const auto strides = generateStrides(dims);

    EXPECT_EQ(strides, (std::vector<int64_t>{1, 1, 1, 1}));
}

TEST_P(TestShapeUtilsExtractStrideOrder, VerifyExtractedStrideOrder)
{
    auto& testCase = GetParam();

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    EXPECT_EQ(generateStrides(testCase.dim, testCase.order), testCase.strides);

    const std::vector<int64_t> deducedStrideOrder = extractStrideOrder(testCase.strides);
    EXPECT_EQ(deducedStrideOrder, testCase.order);

    if(testCase.log)
    {
        ASSERT_EQ(recorder.getRecordedLogCount(), 1) << "Expected 1 log, but captured:\n"
                                                     << recorder.getRecordedLogsAsString();

        const std::string expectedLogSuffix
            = "extractStrideOrder(): Stride lengths " + vecToString(testCase.strides)
              + " are not unique, the deduced stride order " + vecToString(deducedStrideOrder)
              + " may not be correct.";

        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, expectedLogSuffix))
            << "Expected log containing: \"" << expectedLogSuffix << "\"\n"
            << "But captured:\n"
            << recorder.getRecordedLogsAsString();
    }
    else
    {
        EXPECT_EQ(recorder.getRecordedLogCount(), 0) << "Expected no logs, but captured:\n"
                                                     << recorder.getRecordedLogsAsString();
    }
}

INSTANTIATE_TEST_SUITE_P(
    ,
    TestShapeUtilsExtractStrideOrder,
    ::testing::Values(
        ExtractStrideOrderTestCase{{24, 1, 8, 2}, {3, 0, 2, 1}, false, {10, 2, 3, 4}},
        ExtractStrideOrderTestCase{{2, 1, 2, 1}, {3, 0, 2, 1}, true, {10, 1, 1, 2}},
        ExtractStrideOrderTestCase{{2, 1, 2, 2}, {3, 0, 2, 1}, true, {10, 2, 1, 1}},

        ExtractStrideOrderTestCase{{120, 1, 40, 10, 2}, {4, 0, 3, 2, 1}, false, {10, 2, 3, 4, 5}},
        ExtractStrideOrderTestCase{{4, 1, 4, 4, 4}, {4, 0, 3, 2, 1}, true, {10, 4, 1, 1, 1}},
        ExtractStrideOrderTestCase{{4, 1, 4, 1, 1}, {4, 0, 3, 2, 1}, true, {10, 1, 1, 4, 1}},
        ExtractStrideOrderTestCase{{2, 1, 2, 2, 1}, {4, 0, 3, 2, 1}, true, {10, 1, 1, 1, 2}},

        ExtractStrideOrderTestCase{{24, 12, 4, 1}, {3, 2, 1, 0}, false, {10, 2, 3, 4}},
        ExtractStrideOrderTestCase{{4, 4, 1, 1}, {3, 2, 1, 0}, true, {10, 1, 4, 1}},
        ExtractStrideOrderTestCase{{4, 4, 4, 1}, {3, 2, 1, 0}, true, {10, 1, 1, 4}},

        ExtractStrideOrderTestCase{{120, 60, 20, 5, 1}, {4, 3, 2, 1, 0}, false, {1, 2, 3, 4, 5}},
        ExtractStrideOrderTestCase{{4, 4, 4, 1, 1}, {4, 3, 2, 1, 0}, true, {10, 1, 1, 4, 1}},
        ExtractStrideOrderTestCase{{4, 4, 1, 1, 1}, {4, 3, 2, 1, 0}, true, {10, 1, 4, 1, 1}},
        ExtractStrideOrderTestCase{{4, 4, 4, 4, 1}, {4, 3, 2, 1, 0}, true, {10, 1, 1, 1, 4}},

        ExtractStrideOrderTestCase{{1, 1, 1, 1}, {3, 2, 1, 0}, true, {1, 1, 1, 1}},
        ExtractStrideOrderTestCase{{1, 1, 1, 1, 1}, {4, 3, 2, 1, 0}, true, {1, 1, 1, 1, 1}},

        ExtractStrideOrderTestCase{{}, {}, false, {}},

        ExtractStrideOrderTestCase{{1}, {0}, false, {1}},

        ExtractStrideOrderTestCase{{1, 1}, {1, 0}, true, {1, 1}},
        ExtractStrideOrderTestCase{{2, 1}, {1, 0}, false, {1, 2}},
        ExtractStrideOrderTestCase{{1, 2}, {0, 1}, false, {2, 1}},

        ExtractStrideOrderTestCase{{1, 1, 1}, {2, 1, 0}, true, {1, 1, 1}},
        ExtractStrideOrderTestCase{{4, 2, 1}, {2, 1, 0}, false, {1, 2, 2}},
        ExtractStrideOrderTestCase{{4, 1, 2}, {2, 0, 1}, false, {1, 2, 2}},
        ExtractStrideOrderTestCase{{1, 2, 4}, {0, 1, 2}, false, {2, 2, 1}},
        ExtractStrideOrderTestCase{{1, 1, 2}, {1, 0, 2}, true, {2, 1, 1}},
        ExtractStrideOrderTestCase{{2, 1, 2}, {2, 0, 1}, true, {1, 2, 1}},
        ExtractStrideOrderTestCase{{2, 1, 1}, {2, 1, 0}, true, {1, 2, 1}},

        ExtractStrideOrderTestCase{{1, 2, 4, 8}, {0, 1, 2, 3}, false, {2, 2, 2, 1}},
        ExtractStrideOrderTestCase{{1, 4, 2, 2}, {0, 3, 2, 1}, true, {2, 1, 2, 1}},
        ExtractStrideOrderTestCase{{1, 1, 4, 8}, {1, 0, 2, 3}, true, {4, 1, 2, 1}},
        ExtractStrideOrderTestCase{{1, 4, 8, 1}, {1, 2, 3, 0}, true, {4, 2, 1, 1}},

        ExtractStrideOrderTestCase{{1, 4, 2, 16, 8}, {0, 2, 1, 4, 3}, false, {2, 2, 2, 1, 2}},
        ExtractStrideOrderTestCase{{1, 4, 2, 2, 2}, {0, 4, 3, 2, 1}, true, {2, 1, 2, 1, 1}},
        ExtractStrideOrderTestCase{{1, 1, 1, 4, 8}, {2, 1, 0, 3, 4}, true, {4, 1, 1, 2, 1}},
        ExtractStrideOrderTestCase{{1, 4, 8, 8, 1}, {1, 2, 4, 3, 0}, true, {4, 2, 1, 1, 1}},

        ExtractStrideOrderTestCase{
            {1, 4, 2, 32, 16, 8}, {0, 2, 1, 5, 4, 3}, false, {2, 2, 2, 1, 2, 2}},
        ExtractStrideOrderTestCase{
            {1, 4, 2, 2, 2, 2}, {0, 5, 4, 3, 2, 1}, true, {2, 1, 2, 1, 1, 1}},
        ExtractStrideOrderTestCase{
            {1, 1, 1, 4, 4, 8}, {2, 1, 0, 4, 3, 5}, true, {4, 1, 1, 2, 1, 1}},
        ExtractStrideOrderTestCase{
            {1, 4, 8, 8, 8, 1}, {1, 2, 5, 4, 3, 0}, true, {4, 2, 1, 1, 1, 1}}));

TEST(TestShapeUtils, GenerateStridesWithPackedAxisNchwAxis1)
{
    const auto strides
        = generateStridesWithPackedAxis({65536, 1024, 32, 1}, {2, 64, 32, 32}, {2, 64, 32, 32}, 1);

    EXPECT_EQ(strides, (std::vector<int64_t>{64, 1, 4096, 128}));
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxisNhwcAxis3)
{
    const auto strides
        = generateStridesWithPackedAxis({65536, 1, 2048, 64}, {2, 64, 32, 32}, {2, 64, 32, 32}, 3);

    EXPECT_EQ(strides, (std::vector<int64_t>{1024, 2048, 32, 1}));
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxisNoAxisPreservesOrder)
{
    const auto strides
        = generateStridesWithPackedAxis({65536, 1024, 32, 1}, {2, 64, 32, 32}, {2, 64, 32, 32});

    EXPECT_EQ(strides, (std::vector<int64_t>{65536, 1024, 32, 1}));
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxisDifferentTargetDims)
{
    const auto strides
        = generateStridesWithPackedAxis({65536, 1024, 32, 1}, {2, 64, 32, 32}, {2, 2, 32, 32}, 1);

    EXPECT_EQ(strides, (std::vector<int64_t>{2, 1, 128, 4}));
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxisSingletonTiebreaker)
{
    auto strides = generateStridesWithPackedAxis({4, 1, 4, 1}, {1, 4, 1, 4}, {1, 4, 1, 4}, 1);

    EXPECT_EQ(strides[1], 1);
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxis3D)
{
    auto strides = generateStridesWithPackedAxis({12, 4, 1}, {3, 3, 4}, {3, 3, 4}, 0);

    EXPECT_EQ(strides[0], 1);
    EXPECT_EQ(strides, (std::vector<int64_t>{1, 12, 3}));
}

TEST(TestShapeUtils, GenerateStridesWithPackedAxisLastAxis)
{
    const auto strides
        = generateStridesWithPackedAxis({65536, 1024, 32, 1}, {2, 64, 32, 32}, {2, 64, 32, 32}, 3);

    EXPECT_EQ(strides, (std::vector<int64_t>{65536, 1024, 32, 1}));
}

TEST(TestShapeUtils, IsTensorPackedTrueForPackedTensor)
{
    const std::vector<int64_t> shape3D = {2, 3, 4};
    const auto strides3D = generateStrides(shape3D);
    EXPECT_TRUE(isTensorPacked(shape3D, strides3D));

    const std::vector<int64_t> shape4D = {2, 3, 4, 5};
    const auto stridesNchw = generateStrides(shape4D);
    EXPECT_TRUE(isTensorPacked(shape4D, stridesNchw));
    const auto stridesNhwc = generateStrides(shape4D, {3, 0, 2, 1});
    EXPECT_TRUE(isTensorPacked(shape4D, stridesNhwc));

    const std::vector<int64_t> shape5D = {2, 3, 4, 5, 6};
    const auto stridesNcdhw = generateStrides(shape5D);
    EXPECT_TRUE(isTensorPacked(shape5D, stridesNcdhw));
    const auto stridesNdhwc = generateStrides(shape5D, {4, 0, 3, 2, 1});
    EXPECT_TRUE(isTensorPacked(shape5D, stridesNdhwc));
}

TEST(TestShapeUtils, IsTensorPackedFalseForNonPackedTensor)
{
    const std::vector<int64_t> shape3D = {2, 3, 4};
    const std::vector<int64_t> nonPackedStrides3D = {13, 4, 1};
    EXPECT_FALSE(isTensorPacked(shape3D, nonPackedStrides3D));

    const std::vector<int64_t> shape4D = {2, 3, 4, 5};
    const std::vector<int64_t> nonPackedStrides4D = {50, 20, 5, 1};
    EXPECT_FALSE(isTensorPacked(shape4D, nonPackedStrides4D));

    const std::vector<int64_t> shape5D = {2, 3, 4, 5, 6};
    const std::vector<int64_t> nonPackedStrides5D = {400, 120, 30, 6, 1};
    EXPECT_FALSE(isTensorPacked(shape5D, nonPackedStrides5D));
}

TEST(TestShapeUtils, IsTensorPackedEmptyTensor)
{
    const std::vector<int64_t> emptyDims = {};
    const std::vector<int64_t> emptyStrides = {};
    EXPECT_TRUE(isTensorPacked(emptyDims, emptyStrides));
}

TEST(TestShapeUtils, IsTensorPackedSingleDimension)
{
    const std::vector<int64_t> dims = {10};
    const std::vector<int64_t> strides = {1};
    EXPECT_TRUE(isTensorPacked(dims, strides));
}

TEST(TestShapeUtils, IsTensorPackedWithDimensionSizeOne)
{
    const std::vector<int64_t> dims1 = {1, 3, 4};
    const std::vector<int64_t> strides1 = {12, 4, 1};
    EXPECT_TRUE(isTensorPacked(dims1, strides1));

    const std::vector<int64_t> dims2 = {1, 3, 4};
    const std::vector<int64_t> strides2 = {100, 4, 1};
    EXPECT_TRUE(isTensorPacked(dims2, strides2));

    const std::vector<int64_t> dims3 = {2, 1, 4};
    const std::vector<int64_t> strides3 = {4, 100, 1};
    EXPECT_TRUE(isTensorPacked(dims3, strides3));
}

TEST(TestShapeUtils, IsTensorPackedRowMajorVsColumnMajor)
{
    const std::vector<int64_t> dims = {2, 3};

    const std::vector<int64_t> rowMajorStrides = {3, 1};
    EXPECT_TRUE(isTensorPacked(dims, rowMajorStrides));

    const std::vector<int64_t> colMajorStrides = {1, 2};
    EXPECT_TRUE(isTensorPacked(dims, colMajorStrides));
}

TEST(TestShapeUtils, IsTensorPackedWithNegativeStrides)
{
    // Negative strides on axes with more than one element are not packed.
    const std::vector<int64_t> dims = {2, 3};
    const std::vector<int64_t> negativeStrides = {-3, 1};
    EXPECT_FALSE(isTensorPacked(dims, negativeStrides));
}

TEST(TestShapeUtils, IsTensorPackedMismatchedSizes)
{
    const std::vector<int64_t> dims = {2, 3, 4};
    const std::vector<int64_t> strides = {12, 4};
    EXPECT_THROW(isTensorPacked(dims, strides), std::invalid_argument);
}

TEST(TestShapeUtils, IsTensorPackedOverlappingStrides)
{
    const std::vector<int64_t> dims = {2, 3};
    const std::vector<int64_t> overlappingStrides = {1, 1};
    EXPECT_FALSE(isTensorPacked(dims, overlappingStrides));
}

TEST(TestShapeUtils, IsTensorPackedZeroStrideWithMatchingSpan)
{
    EXPECT_FALSE(isTensorPacked({2, 2}, {3, 0}));
}

TEST(TestShapeUtils, IsTensorPackedZeroStrideOnUnitExtentAxis)
{
    EXPECT_TRUE(isTensorPacked({2, 1, 3}, {3, 0, 1}));
}

TEST(TestShapeUtils, IsTensorPackedAllOnesShape)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1, 1, 1};
    EXPECT_TRUE(isTensorPacked(dims, strides));
}

TEST(TestShapeUtils, IsTensorPackedLargeTensor)
{
    const std::vector<int64_t> dims = {4, 16, 32, 64};
    const auto strides = generateStrides(dims);
    EXPECT_TRUE(isTensorPacked(dims, strides));
}

TEST(TestShapeUtils, IsTensorPackedCustomPackedLayout)
{
    const std::vector<int64_t> dims = {2, 3, 4};
    const std::vector<int64_t> customOrder = {2, 0, 1};
    const auto customStrides = generateStrides(dims, customOrder);
    EXPECT_TRUE(isTensorPacked(dims, customStrides));
}

TEST(TestShapeUtils, IsTensorPackedRejectsEqualSpanOverlap)
{
    // Span and element count are both 8, but offsets 1 and 6 repeat and 3 and 4 are unused.
    EXPECT_FALSE(isTensorPacked({2, 2, 2}, {1, 1, 5}));
    EXPECT_FALSE(isTensorPacked({2, 2, 2}, {5, 1, 1}));
}

TEST(TestShapeUtils, IsTensorPackedIgnoresEverySingletonStride)
{
    for(const auto singletonStride : {int64_t{0},
                                      int64_t{-7},
                                      int64_t{1},
                                      std::numeric_limits<int64_t>::min(),
                                      std::numeric_limits<int64_t>::max()})
    {
        SCOPED_TRACE("singleton stride: " + std::to_string(singletonStride));
        EXPECT_TRUE(isTensorPacked({2, 1, 3}, {3, singletonStride, 1}));
        EXPECT_TRUE(isTensorPacked({1, 2, 3}, {singletonStride, 1, 2}));
        EXPECT_TRUE(isTensorPacked({2, 3, 1}, {1, 2, singletonStride}));
        EXPECT_TRUE(isTensorPacked({1}, {singletonStride}));
    }
    EXPECT_TRUE(isTensorPacked({1, 1, 1}, {0, -7, std::numeric_limits<int64_t>::max()}));
}

TEST(TestShapeUtils, IsTensorPackedAcceptsDenseAxisPermutations)
{
    for(const auto& strides : std::vector<std::vector<int64_t>>{
            {12, 4, 1}, {12, 1, 3}, {4, 8, 1}, {1, 8, 2}, {3, 1, 6}, {1, 2, 6}})
    {
        SCOPED_TRACE("strides: " + vecToString(strides));
        EXPECT_TRUE(isTensorPacked({2, 3, 4}, strides));
    }
}

TEST(TestShapeUtils, IsTensorPackedRejectsInvalidActiveStrides)
{
    EXPECT_FALSE(isTensorPacked({2, 3}, {0, 1}));
    // For each of these two, 1 + sum((dim - 1) * stride) equals the element count, so a span
    // check alone cannot reject them: a zero stride repeats offsets and a negative stride
    // leaves gaps.
    EXPECT_FALSE(isTensorPacked({2, 2}, {0, 3}));
    EXPECT_FALSE(isTensorPacked({2, 2}, {4, -1}));
    EXPECT_FALSE(isTensorPacked({2, 3}, {4, 1}));
    EXPECT_FALSE(isTensorPacked({2, 3}, {3, 2}));
    EXPECT_FALSE(isTensorPacked({2}, {std::numeric_limits<int64_t>::min()}));
    EXPECT_FALSE(isTensorPacked({2}, {std::numeric_limits<int64_t>::max()}));
}

TEST(TestShapeUtils, IsTensorPackedRejectsMalformedExtentsAndCheckedOverflow)
{
    EXPECT_FALSE(isTensorPacked({0}, {1}));
    EXPECT_FALSE(isTensorPacked({-1, -1}, {1, 1}));
    EXPECT_FALSE(isTensorPacked({std::numeric_limits<int64_t>::min()}, {1}));
    EXPECT_THROW(isTensorPacked({}, {1}), std::invalid_argument);
    EXPECT_THROW(isTensorPacked({1}, {}), std::invalid_argument);

    constexpr auto MAX = std::numeric_limits<int64_t>::max();
    EXPECT_TRUE(isTensorPacked({MAX}, {1}));
    EXPECT_TRUE(isTensorPacked({2, MAX / 2}, {MAX / 2, 1}));
    EXPECT_FALSE(isTensorPacked({2, MAX / 2 + 1}, {MAX / 2 + 1, 1}));
    EXPECT_FALSE(isTensorPacked({MAX, MAX}, {1, MAX}));
}

TEST(TestShapeUtils, GetDerivedShape5DValid)
{
    const std::vector<int64_t> shape = {2, 4, 8, 16, 32};
    const auto derivedShape = getDerivedShape(shape);

    EXPECT_EQ(derivedShape, (std::vector<int64_t>{1, 4, 1, 1, 1}));
}

TEST(TestShapeUtils, GetDerivedShapeThrowsForSingleDimension)
{
    const std::vector<int64_t> shape = {10};
    EXPECT_THROW(getDerivedShape(shape), std::runtime_error);
}

TEST(TestShapeUtils, CalculateGroupCountReturnsOneForStandardConvolution)
{
    const std::vector<int64_t> inputDims = {1, 16, 32, 32};
    const std::vector<int64_t> weightDims = {32, 16, 3, 3};

    const auto groupCount = calculateGroupCount(inputDims, weightDims);
    EXPECT_EQ(groupCount, 1);
}

TEST(TestShapeUtils, CalculateGroupCountReturnsCorrectValueForGroupedConvolution)
{
    const std::vector<int64_t> inputDims = {1, 16, 32, 32};
    const std::vector<int64_t> weightDims = {32, 8, 3, 3};

    const auto groupCount = calculateGroupCount(inputDims, weightDims);
    EXPECT_EQ(groupCount, 2);
}

TEST(TestShapeUtils, CalculateGroupCountThrowsForZeroWeightChannels)
{
    const std::vector<int64_t> inputDims = {1, 16, 32, 32};
    const std::vector<int64_t> weightDims = {32, 0, 3, 3};

    EXPECT_THROW(calculateGroupCount(inputDims, weightDims), std::invalid_argument);
}

TEST(TestShapeUtils, CalculateGroupCountThrowsForZeroInputChannels)
{
    const std::vector<int64_t> inputDims = {1, 0, 32, 32};
    const std::vector<int64_t> weightDims = {32, 8, 3, 3};

    EXPECT_THROW(calculateGroupCount(inputDims, weightDims), std::invalid_argument);
}

TEST(TestShapeUtils, CalculateGroupCountThrowsForInputDimsLessThanTwo)
{
    const std::vector<int64_t> inputDims = {16};
    const std::vector<int64_t> weightDims = {32, 16, 3, 3};

    EXPECT_THROW(calculateGroupCount(inputDims, weightDims), std::invalid_argument);
}

TEST(TestShapeUtils, CalculateGroupCountThrowsForWeightDimsLessThanTwo)
{
    const std::vector<int64_t> inputDims = {1, 16, 32, 32};
    const std::vector<int64_t> weightDims = {32};

    EXPECT_THROW(calculateGroupCount(inputDims, weightDims), std::invalid_argument);
}

TEST(TestShapeUtils, CalculateGroupCountThrowsForNonDivisibleChannels)
{
    const std::vector<int64_t> inputDims = {1, 16, 32, 32};
    const std::vector<int64_t> weightDims = {32, 7, 3, 3};

    EXPECT_THROW(calculateGroupCount(inputDims, weightDims), std::invalid_argument);
}

TEST(TestShapeUtils, IsLayoutAgnosticTrueForAllOnes)
{
    EXPECT_TRUE(isLayoutAgnostic({1, 1, 1, 1}));
    EXPECT_TRUE(isLayoutAgnostic({1, 1, 1, 1, 1}));
    EXPECT_TRUE(isLayoutAgnostic({1}));
}

TEST(TestShapeUtils, IsLayoutAgnosticTrueForSingleNonTrivialDim)
{
    EXPECT_TRUE(isLayoutAgnostic({1, 64, 1, 1}));
    EXPECT_TRUE(isLayoutAgnostic({1, 128, 1, 1, 1}));
    EXPECT_TRUE(isLayoutAgnostic({1, 1, 1, 32}));
    EXPECT_TRUE(isLayoutAgnostic({10, 1, 1, 1}));
}

TEST(TestShapeUtils, IsLayoutAgnosticTrueForEmpty)
{
    EXPECT_TRUE(isLayoutAgnostic({}));
}

TEST(TestShapeUtils, IsLayoutAgnosticFalseForMultipleNonTrivialDims)
{
    EXPECT_FALSE(isLayoutAgnostic({2, 3, 4, 5}));
    EXPECT_FALSE(isLayoutAgnostic({1, 64, 32, 32}));
    EXPECT_FALSE(isLayoutAgnostic({2, 128, 1, 1}));
    EXPECT_FALSE(isLayoutAgnostic({1, 1, 2, 3}));
}

TEST(TestShapeUtils, IsLayoutAgnosticBoundaryCase)
{
    EXPECT_FALSE(isLayoutAgnostic({2, 2, 1, 1}));
    EXPECT_FALSE(isLayoutAgnostic({1, 2, 2, 1}));
}
