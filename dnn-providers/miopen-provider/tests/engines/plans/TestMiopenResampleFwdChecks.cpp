// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Applicability rules of resample_fwd_applicability::resolve(), one test per rule, each matching
// its decline message, plus the boundaries and transformations the provider computes itself. None
// of these tests needs a GPU: resolve() only reads the graph.

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "engines/plans/MiopenResampleFwdChecks.hpp"

using namespace miopen_plugin;

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PaddingMode;
using hipdnn_flatbuffers_sdk::data_objects::ResampleMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createResampleFwdGraph;
using hipdnn_test_sdk::utilities::ResampleFwdGraphSpec;
using resample_fwd_applicability::ResampleFwdConfig;

namespace
{

constexpr int64_t INT_MAX_VALUE = std::numeric_limits<int>::max();

// 2x3x6x6 -> 2x3x3x3 with a 3x3 window, stride 2 and padding 1, so the padding rules have
// something to bite on.
ResampleFwdGraphSpec defaultSpec(ResampleMode mode = ResampleMode::MAXPOOL,
                                 std::optional<DataType> indexType = std::nullopt)
{
    return ResampleFwdGraphSpec::packed(
        mode, {2, 3, 6, 6}, {3, 3}, {2, 2}, {1, 1}, DataType::FLOAT, indexType);
}

ResampleFwdConfig resolveSpec(const ResampleFwdGraphSpec& spec)
{
    const auto fbb = createResampleFwdGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    return resample_fwd_applicability::resolve(graph);
}

void expectAccepted(const ResampleFwdGraphSpec& spec)
{
    const auto fbb = createResampleFwdGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    ASSERT_TRUE(graph.isValid());

    EXPECT_TRUE(resample_fwd_applicability::isSupported(graph));
    try
    {
        resample_fwd_applicability::resolve(graph);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        ADD_FAILURE() << "resolve() declined: " << e.what();
    }
}

// Declined with BAD_PARAM, for the reason the message fragment names. The fragment guards against
// a decline test passing because some other rule happened to fire first.
void expectDeclined(const flatbuffers::FlatBufferBuilder& fbb, const std::string& reasonFragment)
{
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    ASSERT_TRUE(graph.isValid());

    EXPECT_FALSE(resample_fwd_applicability::isSupported(graph));
    try
    {
        resample_fwd_applicability::resolve(graph);
        ADD_FAILURE() << "resolve() accepted a graph it should decline (" << reasonFragment << ")";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        EXPECT_THAT(e.what(), ::testing::HasSubstr(reasonFragment));
    }
}

void expectDeclined(const ResampleFwdGraphSpec& spec, const std::string& reasonFragment)
{
    expectDeclined(createResampleFwdGraph(spec), reasonFragment);
}

// Max pooling with a 1x1 window and stride, so Y matches X and only the X spatial size matters.
ResampleFwdGraphSpec identityWindowSpec(const std::vector<int64_t>& xDims,
                                        std::optional<DataType> indexType = std::nullopt)
{
    const std::vector<int64_t> ones(xDims.size() - 2, 1);
    const std::vector<int64_t> zeros(xDims.size() - 2, 0);
    return ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, xDims, ones, ones, zeros, DataType::FLOAT, indexType);
}

} // namespace

// ============================================================================
// Graph-level rules.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForMultiNodeGraph)
{
    auto spec = defaultSpec();
    spec.nodeCount = 2;
    expectDeclined(spec, "single-node");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForOtherNodeType)
{
    expectDeclined(hipdnn_test_sdk::utilities::createValidResampleBwdGraph(),
                   "unsupported node attributes");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForNonFloatComputeType)
{
    auto spec = defaultSpec();
    spec.computeDataType = DataType::HALF;
    expectDeclined(spec, "compute_data_type");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForModeNotSet)
{
    auto spec = defaultSpec();
    spec.mode = ResampleMode::NOT_SET;
    expectDeclined(spec, "unsupported resample mode");
}

// ============================================================================
// X and Y tensor rules. Every per-tensor rule is checked on X; Y goes through the same check.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForYAliasingX)
{
    auto spec = defaultSpec();
    spec.y.uid = spec.x.uid;
    expectDeclined(spec, "in-place");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnresolvableX)
{
    auto spec = defaultSpec();
    spec.x.inGraph = false;
    expectDeclined(spec, "X tensor (uid 1) does not resolve");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnresolvableY)
{
    auto spec = defaultSpec();
    spec.y.inGraph = false;
    expectDeclined(spec, "Y tensor (uid 2) does not resolve");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVirtualX)
{
    auto spec = defaultSpec();
    spec.x.isVirtual = true;
    expectDeclined(spec, "X tensor must not be virtual");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPassByValueX)
{
    auto spec = defaultSpec();
    spec.x.isRuntimePassByValue = true;
    expectDeclined(spec, "X tensor must not be pass-by-value");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForRaggedX)
{
    auto spec = defaultSpec();
    spec.x.raggedOffsetTensorUid = 7;
    expectDeclined(spec, "X tensor must not be ragged");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForMissingXStrides)
{
    auto spec = defaultSpec();
    spec.x.strides = std::nullopt;
    expectDeclined(spec, "X tensor must have one stride per dimension");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForZeroDimInX)
{
    auto spec = defaultSpec();
    spec.x.dims[0] = 0;
    expectDeclined(spec, "X tensor has a non-positive dimension");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForXElementCountAboveInt32Max)
{
    // 46341^2 > INT32_MAX; the stride collapses Y to a single element.
    expectDeclined(ResampleFwdGraphSpec::packed(
                       ResampleMode::MAXPOOL, {1, 1, 46341, 46341}, {1, 1}, {46341, 46341}, {0, 0}),
                   "X tensor element count exceeds INT32_MAX");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForThreeDimensionalTensors)
{
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {2, 3, 6}, {2}, {2}, {0}),
                   "X must be 4D or 5D");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForRankMismatch)
{
    auto spec = defaultSpec();
    spec.y.dims = {2, 3, 3, 3, 1};
    spec.y.strides = std::vector<int64_t>{27, 9, 3, 1, 1};
    expectDeclined(spec, "X and Y must have the same rank");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnsupportedDataType)
{
    auto spec = defaultSpec();
    spec.x.dataType = DataType::DOUBLE;
    spec.y.dataType = DataType::DOUBLE;
    expectDeclined(spec, "X data type must be FLOAT, HALF or BFLOAT16");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForMismatchedYDataType)
{
    auto spec = defaultSpec();
    spec.y.dataType = DataType::HALF;
    expectDeclined(spec, "Y data type must match X");
}

// ============================================================================
// Pooling parameter rules.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForWindowLengthMismatch)
{
    auto spec = defaultSpec();
    spec.window = std::vector<int64_t>{3, 3, 3};
    expectDeclined(spec, "window must have one entry per spatial dimension");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForZeroStride)
{
    auto spec = defaultSpec();
    spec.stride = std::vector<int64_t>{0, 2};
    expectDeclined(spec, "stride values must be in [1, INT_MAX]");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForWindowAboveIntMax)
{
    auto spec = defaultSpec();
    spec.window = std::vector<int64_t>{INT_MAX_VALUE + 1, 3};
    expectDeclined(spec, "window values must be in [1, INT_MAX]");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForAsymmetricPadding)
{
    auto spec = defaultSpec();
    spec.postPadding = std::vector<int64_t>{0, 0};
    expectDeclined(spec, "asymmetric padding");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForNegativePrePadding)
{
    auto spec = defaultSpec();
    spec.setPadding({-1, -1});
    expectDeclined(spec, "pre_padding values must be in [0, INT_MAX]");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForNegativePostPadding)
{
    auto spec = defaultSpec();
    spec.postPadding = std::vector<int64_t>{-1, -1};
    expectDeclined(spec, "post_padding values must be in [0, INT_MAX]");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPaddingEqualToWindow)
{
    expectDeclined(
        ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {2, 3, 6, 6}, {2, 2}, {2, 2}, {0, 2}),
        "padding must be smaller than the window");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPaddingOneBelowWindow)
{
    expectAccepted(
        ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {1, 1, 4, 4}, {3, 3}, {1, 1}, {2, 2}));
}

// Workaround for ALMIOPEN-3373 (see Workarounds.hpp): MIOpen's window ends overflow int once the
// input size plus the padding exceeds INT_MAX. With an input of 2, an INT_MAX - 1 window and
// stride and padding INT_MAX - 2 end the last window exactly at INT_MAX.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForInputPlusPaddingAtIntMax)
{
    const auto big = INT_MAX_VALUE;
    expectAccepted(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {1, 2, 2, 2}, {big - 1, 1}, {big - 1, 1}, {big - 2, 0}));
}

// Workaround for ALMIOPEN-3373 (see Workarounds.hpp): one more padding, and an INT_MAX window and
// stride, end the last window at INT_MAX + 1.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForInputPlusPaddingAboveIntMax)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(
                       ResampleMode::MAXPOOL, {1, 2, 2, 2}, {big, 1}, {big, 1}, {big - 1, 0}),
                   "plus the padding at spatial dimension 0 exceeds INT_MAX");
}

// Workaround for ALMIOPEN-3373 (see Workarounds.hpp): every spatial dimension is checked, not only
// the first. The same overflow as above, in spatial dimension 1.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForInputPlusPaddingAboveIntMaxInSecondDimension)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(
                       ResampleMode::MAXPOOL, {1, 2, 1, 2}, {1, big}, {1, big}, {0, big - 1}),
                   "plus the padding at spatial dimension 1 exceeds INT_MAX");
}

// Workaround for ALMIOPEN-3373 (see Workarounds.hpp): in 3D, input 2 plus padding INT_MAX - 2 in
// the last spatial dimension ends the last window at INT_MAX. The stride keeps MIOpen's 3D tile
// width estimate within 32 bits.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricInputPlusPaddingAtIntMax)
{
    const auto big = INT_MAX_VALUE;
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 2, 1, 1, 2},
                                                {1, 1, big - 1},
                                                {1, 1, 715827883},
                                                {0, 0, big - 2}));
}

// Workaround for ALMIOPEN-3373 (see Workarounds.hpp): one more padding in the last spatial
// dimension of a 3D graph.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricInputPlusPaddingAboveIntMax)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 2, 1, 1, 2},
                                                {1, 1, big},
                                                {1, 1, 715827883},
                                                {0, 0, big - 1}),
                   "plus the padding at spatial dimension 2 exceeds INT_MAX");
}

// Workaround for ALMIOPEN-3375 (see Workarounds.hpp): MIOpen divides AVGPOOL_INCLUDE_PADDING by
// the window volume in 32 bits. 65537 * 65535 is UINT32_MAX, the largest volume that fits.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForIncludePaddingWindowVolumeAtUint32Max)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                {1, 1, 1, 1},
                                                {65537, 65535},
                                                {65537, 65535},
                                                {65536, 65534}));
}

// Workaround for ALMIOPEN-3375 (see Workarounds.hpp): a 65536 x 65536 window has volume 2^32.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIncludePaddingWindowVolumeAboveUint32Max)
{
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                {1, 1, 1, 1},
                                                {65536, 65536},
                                                {65536, 65536},
                                                {65535, 65535}),
                   "window volume above UINT32_MAX");
}

// Workaround for ALMIOPEN-3375 (see Workarounds.hpp): the volume is read only by average pooling
// that includes padding, so the same window is accepted when padding is excluded.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForExcludePaddingWindowVolumeAboveUint32Max)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                                                {1, 1, 1, 1},
                                                {65536, 65536},
                                                {65536, 65536},
                                                {65535, 65535}));
}

// Workaround for ALMIOPEN-3375 (see Workarounds.hpp): the volume is the product of every window
// value. 1625^3 is 4291015625, below UINT32_MAX.
TEST(TestMiopenResampleFwdChecks,
     IsSupportedTrueForVolumetricIncludePaddingWindowVolumeBelowUint32Max)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                {1, 1, 1, 1, 1},
                                                {1625, 1625, 1625},
                                                {1625, 1625, 1625},
                                                {1624, 1624, 1624}));
}

// Workaround for ALMIOPEN-3375 (see Workarounds.hpp): 1626^3 is 4298942376, above UINT32_MAX,
// while the product of the first two values alone is far below it.
TEST(TestMiopenResampleFwdChecks,
     IsSupportedFalseForVolumetricIncludePaddingWindowVolumeAboveUint32Max)
{
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                {1, 1, 1, 1, 1},
                                                {1626, 1626, 1626},
                                                {1626, 1626, 1626},
                                                {1625, 1625, 1625}),
                   "window volume above UINT32_MAX");
}

// For FP32 and FP16, MIOpen's max pooling does not select padded positions, as NEG_INF_PAD would
// not, and its average pooling counts them as zero (BFLOAT16: ALMIOPEN-3295). Any other
// padding_mode is only equivalent when no position is padded.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForMismatchedPaddingModeWithPadding)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL);
    spec.paddingMode = PaddingMode::ZERO_PAD;
    expectDeclined(spec, "requires all padding to be zero");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForMismatchedPaddingModeWithoutPadding)
{
    auto spec = ResampleFwdGraphSpec::packed(
        ResampleMode::AVGPOOL_INCLUDE_PADDING, {2, 3, 6, 6}, {3, 3}, {2, 2}, {0, 0});
    spec.paddingMode = PaddingMode::NEG_INF_PAD;
    expectAccepted(spec);
}

// PADDING_NOT_SET is the frontend's default, so graphs built without a padding mode take this
// rule; MIOpen still pools as NEG_INF_PAD for max pooling and ZERO_PAD for average pooling.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPaddingModeNotSetWithPadding)
{
    for(const auto mode : {ResampleMode::MAXPOOL,
                           ResampleMode::AVGPOOL_EXCLUDE_PADDING,
                           ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameResampleMode(mode));
        auto spec = defaultSpec(mode);
        spec.paddingMode = PaddingMode::PADDING_NOT_SET;
        expectDeclined(spec, "requires all padding to be zero");
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForAveragePoolingWithNegInfPaddingAndPadding)
{
    for(const auto mode :
        {ResampleMode::AVGPOOL_EXCLUDE_PADDING, ResampleMode::AVGPOOL_INCLUDE_PADDING})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameResampleMode(mode));
        auto spec = defaultSpec(mode);
        spec.paddingMode = PaddingMode::NEG_INF_PAD;
        expectDeclined(spec, "requires all padding to be zero");
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPaddingModeNotSetWithoutPadding)
{
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {2, 3, 6, 6}, {3, 3}, {2, 2}, {0, 0});
    spec.paddingMode = PaddingMode::PADDING_NOT_SET;
    expectAccepted(spec);
}

// ============================================================================
// Shape rules.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForBatchMismatch)
{
    auto spec = defaultSpec();
    spec.y.dims = {1, 3, 3, 3};
    spec.y.strides = std::vector<int64_t>{27, 9, 3, 1};
    expectDeclined(spec, "same batch and channel dimensions");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForChannelMismatch)
{
    auto spec = defaultSpec();
    spec.y.dims = {2, 4, 3, 3};
    spec.y.strides = std::vector<int64_t>{36, 9, 3, 1};
    expectDeclined(spec, "same batch and channel dimensions");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForWindowLargerThanPaddedInput)
{
    // 2 + 2 * 1 < 5 in both spatial dimensions.
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {1, 1, 4, 4}, {5, 5}, {1, 1}, {1, 1});
    spec.x.dims = {1, 1, 2, 2};
    spec.x.strides = std::vector<int64_t>{4, 4, 2, 1};
    spec.y.dims = {1, 1, 1, 1};
    spec.y.strides = std::vector<int64_t>{1, 1, 1, 1};
    expectDeclined(spec, "window must fit inside the padded input");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForWindowCoveringPaddedInputExactly)
{
    expectAccepted(ResampleFwdGraphSpec::packed(
        ResampleMode::AVGPOOL_INCLUDE_PADDING, {1, 1, 2, 2}, {4, 4}, {1, 1}, {1, 1}));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForOutputOfOtherThanFloorModeSize)
{
    auto spec = defaultSpec();
    spec.y.dims = {2, 3, 4, 3};
    spec.y.strides = std::vector<int64_t>{36, 12, 3, 1};
    expectDeclined(spec, "Y spatial dimension 0 is 4, expected 3");
}

// ============================================================================
// Layout rules.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForChannelsFirstXWithChannelsLastY)
{
    auto spec = defaultSpec();
    spec.y.strides = std::vector<int64_t>{27, 1, 9, 3};
    expectDeclined(spec, "both be packed channels-first");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForArbitraryStridesOnLengthOneAxes)
{
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {1, 1, 6, 6}, {3, 3}, {2, 2}, {1, 1});
    spec.x.strides = std::vector<int64_t>{7, 999, 6, 1};
    spec.y.strides = std::vector<int64_t>{0, 1, 3, 1};
    expectAccepted(spec);
}

// ============================================================================
// Index rules.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForMaxPoolGenerateIndexWithoutIndexTensor)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL);
    spec.generateIndex = true;
    expectDeclined(spec, "generate_index is set but the node has no index tensor");
}

// Average pooling produces no index: the flag without an index tensor asks for nothing and is
// ignored. Graph::resample() builds this graph for average pooling.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForAveragePoolingGenerateIndexWithoutIndexTensor)
{
    auto spec = defaultSpec(ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    spec.generateIndex = true;
    expectAccepted(spec);
    EXPECT_FALSE(resolveSpec(spec).indexUid.has_value());
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIndexTensorWithoutGenerateIndex)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.generateIndex = std::nullopt;
    expectDeclined(spec, "generate_index is not set");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIndexWithAveragePooling)
{
    expectDeclined(defaultSpec(ResampleMode::AVGPOOL_EXCLUDE_PADDING, DataType::INT32),
                   "only max pooling produces indices");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIndexWithChannelsLastTensors)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.makeChannelsLast();
    expectDeclined(spec, "requires channels-first");
}

// Workaround for ALMIOPEN-3295 (see Workarounds.hpp): MIOpen's BFLOAT16 max pooling can write an
// index into the padding, so an index with padding is declined. Padding in any one spatial
// dimension is enough. Remove this test with the workaround; the accept tests below stay.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForBfloat16IndexWithPadding)
{
    for(const auto& xDims : {std::vector<int64_t>{2, 3, 6, 6}, std::vector<int64_t>{1, 2, 6, 6, 6}})
    {
        const auto spatialRank = xDims.size() - 2;
        for(size_t padded = 0; padded < spatialRank; ++padded)
        {
            SCOPED_TRACE("rank " + std::to_string(xDims.size()) + ", padded dimension "
                         + std::to_string(padded));
            std::vector<int64_t> padding(spatialRank, 0);
            padding[padded] = 1;
            expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                        xDims,
                                                        std::vector<int64_t>(spatialRank, 3),
                                                        std::vector<int64_t>(spatialRank, 2),
                                                        padding,
                                                        DataType::BFLOAT16,
                                                        DataType::INT32),
                           "on BFLOAT16 tensors requires zero padding");
        }
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForHalfIndexWithPadding)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {2, 3, 6, 6},
                                                {3, 3},
                                                {2, 2},
                                                {1, 1},
                                                DataType::HALF,
                                                DataType::INT32));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForBfloat16IndexWithoutPadding)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {2, 3, 6, 6},
                                                {3, 3},
                                                {2, 2},
                                                {0, 0},
                                                DataType::BFLOAT16,
                                                DataType::INT32));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForBfloat16PaddingWithoutIndex)
{
    expectAccepted(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {2, 3, 6, 6}, {3, 3}, {2, 2}, {1, 1}, DataType::BFLOAT16));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIndexAliasingX)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.index->uid = spec.x.uid;
    expectDeclined(spec, "index tensor must be distinct from X and Y");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnresolvableIndex)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.index->inGraph = false;
    expectDeclined(spec, "index tensor (uid 3) does not resolve");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnsupportedIndexDataType)
{
    expectDeclined(defaultSpec(ResampleMode::MAXPOOL, DataType::INT64),
                   "index tensor data type must be INT8 or INT32");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForIndexDimsMismatch)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.index->dims = {2, 3, 3, 4};
    spec.index->strides = std::vector<int64_t>{36, 12, 4, 1};
    expectDeclined(spec, "index tensor dimensions must equal Y dimensions");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForChannelsLastIndex)
{
    auto spec = defaultSpec(ResampleMode::MAXPOOL, DataType::INT32);
    spec.index->strides = std::vector<int64_t>{27, 1, 9, 3};
    expectDeclined(spec, "index tensor must be packed channels-first");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForInt8IndexAtSpatialSize128)
{
    // Indices run up to 8 * 16 - 1 = 127, the largest INT8 value. N and C do not count.
    expectAccepted(identityWindowSpec({1, 2, 8, 16}, DataType::INT8));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForInt8IndexAtSpatialSize129)
{
    expectDeclined(identityWindowSpec({1, 2, 3, 43}, DataType::INT8),
                   "X spatial size 129 exceeds the range of");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForInt32IndexAtSpatialSize129)
{
    expectAccepted(identityWindowSpec({1, 2, 3, 43}, DataType::INT32));
}

// ============================================================================
// resolve() output.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, ResolveMapsResampleModesToMiopenModes)
{
    EXPECT_EQ(resolveSpec(defaultSpec(ResampleMode::MAXPOOL)).mode, miopenPoolingMax);
    EXPECT_EQ(resolveSpec(defaultSpec(ResampleMode::AVGPOOL_EXCLUDE_PADDING)).mode,
              miopenPoolingAverage);
    EXPECT_EQ(resolveSpec(defaultSpec(ResampleMode::AVGPOOL_INCLUDE_PADDING)).mode,
              miopenPoolingAverageInclusive);
}

TEST(TestMiopenResampleFwdChecks, ResolveReportsPoolingParameters)
{
    // Y: H = (7 + 2 - 3) / 2 + 1 = 4, W = (5 + 0 - 2) / 1 + 1 = 4.
    const auto config = resolveSpec(ResampleFwdGraphSpec::packed(
        ResampleMode::AVGPOOL_EXCLUDE_PADDING, {1, 2, 7, 5}, {3, 2}, {2, 1}, {1, 0}));
    EXPECT_EQ(config.window, (std::vector<int>{3, 2}));
    EXPECT_EQ(config.padding, (std::vector<int>{1, 0}));
    EXPECT_EQ(config.stride, (std::vector<int>{2, 1}));
}

TEST(TestMiopenResampleFwdChecks, ResolveReportsDataTypeUidsAndDims)
{
    auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                             {2, 3, 6, 6},
                                             {3, 3},
                                             {2, 2},
                                             {0, 0},
                                             DataType::BFLOAT16,
                                             DataType::INT32);
    spec.x.uid = 10;
    spec.y.uid = 20;
    spec.index->uid = 30;

    const auto config = resolveSpec(spec);
    EXPECT_EQ(config.dataType, DataType::BFLOAT16);
    EXPECT_EQ(config.xUid, 10);
    EXPECT_EQ(config.yUid, 20);
    EXPECT_EQ(config.indexUid, std::optional<int64_t>(30));
    EXPECT_EQ(config.xDims, (std::vector<int64_t>{2, 3, 6, 6}));
    EXPECT_EQ(config.yDims, (std::vector<int64_t>{2, 3, 2, 2}));
}

TEST(TestMiopenResampleFwdChecks, ResolveReportsIndexTypes)
{
    const auto int32Config = resolveSpec(defaultSpec(ResampleMode::MAXPOOL, DataType::INT32));
    EXPECT_EQ(int32Config.indexUid, std::optional<int64_t>(ResampleFwdGraphSpec::INDEX_UID));
    EXPECT_EQ(int32Config.indexType.type, miopenIndexUint32);

    const auto int8Config = resolveSpec(defaultSpec(ResampleMode::MAXPOOL, DataType::INT8));
    EXPECT_EQ(int8Config.indexType.type, miopenIndexUint8);

    EXPECT_FALSE(resolveSpec(defaultSpec(ResampleMode::MAXPOOL)).indexUid.has_value());
}

TEST(TestMiopenResampleFwdChecks, ResolveReportsChannelsLastStrides)
{
    auto spec = defaultSpec();
    spec.makeChannelsLast();
    const auto config = resolveSpec(spec);
    EXPECT_EQ(config.xStrides, (std::vector<int64_t>{108, 1, 18, 3}));
    EXPECT_EQ(config.yStrides, (std::vector<int64_t>{27, 1, 9, 3}));
}

TEST(TestMiopenResampleFwdChecks, ResolveReplacesStridesOfLengthOneAxes)
{
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {1, 1, 6, 6}, {3, 3}, {2, 2}, {1, 1});
    spec.x.strides = std::vector<int64_t>{7, 999, 6, 1};
    spec.y.strides = std::vector<int64_t>{0, 1, 3, 1};

    const auto config = resolveSpec(spec);
    EXPECT_EQ(config.xStrides, (std::vector<int64_t>{36, 36, 6, 1}));
    EXPECT_EQ(config.yStrides, (std::vector<int64_t>{9, 9, 3, 1}));
}

TEST(TestMiopenResampleFwdChecks, ResolvePrefersChannelsFirstWhenBothLayoutsMatch)
{
    // With C == 1, NHWC strides address like NCHW for both tensors.
    auto spec = ResampleFwdGraphSpec::packed(
        ResampleMode::AVGPOOL_EXCLUDE_PADDING, {2, 1, 4, 4}, {2, 2}, {2, 2}, {0, 0});
    spec.makeChannelsLast();

    const auto config = resolveSpec(spec);
    EXPECT_EQ(config.xStrides, (std::vector<int64_t>{16, 16, 4, 1}));
    EXPECT_EQ(config.yStrides, (std::vector<int64_t>{4, 4, 2, 1}));
}

TEST(TestMiopenResampleFwdChecks, ResolveFollowsChannelsLastInputForAmbiguousOutput)
{
    // 2x4x3x3 -> 2x4x1x1 with channels-last X. Y has only length-1 spatial axes, so its
    // channels-first-style strides match both layouts; X settles it as channels-last.
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL, {2, 4, 3, 3}, {3, 3}, {1, 1}, {0, 0});
    spec.makeChannelsLast();
    spec.y.strides = std::vector<int64_t>{4, 1, 1, 1};

    const auto config = resolveSpec(spec);
    EXPECT_EQ(config.xStrides, (std::vector<int64_t>{36, 1, 12, 4}));
    EXPECT_EQ(config.yStrides, (std::vector<int64_t>{4, 1, 4, 4}));
}

// ============================================================================
// Stride normalization: a spatial dimension with a single output never steps its window, so
// resolve() replaces its stride by the smallest one that still yields one output,
// x + 2 * pad - window + 1. Dimensions with more outputs keep their stride.
// ============================================================================

TEST(TestMiopenResampleFwdChecks, ResolveNormalizesStrideOfGlobalPooling)
{
    const auto config = resolveSpec(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {1, 2, 64, 64}, {64, 64}, {64, 64}, {0, 0}));
    EXPECT_EQ(config.yDims, (std::vector<int64_t>{1, 2, 1, 1}));
    EXPECT_EQ(config.stride, (std::vector<int>{1, 1}));
}

TEST(TestMiopenResampleFwdChecks, ResolveNormalizesStrideAgainstPaddedInput)
{
    // 5 + 2 * 1 - 3 + 1 = 5; the padding itself is left alone.
    const auto config = resolveSpec(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {1, 1, 5, 5}, {3, 3}, {10, 10}, {1, 1}));
    EXPECT_EQ(config.stride, (std::vector<int>{5, 5}));
    EXPECT_EQ(config.padding, (std::vector<int>{1, 1}));
}

TEST(TestMiopenResampleFwdChecks, ResolveNormalizesOnlySingleOutputDims)
{
    // H: one output, 7 - 3 + 1 = 5. W: (12 - 3) / 4 + 1 = 3 outputs, stride kept.
    const auto config = resolveSpec(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {1, 1, 7, 12}, {3, 3}, {100, 4}, {0, 0}));
    EXPECT_EQ(config.yDims, (std::vector<int64_t>{1, 1, 1, 3}));
    EXPECT_EQ(config.stride, (std::vector<int>{5, 4}));
}

// ============================================================================
// Channels-last tile limit. MIOpen pools NHWC/NDHWC only through its tiled Forward2d/ForwardNd
// kernels, which are applicable while their per-lane tile fits 1024 * 8191 / 64 = 131056 bytes:
//   2D: roundUp16(esize * ((16 - 1) * stride_h + window_h) * window_w) + 64
//   3D: roundUp16(esize * prod((4 - 1) * stride + window))
// with the strides after normalization. Channels-first graphs fall back to the naive kernel.
// ============================================================================

namespace
{

constexpr const char* TILE_LIMIT_REASON = "too large for MIOpen's channels-last";

ResampleFwdGraphSpec tileSpec(const std::vector<int64_t>& xDims,
                              const std::vector<int64_t>& window,
                              const std::vector<int64_t>& stride,
                              bool channelsLast,
                              DataType dataType,
                              const std::optional<std::vector<int64_t>>& padding = std::nullopt)
{
    auto spec
        = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                       xDims,
                                       window,
                                       stride,
                                       padding.value_or(std::vector<int64_t>(window.size(), 0)),
                                       dataType);
    if(channelsLast)
    {
        spec.makeChannelsLast();
    }
    return spec;
}

} // namespace

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarFloatTileAtLimit)
{
    // 4 * (15 * 545 + 12) * 4 = 130992, + 64 = 131056. H keeps two outputs so its stride is not
    // normalized.
    expectAccepted(tileSpec({1, 2, 557, 4}, {12, 4}, {545, 1}, true, DataType::FLOAT));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPlanarFloatTileOverLimit)
{
    // One window row more: 4 * 8188 * 4 = 131008, + 64 = 131072.
    expectDeclined(tileSpec({1, 2, 558, 4}, {13, 4}, {545, 1}, true, DataType::FLOAT),
                   TILE_LIMIT_REASON);
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarFloatTileOverLimitInChannelsFirst)
{
    expectAccepted(tileSpec({1, 2, 558, 4}, {13, 4}, {545, 1}, false, DataType::FLOAT));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanar16BitTileAtLimit)
{
    // 2 * (15 * 545 + 12) * 8 = 130992, + 64 = 131056.
    for(const auto dataType : {DataType::HALF, DataType::BFLOAT16})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));
        expectAccepted(tileSpec({1, 2, 557, 8}, {12, 8}, {545, 1}, true, dataType));
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForFloatTileThatFitsAs16Bit)
{
    // The 16-bit at-limit shape needs twice the bytes in fp32.
    expectDeclined(tileSpec({1, 2, 557, 8}, {12, 8}, {545, 1}, true, DataType::FLOAT),
                   TILE_LIMIT_REASON);
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricFloatTileUnderLimit)
{
    // Window 7, stride 8: 4 * 31^3 = 119164.
    expectAccepted(tileSpec({1, 2, 16, 16, 16}, {7, 7, 7}, {8, 8, 8}, true, DataType::FLOAT));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricFloatTileOverLimit)
{
    // Window 8, stride 8: 4 * 32^3 = 131072.
    expectDeclined(tileSpec({1, 2, 16, 16, 16}, {8, 8, 8}, {8, 8, 8}, true, DataType::FLOAT),
                   TILE_LIMIT_REASON);
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetric16BitTileAtLimit)
{
    // Tiles 5 x 5 x (3 + 2618): 2 * 5 * 5 * 2621 = 131050, rounded to 131056, exactly the limit.
    for(const auto dataType : {DataType::HALF, DataType::BFLOAT16})
    {
        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));
        expectAccepted(tileSpec({1, 2, 1, 1, 1},
                                {2, 2, 2618},
                                {1, 1, 1},
                                true,
                                dataType,
                                std::vector<int64_t>{1, 1, 1309}));
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForChannelsLastGlobalPoolingThanksToNormalization)
{
    // Unnormalized, stride 64 would need 4 * (15 * 64 + 64) * 64 = 262144 bytes; normalized to 1,
    // 4 * (15 + 64) * 64 = 20224.
    expectAccepted(tileSpec({1, 2, 64, 64}, {64, 64}, {64, 64}, true, DataType::FLOAT));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForChannelsLastIntMaxWindowWithoutOverflow)
{
    // Padding INT_MAX - 2 keeps the input plus the padding within INT_MAX. With an INT_MAX - 1
    // window and stride it gives two outputs, so nothing is normalized; the tile is over the limit
    // without wrapping.
    const auto big = INT_MAX_VALUE;
    expectDeclined(tileSpec({1, 2, 2, 2},
                            {big - 1, 1},
                            {big - 1, 1},
                            true,
                            DataType::FLOAT,
                            std::vector<int64_t>{big - 2, 0}),
                   TILE_LIMIT_REASON);
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForChannelsLastTileBytesThatWrapToZero)
{
    // 4 * (15 * 2^29 + 2^29) * 2^29 is 2^64 bytes: without the early stop the product wraps to 0
    // and passes the limit.
    expectDeclined(tileSpec({1, 2, 1, 1},
                            {536870912, 536870912},
                            {536870912, 1},
                            true,
                            DataType::FLOAT,
                            std::vector<int64_t>{536870911, 536870911}),
                   TILE_LIMIT_REASON);
}

// ============================================================================
// Workaround for ALMIOPEN-3419 (see Workarounds.hpp): MIOpen's channels-first tiled kernels
// estimate their tile in arithmetic that can overflow. Each pair below sits on one side of an
// overflow boundary; X is a single element, so only the window, stride and padding matter.
// ============================================================================

namespace
{

constexpr const char* TILE_ESTIMATE_REASON = "tile size estimate overflows";
constexpr int64_t TWO_POW_30 = int64_t{1} << 30;

} // namespace

// 3D: the W tile, 3 * 715827883 + 2147483646, is UINT32_MAX.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricTileWidthAtUint32Max)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, 1, 2147483646},
                                                {1, 1, 715827883},
                                                {0, 0, 2147483645}));
}

// 3D: the W tile, 3 * 715827883 + INT_MAX, is 2^32.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricTileWidthAboveUint32Max)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, 1, big},
                                                {1, 1, 715827883},
                                                {0, 0, big - 1}),
                   TILE_ESTIMATE_REASON);
}

// 3D: tiles 4 x 2^30 x (2^30 - 1) of 4 bytes are 2^64 - 2^34 bytes.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricTileBytesBelowSizeMax)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, TWO_POW_30 - 3, TWO_POW_30 - 4},
                                                {1, 1, 1},
                                                {0, TWO_POW_30 / 2 - 2, TWO_POW_30 / 2 - 2}));
}

// 3D: tiles 4 x 2^30 x 2^30 of 4 bytes are 2^64 bytes.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricTileBytesAboveSizeMax)
{
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, TWO_POW_30 - 3, TWO_POW_30 - 3},
                                                {1, 1, 1},
                                                {0, TWO_POW_30 / 2 - 2, TWO_POW_30 / 2 - 2}),
                   TILE_ESTIMATE_REASON);
}

// 2D: 4 * (15 * 143165577 + 2147483640) * 2^30 is 2^64 - 2^32 bytes.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarTileBytesBelowSizeMax)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1},
                                                {2147483640, TWO_POW_30},
                                                {143165577, TWO_POW_30},
                                                {2147483639, TWO_POW_30 - 1}));
}

// 2D: 4 * (15 * 143165577 + 2147483641) * 2^30 is 2^64 bytes.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPlanarTileBytesAboveSizeMax)
{
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1},
                                                {2147483641, TWO_POW_30},
                                                {143165577, TWO_POW_30},
                                                {2147483640, TWO_POW_30 - 1}),
                   TILE_ESTIMATE_REASON);
}

// 3D: the uint32 tile width is checked in every spatial dimension. The W case above, in D.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricTileDepthAboveUint32Max)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {big, 1, 1},
                                                {715827883, 1, 1},
                                                {big - 1, 0, 0}),
                   TILE_ESTIMATE_REASON);
}

// 3D: the W case above, in H.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricTileHeightAboveUint32Max)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, big, 1},
                                                {1, 715827883, 1},
                                                {0, big - 1, 0}),
                   TILE_ESTIMATE_REASON);
}

// 3D: the 2^64-byte FP32 tile above is 2^63 bytes in FP16.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricHalfTileBytesThatOverflowInFloat)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1, 1},
                                                {1, TWO_POW_30 - 3, TWO_POW_30 - 3},
                                                {1, 1, 1},
                                                {0, TWO_POW_30 / 2 - 2, TWO_POW_30 / 2 - 2},
                                                DataType::HALF));
}

// 2D: the 2^64-byte FP32 tile above is 2^63 bytes in BFLOAT16.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarBfloat16TileBytesThatOverflowInFloat)
{
    expectAccepted(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1},
                                                {2147483641, TWO_POW_30},
                                                {143165577, TWO_POW_30},
                                                {2147483640, TWO_POW_30 - 1},
                                                DataType::BFLOAT16));
}

// 2D: 4 * (15 * 2 + 2147483618) * INT_MAX is 2^64 - 2^33 bytes, below the limit after MIOpen's
// rounding and its 64 accumulator bytes. Stride 2 keeps the output height within MIOpen's grid
// limit.
TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarTileBytesBelowRoundingHeadroom)
{
    const auto big = INT_MAX_VALUE;
    expectAccepted(ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {1, 1, 1, 1}, {2147483618, big}, {2, big}, {2147483617, big - 1}));
}

// 2D: 4 * (15 * 2 + 2147483619) * INT_MAX is 2^64 - 4 bytes. It fits in size_t, but MIOpen's
// rounding to 16 bytes wraps it.
TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPlanarTileBytesInRoundingHeadroom)
{
    const auto big = INT_MAX_VALUE;
    expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                {1, 1, 1, 1},
                                                {2147483619, big},
                                                {2, big},
                                                {2147483618, big - 1}),
                   TILE_ESTIMATE_REASON);
}

// ============================================================================
// Workaround for ALMIOPEN-3449 (see Workarounds.hpp): MIOpen's tiled kernels size their grid from
// the output spatial sizes in int. A 1x1 window and stride keep Y equal to X unless a test says
// otherwise.
// ============================================================================

namespace
{

constexpr const char* GRID_LIMIT_REASON = "too large for MIOpen's tiled pooling kernels";
constexpr int64_t GRID_LIMIT = INT_MAX_VALUE - 127;

std::string gridLimitReason(size_t spatialDim)
{
    return "output size at spatial dimension " + std::to_string(spatialDim) + " is "
           + GRID_LIMIT_REASON;
}

} // namespace

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarOutputWidthAtGridLimit)
{
    expectAccepted(identityWindowSpec({1, 1, 1, GRID_LIMIT}));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForPlanarOutputHeightAtGridLimit)
{
    expectAccepted(identityWindowSpec({1, 1, GRID_LIMIT, 1}));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPlanarOutputWidthAboveGridLimit)
{
    expectDeclined(identityWindowSpec({1, 1, 1, GRID_LIMIT + 1}), gridLimitReason(1));
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForPlanarOutputHeightAboveGridLimit)
{
    expectDeclined(identityWindowSpec({1, 1, GRID_LIMIT + 1, 1}), gridLimitReason(0));
}

// The limit applies to Y, not X: in each spatial dimension of 4D and 5D graphs, a window of 2 with
// padding 1 turns an input size at the limit into an output size one above it.
TEST(TestMiopenResampleFwdChecks,
     IsSupportedFalseForOutputAboveGridLimitFromInputAtItInEveryDimension)
{
    for(const size_t spatialRank : {size_t{2}, size_t{3}})
    {
        for(size_t dim = 0; dim < spatialRank; ++dim)
        {
            SCOPED_TRACE("rank " + std::to_string(spatialRank + 2) + ", dimension "
                         + std::to_string(dim));
            std::vector<int64_t> xDims(spatialRank + 2, 1);
            std::vector<int64_t> window(spatialRank, 1);
            std::vector<int64_t> padding(spatialRank, 0);
            xDims[dim + 2] = GRID_LIMIT;
            window[dim] = 2;
            padding[dim] = 1;
            expectDeclined(ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                        xDims,
                                                        window,
                                                        std::vector<int64_t>(spatialRank, 1),
                                                        padding),
                           gridLimitReason(dim));
        }
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedTrueForVolumetricOutputAtGridLimitInEveryDimension)
{
    for(size_t dim = 0; dim < 3; ++dim)
    {
        SCOPED_TRACE(dim);
        std::vector<int64_t> xDims{1, 1, 1, 1, 1};
        xDims[dim + 2] = GRID_LIMIT;
        expectAccepted(identityWindowSpec(xDims));
    }
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForVolumetricOutputAboveGridLimitInEveryDimension)
{
    for(size_t dim = 0; dim < 3; ++dim)
    {
        SCOPED_TRACE(dim);
        std::vector<int64_t> xDims{1, 1, 1, 1, 1};
        xDims[dim + 2] = GRID_LIMIT + 1;
        expectDeclined(identityWindowSpec(xDims), gridLimitReason(dim));
    }
}

// ============================================================================
// Ragged tensors and byte alignment
// ============================================================================

namespace
{

namespace fb = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t UNREFERENCED_UID = 99;

ResampleFwdGraphSpec specWith(DataType dataType, std::optional<DataType> indexType = std::nullopt)
{
    return ResampleFwdGraphSpec::packed(
        ResampleMode::MAXPOOL, {2, 3, 6, 6}, {3, 3}, {2, 2}, {0, 0}, dataType, indexType);
}

flatbuffers::FlatBufferBuilder
    withAlignment(const flatbuffers::FlatBufferBuilder& source, int64_t uid, int64_t alignment)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&](fb::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->alignment = alignment;
            }
        }
    });
}

flatbuffers::FlatBufferBuilder withRaggedTensor(const flatbuffers::FlatBufferBuilder& source,
                                                int64_t uid)
{
    return hipdnn_test_sdk::utilities::mutateGraph(source, [&](fb::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->ragged_offset_tensor_uid = ResampleFwdGraphSpec::X_UID;
                return;
            }
        }
        auto extra = std::make_unique<fb::TensorAttributesT>();
        extra->uid = uid;
        extra->name = "unreferenced";
        extra->data_type = DataType::FLOAT;
        extra->dims = {1};
        extra->strides = {1};
        extra->ragged_offset_tensor_uid = ResampleFwdGraphSpec::X_UID;
        graph.tensors.push_back(std::move(extra));
    });
}

// Each tensor of the graph described by `spec` is accepted at every alignment in `alignments`.
void expectAlignmentsAccepted(const ResampleFwdGraphSpec& spec,
                              const std::vector<int64_t>& alignments)
{
    std::vector<int64_t> uids = {ResampleFwdGraphSpec::X_UID, ResampleFwdGraphSpec::Y_UID};
    if(spec.index.has_value())
    {
        uids.push_back(ResampleFwdGraphSpec::INDEX_UID);
    }
    for(const auto uid : uids)
    {
        for(const auto alignment : alignments)
        {
            SCOPED_TRACE("uid " + std::to_string(uid) + " alignment " + std::to_string(alignment));
            const auto fbb = withAlignment(createResampleFwdGraph(spec), uid, alignment);
            const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
            EXPECT_TRUE(resample_fwd_applicability::isSupported(graph));
        }
    }
}

// Each tensor of the graph described by `spec` is declined at every alignment in `alignments`.
void expectAlignmentsDeclined(const ResampleFwdGraphSpec& spec,
                              const std::vector<int64_t>& alignments)
{
    std::vector<int64_t> uids = {ResampleFwdGraphSpec::X_UID, ResampleFwdGraphSpec::Y_UID};
    if(spec.index.has_value())
    {
        uids.push_back(ResampleFwdGraphSpec::INDEX_UID);
    }
    for(const auto uid : uids)
    {
        for(const auto alignment : alignments)
        {
            SCOPED_TRACE("uid " + std::to_string(uid));
            expectDeclined(withAlignment(createResampleFwdGraph(spec), uid, alignment),
                           "byte alignment " + std::to_string(alignment));
        }
    }
}

} // namespace

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForUnreferencedRaggedTensor)
{
    expectDeclined(
        withRaggedTensor(createResampleFwdGraph(specWith(DataType::FLOAT)), UNREFERENCED_UID),
        "Ragged tensors are not supported");
}

TEST(TestMiopenResampleFwdChecks, IsSupportedFalseForRaggedYAndIndex)
{
    const auto base = createResampleFwdGraph(specWith(DataType::FLOAT, DataType::INT32));
    for(const auto uid : {ResampleFwdGraphSpec::Y_UID, ResampleFwdGraphSpec::INDEX_UID})
    {
        SCOPED_TRACE("uid " + std::to_string(uid));
        expectDeclined(withRaggedTensor(base, uid), "must not be ragged");
    }
}

TEST(TestMiopenResampleFwdChecks, AcceptsElementSizeAlignment)
{
    expectAlignmentsAccepted(specWith(DataType::FLOAT, DataType::INT32), {4, 8, 16});
    expectAlignmentsAccepted(specWith(DataType::HALF), {2, 4, 8, 16});
    expectAlignmentsAccepted(specWith(DataType::BFLOAT16), {2, 4, 8, 16});
    expectAlignmentsAccepted(specWith(DataType::FLOAT, DataType::INT8), {4, 8, 16});
    // A one-byte INT8 index needs no more than byte alignment; X and Y keep their default.
    const auto int8IndexSpec = specWith(DataType::FLOAT, DataType::INT8);
    for(const int64_t alignment : {1, 2, 4})
    {
        SCOPED_TRACE("index alignment " + std::to_string(alignment));
        const auto fbb = withAlignment(
            createResampleFwdGraph(int8IndexSpec), ResampleFwdGraphSpec::INDEX_UID, alignment);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(resample_fwd_applicability::isSupported(graph));
    }
}

// MIOpen pools channels-last tensors by transposing X and Y around its channels-first kernels, and
// the transposes access the caller's buffers with up to 16-byte vector loads (a 4x4 element pack).
// Element-size and 8-byte alignment are therefore not enough for that layout, even though they are
// for the scalar channels-first kernels.
TEST(TestMiopenResampleFwdChecks, ChannelsLastRequiresSixteenByteAlignment)
{
    for(const auto dataType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        auto spec = specWith(dataType);
        spec.makeChannelsLast();
        const auto elementSize = dataType == DataType::FLOAT ? 4 : 2;

        SCOPED_TRACE(hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));
        // Element size and 8 bytes are enough for the channels-first kernels, not for the
        // transpose.
        for(const int64_t alignment : {elementSize, 8})
        {
            SCOPED_TRACE("alignment " + std::to_string(alignment));
            const auto fbb = withAlignment(
                createResampleFwdGraph(spec), ResampleFwdGraphSpec::X_UID, alignment);
            expectDeclined(fbb,
                           "Tensor uid " + std::to_string(ResampleFwdGraphSpec::X_UID)
                               + " byte alignment " + std::to_string(alignment));
        }
        expectAlignmentsAccepted(spec, {16, 32});
    }
}

// The same graph channels-first keeps the element-size floor: the layout, not the dtype, decides.
TEST(TestMiopenResampleFwdChecks, ChannelsFirstKeepsElementSizeAlignment)
{
    expectAlignmentsAccepted(specWith(DataType::FLOAT), {4, 8});
    expectAlignmentsAccepted(specWith(DataType::HALF), {2});
}

TEST(TestMiopenResampleFwdChecks, DeclinesAlignmentBelowElementSize)
{
    expectAlignmentsDeclined(specWith(DataType::FLOAT), {2, 1});
    expectAlignmentsDeclined(specWith(DataType::HALF), {1});
    expectAlignmentsDeclined(specWith(DataType::BFLOAT16), {1});
    // Only the index tensor is below its element size here.
    const auto spec = specWith(DataType::FLOAT, DataType::INT32);
    for(const int64_t alignment : {2, 1})
    {
        expectDeclined(
            withAlignment(createResampleFwdGraph(spec), ResampleFwdGraphSpec::INDEX_UID, alignment),
            "Tensor uid " + std::to_string(ResampleFwdGraphSpec::INDEX_UID) + " byte alignment "
                + std::to_string(alignment));
    }
}

TEST(TestMiopenResampleFwdChecks, DeclinesNonMultipleAndNonPositiveAlignment)
{
    expectAlignmentsDeclined(specWith(DataType::FLOAT), {6, 0, -4});
    expectAlignmentsDeclined(specWith(DataType::HALF), {3, 0, -4});
}

TEST(TestMiopenResampleFwdChecks, LogsDeclineReasonForMisalignedTensor)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto fbb = withAlignment(
        createResampleFwdGraph(specWith(DataType::FLOAT)), ResampleFwdGraphSpec::Y_UID, 2);

    // resolve() reports the reason in its exception message.
    expectDeclined(fbb, "byte alignment 2");

    // isSupported() logs it.
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    EXPECT_FALSE(resample_fwd_applicability::isSupported(graph));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Tensor uid 2"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "byte alignment 2"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "required 4 bytes"))
        << recorder.getRecordedLogsAsString();
}
