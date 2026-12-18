// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "engines/plans/MiopenUnaryActivationChecks.hpp"

using namespace miopen_plugin;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::EnumNamePointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;

namespace
{

namespace fb = hipdnn_flatbuffers_sdk::data_objects;

using Strides = std::vector<int64_t>;

constexpr int64_t INT32_MAX_COUNT = std::numeric_limits<int32_t>::max();
constexpr int64_t INT64_MAX_VALUE = std::numeric_limits<int64_t>::max();

constexpr std::array<PointwiseMode, 2> FLAT_MODES = {PointwiseMode::ABS, PointwiseMode::IDENTITY};

bool isSupported(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return unary_activation_applicability::isSupported(graph);
}

flatbuffers::FlatBufferBuilder reluGraph(const std::vector<int64_t>& dims,
                                         std::optional<std::vector<int64_t>> inputStrides,
                                         std::optional<std::vector<int64_t>> outputStrides)
{
    return createPointwiseGraph(PointwiseGraphSpec::unary(
        PointwiseMode::RELU_FWD, dims, std::move(inputStrides), dims, std::move(outputStrides)));
}

flatbuffers::FlatBufferBuilder unaryGraph(PointwiseMode mode,
                                          const std::vector<int64_t>& dims,
                                          const Strides& inputStrides,
                                          const Strides& outputStrides,
                                          DataType ioDataType = DataType::FLOAT)
{
    return createPointwiseGraph(
        PointwiseGraphSpec::unary(mode, dims, inputStrides, dims, outputStrides, ioDataType));
}

// Every flat-view mode gives `expected` for the pair.
void expectFlatModes(bool expected,
                     const std::vector<int64_t>& dims,
                     const Strides& inputStrides,
                     const Strides& outputStrides)
{
    for(const auto mode : FLAT_MODES)
    {
        EXPECT_EQ(isSupported(unaryGraph(mode, dims, inputStrides, outputStrides)), expected)
            << EnumNamePointwiseMode(mode);
    }
}

// Every flat-view mode declines the mutated graph.
template <typename Mutate>
void expectFlatModesDecline(const Mutate& mutate, const char* what)
{
    for(const auto mode : FLAT_MODES)
    {
        const auto builder = mutateGraph(unaryGraph(mode, {2, 4}, Strides{4, 1}, Strides{4, 1}),
                                         [&](fb::GraphT& graph) { mutate(graph); });
        EXPECT_FALSE(isSupported(builder)) << EnumNamePointwiseMode(mode) << ": " << what;
    }
}

fb::TensorAttributesT& findTensor(fb::GraphT& graph, int64_t uid)
{
    for(auto& tensor : graph.tensors)
    {
        if(tensor->uid == uid)
        {
            return *tensor;
        }
    }
    throw std::runtime_error("tensor not found");
}

constexpr int64_t INPUT_UID = 1;
constexpr int64_t OUTPUT_UID = 2;

} // namespace

TEST(TestMiopenUnaryActivationChecks, AcceptsMatchingPackedLayouts)
{
    EXPECT_TRUE(isSupported(reluGraph(
        {1, 3, 4, 4}, std::vector<int64_t>{48, 16, 4, 1}, std::vector<int64_t>{48, 16, 4, 1})));
    // Channels-last on both sides preserves every logical index.
    EXPECT_TRUE(isSupported(reluGraph(
        {1, 3, 4, 4}, std::vector<int64_t>{48, 1, 12, 3}, std::vector<int64_t>{48, 1, 12, 3})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesStandaloneEluForward)
{
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::ELU_FWD));
    EXPECT_FALSE(isSupported(builder));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesStandaloneSoftplusForward)
{
    for(const std::optional<float> beta : {std::optional<float>{}, std::optional<float>{1.0f}})
    {
        auto spec = PointwiseGraphSpec::unary(PointwiseMode::SOFTPLUS_FWD);
        spec.softplusBeta = beta;
        EXPECT_FALSE(isSupported(createPointwiseGraph(spec))) << (beta ? "beta 1" : "beta unset");
    }
}

TEST(TestMiopenUnaryActivationChecks, DeclinesInputAndOutputWithDifferentLayouts)
{
    // Same element count and both packed, but channel-first input against channel-last output:
    // MIOpen walks both flat and would pair different logical elements.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 3, 4, 4}, std::vector<int64_t>{48, 16, 4, 1}, std::vector<int64_t>{48, 1, 12, 3})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesNonPackedTensorsWithDifferentStrides)
{
    // Padded rows on both sides: declined by workaround 16024.
    EXPECT_FALSE(isSupported(reluGraph(
        {2, 3, 4, 4}, std::vector<int64_t>{240, 80, 16, 2}, std::vector<int64_t>{192, 64, 16, 2})));
    // One packed and one padded side.
    EXPECT_FALSE(isSupported(reluGraph(
        {2, 3, 4, 4}, std::vector<int64_t>{48, 16, 4, 1}, std::vector<int64_t>{192, 64, 16, 2})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesNonPackedNhwcPairThatMiopenReadsFlat)
{
    // Channels-last with padded batch strides on both sides.
    EXPECT_FALSE(isSupported(reluGraph(
        {2, 3, 4, 4}, std::vector<int64_t>{48, 1, 12, 3}, std::vector<int64_t>{64, 1, 16, 4})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesNonPackedRank3PairThatMiopenReadsFlat)
{
    EXPECT_FALSE(isSupported(
        reluGraph({2, 3, 8}, std::vector<int64_t>{24, 1, 3}, std::vector<int64_t>{32, 1, 4})));
}

TEST(TestMiopenUnaryActivationChecks,
     DeclinesNonPackedPairTheTwoDimensionalSolverReadsWithUnitColumns)
{
    // Row stride 1 against width 8 puts the pair on the two-dimensional shortcut, which walks
    // unit-stride columns, but the input's columns are 4 apart.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{32, 32, 1, 4}, std::vector<int64_t>{64, 64, 16, 1})));
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{64, 64, 16, 1}, std::vector<int64_t>{32, 32, 1, 4})));
}

TEST(TestMiopenUnaryActivationChecks,
     DeclinesPairWhereOnlyOneSideTakesTheTwoDimensionalShortcutWithStridedColumns)
{
    // The input's row stride equals its width, so only the output's row stride (16 against
    // width 8) selects the shortcut, and the input's columns are 2 apart.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{32, 32, 8, 2}, std::vector<int64_t>{64, 64, 16, 1})));
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{64, 64, 16, 1}, std::vector<int64_t>{32, 32, 8, 2})));
    // Only the strided side's row stride (16 against width 8) selects the shortcut; the
    // unit-stride side's row stride equals its width.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{64, 64, 16, 2}, std::vector<int64_t>{32, 32, 8, 1})));
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{32, 32, 8, 1}, std::vector<int64_t>{64, 64, 16, 2})));
}

TEST(TestMiopenUnaryActivationChecks,
     DeclinesLowRankPairTheTwoDimensionalSolverReadsWithUnitColumns)
{
    EXPECT_FALSE(
        isSupported(reluGraph({4, 8}, std::vector<int64_t>{16, 2}, std::vector<int64_t>{16, 1})));
    EXPECT_FALSE(
        isSupported(reluGraph({4, 8}, std::vector<int64_t>{16, 1}, std::vector<int64_t>{16, 2})));
    EXPECT_FALSE(isSupported(
        reluGraph({1, 4, 8}, std::vector<int64_t>{32, 16, 2}, std::vector<int64_t>{64, 16, 1})));
}

TEST(TestMiopenUnaryActivationChecks, AcceptsPackedColumnMajorPairWithUnitLeadingExtents)
{
    // Both sides are packed, so MIOpen walks them flat and the strided-column decline does not
    // apply.
    EXPECT_TRUE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{32, 32, 1, 4}, std::vector<int64_t>{32, 32, 1, 4})));
}

TEST(TestMiopenUnaryActivationChecks,
     DeclinesNonPackedPairTheTwoDimensionalSolverWouldReadCorrectly)
{
    // Unit columns on both sides.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 8}, std::vector<int64_t>{32, 32, 8, 1}, std::vector<int64_t>{64, 64, 16, 1})));
    // Width 1 has a single column, so the innermost stride is never walked.
    EXPECT_FALSE(isSupported(reluGraph(
        {1, 1, 4, 1}, std::vector<int64_t>{4, 4, 1, 1}, std::vector<int64_t>{8, 8, 2, 3})));
}

TEST(TestMiopenUnaryActivationChecks, AcceptsPackedTensorsWhoseUnitDimStridesDiffer)
{
    EXPECT_TRUE(isSupported(reluGraph(
        {1, 3, 4, 4}, std::vector<int64_t>{48, 16, 4, 1}, std::vector<int64_t>{999, 16, 4, 1})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesInputAndOutputWithDifferentDims)
{
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::RELU_FWD,
                                                         {1, 3, 4, 4},
                                                         std::vector<int64_t>{48, 16, 4, 1},
                                                         {1, 3, 16, 1},
                                                         std::vector<int64_t>{48, 16, 1, 1}));
    EXPECT_FALSE(isSupported(builder));

    // Both packed, with equal strides on the non-unit axes: only the equal-dims requirement
    // declines it.
    const auto flatBuilder
        = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::RELU_FWD,
                                                         {1, 16},
                                                         std::vector<int64_t>{16, 1},
                                                         {16, 1},
                                                         std::vector<int64_t>{1, 1}));
    EXPECT_FALSE(isSupported(flatBuilder));
}

TEST(TestMiopenUnaryActivationChecks, AcceptsPackedRank1)
{
    EXPECT_TRUE(isSupported(reluGraph({16}, std::vector<int64_t>{1}, std::vector<int64_t>{1})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesNonPackedRank1)
{
    // The strided side differs from the packed one, so this is also a layout mismatch; the
    // equal-strided pair below isolates the rank-1 packing rule.
    EXPECT_FALSE(isSupported(reluGraph({16}, std::vector<int64_t>{2}, std::vector<int64_t>{1})));
    EXPECT_FALSE(isSupported(reluGraph({16}, std::vector<int64_t>{1}, std::vector<int64_t>{2})));
    EXPECT_FALSE(isSupported(reluGraph({16}, std::vector<int64_t>{2}, std::vector<int64_t>{2})));
}

TEST(TestMiopenUnaryActivationChecks, DeclinesPassByValueBufferTensors)
{
    EXPECT_TRUE(isSupported(reluGraph({8}, std::vector<int64_t>{1}, std::vector<int64_t>{1})));

    for(const bool markInput : {true, false})
    {
        const auto builder = mutateGraph(
            reluGraph({8}, std::vector<int64_t>{1}, std::vector<int64_t>{1}),
            [&](fb::GraphT& graph) {
                const auto* attrs = graph.nodes.at(0)->attributes.AsPointwiseAttributes();
                const auto uid = markInput ? attrs->in_0_tensor_uid : attrs->out_0_tensor_uid;
                for(const auto& tensor : graph.tensors)
                {
                    if(tensor->uid == uid)
                    {
                        tensor->is_runtime_pass_by_value = true;
                    }
                }
            });
        EXPECT_FALSE(isSupported(builder)) << (markInput ? "input" : "output");
    }
}

// ============================================================================
// Flat-view modes (ABS, IDENTITY). Each declined case differs from an accepted control in the
// one property under test.
// ============================================================================

TEST(TestMiopenUnaryActivationChecks, FlatModesAcceptDenseRanksOneToFive)
{
    expectFlatModes(true, {16}, Strides{1}, Strides{1});
    expectFlatModes(true, {4, 8}, Strides{8, 1}, Strides{8, 1});
    expectFlatModes(true, {2, 3, 4}, Strides{12, 4, 1}, Strides{12, 4, 1});
    expectFlatModes(true, {2, 3, 4}, Strides{12, 1, 3}, Strides{12, 1, 3});
    expectFlatModes(true, {1, 3, 4, 4}, Strides{48, 1, 12, 3}, Strides{48, 1, 12, 3});
    expectFlatModes(true, {1, 2, 3, 4, 5}, Strides{120, 60, 20, 5, 1}, Strides{120, 60, 20, 5, 1});
    expectFlatModes(true, {1, 1, 1, 1}, Strides{1, 1, 1, 1}, Strides{5, 9, 2, 1});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesAcceptTransposedLayoutWithUnequalSingletonStrides)
{
    expectFlatModes(true, {2, 1, 3}, Strides{1, 7, 2}, Strides{1, 7, 2});
    expectFlatModes(true, {2, 1, 3}, Strides{1, 7, 2}, Strides{1, INT64_MAX_VALUE, 2});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineNonPositiveSingletonStride)
{
    for(const int64_t singletonStride : {int64_t{0}, int64_t{-1}})
    {
        expectFlatModes(false, {2, 1, 3}, Strides{1, singletonStride, 2}, Strides{1, 7, 2});
        expectFlatModes(false, {2, 1, 3}, Strides{1, 7, 2}, Strides{1, singletonStride, 2});
    }
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineBroadcastStride)
{
    expectFlatModes(false, {2, 1, 3}, Strides{0, 7, 2}, Strides{1, 7, 2});
    expectFlatModes(false, {2, 1, 3}, Strides{1, 7, 2}, Strides{0, 7, 2});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclinePaddedStride)
{
    expectFlatModes(false, {2, 1, 3}, Strides{1, 7, 3}, Strides{1, 7, 2});
    expectFlatModes(false, {2, 1, 3}, Strides{1, 7, 2}, Strides{1, 7, 3});
}

// {4,4} with strides {2,3} has element count and span 16, but indices [0,3] and [3,1] both
// map to offset 9: equal span and count do not prove a dense layout.
TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineSelfOverlappingLayout)
{
    expectFlatModes(true, {4, 4}, Strides{4, 1}, Strides{4, 1});
    expectFlatModes(false, {4, 4}, Strides{2, 3}, Strides{4, 1});
    expectFlatModes(false, {4, 4}, Strides{4, 1}, Strides{2, 3});
    expectFlatModes(false, {4, 4}, Strides{2, 3}, Strides{2, 3});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineDifferentDenseOrders)
{
    expectFlatModes(false, {2, 1, 3}, Strides{1, 7, 2}, Strides{3, 7, 1});
    expectFlatModes(false, {4, 8}, Strides{8, 1}, Strides{1, 4});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineRankAboveFive)
{
    expectFlatModes(false,
                    {1, 1, 2, 3, 4, 5},
                    Strides{120, 120, 60, 20, 5, 1},
                    Strides{120, 120, 60, 20, 5, 1});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineZeroOrNegativeExtent)
{
    expectFlatModes(false, {0, 4}, Strides{4, 1}, Strides{4, 1});
    expectFlatModes(false, {-1, 4}, Strides{4, 1}, Strides{4, 1});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineDifferentDims)
{
    for(const auto mode : FLAT_MODES)
    {
        const auto sameCount = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3}, Strides{3, 1}, {3, 2}, Strides{2, 1}));
        EXPECT_FALSE(isSupported(sameCount)) << EnumNamePointwiseMode(mode);
        const auto otherCount = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3}, Strides{3, 1}, {2, 4}, Strides{4, 1}));
        EXPECT_FALSE(isSupported(otherCount)) << EnumNamePointwiseMode(mode);
        // Same strides on both sides and a different extent on the innermost axis only.
        const auto longerInner = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3}, Strides{3, 1}, {2, 4}, Strides{3, 1}));
        EXPECT_FALSE(isSupported(longerInner)) << EnumNamePointwiseMode(mode);
        const auto shorterInner = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 4}, Strides{3, 1}, {2, 3}, Strides{3, 1}));
        EXPECT_FALSE(isSupported(shorterInner)) << EnumNamePointwiseMode(mode);
        const auto otherRank = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3}, Strides{3, 1}, {1, 2, 3}, Strides{6, 3, 1}));
        EXPECT_FALSE(isSupported(otherRank)) << EnumNamePointwiseMode(mode);
        // The first dims match, so only the rank differs, in each direction.
        const auto longerOutput = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3}, Strides{3, 1}, {2, 3, 1}, Strides{3, 1, 1}));
        EXPECT_FALSE(isSupported(longerOutput)) << EnumNamePointwiseMode(mode);
        const auto longerInput = createPointwiseGraph(
            PointwiseGraphSpec::unary(mode, {2, 3, 1}, Strides{3, 1, 1}, {2, 3}, Strides{3, 1}));
        EXPECT_FALSE(isSupported(longerInput)) << EnumNamePointwiseMode(mode);
    }
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineUnsupportedDataTypes)
{
    expectFlatModes(true, {2, 4}, Strides{4, 1}, Strides{4, 1});
    for(const auto mode : FLAT_MODES)
    {
        EXPECT_TRUE(
            isSupported(unaryGraph(mode, {2, 4}, Strides{4, 1}, Strides{4, 1}, DataType::HALF)))
            << EnumNamePointwiseMode(mode);
        EXPECT_FALSE(
            isSupported(unaryGraph(mode, {2, 4}, Strides{4, 1}, Strides{4, 1}, DataType::BFLOAT16)))
            << EnumNamePointwiseMode(mode);
    }
    expectFlatModesDecline(
        [](fb::GraphT& graph) { findTensor(graph, OUTPUT_UID).data_type = DataType::HALF; },
        "mixed FLOAT input and HALF output");
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineVirtualAndPassByValueTensors)
{
    for(const auto uid : {INPUT_UID, OUTPUT_UID})
    {
        expectFlatModesDecline([uid](fb::GraphT& graph) { findTensor(graph, uid).virtual_ = true; },
                               uid == INPUT_UID ? "virtual input" : "virtual output");
        expectFlatModesDecline(
            [uid](fb::GraphT& graph) { findTensor(graph, uid).is_runtime_pass_by_value = true; },
            uid == INPUT_UID ? "pass-by-value input" : "pass-by-value output");
        expectFlatModesDecline(
            [uid](fb::GraphT& graph) { findTensor(graph, uid).value.Set(fb::Float64Value(1.0)); },
            uid == INPUT_UID ? "compile-time constant input" : "compile-time constant output");
    }
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineSharedInputAndOutputTensor)
{
    expectFlatModesDecline(
        [](fb::GraphT& graph) {
            graph.nodes.at(0)->attributes.AsPointwiseAttributes()->out_0_tensor_uid = INPUT_UID;
        },
        "output uid equal to input uid");
}

TEST(TestMiopenUnaryActivationChecks, FlatModesAcceptElementCountsUpToInt32Max)
{
    expectFlatModes(true, {1, INT32_MAX_COUNT - 1}, Strides{1, 1}, Strides{1, 1});
    expectFlatModes(true, {1, INT32_MAX_COUNT}, Strides{1, 1}, Strides{1, 1});
}

TEST(TestMiopenUnaryActivationChecks, FlatModesDeclineElementCountsAboveInt32Max)
{
    expectFlatModes(false, {1, INT32_MAX_COUNT + 1}, Strides{1, 1}, Strides{1, 1});
    // Each extent fits, the product does not.
    expectFlatModes(false, {32768, 65536}, Strides{65536, 1}, Strides{65536, 1});
    expectFlatModes(false, {2, 1073741824}, Strides{1073741824, 1}, Strides{1073741824, 1});
    // Multiplying before the bound check would overflow int64_t.
    expectFlatModes(false,
                    {INT64_MAX_VALUE, INT64_MAX_VALUE},
                    Strides{INT64_MAX_VALUE, 1},
                    Strides{INT64_MAX_VALUE, 1});
}

TEST(TestMiopenUnaryActivationChecks, FlatElementCountIsCheckedProductOfDims)
{
    const auto countOf = [](const std::vector<int64_t>* dims) {
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(
            fb::CreateTensorAttributesDirect(builder, 1, "t", DataType::FLOAT, dims, dims));
        return unary_activation_applicability::checkedFlatElementCount(
            *flatbuffers::GetRoot<fb::TensorAttributes>(builder.GetBufferPointer()));
    };
    const std::vector<int64_t> dims = {2, 3, 4};
    EXPECT_EQ(countOf(&dims), 24);
    const std::vector<int64_t> limit = {1, INT32_MAX_COUNT};
    EXPECT_EQ(countOf(&limit), std::numeric_limits<int32_t>::max());
    EXPECT_THROW(countOf(nullptr), hipdnn_plugin_sdk::HipdnnPluginException);
}

// ============================================================================
// Ragged tensors and byte alignment
// ============================================================================

namespace
{

constexpr int64_t UNREFERENCED_UID = 99;

constexpr std::array<PointwiseMode, 2> ALIGNMENT_MODES
    = {PointwiseMode::RELU_FWD, PointwiseMode::ABS};
constexpr std::array<DataType, 2> ALIGNMENT_DATA_TYPES = {DataType::FLOAT, DataType::HALF};

flatbuffers::FlatBufferBuilder validUnaryGraph(PointwiseMode mode, DataType dataType)
{
    const Strides strides = {48, 16, 4, 1};
    return unaryGraph(mode, {1, 3, 4, 4}, strides, strides, dataType);
}

flatbuffers::FlatBufferBuilder
    withAlignment(const flatbuffers::FlatBufferBuilder& source, int64_t uid, int64_t alignment)
{
    return mutateGraph(source, [&](fb::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->alignment = alignment;
            }
        }
    });
}

// Marks the tensor `uid` ragged; a uid that is not in the graph adds an unreferenced tensor.
flatbuffers::FlatBufferBuilder withRaggedTensor(const flatbuffers::FlatBufferBuilder& source,
                                                int64_t uid)
{
    return mutateGraph(source, [&](fb::GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->uid == uid)
            {
                tensor->ragged_offset_tensor_uid = INPUT_UID;
                return;
            }
        }
        auto extra = std::make_unique<fb::TensorAttributesT>();
        extra->uid = uid;
        extra->name = "unreferenced";
        extra->data_type = DataType::FLOAT;
        extra->dims = {1};
        extra->strides = {1};
        extra->ragged_offset_tensor_uid = INPUT_UID;
        graph.tensors.push_back(std::move(extra));
    });
}

// Every mode, data type and operand gives `expected` for each alignment.
void expectAlignments(bool expected, const std::vector<int64_t>& alignments)
{
    for(const auto mode : ALIGNMENT_MODES)
    {
        for(const auto dataType : ALIGNMENT_DATA_TYPES)
        {
            for(const auto uid : {INPUT_UID, OUTPUT_UID})
            {
                for(const auto alignment : alignments)
                {
                    EXPECT_EQ(
                        isSupported(withAlignment(validUnaryGraph(mode, dataType), uid, alignment)),
                        expected)
                        << EnumNamePointwiseMode(mode) << " uid " << uid << " alignment "
                        << alignment;
                }
            }
        }
    }
}

} // namespace

TEST(TestMiopenUnaryActivationChecks, DeclinesRaggedTensor)
{
    for(const auto mode : ALIGNMENT_MODES)
    {
        for(const auto uid : {INPUT_UID, OUTPUT_UID, UNREFERENCED_UID})
        {
            EXPECT_FALSE(isSupported(withRaggedTensor(validUnaryGraph(mode, DataType::FLOAT), uid)))
                << EnumNamePointwiseMode(mode) << " uid " << uid;
        }
    }
}

TEST(TestMiopenUnaryActivationChecks, AcceptsAlignmentSixteenAndThirtyTwo)
{
    expectAlignments(true, {16, 32});
}

TEST(TestMiopenUnaryActivationChecks, DeclinesAlignmentBelowSixteen)
{
    expectAlignments(false, {8, 1});
}

TEST(TestMiopenUnaryActivationChecks, DeclinesNonMultipleAndNonPositiveAlignment)
{
    expectAlignments(false, {24, 0, -4});
}

TEST(TestMiopenUnaryActivationChecks, LogsDeclineReasonForMisalignedTensor)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    EXPECT_FALSE(isSupported(
        withAlignment(validUnaryGraph(PointwiseMode::RELU_FWD, DataType::FLOAT), OUTPUT_UID, 8)));

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Tensor uid 2"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "byte alignment 8"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "required 16 bytes"))
        << recorder.getRecordedLogsAsString();
}
