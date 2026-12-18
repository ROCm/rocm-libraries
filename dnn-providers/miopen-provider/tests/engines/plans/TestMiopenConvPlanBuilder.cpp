// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "MiopenApi.hpp"
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/MockGraph.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "common/ConvolutionCommon.hpp"
#include "common/MiopenTensorAlignmentTestUtils.hpp"
#include "engines/plans/MiopenConvBwdPlan.hpp"
#include "engines/plans/MiopenConvFwdPlan.hpp"
#include "engines/plans/MiopenConvPlanBuilder.hpp"
#include "engines/plans/MiopenConvWrwPlan.hpp"

using namespace miopen_plugin;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_test_sdk::utilities;

using test_conv_common::CONV_2D_W_DIMS;
using test_conv_common::CONV_2D_X_DIMS;
using test_conv_common::CONV_2D_Y_DIMS;
using test_conv_common::MIXED_LAYOUT_1D_DX_DIMS;
using test_conv_common::MIXED_LAYOUT_1D_DX_STRIDES;
using test_conv_common::MIXED_LAYOUT_1D_DY_DIMS;
using test_conv_common::MIXED_LAYOUT_1D_DY_STRIDES;
using test_conv_common::MIXED_LAYOUT_1D_W_DIMS;
using test_conv_common::MIXED_LAYOUT_1D_W_STRIDES;
using test_conv_common::MIXED_LAYOUT_2D_DATA_TYPE;
using test_conv_common::MIXED_LAYOUT_2D_DX_DIMS;
using test_conv_common::MIXED_LAYOUT_2D_DX_STRIDES;
using test_conv_common::MIXED_LAYOUT_2D_DY_DIMS;
using test_conv_common::MIXED_LAYOUT_2D_DY_STRIDES;
using test_conv_common::MIXED_LAYOUT_2D_W_DIMS;
using test_conv_common::MIXED_LAYOUT_2D_W_STRIDES;
using test_conv_common::packedStrides;

class TestMiopenConvPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _dummyHandle = std::make_unique<HipdnnMiopenHandle>();
    }

    MiopenConvPlanBuilder _planBuilder;
    std::unique_ptr<HipdnnMiopenHandle> _dummyHandle;
};

class TestGpuMiopenConvPlanBuilder : public TestMiopenConvPlanBuilder
{
protected:
    void SetUp() override
    {
        TestMiopenConvPlanBuilder::SetUp();
        // GTEST_SKIP() in the base only unwinds the base SetUp() frame; without this
        // guard, _handle would still be constructed and miopenCreate() would throw on
        // no-device, turning the intended skip into a fixture failure.
        if(IsSkipped())
        {
            return;
        }
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    void executePlan(const hipdnn_plugin_sdk::IPlan<HipdnnMiopenHandle>& plan,
                     const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph)
    {
        const size_t workspaceSize = plan.getWorkspaceSize(*_handle);
        const hipdnn_data_sdk::utilities::Workspace workspace(workspaceSize);

        std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;
        std::vector<std::unique_ptr<hipdnn_data_sdk::utilities::ITensor>> tensors;

        const auto& tensorMap = graph.getTensorMap();
        for(const auto& [uid, tensorAttrPtr] : tensorMap)
        {
            if(!tensorAttrPtr->virtual_())
            {
                const auto dims
                    = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                        tensorAttrPtr->dims());
                const auto strides
                    = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                        tensorAttrPtr->strides());

                auto tensor = hipdnn_test_sdk::detail::createTensor(
                    tensorAttrPtr->data_type(), dims, strides);

                deviceBuffers.push_back({tensorAttrPtr->uid(), tensor->rawDeviceData()});
                tensors.push_back(std::move(tensor));
            }
        }

        EXPECT_NO_THROW(plan.execute(*_handle,
                                     deviceBuffers.data(),
                                     static_cast<uint32_t>(deviceBuffers.size()),
                                     workspace.get()));
    }

    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

class TestGpuMiopenConvPlanBuilderShapes
    : public TestGpuMiopenConvPlanBuilder,
      public ::testing::WithParamInterface<test_conv_common::ConvTestCase>
{
protected:
    void buildAndExecute(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                         std::optional<size_t> workspaceLimit)
    {
        const MockEngineConfig mockEngineConfig;
        HipdnnMiopenSettings settings;
        if(workspaceLimit.has_value())
        {
            settings.setWorkspaceSizeLimit(*workspaceLimit);
        }
        HipdnnMiopenContext ctx;
        ctx.setExecutionSettings(settings);
        _planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx);
        executePlan(ctx.plan(), graph);
    }
};

static std::vector<test_conv_common::ConvTestCase> getWorkspaceRangeShapes()
{
    unsigned seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();
    return {
        // 1D (NCL) shapes. MIOpen has no 1D convolution, so the provider pads
        // these to 2D internally.
        {{1, 16, 16}, {1, 16, 1}, {0}, {0}, {1}, {1}, seed},
        {{1, 16, 16}, {1, 16, 3}, {1}, {1}, {1}, {1}, seed},
        {{2, 32, 16}, {4, 8, 3}, {1}, {1}, {2}, {2}, seed},
        {{1, 16, 16, 16}, {1, 16, 1, 1}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, seed},
        {{1, 16, 16, 16}, {1, 16, 3, 3}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, seed},
        {{1, 16, 16, 16}, {1, 16, 3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, seed},
        {{1, 16, 16, 16}, {1, 16, 3, 3}, {1, 1}, {1, 1}, {2, 2}, {1, 1}, seed},
        {{1, 16, 16, 16}, {1, 16, 3, 3}, {2, 2}, {2, 2}, {1, 1}, {2, 2}, seed},
        {{8, 16, 16, 16}, {1, 16, 1, 1}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, seed},
        {{1, 16, 16, 8}, {1, 16, 3, 3}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, seed},
    };
}

TEST_F(TestMiopenConvPlanBuilder, IsApplicableReturnsFalseForMultiNodeGraph)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(2));

    const bool applicable = _planBuilder.isApplicable(*_dummyHandle, mockGraph);
    EXPECT_FALSE(applicable);
}

TEST_F(TestMiopenConvPlanBuilder, IsApplicableReturnsFalseForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
    EXPECT_FALSE(applicable);
}

TEST_F(TestMiopenConvPlanBuilder, IsApplicableReturnsFalseForOverrideShapeEnabledGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph(
        {4, 4, 4, 4},
        {64, 16, 4, 1},
        {4, 4, 1, 1},
        {4, 1, 1, 1},
        {4, 4, 4, 4},
        {64, 16, 4, 1},
        {0, 0},
        {0, 0},
        {1, 1},
        {1, 1},
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        /*overrideShapeEnabled=*/true);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const bool applicable = _planBuilder.isApplicable(*_dummyHandle, graph);
    EXPECT_FALSE(applicable);
}

TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsTrueForSupportedGraph)
{
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_handle, graph);
        EXPECT_TRUE(applicable);
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_handle, graph);
        EXPECT_TRUE(applicable);
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const bool applicable = _planBuilder.isApplicable(*_handle, graph);
        EXPECT_TRUE(applicable);
    }
}

// ---------------------------------------------------------------------------------------------
// Forward, backward data and backward weights: graphs and decline helpers
// ---------------------------------------------------------------------------------------------

using ConvDataType = hipdnn_flatbuffers_sdk::data_objects::DataType;

enum class ConvKind
{
    FORWARD,
    DATA,
    WEIGHTS
};

constexpr std::array<ConvKind, 3> ALL_KINDS
    = {ConvKind::FORWARD, ConvKind::DATA, ConvKind::WEIGHTS};
constexpr std::array<ConvKind, 2> BACKWARD_KINDS = {ConvKind::DATA, ConvKind::WEIGHTS};

static const char* convKindName(ConvKind kind)
{
    if(kind == ConvKind::FORWARD)
    {
        return "forward";
    }
    if(kind == ConvKind::DATA)
    {
        return "backward data";
    }
    return "backward weights";
}

struct ConvTensor
{
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
};

// The tensors of a 2D convolution (unit stride, no padding, no dilation) in backward-data roles.
// Forward poses the same problem with x the shape of dx and y the shape of dy, backward weights
// with x the shape of dx and dw the shape of w.
struct ConvGraphSpec
{
    ConvTensor dy;
    ConvTensor w;
    ConvTensor dx;
    ConvDataType dataType = ConvDataType::FLOAT;
};

static ConvGraphSpec uniformPackedSpec(bool channelsLastLayout,
                                       ConvDataType dataType = ConvDataType::FLOAT)
{
    return {{CONV_2D_Y_DIMS, packedStrides(CONV_2D_Y_DIMS, channelsLastLayout)},
            {CONV_2D_W_DIMS, packedStrides(CONV_2D_W_DIMS, channelsLastLayout)},
            {CONV_2D_X_DIMS, packedStrides(CONV_2D_X_DIMS, channelsLastLayout)},
            dataType};
}

// dy and dx channels-first, w channels-last (the F15 2D bf16 shape).
static ConvGraphSpec mixedLayoutSpec()
{
    return {{MIXED_LAYOUT_2D_DY_DIMS, MIXED_LAYOUT_2D_DY_STRIDES},
            {MIXED_LAYOUT_2D_W_DIMS, MIXED_LAYOUT_2D_W_STRIDES},
            {MIXED_LAYOUT_2D_DX_DIMS, MIXED_LAYOUT_2D_DX_STRIDES},
            MIXED_LAYOUT_2D_DATA_TYPE};
}

// All channels-last, dx with padded rows.
static ConvGraphSpec channelsLastNonPackedSpec()
{
    ConvGraphSpec spec = uniformPackedSpec(/*channelsLastLayout=*/true);
    spec.dx.strides = {320, 1, 40, 4};
    return spec;
}

// All channels-first, dx with padded rows.
static ConvGraphSpec channelsFirstNonPackedSpec()
{
    ConvGraphSpec spec = uniformPackedSpec(/*channelsLastLayout=*/false);
    spec.dx.strides = {512, 128, 16, 1};
    return spec;
}

// A grouped convolution (2 groups: x has twice the channels of w) with dx padded rows, in
// channels-first.
static ConvGraphSpec groupedNonPackedSpec()
{
    const std::vector<int64_t> groupedWDims = {CONV_2D_W_DIMS[0], CONV_2D_X_DIMS[1] / 2, 3, 3};
    ConvGraphSpec spec = uniformPackedSpec(/*channelsLastLayout=*/false);
    spec.w = {groupedWDims, packedStrides(groupedWDims, /*channelsLastLayout=*/false)};
    spec.dx.strides = {512, 128, 16, 1};
    return spec;
}

// A 1x1 convolution on a [8, 16, 1, 1] channels-first input with a channels-last output, as
// PyTorch allocates it for such an input: the strides differ from the canonical ones only on the
// extent-1 dimensions, and all three are strictly in the channels-last order.
static ConvGraphSpec strictlyChannelsLastSpec()
{
    return {{{8, 4, 1, 1}, {4, 1, 4, 4}},
            {{4, 16, 1, 1}, {16, 1, 1, 1}},
            {{8, 16, 1, 1}, {16, 1, 1, 1}}};
}

// A single-channel 46341 x 46341 image as dy and dx (2,147,488,281 elements) with a 1x1 filter.
static ConvGraphSpec aboveSizeLimitSpec()
{
    const std::vector<int64_t> imageDims = {1, 1, 46341, 46341};
    const std::vector<int64_t> filterDims = {1, 1, 1, 1};

    return {{imageDims, packedStrides(imageDims, /*channelsLastLayout=*/false)},
            {filterDims, packedStrides(filterDims, /*channelsLastLayout=*/false)},
            {imageDims, packedStrides(imageDims, /*channelsLastLayout=*/false)},
            ConvDataType::HALF};
}

static flatbuffers::FlatBufferBuilder createGraph(ConvKind kind, const ConvGraphSpec& spec)
{
    const std::vector<int64_t> noPadding = {0, 0};
    const std::vector<int64_t> unitStep = {1, 1};

    // The three factories take the same arguments in the same order (x or dx, w or dw, y or dy).
    const auto build = [&](const auto& factory) {
        return factory(spec.dx.dims,
                       spec.dx.strides,
                       spec.w.dims,
                       spec.w.strides,
                       spec.dy.dims,
                       spec.dy.strides,
                       noPadding,
                       noPadding,
                       unitStep,
                       unitStep,
                       spec.dataType);
    };

    if(kind == ConvKind::FORWARD)
    {
        // The forward factory has one more defaulted parameter, so it is reached through a lambda.
        return build([](const auto&... args) {
            return hipdnn_test_sdk::utilities::createValidConvFwdGraph(args...);
        });
    }
    if(kind == ConvKind::DATA)
    {
        return build(hipdnn_test_sdk::utilities::createValidConvBwdGraph);
    }
    return build(hipdnn_test_sdk::utilities::createValidConvWrwGraph);
}

// The graph builders give all three tensors one data type; this sets them individually, in the
// order the tensors appear in the graph: x, w, y for forward, dy, w, dx for backward data and
// x, dy, dw for backward weights.
static void setConvTensorTypes(const flatbuffers::FlatBufferBuilder& builder,
                               ConvDataType firstType,
                               ConvDataType secondType,
                               ConvDataType thirdType)
{
    auto* mutableTensors
        = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer())
              ->mutable_tensors();
    EXPECT_TRUE(mutableTensors->GetMutableObject(0)->mutate_data_type(firstType));
    EXPECT_TRUE(mutableTensors->GetMutableObject(1)->mutate_data_type(secondType));
    EXPECT_TRUE(mutableTensors->GetMutableObject(2)->mutate_data_type(thirdType));
}

// True when MIOpen itself reports a solution for the graph. The decline tests only mean something
// when it does: otherwise MIOpen rejects the graph on its own and the provider's check is never
// exercised.
static bool
    miopenReportsSolution(ConvKind kind, const HipdnnMiopenHandle& handle, const IGraph& graph)
{
    try
    {
        size_t solutionCount = 0;
        if(kind == ConvKind::FORWARD)
        {
            const auto& attr
                = graph.getNodeWrapper(0)
                      .attributesAs<
                          hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();
            const ConvFwdParams params(attr, graph.getTensorMap());

            const auto status
                = miopenConvolutionForwardGetSolutionCount(handle.miopenHandle,
                                                           params.w().tensorDescriptor(),
                                                           params.x().tensorDescriptor(),
                                                           params.conv().convDescriptor(),
                                                           params.y().tensorDescriptor(),
                                                           &solutionCount);
            return status == miopenStatusSuccess && solutionCount != 0;
        }

        if(kind == ConvKind::DATA)
        {
            const auto& attr
                = graph.getNodeWrapper(0)
                      .attributesAs<
                          hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes>();
            const ConvBwdParams params(attr, graph.getTensorMap());

            const auto status
                = miopenConvolutionBackwardDataGetSolutionCount(handle.miopenHandle,
                                                                params.dy().tensorDescriptor(),
                                                                params.w().tensorDescriptor(),
                                                                params.conv().convDescriptor(),
                                                                params.dx().tensorDescriptor(),
                                                                &solutionCount);
            return status == miopenStatusSuccess && solutionCount != 0;
        }

        const auto& attr
            = graph.getNodeWrapper(0)
                  .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes>();
        const ConvWrwParams params(attr, graph.getTensorMap());

        const auto status
            = miopenConvolutionBackwardWeightsGetSolutionCount(handle.miopenHandle,
                                                               params.dy().tensorDescriptor(),
                                                               params.x().tensorDescriptor(),
                                                               params.conv().convDescriptor(),
                                                               params.dw().tensorDescriptor(),
                                                               &solutionCount);
        return status == miopenStatusSuccess && solutionCount != 0;
    }
    catch(const std::exception&)
    {
        return false;
    }
}

// The provider must decline a graph MIOpen would otherwise run. Skipped when MIOpen declines it
// by itself.
static void expectDeclined(const MiopenConvPlanBuilder& planBuilder,
                           const HipdnnMiopenHandle& handle,
                           ConvKind kind,
                           const flatbuffers::FlatBufferBuilder& builder)
{
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    if(!miopenReportsSolution(kind, handle, graph))
    {
        GTEST_SKIP() << "MIOpen already declines this graph by itself";
    }

    EXPECT_FALSE(planBuilder.isApplicable(handle, graph));
}

// The provider must keep a graph MIOpen offers a solution for. Skipped when MIOpen has none, so a
// MIOpen limitation is not reported as a provider failure.
static void expectApplicable(const MiopenConvPlanBuilder& planBuilder,
                             const HipdnnMiopenHandle& handle,
                             ConvKind kind,
                             const flatbuffers::FlatBufferBuilder& builder)
{
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    if(!miopenReportsSolution(kind, handle, graph))
    {
        GTEST_SKIP() << "MIOpen reports no solution for this graph";
    }

    EXPECT_TRUE(planBuilder.isApplicable(handle, graph));
}

// ---------------------------------------------------------------------------------------------
// Forward, backward data and backward weights
// ---------------------------------------------------------------------------------------------

// Controls: a uniform packed convolution (one data type, all tensors channels-first or all
// channels-last) stays applicable, for forward, backward data and backward weights.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsTrueForUniformPackedForwardTensors)
{
    // MIOpen offers no solution for some of these combinations on some architectures; such a
    // combination says nothing about the provider and is left out (the test is skipped only when
    // every combination is).
    size_t checkedCount = 0;

    for(const auto kind : ALL_KINDS)
    {
        for(const bool channelsLastLayout : {false, true})
        {
            for(const auto dataType :
                {ConvDataType::FLOAT, ConvDataType::HALF, ConvDataType::BFLOAT16})
            {
                SCOPED_TRACE(std::string(convKindName(kind)) + " "
                             + (channelsLastLayout ? "channels-last " : "channels-first ")
                             + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(dataType));

                const auto builder
                    = createGraph(kind, uniformPackedSpec(channelsLastLayout, dataType));
                const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
                    builder.GetBufferPointer(), builder.GetSize());

                if(!miopenReportsSolution(kind, *_handle, graph))
                {
                    continue;
                }

                ++checkedCount;
                EXPECT_TRUE(_planBuilder.isApplicable(*_handle, graph));
            }
        }
    }

    if(checkedCount == 0)
    {
        GTEST_SKIP() << "MIOpen reports no solution for any uniform packed graph";
    }
}

// ---------------------------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------------------------

// ALMIOPEN-3017: x channels-first, w channels-last, y channels-first (the F15 1D bf16 shape).
// MIOpen reports a solution and Find may pick a solver that computes this wrongly. A 1D graph, so
// it is built directly: the spec graphs are 2D.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForMixedLayoutForward)
{
    expectDeclined(_planBuilder,
                   *_handle,
                   ConvKind::FORWARD,
                   hipdnn_test_sdk::utilities::createValidConvFwdGraph(
                       MIXED_LAYOUT_1D_DX_DIMS,
                       MIXED_LAYOUT_1D_DX_STRIDES,
                       MIXED_LAYOUT_1D_W_DIMS,
                       MIXED_LAYOUT_1D_W_STRIDES,
                       MIXED_LAYOUT_1D_DY_DIMS,
                       MIXED_LAYOUT_1D_DY_STRIDES,
                       {0},
                       {0},
                       {1},
                       {1},
                       hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16));
}

// ALMIOPEN-3018: a grouped convolution with x padded rows (strides keep the channels-first order,
// so the layout is uniform) next to packed w and y.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForNonPackedGroupedForward)
{
    expectDeclined(_planBuilder,
                   *_handle,
                   ConvKind::FORWARD,
                   createGraph(ConvKind::FORWARD, groupedNonPackedSpec()));
}

// An ungrouped 2D convolution with x padded rows stays applicable in either layout: MIOpen
// computes it correctly.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsTrueForNonPackedUngroupedForward)
{
    for(const auto& spec : {channelsFirstNonPackedSpec(), channelsLastNonPackedSpec()})
    {
        expectApplicable(
            _planBuilder, *_handle, ConvKind::FORWARD, createGraph(ConvKind::FORWARD, spec));
    }
}

// Packed tensors strictly in one layout stay applicable for forward even though their extent-1
// strides are not the canonical ones.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsTrueForStrictlyOneLayoutForward)
{
    expectApplicable(_planBuilder,
                     *_handle,
                     ConvKind::FORWARD,
                     createGraph(ConvKind::FORWARD, strictlyChannelsLastSpec()));
}

// ALMIOPEN-3015: x and w HALF with y FLOAT, layouts uniform and packed. MIOpen reports a solution
// and then fails at execution or returns garbage.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForMixedDataTypeForward)
{
    const auto builder = createGraph(
        ConvKind::FORWARD, uniformPackedSpec(/*channelsLastLayout=*/false, ConvDataType::HALF));
    setConvTensorTypes(builder, ConvDataType::HALF, ConvDataType::HALF, ConvDataType::FLOAT);

    expectDeclined(_planBuilder, *_handle, ConvKind::FORWARD, builder);
}

// ---------------------------------------------------------------------------------------------
// Backward data and backward weights
// ---------------------------------------------------------------------------------------------

// ALMIOPEN-3299: dy and dx channels-first, w channels-last. MIOpen reports a solution and returns
// wrong output. Posed as backward data and as backward weights.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForMixedLayoutBackwardData)
{
    for(const auto kind : BACKWARD_KINDS)
    {
        SCOPED_TRACE(convKindName(kind));
        expectDeclined(_planBuilder, *_handle, kind, createGraph(kind, mixedLayoutSpec()));
    }
}

// ALMIOPEN-3301: channels-last tensors with padded rows (the layout stays uniform). MIOpen
// returns wrong output, up to 1e38, infinities and NaN. Posed as backward data and as backward
// weights.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForNonPackedChannelsLastBackwardData)
{
    for(const auto kind : BACKWARD_KINDS)
    {
        SCOPED_TRACE(convKindName(kind));
        expectDeclined(
            _planBuilder, *_handle, kind, createGraph(kind, channelsLastNonPackedSpec()));
    }
}

// Channels-first tensors with padded rows stay applicable: MIOpen computes them correctly. Posed
// as backward data and as backward weights.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsTrueForNonPackedChannelsFirstBackwardData)
{
    for(const auto kind : BACKWARD_KINDS)
    {
        SCOPED_TRACE(convKindName(kind));
        expectApplicable(
            _planBuilder, *_handle, kind, createGraph(kind, channelsFirstNonPackedSpec()));
    }
}

// ALMIOPEN-3303: the first two tensors HALF and the last FLOAT, layouts uniform and packed. MIOpen
// reports a solution and then fails at execution or returns garbage. The tensors are in the order
// of the graph: dy, w, dx for backward data and x, dy, dw for backward weights.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForMixedDataTypeBackwardData)
{
    for(const auto kind : BACKWARD_KINDS)
    {
        SCOPED_TRACE(convKindName(kind));
        const auto builder = createGraph(
            kind, uniformPackedSpec(/*channelsLastLayout=*/false, ConvDataType::HALF));
        setConvTensorTypes(builder, ConvDataType::HALF, ConvDataType::HALF, ConvDataType::FLOAT);

        expectDeclined(_planBuilder, *_handle, kind, builder);
    }
}

// ALMIOPEN-3814 (forward: x and y) and ALMIOPEN-3306 (backward data: dy and dx) of 2,147,488,281
// elements. MIOpen offers a solver that faults during Find or execution. Descriptor creation
// allocates nothing, so the graph is cheap to build.
TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForForwardAboveSizeLimit)
{
    expectDeclined(_planBuilder,
                   *_handle,
                   ConvKind::FORWARD,
                   createGraph(ConvKind::FORWARD, aboveSizeLimitSpec()));
}

TEST_F(TestGpuMiopenConvPlanBuilder, IsApplicableReturnsFalseForBackwardDataAboveSizeLimit)

{
    expectDeclined(
        _planBuilder, *_handle, ConvKind::DATA, createGraph(ConvKind::DATA, aboveSizeLimitSpec()));
}

TEST_F(TestMiopenConvPlanBuilder, GetWorkspaceSizeThrowsForMultiNodeGraph)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(2));

    const HipdnnMiopenSettings settings;
    EXPECT_THROW(_planBuilder.getMaxWorkspaceSize(*_dummyHandle, mockGraph, settings),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestMiopenConvPlanBuilder, GetWorkspaceSizeRangeThrowsForMultiNodeGraph)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(2));

    EXPECT_THROW(_planBuilder.getWorkspaceSizeRange(*_dummyHandle, mockGraph),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestMiopenConvPlanBuilder, GetWorkspaceSizeThrowsForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const HipdnnMiopenSettings settings;
    EXPECT_THROW(_planBuilder.getMaxWorkspaceSize(*_dummyHandle, graph, settings),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestMiopenConvPlanBuilder, GetWorkspaceSizeRangeThrowsForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    EXPECT_THROW(_planBuilder.getWorkspaceSizeRange(*_dummyHandle, graph),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetWorkspaceSizeReturnsValueForSupportedGraph)
{
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const HipdnnMiopenSettings settings;
        EXPECT_NO_THROW(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings));
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const HipdnnMiopenSettings settings;
        EXPECT_NO_THROW(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings));
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());

        const HipdnnMiopenSettings settings;
        EXPECT_NO_THROW(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings));
    }
}

TEST_F(TestMiopenConvPlanBuilder, BuildPlanThrowsForMultiNodeGraph)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(2));
    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;

    EXPECT_THROW(_planBuilder.buildPlan(*_dummyHandle, mockGraph, mockEngineConfig, ctx),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_FALSE(ctx.hasValidPlan());
}

TEST_F(TestMiopenConvPlanBuilder, BuildPlanThrowsForUnsupportedGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;

    EXPECT_THROW(_planBuilder.buildPlan(*_dummyHandle, graph, mockEngineConfig, ctx),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_FALSE(ctx.hasValidPlan());
}

TEST_F(TestMiopenConvPlanBuilder, IsApplicableReturnsFalseForUnsupportedComputeType)
{
    const flatbuffers::FlatBufferBuilder builder
        = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();

    auto mutableGraph
        = hipdnn_flatbuffers_sdk::data_objects::GetMutableGraph(builder.GetBufferPointer());
    mutableGraph->mutable_nodes()->GetMutableObject(0)->mutate_compute_data_type(
        hipdnn_flatbuffers_sdk::data_objects::DataType::HALF);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph));
}

TEST_F(TestGpuMiopenConvPlanBuilder, BuildPlanCreatesValidPlanForSupportedGraph)
{
    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const MockEngineConfig mockEngineConfig;
        HipdnnMiopenContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const MockEngineConfig mockEngineConfig;
        HipdnnMiopenContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }

    {
        const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            builder.GetBufferPointer(), builder.GetSize());
        const MockEngineConfig mockEngineConfig;
        HipdnnMiopenContext ctx;

        EXPECT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
        EXPECT_TRUE(ctx.hasValidPlan());
    }
}

TEST_F(TestGpuMiopenConvPlanBuilder, ActualWorkspaceSizeIsWithinRangeFwd)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;
    _planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx);

    const size_t actualWorkspace = ctx.plan().getWorkspaceSize(*_handle);

    EXPECT_GE(actualWorkspace, range.min);
    EXPECT_LE(actualWorkspace, range.max);
}

TEST_F(TestGpuMiopenConvPlanBuilder, ActualWorkspaceSizeIsWithinRangeBwd)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;
    _planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx);

    const size_t actualWorkspace = ctx.plan().getWorkspaceSize(*_handle);

    EXPECT_GE(actualWorkspace, range.min);
    EXPECT_LE(actualWorkspace, range.max);
}

TEST_F(TestGpuMiopenConvPlanBuilder, ActualWorkspaceSizeIsWithinRangeWrw)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;
    _planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx);

    const size_t actualWorkspace = ctx.plan().getWorkspaceSize(*_handle);

    EXPECT_GE(actualWorkspace, range.min);
    EXPECT_LE(actualWorkspace, range.max);
}

TEST_P(TestGpuMiopenConvPlanBuilderShapes, WorkspaceRangeIsConsistentAndExecutableFwd)
{
    const auto& tc = GetParam();
    const auto xStrides = hipdnn_data_sdk::utilities::generateStrides(tc.xDims);
    const auto wStrides = hipdnn_data_sdk::utilities::generateStrides(tc.wDims);
    const auto yStrides = hipdnn_data_sdk::utilities::generateStrides(tc.yDims);

    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph(tc.xDims,
                                                                             xStrides,
                                                                             tc.wDims,
                                                                             wStrides,
                                                                             tc.yDims,
                                                                             yStrides,
                                                                             tc.convPrePadding,
                                                                             tc.convPostPadding,
                                                                             tc.convStride,
                                                                             tc.convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);
    EXPECT_LE(range.min, range.max);

    buildAndExecute(graph, std::nullopt);
    buildAndExecute(graph, range.min);
    buildAndExecute(graph, range.max);
}

TEST_P(TestGpuMiopenConvPlanBuilderShapes, WorkspaceRangeIsConsistentAndExecutableBwd)
{
    const auto& tc = GetParam();
    const auto dxStrides = hipdnn_data_sdk::utilities::generateStrides(tc.xDims);
    const auto wStrides = hipdnn_data_sdk::utilities::generateStrides(tc.wDims);
    const auto dyStrides = hipdnn_data_sdk::utilities::generateStrides(tc.yDims);

    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(tc.xDims,
                                                                             dxStrides,
                                                                             tc.wDims,
                                                                             wStrides,
                                                                             tc.yDims,
                                                                             dyStrides,
                                                                             tc.convPrePadding,
                                                                             tc.convPostPadding,
                                                                             tc.convStride,
                                                                             tc.convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);
    EXPECT_LE(range.min, range.max);

    buildAndExecute(graph, std::nullopt);
    buildAndExecute(graph, range.min);
    buildAndExecute(graph, range.max);
}

TEST_P(TestGpuMiopenConvPlanBuilderShapes, WorkspaceRangeIsConsistentAndExecutableWrw)
{
    const auto& tc = GetParam();
    const auto xStrides = hipdnn_data_sdk::utilities::generateStrides(tc.xDims);
    const auto dwStrides = hipdnn_data_sdk::utilities::generateStrides(tc.wDims);
    const auto dyStrides = hipdnn_data_sdk::utilities::generateStrides(tc.yDims);

    const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph(tc.xDims,
                                                                             xStrides,
                                                                             tc.wDims,
                                                                             dwStrides,
                                                                             tc.yDims,
                                                                             dyStrides,
                                                                             tc.convPrePadding,
                                                                             tc.convPostPadding,
                                                                             tc.convStride,
                                                                             tc.convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);
    EXPECT_LE(range.min, range.max);

    buildAndExecute(graph, std::nullopt);
    buildAndExecute(graph, range.min);
    buildAndExecute(graph, range.max);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuMiopenConvPlanBuilderShapes,
                         ::testing::ValuesIn(getWorkspaceRangeShapes()));

TEST_F(TestGpuMiopenConvPlanBuilder, GetCustomKnobsReturnsWorkspaceSizeLimitKnob)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    auto customKnobs = _planBuilder.getCustomKnobs(*_handle, graph);
    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    const auto workspaceKnobIt
        = std::find_if(customKnobs.begin(),
                       customKnobs.end(),
                       [](const hipdnn_flatbuffers_sdk::data_objects::KnobT& knob) {
                           return knob.knob_id == hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME;
                       });

    ASSERT_NE(workspaceKnobIt, customKnobs.end());

    const auto& workspaceKnob = *workspaceKnobIt;
    EXPECT_EQ(workspaceKnob.description, "Workspace size limit in bytes");

    // Check default value (should be max)
    ASSERT_TRUE(workspaceKnob.default_value.AsIntValue() != nullptr);
    EXPECT_EQ(workspaceKnob.default_value.AsIntValue()->value, static_cast<int64_t>(range.max));

    // Check constraint
    ASSERT_TRUE(workspaceKnob.constraint.AsIntConstraint() != nullptr);
    const auto& constraint = *workspaceKnob.constraint.AsIntConstraint();
    EXPECT_EQ(constraint.min_value, static_cast<int64_t>(range.min));
    EXPECT_EQ(constraint.max_value, static_cast<int64_t>(range.max));
    EXPECT_EQ(constraint.step, 1);
}

TEST_F(TestMiopenConvPlanBuilder, GetCustomKnobsReturnsEmptyWhenNotApplicable)
{
    const MockGraph mockGraph;
    EXPECT_CALL(mockGraph, nodeCount()).WillRepeatedly(::testing::Return(0));

    const auto customKnobs = _planBuilder.getCustomKnobs(*_dummyHandle, mockGraph);

    EXPECT_TRUE(customKnobs.empty());
}

TEST_F(TestGpuMiopenConvPlanBuilder,
       InitializeExecutionSettingsThrowsOnInvalidWorkspaceSizeLimitKnobType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto stringValueOffset = configBuilder.CreateString("invalid_value");
    const auto knobValue
        = hipdnn_flatbuffers_sdk::data_objects::CreateStringValue(configBuilder, stringValueOffset);
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::StringValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_THROW(
        _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, executionSettings),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsThrowsOnNegativeWorkspaceSizeLimit)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto knobValue = hipdnn_flatbuffers_sdk::data_objects::CreateIntValue(configBuilder, -1);
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_THROW(
        _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, executionSettings),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuMiopenConvPlanBuilder,
       InitializeExecutionSettingsThrowsOnWorkspaceSizeLimitBelowRange)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    // Skip if min is 0 (already tested in BuildPlanThrowsOnNegativeWorkspaceSizeLimit)
    if(range.min == 0)
    {
        GTEST_SKIP() << "Skipping below-range test when min is 0";
    }

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto knobValue = hipdnn_flatbuffers_sdk::data_objects::CreateIntValue(
        configBuilder, static_cast<int64_t>(range.min) - 1);
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_THROW(
        _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, executionSettings),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuMiopenConvPlanBuilder,
       InitializeExecutionSettingsThrowsOnWorkspaceSizeLimitAboveRange)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    if(range.max >= std::numeric_limits<int64_t>::max())
    {
        GTEST_SKIP() << "Skipping above-range test when max >= INT64_MAX";
    }

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto knobValue = hipdnn_flatbuffers_sdk::data_objects::CreateIntValue(
        configBuilder, static_cast<int64_t>(range.max) + 1);
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_THROW(
        _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, executionSettings),
        hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsSetsWorkspaceSizeLimit)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);
    const auto testWorkspaceSize = range.min + ((range.max - range.min) / 2);

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto knobValue = hipdnn_flatbuffers_sdk::data_objects::CreateIntValue(
        configBuilder, static_cast<int64_t>(testWorkspaceSize));
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_NO_THROW(_planBuilder.initializeExecutionSettings(
        *_handle, graph, configWrapper, executionSettings));

    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;
    ctx.setExecutionSettings(executionSettings);

    EXPECT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
    auto workspaceLimit = executionSettings.workspaceSizeLimit();
    ASSERT_TRUE(workspaceLimit.has_value());
    if(workspaceLimit.has_value())
    {
        EXPECT_EQ(*workspaceLimit, testWorkspaceSize);
    }
}

TEST_F(TestGpuMiopenConvPlanBuilder,
       InitializeExecutionSettingsDefaultsWorkspaceSizeLimitWhenNoKnob)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, 0);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings executionSettings;
    EXPECT_NO_THROW(_planBuilder.initializeExecutionSettings(
        *_handle, graph, configWrapper, executionSettings));

    const MockEngineConfig mockEngineConfig;
    HipdnnMiopenContext ctx;
    ctx.setExecutionSettings(executionSettings);

    EXPECT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, mockEngineConfig, ctx));
    EXPECT_FALSE(executionSettings.workspaceSizeLimit().has_value());
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsSetsDefaultWorkspaceSize)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, 0);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings settings;
    _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, settings);

    ASSERT_TRUE(settings.defaultWorkspaceSize().has_value());

    const HipdnnMiopenSettings freshSettings;
    const auto expected = _planBuilder.getMaxWorkspaceSize(*_handle, graph, freshSettings);

    // NOLINTNEXTLINE(bugprone-unchecked-optional-access,-warnings-as-errors)
    EXPECT_EQ(settings.defaultWorkspaceSize().value(), expected);
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsSetDefaultWhenLimitIsSet)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto range = _planBuilder.getWorkspaceSizeRange(*_handle, graph);

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto knobIdOffset = configBuilder.CreateString("global.workspace_size_limit");
    const auto knobValue = hipdnn_flatbuffers_sdk::data_objects::CreateIntValue(
        configBuilder, static_cast<int64_t>(range.max));
    hipdnn_flatbuffers_sdk::data_objects::KnobSettingBuilder knobSettingBuilder(configBuilder);
    knobSettingBuilder.add_knob_id(knobIdOffset);
    knobSettingBuilder.add_value_type(hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue);
    knobSettingBuilder.add_value(knobValue.Union());
    const auto knobSetting = knobSettingBuilder.Finish();

    std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::KnobSetting>> knobsVector;
    knobsVector.push_back(knobSetting);
    const auto knobs = configBuilder.CreateVector(knobsVector);

    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, knobs);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings settings;
    _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, settings);

    EXPECT_TRUE(settings.defaultWorkspaceSize().has_value());
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeReturnsCachedDefault)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const size_t cachedValue = 42;
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(cachedValue);

    const auto result = _planBuilder.getMaxWorkspaceSize(*_handle, graph, settings);
    EXPECT_EQ(result, cachedValue);
}

// fp32 N64 C256 56x56, 3x3 forward. On gfx90a the default query reports a workspace far below the
// range max for this problem. These tests only query MIOpen: no device memory and no Find.
static flatbuffers::FlatBufferBuilder createLargeConvFwdGraph()
{
    return hipdnn_test_sdk::utilities::createValidConvFwdGraph({64, 256, 56, 56},
                                                               {802816, 3136, 56, 1},
                                                               {256, 256, 3, 3},
                                                               {2304, 9, 3, 1},
                                                               {64, 256, 56, 56},
                                                               {802816, 3136, 56, 1},
                                                               {1, 1},
                                                               {1, 1},
                                                               {1, 1},
                                                               {1, 1});
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeIsRangeMaxWhenBenchmarking)
{
    const auto builder = createLargeConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    if(_planBuilder.getMaxWorkspaceSize(*_handle, graph, HipdnnMiopenSettings{})
       == _planBuilder.getWorkspaceSizeRange(*_handle, graph).max)
    {
        GTEST_SKIP() << "The default workspace already equals the range max here, so there is "
                        "nothing for benchmarking to change";
    }

    HipdnnMiopenSettings settings;
    settings.setBenchmarkingEnabled(true);

    EXPECT_EQ(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings),
              _planBuilder.getWorkspaceSizeRange(*_handle, graph).max);
}

// Without benchmarking the builder keeps reporting what MIOpen reports for the problem.
TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeWithoutBenchmarkingIsTheMiopenDefault)
{
    const auto builder = createLargeConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& attributes
        = graph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();
    const ConvFwdParams params(attributes, graph.getTensorMap(), /*deterministicEnabled=*/false);
    size_t expected = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(_handle->miopenHandle,
                                                       params.w().tensorDescriptor(),
                                                       params.x().tensorDescriptor(),
                                                       params.conv().convDescriptor(),
                                                       params.y().tensorDescriptor(),
                                                       &expected),
              miopenStatusSuccess);

    EXPECT_EQ(_planBuilder.getMaxWorkspaceSize(*_handle, graph, HipdnnMiopenSettings{}), expected);
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeHonorsLimitWhenBenchmarking)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    HipdnnMiopenSettings settings;
    settings.setBenchmarkingEnabled(true);
    settings.setWorkspaceSizeLimit(1);

    EXPECT_EQ(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings), 1u);
}

TEST_F(TestGpuMiopenConvPlanBuilder, DefaultWorkspaceSizeIsRangeMaxWhenBenchmarking)
{
    const auto builder = createLargeConvFwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    if(_planBuilder.getMaxWorkspaceSize(*_handle, graph, HipdnnMiopenSettings{})
       == _planBuilder.getWorkspaceSizeRange(*_handle, graph).max)
    {
        GTEST_SKIP() << "The default workspace already equals the range max here, so there is "
                        "nothing for benchmarking to change";
    }

    flatbuffers::FlatBufferBuilder configBuilder;
    configBuilder.Finish(
        hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, 0));
    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings settings;
    settings.setBenchmarkingEnabled(true);
    _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, settings);

    ASSERT_TRUE(settings.defaultWorkspaceSize().has_value());
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access,-warnings-as-errors)
    EXPECT_EQ(*settings.defaultWorkspaceSize(),
              _planBuilder.getWorkspaceSizeRange(*_handle, graph).max);
}

TEST(TestHipdnnMiopenSettings, SelectedWorkspaceSizeReturnsZeroWhenNothingSet)
{
    const HipdnnMiopenSettings settings;
    EXPECT_EQ(settings.selectedWorkspaceSize(), 0u);
}

TEST(TestHipdnnMiopenSettings, SelectedWorkspaceSizeReturnsDefaultWhenOnlyDefaultSet)
{
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(1024);
    EXPECT_EQ(settings.selectedWorkspaceSize(), 1024u);
}

TEST(TestHipdnnMiopenSettings, SelectedWorkspaceSizeReturnsLimitWhenOnlyLimitSet)
{
    HipdnnMiopenSettings settings;
    settings.setWorkspaceSizeLimit(512);
    EXPECT_EQ(settings.selectedWorkspaceSize(), 512u);
}

TEST(TestHipdnnMiopenSettings, SelectedWorkspaceSizeReturnsLimitWhenBothSet)
{
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(1024);
    settings.setWorkspaceSizeLimit(512);
    EXPECT_EQ(settings.selectedWorkspaceSize(), 512u);
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsSetsDefaultWorkspaceSizeBwd)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, 0);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings settings;
    _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, settings);

    ASSERT_TRUE(settings.defaultWorkspaceSize().has_value());

    const HipdnnMiopenSettings freshSettings;
    const auto expected = _planBuilder.getMaxWorkspaceSize(*_handle, graph, freshSettings);

    // NOLINTNEXTLINE(bugprone-unchecked-optional-access,-warnings-as-errors)
    EXPECT_EQ(settings.defaultWorkspaceSize().value(), expected);
}

TEST_F(TestGpuMiopenConvPlanBuilder, InitializeExecutionSettingsSetsDefaultWorkspaceSizeWrw)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    flatbuffers::FlatBufferBuilder configBuilder;
    const auto engineConfig
        = hipdnn_flatbuffers_sdk::data_objects::CreateEngineConfig(configBuilder, 1, 0);
    configBuilder.Finish(engineConfig);

    auto buffer = configBuilder.Release();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper configWrapper(
        buffer.data(), buffer.size());

    HipdnnMiopenSettings settings;
    _planBuilder.initializeExecutionSettings(*_handle, graph, configWrapper, settings);

    ASSERT_TRUE(settings.defaultWorkspaceSize().has_value());

    const HipdnnMiopenSettings freshSettings;
    const auto expected = _planBuilder.getMaxWorkspaceSize(*_handle, graph, freshSettings);

    // NOLINTNEXTLINE(bugprone-unchecked-optional-access,-warnings-as-errors)
    EXPECT_EQ(settings.defaultWorkspaceSize().value(), expected);
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeReturnsCachedDefaultBwd)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const size_t cachedValue = 42;
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(cachedValue);

    const auto result = _planBuilder.getMaxWorkspaceSize(*_handle, graph, settings);
    EXPECT_EQ(result, cachedValue);
}

TEST_F(TestGpuMiopenConvPlanBuilder, GetMaxWorkspaceSizeReturnsCachedDefaultWrw)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvWrwGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const size_t cachedValue = 42;
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(cachedValue);

    const auto result = _planBuilder.getMaxWorkspaceSize(*_handle, graph, settings);
    EXPECT_EQ(result, cachedValue);
}

// The handle-free checks of isApplicable, runnable without a device.
namespace
{

bool isConvGraphApplicable(const flatbuffers::FlatBufferBuilder& builder)
{
    const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
    return MiopenConvPlanBuilder::isGraphApplicable(graph);
}

flatbuffers::FlatBufferBuilder convFwdGraphWithPassByValueTensor(const std::string& tensorName)
{
    return mutateGraph(createValidConvFwdGraph(),
                       [&](hipdnn_flatbuffers_sdk::data_objects::GraphT& graph) {
                           for(const auto& tensor : graph.tensors)
                           {
                               if(tensor->name == tensorName)
                               {
                                   tensor->is_runtime_pass_by_value = true;
                               }
                           }
                       });
}

} // namespace

TEST(TestMiopenConvPlanBuilderGraphApplicability, AcceptsLegalGraphs)
{
    EXPECT_TRUE(isConvGraphApplicable(createValidConvFwdGraph()));
    EXPECT_TRUE(isConvGraphApplicable(createValidConvBwdGraph()));
    EXPECT_TRUE(isConvGraphApplicable(createValidConvWrwGraph()));
}

TEST(TestMiopenConvPlanBuilderGraphApplicability, DeclinesPassByValueTensor)
{
    for(const char* name : {"x", "w", "y"})
    {
        const auto builder = convFwdGraphWithPassByValueTensor(name);
        EXPECT_FALSE(isConvGraphApplicable(builder)) << name;
    }
}

// isApplicable must apply the handle-free checks before consulting the device.
TEST_F(TestMiopenConvPlanBuilder, IsApplicableDeclinesPassByValueTensor)
{
    for(const char* name : {"x", "w", "y"})
    {
        const auto builder = convFwdGraphWithPassByValueTensor(name);
        const GraphWrapper graph(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(_planBuilder.isApplicable(*_dummyHandle, graph)) << name;
    }
}

// Tensor ragged and byte-alignment applicability of the convolution builder, runnable without a
// device.
namespace
{

using GraphT = hipdnn_flatbuffers_sdk::data_objects::GraphT;

using test_tensor_alignment_common::withDeviceTensorAlignment;
using test_tensor_alignment_common::withUnreferencedRaggedTensor;

flatbuffers::FlatBufferBuilder withHalfTensors(const flatbuffers::FlatBufferBuilder& source)
{
    return mutateGraph(source, [](GraphT& graph) {
        for(const auto& tensor : graph.tensors)
        {
            tensor->data_type = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
        }
    });
}

struct NamedConvGraph
{
    std::string name;
    flatbuffers::FlatBufferBuilder builder;
};

// Fwd, Bwd and Wrw graphs on FLOAT and HALF tensors (the node compute type stays FLOAT).
std::vector<NamedConvGraph> allConvGraphs()
{
    std::vector<NamedConvGraph> graphs;
    graphs.push_back({"fwdFloat", createValidConvFwdGraph()});
    graphs.push_back({"bwdFloat", createValidConvBwdGraph()});
    graphs.push_back({"wrwFloat", createValidConvWrwGraph()});
    graphs.push_back({"fwdHalf", withHalfTensors(createValidConvFwdGraph())});
    graphs.push_back({"bwdHalf", withHalfTensors(createValidConvBwdGraph())});
    graphs.push_back({"wrwHalf", withHalfTensors(createValidConvWrwGraph())});
    return graphs;
}

} // namespace

TEST(TestMiopenConvPlanBuilderGraphApplicability, DeclinesRaggedTensor)
{
    for(const auto& graph : allConvGraphs())
    {
        ASSERT_TRUE(isConvGraphApplicable(graph.builder)) << graph.name;
        EXPECT_FALSE(
            isConvGraphApplicable(makeGraphWithRaggedTensor(graph.builder.GetBufferPointer())))
            << graph.name;
        EXPECT_FALSE(isConvGraphApplicable(withUnreferencedRaggedTensor(graph.builder)))
            << graph.name;
    }
}

TEST(TestMiopenConvPlanBuilderGraphApplicability, AcceptsAlignmentFourAndEight)
{
    for(const auto& graph : allConvGraphs())
    {
        for(const int64_t alignment : {int64_t{4}, int64_t{8}, int64_t{16}})
        {
            EXPECT_TRUE(isConvGraphApplicable(
                makeGraphWithTensorAlignment(graph.builder.GetBufferPointer(), alignment)))
                << graph.name << " alignment " << alignment;
            EXPECT_TRUE(isConvGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
        }
    }
}

TEST(TestMiopenConvPlanBuilderGraphApplicability, DeclinesAlignmentBelowFour)
{
    for(const auto& graph : allConvGraphs())
    {
        for(const int64_t alignment : {int64_t{2}, int64_t{1}})
        {
            EXPECT_FALSE(isConvGraphApplicable(
                makeGraphWithTensorAlignment(graph.builder.GetBufferPointer(), alignment)))
                << graph.name << " alignment " << alignment;
            EXPECT_FALSE(isConvGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
        }
    }
}

TEST(TestMiopenConvPlanBuilderGraphApplicability, DeclinesNonMultipleAndNonPositiveAlignment)
{
    for(const auto& graph : allConvGraphs())
    {
        for(const int64_t alignment : {int64_t{6}, int64_t{0}, int64_t{-4}})
        {
            EXPECT_FALSE(isConvGraphApplicable(
                makeGraphWithTensorAlignment(graph.builder.GetBufferPointer(), alignment)))
                << graph.name << " alignment " << alignment;
            EXPECT_FALSE(isConvGraphApplicable(withDeviceTensorAlignment(graph.builder, alignment)))
                << graph.name << " all tensors alignment " << alignment;
        }
    }
}

TEST(TestMiopenConvPlanBuilderGraphApplicability, LogsDeclineReasonForMisalignedTensor)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const auto misaligned = makeGraphWithTensorAlignment(createValidConvFwdGraph(), 2);
    EXPECT_FALSE(isConvGraphApplicable(misaligned));

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Convolution plan builder: "))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "Tensor uid 1 byte alignment 2"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "required 4 bytes"))
        << recorder.getRecordedLogsAsString();
}

// A non-convolution node is declined by the node attribute guard before any tensor check runs.
TEST(TestMiopenConvPlanBuilderGraphApplicability, NonConvGraphDeclinesWithoutLoggingAlignmentError)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const auto batchnorm = makeGraphWithTensorAlignment(createValidBatchnormInferenceGraph(), 1);
    EXPECT_FALSE(isConvGraphApplicable(batchnorm));

    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO, "Convolution plan builder is not applicable for this node attribute type"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining("byte alignment")) << recorder.getRecordedLogsAsString();
}
