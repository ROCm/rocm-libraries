// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include "common/ConvFwdBiasResAddActivTestUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"

using namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability;
using namespace test_common;

using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::strideOrderNhwc;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;

namespace
{

void expectDeclined(const ConvFwdBiasResAddActivGraphSpec& spec,
                    const std::string& expectedSubstring = "")
{
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    EXPECT_FALSE(isSupported(graph));
    try
    {
        static_cast<void>(resolve(graph));
        FAIL() << "Expected HipdnnPluginException";
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        if(!expectedSubstring.empty())
        {
            EXPECT_NE(e.getMessage().find(expectedSubstring), std::string::npos)
                << "Actual message: " << e.getMessage();
        }
    }
}

flatbuffers::FlatBufferBuilder createFiveNodeGraph()
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;
    const ConvFwdBiasResAddActivGraphSpec spec;
    flatbuffers::FlatBufferBuilder builder;

    const TensorSpec extraOut{9, "y2", DataType::HALF, {1, 4, 2, 2, 2}};
    TensorSpec yVirtual = spec.y;
    yVirtual.isVirtual = true;

    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors = {
        buildTensorAttr(builder, spec.x),
        buildTensorAttr(builder, spec.w),
        buildTensorAttr(builder, spec.convY),
        buildTensorAttr(builder, spec.z),
        buildTensorAttr(builder, spec.bias),
        buildTensorAttr(builder, spec.t1),
        buildTensorAttr(builder, spec.t2),
        buildTensorAttr(builder, yVirtual),
        buildTensorAttr(builder, extraOut),
    };

    const auto convAttr = CreateConvolutionFwdAttributesDirect(builder,
                                                               spec.x.uid,
                                                               spec.w.uid,
                                                               spec.convY.uid,
                                                               &spec.prePadding,
                                                               &spec.postPadding,
                                                               &spec.stride,
                                                               &spec.dilation,
                                                               spec.convMode);
    const auto add1Attr = CreatePointwiseAttributes(builder,
                                                    PointwiseMode::ADD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    spec.convY.uid,
                                                    spec.z.uid,
                                                    flatbuffers::nullopt,
                                                    spec.t1.uid);
    const auto add2Attr = CreatePointwiseAttributes(builder,
                                                    PointwiseMode::ADD,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    flatbuffers::nullopt,
                                                    spec.t1.uid,
                                                    spec.bias.uid,
                                                    flatbuffers::nullopt,
                                                    spec.t2.uid);
    const auto relu1Attr = CreatePointwiseAttributes(builder,
                                                     PointwiseMode::RELU_FWD,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     spec.t2.uid,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     yVirtual.uid);
    const auto relu2Attr = CreatePointwiseAttributes(builder,
                                                     PointwiseMode::RELU_FWD,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     yVirtual.uid,
                                                     flatbuffers::nullopt,
                                                     flatbuffers::nullopt,
                                                     extraOut.uid);

    const std::vector<flatbuffers::Offset<Node>> nodes = {
        CreateNodeDirect(builder,
                         "conv",
                         DataType::FLOAT,
                         NodeAttributes::ConvolutionFwdAttributes,
                         convAttr.Union()),
        CreateNodeDirect(builder,
                         "add1",
                         DataType::FLOAT,
                         NodeAttributes::PointwiseAttributes,
                         add1Attr.Union()),
        CreateNodeDirect(builder,
                         "add2",
                         DataType::FLOAT,
                         NodeAttributes::PointwiseAttributes,
                         add2Attr.Union()),
        CreateNodeDirect(builder,
                         "relu1",
                         DataType::FLOAT,
                         NodeAttributes::PointwiseAttributes,
                         relu1Attr.Union()),
        CreateNodeDirect(builder,
                         "relu2",
                         DataType::FLOAT,
                         NodeAttributes::PointwiseAttributes,
                         relu2Attr.Union()),
    };

    const auto graph = CreateGraphDirect(
        builder, "five_nodes", DataType::FLOAT, DataType::FLOAT, DataType::HALF, &tensors, &nodes);
    builder.Finish(graph);
    return builder;
}

} // namespace

// ============================================================================
// Positive resolution tests
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, ResolvesAllEightAddOrderAndOperandPermutations)
{
    for(const bool biasFirst : {false, true})
    {
        for(const bool add1PrevIn1 : {false, true})
        {
            for(const bool add2PrevIn1 : {false, true})
            {
                ConvFwdBiasResAddActivGraphSpec spec;
                spec.biasFirst = biasFirst;
                spec.add1PrevIn1 = add1PrevIn1;
                spec.add2PrevIn1 = add2PrevIn1;

                const auto fbb = createConvFwdBiasResAddActivGraph(spec);
                const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

                ASSERT_TRUE(isSupported(graph))
                    << "biasFirst=" << biasFirst << " add1PrevIn1=" << add1PrevIn1
                    << " add2PrevIn1=" << add2PrevIn1;
                const auto config = resolve(graph);
                EXPECT_EQ(config.xUid, ConvFwdBiasResAddActivGraphSpec::X_UID);
                EXPECT_EQ(config.wUid, ConvFwdBiasResAddActivGraphSpec::W_UID);
                EXPECT_EQ(config.zUid, ConvFwdBiasResAddActivGraphSpec::Z_UID);
                EXPECT_EQ(config.biasUid, ConvFwdBiasResAddActivGraphSpec::BIAS_UID);
                EXPECT_EQ(config.yUid, ConvFwdBiasResAddActivGraphSpec::Y_UID);
                EXPECT_EQ(config.outputChannels, 4);
                EXPECT_EQ(config.groupCount, 1);
                EXPECT_EQ(config.dataType, DataType::HALF);
            }
        }
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsLowerRankRightAlignedBias)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.bias.dims = {4, 1, 1, 1};
    spec.bias.strides = {1, 1, 1, 1};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    ASSERT_TRUE(isSupported(graph));
    const auto config = resolve(graph);
    EXPECT_EQ(config.biasUid, ConvFwdBiasResAddActivGraphSpec::BIAS_UID);
    EXPECT_EQ(config.zUid, ConvFwdBiasResAddActivGraphSpec::Z_UID);
    EXPECT_EQ(config.outputChannels, 4);
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsUnitShapeTieBetweenZAndBias)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.x.dims = {1, 1, 1, 1, 1};
    spec.w.dims = {1, 1, 1, 1, 1};
    spec.convY.dims = {1, 1, 1, 1, 1};
    spec.z.dims = {1, 1, 1, 1, 1};
    spec.bias.dims = {1, 1, 1, 1, 1};
    spec.t1.dims = {1, 1, 1, 1, 1};
    spec.t2.dims = {1, 1, 1, 1, 1};
    spec.y.dims = {1, 1, 1, 1, 1};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    ASSERT_TRUE(isSupported(graph));
    const auto config = resolve(graph);
    EXPECT_EQ(config.zUid, ConvFwdBiasResAddActivGraphSpec::Z_UID);
    EXPECT_EQ(config.biasUid, ConvFwdBiasResAddActivGraphSpec::BIAS_UID);
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsDegenerateChannelAndWidthDims)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.x.dims = {2, 1, 3, 4, 1};
    spec.w.dims = {1, 1, 1, 1, 1};
    spec.convY.dims = {2, 1, 3, 4, 1};
    spec.z.dims = {2, 1, 3, 4, 1};
    spec.bias.dims = {1, 1, 1, 1, 1};
    spec.t1.dims = {2, 1, 3, 4, 1};
    spec.t2.dims = {2, 1, 3, 4, 1};
    spec.y.dims = {2, 1, 3, 4, 1};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    EXPECT_TRUE(isSupported(graph));
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsExplicitZeroReluLowerClipAndSlope)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.reluLowerClip = 0.0f;
    spec.reluLowerClipSlope = 0.0f;

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    EXPECT_TRUE(isSupported(graph));
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsBothAddComputeTypeEncodings)
{
    // Variant5 encoding: bias ADD uses IO type, z ADD uses FLOAT
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.biasFirst = true;
        spec.setIoDataType(DataType::BFLOAT16);
        spec.add1ComputeType = DataType::BFLOAT16;
        spec.add2ComputeType = DataType::FLOAT;
        spec.convY.dataType = DataType::BFLOAT16;
        spec.t1.dataType = DataType::BFLOAT16;
        spec.t2.dataType = DataType::FLOAT;

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }

    // PyTorch encoding: both ADDs use FLOAT
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::FLOAT);
        spec.add1ComputeType = DataType::FLOAT;
        spec.add2ComputeType = DataType::FLOAT;

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, ResolvesGroupedConvWithPaddingStrideDilation)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.x.dims = {2, 6, 5, 5, 5};
    spec.w.dims = {4, 3, 3, 3, 3}; // groupCount = 6 / 3 = 2, K = 4 divisible by 2
    spec.prePadding = {1, 1, 1};
    spec.postPadding = {1, 1, 1};
    spec.stride = {2, 2, 2};
    spec.dilation = {2, 2, 2};
    // out = (5 + 2 - 2*(3-1) - 1) / 2 + 1 = (7 - 4 - 1)/2 + 1 = 2
    spec.convY.dims = {2, 4, 2, 2, 2};
    spec.z.dims = {2, 4, 2, 2, 2};
    spec.bias.dims = {1, 4, 1, 1, 1};
    spec.t1.dims = {2, 4, 2, 2, 2};
    spec.t2.dims = {2, 4, 2, 2, 2};
    spec.y.dims = {2, 4, 2, 2, 2};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    ASSERT_TRUE(isSupported(graph));
    const auto config = resolve(graph);
    EXPECT_EQ(config.groupCount, 2);
}

// ============================================================================
// Graph structure & node-count declines
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesWrongNodeCount)
{
    // 1 node
    {
        const auto fbb = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(isSupported(graph));
    }
    // 2 nodes
    {
        const auto fbb = hipdnn_test_sdk::utilities::createValidConvFwdActivGraph();
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(isSupported(graph));
    }
    // 3 nodes
    {
        const auto fbb = hipdnn_test_sdk::utilities::createValidConvFwdBiasActivGraph();
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(isSupported(graph));
    }
    // 5 nodes
    {
        const auto fbb = createFiveNodeGraph();
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(isSupported(graph));
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesNonAddOrNonReluOps)
{
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1Op = PointwiseMode::MUL;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add2Op = PointwiseMode::SUB;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.activOp = PointwiseMode::SIGMOID_FWD;
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesNonPlainReluParams)
{
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.reluUpperClip = 6.0f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.reluLowerClip = 0.5f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.reluLowerClipSlope = 0.01f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.eluAlpha = 1.0f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.softplusBeta = 1.0f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.swishBeta = 1.0f;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.activIn1 = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.activIn2 = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesBrokenEdgesAndExtraInputs)
{
    // Both add1 inputs equal convY
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1In0Override = ConvFwdBiasResAddActivGraphSpec::CONV_Y_UID;
        spec.add1In1Override = ConvFwdBiasResAddActivGraphSpec::CONV_Y_UID;
        expectDeclined(spec);
    }
    // Neither add1 input equals convY
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1In0Override = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        spec.add1In1Override = ConvFwdBiasResAddActivGraphSpec::BIAS_UID;
        expectDeclined(spec);
    }
    // Missing in_1 on add1
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1OmitIn1 = true;
        expectDeclined(spec);
    }
    // Extra in_2 on add1
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1In2 = ConvFwdBiasResAddActivGraphSpec::BIAS_UID;
        expectDeclined(spec);
    }
    // Broken edge into add2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add2In0Override = ConvFwdBiasResAddActivGraphSpec::CONV_Y_UID;
        spec.add2In1Override = ConvFwdBiasResAddActivGraphSpec::BIAS_UID;
        expectDeclined(spec);
    }
    // Extra in_2 on add2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add2In2 = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        expectDeclined(spec);
    }
    // Broken edge into activation
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.activIn0Override = ConvFwdBiasResAddActivGraphSpec::T1_UID;
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesTwoBiasesOrTwoResiduals)
{
    // Two biases (both [1, 4, 1, 1, 1] while convY is [1, 4, 2, 2, 2])
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.z.dims = {1, 4, 1, 1, 1};
        expectDeclined(spec);
    }
    // Two full-shape residuals (both [1, 4, 2, 2, 2])
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.bias.dims = {1, 4, 2, 2, 2};
        expectDeclined(spec);
    }
}

// ============================================================================
// Tensor metadata, virtuality, pass-by-value, raggedness
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesVirtualityMismatches)
{
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.convY.isVirtual = false;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t1.isVirtual = false;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t2.isVirtual = false;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.z.isVirtual = true;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.y.isVirtual = true;
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesPassByValueAndRaggedTensors)
{
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.bias.passByValue = true;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.raggedOffsetUid = 99;
        expectDeclined(spec);
    }
}

// ============================================================================
// Rank & WORKAROUND_ALMIOPEN_3485
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, Declines2dNhwcDueToWorkaroundAlmiopen3485)
{
    // Guarded by WORKAROUND_ALMIOPEN_3485_DECLINES_RANK
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.x.dims = {1, 4, 2, 2};
    spec.w.dims = {4, 4, 1, 1};
    spec.convY.dims = {1, 4, 2, 2};
    spec.z.dims = {1, 4, 2, 2};
    spec.bias.dims = {1, 4, 1, 1};
    spec.t1.dims = {1, 4, 2, 2};
    spec.t2.dims = {1, 4, 2, 2};
    spec.y.dims = {1, 4, 2, 2};
    spec.prePadding = {0, 0};
    spec.postPadding = {0, 0};
    spec.stride = {1, 1};
    spec.dilation = {1, 1};

    expectDeclined(spec, "ALMIOPEN-3485");
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, Declines1dAndRank6Graphs)
{
    // 1D (rank 3)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 4, 2};
        spec.w.dims = {4, 4, 1};
        spec.convY.dims = {1, 4, 2};
        spec.z.dims = {1, 4, 2};
        spec.bias.dims = {1, 4, 1};
        spec.t1.dims = {1, 4, 2};
        spec.t2.dims = {1, 4, 2};
        spec.y.dims = {1, 4, 2};
        spec.prePadding = {0};
        spec.postPadding = {0};
        spec.stride = {1};
        spec.dilation = {1};
        expectDeclined(spec);
    }
    // Rank 6
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 4, 2, 2, 2, 2};
        spec.w.dims = {4, 4, 1, 1, 1, 1};
        spec.convY.dims = {1, 4, 2, 2, 2, 2};
        spec.z.dims = {1, 4, 2, 2, 2, 2};
        spec.bias.dims = {1, 4, 1, 1, 1, 1};
        spec.t1.dims = {1, 4, 2, 2, 2, 2};
        spec.t2.dims = {1, 4, 2, 2, 2, 2};
        spec.y.dims = {1, 4, 2, 2, 2, 2};
        spec.prePadding = {0, 0, 0, 0};
        spec.postPadding = {0, 0, 0, 0};
        spec.stride = {1, 1, 1, 1};
        spec.dilation = {1, 1, 1, 1};
        expectDeclined(spec);
    }
}

// ============================================================================
// Layouts, strides, bias contiguity
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesNonNdhwcOrNonPackedStrides)
{
    // NCDHW strides on all tensors
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.strides = generateStrides(spec.x.dims);
        spec.w.strides = generateStrides(spec.w.dims);
        spec.z.strides = generateStrides(spec.z.dims);
        spec.y.strides = generateStrides(spec.y.dims);
        expectDeclined(spec);
    }
    // Non-packed x (padded N stride)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        auto strides = generateStrides(spec.x.dims, strideOrderNhwc(5));
        strides[0] += 8;
        spec.x.strides = strides;
        expectDeclined(spec);
    }
    // Non-contiguous bias channel stride when K > 1
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.bias.strides = {8, 2, 1, 1, 1};
        expectDeclined(spec);
    }
}

// ============================================================================
// Data types & compute types
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesInvalidDataAndComputeTypes)
{
    // Unsupported IO dtype
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::INT32);
        expectDeclined(spec);
    }
    // Mismatched bias dtype (FP32 bias on HALF graph)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.bias.dataType = DataType::FLOAT;
        expectDeclined(spec);
    }
    // Mismatched z dtype
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.z.dataType = DataType::BFLOAT16;
        expectDeclined(spec);
    }
    // Wrong intermediate dtype (BFLOAT16 intermediate on HALF graph)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t1.dataType = DataType::BFLOAT16;
        expectDeclined(spec);
    }
    // Non-FLOAT conv compute type
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.convComputeType = DataType::HALF;
        expectDeclined(spec);
    }
    // Non-FLOAT activ compute type
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.activComputeType = DataType::HALF;
        expectDeclined(spec);
    }
    // Invalid ADD compute type
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.add1ComputeType = DataType::BFLOAT16; // IO is HALF
        expectDeclined(spec);
    }
}

// ============================================================================
// Convolution parameter & dimension declines
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesInvalidConvParamsAndShapes)
{
    // Non-CROSS_CORRELATION
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.convMode = ConvMode::CONVOLUTION;
        expectDeclined(spec);
    }
    // Asymmetric padding
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.prePadding = {1, 0, 0};
        spec.postPadding = {0, 0, 0};
        expectDeclined(spec);
    }
    // Negative padding
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.prePadding = {-1, 0, 0};
        spec.postPadding = {-1, 0, 0};
        expectDeclined(spec);
    }
    // Zero stride
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.stride = {0, 1, 1};
        expectDeclined(spec);
    }
    // Zero dilation
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.dilation = {1, 0, 1};
        expectDeclined(spec);
    }
    // Invalid group count (C not divisible by w_c)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.w.dims = {4, 3, 1, 1, 1};
        expectDeclined(spec);
    }
    // K not divisible by groupCount
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 6, 2, 2, 2};
        spec.w.dims = {3, 3, 1, 1, 1}; // groupCount = 2, K = 3
        spec.convY.dims = {1, 3, 2, 2, 2};
        spec.z.dims = {1, 3, 2, 2, 2};
        spec.bias.dims = {1, 3, 1, 1, 1};
        spec.t1.dims = {1, 3, 2, 2, 2};
        spec.t2.dims = {1, 3, 2, 2, 2};
        spec.y.dims = {1, 3, 2, 2, 2};
        expectDeclined(spec);
    }
    // Mismatched convY dims
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.convY.dims = {1, 4, 3, 2, 2};
        spec.z.dims = {1, 4, 3, 2, 2};
        spec.y.dims = {1, 4, 3, 2, 2};
        expectDeclined(spec);
    }
    // Zero dim
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {0, 4, 2, 2, 2};
        spec.x.strides = {32, 1, 16, 8, 4};
        expectDeclined(spec);
    }
}

// ============================================================================
// INT32_MAX & CK 2 GiB boundaries
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, EnforcesInt32AndCk2GiBBoundaries)
{
    // Dim > INT32_MAX declined
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        const int64_t overInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
        spec.x.dims = {overInt32, 1, 1, 1, 1};
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.convY.dims = {overInt32, 1, 1, 1, 1};
        spec.z.dims = {overInt32, 1, 1, 1, 1};
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = {overInt32, 1, 1, 1, 1};
        spec.t2.dims = {overInt32, 1, 1, 1, 1};
        spec.y.dims = {overInt32, 1, 1, 1, 1};
        expectDeclined(spec);
    }

    // HALF: 2^30 elements -> 2^31 bytes (exactly 2 GiB) -> ACCEPTED
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        const std::vector<int64_t> dims = {1024, 1, 1024, 1024, 1}; // 2^30 elements, 2^31 bytes
        spec.x.dims = dims;
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.convY.dims = dims;
        spec.z.dims = dims;
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = dims;
        spec.t2.dims = dims;
        spec.y.dims = dims;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }

    // HALF: 2^30 + 1024 elements -> bytes > 2 GiB -> DECLINED
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        const std::vector<int64_t> dims = {1024, 1, 1024, 1025, 1};
        spec.x.dims = dims;
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.convY.dims = dims;
        spec.z.dims = dims;
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = dims;
        spec.t2.dims = dims;
        spec.y.dims = dims;
        expectDeclined(spec);
    }

    // Element count == 2^31 -> DECLINED (even if elemBytes were 1; here HALF has 4 GiB too)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        const std::vector<int64_t> dims = {2048, 1, 1024, 1024, 1}; // 2^31 elements
        spec.x.dims = dims;
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.convY.dims = dims;
        spec.z.dims = dims;
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = dims;
        spec.t2.dims = dims;
        spec.y.dims = dims;
        expectDeclined(spec);
    }
}

// ============================================================================
// Architecture & data-type matrix
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, ArchAndDataTypeSupportMatrix)
{
    // XDL architectures support FP32, FP16, BF16 (with or without target features)
    for(const std::string& arch : {std::string("gfx908"),
                                   std::string("gfx942"),
                                   std::string("gfx942:sramecc+:xnack-"),
                                   std::string("gfx950"),
                                   std::string("gfx950:sramecc+")})
    {
        EXPECT_TRUE(isArchAndDataTypeSupported(arch, DataType::FLOAT)) << arch;
        EXPECT_TRUE(isArchAndDataTypeSupported(arch, DataType::HALF)) << arch;
        EXPECT_TRUE(isArchAndDataTypeSupported(arch, DataType::BFLOAT16)) << arch;
        EXPECT_FALSE(isArchAndDataTypeSupported(arch, DataType::INT32)) << arch;
    }

    // WMMA architectures support FP16 and BF16 only (decline FP32)
    for(const std::string& arch : {std::string("gfx1100"),
                                   std::string("gfx1101"),
                                   std::string("gfx1102"),
                                   std::string("gfx1150"),
                                   std::string("gfx1151"),
                                   std::string("gfx1152"),
                                   std::string("gfx1153"),
                                   std::string("gfx1170"),
                                   std::string("gfx1171"),
                                   std::string("gfx1200"),
                                   std::string("gfx1201"),
                                   std::string("gfx1250"),
                                   std::string("gfx1250-strict"),
                                   std::string("gfx1250-strict:sramecc+"),
                                   std::string("gfx1251")})
    {
        EXPECT_FALSE(isArchAndDataTypeSupported(arch, DataType::FLOAT)) << arch;
        EXPECT_TRUE(isArchAndDataTypeSupported(arch, DataType::HALF)) << arch;
        EXPECT_TRUE(isArchAndDataTypeSupported(arch, DataType::BFLOAT16)) << arch;
    }

    // Unsupported architectures (including gfx90a, gfx1103, empty/unknown)
    for(const std::string& arch : {std::string("gfx90a"),
                                   std::string("gfx90a:sramecc+:xnack-"),
                                   std::string("gfx1103"),
                                   std::string(""),
                                   std::string("gfx9999")})
    {
        EXPECT_FALSE(isArchAndDataTypeSupported(arch, DataType::FLOAT)) << arch;
        EXPECT_FALSE(isArchAndDataTypeSupported(arch, DataType::HALF)) << arch;
        EXPECT_FALSE(isArchAndDataTypeSupported(arch, DataType::BFLOAT16)) << arch;
    }
}
