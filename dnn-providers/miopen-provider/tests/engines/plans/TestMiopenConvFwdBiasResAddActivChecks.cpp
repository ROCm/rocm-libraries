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
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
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
using hipdnn_flatbuffers_sdk::data_objects::TensorValue;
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
                EXPECT_FLOAT_EQ(config.alpha2, 1.0f);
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
// Rank (2D NHWC and 3D NDHWC)
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, Accepts2dNhwcFourAndFiveNodeGraphs)
{
    // 4-node 2D NHWC with lower-rank right-aligned bias
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 4, 2, 2};
        spec.w.dims = {4, 4, 1, 1};
        spec.convY.dims = {1, 4, 2, 2};
        spec.z.dims = {1, 4, 2, 2};
        spec.bias.dims = {4, 1, 1};
        spec.bias.strides = {1, 1, 1};
        spec.t1.dims = {1, 4, 2, 2};
        spec.t2.dims = {1, 4, 2, 2};
        spec.y.dims = {1, 4, 2, 2};
        spec.prePadding = {0, 0};
        spec.postPadding = {0, 0};
        spec.stride = {1, 1};
        spec.dilation = {1, 1};

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(isSupported(graph));
        const auto config = resolve(graph);
        EXPECT_EQ(config.xDims, (std::vector<int64_t>{1, 4, 2, 2}));
        EXPECT_EQ(config.biasUid, ConvFwdBiasResAddActivGraphSpec::BIAS_UID);
        EXPECT_FLOAT_EQ(config.alpha2, 1.0f);
    }

    // 5-node 2D NHWC scaled residual
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.x.dims = {1, 4, 2, 2};
        spec.w.dims = {4, 4, 1, 1};
        spec.convY.dims = {1, 4, 2, 2};
        spec.z.dims = {1, 4, 2, 2};
        spec.scaledZ.dims = {1, 4, 2, 2};
        spec.bias.dims = {1, 4, 1, 1};
        spec.t1.dims = {1, 4, 2, 2};
        spec.t2.dims = {1, 4, 2, 2};
        spec.y.dims = {1, 4, 2, 2};
        spec.prePadding = {0, 0};
        spec.postPadding = {0, 0};
        spec.stride = {1, 1};
        spec.dilation = {1, 1};

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(isSupported(graph));
        EXPECT_FLOAT_EQ(resolve(graph).alpha2, 0.5f);
    }

    // 2D NCHW still declined
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 4, 2, 2};
        spec.x.strides = generateStrides(spec.x.dims);
        spec.w.dims = {4, 4, 1, 1};
        spec.w.strides = generateStrides(spec.w.dims);
        spec.convY.dims = {1, 4, 2, 2};
        spec.z.dims = {1, 4, 2, 2};
        spec.z.strides = generateStrides(spec.z.dims);
        spec.bias.dims = {1, 4, 1, 1};
        spec.t1.dims = {1, 4, 2, 2};
        spec.t2.dims = {1, 4, 2, 2};
        spec.y.dims = {1, 4, 2, 2};
        spec.y.strides = generateStrides(spec.y.dims);
        spec.prePadding = {0, 0};
        spec.postPadding = {0, 0};
        spec.stride = {1, 1};
        spec.dilation = {1, 1};
        expectDeclined(spec);
    }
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
                                   std::string("gfx90a"),
                                   std::string("gfx90a:sramecc+:xnack-"),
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

// ============================================================================
// 5-node scaled residual (ConvFwd + MUL(z, alpha2) + ADD + ADD + RELU_FWD)
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivChecks, ResolvesFiveNodeScaledResidualPermutations)
{
    for(const auto mulPos : {ConvFwdBiasResAddActivGraphSpec::MulPosition::BEFORE_CONV,
                             ConvFwdBiasResAddActivGraphSpec::MulPosition::AFTER_CONV,
                             ConvFwdBiasResAddActivGraphSpec::MulPosition::AFTER_ADD1})
    {
        for(const bool mulScalarIn0 : {false, true})
        {
            for(const bool biasFirst : {false, true})
            {
                if(mulPos == ConvFwdBiasResAddActivGraphSpec::MulPosition::AFTER_ADD1 && !biasFirst)
                {
                    // AfterAdd1 places MUL after add1, which is only valid topology when add1
                    // consumes bias rather than scaledZ.
                    continue;
                }
                for(const bool add1PrevIn1 : {false, true})
                {
                    for(const bool add2PrevIn1 : {false, true})
                    {
                        ConvFwdBiasResAddActivGraphSpec spec;
                        spec.initScaledResidualDefaults();
                        spec.mulPosition = mulPos;
                        spec.mulScalarIn0 = mulScalarIn0;
                        spec.biasFirst = biasFirst;
                        spec.add1PrevIn1 = add1PrevIn1;
                        spec.add2PrevIn1 = add2PrevIn1;

                        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
                        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

                        ASSERT_TRUE(isSupported(graph));
                        const auto config = resolve(graph);
                        EXPECT_EQ(config.xUid, ConvFwdBiasResAddActivGraphSpec::X_UID);
                        EXPECT_EQ(config.wUid, ConvFwdBiasResAddActivGraphSpec::W_UID);
                        EXPECT_EQ(config.zUid, ConvFwdBiasResAddActivGraphSpec::Z_UID);
                        EXPECT_EQ(config.biasUid, ConvFwdBiasResAddActivGraphSpec::BIAS_UID);
                        EXPECT_EQ(config.yUid, ConvFwdBiasResAddActivGraphSpec::Y_UID);
                        EXPECT_FLOAT_EQ(config.alpha2, 0.5f);
                    }
                }
            }
        }
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, AcceptsAlpha2TypesShapesAndValues)
{
    // FLOAT scalar on HALF / BFLOAT16 / FLOAT convs with negative, zero, and positive values
    for(const DataType ioDt : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        for(const double val : {-1.5, 0.0, 0.5, 2.0})
        {
            ConvFwdBiasResAddActivGraphSpec spec;
            spec.initScaledResidualDefaults();
            spec.setIoDataType(ioDt);
            spec.alpha2.scalarValue = val;

            const auto fbb = createConvFwdBiasResAddActivGraph(spec);
            const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
            ASSERT_TRUE(isSupported(graph));
            EXPECT_FLOAT_EQ(resolve(graph).alpha2, static_cast<float>(val));
        }
    }

    // HALF, BFLOAT16, and DOUBLE compile-time constant scalars
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::HALF;
        spec.alpha2.scalarValue = 0.25;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(isSupported(graph));
        EXPECT_FLOAT_EQ(resolve(graph).alpha2, 0.25f);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::BFLOAT16;
        spec.alpha2.scalarValue = 0.75;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(isSupported(graph));
        EXPECT_FLOAT_EQ(resolve(graph).alpha2, 0.75f);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::DOUBLE;
        spec.alpha2.scalarValue = 1.25;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        ASSERT_TRUE(isSupported(graph));
        EXPECT_FLOAT_EQ(resolve(graph).alpha2, 1.25f);
    }

    // Scalar dims: empty {}, {1}, and {1, 1, 1, 1, 1}
    for(const auto& dims : std::vector<std::vector<int64_t>>{{}, {1}, {1, 1, 1, 1, 1}})
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dims = dims;
        spec.alpha2.strides = std::vector<int64_t>(dims.size(), 1);
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }

    // MUL compute type and scaledZ dtype in {FLOAT, ioType}
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.setIoDataType(DataType::HALF);
        spec.mulComputeType = DataType::HALF;
        spec.scaledZ.dataType = DataType::HALF;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesInvalidFiveNodeAlpha2Scalars)
{
    // Non-PBV device tensor for alpha2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.passByValue = false;
        expectDeclined(spec);
    }
    // Pure runtime PBV (is_runtime_pass_by_value = true, NONE)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.passByValue = false;
        spec.alpha2.runtimePassByValue = true;
        expectDeclined(spec, "runtime pass-by-value");
    }
    // Runtime PBV with default baked value (is_runtime_pass_by_value = true + Float32Value)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.runtimePassByValue = true;
        expectDeclined(spec, "runtime pass-by-value");
    }
    // Virtual alpha2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.isVirtual = true;
        expectDeclined(spec);
    }
    // Ragged alpha2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.raggedOffsetUid = 99;
        expectDeclined(spec);
    }
    // Multi-element alpha2 ({2} and {1, 2, 1, 1, 1})
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dims = {2};
        spec.alpha2.strides = std::vector<int64_t>{1};
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dims = {1, 2, 1, 1, 1};
        spec.alpha2.strides = std::nullopt;
        expectDeclined(spec);
    }
    // Rank-6 alpha2
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dims = {1, 1, 1, 1, 1, 1};
        spec.alpha2.strides = std::vector<int64_t>(6, 1);
        expectDeclined(spec);
    }
    // Mismatched data_type vs value_type
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::FLOAT;
        spec.alpha2.valueTypeOverride = TensorValue::Float16Value;
        expectDeclined(spec);
    }
    // Unsupported scalar data type (INT32)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::INT32;
        spec.alpha2.valueTypeOverride = TensorValue::Int32Value;
        expectDeclined(spec);
    }
    // Non-finite FLOAT (NaN, +Inf, -Inf) and DOUBLE overflow
    for(const double badVal : {static_cast<double>(std::numeric_limits<float>::quiet_NaN()),
                               static_cast<double>(std::numeric_limits<float>::infinity()),
                               -static_cast<double>(std::numeric_limits<float>::infinity())})
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.scalarValue = badVal;
        expectDeclined(spec, "finite");
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.alpha2.dataType = DataType::DOUBLE;
        spec.alpha2.scalarValue = 1e300;
        expectDeclined(spec, "float range");
    }
    // Pass-by-value on non-alpha2 tensor in 5-node graph
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.bias.passByValue = true;
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesInvalidFiveNodeTopology)
{
    // MUL(convY, alpha2) — alpha1 scaling is out of scope
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulIn0Override = ConvFwdBiasResAddActivGraphSpec::CONV_Y_UID;
        spec.add1In0Override = ConvFwdBiasResAddActivGraphSpec::SCALED_Z_UID;
        spec.add1In1Override = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        expectDeclined(spec);
    }
    // MUL(bias, alpha2) — non-degenerate bias shape cannot satisfy full-shape z check
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.biasFirst = true;
        spec.mulIn0Override = ConvFwdBiasResAddActivGraphSpec::BIAS_UID;
        spec.add1In1Override = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        spec.add2In1Override = ConvFwdBiasResAddActivGraphSpec::SCALED_Z_UID;
        expectDeclined(spec);
    }
    // Non-MUL 5th node (SUB / DIV)
    for(const auto op : {PointwiseMode::SUB, PointwiseMode::DIV})
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulOp = op;
        expectDeclined(spec);
    }
    // Unary or ternary MUL
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulOmitIn1 = true;
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulIn2 = ConvFwdBiasResAddActivGraphSpec::Z_UID;
        expectDeclined(spec);
    }
    // Disconnected MUL output
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulOutOverride = 999;
        expectDeclined(spec);
    }
    // Non-virtual scaledZ
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.scaledZ.isVirtual = false;
        expectDeclined(spec);
    }
    // Mismatched scaledZ dims / dtype
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.scaledZ.dims = {1, 4, 3, 2, 2};
        expectDeclined(spec);
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.scaledZ.dataType = DataType::BFLOAT16; // IO is HALF
        expectDeclined(spec);
    }
    // Unsupported MUL compute type
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        spec.mulComputeType = DataType::BFLOAT16; // IO is HALF
        expectDeclined(spec);
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, GroupCountArchBoundary)
{
    for(const std::string& arch : {std::string("gfx1200"),
                                   std::string("gfx1201"),
                                   std::string("gfx1250"),
                                   std::string("gfx1250-strict"),
                                   std::string("gfx1250-strict:sramecc+"),
                                   std::string("gfx1251")})
    {
        EXPECT_TRUE(isGroupCountSupportedOnArch(arch, 65535)) << arch;
        EXPECT_FALSE(isGroupCountSupportedOnArch(arch, 65536)) << arch;
        EXPECT_FALSE(isGroupCountSupportedOnArch(arch, 0)) << arch;
    }

    for(const std::string& arch : {std::string("gfx942"),
                                   std::string("gfx950"),
                                   std::string("gfx1100"),
                                   std::string("gfx1151")})
    {
        EXPECT_TRUE(isGroupCountSupportedOnArch(arch, 65536)) << arch;
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, EnforcesPaddedSpatialExtentInt32Boundary)
{
    // Exact boundary accepted: xDims={1,1,1,1,1}, pad={0,0,1073741823} -> 1 + 2*pad == INT32_MAX
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 1, 1, 1, 1};
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.prePadding = {0, 0, 1073741823};
        spec.postPadding = {0, 0, 1073741823};
        spec.stride = {1, 1, 2147483646};
        spec.dilation = {1, 1, 1};
        spec.convY.dims = {1, 1, 1, 1, 2};
        spec.z.dims = {1, 1, 1, 1, 2};
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 1, 2};
        spec.t2.dims = {1, 1, 1, 1, 2};
        spec.y.dims = {1, 1, 1, 1, 2};
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }

    // Overflow by 1 declined: 2 + 2*1073741823 == INT32_MAX + 1
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 1, 1, 1, 2};
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.prePadding = {0, 0, 1073741823};
        spec.postPadding = {0, 0, 1073741823};
        spec.stride = {1, 1, 2147483647};
        spec.dilation = {1, 1, 1};
        spec.convY.dims = {1, 1, 1, 1, 2};
        spec.z.dims = {1, 1, 1, 1, 2};
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 1, 2};
        spec.t2.dims = {1, 1, 1, 1, 2};
        spec.y.dims = {1, 1, 1, 1, 2};
        expectDeclined(spec, "Padded input spatial extent");
    }

    // Large pad overflow declined
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 1, 1, 1, 1};
        spec.w.dims = {1, 1, 1, 1, 1};
        spec.prePadding = {0, 0, 1073741824};
        spec.postPadding = {0, 0, 1073741824};
        spec.stride = {1, 1, 2147483647};
        spec.dilation = {1, 1, 1};
        spec.convY.dims = {1, 1, 1, 1, 2};
        spec.z.dims = {1, 1, 1, 1, 2};
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 1, 2};
        spec.t2.dims = {1, 1, 1, 1, 2};
        spec.y.dims = {1, 1, 1, 1, 2};
        expectDeclined(spec, "Padded input spatial extent");
    }

    // Dilated kernel overflow declined
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 1, 1, 1, 1};
        spec.w.dims = {1, 1, 1, 1, 3};
        spec.prePadding = {0, 0, 1073741823};
        spec.postPadding = {0, 0, 1073741823};
        spec.stride = {1, 1, 1};
        spec.dilation = {1, 1, 1073741824};
        spec.convY.dims = {1, 1, 1, 1, 2};
        spec.z.dims = {1, 1, 1, 1, 2};
        spec.bias.dims = {1, 1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 1, 2};
        spec.t2.dims = {1, 1, 1, 1, 2};
        spec.y.dims = {1, 1, 1, 1, 2};
        expectDeclined(spec, "Dilated convolution kernel extent");
    }

    // 2D NHWC (rank = 4) INT32_MAX + 1 overflow declined
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.x.dims = {1, 1, 1, 2};
        spec.w.dims = {1, 1, 1, 1};
        spec.prePadding = {0, 1073741823};
        spec.postPadding = {0, 1073741823};
        spec.stride = {1, 2147483647};
        spec.dilation = {1, 1};
        spec.convY.dims = {1, 1, 1, 2};
        spec.z.dims = {1, 1, 1, 2};
        spec.bias.dims = {1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 2};
        spec.t2.dims = {1, 1, 1, 2};
        spec.y.dims = {1, 1, 1, 2};
        expectDeclined(spec, "Padded input spatial extent");
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesOutputAliasingExternalInputs)
{
    for(const bool fiveNode : {false, true})
    {
        for(const int64_t aliasUid : {ConvFwdBiasResAddActivGraphSpec::X_UID,
                                      ConvFwdBiasResAddActivGraphSpec::W_UID,
                                      ConvFwdBiasResAddActivGraphSpec::Z_UID,
                                      ConvFwdBiasResAddActivGraphSpec::BIAS_UID})
        {
            ConvFwdBiasResAddActivGraphSpec spec;
            if(fiveNode)
            {
                spec.initScaledResidualDefaults();
            }
            spec.x.dims = {1, 1, 1, 1, 1};
            spec.w.dims = {1, 1, 1, 1, 1};
            spec.convY.dims = {1, 1, 1, 1, 1};
            spec.z.dims = {1, 1, 1, 1, 1};
            spec.scaledZ.dims = {1, 1, 1, 1, 1};
            spec.bias.dims = {1, 1, 1, 1, 1};
            spec.t1.dims = {1, 1, 1, 1, 1};
            spec.t2.dims = {1, 1, 1, 1, 1};
            spec.y.dims = {1, 1, 1, 1, 1};
            spec.activOutOverride = aliasUid;
            expectDeclined(spec, "in-place");
        }
    }
}

TEST(TestMiopenConvFwdBiasResAddActivChecks, DeclinesMismatchedVirtualIntermediateDims)
{
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t1.dims = {1, 4, 2, 2, 1};
        expectDeclined(spec, "t1, t2");
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t2.dims = {1, 4, 2, 2, 1};
        expectDeclined(spec, "t1, t2");
    }
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.t1.strides = {999, 1, 100, 10, 1};
        spec.t2.strides = {999, 1, 100, 10, 1};
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(isSupported(graph));
    }
}
