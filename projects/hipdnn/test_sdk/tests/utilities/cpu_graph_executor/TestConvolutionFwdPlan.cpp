// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "ConvolutionGraphUtils.hpp"
#include "ConvolutionTensorBundles.hpp"
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionFwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

class TestConvolutionFwdPlan : public ::testing::Test
{
protected:
    template <typename T>
    static void
        initTensorValues(hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensorAttr,
                         DataType dataType,
                         const Tensor<T>& tensor,
                         int64_t uid)
    {
        tensorAttr.data_type = dataType;
        tensorAttr.dims = tensor.dims();
        tensorAttr.strides = tensor.strides();
        tensorAttr.uid = uid;
    }
};

TEST_F(TestConvolutionFwdPlan, ExecutePlan)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionFwdTensorBundle<float> planTensorBundle(
        xDims, wDims, yDims, seed, TensorLayout::NHWC);
    ConvolutionFwdTensorBundle<float> directTensorBundle(
        xDims, wDims, yDims, seed, TensorLayout::NHWC);

    ConvolutionFwdParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.wTensor, DataType::FLOAT, planTensorBundle.wTensor, 2);
    initTensorValues(params.yTensor, DataType::FLOAT, planTensorBundle.yTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;

    ConvolutionFwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.wTensor.memory().hostData();
    variantPack[3] = planTensorBundle.yTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, float>(directTensorBundle.xTensor,
                                                                 directTensorBundle.wTensor,
                                                                 directTensorBundle.yTensor,
                                                                 strides,
                                                                 dilation,
                                                                 padding);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(conv::getToleranceFwd<float>(),
                                                                 conv::getToleranceFwd<float>());

    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.yTensor, planTensorBundle.yTensor));
}

// The plan follows the node's compute type: HALF compute accumulates in half. The channel sum
// 2048 + 1 + 1 is 2050 in float, but 2048 in half (2049 is a tie that rounds to even), so a
// float accumulation in either the plan or the uniform-padding fprop shows up in the value.
TEST_F(TestConvolutionFwdPlan, ExecutePlanFollowsNodeComputeType)
{
    const std::vector<int64_t> xDims = {1, 3, 1, 1};
    const std::vector<int64_t> wDims = {1, 3, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 1, 1};
    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> firstIndex = {0, 0, 0, 0};

    Tensor<half> x(xDims);
    Tensor<half> w(wDims);
    Tensor<half> planY(yDims);
    Tensor<half> directY(yDims);
    x.fillWithValue(static_cast<half>(1.0f));
    w.fillWithValue(static_cast<half>(1.0f));
    w.setHostValue(static_cast<half>(2048.0f), firstIndex);

    ConvolutionFwdParams params;
    initTensorValues(params.xTensor, DataType::HALF, x, 1);
    initTensorValues(params.wTensor, DataType::HALF, w, 2);
    initTensorValues(params.yTensor, DataType::HALF, planY, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;
    params.computeType = DataType::HALF;

    ConvolutionFwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = x.memory().hostData();
    variantPack[2] = w.memory().hostData();
    variantPack[3] = planY.memory().hostData();

    CpuFpReferenceConvolution::fprop<half, half, half, half>(
        x, w, directY, strides, dilation, padding);

    patient.execute(variantPack);

    EXPECT_EQ(static_cast<float>(planY.getHostValue(firstIndex)), 2048.0f);
    EXPECT_EQ(static_cast<float>(directY.getHostValue(firstIndex)), 2048.0f);
}

TEST(TestConvolutionFwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    ConvolutionFwdTensorBundle<float> tensorBundle(xDims, wDims, yDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionFwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<ConvolutionFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestConvolutionFwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    ConvolutionFwdTensorBundle<float> tensorBundle(xDims, wDims, yDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionFwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionFwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(2);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

TEST(TestConvolutionFwdPlanBuilder, IsApplicableAcceptsAndDeclinesModesAndShapes)
{
    const std::vector<int64_t> xDims = {1, 4, 4, 4};
    const std::vector<int64_t> wDims = {4, 2, 3, 3};
    const std::vector<int64_t> yDims = {1, 4, 2, 2};
    ConvolutionFwdTensorBundle<float> tensorBundle(xDims, wDims, yDims, 1, TensorLayout::NCHW);
    auto graphTuple = buildConvolutionFwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const ConvolutionFwdPlanBuilder patient;

    // ConvMode::CONVOLUTION accepted
    {
        auto convGraph = hipdnn_flatbuffers_sdk::data_objects::UnPackGraph(serializedGraph.data());
        convGraph->nodes[0]->attributes.AsConvolutionFwdAttributes()->conv_mode
            = ConvMode::CONVOLUTION;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, convGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // ConvMode::UNSET declined
    {
        auto unsetGraph = UnPackGraph(serializedGraph.data());
        unsetGraph->nodes[0]->attributes.AsConvolutionFwdAttributes()->conv_mode = ConvMode::UNSET;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, unsetGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Zero dimension declined
    {
        auto zeroGraph = UnPackGraph(serializedGraph.data());
        zeroGraph->tensors[0]->dims[2] = 0;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, zeroGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Bad group divisibility declined: cIn=4, w[1]=2 -> nGroups=2, w[0]=3 not divisible by 2
    {
        auto badGroupGraph = UnPackGraph(serializedGraph.data());
        badGroupGraph->tensors[1]->dims[0] = 3;
        badGroupGraph->tensors[2]->dims[1] = 3;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, badGroupGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Runtime PBV operand declined
    {
        auto pbvGraph = UnPackGraph(serializedGraph.data());
        pbvGraph->tensors[0]->is_runtime_pass_by_value = true;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, pbvGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Quantized INT8 + INT32 accepted, DOUBLE accepted
    {
        auto intGraph = UnPackGraph(serializedGraph.data());
        intGraph->tensors[0]->data_type = DataType::UINT8;
        intGraph->tensors[1]->data_type = DataType::INT8;
        intGraph->tensors[2]->data_type = DataType::INT32;
        intGraph->nodes[0]->compute_data_type = DataType::INT32;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, intGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
    {
        auto dblGraph = UnPackGraph(serializedGraph.data());
        for(auto& t : dblGraph->tensors)
        {
            t->data_type = DataType::DOUBLE;
        }
        dblGraph->nodes[0]->compute_data_type = DataType::DOUBLE;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, dblGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestConvolutionFwdPlanBuilder, IsApplicableDeclinesElementCountOverflow)
{
    const ConvolutionFwdPlanBuilder patient;

    const auto buildConv1dGraph = [](const std::vector<int64_t>& xDims,
                                     const std::vector<int64_t>& wDims,
                                     const std::vector<int64_t>& yDims) {
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int64_t> xStrides = {xDims[1] * xDims[2], xDims[2], 1};
        const std::vector<int64_t> wStrides = {wDims[1] * wDims[2], wDims[2], 1};
        const std::vector<int64_t> yStrides = {yDims[1] * yDims[2], yDims[2], 1};
        const std::vector<int64_t> ones = {1};
        const std::vector<int64_t> zeros = {0};

        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(
            CreateTensorAttributesDirect(builder, 1, "x", DataType::FLOAT, &xStrides, &xDims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, 2, "w", DataType::FLOAT, &wStrides, &wDims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, 3, "y", DataType::FLOAT, &yStrides, &yDims));

        const auto convAttrs = CreateConvolutionFwdAttributesDirect(
            builder, 1, 2, 3, &zeros, &zeros, &ones, &ones, ConvMode::CROSS_CORRELATION);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "conv_fwd",
                                         DataType::FLOAT,
                                         NodeAttributes::ConvolutionFwdAttributes,
                                         convAttrs.Union()));
        builder.Finish(CreateGraphDirect(
            builder, "test", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
        return builder;
    };

    constexpr int64_t POW2_32 = int64_t{1} << 32;
    constexpr int64_t POW2_30 = int64_t{1} << 30;

    // y overflows int64_t (x and w fit).
    {
        const auto g = buildConv1dGraph({POW2_32, 1, 1}, {POW2_32, 1, 1}, {POW2_32, POW2_32, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // x overflows int64_t (w and y fit).
    {
        const auto g = buildConv1dGraph({POW2_30, POW2_30, 32}, {1, POW2_30, 1}, {POW2_30, 1, 32});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // w overflows int64_t (x and y fit).
    {
        const auto g = buildConv1dGraph({1, POW2_30, 32}, {POW2_30, POW2_30, 32}, {1, POW2_30, 1});
        const GraphWrapper wrap(g.GetBufferPointer(), g.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST_F(TestConvolutionFwdPlan, ExecutePlanConvolutionModeAndQuantized)
{
    // Verify ConvMode::CONVOLUTION flips filter in plan execution, and quantized INT8/UINT8+INT32 works
    Tensor<uint8_t> x({1, 1, 1, 4});
    Tensor<int8_t> w({1, 1, 1, 3});
    Tensor<int32_t> y({1, 1, 1, 2});
    x.setHostValue(uint8_t{1}, 0, 0, 0, 0);
    x.setHostValue(uint8_t{2}, 0, 0, 0, 1);
    x.setHostValue(uint8_t{3}, 0, 0, 0, 2);
    x.setHostValue(uint8_t{4}, 0, 0, 0, 3);
    w.setHostValue(int8_t{1}, 0, 0, 0, 0);
    w.setHostValue(int8_t{2}, 0, 0, 0, 1);
    w.setHostValue(int8_t{5}, 0, 0, 0, 2);

    ConvolutionFwdParams params;
    initTensorValues(params.xTensor, DataType::UINT8, x, 1);
    initTensorValues(params.wTensor, DataType::INT8, w, 2);
    initTensorValues(params.yTensor, DataType::INT32, y, 3);
    params.stride = {1, 1};
    params.dilation = {1, 1};
    params.prePadding = {0, 0};
    params.postPadding = {0, 0};
    params.convMode = ConvMode::CONVOLUTION;
    params.computeType = DataType::INT32;

    ConvolutionFwdPlan patient(std::move(params));
    const std::unordered_map<int64_t, void*> variantPack
        = {{1, x.memory().hostData()}, {2, w.memory().hostData()}, {3, y.memory().hostData()}};
    patient.execute(variantPack);

    EXPECT_EQ(y.getHostValue(0, 0, 0, 0), 12);
    EXPECT_EQ(y.getHostValue(0, 0, 0, 1), 20);
}
