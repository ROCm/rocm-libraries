// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <functional>
#include <numeric>

#include "ConvolutionGraphUtils.hpp"
#include "ConvolutionTensorBundles.hpp"
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionBwdPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

class TestConvolutionBwdPlan : public ::testing::Test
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

    template <typename T>
    static void expectBitIdentical(Tensor<T>& expected, Tensor<T>& actual)
    {
        ASSERT_EQ(expected.dims(), actual.dims());
        const auto count = static_cast<size_t>(std::accumulate(
            expected.dims().begin(), expected.dims().end(), int64_t{1}, std::multiplies<>()));
        const auto* expectedData = static_cast<const T*>(expected.rawHostData());
        const auto* actualData = static_cast<const T*>(actual.rawHostData());
        for(size_t i = 0; i < count; ++i)
        {
            EXPECT_EQ(static_cast<float>(expectedData[i]), static_cast<float>(actualData[i]))
                << "Mismatch at index " << i;
        }
    }
};

TEST_F(TestConvolutionBwdPlan, ExecutePlan)
{
    const std::vector<int64_t> dxDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionBwdTensorBundle<float> planTensorBundle(
        dxDims, wDims, dyDims, seed, TensorLayout::NHWC);
    ConvolutionBwdTensorBundle<float> directTensorBundle(
        dxDims, wDims, dyDims, seed, TensorLayout::NHWC);

    ConvolutionBwdParams params;
    initTensorValues(params.dxTensor, DataType::FLOAT, planTensorBundle.dxTensor, 1);
    initTensorValues(params.wTensor, DataType::FLOAT, planTensorBundle.wTensor, 2);
    initTensorValues(params.dyTensor, DataType::FLOAT, planTensorBundle.dyTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;

    ConvolutionBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.dxTensor.memory().hostData();
    variantPack[2] = planTensorBundle.wTensor.memory().hostData();
    variantPack[3] = planTensorBundle.dyTensor.memory().hostData();

    CpuFpReferenceConvolution::dgrad<float, float, float, float>(directTensorBundle.dxTensor,
                                                                 directTensorBundle.wTensor,
                                                                 directTensorBundle.dyTensor,
                                                                 strides,
                                                                 dilation,
                                                                 padding);

    patient.execute(variantPack);

    // Calculate dynamic tolerance for conv dgrad
    // ConvolutionBwdTensorBundle initializes dy and w with range [-1.0, 1.0]
    const auto tolerance
        = conv::calculateConvDgradTolerance<float, float, float>(-1.0,
                                                                 1.0, // dyMin, dyMax
                                                                 -1.0,
                                                                 1.0, // wMin, wMax
                                                                 wDims); // wDims

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(tolerance, tolerance);

    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dxTensor, planTensorBundle.dxTensor));
}

// HALF operands with FLOAT compute: the plan converts to float at load and back at store, which
// is exactly what the storage-typed kernel does with dgrad<half, half, half, float>.
TEST_F(TestConvolutionBwdPlan, ExecutePlanConvertsStorageToComputeType)
{
    const std::vector<int64_t> dxDims = {1, 2, 6, 6};
    const std::vector<int64_t> wDims = {3, 2, 3, 3};
    const std::vector<int64_t> dyDims = {1, 3, 4, 4};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionBwdTensorBundle<half> planTensorBundle(
        dxDims, wDims, dyDims, seed, TensorLayout::NHWC);
    ConvolutionBwdTensorBundle<half> directTensorBundle(
        dxDims, wDims, dyDims, seed, TensorLayout::NHWC);

    ConvolutionBwdParams params;
    initTensorValues(params.dxTensor, DataType::HALF, planTensorBundle.dxTensor, 1);
    initTensorValues(params.wTensor, DataType::HALF, planTensorBundle.wTensor, 2);
    initTensorValues(params.dyTensor, DataType::HALF, planTensorBundle.dyTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;
    params.computeType = DataType::FLOAT;

    ConvolutionBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.dxTensor.memory().hostData();
    variantPack[2] = planTensorBundle.wTensor.memory().hostData();
    variantPack[3] = planTensorBundle.dyTensor.memory().hostData();

    CpuFpReferenceConvolution::dgrad<half, half, half, float>(directTensorBundle.dxTensor,
                                                              directTensorBundle.wTensor,
                                                              directTensorBundle.dyTensor,
                                                              strides,
                                                              dilation,
                                                              padding);

    patient.execute(variantPack);

    expectBitIdentical(directTensorBundle.dxTensor, planTensorBundle.dxTensor);
}

// The plan follows the node's compute type: HALF compute accumulates in half. The output-channel
// sum 2048 + 1 + 1 is 2050 in float, but 2048 in half (2049 is a tie that rounds to even), so a
// float accumulation in either the plan or the uniform-padding dgrad shows up in the value.
TEST_F(TestConvolutionBwdPlan, ExecutePlanFollowsNodeComputeType)
{
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {3, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 3, 1, 1};
    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};
    const std::vector<int64_t> firstIndex = {0, 0, 0, 0};

    Tensor<half> planDx(dxDims);
    Tensor<half> directDx(dxDims);
    Tensor<half> w(wDims);
    Tensor<half> dy(dyDims);
    w.fillWithValue(static_cast<half>(1.0f));
    dy.fillWithValue(static_cast<half>(1.0f));
    dy.setHostValue(static_cast<half>(2048.0f), firstIndex);

    ConvolutionBwdParams params;
    initTensorValues(params.dxTensor, DataType::HALF, planDx, 1);
    initTensorValues(params.wTensor, DataType::HALF, w, 2);
    initTensorValues(params.dyTensor, DataType::HALF, dy, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;
    params.computeType = DataType::HALF;

    ConvolutionBwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planDx.memory().hostData();
    variantPack[2] = w.memory().hostData();
    variantPack[3] = dy.memory().hostData();

    CpuFpReferenceConvolution::dgrad<half, half, half, half>(
        directDx, w, dy, strides, dilation, padding);

    patient.execute(variantPack);

    EXPECT_EQ(static_cast<float>(planDx.getHostValue(firstIndex)), 2048.0f);
    EXPECT_EQ(static_cast<float>(directDx.getHostValue(firstIndex)), 2048.0f);
}

TEST(TestConvolutionBwdPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dxDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionBwdTensorBundle<float> tensorBundle(dxDims, wDims, dyDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<ConvolutionBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestConvolutionBwdPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dxDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionBwdTensorBundle<float> tensorBundle(dxDims, wDims, dyDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionBwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(2);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

// The builder asks acceptsConvolutionBwd: FLOAT io with a reduced-precision compute type is
// inside the rule, an INT8 operand is outside it.
TEST(TestConvolutionBwdPlanBuilder, IsApplicableFollowsTheRule)
{
    const std::vector<int64_t> dxDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionBwdTensorBundle<float> tensorBundle(dxDims, wDims, dyDims, 1, TensorLayout::NCHW);
    const ConvolutionBwdPlanBuilder patient;

    for(const auto computeType : {DataType::FLOAT, DataType::DOUBLE, DataType::HALF})
    {
        SCOPED_TRACE(EnumNameDataType(computeType));
        auto graphTuple = buildConvolutionBwdGraph(tensorBundle, DataType::FLOAT, computeType);
        auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            serializedGraph.data(), serializedGraph.size());
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    auto graphTuple = buildConvolutionBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());
    ASSERT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // dy (1), w (2) and dx (3), one at a time.
    for(const int64_t uid : {int64_t{1}, int64_t{2}, int64_t{3}})
    {
        SCOPED_TRACE(uid);
        // NOLINTBEGIN(misc-const-correctness) written through const_cast below
        const auto& tensorMap = graphWrap.getTensorMap();
        auto* tensor = const_cast<TensorAttributes*>(tensorMap.at(uid));
        // NOLINTEND(misc-const-correctness)
        const auto original = tensor->data_type();
        ASSERT_TRUE(tensor->mutate_data_type(DataType::INT8));
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMap));
        ASSERT_TRUE(tensor->mutate_data_type(original));
    }
}

TEST(TestConvolutionBwdPlanBuilder, IsApplicableAcceptsAndDeclinesModesAndShapes)
{
    const std::vector<int64_t> dxDims = {1, 4, 4, 4};
    const std::vector<int64_t> wDims = {4, 2, 3, 3};
    const std::vector<int64_t> dyDims = {1, 4, 2, 2};
    ConvolutionBwdTensorBundle<float> tensorBundle(dxDims, wDims, dyDims, 1, TensorLayout::NCHW);
    auto graphTuple = buildConvolutionBwdGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const ConvolutionBwdPlanBuilder patient;

    {
        auto convGraph = UnPackGraph(serializedGraph.data());
        convGraph->nodes[0]->attributes.AsConvolutionBwdAttributes()->conv_mode
            = ConvMode::CONVOLUTION;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, convGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    {
        auto unsetGraph = UnPackGraph(serializedGraph.data());
        unsetGraph->nodes[0]->attributes.AsConvolutionBwdAttributes()->conv_mode = ConvMode::UNSET;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, unsetGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    {
        auto zeroGraph = UnPackGraph(serializedGraph.data());
        zeroGraph->tensors[0]->dims[2] = 0;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, zeroGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    {
        auto badGroupGraph = UnPackGraph(serializedGraph.data());
        badGroupGraph->tensors[1]->dims[0] = 3; // w[0] = 3, dy[1] = 3 -> nGroups = 2
        badGroupGraph->tensors[0]->dims[1] = 3;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, badGroupGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    {
        auto pbvGraph = UnPackGraph(serializedGraph.data());
        pbvGraph->tensors[2]->is_runtime_pass_by_value = true;
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateGraph(fbb, pbvGraph.get()));
        const GraphWrapper wrap(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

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
}

TEST_F(TestConvolutionBwdPlan, ExecutePlanConvolutionModeAndQuantized)
{
    Tensor<int32_t> dx({1, 1, 1, 3});
    Tensor<int8_t> w({1, 1, 1, 2});
    Tensor<uint8_t> dy({1, 1, 1, 2});
    dy.setHostValue(uint8_t{2}, 0, 0, 0, 0);
    dy.setHostValue(uint8_t{5}, 0, 0, 0, 1);
    w.setHostValue(int8_t{3}, 0, 0, 0, 0);
    w.setHostValue(int8_t{-4}, 0, 0, 0, 1);

    ConvolutionBwdParams params;
    initTensorValues(params.dxTensor, DataType::INT32, dx, 1);
    initTensorValues(params.wTensor, DataType::INT8, w, 2);
    initTensorValues(params.dyTensor, DataType::UINT8, dy, 3);
    params.stride = {1, 1};
    params.dilation = {1, 1};
    params.prePadding = {0, 0};
    params.postPadding = {0, 0};
    params.convMode = ConvMode::CONVOLUTION;
    params.computeType = DataType::INT32;

    ConvolutionBwdPlan patient(std::move(params));
    const std::unordered_map<int64_t, void*> variantPack
        = {{1, dx.memory().hostData()}, {2, w.memory().hostData()}, {3, dy.memory().hostData()}};
    patient.execute(variantPack);

    // Flipped w = [-4, 3]: dx = [dy[0]*(-4), dy[0]*3 + dy[1]*(-4), dy[1]*3] = [-8, -14, 15]
    EXPECT_EQ(dx.getHostValue(0, 0, 0, 0), -8);
    EXPECT_EQ(dx.getHostValue(0, 0, 0, 1), -14);
    EXPECT_EQ(dx.getHostValue(0, 0, 0, 2), 15);
}
