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

// Convolution mode is cross-correlation with the filter reflected along both spatial axes: the
// plan must not compute cross-correlation for it (a 3x3 filter whose reflection differs).
TEST_F(TestConvolutionFwdPlan, ExecutePlanConvolutionModeReflectsTheFilter)
{
    const std::vector<int64_t> xDims = {1, 2, 5, 4};
    const std::vector<int64_t> wDims = {3, 2, 3, 3};
    const std::vector<int64_t> yDims = {1, 3, 5, 4};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {1, 1};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionFwdTensorBundle<float> planTensorBundle(
        xDims, wDims, yDims, seed, TensorLayout::NCHW);
    ConvolutionFwdTensorBundle<float> directTensorBundle(
        xDims, wDims, yDims, seed, TensorLayout::NCHW);

    // The direct reference gets the filter reflected by hand.
    Tensor<float> reflected(wDims, directTensorBundle.wTensor.strides());
    for(int64_t k = 0; k < wDims[0]; ++k)
    {
        for(int64_t c = 0; c < wDims[1]; ++c)
        {
            for(int64_t r = 0; r < wDims[2]; ++r)
            {
                for(int64_t s = 0; s < wDims[3]; ++s)
                {
                    reflected.setHostValue(directTensorBundle.wTensor.getHostValue(k, c, r, s),
                                           k,
                                           c,
                                           wDims[2] - 1 - r,
                                           wDims[3] - 1 - s);
                }
            }
        }
    }

    ConvolutionFwdParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.wTensor, DataType::FLOAT, planTensorBundle.wTensor, 2);
    initTensorValues(params.yTensor, DataType::FLOAT, planTensorBundle.yTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;
    params.convMode = ConvMode::CONVOLUTION;

    ConvolutionFwdPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.wTensor.memory().hostData();
    variantPack[3] = planTensorBundle.yTensor.memory().hostData();

    CpuFpReferenceConvolution::fprop<float, float, float, float>(directTensorBundle.xTensor,
                                                                 reflected,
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
