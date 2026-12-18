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
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionWrwPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

class TestConvolutionWrwPlan : public ::testing::Test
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

    // Two identical sets of HALF operands: one for the plan, one for the direct reference call.
    struct HalfBundles
    {
        ConvolutionWrwTensorBundle<half> plan;
        ConvolutionWrwTensorBundle<half> direct;
    };

    static HalfBundles halfOperandsBundles()
    {
        const std::vector<int64_t> xDims = {1, 2, 6, 6};
        const std::vector<int64_t> dwDims = {3, 2, 3, 3};
        const std::vector<int64_t> dyDims = {1, 3, 4, 4};
        const unsigned int seed = getGlobalTestSeed();
        return {ConvolutionWrwTensorBundle<half>(xDims, dwDims, dyDims, seed, TensorLayout::NHWC),
                ConvolutionWrwTensorBundle<half>(xDims, dwDims, dyDims, seed, TensorLayout::NHWC)};
    }

    static void executeHalfPlan(ConvolutionWrwTensorBundle<half>& bundle,
                                DataType computeType,
                                const std::vector<int64_t>& strides,
                                const std::vector<int64_t>& dilation,
                                const std::vector<int64_t>& padding)
    {
        ConvolutionWrwParams params;
        initTensorValues(params.xTensor, DataType::HALF, bundle.xTensor, 1);
        initTensorValues(params.dwTensor, DataType::HALF, bundle.dwTensor, 2);
        initTensorValues(params.dyTensor, DataType::HALF, bundle.dyTensor, 3);
        params.stride = strides;
        params.dilation = dilation;
        params.prePadding = padding;
        params.postPadding = padding;
        params.computeType = computeType;

        ConvolutionWrwPlan patient(std::move(params));

        std::unordered_map<int64_t, void*> variantPack;
        variantPack[1] = bundle.xTensor.memory().hostData();
        variantPack[2] = bundle.dwTensor.memory().hostData();
        variantPack[3] = bundle.dyTensor.memory().hostData();
        patient.execute(variantPack);
    }
};

TEST_F(TestConvolutionWrwPlan, ExecutePlan)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> dwDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionWrwTensorBundle<float> planTensorBundle(
        xDims, dwDims, dyDims, seed, TensorLayout::NHWC);
    ConvolutionWrwTensorBundle<float> directTensorBundle(
        xDims, dwDims, dyDims, seed, TensorLayout::NHWC);

    ConvolutionWrwParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.dwTensor, DataType::FLOAT, planTensorBundle.dwTensor, 2);
    initTensorValues(params.dyTensor, DataType::FLOAT, planTensorBundle.dyTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;

    ConvolutionWrwPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.dwTensor.memory().hostData();
    variantPack[3] = planTensorBundle.dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, float>(directTensorBundle.xTensor,
                                                                 directTensorBundle.dwTensor,
                                                                 directTensorBundle.dyTensor,
                                                                 strides,
                                                                 dilation,
                                                                 padding);

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(conv::getToleranceWrw<float>(),
                                                                 conv::getToleranceWrw<float>());

    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directTensorBundle.dwTensor, planTensorBundle.dwTensor));
}

// HALF operands with FLOAT compute: the plan converts to float at load and back at store, which
// is exactly what the storage-typed kernel does with wgrad<half, half, half, float>.
TEST_F(TestConvolutionWrwPlan, ExecutePlanConvertsStorageToComputeType)
{
    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    auto bundles = halfOperandsBundles();
    executeHalfPlan(bundles.plan, DataType::FLOAT, strides, dilation, padding);
    CpuFpReferenceConvolution::wgrad<half, half, half, float>(bundles.direct.xTensor,
                                                              bundles.direct.dwTensor,
                                                              bundles.direct.dyTensor,
                                                              strides,
                                                              dilation,
                                                              padding);

    expectBitIdentical(bundles.direct.dwTensor, bundles.plan.dwTensor);
}

// The plan follows the node's compute type: HALF compute accumulates in half, as
// wgrad<half, half, half, half> does. It used to accumulate in float whatever the node said.
TEST_F(TestConvolutionWrwPlan, ExecutePlanFollowsNodeComputeType)
{
    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {0, 0};

    auto bundles = halfOperandsBundles();
    executeHalfPlan(bundles.plan, DataType::HALF, strides, dilation, padding);
    CpuFpReferenceConvolution::wgrad<half, half, half, half>(bundles.direct.xTensor,
                                                             bundles.direct.dwTensor,
                                                             bundles.direct.dyTensor,
                                                             strides,
                                                             dilation,
                                                             padding);

    expectBitIdentical(bundles.direct.dwTensor, bundles.plan.dwTensor);
}

// Convolution mode is cross-correlation with the filter reflected along both spatial axes: the
// plan's dw must be the cross-correlation wgrad, reflected by hand.
TEST_F(TestConvolutionWrwPlan, ExecutePlanConvolutionModeReflectsTheFilter)
{
    const std::vector<int64_t> xDims = {1, 2, 5, 4};
    const std::vector<int64_t> dwDims = {3, 2, 3, 3};
    const std::vector<int64_t> dyDims = {1, 3, 5, 4};

    const std::vector<int64_t> strides = {1, 1};
    const std::vector<int64_t> dilation = {1, 1};
    const std::vector<int64_t> padding = {1, 1};

    const unsigned int seed = getGlobalTestSeed();
    ConvolutionWrwTensorBundle<float> planTensorBundle(
        xDims, dwDims, dyDims, seed, TensorLayout::NCHW);
    ConvolutionWrwTensorBundle<float> directTensorBundle(
        xDims, dwDims, dyDims, seed, TensorLayout::NCHW);

    ConvolutionWrwParams params;
    initTensorValues(params.xTensor, DataType::FLOAT, planTensorBundle.xTensor, 1);
    initTensorValues(params.dwTensor, DataType::FLOAT, planTensorBundle.dwTensor, 2);
    initTensorValues(params.dyTensor, DataType::FLOAT, planTensorBundle.dyTensor, 3);
    params.stride = strides;
    params.dilation = dilation;
    params.prePadding = padding;
    params.postPadding = padding;
    params.convMode = ConvMode::CONVOLUTION;

    ConvolutionWrwPlan patient(std::move(params));

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = planTensorBundle.xTensor.memory().hostData();
    variantPack[2] = planTensorBundle.dwTensor.memory().hostData();
    variantPack[3] = planTensorBundle.dyTensor.memory().hostData();

    CpuFpReferenceConvolution::wgrad<float, float, float, float>(directTensorBundle.xTensor,
                                                                 directTensorBundle.dwTensor,
                                                                 directTensorBundle.dyTensor,
                                                                 strides,
                                                                 dilation,
                                                                 padding);
    // The cross-correlation gradient, reflected by hand.
    Tensor<float> expected(dwDims, directTensorBundle.dwTensor.strides());
    for(int64_t k = 0; k < dwDims[0]; ++k)
    {
        for(int64_t c = 0; c < dwDims[1]; ++c)
        {
            for(int64_t r = 0; r < dwDims[2]; ++r)
            {
                for(int64_t s = 0; s < dwDims[3]; ++s)
                {
                    expected.setHostValue(directTensorBundle.dwTensor.getHostValue(k, c, r, s),
                                          k,
                                          c,
                                          dwDims[2] - 1 - r,
                                          dwDims[3] - 1 - s);
                }
            }
        }
    }

    patient.execute(variantPack);

    const CpuFpReferenceValidation<float> cpuRefOutputValidation(conv::getToleranceWrw<float>(),
                                                                 conv::getToleranceWrw<float>());

    EXPECT_TRUE(cpuRefOutputValidation.allClose(expected, planTensorBundle.dwTensor));
}

TEST(TestConvolutionWrwPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> dwDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionWrwTensorBundle<float> tensorBundle(xDims, dwDims, dyDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionWrwGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionWrwPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<ConvolutionWrwPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestConvolutionWrwPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> dwDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionWrwTensorBundle<float> tensorBundle(xDims, dwDims, dyDims, 1, TensorLayout::NCHW);

    auto graphTuple = buildConvolutionWrwGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);

    const auto& graph = std::get<0>(graphTuple);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());

    const ConvolutionWrwPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(2);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

// The builder asks acceptsConvolutionWrw: FLOAT io with a reduced-precision compute type is
// inside the rule, an INT8 operand is outside it.
TEST(TestConvolutionWrwPlanBuilder, IsApplicableFollowsTheRule)
{
    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> dwDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 2, 2};

    ConvolutionWrwTensorBundle<float> tensorBundle(xDims, dwDims, dyDims, 1, TensorLayout::NCHW);
    const ConvolutionWrwPlanBuilder patient;

    for(const auto computeType : {DataType::FLOAT, DataType::DOUBLE, DataType::HALF})
    {
        SCOPED_TRACE(EnumNameDataType(computeType));
        auto graphTuple = buildConvolutionWrwGraph(tensorBundle, DataType::FLOAT, computeType);
        auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
        ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            serializedGraph.data(), serializedGraph.size());
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    auto graphTuple = buildConvolutionWrwGraph(tensorBundle, DataType::FLOAT, DataType::FLOAT);
    auto [serializedGraph, serErr] = std::get<0>(graphTuple)->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        serializedGraph.data(), serializedGraph.size());
    ASSERT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // dy (1), x (2) and dw (3), one at a time.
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
