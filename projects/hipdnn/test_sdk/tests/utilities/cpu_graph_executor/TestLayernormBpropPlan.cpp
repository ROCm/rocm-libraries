// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include "LayernormGraphUtils.hpp"
#include "LayernormTensorBundles.hpp"
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceLayernorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/LayernormBpropPlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace ::testing;
using namespace hipdnn_sdk_test_utils;

template <typename T1, typename T2, typename T3>
struct TypeTriple
{
    using First = T1;
    using Second = T2;
    using Third = T3;
};

using LayernormBpropTypes = ::testing::Types<TypeTriple<float, float, float>,
                                             TypeTriple<half, half, float>,
                                             TypeTriple<bfloat16, bfloat16, float>,
                                             TypeTriple<float, half, float>,
                                             TypeTriple<half, float, float>,
                                             TypeTriple<double, double, double>>;

template <class T>
class LayernormBpropPlanTyped : public ::testing::Test
{
};

TYPED_TEST_SUITE(LayernormBpropPlanTyped, LayernormBpropTypes, );

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlan)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();

    EXPECT_TRUE(attributes.mean_tensor_uid().has_value());
    EXPECT_TRUE(attributes.inv_variance_tensor_uid().has_value());

    const auto& tensorMap = graphWrapper.getTensorMap();
    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                tensorMap.at(attributes.mean_tensor_uid().value()),
                                tensorMap.at(attributes.inv_variance_tensor_uid().value()),
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowMeanTensor = createShallowTensor<DyType>(
        params.meanTensor.value(),
        directTensorBundle.getTensor(attributes.mean_tensor_uid().value()).rawHostData());
    const auto shallowInvVarianceTensor = createShallowTensor<DyType>(
        params.invVarianceTensor.value(),
        directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    CpuFpReferenceLayernorm::bprop(*shallowDyTensor,
                                   *shallowXTensor,
                                   *shallowScaleTensor,
                                   *shallowDxTensor,
                                   *shallowDscaleTensor,
                                   *shallowDbiasTensor,
                                   hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON,
                                   shallowMeanTensor.get(),
                                   shallowInvVarianceTensor.get(),
                                   normalizedDimCount);

    LayernormBpropPlan bpropPlan(std::move(params));
    bpropPlan.execute(variantPack);

    const CpuFpReferenceValidation<DxType> cpuRefOutputValidationDx(
        layernorm::getTolerance<DxType>(), layernorm::getTolerance<DxType>());
    EXPECT_TRUE(
        cpuRefOutputValidationDx.allClose(directTensorBundle.getTensor(attributes.dx_tensor_uid()),
                                          planTensorBundle.getTensor(attributes.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleType> cpuRefOutputValidationDscaleDbias(
        layernorm::getTolerance<ScaleType>(), layernorm::getTolerance<ScaleType>());
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()),
        planTensorBundle.getTensor(attributes.dscale_tensor_uid())));
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()),
        planTensorBundle.getTensor(attributes.dbias_tensor_uid())));
}

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlanWithRuntimeEpsilonFromPack)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();

    // Pure runtime pass-by-value epsilon delivered through the variant pack.
    const auto runtimeGraph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   /*meanInvVar=*/true,
                                   /*onePadded=*/false,
                                   /*runtimeEpsilon=*/true);
    auto [runtimeSerialized, runtimeSerErr] = runtimeGraph->to_binary();
    ASSERT_TRUE(runtimeSerErr.is_good()) << runtimeSerErr.get_message();
    const GraphWrapper runtimeWrapper(runtimeSerialized.data(), runtimeSerialized.size());
    const INodeWrapper& runtimeNode = runtimeWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle runtimeBundle(runtimeNode, runtimeWrapper.getTensorMap(), seed);

    const auto& runtimeAttrs
        = runtimeNode
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();
    ASSERT_TRUE(runtimeAttrs.epsilon_tensor_uid().has_value());
    const auto epsilonHostValue = static_cast<float>(LAYERNORM_DEFAULT_EPSILON);
    *static_cast<float*>(
        runtimeBundle.tensors[runtimeAttrs.epsilon_tensor_uid().value()]->rawHostData())
        = epsilonHostValue;

    const auto& runtimeTensorMap = runtimeWrapper.getTensorMap();
    LayernormBpropParams runtimeParams(
        *runtimeTensorMap.at(runtimeAttrs.dy_tensor_uid()),
        *runtimeTensorMap.at(runtimeAttrs.x_tensor_uid()),
        *runtimeTensorMap.at(runtimeAttrs.scale_tensor_uid()),
        *runtimeTensorMap.at(runtimeAttrs.dx_tensor_uid()),
        *runtimeTensorMap.at(runtimeAttrs.dscale_tensor_uid()),
        *runtimeTensorMap.at(runtimeAttrs.dbias_tensor_uid()),
        normalizedDimCount,
        runtimeTensorMap.at(runtimeAttrs.mean_tensor_uid().value()),
        runtimeTensorMap.at(runtimeAttrs.inv_variance_tensor_uid().value()),
        runtimeTensorMap.at(runtimeAttrs.epsilon_tensor_uid().value()));
    const std::unordered_map<int64_t, void*> runtimeVariantPack = runtimeBundle.toHostVariantPack();
    LayernormBpropPlan runtimePlan(std::move(runtimeParams));
    runtimePlan.execute(runtimeVariantPack);

    // Baked-epsilon reference graph with the same seed and equal epsilon value.
    const auto bakedGraph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   /*meanInvVar=*/true);
    auto [bakedSerialized, bakedSerErr] = bakedGraph->to_binary();
    ASSERT_TRUE(bakedSerErr.is_good()) << bakedSerErr.get_message();
    const GraphWrapper bakedWrapper(bakedSerialized.data(), bakedSerialized.size());
    const INodeWrapper& bakedNode = bakedWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle bakedBundle(bakedNode, bakedWrapper.getTensorMap(), seed);

    const auto& bakedAttrs
        = bakedNode
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();
    const auto& bakedTensorMap = bakedWrapper.getTensorMap();
    LayernormBpropParams bakedParams(
        *bakedTensorMap.at(bakedAttrs.dy_tensor_uid()),
        *bakedTensorMap.at(bakedAttrs.x_tensor_uid()),
        *bakedTensorMap.at(bakedAttrs.scale_tensor_uid()),
        *bakedTensorMap.at(bakedAttrs.dx_tensor_uid()),
        *bakedTensorMap.at(bakedAttrs.dscale_tensor_uid()),
        *bakedTensorMap.at(bakedAttrs.dbias_tensor_uid()),
        normalizedDimCount,
        bakedTensorMap.at(bakedAttrs.mean_tensor_uid().value()),
        bakedTensorMap.at(bakedAttrs.inv_variance_tensor_uid().value()),
        bakedTensorMap.at(bakedAttrs.epsilon_tensor_uid().value()));
    const std::unordered_map<int64_t, void*> bakedVariantPack = bakedBundle.toHostVariantPack();
    LayernormBpropPlan bakedPlan(std::move(bakedParams));
    bakedPlan.execute(bakedVariantPack);

    const CpuFpReferenceValidation<DxType> cpuRefOutputValidationDx(
        layernorm::getTolerance<DxType>(), layernorm::getTolerance<DxType>());
    EXPECT_TRUE(
        cpuRefOutputValidationDx.allClose(bakedBundle.getTensor(bakedAttrs.dx_tensor_uid()),
                                          runtimeBundle.getTensor(runtimeAttrs.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleType> cpuRefOutputValidationDscaleDbias(
        layernorm::getTolerance<ScaleType>(), layernorm::getTolerance<ScaleType>());
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        bakedBundle.getTensor(bakedAttrs.dscale_tensor_uid()),
        runtimeBundle.getTensor(runtimeAttrs.dscale_tensor_uid())));
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        bakedBundle.getTensor(bakedAttrs.dbias_tensor_uid()),
        runtimeBundle.getTensor(runtimeAttrs.dbias_tensor_uid())));
}

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlanWithoutOptionals)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   false);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();

    EXPECT_FALSE(attributes.mean_tensor_uid().has_value());
    EXPECT_FALSE(attributes.inv_variance_tensor_uid().has_value());

    const auto& tensorMap = graphWrapper.getTensorMap();
    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                nullptr,
                                nullptr,
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    CpuFpReferenceLayernorm::bprop(
        *shallowDyTensor,
        *shallowXTensor,
        *shallowScaleTensor,
        *shallowDxTensor,
        *shallowDscaleTensor,
        *shallowDbiasTensor,
        hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON,
        static_cast<const hipdnn_data_sdk::utilities::TensorBase<DyType>*>(nullptr),
        static_cast<const hipdnn_data_sdk::utilities::TensorBase<DyType>*>(nullptr),
        normalizedDimCount);

    LayernormBpropPlan bpropPlan(std::move(params));
    bpropPlan.execute(variantPack);

    const CpuFpReferenceValidation<DxType> cpuRefOutputValidationDx(
        layernorm::getTolerance<DxType>(), layernorm::getTolerance<DxType>());
    EXPECT_TRUE(
        cpuRefOutputValidationDx.allClose(directTensorBundle.getTensor(attributes.dx_tensor_uid()),
                                          planTensorBundle.getTensor(attributes.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleType> cpuRefOutputValidationDscaleDbias(
        layernorm::getTolerance<ScaleType>(), layernorm::getTolerance<ScaleType>());
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()),
        planTensorBundle.getTensor(attributes.dscale_tensor_uid())));
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()),
        planTensorBundle.getTensor(attributes.dbias_tensor_uid())));
}

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlanOnePaddedNormalizedDimCount2)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 2;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   true,
                                   true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();

    EXPECT_TRUE(attributes.mean_tensor_uid().has_value());
    EXPECT_TRUE(attributes.inv_variance_tensor_uid().has_value());

    const auto& tensorMap = graphWrapper.getTensorMap();
    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                tensorMap.at(attributes.mean_tensor_uid().value()),
                                tensorMap.at(attributes.inv_variance_tensor_uid().value()),
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowMeanTensor = createShallowTensor<DyType>(
        params.meanTensor.value(),
        directTensorBundle.getTensor(attributes.mean_tensor_uid().value()).rawHostData());
    const auto shallowInvVarianceTensor = createShallowTensor<DyType>(
        params.invVarianceTensor.value(),
        directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    CpuFpReferenceLayernorm::bprop(*shallowDyTensor,
                                   *shallowXTensor,
                                   *shallowScaleTensor,
                                   *shallowDxTensor,
                                   *shallowDscaleTensor,
                                   *shallowDbiasTensor,
                                   hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON,
                                   shallowMeanTensor.get(),
                                   shallowInvVarianceTensor.get(),
                                   normalizedDimCount);

    LayernormBpropPlan bpropPlan(std::move(params));
    bpropPlan.execute(variantPack);

    const CpuFpReferenceValidation<DxType> cpuRefOutputValidationDx(
        layernorm::getTolerance<DxType>(), layernorm::getTolerance<DxType>());
    EXPECT_TRUE(
        cpuRefOutputValidationDx.allClose(directTensorBundle.getTensor(attributes.dx_tensor_uid()),
                                          planTensorBundle.getTensor(attributes.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleType> cpuRefOutputValidationDscaleDbias(
        layernorm::getTolerance<ScaleType>(), layernorm::getTolerance<ScaleType>());
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()),
        planTensorBundle.getTensor(attributes.dscale_tensor_uid())));
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()),
        planTensorBundle.getTensor(attributes.dbias_tensor_uid())));
}

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlanTrainingPhase)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    EXPECT_TRUE(attributes.mean_tensor_uid().has_value());
    EXPECT_TRUE(attributes.inv_variance_tensor_uid().has_value());

    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                tensorMap.at(attributes.mean_tensor_uid().value()),
                                tensorMap.at(attributes.inv_variance_tensor_uid().value()),
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowMeanTensor = createShallowTensor<DyType>(
        params.meanTensor.value(),
        directTensorBundle.getTensor(attributes.mean_tensor_uid().value()).rawHostData());
    const auto shallowInvVarianceTensor = createShallowTensor<DyType>(
        params.invVarianceTensor.value(),
        directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    CpuFpReferenceLayernorm::bprop(*shallowDyTensor,
                                   *shallowXTensor,
                                   *shallowScaleTensor,
                                   *shallowDxTensor,
                                   *shallowDscaleTensor,
                                   *shallowDbiasTensor,
                                   hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON,
                                   shallowMeanTensor.get(),
                                   shallowInvVarianceTensor.get(),
                                   normalizedDimCount);

    LayernormBpropPlan bpropPlan(std::move(params));
    bpropPlan.execute(variantPack);

    const CpuFpReferenceValidation<DxType> cpuRefOutputValidationDx(
        layernorm::getTolerance<DxType>(), layernorm::getTolerance<DxType>());
    EXPECT_TRUE(
        cpuRefOutputValidationDx.allClose(directTensorBundle.getTensor(attributes.dx_tensor_uid()),
                                          planTensorBundle.getTensor(attributes.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleType> cpuRefOutputValidationDscaleDbias(
        layernorm::getTolerance<ScaleType>(), layernorm::getTolerance<ScaleType>());
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()),
        planTensorBundle.getTensor(attributes.dscale_tensor_uid())));
    EXPECT_TRUE(cpuRefOutputValidationDscaleDbias.allClose(
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()),
        planTensorBundle.getTensor(attributes.dbias_tensor_uid())));

    const CpuFpReferenceValidation<DyType> cpuRefOutputValidationY(
        layernorm::getTolerance<DyType>(), layernorm::getTolerance<DyType>());
    if(attributes.mean_tensor_uid().has_value())
    {
        EXPECT_TRUE(cpuRefOutputValidationY.allClose(
            directTensorBundle.getTensor(attributes.mean_tensor_uid().value()),
            planTensorBundle.getTensor(attributes.mean_tensor_uid().value())));
    }

    if(attributes.inv_variance_tensor_uid().has_value())
    {
        EXPECT_TRUE(cpuRefOutputValidationY.allClose(
            directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()),
            planTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value())));
    }
}

TYPED_TEST(LayernormBpropPlanTyped, ExecutePlanGetOutputTensorIds)
{
    using DyType = typename TypeParam::First;
    using DxType = typename TypeParam::Second;
    using ScaleType = typename TypeParam::Third;

    const std::vector<int64_t> dims = {6, 3, 32, 32};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph
        = buildLayernormBpropGraph(hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<ScaleType>(),
                                   hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                   DataType::FLOAT,
                                   dims,
                                   normalizedDimCount,
                                   TensorLayout::NHWC,
                                   true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    EXPECT_TRUE(attributes.mean_tensor_uid().has_value());
    EXPECT_TRUE(attributes.inv_variance_tensor_uid().has_value());

    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                tensorMap.at(attributes.mean_tensor_uid().value()),
                                tensorMap.at(attributes.inv_variance_tensor_uid().value()),
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr);

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowMeanTensor = createShallowTensor<DyType>(
        params.meanTensor.value(),
        directTensorBundle.getTensor(attributes.mean_tensor_uid().value()).rawHostData());
    const auto shallowInvVarianceTensor = createShallowTensor<DyType>(
        params.invVarianceTensor.value(),
        directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    CpuFpReferenceLayernorm::bprop(*shallowDyTensor,
                                   *shallowXTensor,
                                   *shallowScaleTensor,
                                   *shallowDxTensor,
                                   *shallowDscaleTensor,
                                   *shallowDbiasTensor,
                                   hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON,
                                   shallowMeanTensor.get(),
                                   shallowInvVarianceTensor.get(),
                                   normalizedDimCount);

    const std::vector<int64_t> expectedIds
        = {params.dxTensor.uid, params.dscaleTensor.uid, params.dbiasTensor.uid};
    const LayernormBpropPlan bpropPlan(std::move(params));
    EXPECT_EQ(bpropPlan.getOutputTensorIds(), expectedIds);
}

TEST(TestLayernormBpropPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const int64_t normalizedDimCount = 3;
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const LayernormBpropPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<LayernormBpropPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestLayernormBpropPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const int64_t normalizedDimCount = 3;
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const LayernormBpropPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(5);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestLayernormBpropPlanBuilder, PlanConstructionTrainingPhase)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const int64_t normalizedDimCount = 3;
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const LayernormBpropPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<LayernormBpropPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestLayernormBpropPlanBuilder, IsApplicableTrainingPhase)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const int64_t normalizedDimCount = 3;
    const auto graph = buildLayernormBpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const LayernormBpropPlanBuilder floatPlanBuilder;

    EXPECT_TRUE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // A statistic the node names must be in the graph
    const auto meanUid = graphWrapper.getNode(0)
                             .attributes_as_LayernormBackwardAttributes()
                             ->mean_tensor_uid()
                             .value();
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(meanUid);
    EXPECT_FALSE(floatPlanBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestLayernormBpropPlanBuilder, IsApplicableAndBuildNodePlanInvalidAttributes)
{
    const std::vector<int64_t> dims = {1, 1, 1, 1};
    const int64_t normalizedDimCount = 3;
    // Fprop instead of bprop to get wrong attributes
    const auto graph = buildLayernormFpropGraph(DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());

    const LayernormBpropPlanBuilder floatPlanBuilder;

    EXPECT_FALSE(
        floatPlanBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    EXPECT_THROW(floatPlanBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0)),
                 std::runtime_error);
}

template <typename DyT, typename DxT, typename ScaleBiasT, typename StatsT, typename ComputeT>
struct LayernormBpropPlanTypes
{
    using Dy = DyT;
    using Dx = DxT;
    using ScaleBias = ScaleBiasT;
    using Stats = StatsT;
    using Compute = ComputeT;
};

// Mixed storage types, and every compute type the rule accepts: the plan converts operands at
// run time and must match the reference instantiated on those storage types.
using LayernormBpropMixedTypes
    = ::testing::Types<LayernormBpropPlanTypes<half, half, float, float, float>,
                       LayernormBpropPlanTypes<float, bfloat16, float, float, float>,
                       LayernormBpropPlanTypes<half, half, half, half, float>,
                       LayernormBpropPlanTypes<float, float, float, half, float>,
                       LayernormBpropPlanTypes<half, half, half, half, half>,
                       LayernormBpropPlanTypes<bfloat16, bfloat16, bfloat16, bfloat16, bfloat16>,
                       LayernormBpropPlanTypes<float, float, float, float, double>>;

template <class T>
class LayernormBpropPlanMixedTyped : public ::testing::Test
{
};

TYPED_TEST_SUITE(LayernormBpropPlanMixedTyped, LayernormBpropMixedTypes, );

TYPED_TEST(LayernormBpropPlanMixedTyped, ExecutePlanMatchesTypedReference)
{
    using DyType = typename TypeParam::Dy;
    using DxType = typename TypeParam::Dx;
    using ScaleBiasType = typename TypeParam::ScaleBias;
    using StatsType = typename TypeParam::Stats;
    using ComputeType = typename TypeParam::Compute;

    const std::vector<int64_t> dims = {6, 3, 8, 8};
    const int64_t normalizedDimCount = 3;
    const unsigned int seed = getGlobalTestSeed();
    const auto graph = buildLayernormBpropGraph(nativeTypeToDataType<DyType>(),
                                                nativeTypeToDataType<DxType>(),
                                                nativeTypeToDataType<ScaleBiasType>(),
                                                nativeTypeToDataType<StatsType>(),
                                                nativeTypeToDataType<ComputeType>(),
                                                dims,
                                                normalizedDimCount,
                                                TensorLayout::NHWC,
                                                true);
    auto [serializedGraph, serErr] = graph->to_binary();
    ASSERT_TRUE(serErr.is_good()) << serErr.get_message();
    const GraphWrapper graphWrapper(serializedGraph.data(), serializedGraph.size());
    const INodeWrapper& node = graphWrapper.getNodeWrapper(0);
    LayernormBpropTensorBundle planTensorBundle(node, graphWrapper.getTensorMap(), seed);
    LayernormBpropTensorBundle directTensorBundle(node, graphWrapper.getTensorMap(), seed);

    const auto& attributes
        = node.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormBackwardAttributes>();
    const auto& tensorMap = graphWrapper.getTensorMap();

    // The rule accepts this node and the plan builder applies to it
    const LayernormBpropPlanBuilder builder;
    ASSERT_TRUE(builder.isApplicable(graphWrapper.getNode(0), tensorMap));

    LayernormBpropParams params(*tensorMap.at(attributes.dy_tensor_uid()),
                                *tensorMap.at(attributes.x_tensor_uid()),
                                *tensorMap.at(attributes.scale_tensor_uid()),
                                *tensorMap.at(attributes.dx_tensor_uid()),
                                *tensorMap.at(attributes.dscale_tensor_uid()),
                                *tensorMap.at(attributes.dbias_tensor_uid()),
                                normalizedDimCount,
                                tensorMap.at(attributes.mean_tensor_uid().value()),
                                tensorMap.at(attributes.inv_variance_tensor_uid().value()),
                                attributes.epsilon_tensor_uid().has_value()
                                    ? tensorMap.at(attributes.epsilon_tensor_uid().value())
                                    : nullptr,
                                graphWrapper.getNode(0).compute_data_type());

    const std::unordered_map<int64_t, void*> variantPack = planTensorBundle.toHostVariantPack();

    const auto shallowDyTensor = createShallowTensor<DyType>(
        params.dyTensor, directTensorBundle.getTensor(attributes.dy_tensor_uid()).rawHostData());
    const auto shallowXTensor = createShallowTensor<DxType>(
        params.xTensor, directTensorBundle.getTensor(attributes.x_tensor_uid()).rawHostData());
    const auto shallowScaleTensor = createShallowTensor<ScaleBiasType>(
        params.scaleTensor,
        directTensorBundle.getTensor(attributes.scale_tensor_uid()).rawHostData());
    const auto shallowMeanTensor = createShallowTensor<StatsType>(
        params.meanTensor.value(),
        directTensorBundle.getTensor(attributes.mean_tensor_uid().value()).rawHostData());
    const auto shallowInvVarianceTensor = createShallowTensor<StatsType>(
        params.invVarianceTensor.value(),
        directTensorBundle.getTensor(attributes.inv_variance_tensor_uid().value()).rawHostData());
    const auto shallowDxTensor = createShallowTensor<DxType>(
        params.dxTensor, directTensorBundle.getTensor(attributes.dx_tensor_uid()).rawHostData());
    const auto shallowDscaleTensor = createShallowTensor<ScaleBiasType>(
        params.dscaleTensor,
        directTensorBundle.getTensor(attributes.dscale_tensor_uid()).rawHostData());
    const auto shallowDbiasTensor = createShallowTensor<ScaleBiasType>(
        params.dbiasTensor,
        directTensorBundle.getTensor(attributes.dbias_tensor_uid()).rawHostData());

    // The epsilon the graph bakes is a float
    const double epsilon = static_cast<double>(static_cast<float>(LAYERNORM_DEFAULT_EPSILON));
    CpuFpReferenceLayernorm::bprop<DyType, ScaleBiasType, DxType, StatsType, ComputeType>(
        *shallowDyTensor,
        *shallowXTensor,
        *shallowScaleTensor,
        *shallowDxTensor,
        *shallowDscaleTensor,
        *shallowDbiasTensor,
        epsilon,
        shallowMeanTensor.get(),
        shallowInvVarianceTensor.get(),
        normalizedDimCount);

    LayernormBpropPlan bpropPlan(std::move(params));
    bpropPlan.execute(variantPack);

    // The same arithmetic on the same values: the results are identical
    const CpuFpReferenceValidation<DxType> dxValidation(0.0, 0.0);
    EXPECT_TRUE(dxValidation.allClose(directTensorBundle.getTensor(attributes.dx_tensor_uid()),
                                      planTensorBundle.getTensor(attributes.dx_tensor_uid())));
    const CpuFpReferenceValidation<ScaleBiasType> weightsValidation(0.0, 0.0);
    EXPECT_TRUE(
        weightsValidation.allClose(directTensorBundle.getTensor(attributes.dscale_tensor_uid()),
                                   planTensorBundle.getTensor(attributes.dscale_tensor_uid())));
    EXPECT_TRUE(
        weightsValidation.allClose(directTensorBundle.getTensor(attributes.dbias_tensor_uid()),
                                   planTensorBundle.getTensor(attributes.dbias_tensor_uid())));
}
