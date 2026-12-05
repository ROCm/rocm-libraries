// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::GetGraph;
using hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;
using hipdnn_flatbuffers_sdk::data_objects::PaddingMode;
using hipdnn_flatbuffers_sdk::data_objects::ReductionMode;
using hipdnn_flatbuffers_sdk::data_objects::ResampleMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorValue;
using hipdnn_test_sdk::utilities::createReductionGraph;
using hipdnn_test_sdk::utilities::createResampleFwdGraph;
using hipdnn_test_sdk::utilities::createRMSNormFwdGraph;
using hipdnn_test_sdk::utilities::createValidMxMatmulGraph;
using hipdnn_test_sdk::utilities::ReductionGraphSpec;
using hipdnn_test_sdk::utilities::ResampleFwdGraphSpec;
using hipdnn_test_sdk::utilities::RMSNormFwdGraphSpec;
using hipdnn_test_sdk::utilities::RMSNormTensorSpec;
namespace
{

std::vector<int64_t> toVector(const flatbuffers::Vector<int64_t>& values)
{
    return {values.begin(), values.end()};
}

std::vector<int64_t> tensorStrides(const flatbuffers::FlatBufferBuilder& builder,
                                   const std::string& name)
{
    const auto* graph = GetGraph(builder.GetBufferPointer());
    for(const auto* tensor : *graph->tensors())
    {
        if(tensor->name()->str() == name)
        {
            return {tensor->strides()->begin(), tensor->strides()->end()};
        }
    }
    ADD_FAILURE() << "no tensor named " << name;
    return {};
}

// Builds the default MX matmul graph (scale A {32, 4}, scale B {4, 32}) with the given
// scale strides; an empty vector keeps the helper's default.
flatbuffers::FlatBufferBuilder
    createMxMatmulGraphWithScaleStrides(const std::vector<int64_t>& scaleAStrides,
                                        const std::vector<int64_t>& scaleBStrides)
{
    return createValidMxMatmulGraph({32, 128},
                                    {1, 32},
                                    {128, 32},
                                    {32, 1},
                                    {32, 32},
                                    {32, 1},
                                    {32, 4},
                                    {4, 32},
                                    DataType::FP8_E4M3,
                                    DataType::HALF,
                                    DataType::FP8_E8M0,
                                    DataType::FP8_E8M0,
                                    DataType::FLOAT,
                                    32,
                                    false,
                                    false,
                                    DataType::UNSET,
                                    scaleAStrides,
                                    scaleBStrides);
}

} // namespace

// ============================================================================
// ReductionGraphSpec and createReductionGraph
// ============================================================================

TEST(TestReductionGraphSpec, PackedSetsModeDimsPackedStridesAndDataType)
{
    const auto spec
        = ReductionGraphSpec::packed(ReductionMode::MUL, {2, 3, 4}, {2, 1, 1}, DataType::HALF);

    EXPECT_EQ(spec.mode, ReductionMode::MUL);
    EXPECT_EQ(spec.x.dims, (std::vector<int64_t>{2, 3, 4}));
    ASSERT_TRUE(spec.x.strides.has_value());
    EXPECT_EQ(*spec.x.strides, (std::vector<int64_t>{12, 4, 1}));
    EXPECT_EQ(spec.y.dims, (std::vector<int64_t>{2, 1, 1}));
    ASSERT_TRUE(spec.y.strides.has_value());
    EXPECT_EQ(*spec.y.strides, (std::vector<int64_t>{1, 1, 1}));
    EXPECT_EQ(spec.dataType, DataType::HALF);
    EXPECT_EQ(spec.outputDataType(), DataType::HALF);
}

TEST(TestCreateReductionGraph, LeavesOutTensorNotInGraph)
{
    ReductionGraphSpec spec;
    spec.y.inGraph = false;

    const auto builder = createReductionGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 1u);
    EXPECT_EQ(graph->tensors()->Get(0)->uid(), ReductionGraphSpec::X_UID);
    // The node still names y, so its output uid dangles.
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ReductionAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->out_tensor_uid(), ReductionGraphSpec::Y_UID);
}

TEST(TestCreateReductionGraph, WritesNoStridesWhenUnset)
{
    ReductionGraphSpec spec;
    spec.x.strides = std::nullopt;

    const auto builder = createReductionGraph(spec);
    const auto* tensors = GetGraph(builder.GetBufferPointer())->tensors();

    ASSERT_EQ(tensors->size(), 2u);
    EXPECT_EQ(tensors->Get(0)->strides(), nullptr);
    ASSERT_NE(tensors->Get(1)->strides(), nullptr);
    EXPECT_EQ(toVector(*tensors->Get(1)->strides()), *spec.y.strides);
}

TEST(TestCreateReductionGraph, EmitsInPlaceTensorOnce)
{
    ReductionGraphSpec spec;
    spec.y.uid = spec.x.uid;

    const auto builder = createReductionGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 1u);
    EXPECT_EQ(graph->tensors()->Get(0)->name()->str(), "x");
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ReductionAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->in_tensor_uid(), ReductionGraphSpec::X_UID);
    EXPECT_EQ(attributes->out_tensor_uid(), ReductionGraphSpec::X_UID);
}

// ============================================================================
// createValidMxMatmulGraph scale strides
// ============================================================================

TEST(TestCreateValidMxMatmulGraph, DefaultsToRowMajorScaleStrides)
{
    const auto builder = createValidMxMatmulGraph();

    EXPECT_EQ(tensorStrides(builder, "scale_a"), (std::vector<int64_t>{4, 1}));
    EXPECT_EQ(tensorStrides(builder, "scale_b"), (std::vector<int64_t>{32, 1}));
}

TEST(TestCreateValidMxMatmulGraph, UsesGivenScaleStrides)
{
    const auto builder = createMxMatmulGraphWithScaleStrides({1, 32}, {1, 4});

    EXPECT_EQ(tensorStrides(builder, "scale_a"), (std::vector<int64_t>{1, 32}));
    EXPECT_EQ(tensorStrides(builder, "scale_b"), (std::vector<int64_t>{1, 4}));
    EXPECT_EQ(tensorStrides(builder, "x_a"), (std::vector<int64_t>{1, 32}));
    EXPECT_EQ(tensorStrides(builder, "x_b"), (std::vector<int64_t>{32, 1}));
}

TEST(TestCreateValidMxMatmulGraph, OverridesEachScaleSeparately)
{
    const auto onlyA = createMxMatmulGraphWithScaleStrides({1, 32}, {});
    EXPECT_EQ(tensorStrides(onlyA, "scale_a"), (std::vector<int64_t>{1, 32}));
    EXPECT_EQ(tensorStrides(onlyA, "scale_b"), (std::vector<int64_t>{32, 1}));

    const auto onlyB = createMxMatmulGraphWithScaleStrides({}, {1, 4});
    EXPECT_EQ(tensorStrides(onlyB, "scale_a"), (std::vector<int64_t>{4, 1}));
    EXPECT_EQ(tensorStrides(onlyB, "scale_b"), (std::vector<int64_t>{1, 4}));
}

// ============================================================================
// ResampleFwdGraphSpec and createResampleFwdGraph
// ============================================================================

TEST(TestResampleFwdGraphSpec, PackedSizesFloorModeOutputAndMatchesPaddingMode)
{
    // Y: H = (7 + 2 - 3) / 2 + 1 = 4, W = (5 - 2) / 1 + 1 = 4.
    const auto spec = ResampleFwdGraphSpec::packed(ResampleMode::AVGPOOL_INCLUDE_PADDING,
                                                   {1, 2, 7, 5},
                                                   {3, 2},
                                                   {2, 1},
                                                   {1, 0},
                                                   DataType::HALF);

    EXPECT_EQ(spec.mode, ResampleMode::AVGPOOL_INCLUDE_PADDING);
    EXPECT_EQ(spec.paddingMode, PaddingMode::ZERO_PAD);
    EXPECT_EQ(spec.x.dims, (std::vector<int64_t>{1, 2, 7, 5}));
    EXPECT_EQ(spec.x.strides, (std::vector<int64_t>{70, 35, 5, 1}));
    EXPECT_EQ(spec.x.dataType, DataType::HALF);
    EXPECT_EQ(spec.y.dims, (std::vector<int64_t>{1, 2, 4, 4}));
    EXPECT_EQ(spec.y.strides, (std::vector<int64_t>{32, 16, 4, 1}));
    EXPECT_EQ(spec.y.dataType, DataType::HALF);
    EXPECT_EQ(spec.window, (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(spec.stride, (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(spec.prePadding, (std::vector<int64_t>{1, 0}));
    EXPECT_EQ(spec.postPadding, (std::vector<int64_t>{1, 0}));
    EXPECT_FALSE(spec.index.has_value());
    EXPECT_FALSE(spec.generateIndex.has_value());
}

TEST(TestResampleFwdGraphSpec, PackedWithIndexTypeAddsChannelsFirstIndexShapedLikeY)
{
    const auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                                   {2, 3, 6, 6},
                                                   {3, 3},
                                                   {2, 2},
                                                   {1, 1},
                                                   DataType::FLOAT,
                                                   DataType::INT8);

    EXPECT_EQ(spec.paddingMode, PaddingMode::NEG_INF_PAD);
    ASSERT_TRUE(spec.index.has_value());
    EXPECT_EQ(spec.index->uid, ResampleFwdGraphSpec::INDEX_UID);
    EXPECT_EQ(spec.index->dims, spec.y.dims);
    EXPECT_EQ(spec.index->strides, (std::vector<int64_t>{27, 9, 3, 1}));
    EXPECT_EQ(spec.index->dataType, DataType::INT8);
    EXPECT_EQ(spec.generateIndex, std::optional<bool>(true));
}

TEST(TestResampleFwdGraphSpec, MakeChannelsLastRestridesXAndYButNotTheIndex)
{
    auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                             {2, 3, 6, 6},
                                             {3, 3},
                                             {2, 2},
                                             {1, 1},
                                             DataType::FLOAT,
                                             DataType::INT32);
    spec.makeChannelsLast();

    EXPECT_EQ(spec.x.strides, (std::vector<int64_t>{108, 1, 18, 3}));
    EXPECT_EQ(spec.y.strides, (std::vector<int64_t>{27, 1, 9, 3}));
    ASSERT_TRUE(spec.index.has_value());
    EXPECT_EQ(spec.index->strides, (std::vector<int64_t>{27, 9, 3, 1}));
}

TEST(TestCreateResampleFwdGraph, WritesTensorsAndNodeAttributes)
{
    auto spec = ResampleFwdGraphSpec::packed(ResampleMode::MAXPOOL,
                                             {2, 3, 6, 6},
                                             {3, 3},
                                             {2, 2},
                                             {1, 1},
                                             DataType::FLOAT,
                                             DataType::INT32);
    spec.computeDataType = DataType::HALF;

    const auto builder = createResampleFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 3u);
    EXPECT_EQ(graph->tensors()->Get(2)->uid(), ResampleFwdGraphSpec::INDEX_UID);
    EXPECT_EQ(graph->tensors()->Get(2)->data_type(), DataType::INT32);
    ASSERT_EQ(graph->nodes()->size(), 1u);
    EXPECT_EQ(graph->nodes()->Get(0)->compute_data_type(), DataType::HALF);
    EXPECT_FALSE(graph->is_override_shape_enabled());

    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ResampleFwdAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->x_tensor_uid(), ResampleFwdGraphSpec::X_UID);
    EXPECT_EQ(attributes->y_tensor_uid(), ResampleFwdGraphSpec::Y_UID);
    ASSERT_TRUE(attributes->index_tensor_uid().has_value());
    EXPECT_EQ(attributes->index_tensor_uid().value(), ResampleFwdGraphSpec::INDEX_UID);
    EXPECT_EQ(toVector(*attributes->window()), (std::vector<int64_t>{3, 3}));
    EXPECT_EQ(toVector(*attributes->stride()), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(toVector(*attributes->pre_padding()), (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(toVector(*attributes->post_padding()), (std::vector<int64_t>{1, 1}));
    EXPECT_EQ(attributes->resample_mode(), ResampleMode::MAXPOOL);
    EXPECT_EQ(attributes->padding_mode(), PaddingMode::NEG_INF_PAD);
    ASSERT_TRUE(attributes->generate_index().has_value());
    EXPECT_TRUE(attributes->generate_index().value());
}

TEST(TestCreateResampleFwdGraph, LeavesOutTensorNotInGraph)
{
    ResampleFwdGraphSpec spec;
    spec.y.inGraph = false;

    const auto builder = createResampleFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 1u);
    EXPECT_EQ(graph->tensors()->Get(0)->uid(), ResampleFwdGraphSpec::X_UID);
    // The node still names y, so its output uid dangles.
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ResampleFwdAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->y_tensor_uid(), ResampleFwdGraphSpec::Y_UID);
    EXPECT_FALSE(attributes->index_tensor_uid().has_value());
}

TEST(TestCreateResampleFwdGraph, WritesNoStridesOrPoolingVectorsWhenUnset)
{
    ResampleFwdGraphSpec spec;
    spec.x.strides = std::nullopt;
    spec.window = std::nullopt;
    spec.generateIndex = false;

    const auto builder = createResampleFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 2u);
    EXPECT_EQ(graph->tensors()->Get(0)->strides(), nullptr);
    ASSERT_NE(graph->tensors()->Get(1)->strides(), nullptr);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ResampleFwdAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->window(), nullptr);
    ASSERT_NE(attributes->stride(), nullptr);
    ASSERT_TRUE(attributes->generate_index().has_value());
    EXPECT_FALSE(attributes->generate_index().value());
}

TEST(TestCreateResampleFwdGraph, EmitsAliasedTensorOnce)
{
    ResampleFwdGraphSpec spec;
    spec.y.uid = spec.x.uid;

    const auto builder = createResampleFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 1u);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_ResampleFwdAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->x_tensor_uid(), attributes->y_tensor_uid());
}

TEST(TestCreateResampleFwdGraph, WritesNodeCountAndOverrideShapeFlag)
{
    ResampleFwdGraphSpec spec;
    spec.nodeCount = 2;
    spec.overrideShapeEnabled = true;

    const auto builder = createResampleFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    EXPECT_EQ(graph->nodes()->size(), 2u);
    EXPECT_TRUE(graph->is_override_shape_enabled());
}

// ============================================================================
// RMSNormFwdGraphSpec and createRMSNormFwdGraph
// ============================================================================

TEST(TestCreateRMSNormFwdGraph, WritesDefaultTensorsAndInheritsYDimsAndStrides)
{
    const auto builder = createRMSNormFwdGraph();
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 4u);
    const auto* x = graph->tensors()->Get(0);
    const auto* scale = graph->tensors()->Get(1);
    const auto* epsilon = graph->tensors()->Get(2);
    const auto* y = graph->tensors()->Get(3);

    EXPECT_EQ(x->uid(), 1);
    EXPECT_EQ(toVector(*x->dims()), (std::vector<int64_t>{2, 3, 4, 4}));
    EXPECT_EQ(toVector(*x->strides()), (std::vector<int64_t>{48, 16, 4, 1}));
    EXPECT_EQ(scale->uid(), 2);
    EXPECT_EQ(toVector(*scale->dims()), (std::vector<int64_t>{1, 3, 4, 4}));
    EXPECT_EQ(epsilon->uid(), 3);
    EXPECT_EQ(epsilon->value_type(), TensorValue::Float32Value);
    ASSERT_NE(epsilon->value_as_Float32Value(), nullptr);
    EXPECT_FLOAT_EQ(epsilon->value_as_Float32Value()->value(), 1e-5f);
    EXPECT_EQ(y->uid(), 4);
    EXPECT_EQ(toVector(*y->dims()), toVector(*x->dims()));
    EXPECT_EQ(toVector(*y->strides()), toVector(*x->strides()));

    ASSERT_EQ(graph->nodes()->size(), 1u);
    EXPECT_EQ(graph->nodes()->Get(0)->compute_data_type(), DataType::FLOAT);
    EXPECT_FALSE(graph->is_override_shape_enabled());
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_RMSNormAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->x_tensor_uid(), 1);
    EXPECT_EQ(attributes->scale_tensor_uid(), 2);
    EXPECT_EQ(attributes->epsilon_tensor_uid(), 3);
    EXPECT_EQ(attributes->y_tensor_uid(), 4);
    EXPECT_FALSE(attributes->bias_tensor_uid().has_value());
    EXPECT_FALSE(attributes->inv_rms_tensor_uid().has_value());
    EXPECT_EQ(attributes->forward_phase(), NormFwdPhase::INFERENCE);
}

TEST(TestCreateRMSNormFwdGraph, WritesOptionalBiasInvRmsAndGraphFlags)
{
    RMSNormFwdGraphSpec spec;
    spec.bias = RMSNormTensorSpec{5, DataType::FLOAT, {1, 3, 4, 4}};
    spec.invRms = RMSNormTensorSpec{6, DataType::FLOAT, {2, 1, 1, 1}};
    spec.invRms->isVirtual = true;
    spec.x.raggedOffsetTensorUid = 99;
    spec.phase = NormFwdPhase::TRAINING;
    spec.computeType = DataType::HALF;
    spec.overrideShape = true;
    spec.addSecondNode = true;

    const auto builder = createRMSNormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 6u);
    ASSERT_TRUE(graph->tensors()->Get(0)->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(graph->tensors()->Get(0)->ragged_offset_tensor_uid().value(), 99);
    EXPECT_EQ(graph->tensors()->Get(4)->uid(), 5);
    EXPECT_EQ(graph->tensors()->Get(5)->uid(), 6);
    EXPECT_TRUE(graph->tensors()->Get(5)->virtual_());

    ASSERT_EQ(graph->nodes()->size(), 2u);
    EXPECT_TRUE(graph->is_override_shape_enabled());
    EXPECT_EQ(graph->nodes()->Get(0)->compute_data_type(), DataType::HALF);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_RMSNormAttributes();
    ASSERT_NE(attributes, nullptr);
    ASSERT_TRUE(attributes->bias_tensor_uid().has_value());
    EXPECT_EQ(attributes->bias_tensor_uid().value(), 5);
    ASSERT_TRUE(attributes->inv_rms_tensor_uid().has_value());
    EXPECT_EQ(attributes->inv_rms_tensor_uid().value(), 6);
    EXPECT_EQ(attributes->forward_phase(), NormFwdPhase::TRAINING);
}

TEST(TestCreateRMSNormFwdGraph, EncodesBakedValueTypesAndRuntimePassByValue)
{
    struct Case
    {
        DataType dataType;
        bool asDouble;
        TensorValue expectedType;
    };
    const std::vector<Case> cases = {
        {DataType::DOUBLE, false, TensorValue::Float64Value},
        {DataType::HALF, false, TensorValue::Float16Value},
        {DataType::BFLOAT16, false, TensorValue::BFloat16Value},
        {DataType::INT32, false, TensorValue::Int32Value},
        {DataType::FLOAT, true, TensorValue::Float64Value},
    };
    for(const auto& tc : cases)
    {
        RMSNormFwdGraphSpec spec;
        spec.epsilon.dataType = tc.dataType;
        spec.epsilon.bakedValue = 1.0;
        spec.epsilon.bakedValueAsDouble = tc.asDouble;
        const auto builder = createRMSNormFwdGraph(spec);
        const auto* graph = GetGraph(builder.GetBufferPointer());
        EXPECT_EQ(graph->tensors()->Get(2)->value_type(), tc.expectedType);
    }

    RMSNormFwdGraphSpec runtimeSpec;
    runtimeSpec.epsilon.bakedValue.reset();
    runtimeSpec.epsilon.isRuntimePassByValue = true;
    const auto builder = createRMSNormFwdGraph(runtimeSpec);
    const auto* graph = GetGraph(builder.GetBufferPointer());
    const auto* epsilon = graph->tensors()->Get(2);
    EXPECT_EQ(epsilon->value_type(), TensorValue::NONE);
    EXPECT_TRUE(epsilon->is_runtime_pass_by_value());
}

TEST(TestCreateRMSNormFwdGraph, LeavesOutTensorNotInGraphAndEmitsAliasedUidOnce)
{
    RMSNormFwdGraphSpec spec;
    spec.scale.inGraph = false;
    spec.y.uid = spec.x.uid;

    const auto builder = createRMSNormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 2u);
    EXPECT_EQ(graph->tensors()->Get(0)->uid(), spec.x.uid);
    EXPECT_EQ(graph->tensors()->Get(1)->uid(), spec.epsilon.uid);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_RMSNormAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->scale_tensor_uid(), spec.scale.uid);
    EXPECT_EQ(attributes->y_tensor_uid(), attributes->x_tensor_uid());
}

TEST(TestCreateRMSNormFwdGraph, OmitsDimsOrStridesWhenRequested)
{
    RMSNormFwdGraphSpec spec;
    spec.x.strides = std::nullopt;
    spec.y.strides = std::nullopt;
    spec.epsilon.omitDims = true;

    const auto builder = createRMSNormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 4u);
    EXPECT_EQ(graph->tensors()->Get(0)->strides(), nullptr);
    EXPECT_EQ(graph->tensors()->Get(2)->dims(), nullptr);
    ASSERT_NE(graph->tensors()->Get(3)->dims(), nullptr);
    EXPECT_EQ(toVector(*graph->tensors()->Get(3)->dims()), (std::vector<int64_t>{2, 3, 4, 4}));
    EXPECT_EQ(graph->tensors()->Get(3)->strides(), nullptr);
}
