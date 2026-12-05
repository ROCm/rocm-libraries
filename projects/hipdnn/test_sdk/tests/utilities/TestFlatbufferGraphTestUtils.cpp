// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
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
using hipdnn_test_sdk::utilities::createLayernormFwdGraph;
using hipdnn_test_sdk::utilities::createReductionGraph;
using hipdnn_test_sdk::utilities::createResampleFwdGraph;
using hipdnn_test_sdk::utilities::createValidMxMatmulGraph;
using hipdnn_test_sdk::utilities::LayernormFwdGraphSpec;
using hipdnn_test_sdk::utilities::LayernormTensorSpec;
using hipdnn_test_sdk::utilities::ReductionGraphSpec;
using hipdnn_test_sdk::utilities::ResampleFwdGraphSpec;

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

const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*
    findTensor(const hipdnn_flatbuffers_sdk::data_objects::Graph* graph, const std::string& name)
{
    for(const auto* tensor : *graph->tensors())
    {
        if(tensor->name()->str() == name)
        {
            return tensor;
        }
    }
    return nullptr;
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
// LayernormFwdGraphSpec and createLayernormFwdGraph
// ============================================================================

TEST(TestCreateLayernormFwdGraph, DerivesDefaultShapesStridesAndNodeAttributes)
{
    LayernormFwdGraphSpec spec;
    spec.x.strides = std::vector<int64_t>{64, 16, 4, 1};
    spec.phase = NormFwdPhase::TRAINING;
    spec.mean = LayernormTensorSpec{6, DataType::FLOAT, {}};
    spec.invVariance = LayernormTensorSpec{7, DataType::FLOAT, {}};

    const auto builder = createLayernormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 7u);
    ASSERT_EQ(graph->nodes()->size(), 1u);
    EXPECT_FALSE(graph->is_override_shape_enabled());

    const auto* scale = findTensor(graph, "scale");
    ASSERT_NE(scale, nullptr);
    EXPECT_EQ(toVector(*scale->dims()), (std::vector<int64_t>{1, 3, 4, 4}));
    EXPECT_EQ(toVector(*scale->strides()), (std::vector<int64_t>{48, 16, 4, 1}));

    const auto* y = findTensor(graph, "y");
    ASSERT_NE(y, nullptr);
    EXPECT_EQ(toVector(*y->dims()), spec.x.dims);
    // Empty y.dims with unset y.strides inherits x's explicit strides.
    EXPECT_EQ(toVector(*y->strides()), *spec.x.strides);

    const auto* mean = findTensor(graph, "mean");
    ASSERT_NE(mean, nullptr);
    EXPECT_EQ(toVector(*mean->dims()), (std::vector<int64_t>{2, 1, 1, 1}));
    EXPECT_EQ(toVector(*mean->strides()), (std::vector<int64_t>{1, 1, 1, 1}));

    const auto* epsilon = findTensor(graph, "epsilon");
    ASSERT_NE(epsilon, nullptr);
    EXPECT_EQ(epsilon->value_type(), TensorValue::Float32Value);

    const auto* attributes = graph->nodes()->Get(0)->attributes_as_LayernormAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->x_tensor_uid(), 1);
    EXPECT_EQ(attributes->scale_tensor_uid(), 2);
    EXPECT_EQ(attributes->bias_tensor_uid(), 3);
    EXPECT_EQ(attributes->epsilon_tensor_uid(), 4);
    EXPECT_EQ(attributes->y_tensor_uid(), 5);
    EXPECT_EQ(attributes->normalized_dim_count(), 3);
    ASSERT_TRUE(attributes->mean_tensor_uid().has_value());
    EXPECT_EQ(attributes->mean_tensor_uid().value(), 6);
    ASSERT_TRUE(attributes->inv_variance_tensor_uid().has_value());
    EXPECT_EQ(attributes->inv_variance_tensor_uid().value(), 7);
    EXPECT_EQ(attributes->forward_phase(), NormFwdPhase::TRAINING);
}

TEST(TestCreateLayernormFwdGraph, HandlesMalformedAndOptionalTensorFlags)
{
    LayernormFwdGraphSpec spec;
    spec.x.omitStrides = true;
    spec.x.raggedOffsetTensorUid = 99;
    spec.scale.omitDims = true;
    spec.bias.inGraph = false;
    spec.y.isVirtual = true;
    spec.epsilon.bakedValue.reset();
    spec.epsilon.isRuntimePassByValue = true;
    spec.overrideShapeEnabled = true;
    spec.nodeCount = 2;

    const auto builder = createLayernormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 4u);
    EXPECT_EQ(findTensor(graph, "bias"), nullptr);
    EXPECT_EQ(graph->nodes()->size(), 2u);
    EXPECT_TRUE(graph->is_override_shape_enabled());

    const auto* x = findTensor(graph, "x");
    ASSERT_NE(x, nullptr);
    EXPECT_EQ(x->strides(), nullptr);
    ASSERT_TRUE(x->ragged_offset_tensor_uid().has_value());
    EXPECT_EQ(x->ragged_offset_tensor_uid().value(), 99);

    const auto* scale = findTensor(graph, "scale");
    ASSERT_NE(scale, nullptr);
    EXPECT_EQ(scale->dims(), nullptr);

    const auto* y = findTensor(graph, "y");
    ASSERT_NE(y, nullptr);
    EXPECT_TRUE(y->virtual_());

    const auto* epsilon = findTensor(graph, "epsilon");
    ASSERT_NE(epsilon, nullptr);
    EXPECT_EQ(epsilon->value_type(), TensorValue::NONE);
    EXPECT_TRUE(epsilon->is_runtime_pass_by_value());

    const auto* attributes = graph->nodes()->Get(0)->attributes_as_LayernormAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->bias_tensor_uid(), 3);
    EXPECT_FALSE(attributes->mean_tensor_uid().has_value());
    EXPECT_FALSE(attributes->inv_variance_tensor_uid().has_value());
}

TEST(TestCreateLayernormFwdGraph, EncodesBakedScalarUnionTypesAndRejectsInvalidFixtureSpecs)
{
    for(const auto& [type, forceDouble, expectedValueType] :
        {std::tuple{DataType::FLOAT, false, TensorValue::Float32Value},
         std::tuple{DataType::DOUBLE, false, TensorValue::Float64Value},
         std::tuple{DataType::HALF, false, TensorValue::Float16Value},
         std::tuple{DataType::BFLOAT16, false, TensorValue::BFloat16Value},
         std::tuple{DataType::FLOAT, true, TensorValue::Float64Value}})
    {
        LayernormFwdGraphSpec spec;
        spec.epsilon.dataType = type;
        spec.epsilon.bakedValue = 0.25;
        spec.epsilon.bakedValueAsDouble = forceDouble;

        const auto builder = createLayernormFwdGraph(spec);
        const auto* epsilon = findTensor(GetGraph(builder.GetBufferPointer()), "epsilon");
        ASSERT_NE(epsilon, nullptr);
        EXPECT_EQ(epsilon->value_type(), expectedValueType);
    }

    {
        LayernormFwdGraphSpec spec;
        spec.epsilon.dataType = DataType::INT32;
        spec.epsilon.bakedValue = 1.0;
        EXPECT_THROW(createLayernormFwdGraph(spec), std::invalid_argument);
    }

    {
        LayernormFwdGraphSpec spec;
        spec.x.dims = {2, 0, 4, 4};
        EXPECT_THROW(createLayernormFwdGraph(spec), std::invalid_argument);
    }
}

TEST(TestCreateLayernormFwdGraph, EmitsAliasedTensorOnceAndSupportsDefaultSpec)
{
    {
        const auto builder = createLayernormFwdGraph();
        const auto* graph = GetGraph(builder.GetBufferPointer());
        ASSERT_EQ(graph->tensors()->size(), 5u);
        ASSERT_EQ(graph->nodes()->size(), 1u);
        EXPECT_FALSE(graph->is_override_shape_enabled());
    }

    LayernormFwdGraphSpec spec;
    spec.y.uid = spec.x.uid;
    spec.bias.uid = spec.scale.uid;

    const auto builder = createLayernormFwdGraph(spec);
    const auto* graph = GetGraph(builder.GetBufferPointer());

    ASSERT_EQ(graph->tensors()->size(), 3u);
    const auto* attributes = graph->nodes()->Get(0)->attributes_as_LayernormAttributes();
    ASSERT_NE(attributes, nullptr);
    EXPECT_EQ(attributes->y_tensor_uid(), attributes->x_tensor_uid());
    EXPECT_EQ(attributes->bias_tensor_uid(), attributes->scale_tensor_uid());
}
