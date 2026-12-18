// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleQuantize.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BlockScaleQuantizePlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

// Runs the quantize node of `builder` through the plan (with `planComputeType`) and through the
// typed reference (with `ReferenceComputeType`) on the same random input, and compares y and the
// scale.
template <typename InputType,
          typename OutputType,
          typename ScaleType,
          typename ReferenceComputeType = float>
void expectPlanMatchesReference(const flatbuffers::FlatBufferBuilder& builder,
                                float low,
                                float high,
                                float tolerance,
                                DataType planComputeType = DataType::FLOAT)
{
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graphWrapper.getNode(0);
    const auto& tensorMap = graphWrapper.getTensorMap();

    const auto* nodeAttributes = node.attributes_as_BlockScaleQuantizeAttributes();
    ASSERT_NE(nodeAttributes, nullptr);

    // Create two tensor bundles with same data for plan vs direct comparison
    const unsigned int seed = getGlobalTestSeed();
    GraphTensorBundle planBundle(tensorMap);
    GraphTensorBundle directBundle(tensorMap);

    planBundle.getTensor(1).fillTensorWithRandomValues(low, high, seed);
    directBundle.getTensor(1).fillTensorWithRandomValues(low, high, seed);

    BlockScaleQuantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                    nodeAttributes->block_size(),
                                    nodeAttributes->axis(),
                                    planComputeType);

    // Direct execution for reference
    const auto directXTensor
        = createShallowTensor<InputType>(params.xTensor, directBundle.getTensor(1).rawHostData());
    const auto directYTensor
        = createShallowTensor<OutputType>(params.yTensor, directBundle.getTensor(2).rawHostData());
    const auto directScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor, directBundle.getTensor(3).rawHostData());

    CpuFpReferenceBlockScaleQuantize::
        quantize<InputType, OutputType, ScaleType, ReferenceComputeType>(
            *directXTensor, *directYTensor, *directScaleTensor, params.blockSize, params.axis);

    // Plan execution
    const auto variantPack = planBundle.toHostVariantPack();
    BlockScaleQuantizePlan plan(std::move(params));
    plan.execute(variantPack);

    const CpuFpReferenceValidation<OutputType> cpuRefOutputValidation(tolerance, tolerance);
    const CpuFpReferenceValidation<ScaleType> cpuRefScaleValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directBundle.getTensor(2), planBundle.getTensor(2)));
    EXPECT_TRUE(cpuRefScaleValidation.allClose(directBundle.getTensor(3), planBundle.getTensor(3)));
}

} // namespace

TEST(TestBlockScaleQuantizePlan, ExecutePlan)
{
    const auto builder = createValidBlockScaleQuantizeGraph();
    expectPlanMatchesReference<float, float, float>(builder, 0.0f, 1.0f, 1e-5f);
}

TEST(TestBlockScaleQuantizePlan, ExecutePlanWithoutAxis)
{
    const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                            {65536, 1024, 32, 1},
                                                            {2, 64, 32, 1},
                                                            {2048, 32, 1, 1},
                                                            32,
                                                            DataType::FLOAT,
                                                            DataType::FLOAT,
                                                            DataType::FLOAT,
                                                            DataType::FLOAT,
                                                            std::nullopt);
    expectPlanMatchesReference<float, float, float>(builder, 0.0f, 1.0f, 1e-5f);
}

// The plan follows the node's compute type: with DOUBLE compute it matches the reference run
// with double arithmetic, not the float one.
TEST(TestBlockScaleQuantizePlan, ExecutePlanHonorsComputeType)
{
    const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                            {65536, 1024, 32, 1},
                                                            {2, 2, 32, 32},
                                                            {2048, 1024, 32, 1},
                                                            32,
                                                            DataType::FLOAT,
                                                            DataType::FLOAT,
                                                            DataType::FLOAT,
                                                            DataType::DOUBLE);
    expectPlanMatchesReference<float, float, float, double>(
        builder, 0.0f, 1.0f, 1e-6f, DataType::DOUBLE);
}

TEST(TestBlockScaleQuantizePlan, UnsupportedComputeTypeThrows)
{
    const auto builder = createValidBlockScaleQuantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
    const auto& tensorMap = graphWrapper.getTensorMap();
    const auto* nodeAttributes
        = graphWrapper.getNode(0).attributes_as_BlockScaleQuantizeAttributes();
    ASSERT_NE(nodeAttributes, nullptr);

    BlockScaleQuantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                    nodeAttributes->block_size(),
                                    nodeAttributes->axis(),
                                    DataType::HALF);
    GraphTensorBundle bundle(tensorMap);
    const auto variantPack = bundle.toHostVariantPack();
    BlockScaleQuantizePlan plan(std::move(params));
    EXPECT_THROW(plan.execute(variantPack), CpuReferenceNotApplicableError);
}

TEST(TestBlockScaleQuantizePlanBuilder, PlanConstruction)
{
    const auto builder = createValidBlockScaleQuantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    const BlockScaleQuantizePlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<BlockScaleQuantizePlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestBlockScaleQuantizePlanBuilder, IsApplicable)
{
    const BlockScaleQuantizePlanBuilder planBuilder;

    const auto builder = createValidBlockScaleQuantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // MX combination: HALF input with E8M0 scale and FP8_E4M3 output
    const auto mxBuilder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                              {65536, 1024, 32, 1},
                                                              {2, 2, 32, 32},
                                                              {2048, 1024, 32, 1},
                                                              32,
                                                              DataType::HALF,
                                                              DataType::FP8_E4M3,
                                                              DataType::FP8_E8M0,
                                                              DataType::FLOAT);
    const GraphWrapper mxGraphWrapper(mxBuilder.GetBufferPointer(), mxBuilder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(mxGraphWrapper.getNode(0), mxGraphWrapper.getTensorMap()));

    // The scale type has to span the output's range: E8M0 for a FLOAT output is declined, and so
    // is a FLOAT scale for an fp4 output.
    const auto badScaleBuilder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                                    {65536, 1024, 32, 1},
                                                                    {2, 2, 32, 32},
                                                                    {2048, 1024, 32, 1},
                                                                    32,
                                                                    DataType::FLOAT,
                                                                    DataType::FLOAT,
                                                                    DataType::FP8_E8M0,
                                                                    DataType::FLOAT);
    const GraphWrapper badScaleWrapper(badScaleBuilder.GetBufferPointer(),
                                       badScaleBuilder.GetSize());
    EXPECT_FALSE(
        planBuilder.isApplicable(badScaleWrapper.getNode(0), badScaleWrapper.getTensorMap()));

    const auto narrowFloatScaleBuilder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                                            {65536, 1024, 32, 1},
                                                                            {2, 2, 32, 32},
                                                                            {2048, 1024, 32, 1},
                                                                            32,
                                                                            DataType::FLOAT,
                                                                            DataType::FP4_E2M1,
                                                                            DataType::FLOAT,
                                                                            DataType::FLOAT);
    const GraphWrapper narrowFloatScaleWrapper(narrowFloatScaleBuilder.GetBufferPointer(),
                                               narrowFloatScaleBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(narrowFloatScaleWrapper.getNode(0),
                                          narrowFloatScaleWrapper.getTensorMap()));

    // Only FLOAT compute is accepted.
    const auto doubleComputeBuilder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                                         {65536, 1024, 32, 1},
                                                                         {2, 2, 32, 32},
                                                                         {2048, 1024, 32, 1},
                                                                         32,
                                                                         DataType::FLOAT,
                                                                         DataType::FLOAT,
                                                                         DataType::FLOAT,
                                                                         DataType::DOUBLE);
    const GraphWrapper doubleComputeWrapper(doubleComputeBuilder.GetBufferPointer(),
                                            doubleComputeBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(doubleComputeWrapper.getNode(0),
                                          doubleComputeWrapper.getTensorMap()));

    // A dequantize node is not a quantize node.
    const auto dequantizeBuilder = createValidBlockScaleDequantizeGraph();
    const GraphWrapper dequantizeWrapper(dequantizeBuilder.GetBufferPointer(),
                                         dequantizeBuilder.GetSize());
    EXPECT_FALSE(
        planBuilder.isApplicable(dequantizeWrapper.getNode(0), dequantizeWrapper.getTensorMap()));
}

// ============================================================================
// MX plan typed tests: all narrow types with fp8_e8m0 scale
// ============================================================================

template <DataType InputDT, DataType OutputDT, DataType ScaleDT>
struct MxPlanConfig
{
    static constexpr auto INPUT_DATA_TYPE = InputDT;
    static constexpr auto OUTPUT_DATA_TYPE = OutputDT;
    static constexpr auto SCALE_DATA_TYPE = ScaleDT;
    using InputType = DataTypeToNative<InputDT>;
    using OutputType = DataTypeToNative<OutputDT>;
    using ScaleType = DataTypeToNative<ScaleDT>;
};

using MxPlanTypes
    = ::testing::Types<MxPlanConfig<DataType::FLOAT, DataType::FP8_E4M3, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::HALF, DataType::FP8_E4M3, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::FLOAT, DataType::FP8_E5M2, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::HALF, DataType::FP8_E5M2, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::FLOAT, DataType::FP4_E2M1, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::HALF, DataType::FP4_E2M1, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::FLOAT, DataType::FP6_E2M3, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::HALF, DataType::FP6_E2M3, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::FLOAT, DataType::FP6_E3M2, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::HALF, DataType::FP6_E3M2, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::BFLOAT16, DataType::FP4_E2M1, DataType::FP8_E8M0>,
                       MxPlanConfig<DataType::FLOAT, DataType::FP8_E4M3, DataType::FLOAT>>;

template <class T>
class BlockScaleQuantizeMxPlan : public ::testing::Test
{
};

TYPED_TEST_SUITE(BlockScaleQuantizeMxPlan, MxPlanTypes, );

TYPED_TEST(BlockScaleQuantizeMxPlan, ExecutePlan)
{
    using Config = TypeParam;

    const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                            {65536, 1024, 32, 1},
                                                            {2, 2, 32, 32},
                                                            {2048, 1024, 32, 1},
                                                            32,
                                                            Config::INPUT_DATA_TYPE,
                                                            Config::OUTPUT_DATA_TYPE,
                                                            Config::SCALE_DATA_TYPE);

    expectPlanMatchesReference<typename Config::InputType,
                               typename Config::OutputType,
                               typename Config::ScaleType>(builder, 1.0f, 2.0f, 1e-2f);
}

// ============================================================================
// Non-float IO plan typed tests with float scale
// ============================================================================

using NonFloatIOPlanTypes
    = ::testing::Types<MxPlanConfig<DataType::HALF, DataType::HALF, DataType::FLOAT>,
                       MxPlanConfig<DataType::HALF, DataType::BFLOAT16, DataType::FLOAT>,
                       MxPlanConfig<DataType::BFLOAT16, DataType::BFLOAT16, DataType::FLOAT>,
                       MxPlanConfig<DataType::BFLOAT16, DataType::HALF, DataType::FLOAT>,
                       MxPlanConfig<DataType::HALF, DataType::FLOAT, DataType::FLOAT>>;

template <class T>
class BlockScaleQuantizeNonFloatIOPlan : public ::testing::Test
{
};

TYPED_TEST_SUITE(BlockScaleQuantizeNonFloatIOPlan, NonFloatIOPlanTypes, );

TYPED_TEST(BlockScaleQuantizeNonFloatIOPlan, ExecutePlan)
{
    using Config = TypeParam;

    const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                            {65536, 1024, 32, 1},
                                                            {2, 2, 32, 32},
                                                            {2048, 1024, 32, 1},
                                                            32,
                                                            Config::INPUT_DATA_TYPE,
                                                            Config::OUTPUT_DATA_TYPE,
                                                            Config::SCALE_DATA_TYPE);

    expectPlanMatchesReference<typename Config::InputType,
                               typename Config::OutputType,
                               typename Config::ScaleType>(builder, 1.0f, 2.0f, 1e-2f);
}

// ============================================================================
// IsApplicable: the narrow output types and the scale each takes
// ============================================================================

TEST(TestBlockScaleQuantizePlanBuilder, NarrowOutputTypesTakeTheirScaleTypes)
{
    const BlockScaleQuantizePlanBuilder planBuilder;

    const auto applicable = [&](DataType outputType, DataType scaleType) {
        const auto builder = createValidBlockScaleQuantizeGraph({2, 64, 32, 32},
                                                                {65536, 1024, 32, 1},
                                                                {2, 2, 32, 32},
                                                                {2048, 1024, 32, 1},
                                                                32,
                                                                DataType::FLOAT,
                                                                outputType,
                                                                scaleType,
                                                                DataType::FLOAT);
        const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
        return planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap());
    };

    for(const auto outputType : {DataType::FP4_E2M1, DataType::FP6_E2M3, DataType::FP6_E3M2})
    {
        EXPECT_TRUE(applicable(outputType, DataType::FP8_E8M0)) << outputType;
        EXPECT_FALSE(applicable(outputType, DataType::FLOAT)) << outputType;
    }
    for(const auto outputType :
        {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP8_E4M3_FNUZ, DataType::FP8_E5M2_FNUZ})
    {
        EXPECT_TRUE(applicable(outputType, DataType::FP8_E8M0)) << outputType;
        EXPECT_TRUE(applicable(outputType, DataType::FLOAT)) << outputType;
        EXPECT_FALSE(applicable(outputType, DataType::HALF)) << outputType;
    }
    for(const auto outputType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_TRUE(applicable(outputType, DataType::FLOAT)) << outputType;
        EXPECT_FALSE(applicable(outputType, DataType::FP8_E8M0)) << outputType;
    }
}

TEST(TestBlockScaleQuantizePlanBuilder, InvalidMetadataAndOperandKindsAreNotApplicable)
{
    const BlockScaleQuantizePlanBuilder planBuilder;

    const auto checkMutated = [&](const auto& mutateFn) {
        const auto base = createValidBlockScaleQuantizeGraph();
        const auto mutated = mutateGraph(base, mutateFn);
        const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
        return planBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap());
    };

    EXPECT_TRUE(checkMutated([](GraphT& /*g*/) {}));

    // Zero/negative block_size, out-of-bounds axis, IO dims mismatch, scale dim mismatch,
    // missing tensor UID.
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->block_size = 0;
    }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->block_size = -1;
    }));
    EXPECT_FALSE(checkMutated(
        [](GraphT& g) { g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->axis = -1; }));
    EXPECT_FALSE(checkMutated(
        [](GraphT& g) { g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->axis = 4; }));
    EXPECT_FALSE(checkMutated([](GraphT& g) { g.tensors[1]->dims[3] -= 1; }));
    EXPECT_FALSE(checkMutated([](GraphT& g) { g.tensors[2]->dims[1] += 1; }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->scale_tensor_uid = 9999;
    }));

    // Runtime PBV and baked PBV operands are not applicable.
    for(size_t idx = 0; idx < 3; ++idx)
    {
        EXPECT_FALSE(
            checkMutated([idx](GraphT& g) { g.tensors[idx]->is_runtime_pass_by_value = true; }));
        EXPECT_FALSE(
            checkMutated([idx](GraphT& g) { g.tensors[idx]->value.Set(Float32Value(1.0f)); }));
    }

    // Ragged tensor is not applicable.
    const auto ragged = makeGraphWithRaggedTensor(createValidBlockScaleQuantizeGraph());
    const GraphWrapper raggedWrapper(ragged.GetBufferPointer(), ragged.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(raggedWrapper.getNode(0), raggedWrapper.getTensorMap()));
}

TEST(TestBlockScaleQuantizePlan, ExecutePlanWithTransposeHintAndPackedStrides)
{
    const std::vector<int64_t> xDims{2, 64, 16, 16};
    const std::vector<int64_t> xStrides = generateStrides(xDims);
    const int64_t axis = 1;
    const std::vector<int64_t> scaleDims{2, 2, 16, 16};
    const auto yStrides = generateStridesWithPackedAxis(xStrides, xDims, xDims, axis);
    const auto scaleStrides = generateStridesWithPackedAxis(xStrides, xDims, scaleDims, axis);

    const auto builder = mutateGraph(
        createValidBlockScaleQuantizeGraph(xDims, xStrides, scaleDims, scaleStrides, 32),
        [&](GraphT& g) {
            g.tensors[1]->strides = yStrides;
            g.tensors[2]->strides = scaleStrides;
            g.nodes[0]->attributes.AsBlockScaleQuantizeAttributes()->transpose = true;
        });

    expectPlanMatchesReference<float, float, float>(builder, -2.0f, 2.0f, 1e-5f);
}
