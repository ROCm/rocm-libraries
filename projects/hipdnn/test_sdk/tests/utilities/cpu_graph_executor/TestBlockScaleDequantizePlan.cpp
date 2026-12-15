// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <functional>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleDequantize.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BlockScaleDequantizePlan.hpp>

using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_test_sdk::detail;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;

namespace
{

std::vector<int32_t> blockSizeOf(const BlockScaleDequantizeAttributes& attributes)
{
    std::vector<int32_t> blockSize;
    if(attributes.block_size() != nullptr)
    {
        const auto* bs = attributes.block_size();
        blockSize.assign(bs->begin(), bs->end());
    }
    return blockSize;
}

// Runs the dequantize node of `builder` through the plan (with `planComputeType`) and through the
// typed reference (with `ReferenceComputeType`) on the same input, which `fill` writes into a
// tensor bundle, and compares y.
template <typename XType,
          typename ScaleType,
          typename OutputType,
          typename ReferenceComputeType = float>
void expectPlanMatchesReference(const flatbuffers::FlatBufferBuilder& builder,
                                const std::function<void(GraphTensorBundle&)>& fill,
                                float tolerance,
                                DataType planComputeType = DataType::FLOAT)
{
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graphWrapper.getNode(0);
    const auto& tensorMap = graphWrapper.getTensorMap();

    const auto* nodeAttributes = node.attributes_as_BlockScaleDequantizeAttributes();
    ASSERT_NE(nodeAttributes, nullptr);
    const auto blockSize = blockSizeOf(*nodeAttributes);

    // Create two tensor bundles with same data for plan vs direct comparison
    GraphTensorBundle planBundle(tensorMap);
    GraphTensorBundle directBundle(tensorMap);
    fill(planBundle);
    fill(directBundle);

    BlockScaleDequantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                      *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                      *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                      blockSize,
                                      nodeAttributes->is_negative_scale(),
                                      planComputeType);

    // Direct execution for reference
    const auto directXTensor
        = createShallowTensor<XType>(params.xTensor, directBundle.getTensor(1).rawHostData());
    const auto directScaleTensor = createShallowTensor<ScaleType>(
        params.scaleTensor, directBundle.getTensor(2).rawHostData());
    const auto directYTensor
        = createShallowTensor<OutputType>(params.yTensor, directBundle.getTensor(3).rawHostData());

    CpuFpReferenceBlockScaleDequantize::
        dequantize<XType, ScaleType, OutputType, ReferenceComputeType>(
            *directXTensor,
            *directScaleTensor,
            *directYTensor,
            blockSize,
            nodeAttributes->is_negative_scale());

    // Plan execution
    const auto variantPack = planBundle.toHostVariantPack();
    BlockScaleDequantizePlan plan(std::move(params));
    plan.execute(variantPack);

    const CpuFpReferenceValidation<OutputType> cpuRefOutputValidation(tolerance, tolerance);
    EXPECT_TRUE(
        cpuRefOutputValidation.allClose(directBundle.getTensor(3), planBundle.getTensor(3)));
}

void fillRandomFloats(GraphTensorBundle& bundle)
{
    const unsigned int seed = getGlobalTestSeed();
    bundle.getTensor(1).fillTensorWithRandomValues(0.0f, 1.0f, seed);
    bundle.getTensor(2).fillTensorWithRandomValues(0.1f, 2.0f, seed);
}

} // namespace

TEST(TestBlockScaleDequantizePlan, ExecutePlan)
{
    const auto builder = createValidBlockScaleDequantizeGraph();
    expectPlanMatchesReference<float, float, float>(builder, fillRandomFloats, 1e-5f);
}

TEST(TestBlockScaleDequantizePlan, ExecutePlanNegativeScale)
{
    const auto builder = createValidBlockScaleDequantizeGraph(
        {65536, 2048, 64, 1}, {2, 32, 32, 64}, DataType::FLOAT, DataType::FLOAT, true);
    expectPlanMatchesReference<float, float, float>(builder, fillRandomFloats, 1e-5f);
}

// The plan follows the node's compute type: with DOUBLE compute it matches the reference run
// with double arithmetic, not the float one.
TEST(TestBlockScaleDequantizePlan, ExecutePlanHonorsComputeType)
{
    const auto builder = createValidBlockScaleDequantizeGraph(
        {65536, 2048, 64, 1}, {2, 32, 32, 64}, DataType::FLOAT, DataType::DOUBLE, true);
    expectPlanMatchesReference<float, float, float, double>(
        builder, fillRandomFloats, 1e-6f, DataType::DOUBLE);
}

TEST(TestBlockScaleDequantizePlan, UnsupportedComputeTypeThrows)
{
    const auto builder = createValidBlockScaleDequantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
    const auto& tensorMap = graphWrapper.getTensorMap();
    const auto* nodeAttributes
        = graphWrapper.getNode(0).attributes_as_BlockScaleDequantizeAttributes();
    ASSERT_NE(nodeAttributes, nullptr);

    BlockScaleDequantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                      *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                      *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                      blockSizeOf(*nodeAttributes),
                                      nodeAttributes->is_negative_scale(),
                                      DataType::BFLOAT16);
    GraphTensorBundle bundle(tensorMap);
    const auto variantPack = bundle.toHostVariantPack();
    BlockScaleDequantizePlan plan(std::move(params));
    EXPECT_THROW(plan.execute(variantPack), CpuReferenceNotApplicableError);
}

TEST(TestBlockScaleDequantizePlanBuilder, PlanConstruction)
{
    const auto builder = createValidBlockScaleDequantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());

    const BlockScaleDequantizePlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<BlockScaleDequantizePlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestBlockScaleDequantizePlanBuilder, IsApplicable)
{
    const BlockScaleDequantizePlanBuilder planBuilder;

    const auto builder = createValidBlockScaleDequantizeGraph();
    const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // MX combinations: FP8 input with E8M0 scale
    const auto mxBuilder = createValidBlockScaleDequantizeMxGraph(
        DataType::FP8_E4M3, DataType::FP8_E8M0, DataType::FLOAT);
    const GraphWrapper mxGraphWrapper(mxBuilder.GetBufferPointer(), mxBuilder.GetSize());
    EXPECT_TRUE(planBuilder.isApplicable(mxGraphWrapper.getNode(0), mxGraphWrapper.getTensorMap()));

    // An fp4 input needs the E8M0 scale; E8M0 for a FLOAT input is declined.
    const auto narrowFloatScaleBuilder = createValidBlockScaleDequantizeMxGraph(
        DataType::FP4_E2M1, DataType::FLOAT, DataType::FLOAT);
    const GraphWrapper narrowFloatScaleWrapper(narrowFloatScaleBuilder.GetBufferPointer(),
                                               narrowFloatScaleBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(narrowFloatScaleWrapper.getNode(0),
                                          narrowFloatScaleWrapper.getTensorMap()));

    const auto floatE8m0Builder = createValidBlockScaleDequantizeMxGraph(
        DataType::FLOAT, DataType::FP8_E8M0, DataType::FLOAT);
    const GraphWrapper floatE8m0Wrapper(floatE8m0Builder.GetBufferPointer(),
                                        floatE8m0Builder.GetSize());
    EXPECT_FALSE(
        planBuilder.isApplicable(floatE8m0Wrapper.getNode(0), floatE8m0Wrapper.getTensorMap()));

    // The output is a float type.
    const auto fp8OutputBuilder = createValidBlockScaleDequantizeMxGraph(
        DataType::FP8_E4M3, DataType::FP8_E8M0, DataType::FP8_E5M2);
    const GraphWrapper fp8OutputWrapper(fp8OutputBuilder.GetBufferPointer(),
                                        fp8OutputBuilder.GetSize());
    EXPECT_FALSE(
        planBuilder.isApplicable(fp8OutputWrapper.getNode(0), fp8OutputWrapper.getTensorMap()));

    // Only FLOAT compute is accepted.
    const auto doubleComputeBuilder = createValidBlockScaleDequantizeMxGraph(
        DataType::FP8_E4M3, DataType::FP8_E8M0, DataType::FLOAT, DataType::DOUBLE);
    const GraphWrapper doubleComputeWrapper(doubleComputeBuilder.GetBufferPointer(),
                                            doubleComputeBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(doubleComputeWrapper.getNode(0),
                                          doubleComputeWrapper.getTensorMap()));

    // A quantize node is not a dequantize node.
    const auto quantizeBuilder = createValidBlockScaleQuantizeGraph();
    const GraphWrapper quantizeWrapper(quantizeBuilder.GetBufferPointer(),
                                       quantizeBuilder.GetSize());
    EXPECT_FALSE(
        planBuilder.isApplicable(quantizeWrapper.getNode(0), quantizeWrapper.getTensorMap()));
}

// ============================================================================
// MX plan typed tests: all narrow types with fp8_e8m0 scale
// ============================================================================

template <DataType XDT, DataType ScaleDT, DataType OutputDT>
struct MxPlanConfig
{
    static constexpr auto X_DATA_TYPE = XDT;
    static constexpr auto SCALE_DATA_TYPE = ScaleDT;
    static constexpr auto OUTPUT_DATA_TYPE = OutputDT;
    using XType = DataTypeToNative<XDT>;
    using ScaleType = DataTypeToNative<ScaleDT>;
    using OutputType = DataTypeToNative<OutputDT>;
};

using MxPlanTypes
    = ::testing::Types<MxPlanConfig<DataType::FP8_E4M3, DataType::FP8_E8M0, DataType::FLOAT>,
                       MxPlanConfig<DataType::FP8_E4M3, DataType::FP8_E8M0, DataType::HALF>,
                       MxPlanConfig<DataType::FP8_E5M2, DataType::FP8_E8M0, DataType::FLOAT>,
                       MxPlanConfig<DataType::FP8_E5M2, DataType::FP8_E8M0, DataType::HALF>,
                       MxPlanConfig<DataType::FP4_E2M1, DataType::FP8_E8M0, DataType::FLOAT>,
                       MxPlanConfig<DataType::FP4_E2M1, DataType::FP8_E8M0, DataType::HALF>,
                       MxPlanConfig<DataType::FP4_E2M1, DataType::FP8_E8M0, DataType::BFLOAT16>,
                       MxPlanConfig<DataType::FP6_E2M3, DataType::FP8_E8M0, DataType::FLOAT>,
                       MxPlanConfig<DataType::FP6_E2M3, DataType::FP8_E8M0, DataType::HALF>,
                       MxPlanConfig<DataType::FP6_E3M2, DataType::FP8_E8M0, DataType::FLOAT>,
                       MxPlanConfig<DataType::FP6_E3M2, DataType::FP8_E8M0, DataType::HALF>>;

template <class T>
class BlockScaleDequantizeMxPlan : public ::testing::Test
{
};

TYPED_TEST_SUITE(BlockScaleDequantizeMxPlan, MxPlanTypes, );

TYPED_TEST(BlockScaleDequantizeMxPlan, ExecutePlan)
{
    using namespace hipdnn_data_sdk::types;
    using Config = TypeParam;
    using XType = typename Config::XType;
    using ScaleType = typename Config::ScaleType;
    using OutputType = typename Config::OutputType;

    const auto builder = createValidBlockScaleDequantizeMxGraph(
        Config::X_DATA_TYPE, Config::SCALE_DATA_TYPE, Config::OUTPUT_DATA_TYPE);

    const auto fill = [](GraphTensorBundle& bundle) {
        auto* xData = static_cast<XType*>(bundle.getTensor(1).rawHostData());
        xData[0] = XType(1.0f);
        xData[1] = XType(1.0f);
        xData[2] = XType(2.0f);
        xData[3] = XType(2.0f);

        // Set scale values (fp8_e8m0): bits=127 => 1.0, bits=128 => 2.0
        auto* scaleData = static_cast<ScaleType*>(bundle.getTensor(2).rawHostData());
        scaleData[0] = fp8_e8m0::from_bits(127);
        scaleData[1] = fp8_e8m0::from_bits(128);
    };

    expectPlanMatchesReference<XType, ScaleType, OutputType>(builder, fill, 1e-2f);
}

// ============================================================================
// Non-float input plan typed tests: half/bfloat16 input with float scale
// ============================================================================

using NonFloatInputPlanTypes
    = ::testing::Types<MxPlanConfig<DataType::HALF, DataType::FLOAT, DataType::FLOAT>,
                       MxPlanConfig<DataType::HALF, DataType::FLOAT, DataType::HALF>,
                       MxPlanConfig<DataType::BFLOAT16, DataType::FLOAT, DataType::FLOAT>,
                       MxPlanConfig<DataType::BFLOAT16, DataType::FLOAT, DataType::BFLOAT16>,
                       MxPlanConfig<DataType::FLOAT, DataType::FLOAT, DataType::HALF>,
                       MxPlanConfig<DataType::FP8_E4M3, DataType::FLOAT, DataType::FLOAT>>;

template <class T>
class BlockScaleDequantizeNonFloatInputPlan : public ::testing::Test
{
};

TYPED_TEST_SUITE(BlockScaleDequantizeNonFloatInputPlan, NonFloatInputPlanTypes, );

TYPED_TEST(BlockScaleDequantizeNonFloatInputPlan, ExecutePlan)
{
    using Config = TypeParam;
    using XType = typename Config::XType;
    using ScaleType = typename Config::ScaleType;
    using OutputType = typename Config::OutputType;

    const auto builder = createValidBlockScaleDequantizeMxGraph(
        Config::X_DATA_TYPE, Config::SCALE_DATA_TYPE, Config::OUTPUT_DATA_TYPE);

    const auto fill = [](GraphTensorBundle& bundle) {
        auto* xData = static_cast<XType*>(bundle.getTensor(1).rawHostData());
        xData[0] = XType(1.0f);
        xData[1] = XType(1.0f);
        xData[2] = XType(2.0f);
        xData[3] = XType(2.0f);

        // Set float scale values: scale[0] = 1.5, scale[1] = 2.0
        auto* scaleData = static_cast<ScaleType*>(bundle.getTensor(2).rawHostData());
        scaleData[0] = ScaleType(1.5f);
        scaleData[1] = ScaleType(2.0f);
    };

    expectPlanMatchesReference<XType, ScaleType, OutputType>(builder, fill, 1e-2f);
}

// ============================================================================
// IsApplicable: the input types and the scale each takes
// ============================================================================

TEST(TestBlockScaleDequantizePlanBuilder, InputTypesTakeTheirScaleTypes)
{
    const BlockScaleDequantizePlanBuilder planBuilder;

    const auto applicable = [&](DataType inputType, DataType scaleType) {
        const auto builder
            = createValidBlockScaleDequantizeMxGraph(inputType, scaleType, DataType::FLOAT);
        const GraphWrapper graphWrapper(builder.GetBufferPointer(), builder.GetSize());
        return planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap());
    };

    for(const auto inputType : {DataType::FP4_E2M1, DataType::FP6_E2M3, DataType::FP6_E3M2})
    {
        EXPECT_TRUE(applicable(inputType, DataType::FP8_E8M0)) << inputType;
        EXPECT_FALSE(applicable(inputType, DataType::FLOAT)) << inputType;
    }
    for(const auto inputType :
        {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP8_E4M3_FNUZ, DataType::FP8_E5M2_FNUZ})
    {
        EXPECT_TRUE(applicable(inputType, DataType::FP8_E8M0)) << inputType;
        EXPECT_TRUE(applicable(inputType, DataType::FLOAT)) << inputType;
        EXPECT_FALSE(applicable(inputType, DataType::HALF)) << inputType;
    }
    for(const auto inputType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
    {
        EXPECT_TRUE(applicable(inputType, DataType::FLOAT)) << inputType;
        EXPECT_FALSE(applicable(inputType, DataType::FP8_E8M0)) << inputType;
    }
}

TEST(TestBlockScaleDequantizePlanBuilder, InvalidMetadataAndOperandKindsAreNotApplicable)
{
    const BlockScaleDequantizePlanBuilder planBuilder;

    const auto checkMutated = [&](const auto& mutateFn) {
        const auto base = createValidBlockScaleDequantizeGraph();
        const auto mutated = mutateGraph(base, mutateFn);
        const GraphWrapper wrapper(mutated.GetBufferPointer(), mutated.GetSize());
        return planBuilder.isApplicable(wrapper.getNode(0), wrapper.getTensorMap());
    };

    // Baseline is applicable.
    EXPECT_TRUE(checkMutated([](GraphT& /*g*/) {}));

    // Padded scale (> ceil) is applicable.
    EXPECT_TRUE(checkMutated([](GraphT& g) { g.tensors[1]->dims[3] += 2; }));

    // Under-sized scale (< ceil) is not applicable.
    EXPECT_FALSE(checkMutated([](GraphT& g) { g.tensors[1]->dims[3] -= 1; }));

    // Empty, oversized, zero, and negative block_size are not applicable.
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size.clear();
    }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {1, 1, 1, 1, 32};
    }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {0};
    }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->block_size = {-4};
    }));

    // IO dims mismatch, scale rank mismatch, missing tensor UID.
    EXPECT_FALSE(checkMutated([](GraphT& g) { g.tensors[2]->dims[3] -= 1; }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.tensors[1]->dims.pop_back();
        g.tensors[1]->strides.pop_back();
    }));
    EXPECT_FALSE(checkMutated([](GraphT& g) {
        g.nodes[0]->attributes.AsBlockScaleDequantizeAttributes()->scale_tensor_uid = 9999;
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
    const auto ragged = makeGraphWithRaggedTensor(createValidBlockScaleDequantizeGraph());
    const GraphWrapper raggedWrapper(ragged.GetBufferPointer(), ragged.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(raggedWrapper.getNode(0), raggedWrapper.getTensorMap()));
}

TEST(TestBlockScaleDequantizePlan, ExecutePlanPaddedScale)
{
    const auto base = createValidBlockScaleDequantizeGraph();
    const auto builder = mutateGraph(base, [](GraphT& g) {
        g.tensors[1]->dims = {2, 32, 32, 4};
        g.tensors[1]->strides = {4096, 128, 4, 1};
    });
    expectPlanMatchesReference<float, float, float>(builder, fillRandomFloats, 1e-5f);
}
