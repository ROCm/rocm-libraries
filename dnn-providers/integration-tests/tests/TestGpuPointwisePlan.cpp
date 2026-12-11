// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "RaggedGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuPointwisePlan.hpp"
#include <hip/hip_runtime_api.h>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

constexpr int64_t IN_0_UID = 1;
constexpr int64_t OUT_UID = 2;
constexpr int64_t IN_1_UID = 3;
constexpr int64_t IN_2_UID = 4;

const std::vector<int64_t> DIMS = {2, 3, 4, 4};

flatbuffers::FlatBufferBuilder createUnaryGraph(PointwiseMode mode = PointwiseMode::ABS)
{
    return createPointwiseGraph(
        PointwiseGraphSpec::unary(mode, DIMS, generateStrides(DIMS), DIMS, generateStrides(DIMS)));
}

flatbuffers::FlatBufferBuilder createBinaryGraph(PointwiseMode mode = PointwiseMode::MAX_OP)
{
    const auto strides = generateStrides(DIMS);
    return createPointwiseGraph(
        PointwiseGraphSpec::binary(mode, DIMS, strides, DIMS, strides, DIMS, strides));
}

flatbuffers::FlatBufferBuilder createTernaryGraph(DataType maskDataType = DataType::BOOLEAN,
                                                  PointwiseMode mode = PointwiseMode::BINARY_SELECT)
{
    const auto strides = generateStrides(DIMS);
    auto spec = PointwiseGraphSpec::binary(mode, DIMS, strides, DIMS, strides, DIMS, strides);
    spec.thirdInputDims = DIMS;
    spec.thirdInputStrides = strides;
    spec.thirdInputDataType = maskDataType;
    return createPointwiseGraph(spec);
}

// The graph spec uses one data type for the input and output, so a comparison with its boolean
// output is built here.
flatbuffers::FlatBufferBuilder createCompareGraph(PointwiseMode mode = PointwiseMode::CMP_GT,
                                                  DataType outputDataType = DataType::BOOLEAN)
{
    const auto strides = generateStrides(DIMS);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(const auto& [uid, name, type] : {std::tuple{IN_0_UID, "in_0", DataType::FLOAT},
                                         std::tuple{OUT_UID, "out_0", outputDataType},
                                         std::tuple{IN_1_UID, "in_1", DataType::FLOAT}})
    {
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       uid,
                                                       name,
                                                       type,
                                                       &strides,
                                                       &DIMS,
                                                       /*virtual_=*/false,
                                                       TensorValue::NONE,
                                                       /*value=*/0,
                                                       false));
    }

    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          mode,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          IN_0_UID,
                                                          IN_1_UID,
                                                          flatbuffers::nullopt,
                                                          OUT_UID);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return builder;
}

// out = in_0 * in_1 with a FLOAT in_0 and out and a pass-by-value BFLOAT16 in_1 of value 0.5 (a
// baked value, or a runtime one with that default): the scale node of the fused conv + scale +
// bias + relu bundles.
flatbuffers::FlatBufferBuilder createMulByBakedScalarGraph(bool runtimeWithDefault)
{
    const auto strides = generateStrides(DIMS);
    const std::vector<int64_t> scalarDims(DIMS.size(), 1);
    const std::vector<int64_t> scalarStrides(DIMS.size(), 1);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, IN_0_UID, "in_0", DataType::FLOAT, &strides, &DIMS));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, OUT_UID, "out_0", DataType::FLOAT, &strides, &DIMS));
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     IN_1_UID,
                                     "scale",
                                     DataType::BFLOAT16,
                                     &scalarStrides,
                                     &scalarDims,
                                     /*virtual_=*/false,
                                     TensorValue::BFloat16Value,
                                     builder.CreateStruct(BFloat16Value(0.5f)).Union(),
                                     runtimeWithDefault));
    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          PointwiseMode::MUL,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          IN_0_UID,
                                                          IN_1_UID,
                                                          flatbuffers::nullopt,
                                                          OUT_UID);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "scale_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    return builder;
}

bool isApplicable(const GpuPointwisePlanBuilder& builder,
                  const flatbuffers::FlatBufferBuilder& graphBuilder)
{
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    return builder.isApplicable(graph.getNode(0), graph.getTensorMap());
}

} // namespace

// =============================================================
// Test GpuPointwisePlanBuilder
// =============================================================

TEST(TestGpuPointwisePlanBuilder, PlanConstruction)
{
    const GpuPointwisePlanBuilder patient;

    for(const auto& builder :
        {createUnaryGraph(), createBinaryGraph(), createTernaryGraph(), createCompareGraph()})
    {
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());

        const auto builtPlan = patient.buildNodePlan(graph, graph.getNode(0));

        EXPECT_NE(dynamic_cast<GpuPointwisePlan*>(builtPlan.get()), nullptr);
    }
}

TEST(TestGpuPointwisePlanBuilder, IsApplicable)
{
    const GpuPointwisePlanBuilder patient;

    EXPECT_TRUE(isApplicable(patient, createUnaryGraph()));
    EXPECT_TRUE(isApplicable(patient, createBinaryGraph()));
    EXPECT_TRUE(isApplicable(patient, createTernaryGraph()));
    EXPECT_TRUE(isApplicable(patient, createCompareGraph()));
}

TEST(TestGpuPointwisePlanBuilder, IsNotApplicableWithAMissingTensor)
{
    const GpuPointwisePlanBuilder patient;
    const auto unary = createUnaryGraph();
    const auto binary = createBinaryGraph();
    const auto ternary = createTernaryGraph();

    for(const auto* builder : {&unary, &binary, &ternary})
    {
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder->GetBufferPointer(), builder->GetSize());
        const auto* nodeAttributes = graph.getNode(0).attributes_as_PointwiseAttributes();
        ASSERT_NE(nodeAttributes, nullptr);

        std::vector<int64_t> uids
            = {nodeAttributes->in_0_tensor_uid(), nodeAttributes->out_0_tensor_uid()};
        if(nodeAttributes->in_1_tensor_uid().has_value())
        {
            uids.push_back(nodeAttributes->in_1_tensor_uid().value());
        }
        if(nodeAttributes->in_2_tensor_uid().has_value())
        {
            uids.push_back(nodeAttributes->in_2_tensor_uid().value());
        }
        for(const auto uid : uids)
        {
            auto tensorMapCopy = graph.getTensorMap();
            tensorMapCopy.erase(uid);
            EXPECT_FALSE(patient.isApplicable(graph.getNode(0), tensorMapCopy)) << "tensor " << uid;
        }
    }
}

TEST(TestGpuPointwisePlanBuilder, IsNotApplicableForRaggedTensors)
{
    const GpuPointwisePlanBuilder patient;

    for(const auto& builder : {createUnaryGraph(), createBinaryGraph(), createTernaryGraph()})
    {
        const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

        auto ragged = markFirstTensorRagged(builder.GetBufferPointer());
        const auto raggedWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            ragged.data(), ragged.size());
        EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
    }
}

TEST(TestGpuPointwisePlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = createValidBatchnormInferenceGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graph, graph.getNode(0)), std::runtime_error);
}

TEST(TestGpuPointwisePlanBuilder, IsApplicableForSupportedModes)
{
    const GpuPointwisePlanBuilder patient;

    for(const auto mode : {PointwiseMode::IDENTITY,    PointwiseMode::ABS,
                           PointwiseMode::NEG,         PointwiseMode::RELU_FWD,
                           PointwiseMode::SIGMOID_FWD, PointwiseMode::TANH_FWD,
                           PointwiseMode::GELU_FWD,    PointwiseMode::GELU_APPROX_TANH_FWD,
                           PointwiseMode::SWISH_FWD,   PointwiseMode::EXP,
                           PointwiseMode::LOG,         PointwiseMode::SQRT,
                           PointwiseMode::RSQRT,       PointwiseMode::RECIPROCAL,
                           PointwiseMode::SIN,         PointwiseMode::TAN,
                           PointwiseMode::ERF,         PointwiseMode::CEIL,
                           PointwiseMode::FLOOR,       PointwiseMode::ELU_FWD,
                           PointwiseMode::SOFTPLUS_FWD})
    {
        EXPECT_TRUE(isApplicable(patient, createUnaryGraph(mode))) << EnumNamePointwiseMode(mode);
    }

    for(const auto mode : {PointwiseMode::ADD,
                           PointwiseMode::SUB,
                           PointwiseMode::MUL,
                           PointwiseMode::MAX_OP,
                           PointwiseMode::MIN_OP,
                           PointwiseMode::SIGMOID_BWD,
                           PointwiseMode::TANH_BWD,
                           PointwiseMode::RELU_BWD})
    {
        EXPECT_TRUE(isApplicable(patient, createBinaryGraph(mode))) << EnumNamePointwiseMode(mode);
    }
}

// The modes the GPU lacks are a capability limit of the executor (ALMIOPEN-3085): the shared rule
// accepts every one of these graphs for the CPU reference, so only the builder declines them.
TEST(TestGpuPointwisePlanBuilder, ModesWithoutAKernelAreDeclinedWhateverTheDataTypes)
{
    const GpuPointwisePlanBuilder patient;
    const std::set<PointwiseMode> withoutKernel = {PointwiseMode::LOGICAL_NOT,
                                                   PointwiseMode::LOGICAL_AND,
                                                   PointwiseMode::LOGICAL_OR,
                                                   PointwiseMode::GEN_INDEX,
                                                   PointwiseMode::DIV,
                                                   PointwiseMode::ADD_SQUARE,
                                                   PointwiseMode::CMP_EQ,
                                                   PointwiseMode::CMP_NEQ,
                                                   PointwiseMode::CMP_GE,
                                                   PointwiseMode::CMP_LT,
                                                   PointwiseMode::CMP_LE,
                                                   PointwiseMode::GELU_BWD,
                                                   PointwiseMode::GELU_APPROX_TANH_BWD,
                                                   PointwiseMode::SWISH_BWD,
                                                   PointwiseMode::ELU_BWD,
                                                   PointwiseMode::SOFTPLUS_BWD};
    EXPECT_EQ(withoutKernel.size(), 16U);

    for(const auto mode : EnumValuesPointwiseMode())
    {
        if(mode == PointwiseMode::UNSET)
        {
            continue;
        }
        EXPECT_EQ(isGpuPointwiseMode(mode), withoutKernel.count(mode) == 0)
            << EnumNamePointwiseMode(mode);
    }

    // The same graphs a CPU-accepted tuple would give: only the mode decides.
    EXPECT_FALSE(isApplicable(patient, createBinaryGraph(PointwiseMode::DIV)));
    EXPECT_FALSE(isApplicable(patient, createBinaryGraph(PointwiseMode::ADD_SQUARE)));
    EXPECT_FALSE(isApplicable(patient, createBinaryGraph(PointwiseMode::ELU_BWD)));
    for(const auto mode : {PointwiseMode::CMP_EQ,
                           PointwiseMode::CMP_NEQ,
                           PointwiseMode::CMP_GE,
                           PointwiseMode::CMP_LT,
                           PointwiseMode::CMP_LE})
    {
        EXPECT_FALSE(isApplicable(patient, createCompareGraph(mode)))
            << EnumNamePointwiseMode(mode);
    }
}

TEST(TestGpuPointwisePlanBuilder, ComparisonRequiresBooleanOutput)
{
    const GpuPointwisePlanBuilder patient;

    EXPECT_TRUE(
        isApplicable(patient, createCompareGraph(PointwiseMode::CMP_GT, DataType::BOOLEAN)));
    // A float output is not valid for a comparison
    EXPECT_FALSE(isApplicable(patient, createCompareGraph(PointwiseMode::CMP_GT, DataType::FLOAT)));
}

TEST(TestGpuPointwisePlanBuilder, BooleanOutputIsOnlyApplicableToComparisons)
{
    const GpuPointwisePlanBuilder patient;

    // MAX_OP graph with a boolean output tensor
    const auto strides = generateStrides(DIMS);
    auto spec = PointwiseGraphSpec::binary(
        PointwiseMode::MAX_OP, DIMS, strides, DIMS, strides, DIMS, strides);
    spec.ioDataType = DataType::BOOLEAN;
    spec.secondInputDataType = DataType::FLOAT;

    EXPECT_FALSE(isApplicable(patient, createPointwiseGraph(spec)));
}

TEST(TestGpuPointwisePlanBuilder, BinarySelectRequiresABooleanMask)
{
    const GpuPointwisePlanBuilder patient;

    EXPECT_TRUE(isApplicable(patient, createTernaryGraph(DataType::BOOLEAN)));
    EXPECT_FALSE(isApplicable(patient, createTernaryGraph(DataType::FLOAT)));
}

// =============================================================
// Test executing the plans
// =============================================================

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, ExecutePlanEluWithAlpha)
{
    SKIP_IF_NO_DEVICES();

    // The alpha attribute on the node must reach the kernel
    const float alpha = 2.5f;
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::ELU_FWD,
                                                                        DIMS,
                                                                        generateStrides(DIMS),
                                                                        DIMS,
                                                                        generateStrides(DIMS),
                                                                        DataType::FLOAT,
                                                                        DataType::FLOAT,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        alpha));
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> inputTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(inputTensor, -3.0f, 3.0f, 1U);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const float x = static_cast<float*>(inputTensor.rawHostData())[i];
        const float expected = (x > 0.0f) ? x : alpha * std::expm1(x);
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, ExecutePlanSoftplusWithBeta)
{
    SKIP_IF_NO_DEVICES();

    // The beta attribute on the node must reach the kernel
    const float beta = 2.0f;
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::SOFTPLUS_FWD,
                                                                        DIMS,
                                                                        generateStrides(DIMS),
                                                                        DIMS,
                                                                        generateStrides(DIMS),
                                                                        DataType::FLOAT,
                                                                        DataType::FLOAT,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        std::nullopt,
                                                                        beta));
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> inputTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(inputTensor, -3.0f, 3.0f, 1U);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const auto x = static_cast<double>(static_cast<float*>(inputTensor.rawHostData())[i]);
        const auto betaDouble = static_cast<double>(beta);
        const auto expected = static_cast<float>(std::log1p(std::exp(betaDouble * x)) / betaDouble);
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, ExecutePlanEluWithDefaultAlpha)
{
    SKIP_IF_NO_DEVICES();

    // Without an alpha attribute on the node, the kernel uses the default of 1
    const float alpha = 1.0f;
    const auto builder = createUnaryGraph(PointwiseMode::ELU_FWD);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> inputTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(inputTensor, -3.0f, 3.0f, 1U);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const float x = static_cast<float*>(inputTensor.rawHostData())[i];
        const float expected = (x > 0.0f) ? x : alpha * std::expm1(x);
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, ExecutePlanSoftplusWithDefaultBeta)
{
    SKIP_IF_NO_DEVICES();

    // Without a beta attribute on the node, the kernel uses the default of 1
    const float beta = 1.0f;
    const auto builder = createUnaryGraph(PointwiseMode::SOFTPLUS_FWD);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> inputTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(inputTensor, -3.0f, 3.0f, 1U);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const auto x = static_cast<double>(static_cast<float*>(inputTensor.rawHostData())[i]);
        const auto betaDouble = static_cast<double>(beta);
        const auto expected = static_cast<float>(std::log1p(std::exp(betaDouble * x)) / betaDouble);
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanMaxMin)
{
    SKIP_IF_NO_DEVICES();

    const GpuPointwisePlanBuilder patient;

    for(const auto mode : {PointwiseMode::MAX_OP, PointwiseMode::MIN_OP})
    {
        const auto builder = createBinaryGraph(mode);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

        Tensor<float> input0Tensor(DIMS);
        Tensor<float> input1Tensor(DIMS);
        Tensor<float> outputTensor(DIMS);
        fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
        fillWithRandomValues(input1Tensor, -1.0f, 1.0f, 2U);
        outputTensor.fillWithValue(0);

        // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
        input0Tensor.memory().hostData();
        input1Tensor.memory().hostData();

        std::unordered_map<int64_t, void*> variantPack;
        variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
        variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
        variantPack[OUT_UID] = outputTensor.rawDeviceData();

        plan->execute(variantPack);
        outputTensor.markDeviceModified();

        for(size_t i = 0; i < outputTensor.elementCount(); ++i)
        {
            const float x0 = static_cast<float*>(input0Tensor.rawHostData())[i];
            const float x1 = static_cast<float*>(input1Tensor.rawHostData())[i];
            const float expected
                = (mode == PointwiseMode::MAX_OP) ? std::max(x0, x1) : std::min(x0, x1);
            EXPECT_EQ(expected, static_cast<float*>(outputTensor.rawHostData())[i])
                << "Mismatch at index " << i;
        }
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpGt)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<bool> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
    fillWithRandomValues(input1Tensor, -1.0f, 1.0f, 2U);
    outputTensor.fillWithValue(false);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
    variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const bool expected = static_cast<float*>(input0Tensor.rawHostData())[i]
                              > static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseTernaryPlanDeviceFp32, ExecutePlanBinarySelect)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createTernaryGraph();
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<bool> maskTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
    fillWithRandomValues(input1Tensor, -1.0f, 1.0f, 2U);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();
    auto* maskData = maskTensor.memory().hostData();
    for(size_t i = 0; i < maskTensor.elementCount(); ++i)
    {
        maskData[i] = (i % 3) == 0;
    }
    maskTensor.memory().markHostModified();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
    variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
    variantPack[IN_2_UID] = maskTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const float expected = ((i % 3) == 0) ? static_cast<float*>(input0Tensor.rawHostData())[i]
                                              : static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<float*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

// A pass-by-value operand is staged from the graph in its own storage type; a tensor operand is not.
TEST(TestGpuPointwisePassByValueOperand, StorageBytesComeFromTheGraphInTheOperandType)
{
    const auto builder = createMulByBakedScalarGraph(/*runtimeWithDefault=*/false);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& tensorMap = graph.getTensorMap();

    const auto scale = passByValueStorageBytes(
        hipdnn_test_sdk::detail::unpackTensorAttributes(*tensorMap.at(IN_1_UID)));
    ASSERT_TRUE(scale.has_value());
    ASSERT_EQ(scale->size(), sizeof(hipdnn_data_sdk::types::bfloat16));
    hipdnn_data_sdk::types::bfloat16 value;
    std::memcpy(&value, scale->data(), sizeof(value));
    EXPECT_EQ(static_cast<float>(value), 0.5f);

    EXPECT_FALSE(passByValueStorageBytes(
                     hipdnn_test_sdk::detail::unpackTensorAttributes(*tensorMap.at(IN_0_UID)))
                     .has_value());
}

// The scale node of the fused conv + scale + bias + relu bundles: the bundle harness fills every
// input, the baked scalar's variant-pack slot included, so the slot holds a value other than the
// graph's. The reference must multiply by the graph's 0.5, for a baked value and for a runtime
// scalar with a default (the slot here is a device buffer, not a host scalar, as the harness binds it).
TEST(TestGpuPointwiseBinaryPlanDeviceFp32, MulByPassByValueScalarReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    for(const bool runtimeWithDefault : {false, true})
    {
        const auto builder = createMulByBakedScalarGraph(runtimeWithDefault);
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const GpuPointwisePlanBuilder patient;
        if(runtimeWithDefault && !patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
        {
            continue; // the builder declines runtime pass-by-value operands
        }
        ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
        const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

        Tensor<float> input0Tensor(DIMS);
        Tensor<float> outputTensor(DIMS);
        fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
        outputTensor.fillWithValue(0);
        input0Tensor.memory().hostData();

        const hipdnn_data_sdk::types::bfloat16 slotValue(7.0f);
        void* slot = nullptr;
        ASSERT_EQ(hipMalloc(&slot, sizeof(slotValue)), hipSuccess);
        ASSERT_EQ(hipMemcpy(slot, &slotValue, sizeof(slotValue), hipMemcpyHostToDevice),
                  hipSuccess);

        std::unordered_map<int64_t, void*> variantPack;
        variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
        variantPack[IN_1_UID] = slot;
        variantPack[OUT_UID] = outputTensor.rawDeviceData();

        plan->execute(variantPack);
        outputTensor.markDeviceModified();
        ASSERT_EQ(hipFree(slot), hipSuccess);

        for(size_t i = 0; i < outputTensor.elementCount(); ++i)
        {
            const float x = static_cast<float*>(input0Tensor.rawHostData())[i];
            EXPECT_EQ(0.5f * x, static_cast<float*>(outputTensor.rawHostData())[i])
                << "Mismatch at index " << i << " (runtime with default: " << runtimeWithDefault
                << ")";
        }
    }
}
