// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/PointwiseValidation.hpp>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "RaggedGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuPointwisePlan.hpp"
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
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

flatbuffers::FlatBufferBuilder createUnaryGraph(PointwiseMode mode = PointwiseMode::ABS,
                                                DataType ioDataType = DataType::FLOAT,
                                                DataType computeDataType = DataType::FLOAT)
{
    return createPointwiseGraph(PointwiseGraphSpec::unary(mode,
                                                          DIMS,
                                                          generateStrides(DIMS),
                                                          DIMS,
                                                          generateStrides(DIMS),
                                                          ioDataType,
                                                          computeDataType));
}

flatbuffers::FlatBufferBuilder createBinaryGraph(PointwiseMode mode = PointwiseMode::MAX_OP,
                                                 DataType ioDataType = DataType::FLOAT,
                                                 DataType computeDataType = DataType::FLOAT)
{
    const auto strides = generateStrides(DIMS);
    return createPointwiseGraph(PointwiseGraphSpec::binary(
        mode, DIMS, strides, DIMS, strides, DIMS, strides, ioDataType, computeDataType));
}

flatbuffers::FlatBufferBuilder createTernaryGraph(DataType maskDataType = DataType::BOOLEAN,
                                                  PointwiseMode mode = PointwiseMode::BINARY_SELECT,
                                                  DataType ioDataType = DataType::FLOAT,
                                                  DataType computeDataType = DataType::FLOAT)
{
    const auto strides = generateStrides(DIMS);
    auto spec = PointwiseGraphSpec::binary(
        mode, DIMS, strides, DIMS, strides, DIMS, strides, ioDataType, computeDataType);
    spec.thirdInputDims = DIMS;
    spec.thirdInputStrides = strides;
    spec.thirdInputDataType = maskDataType;
    return createPointwiseGraph(spec);
}

flatbuffers::FlatBufferBuilder createGenIndexGraph(PointwiseMode mode = PointwiseMode::GEN_INDEX,
                                                   DataType ioDataType = DataType::INT32)
{
    const auto strides = generateStrides(DIMS);
    const auto spec = PointwiseGraphSpec::genIndex(mode, DIMS, strides, 0, ioDataType);
    return createPointwiseGraph(spec);
}

// The graph spec uses one data type for the input and output, so a comparison with its boolean output
// is built here.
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

bool isApplicable(const GpuPointwisePlanBuilder& builder,
                  const flatbuffers::FlatBufferBuilder& graphBuilder)
{
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    return builder.isApplicable(graph.getNode(0), graph.getTensorMap());
}

// A pass-by-value operand, baked or supplied at runtime, makes a builder decline the graph.
template <typename PlanBuilder>
void expectDeclinesPassByValueOperand(const PlanBuilder& patient,
                                      const flatbuffers::FlatBufferBuilder& builder,
                                      int64_t operandUid)
{
    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    for(const bool baked : {false, true})
    {
        const auto graphT = std::unique_ptr<GraphT>(GetGraph(builder.GetBufferPointer())->UnPack());
        for(const auto& tensor : graphT->tensors)
        {
            if(tensor->uid == operandUid)
            {
                tensor->is_runtime_pass_by_value = !baked;
                if(baked)
                {
                    tensor->value.Set(Float32Value(2.0f));
                }
            }
        }
        flatbuffers::FlatBufferBuilder repacked;
        repacked.Finish(CreateGraph(repacked, graphT.get()));
        const auto wrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            repacked.GetBufferPointer(), repacked.GetSize());
        EXPECT_FALSE(patient.isApplicable(wrap.getNode(0), wrap.getTensorMap()))
            << (baked ? "baked scalar" : "runtime scalar");
    }
}

} // namespace

// =============================================================
// Test GpuPointwisePlanBuilder
// =============================================================

TEST(TestGpuPointwisePlanBuilder, PlanConstruction)
{
    const GpuPointwisePlanBuilder patient;

    for(const auto& builder : {createUnaryGraph(),
                               createBinaryGraph(),
                               createTernaryGraph(),
                               createCompareGraph(),
                               createGenIndexGraph()})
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
    EXPECT_TRUE(isApplicable(patient, createGenIndexGraph()));
}

TEST(TestGpuPointwisePlanBuilder, IsNotApplicableWithAMissingTensor)
{
    const GpuPointwisePlanBuilder patient;
    const auto unary = createUnaryGraph();
    const auto binary = createBinaryGraph();
    const auto ternary = createTernaryGraph();
    const auto genIndex = createGenIndexGraph();

    for(const auto* builder : {&unary, &binary, &ternary, &genIndex})
    {
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder->GetBufferPointer(), builder->GetSize());
        const auto* nodeAttributes = graph.getNode(0).attributes_as_PointwiseAttributes();
        ASSERT_NE(nodeAttributes, nullptr);

        std::vector<int64_t> uids = {nodeAttributes->out_0_tensor_uid()};
        if(!hipdnn_flatbuffers_sdk::utilities::isGenIndexPointwiseMode(nodeAttributes->operation()))
        {
            uids.push_back(nodeAttributes->in_0_tensor_uid());
        }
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

    for(const auto& builder :
        {createUnaryGraph(), createBinaryGraph(), createTernaryGraph(), createGenIndexGraph()})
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
                           PointwiseMode::RELU_BWD,
                           PointwiseMode::DIV,
                           PointwiseMode::ADD_SQUARE,
                           PointwiseMode::GELU_BWD,
                           PointwiseMode::GELU_APPROX_TANH_BWD,
                           PointwiseMode::SWISH_BWD,
                           PointwiseMode::ELU_BWD,
                           PointwiseMode::SOFTPLUS_BWD})
    {
        EXPECT_TRUE(isApplicable(patient, createBinaryGraph(mode))) << EnumNamePointwiseMode(mode);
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

TEST(TestGpuPointwiseBinaryPlanBuilder, IsNotApplicableForPassByValueOperands)
{
    const GpuPointwisePlanBuilder patient;

    expectDeclinesPassByValueOperand(patient, createUnaryGraph(), IN_0_UID);
    expectDeclinesPassByValueOperand(patient, createBinaryGraph(), IN_1_UID);
    expectDeclinesPassByValueOperand(patient, createTernaryGraph(), IN_2_UID);
}

TEST(TestGpuPointwisePlanBuilder, GenIndexRequiresAnAxis)
{
    const GpuPointwisePlanBuilder patient;

    auto spec = PointwiseGraphSpec::genIndex(
        PointwiseMode::GEN_INDEX, DIMS, generateStrides(DIMS), 0, DataType::INT32);
    ASSERT_TRUE(isApplicable(patient, createPointwiseGraph(spec)));

    // A GEN_INDEX graph without an axis_tensor_uid (i.e. the axis; the parameter is misnamed and
    // not actually a tensor UID) must be inapplicable
    spec.axis = std::nullopt;
    EXPECT_FALSE(isApplicable(patient, createPointwiseGraph(spec)));
}

TEST(TestGpuPointwisePlanBuilder, GenIndexIsApplicableOnlyForAxesWithinOutputRank)
{
    const GpuPointwisePlanBuilder patient;
    const auto rank = static_cast<int64_t>(DIMS.size());

    for(const auto& [axis, valid] :
        {std::pair<int64_t, bool>{0, true}, {rank - 1, true}, {-1, false}, {rank, false}})
    {
        const auto builder = createPointwiseGraph(PointwiseGraphSpec::genIndex(
            PointwiseMode::GEN_INDEX, DIMS, generateStrides(DIMS), axis, DataType::INT32));

        EXPECT_EQ(isApplicable(patient, builder), valid) << "axis " << axis;
    }
}

TEST(TestGpuPointwisePlanBuilder, GenIndexPlanThrowsForAxesOutsideOutputRank)
{
    const GpuPointwisePlanBuilder patient;
    const auto rank = static_cast<int64_t>(DIMS.size());

    for(const int64_t axis : {int64_t{-1}, rank})
    {
        const auto builder = createPointwiseGraph(PointwiseGraphSpec::genIndex(
            PointwiseMode::GEN_INDEX, DIMS, generateStrides(DIMS), axis, DataType::INT32));
        const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            builder.GetBufferPointer(), builder.GetSize());
        const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

        // The axis is checked before anything is launched, so no device buffer is needed
        const std::unordered_map<int64_t, void*> variantPack = {{OUT_UID, nullptr}};
        EXPECT_THROW(plan->execute(variantPack), std::runtime_error) << "axis " << axis;
    }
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

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanIgnoresParametersOfOtherModes)
{
    SKIP_IF_NO_DEVICES();

    // Like the CPU reference, ADD takes the node as it is however many parameters are set on it
    const auto strides = generateStrides(DIMS);
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ADD,
                                                                         DIMS,
                                                                         strides,
                                                                         DIMS,
                                                                         strides,
                                                                         DIMS,
                                                                         strides,
                                                                         DataType::FLOAT,
                                                                         DataType::FLOAT,
                                                                         std::nullopt,
                                                                         false,
                                                                         false,
                                                                         false,
                                                                         false,
                                                                         0.5f,
                                                                         6.0f,
                                                                         0.1f,
                                                                         2.0f,
                                                                         2.0f,
                                                                         2.0f));
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    ASSERT_TRUE(patient.isApplicable(graph.getNode(0), graph.getTensorMap()));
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
        EXPECT_FLOAT_EQ(x0 + x1, static_cast<float*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpGt)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_GT);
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

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpEq)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_EQ);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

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
                              == static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpGe)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_GE);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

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
                              >= static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpLe)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_LE);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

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
                              <= static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpLt)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_LT);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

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
                              < static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanCmpNeq)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCompareGraph(PointwiseMode::CMP_NEQ);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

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
                              != static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanBackwardEluWithAlpha)
{
    SKIP_IF_NO_DEVICES();

    // The alpha attribute on the node must reach the kernel
    const float alpha = 2.5f;
    const auto builder = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::ELU_BWD,
                                                                         DIMS,
                                                                         generateStrides(DIMS),
                                                                         DIMS,
                                                                         generateStrides(DIMS),
                                                                         DIMS,
                                                                         generateStrides(DIMS),
                                                                         DataType::FLOAT,
                                                                         DataType::FLOAT,
                                                                         std::nullopt,
                                                                         false,
                                                                         false,
                                                                         false,
                                                                         false,
                                                                         std::nullopt,
                                                                         std::nullopt,
                                                                         std::nullopt,
                                                                         std::nullopt,
                                                                         alpha));
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -3.0f, 3.0f, 1U);
    fillWithRandomValues(input1Tensor, -3.0f, 3.0f, 2U);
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
        const float dy = static_cast<float*>(input0Tensor.rawHostData())[i];
        const float x = static_cast<float*>(input1Tensor.rawHostData())[i];
        const float localGradient = x > 0.0f ? 1.0f : alpha * std::exp(x);
        const float expected = dy * localGradient;
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, ExecutePlanBackwardSoftplusWithBeta)
{
    SKIP_IF_NO_DEVICES();

    // The beta attribute on the node must reach the kernel
    const float beta = 2.0f;
    const auto builder
        = createPointwiseGraph(PointwiseGraphSpec::binary(PointwiseMode::SOFTPLUS_BWD,
                                                          DIMS,
                                                          generateStrides(DIMS),
                                                          DIMS,
                                                          generateStrides(DIMS),
                                                          DIMS,
                                                          generateStrides(DIMS),
                                                          DataType::FLOAT,
                                                          DataType::FLOAT,
                                                          std::nullopt,
                                                          false,
                                                          false,
                                                          false,
                                                          false,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          std::nullopt,
                                                          beta));
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -3.0f, 3.0f, 1U);
    fillWithRandomValues(input1Tensor, -3.0f, 3.0f, 2U);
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
        const auto dy = static_cast<double>(static_cast<float*>(input0Tensor.rawHostData())[i]);
        const auto x = static_cast<double>(static_cast<float*>(input1Tensor.rawHostData())[i]);
        const auto betaDouble = static_cast<double>(beta);
        const auto expected = dy / (1.0 + std::exp(-betaDouble * x));
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanBackwardSoftplusWithDefaultBeta)
{
    SKIP_IF_NO_DEVICES();

    // Without a beta attribute on the node, the kernel uses the default of 1
    const float beta = 1.0f;
    const auto builder = createBinaryGraph(PointwiseMode::SOFTPLUS_BWD);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -3.0f, 3.0f, 1U);
    fillWithRandomValues(input1Tensor, -3.0f, 3.0f, 2U);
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
        const auto dy = static_cast<double>(static_cast<float*>(input0Tensor.rawHostData())[i]);
        const auto x = static_cast<double>(static_cast<float*>(input1Tensor.rawHostData())[i]);
        const auto betaDouble = static_cast<double>(beta);
        const auto expected = dy / (1.0 + std::exp(-betaDouble * x));
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, ExecutePlanEluBackwardWithDefaultAlpha)
{
    SKIP_IF_NO_DEVICES();

    // Without an alpha attribute on the node, the kernel uses the default of 1
    const float alpha = 1.0f;
    const auto builder = createBinaryGraph(PointwiseMode::ELU_BWD);
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuPointwisePlanBuilder patient;
    auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -3.0f, 3.0f, 1U);
    fillWithRandomValues(input1Tensor, -3.0f, 3.0f, 2U);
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
        const float dy = static_cast<float*>(input0Tensor.rawHostData())[i];
        const float x = static_cast<float*>(input1Tensor.rawHostData())[i];
        const float localGradient = x > 0.0f ? 1.0f : alpha * std::exp(x);
        const float expected = dy * localGradient;
        EXPECT_NEAR(expected, static_cast<float*>(outputTensor.rawHostData())[i], 1e-5f)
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
