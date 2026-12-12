// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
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

// One input of createPassByValueGraph: a tensor over DIMS, or a pass-by-value scalar of `value`
// (baked; `runtime` also sets is_runtime_pass_by_value, keeping the value as its default).
struct PointwiseInput
{
    DataType dataType = DataType::FLOAT;
    bool passByValue = false;
    double value = 0.0;
    bool runtime = false;
    std::vector<int64_t> scalarDims; // empty: all ones, of the rank of DIMS
};

PointwiseInput tensorInput(DataType dataType = DataType::FLOAT)
{
    PointwiseInput input;
    input.dataType = dataType;
    return input;
}

PointwiseInput scalarInput(DataType dataType, double value)
{
    PointwiseInput input;
    input.dataType = dataType;
    input.passByValue = true;
    input.value = value;
    return input;
}

// One `mode` node over DIMS with a FLOAT output and the given inputs (in_0, in_1, then the mask).
flatbuffers::FlatBufferBuilder createPassByValueGraph(PointwiseMode mode,
                                                      const std::vector<PointwiseInput>& inputs)
{
    const auto strides = generateStrides(DIMS);
    const std::vector<int64_t> uids = {IN_0_UID, IN_1_UID, IN_2_UID};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, OUT_UID, "out_0", DataType::FLOAT, &strides, &DIMS));
    for(size_t i = 0; i < inputs.size(); ++i)
    {
        const auto& input = inputs[i];
        if(!input.passByValue)
        {
            tensors.push_back(CreateTensorAttributesDirect(
                builder, uids.at(i), "tensor", input.dataType, &strides, &DIMS));
            continue;
        }
        const std::vector<int64_t> dims
            = input.scalarDims.empty() ? std::vector<int64_t>(DIMS.size(), 1) : input.scalarDims;
        const auto scalarStrides = generateStrides(dims);
        TensorValue valueType = TensorValue::Float32Value;
        flatbuffers::Offset<void> value
            = builder.CreateStruct(Float32Value(static_cast<float>(input.value))).Union();
        if(input.dataType == DataType::BFLOAT16)
        {
            valueType = TensorValue::BFloat16Value;
            value = builder.CreateStruct(BFloat16Value(static_cast<float>(input.value))).Union();
        }
        else if(input.dataType == DataType::BOOLEAN)
        {
            valueType = TensorValue::BoolValue;
            value = builder.CreateStruct(BoolValue(input.value != 0.0)).Union();
        }
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       uids.at(i),
                                                       "scalar",
                                                       input.dataType,
                                                       &scalarStrides,
                                                       &dims,
                                                       /*virtual_=*/false,
                                                       valueType,
                                                       value,
                                                       input.runtime));
    }
    const auto optionalUid = [&](size_t i) {
        return inputs.size() > i ? flatbuffers::Optional<int64_t>(uids.at(i))
                                 : flatbuffers::nullopt;
    };
    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          mode,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          IN_0_UID,
                                                          optionalUid(1),
                                                          optionalUid(2),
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

// A device buffer holding `value`, freed with hipFree on every path out of the test.
using DeviceBuffer = std::unique_ptr<void, void (*)(void*)>;

template <typename T>
DeviceBuffer deviceSentinel(T value)
{
    void* ptr = nullptr;
    if(hipMalloc(&ptr, sizeof(T)) != hipSuccess)
    {
        throw std::runtime_error("hipMalloc failed for a pack-slot sentinel");
    }
    DeviceBuffer buffer(ptr, [](void* p) { (void)hipFree(p); });
    if(hipMemcpy(ptr, &value, sizeof(T), hipMemcpyHostToDevice) != hipSuccess)
    {
        throw std::runtime_error("hipMemcpy failed for a pack-slot sentinel");
    }
    return buffer;
}

// Runs the node of `builder` with FLOAT tensors for its tensor inputs (in_0 from seed 1, in_1 from
// seed 2; a BOOLEAN mask true at every third element) and `slots` bound to its pass-by-value
// inputs' variant-pack slots. Returns the output with the input tensors' values.
struct PassByValueRun
{
    std::vector<float> in0;
    std::vector<float> in1;
    std::vector<float> out;
};

PassByValueRun runPassByValueGraph(const flatbuffers::FlatBufferBuilder& builder,
                                   const std::unordered_map<int64_t, void*>& slots)
{
    const auto graph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const GpuPointwisePlanBuilder patient;
    if(!patient.isApplicable(graph.getNode(0), graph.getTensorMap()))
    {
        throw std::runtime_error("the GPU pointwise plan builder declined the graph");
    }
    const auto plan = patient.buildNodePlan(graph, graph.getNode(0));

    Tensor<float> input0Tensor(DIMS);
    Tensor<float> input1Tensor(DIMS);
    Tensor<bool> maskTensor(DIMS);
    Tensor<float> outputTensor(DIMS);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
    fillWithRandomValues(input1Tensor, -1.0f, 1.0f, 2U);
    outputTensor.fillWithValue(0);
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();
    auto* maskData = maskTensor.memory().hostData();
    for(size_t i = 0; i < maskTensor.elementCount(); ++i)
    {
        maskData[i] = (i % 3) == 0;
    }
    maskTensor.memory().markHostModified();

    std::unordered_map<int64_t, void*> variantPack = {{IN_0_UID, input0Tensor.rawDeviceData()},
                                                      {IN_1_UID, input1Tensor.rawDeviceData()},
                                                      {IN_2_UID, maskTensor.rawDeviceData()},
                                                      {OUT_UID, outputTensor.rawDeviceData()}};
    for(const auto& [uid, slot] : slots)
    {
        variantPack[uid] = slot;
    }
    plan->execute(variantPack);
    outputTensor.markDeviceModified();

    PassByValueRun run;
    const auto* in0 = static_cast<const float*>(input0Tensor.rawHostData());
    const auto* in1 = static_cast<const float*>(input1Tensor.rawHostData());
    const auto* out = static_cast<const float*>(outputTensor.rawHostData());
    run.in0.assign(in0, in0 + outputTensor.elementCount());
    run.in1.assign(in1, in1 + outputTensor.elementCount());
    run.out.assign(out, out + outputTensor.elementCount());
    return run;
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

// =============================================================
// Pass-by-value operands: the reference reads a baked value from the graph, never from its
// variant-pack slot. The bundle harness fills every input, a baked scalar's slot included, so
// each device test below puts a sentinel the result must not show in the slot.
// =============================================================

TEST(TestGpuPointwisePassByValueOperand, StorageBytesComeFromTheGraphInTheOperandType)
{
    const auto builder = createPassByValueGraph(
        PointwiseMode::MUL, {tensorInput(), scalarInput(DataType::BFLOAT16, 0.5)});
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

// An fp8 scalar is stored as its own bits, one byte.
TEST(TestGpuPointwisePassByValueOperand, Fp8StorageBytesAreTheValuesBits)
{
    for(const auto dataType :
        {DataType::FP8_E4M3, DataType::FP8_E5M2, DataType::FP8_E4M3_FNUZ, DataType::FP8_E5M2_FNUZ})
    {
        TensorAttributesT scalar;
        scalar.uid = IN_1_UID;
        scalar.data_type = dataType;
        scalar.dims = {1};
        scalar.strides = {1};
        constexpr uint8_t FP8_VALUE_BITS = 0x38; // a normal value in every format
        scalar.value.Set(Float8Value(FP8_VALUE_BITS));

        const auto bytes = passByValueStorageBytes(scalar);
        ASSERT_TRUE(bytes.has_value()) << EnumNameDataType(dataType);
        ASSERT_EQ(bytes->size(), 1U) << EnumNameDataType(dataType);
        EXPECT_EQ(bytes->front(), FP8_VALUE_BITS) << EnumNameDataType(dataType);
    }
}

TEST(TestGpuPointwisePlanBuilder, IsApplicableForABakedScalarOperand)
{
    const GpuPointwisePlanBuilder patient;
    EXPECT_TRUE(isApplicable(
        patient,
        createPassByValueGraph(PointwiseMode::MUL,
                               {tensorInput(), scalarInput(DataType::BFLOAT16, 0.5)})));
}

// The plan resolves baked values only: a runtime pass-by-value operand is declined, with a default
// as without one.
TEST(TestGpuPointwisePlanBuilder, IsNotApplicableForARuntimePassByValueOperandWithADefault)
{
    auto scale = scalarInput(DataType::BFLOAT16, 0.5);
    scale.runtime = true;
    const GpuPointwisePlanBuilder patient;
    EXPECT_FALSE(
        isApplicable(patient, createPassByValueGraph(PointwiseMode::MUL, {tensorInput(), scale})));
}

// A pass-by-value operand is staged as one element: one the graph gives more elements is declined.
TEST(TestGpuPointwisePlanBuilder, IsNotApplicableForAPassByValueOperandOfMoreThanOneElement)
{
    auto scale = scalarInput(DataType::FLOAT, 0.5);
    scale.scalarDims = {1, DIMS[1], 1, 1};
    const GpuPointwisePlanBuilder patient;
    EXPECT_FALSE(
        isApplicable(patient, createPassByValueGraph(PointwiseMode::MUL, {tensorInput(), scale})));
}

// The scale node of the fused conv + scale + bias + relu bundles: a baked BFLOAT16 in_1 of 0.5.
TEST(TestGpuPointwiseBinaryPlanDeviceFp32, MulByPassByValueScalarReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(hipdnn_data_sdk::types::bfloat16(7.0f));
    const auto run = runPassByValueGraph(
        createPassByValueGraph(PointwiseMode::MUL,
                               {tensorInput(), scalarInput(DataType::BFLOAT16, 0.5)}),
        {{IN_1_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ(0.5f * run.in0[i], run.out[i]) << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseBinaryPlanDeviceFp32, PassByValueIn0ReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(7.0f);
    const auto run = runPassByValueGraph(
        createPassByValueGraph(PointwiseMode::MUL,
                               {scalarInput(DataType::FLOAT, 0.5), tensorInput()}),
        {{IN_0_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ(0.5f * run.in1[i], run.out[i]) << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseUnaryPlanDeviceFp32, PassByValueIn0ReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(3.0f);
    const auto run = runPassByValueGraph(
        createPassByValueGraph(PointwiseMode::ABS, {scalarInput(DataType::FLOAT, -0.75)}),
        {{IN_0_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ(0.75f, run.out[i]) << "Mismatch at index " << i;
    }
}

// BINARY_SELECT: out = mask ? in_0 : in_1, with each of its inputs a baked scalar in turn.
TEST(TestGpuPointwiseTernaryPlanDeviceFp32, PassByValueIn0ReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(9.0f);
    const auto run = runPassByValueGraph(
        createPassByValueGraph(
            PointwiseMode::BINARY_SELECT,
            {scalarInput(DataType::FLOAT, 0.25), tensorInput(), tensorInput(DataType::BOOLEAN)}),
        {{IN_0_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ((i % 3) == 0 ? 0.25f : run.in1[i], run.out[i]) << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseTernaryPlanDeviceFp32, PassByValueIn1ReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(9.0f);
    const auto run = runPassByValueGraph(
        createPassByValueGraph(
            PointwiseMode::BINARY_SELECT,
            {tensorInput(), scalarInput(DataType::FLOAT, -0.5), tensorInput(DataType::BOOLEAN)}),
        {{IN_1_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ((i % 3) == 0 ? run.in0[i] : -0.5f, run.out[i]) << "Mismatch at index " << i;
    }
}

TEST(TestGpuPointwiseTernaryPlanDeviceFp32, PassByValueMaskReadsTheGraphNotThePackSlot)
{
    SKIP_IF_NO_DEVICES();

    const auto slot = deviceSentinel(false);
    const auto run = runPassByValueGraph(
        createPassByValueGraph(PointwiseMode::BINARY_SELECT,
                               {tensorInput(), tensorInput(), scalarInput(DataType::BOOLEAN, 1.0)}),
        {{IN_2_UID, slot.get()}});
    for(size_t i = 0; i < run.out.size(); ++i)
    {
        EXPECT_EQ(run.in0[i], run.out[i]) << "Mismatch at index " << i;
    }
}
