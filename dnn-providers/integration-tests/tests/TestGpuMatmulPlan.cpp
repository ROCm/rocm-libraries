// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <gtest/gtest.h>
#include <limits>

#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <unordered_map>

#include "MatmulGraphTestUtils.hpp"

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuMatmulPlan.hpp"

using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_flatbuffers_sdk::flatbuffer_utilities;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

constexpr int64_t A_UID = 10;
constexpr int64_t B_UID = 11;
constexpr int64_t C_UID = 12;

// Whether the builder accepts a matmul graph over these shapes, data types and operand kinds.
bool isApplicableTo(const std::vector<int64_t>& aDims,
                    const std::vector<int64_t>& bDims,
                    const std::vector<int64_t>& cDims,
                    DataType aType = DataType::FLOAT,
                    DataType bType = DataType::FLOAT,
                    DataType cType = DataType::FLOAT,
                    DataType computeType = DataType::FLOAT,
                    bool runtimePassByValue = false)
{
    const auto graphBuilder = createMatmulGraph(A_UID,
                                                B_UID,
                                                C_UID,
                                                aDims,
                                                generateStrides(aDims),
                                                bDims,
                                                generateStrides(bDims),
                                                cDims,
                                                generateStrides(cDims),
                                                aType,
                                                bType,
                                                cType,
                                                computeType,
                                                runtimePassByValue);
    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const GpuMatmulPlanBuilder planBuilder;
    return planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap());
}

} // namespace

TEST(TestGpuMatmulPlanBuilder, PlanConstruction)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const auto strides = generateStrides(dims);

    const auto graphBuilder = createMatmulGraph(A_UID,
                                                B_UID,
                                                C_UID,
                                                dims,
                                                strides,
                                                dims,
                                                strides,
                                                dims,
                                                strides,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);
    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const GpuMatmulPlanBuilder planBuilder;

    const auto builtPlan = planBuilder.buildNodePlan(graphWrapper, graphWrapper.getNode(0));

    const bool result = dynamic_cast<GpuMatmulPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);

    // Matmul builder should not be able to build a batchnorm fwd graph
    const auto batchnormGraphBuilder = createValidBatchnormFwdTrainingGraph();
    const auto batchnormGraphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        batchnormGraphBuilder.GetBufferPointer(), batchnormGraphBuilder.GetSize());
    EXPECT_THROW(planBuilder.buildNodePlan(batchnormGraphWrapper, batchnormGraphWrapper.getNode(0)),
                 std::runtime_error);
}

TEST(TestGpuMatmulPlanBuilder, IsApplicable)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const auto strides = generateStrides(dims);

    const auto graphBuilder = createMatmulGraph(A_UID,
                                                B_UID,
                                                C_UID,
                                                dims,
                                                strides,
                                                dims,
                                                strides,
                                                dims,
                                                strides,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);
    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const GpuMatmulPlanBuilder planBuilder;
    EXPECT_TRUE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));

    // Missing tensor should return false
    auto tensorMapCopy = graphWrapper.getTensorMap();
    tensorMapCopy.erase(A_UID);
    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), tensorMapCopy));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto graphBuilder = createValidBatchnormFwdTrainingGraph();
    const auto graphWrapper = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuMatmulPlanBuilder planBuilder;

    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

// The builder asks the shared rule: any float storage for a, b and c, and any reference compute
// type. Which combinations that is lives in acceptsMatmul; this covers the builder's use of it.
TEST(TestGpuMatmulPlanBuilder, IsApplicableAcceptsFloatStorageAndComputeTypes)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};

    EXPECT_TRUE(isApplicableTo(
        dims, dims, dims, DataType::HALF, DataType::HALF, DataType::FLOAT, DataType::FLOAT));
    EXPECT_TRUE(isApplicableTo(dims,
                               dims,
                               dims,
                               DataType::BFLOAT16,
                               DataType::BFLOAT16,
                               DataType::BFLOAT16,
                               DataType::BFLOAT16));
    EXPECT_TRUE(isApplicableTo(
        dims, dims, dims, DataType::FP8_E4M3, DataType::HALF, DataType::FLOAT, DataType::DOUBLE));
    EXPECT_TRUE(isApplicableTo(
        dims, dims, dims, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::HALF));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForTypesOutsideRule)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};

    // INT8 storage.
    EXPECT_FALSE(isApplicableTo(dims, dims, dims, DataType::INT8, DataType::INT8, DataType::INT8));
    // DOUBLE storage: only the compute type may be DOUBLE.
    EXPECT_FALSE(isApplicableTo(dims, dims, dims, DataType::FLOAT, DataType::DOUBLE));
    // Compute type neither float nor reference.
    EXPECT_FALSE(isApplicableTo(
        dims, dims, dims, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::INT32));
    EXPECT_FALSE(isApplicableTo(
        dims, dims, dims, DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, DataType::UNSET));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForRankMismatch)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const std::vector<int64_t> wrongDims = {8, 2, 2};

    EXPECT_FALSE(isApplicableTo(wrongDims, dims, dims));
    EXPECT_FALSE(isApplicableTo(dims, wrongDims, dims));
    EXPECT_FALSE(isApplicableTo(dims, dims, wrongDims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForRankTooSmall)
{
    const std::vector<int64_t> dims = {2};

    EXPECT_FALSE(isApplicableTo(dims, dims, dims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableAcceptsRankSix)
{
    EXPECT_TRUE(isApplicableTo({2, 3, 1, 4, 3, 2}, {2, 1, 5, 4, 2, 5}, {2, 3, 5, 4, 3, 5}));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForBatchIncompatible)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const std::vector<int64_t> wrongDims = {5, 8, 2, 2};

    EXPECT_FALSE(isApplicableTo(wrongDims, dims, dims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForKMismatch)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const std::vector<int64_t> wrongDims = {5, 8, 2, 3};

    EXPECT_FALSE(isApplicableTo(wrongDims, dims, dims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForMMismatch)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const std::vector<int64_t> wrongDims = {5, 8, 3, 2};

    EXPECT_FALSE(isApplicableTo(dims, dims, wrongDims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForNMismatch)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};
    const std::vector<int64_t> wrongDims = {5, 8, 2, 3};

    EXPECT_FALSE(isApplicableTo(dims, dims, wrongDims));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForZeroDim)
{
    const GpuMatmulPlanBuilder planBuilder;
    const auto graphBuilder = createMatmulGraph(A_UID,
                                                B_UID,
                                                C_UID,
                                                {2, 0, 2},
                                                {0, 2, 1},
                                                {2, 2, 3},
                                                {6, 3, 1},
                                                {2, 0, 3},
                                                {0, 3, 1},
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);
    const GraphWrapper graphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(graphWrapper.getNode(0), graphWrapper.getTensorMap()));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForMissingOrMismatchedStrides)
{
    const GpuMatmulPlanBuilder planBuilder;
    const std::vector<int64_t> dims = {2, 3, 2};
    const std::vector<int64_t> bDims = {2, 2, 3};
    const std::vector<int64_t> cDims = {2, 3, 3};
    const std::vector<int64_t> aStrides = {6, 2, 1};
    const std::vector<int64_t> bStrides = {6, 3, 1};
    const std::vector<int64_t> cStrides = {9, 3, 1};

    // Missing strides on A
    {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
        tensors.push_back(
            CreateTensorAttributesDirect(builder, A_UID, "a", DataType::FLOAT, nullptr, &dims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, B_UID, "b", DataType::FLOAT, &bStrides, &bDims));
        tensors.push_back(
            CreateTensorAttributesDirect(builder, C_UID, "c", DataType::FLOAT, &cStrides, &cDims));
        const auto matmulAttrs = CreateMatmulAttributes(builder, A_UID, B_UID, C_UID);
        std::vector<flatbuffers::Offset<Node>> nodes;
        nodes.push_back(CreateNodeDirect(builder,
                                         "matmul",
                                         DataType::FLOAT,
                                         NodeAttributes::MatmulAttributes,
                                         matmulAttrs.Union()));
        builder.Finish(CreateGraphDirect(builder,
                                         "matmul",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes));
        const GraphWrapper wrap(builder.GetBufferPointer(), builder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // Mismatched stride length on B
    {
        const auto graphBuilder = createMatmulGraph(A_UID,
                                                    B_UID,
                                                    C_UID,
                                                    dims,
                                                    aStrides,
                                                    bDims,
                                                    {3, 1},
                                                    cDims,
                                                    cStrides,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT);
        const GraphWrapper wrap(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForPassByValueTensors)
{
    const std::vector<int64_t> dims = {4, 8, 2, 2};

    EXPECT_FALSE(isApplicableTo(dims,
                                dims,
                                dims,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                DataType::FLOAT,
                                true));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForBakedPassByValueTensors)
{
    const GpuMatmulPlanBuilder planBuilder;
    const std::vector<int64_t> dims = {2, 2, 2};
    const std::vector<int64_t> strides = {4, 2, 1};
    flatbuffers::FlatBufferBuilder builder;
    const Float32Value bakedZero(0.0f);
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   A_UID,
                                                   "a",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   false,
                                                   TensorValue::Float32Value,
                                                   builder.CreateStruct(bakedZero).Union()));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, B_UID, "b", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, C_UID, "c", DataType::FLOAT, &strides, &dims));
    const auto matmulAttrs = CreateMatmulAttributes(builder, A_UID, B_UID, C_UID);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        builder, "matmul", DataType::FLOAT, NodeAttributes::MatmulAttributes, matmulAttrs.Union()));
    builder.Finish(CreateGraphDirect(
        builder, "matmul", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes));
    const GraphWrapper wrap(builder.GetBufferPointer(), builder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForBatchProductOverflow)
{
    const GpuMatmulPlanBuilder planBuilder;
    constexpr int64_t LARGE_BATCH = (std::numeric_limits<int64_t>::max() / 2) + 1;
    const std::vector<int64_t> aDims = {2, LARGE_BATCH, 2, 2};
    const std::vector<int64_t> bDims = {2, LARGE_BATCH, 2, 2};
    const std::vector<int64_t> cDims = {2, LARGE_BATCH, 2, 2};
    const std::vector<int64_t> dummyStrides = {1, 1, 1, 1};

    const auto graphBuilder = createMatmulGraph(A_UID,
                                                B_UID,
                                                C_UID,
                                                aDims,
                                                dummyStrides,
                                                bDims,
                                                dummyStrides,
                                                cDims,
                                                dummyStrides,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);
    const GraphWrapper wrap(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
}

TEST(TestGpuMatmulPlanBuilder, IsApplicableReturnsFalseForMatrixDimensionsExceedingTilePaddingLimit)
{
    const GpuMatmulPlanBuilder planBuilder;
    constexpr int64_t OVER_LIMIT = std::numeric_limits<int64_t>::max() - 30;
    const std::vector<int64_t> dummyStrides = {1, 1, 1};

    // M > INT64_MAX - 31
    {
        const auto graphBuilder = createMatmulGraph(A_UID,
                                                    B_UID,
                                                    C_UID,
                                                    {1, OVER_LIMIT, 2},
                                                    dummyStrides,
                                                    {1, 2, 2},
                                                    dummyStrides,
                                                    {1, OVER_LIMIT, 2},
                                                    dummyStrides,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT);
        const GraphWrapper wrap(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }

    // N > INT64_MAX - 31
    {
        const auto graphBuilder = createMatmulGraph(A_UID,
                                                    B_UID,
                                                    C_UID,
                                                    {1, 2, 2},
                                                    dummyStrides,
                                                    {1, 2, OVER_LIMIT},
                                                    dummyStrides,
                                                    {1, 2, OVER_LIMIT},
                                                    dummyStrides,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT,
                                                    DataType::FLOAT);
        const GraphWrapper wrap(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(planBuilder.isApplicable(wrap.getNode(0), wrap.getTensorMap()));
    }
}

// ====================================================
// Templated helper for plan execution vs CPU reference
// ====================================================

namespace
{

template <typename AType, typename BType, typename CType, typename ComputeType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& aDims,
                            const std::vector<int64_t>& bDims,
                            const std::vector<int64_t>& cDims,
                            const std::vector<int64_t>& aStrides,
                            const std::vector<int64_t>& bStrides,
                            const std::vector<int64_t>& cStrides,
                            float tolerance)
{
    constexpr int64_t PLAN_A_UID = 1;
    constexpr int64_t PLAN_B_UID = 2;
    constexpr int64_t PLAN_C_UID = 3;

    const auto aDataType = nativeTypeToDataType<AType>();
    const auto bDataType = nativeTypeToDataType<BType>();
    const auto cDataType = nativeTypeToDataType<CType>();
    const auto computeDataType = nativeTypeToDataType<ComputeType>();

    const auto graphBuilder = createMatmulGraph(PLAN_A_UID,
                                                PLAN_B_UID,
                                                PLAN_C_UID,
                                                aDims,
                                                aStrides,
                                                bDims,
                                                bStrides,
                                                cDims,
                                                cStrides,
                                                aDataType,
                                                bDataType,
                                                cDataType,
                                                computeDataType);
    const GraphWrapper graphWrapper(graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    const auto* nodeAttributes = graphWrapper.getNode(0).attributes_as_MatmulAttributes();
    const auto& tensorMap = graphWrapper.getTensorMap();

    GpuMatmulParams params(*tensorMap.at(nodeAttributes->a_tensor_uid()),
                           *tensorMap.at(nodeAttributes->b_tensor_uid()),
                           *tensorMap.at(nodeAttributes->c_tensor_uid()),
                           computeDataType);
    GpuMatmulPlan gpuPlan(std::move(params));

    Tensor<AType> aTensor(aDims, aStrides);
    Tensor<BType> bTensor(bDims, bStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(aTensor, static_cast<AType>(-1.0), static_cast<AType>(1.0), SEED);
    fillWithRandomValues(bTensor, static_cast<BType>(-1.0), static_cast<BType>(1.0), SEED + 1);

    Tensor<CType> gpuC(cDims, cStrides);
    Tensor<CType> cpuC(cDims, cStrides);

    std::unordered_map<int64_t, void*> gpuVariantPack;
    gpuVariantPack[PLAN_A_UID] = aTensor.rawDeviceData();
    gpuVariantPack[PLAN_B_UID] = bTensor.rawDeviceData();
    gpuVariantPack[PLAN_C_UID] = gpuC.rawDeviceData();

    gpuPlan.execute(gpuVariantPack);
    gpuC.markDeviceModified();

    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[PLAN_A_UID] = aTensor.rawHostData();
    cpuVariantPack[PLAN_B_UID] = bTensor.rawHostData();
    cpuVariantPack[PLAN_C_UID] = cpuC.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);
    cpuC.markHostModified();

    // Despite a comment claiming otherwise, `const T* hostData() const` cannot automatically migrate memory from the device to the host and requires a call to the non-const `T* hostData()`. Unfortunately, `iterateAlongDimensions` only provides const indices, so we need to manually call the non-const hostData to migrate the data from device to host and make it available for comparison via the const hostData
    gpuC.memory().hostData();

    iterateAlongDimensions(gpuC.dims(), [&](const std::vector<int64_t>& indices) {
        EXPECT_NEAR(static_cast<float>(gpuC.getHostValue(indices)),
                    static_cast<float>(cpuC.getHostValue(indices)),
                    tolerance)
            << "Mismatch in C at indices " << vecToString(indices);
    });
}

// ====================
// Plan execution tests
// ====================

// The plan is run directly on a few layouts (packed, broadcast batch, unpacked strides) with the
// two storage widths that differ most. The other type combinations, and compute types, are
// graded executor-to-executor in TestGpuMatmulDataTypeParity.

TEST(TestGpuMatmulPlanPureDeviceFp32, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({2, 4, 8, 6},
                                                       {2, 4, 6, 9},
                                                       {2, 4, 8, 9},
                                                       generateStrides({2, 4, 8, 6}),
                                                       generateStrides({2, 4, 6, 9}),
                                                       generateStrides({2, 4, 8, 9}),
                                                       matmul::getTolerance<float>());
}

TEST(TestGpuMatmulPlanPureDeviceFp16, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<half, half, half, float>({2, 4, 8, 6},
                                                    {2, 4, 6, 9},
                                                    {2, 4, 8, 9},
                                                    generateStrides({2, 4, 8, 6}),
                                                    generateStrides({2, 4, 6, 9}),
                                                    generateStrides({2, 4, 8, 9}),
                                                    matmul::getTolerance<half>());
}

TEST(TestGpuMatmulPlanPureDeviceFp32, ExecutePlanBroadcast)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({3, 4, 8, 6},
                                                       {9, 2, 6, 9},
                                                       {9, 4, 8, 9},
                                                       generateStrides({3, 4, 8, 6}),
                                                       generateStrides({9, 2, 6, 9}),
                                                       generateStrides({9, 4, 8, 9}),
                                                       matmul::getTolerance<float>());
}

TEST(TestGpuMatmulPlanPureDeviceFp16, ExecutePlanBroadcast)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<half, half, half, float>({3, 4, 8, 6},
                                                    {9, 2, 6, 9},
                                                    {9, 4, 8, 9},
                                                    generateStrides({3, 4, 8, 6}),
                                                    generateStrides({9, 2, 6, 9}),
                                                    generateStrides({9, 4, 8, 9}),
                                                    matmul::getTolerance<half>());
}

TEST(TestGpuMatmulPlanPureDeviceFp32, ExecutePlanUnpacked)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({3, 4, 8, 6},
                                                       {9, 2, 6, 9},
                                                       {9, 4, 8, 9},
                                                       {10, 1, 100, 1000},
                                                       {1, 9, 18, 256},
                                                       {750, 150, 1, 15},
                                                       matmul::getTolerance<float>());
}

TEST(TestGpuMatmulPlanPureDeviceFp16, ExecutePlanUnpacked)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<half, half, half, float>({3, 4, 8, 6},
                                                    {9, 2, 6, 9},
                                                    {9, 4, 8, 9},
                                                    {10, 1, 100, 1000},
                                                    {1, 9, 18, 256},
                                                    {750, 150, 1, 15},
                                                    matmul::getTolerance<half>());
}

TEST(TestGpuMatmulPlanPureDeviceFp32, ExecutePlanRankSix)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> aDims = {2, 3, 1, 2, 4, 5};
    const std::vector<int64_t> bDims = {2, 1, 3, 2, 5, 3};
    const std::vector<int64_t> cDims = {2, 3, 3, 2, 4, 3};

    runPlanExecuteVsCpuRef<float, float, float, float>(aDims,
                                                       bDims,
                                                       cDims,
                                                       generateStrides(aDims),
                                                       generateStrides(bDims),
                                                       generateStrides(cDims),
                                                       matmul::getTolerance<float>());
}

} // namespace
