// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

#include "ConvolutionBwdGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuConvolutionBwdPlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

constexpr int64_t DY_UID = 10;
constexpr int64_t W_UID = 11;
constexpr int64_t DX_UID = 12;

inline flatbuffers::FlatBufferBuilder
    createCustomConvBwdGraph(hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                             hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    const std::vector<int64_t> dxDims = {4, 4, 4, 4};
    const std::vector<int64_t> dxStrides = {64, 16, 4, 1};
    const std::vector<int64_t> wDims = {4, 4, 1, 1};
    const std::vector<int64_t> wStrides = {4, 1, 1, 1};
    const std::vector<int64_t> dyDims = {4, 4, 4, 4};
    const std::vector<int64_t> dyStrides = {64, 16, 4, 1};

    return createConvBwdGraph(DY_UID,
                              W_UID,
                              DX_UID,
                              dyDims,
                              wDims,
                              dxDims,
                              dyStrides,
                              wStrides,
                              dxStrides,
                              {0, 0},
                              {1, 1},
                              {1, 1},
                              inputDataType,
                              outputDataType);
}

// Runs the GPU plan and the CPU reference executor on one graph from the same random operands
// and compares dx element-wise. The node's compute type is FLOAT.
template <typename DyType, typename WType, typename DxType>
void runBwdPlanExecuteVsCpuRef(const std::vector<int64_t>& dyDims,
                               const std::vector<int64_t>& wDims,
                               const std::vector<int64_t>& dxDims,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& dilation,
                               const std::vector<int64_t>& postPaddingOverride = {},
                               ConvMode convMode = ConvMode::CROSS_CORRELATION,
                               DataType computeEnum = DataType::FLOAT)
{
    constexpr int64_t PLAN_DY_UID = 1;
    constexpr int64_t PLAN_W_UID = 2;
    constexpr int64_t PLAN_DX_UID = 3;

    const auto dyStrides = generateStrides(dyDims);
    const auto wStrides = generateStrides(wDims);
    const auto dxStrides = generateStrides(dxDims);

    // An empty override means symmetric padding.
    const auto& postPadding = postPaddingOverride.empty() ? padding : postPaddingOverride;

    // NOLINTBEGIN(misc-const-correctness) mutated when non-default convMode/computeEnum requested
    auto graphBuilder
        = createConvBwdGraphWithPadding(PLAN_DY_UID,
                                        PLAN_W_UID,
                                        PLAN_DX_UID,
                                        dyDims,
                                        wDims,
                                        dxDims,
                                        dyStrides,
                                        wStrides,
                                        dxStrides,
                                        padding,
                                        postPadding,
                                        stride,
                                        dilation,
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<DyType>(),
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<DxType>());
    // NOLINTEND(misc-const-correctness)

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    if(convMode != ConvMode::CROSS_CORRELATION)
    {
        auto* attrs = const_cast<ConvolutionBwdAttributes*>(
            graphWrap.getNode(0).attributes_as_ConvolutionBwdAttributes());
        ASSERT_NE(attrs, nullptr);
        ASSERT_TRUE(attrs->mutate_conv_mode(convMode));
    }
    if(computeEnum != DataType::FLOAT)
    {
        ASSERT_TRUE(const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(computeEnum));
    }

    const auto* nodeAttributes = graphWrap.getNode(0).attributes_as_ConvolutionBwdAttributes();
    const auto& tensorMap = graphWrap.getTensorMap();

    GpuConvolutionBwdPlanParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                       *tensorMap.at(nodeAttributes->w_tensor_uid()),
                                       *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                       padding,
                                       postPadding,
                                       stride,
                                       dilation,
                                       convMode,
                                       computeEnum);

    GpuConvolutionBwdPlan patient(std::move(params));

    const auto dyCount = static_cast<size_t>(
        std::accumulate(dyDims.begin(), dyDims.end(), int64_t{1}, std::multiplies<>()));
    const auto wCount = static_cast<size_t>(
        std::accumulate(wDims.begin(), wDims.end(), int64_t{1}, std::multiplies<>()));
    const auto dxCount = static_cast<size_t>(
        std::accumulate(dxDims.begin(), dxDims.end(), int64_t{1}, std::multiplies<>()));

    // Prepare CPU tensors and fill with random data
    hipdnn_data_sdk::utilities::Tensor<DyType> cpuDy(dyDims, dyStrides);
    hipdnn_data_sdk::utilities::Tensor<WType> cpuW(wDims, wStrides);
    hipdnn_data_sdk::utilities::Tensor<DxType> cpuDx(dxDims, dxStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(cpuDy, static_cast<DyType>(-1), static_cast<DyType>(1), SEED);
    fillWithRandomValues(cpuW, static_cast<WType>(-1), static_cast<WType>(1), SEED + 1);

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dDy(dyCount * sizeof(DyType));
    const hipdnn_data_sdk::utilities::Workspace dW(wCount * sizeof(WType));
    const hipdnn_data_sdk::utilities::Workspace dDx(dxCount * sizeof(DxType));

    ASSERT_EQ(
        hipMemcpy(dDy.get(), cpuDy.rawHostData(), dyCount * sizeof(DyType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(dW.get(), cpuW.rawHostData(), wCount * sizeof(WType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemset(dDx.get(), 0, dxCount * sizeof(DxType)), hipSuccess);

    // Execute GPU plan
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[PLAN_DY_UID] = dDy.get();
    variantPack[PLAN_W_UID] = dW.get();
    variantPack[PLAN_DX_UID] = dDx.get();

    patient.execute(variantPack);

    // Copy result back
    std::vector<DxType> gpuDxData(dxCount);
    ASSERT_EQ(
        hipMemcpy(gpuDxData.data(), dDx.get(), dxCount * sizeof(DxType), hipMemcpyDeviceToHost),
        hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[PLAN_DY_UID] = cpuDy.rawHostData();
    cpuVariantPack[PLAN_W_UID] = cpuW.rawHostData();
    cpuVariantPack[PLAN_DX_UID] = cpuDx.rawHostData();

    hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare GPU output against CPU reference
    const auto* cpuResult = static_cast<const DxType*>(cpuDx.rawHostData());
    for(size_t i = 0; i < dxCount; ++i)
    {
        if constexpr(std::is_integral_v<DxType>)
        {
            EXPECT_EQ(gpuDxData[i], cpuResult[i]) << "Mismatch at index " << i;
        }
        else
        {
            EXPECT_NEAR(static_cast<float>(gpuDxData[i]),
                        static_cast<float>(cpuResult[i]),
                        hipdnn_test_sdk::utilities::conv::getToleranceBwd<DxType>())
                << "Mismatch at index " << i;
        }
    }
}

} // namespace

TEST(TestGpuConvolutionBwdPlanBuilder, PlanConstruction)
{
    const auto graphBuilder = createCustomConvBwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionBwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<GpuConvolutionBwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicable)
{
    const auto graphBuilder = createCustomConvBwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionBwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Operand types differing from each other are inside acceptsConvolutionBwd.
    const auto mixedGraph = createCustomConvBwdGraph(DataType::HALF, DataType::FLOAT);
    const auto mixedWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        mixedGraph.GetBufferPointer(), mixedGraph.GetSize());
    EXPECT_TRUE(patient.isApplicable(mixedWrap.getNode(0), mixedWrap.getTensorMap()));

    // Missing tensor should return false
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(W_UID);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto graphBuilder = createCustomConvBwdGraph();

    const GpuConvolutionBwdPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(graphBuilder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableFalseWhenOperandTypeOutsideRule)
{
    const GpuConvolutionBwdPlanBuilder patient;

    // Each operand is changed on its own, so every per-operand type check is isolated.
    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"dy", DY_UID}, {"w", W_UID}, {"dx", DX_UID}})
    {
        SCOPED_TRACE(name);
        // NOLINTBEGIN(misc-const-correctness) written through const_cast below
        auto graphBuilder = createCustomConvBwdGraph();
        auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        // NOLINTEND(misc-const-correctness)
        ASSERT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        auto* tensor = const_cast<TensorAttributes*>(graphWrap.getTensorMap().at(uid));
        ASSERT_TRUE(tensor->mutate_data_type(DataType::INT8));

        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableFalseWhenOperandIsRuntimePassByValue)
{
    const GpuConvolutionBwdPlanBuilder patient;

    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"dy", DY_UID}, {"w", W_UID}, {"dx", DX_UID}})
    {
        SCOPED_TRACE(name);
        const auto graphBuilder = createCustomConvBwdGraph();
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        ASSERT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        // The flag is not stored when false, so it cannot be mutated in place; swap in a
        // tensor that is marked pass-by-value instead.
        flatbuffers::FlatBufferBuilder tensorBuilder;
        const std::vector<int64_t> dims = {1};
        tensorBuilder.Finish(CreateTensorAttributesDirect(tensorBuilder,
                                                          uid,
                                                          "pbv",
                                                          DataType::FLOAT,
                                                          &dims,
                                                          &dims,
                                                          /*virtual_=*/false,
                                                          TensorValue::NONE,
                                                          /*value=*/0,
                                                          /*is_runtime_pass_by_value=*/true));
        auto tensorMap = graphWrap.getTensorMap();
        tensorMap[uid] = flatbuffers::GetRoot<TensorAttributes>(tensorBuilder.GetBufferPointer());

        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMap));
    }
}

TEST(TestGpuConvolutionBwdPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuConvolutionBwdPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)), std::runtime_error);
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuConvolutionBwdPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableFalseWhenTensorMissing)
{
    const GpuConvolutionBwdPlanBuilder patient;

    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"dy", DY_UID}, {"w", W_UID}, {"dx", DX_UID}})
    {
        SCOPED_TRACE(name);
        const auto graphBuilder = createCustomConvBwdGraph();
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

        auto tensorMapCopy = graphWrap.getTensorMap();
        tensorMapCopy.erase(uid);

        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
    }
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableAcceptsConvolutionAndDeclinesUnsetMode)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto graphBuilder = createCustomConvBwdGraph();
    auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuConvolutionBwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto* attributes = const_cast<ConvolutionBwdAttributes*>(
        graphWrap.getNode(0).attributes_as_ConvolutionBwdAttributes());
    ASSERT_NE(attributes, nullptr);

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::CONVOLUTION));
    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::UNSET));
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableAcceptsQuantizedAndRank6AndDeclinesInvalidShapes)
{
    const GpuConvolutionBwdPlanBuilder patient;

    // Rank 6 accepted
    {
        const std::vector<int64_t> dxDims = {1, 2, 3, 3, 3, 3};
        const std::vector<int64_t> wDims = {2, 2, 2, 2, 2, 2};
        const std::vector<int64_t> dyDims = {1, 2, 2, 2, 2, 2};
        const auto graphBuilder = createConvBwdGraph(DY_UID,
                                                     W_UID,
                                                     DX_UID,
                                                     dyDims,
                                                     wDims,
                                                     dxDims,
                                                     generateStrides(dyDims),
                                                     generateStrides(wDims),
                                                     generateStrides(dxDims),
                                                     {0, 0, 0, 0},
                                                     {1, 1, 1, 1},
                                                     {1, 1, 1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Quantized INT8 + INT32 accepted; INT64 declined
    {
        // NOLINTBEGIN(misc-const-correctness) written through const_cast below
        auto graphBuilder = createCustomConvBwdGraph(DataType::INT8, DataType::INT32);
        auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        // NOLINTEND(misc-const-correctness)
        ASSERT_TRUE(
            const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(DataType::INT32));
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        ASSERT_TRUE(const_cast<TensorAttributes*>(graphWrap.getTensorMap().at(DY_UID))
                        ->mutate_data_type(DataType::INT64));
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Bad group divisibility declined (dx[1]=4, w[1]=2 -> nGroups=2, w[0]=3)
    {
        const std::vector<int64_t> dxDims = {1, 4, 4, 4};
        const std::vector<int64_t> wDims = {3, 2, 3, 3};
        const std::vector<int64_t> dyDims = {1, 3, 2, 2};
        const auto graphBuilder = createConvBwdGraph(DY_UID,
                                                     W_UID,
                                                     DX_UID,
                                                     dyDims,
                                                     wDims,
                                                     dxDims,
                                                     generateStrides(dyDims),
                                                     generateStrides(wDims),
                                                     generateStrides(dxDims),
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestGpuConvolutionBwdPlanBuilder, IsApplicableDeclinesElementCountOverflow)
{
    constexpr int64_t POW2_30 = int64_t{1} << 30;
    const GpuConvolutionBwdPlanBuilder patient;

    // dy overflows int64_t (dx and w fit).
    {
        const std::vector<int64_t> dxDims = {POW2_30, 1, POW2_30};
        const std::vector<int64_t> wDims = {POW2_30, 1, 1};
        const std::vector<int64_t> dyDims = {POW2_30, POW2_30, POW2_30};
        const auto graphBuilder = createConvBwdGraph(DY_UID,
                                                     W_UID,
                                                     DX_UID,
                                                     dyDims,
                                                     wDims,
                                                     dxDims,
                                                     {1, 1, 1},
                                                     {1, 1, 1},
                                                     {POW2_30, POW2_30, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // dx overflows int64_t (w and dy fit).
    {
        const std::vector<int64_t> dxDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> wDims = {1, POW2_30, 1};
        const std::vector<int64_t> dyDims = {POW2_30, 1, 32};
        const auto graphBuilder = createConvBwdGraph(DY_UID,
                                                     W_UID,
                                                     DX_UID,
                                                     dyDims,
                                                     wDims,
                                                     dxDims,
                                                     {32, 32, 1},
                                                     {POW2_30, 1, 1},
                                                     {1, 1, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // w overflows int64_t (dx and dy fit).
    {
        const std::vector<int64_t> dxDims = {1, POW2_30, 32};
        const std::vector<int64_t> wDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> dyDims = {1, POW2_30, 1};
        const auto graphBuilder = createConvBwdGraph(DY_UID,
                                                     W_UID,
                                                     DX_UID,
                                                     dyDims,
                                                     wDims,
                                                     dxDims,
                                                     {POW2_30, 1, 1},
                                                     {1, 1, 1},
                                                     {POW2_30 * 32, 32, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

// ============================================================================
// FP32 plan execution tests. Other type combinations, and the node's compute type, are
// checked against the CPU executor in TestGpuConvolutionBwdDataTypeParity.cpp.
// ============================================================================

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>(
        {1, 1, 2, 2}, {1, 1, 3, 3}, {1, 1, 4, 4}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanMultiChannel)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>(
        {1, 6, 8, 8}, {6, 3, 3, 3}, {1, 3, 8, 8}, {1, 1}, {1, 1}, {1, 1});
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanStride2)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>(
        {1, 2, 3, 3}, {2, 1, 3, 3}, {1, 1, 8, 8}, {0, 0}, {2, 2}, {1, 1});
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanDilation)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>(
        {1, 3, 4, 4}, {3, 2, 3, 3}, {1, 2, 6, 6}, {1, 1}, {1, 1}, {2, 2});
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanAsymmetricPadding)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>(
        {1, 3, 6, 5}, {3, 2, 3, 3}, {1, 2, 6, 6}, {2, 0}, {1, 1}, {1, 1}, {0, 1});
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanConvolutionMode)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>({1, 4, 3, 4},
                                                   {4, 2, 3, 2},
                                                   {1, 2, 5, 5},
                                                   {0, 0},
                                                   {1, 1},
                                                   {1, 1},
                                                   {},
                                                   ConvMode::CONVOLUTION,
                                                   DataType::FLOAT);
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanRank6)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<float, float, float>({1, 4, 2, 3, 2, 3},
                                                   {4, 2, 2, 2, 2, 2},
                                                   {1, 2, 3, 4, 3, 4},
                                                   {0, 0, 0, 0},
                                                   {1, 1, 1, 1},
                                                   {1, 1, 1, 1},
                                                   {},
                                                   ConvMode::CONVOLUTION,
                                                   DataType::FLOAT);
}

TEST(TestGpuConvolutionBwdPlanDevice, ExecutePlanQuantized)
{
    SKIP_IF_NO_DEVICES();

    runBwdPlanExecuteVsCpuRef<int8_t, int8_t, int32_t>({1, 2, 2, 2},
                                                       {2, 2, 3, 3},
                                                       {1, 2, 4, 4},
                                                       {0, 0},
                                                       {1, 1},
                                                       {1, 1},
                                                       {},
                                                       ConvMode::CONVOLUTION,
                                                       DataType::INT32);
}
