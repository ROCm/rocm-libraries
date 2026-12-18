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

#include "ConvolutionWrwGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/detail/GpuConvolutionWrwPlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

namespace
{

constexpr int64_t X_UID = 10;
constexpr int64_t DY_UID = 11;
constexpr int64_t DW_UID = 12;

inline flatbuffers::FlatBufferBuilder
    createCustomConvWrwGraph(hipdnn_flatbuffers_sdk::data_objects::DataType inputDataType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
                             hipdnn_flatbuffers_sdk::data_objects::DataType outputDataType
                             = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
{
    const std::vector<int64_t> xDims = {4, 4, 4, 4};
    const std::vector<int64_t> xStrides = {64, 16, 4, 1};
    const std::vector<int64_t> dwDims = {4, 4, 1, 1};
    const std::vector<int64_t> dwStrides = {4, 1, 1, 1};
    const std::vector<int64_t> dyDims = {4, 4, 4, 4};
    const std::vector<int64_t> dyStrides = {64, 16, 4, 1};

    return createConvWrwGraph(X_UID,
                              DY_UID,
                              DW_UID,
                              xDims,
                              dyDims,
                              dwDims,
                              xStrides,
                              dyStrides,
                              dwStrides,
                              {0, 0},
                              {1, 1},
                              {1, 1},
                              inputDataType,
                              outputDataType);
}

// Runs the GPU plan and the CPU reference executor on one graph from the same random operands
// and compares dw element-wise. The node's compute type is FLOAT.
template <typename XType, typename DyType, typename DwType>
void runWrwPlanExecuteVsCpuRef(const std::vector<int64_t>& xDims,
                               const std::vector<int64_t>& dyDims,
                               const std::vector<int64_t>& dwDims,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& dilation,
                               const std::vector<int64_t>& postPaddingOverride = {},
                               ConvMode convMode = ConvMode::CROSS_CORRELATION,
                               DataType computeEnum = DataType::FLOAT)
{
    constexpr int64_t PLAN_X_UID = 1;
    constexpr int64_t PLAN_DY_UID = 2;
    constexpr int64_t PLAN_DW_UID = 3;

    const auto xStrides = generateStrides(xDims);
    const auto dyStrides = generateStrides(dyDims);
    const auto dwStrides = generateStrides(dwDims);

    // An empty override means symmetric padding.
    const auto& postPadding = postPaddingOverride.empty() ? padding : postPaddingOverride;

    // NOLINTBEGIN(misc-const-correctness) mutated when non-default convMode/computeEnum requested
    auto graphBuilder
        = createConvWrwGraphWithPadding(PLAN_X_UID,
                                        PLAN_DY_UID,
                                        PLAN_DW_UID,
                                        xDims,
                                        dyDims,
                                        dwDims,
                                        xStrides,
                                        dyStrides,
                                        dwStrides,
                                        padding,
                                        postPadding,
                                        stride,
                                        dilation,
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<XType>(),
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<DwType>());
    // NOLINTEND(misc-const-correctness)

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    if(convMode != ConvMode::CROSS_CORRELATION)
    {
        auto* attrs = const_cast<ConvolutionWrwAttributes*>(
            graphWrap.getNode(0).attributes_as_ConvolutionWrwAttributes());
        ASSERT_NE(attrs, nullptr);
        ASSERT_TRUE(attrs->mutate_conv_mode(convMode));
    }
    if(computeEnum != DataType::FLOAT)
    {
        ASSERT_TRUE(const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(computeEnum));
    }

    const auto* nodeAttributes = graphWrap.getNode(0).attributes_as_ConvolutionWrwAttributes();
    const auto& tensorMap = graphWrap.getTensorMap();

    GpuConvolutionWrwPlanParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                       *tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                       *tensorMap.at(nodeAttributes->dw_tensor_uid()),
                                       padding,
                                       postPadding,
                                       stride,
                                       dilation,
                                       convMode,
                                       computeEnum);

    GpuConvolutionWrwPlan patient(std::move(params));

    const auto xCount = static_cast<size_t>(
        std::accumulate(xDims.begin(), xDims.end(), int64_t{1}, std::multiplies<>()));
    const auto dyCount = static_cast<size_t>(
        std::accumulate(dyDims.begin(), dyDims.end(), int64_t{1}, std::multiplies<>()));
    const auto dwCount = static_cast<size_t>(
        std::accumulate(dwDims.begin(), dwDims.end(), int64_t{1}, std::multiplies<>()));

    // Prepare CPU tensors and fill with random data
    hipdnn_data_sdk::utilities::Tensor<XType> cpuX(xDims, xStrides);
    hipdnn_data_sdk::utilities::Tensor<DyType> cpuDy(dyDims, dyStrides);
    hipdnn_data_sdk::utilities::Tensor<DwType> cpuDw(dwDims, dwStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(cpuX, static_cast<XType>(-1), static_cast<XType>(1), SEED);
    fillWithRandomValues(cpuDy, static_cast<DyType>(-1), static_cast<DyType>(1), SEED + 1);

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dX(xCount * sizeof(XType));
    const hipdnn_data_sdk::utilities::Workspace dDy(dyCount * sizeof(DyType));
    const hipdnn_data_sdk::utilities::Workspace dDw(dwCount * sizeof(DwType));

    ASSERT_EQ(
        hipMemcpy(dX.get(), cpuX.rawHostData(), xCount * sizeof(XType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(dDy.get(), cpuDy.rawHostData(), dyCount * sizeof(DyType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemset(dDw.get(), 0, dwCount * sizeof(DwType)), hipSuccess);

    // Execute GPU plan
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[PLAN_X_UID] = dX.get();
    variantPack[PLAN_DY_UID] = dDy.get();
    variantPack[PLAN_DW_UID] = dDw.get();

    patient.execute(variantPack);

    // Copy result back
    std::vector<DwType> gpuDwData(dwCount);
    ASSERT_EQ(
        hipMemcpy(gpuDwData.data(), dDw.get(), dwCount * sizeof(DwType), hipMemcpyDeviceToHost),
        hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[PLAN_X_UID] = cpuX.rawHostData();
    cpuVariantPack[PLAN_DY_UID] = cpuDy.rawHostData();
    cpuVariantPack[PLAN_DW_UID] = cpuDw.rawHostData();

    hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare GPU output against CPU reference
    const auto* cpuResult = static_cast<const DwType*>(cpuDw.rawHostData());
    for(size_t i = 0; i < dwCount; ++i)
    {
        if constexpr(std::is_integral_v<DwType>)
        {
            EXPECT_EQ(gpuDwData[i], cpuResult[i]) << "Mismatch at index " << i;
        }
        else
        {
            EXPECT_NEAR(static_cast<float>(gpuDwData[i]),
                        static_cast<float>(cpuResult[i]),
                        hipdnn_test_sdk::utilities::conv::getToleranceWrw<DwType>())
                << "Mismatch at index " << i;
        }
    }
}

} // namespace

TEST(TestGpuConvolutionWrwPlanBuilder, PlanConstruction)
{
    const auto graphBuilder = createCustomConvWrwGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionWrwPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<GpuConvolutionWrwPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicable)
{
    const auto graphBuilder = createCustomConvWrwGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionWrwPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // Operand types differing from each other are inside acceptsConvolutionWrw.
    const auto mixedGraph = createCustomConvWrwGraph(DataType::HALF, DataType::FLOAT);
    const auto mixedWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        mixedGraph.GetBufferPointer(), mixedGraph.GetSize());
    EXPECT_TRUE(patient.isApplicable(mixedWrap.getNode(0), mixedWrap.getTensorMap()));

    // Missing tensor should return false
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(DY_UID);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsNotApplicableForRaggedTensors)
{
    const auto graphBuilder = createCustomConvWrwGraph();

    const GpuConvolutionWrwPlanBuilder patient;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(patient.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(graphBuilder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(patient.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableFalseWhenOperandTypeOutsideRule)
{
    const GpuConvolutionWrwPlanBuilder patient;

    // Each operand is changed on its own, so every per-operand type check is isolated.
    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"x", X_UID}, {"dy", DY_UID}, {"dw", DW_UID}})
    {
        SCOPED_TRACE(name);
        // NOLINTBEGIN(misc-const-correctness) written through const_cast below
        auto graphBuilder = createCustomConvWrwGraph();
        auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        // NOLINTEND(misc-const-correctness)
        ASSERT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        auto* tensor = const_cast<TensorAttributes*>(graphWrap.getTensorMap().at(uid));
        ASSERT_TRUE(tensor->mutate_data_type(DataType::INT8));

        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableFalseWhenOperandIsRuntimePassByValue)
{
    const GpuConvolutionWrwPlanBuilder patient;

    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"x", X_UID}, {"dy", DY_UID}, {"dw", DW_UID}})
    {
        SCOPED_TRACE(name);
        const auto graphBuilder = createCustomConvWrwGraph();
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

TEST(TestGpuConvolutionWrwPlanBuilder, BuildNodePlanThrowsForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuConvolutionWrwPlanBuilder patient;

    EXPECT_THROW(patient.buildNodePlan(graphWrap, graphWrap.getNode(0)), std::runtime_error);
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableReturnsFalseForWrongAttributesType)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvFwdGraph();
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        builder.GetBufferPointer(), builder.GetSize());

    const GpuConvolutionWrwPlanBuilder patient;

    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableFalseWhenTensorMissing)
{
    const GpuConvolutionWrwPlanBuilder patient;

    for(const auto& [name, uid] :
        std::vector<std::pair<const char*, int64_t>>{{"x", X_UID}, {"dy", DY_UID}, {"dw", DW_UID}})
    {
        SCOPED_TRACE(name);
        const auto graphBuilder = createCustomConvWrwGraph();
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

        auto tensorMapCopy = graphWrap.getTensorMap();
        tensorMapCopy.erase(uid);

        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
    }
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableAcceptsConvolutionAndDeclinesUnsetMode)
{
    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto graphBuilder = createCustomConvWrwGraph();
    auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuConvolutionWrwPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto* attributes = const_cast<ConvolutionWrwAttributes*>(
        graphWrap.getNode(0).attributes_as_ConvolutionWrwAttributes());
    ASSERT_NE(attributes, nullptr);

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::CONVOLUTION));
    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::UNSET));
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableAcceptsQuantizedAndRank6AndDeclinesInvalidShapes)
{
    const GpuConvolutionWrwPlanBuilder patient;

    // Rank 6 accepted
    {
        const std::vector<int64_t> xDims = {1, 2, 3, 3, 3, 3};
        const std::vector<int64_t> dwDims = {2, 2, 2, 2, 2, 2};
        const std::vector<int64_t> dyDims = {1, 2, 2, 2, 2, 2};
        const auto graphBuilder = createConvWrwGraph(X_UID,
                                                     DY_UID,
                                                     DW_UID,
                                                     xDims,
                                                     dyDims,
                                                     dwDims,
                                                     generateStrides(xDims),
                                                     generateStrides(dyDims),
                                                     generateStrides(dwDims),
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
        auto graphBuilder = createCustomConvWrwGraph(DataType::INT8, DataType::INT32);
        auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        // NOLINTEND(misc-const-correctness)
        ASSERT_TRUE(
            const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(DataType::INT32));
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        ASSERT_TRUE(const_cast<TensorAttributes*>(graphWrap.getTensorMap().at(X_UID))
                        ->mutate_data_type(DataType::INT64));
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Bad group divisibility declined
    {
        const std::vector<int64_t> xDims = {1, 4, 4, 4};
        const std::vector<int64_t> dwDims = {3, 2, 3, 3};
        const std::vector<int64_t> dyDims = {1, 3, 2, 2};
        const auto graphBuilder = createConvWrwGraph(X_UID,
                                                     DY_UID,
                                                     DW_UID,
                                                     xDims,
                                                     dyDims,
                                                     dwDims,
                                                     generateStrides(xDims),
                                                     generateStrides(dyDims),
                                                     generateStrides(dwDims),
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestGpuConvolutionWrwPlanBuilder, IsApplicableDeclinesElementCountOverflow)
{
    constexpr int64_t POW2_30 = int64_t{1} << 30;
    const GpuConvolutionWrwPlanBuilder patient;

    // dy overflows int64_t (x and dw fit).
    {
        const std::vector<int64_t> xDims = {POW2_30, 1, POW2_30};
        const std::vector<int64_t> dwDims = {POW2_30, 1, 1};
        const std::vector<int64_t> dyDims = {POW2_30, POW2_30, POW2_30};
        const auto graphBuilder = createConvWrwGraph(X_UID,
                                                     DY_UID,
                                                     DW_UID,
                                                     xDims,
                                                     dyDims,
                                                     dwDims,
                                                     {POW2_30, POW2_30, 1},
                                                     {1, 1, 1},
                                                     {1, 1, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // x overflows int64_t (dw and dy fit).
    {
        const std::vector<int64_t> xDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> dwDims = {1, POW2_30, 1};
        const std::vector<int64_t> dyDims = {POW2_30, 1, 32};
        const auto graphBuilder = createConvWrwGraph(X_UID,
                                                     DY_UID,
                                                     DW_UID,
                                                     xDims,
                                                     dyDims,
                                                     dwDims,
                                                     {1, 1, 1},
                                                     {32, 32, 1},
                                                     {POW2_30, 1, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // dw overflows int64_t (x and dy fit).
    {
        const std::vector<int64_t> xDims = {1, POW2_30, 32};
        const std::vector<int64_t> dwDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> dyDims = {1, POW2_30, 1};
        const auto graphBuilder = createConvWrwGraph(X_UID,
                                                     DY_UID,
                                                     DW_UID,
                                                     xDims,
                                                     dyDims,
                                                     dwDims,
                                                     {POW2_30 * 32, 32, 1},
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
}

// ============================================================================
// FP32 plan execution tests. Other type combinations, and the node's compute type, are
// checked against the CPU executor in TestGpuConvolutionWrwDataTypeParity.cpp.
// ============================================================================

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>(
        {1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 3, 3}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanMultiChannel)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>(
        {1, 3, 8, 8}, {1, 6, 8, 8}, {6, 3, 3, 3}, {1, 1}, {1, 1}, {1, 1});
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanStride2)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>(
        {1, 1, 8, 8}, {1, 2, 3, 3}, {2, 1, 3, 3}, {0, 0}, {2, 2}, {1, 1});
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanDilation)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>(
        {1, 2, 6, 6}, {1, 3, 4, 4}, {3, 2, 3, 3}, {1, 1}, {1, 1}, {2, 2});
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanAsymmetricPadding)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>(
        {1, 2, 6, 6}, {1, 3, 6, 5}, {3, 2, 3, 3}, {2, 0}, {1, 1}, {1, 1}, {0, 1});
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanConvolutionMode)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>({1, 2, 5, 5},
                                                   {1, 4, 3, 4},
                                                   {4, 2, 3, 2},
                                                   {0, 0},
                                                   {1, 1},
                                                   {1, 1},
                                                   {},
                                                   ConvMode::CONVOLUTION,
                                                   DataType::FLOAT);
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanRank6)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<float, float, float>({1, 2, 3, 4, 3, 4},
                                                   {1, 4, 2, 3, 2, 3},
                                                   {4, 2, 2, 2, 2, 2},
                                                   {0, 0, 0, 0},
                                                   {1, 1, 1, 1},
                                                   {1, 1, 1, 1},
                                                   {},
                                                   ConvMode::CONVOLUTION,
                                                   DataType::FLOAT);
}

TEST(TestGpuConvolutionWrwPlanDevice, ExecutePlanQuantized)
{
    SKIP_IF_NO_DEVICES();

    runWrwPlanExecuteVsCpuRef<int8_t, int8_t, int32_t>({1, 2, 4, 4},
                                                       {1, 2, 2, 2},
                                                       {2, 2, 3, 3},
                                                       {0, 0},
                                                       {1, 1},
                                                       {1, 1},
                                                       {},
                                                       ConvMode::CONVOLUTION,
                                                       DataType::INT32);
}
