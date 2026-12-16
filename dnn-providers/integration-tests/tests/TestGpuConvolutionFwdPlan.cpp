// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "ConvolutionFwdGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/gpu-graph-executor/detail/GpuConvolutionFwdPlan.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_data_sdk::types;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_integration_tests::gpu_graph_executor::detail;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;

TEST(TestGpuConvolutionFwdPlanBuilder, PlanConstruction)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    const auto graphBuilder = createConvFwdGraph(X_UID,
                                                 W_UID,
                                                 Y_UID,
                                                 xDims,
                                                 wDims,
                                                 yDims,
                                                 generateStrides(xDims),
                                                 generateStrides(wDims),
                                                 generateStrides(yDims),
                                                 {0, 0},
                                                 {1, 1},
                                                 {1, 1},
                                                 DataType::FLOAT);

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionFwdPlanBuilder patient;

    const auto builtPlan = patient.buildNodePlan(graphWrap, graphWrap.getNode(0));

    const bool result = dynamic_cast<GpuConvolutionFwdPlan*>(builtPlan.get()) != nullptr;
    EXPECT_TRUE(result);
}

TEST(TestGpuConvolutionFwdPlanBuilder, IsApplicable)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    const auto graphBuilder = createConvFwdGraph(X_UID,
                                                 W_UID,
                                                 Y_UID,
                                                 xDims,
                                                 wDims,
                                                 yDims,
                                                 generateStrides(xDims),
                                                 generateStrides(wDims),
                                                 generateStrides(yDims),
                                                 {0, 0},
                                                 {1, 1},
                                                 {1, 1},
                                                 DataType::FLOAT);

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionFwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    // A FLOAT input written as INT8 is outside acceptsConvolutionFwd.
    const auto int8OutputGraph = createConvFwdGraph(X_UID,
                                                    W_UID,
                                                    Y_UID,
                                                    xDims,
                                                    wDims,
                                                    yDims,
                                                    generateStrides(xDims),
                                                    generateStrides(wDims),
                                                    generateStrides(yDims),
                                                    {0, 0},
                                                    {1, 1},
                                                    {1, 1},
                                                    DataType::FLOAT,
                                                    DataType::INT8);
    const auto int8OutputWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        int8OutputGraph.GetBufferPointer(), int8OutputGraph.GetSize());
    EXPECT_FALSE(patient.isApplicable(int8OutputWrap.getNode(0), int8OutputWrap.getTensorMap()));

    // Missing tensor should return false
    auto tensorMapCopy = graphWrap.getTensorMap();
    tensorMapCopy.erase(W_UID);
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMapCopy));
}

// No GPU plan builder reads ragged offsets, so each rejects ragged tensors, not only SDPA.
TEST(TestGpuConvolutionFwdPlanBuilder, IsNotApplicableForRaggedTensors)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    const auto graphBuilder = createConvFwdGraph(X_UID,
                                                 W_UID,
                                                 Y_UID,
                                                 xDims,
                                                 wDims,
                                                 yDims,
                                                 generateStrides(xDims),
                                                 generateStrides(wDims),
                                                 generateStrides(yDims),
                                                 {0, 0},
                                                 {1, 1},
                                                 {1, 1},
                                                 DataType::FLOAT);

    const GpuConvolutionFwdPlanBuilder floatPlanBuilder;

    const auto denseWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    ASSERT_TRUE(floatPlanBuilder.isApplicable(denseWrap.getNode(0), denseWrap.getTensorMap()));

    auto ragged = markFirstTensorRagged(graphBuilder.GetBufferPointer());
    const auto raggedWrap
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(ragged.data(), ragged.size());
    EXPECT_FALSE(floatPlanBuilder.isApplicable(raggedWrap.getNode(0), raggedWrap.getTensorMap()));
}

// ============================================================================
// Templated helper for plan execution vs CPU reference
// ============================================================================

namespace
{

inline size_t elementCount(const std::vector<int64_t>& dims)
{
    size_t count = 1;
    for(const auto d : dims)
    {
        count *= static_cast<size_t>(d);
    }
    return count;
}

template <typename XType, typename WType, typename YType, typename ComputeType>
void runPlanExecuteVsCpuRef(const std::vector<int64_t>& xDims,
                            const std::vector<int64_t>& wDims,
                            const std::vector<int64_t>& yDims,
                            const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& stride,
                            const std::vector<int64_t>& dilation,
                            DataType xEnum,
                            DataType yEnum,
                            float tolerance,
                            ConvMode convMode = ConvMode::CROSS_CORRELATION,
                            DataType computeEnum = DataType::FLOAT,
                            float fillMin = -1.0f,
                            float fillMax = 1.0f)
{
    constexpr int64_t X_UID = 1;
    constexpr int64_t W_UID = 2;
    constexpr int64_t Y_UID = 3;

    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);

    // NOLINTBEGIN(misc-const-correctness) mutated when non-default convMode/computeEnum requested
    auto graphBuilder = createConvFwdGraph(X_UID,
                                           W_UID,
                                           Y_UID,
                                           xDims,
                                           wDims,
                                           yDims,
                                           xStrides,
                                           wStrides,
                                           yStrides,
                                           padding,
                                           stride,
                                           dilation,
                                           xEnum,
                                           yEnum);
    // NOLINTEND(misc-const-correctness)

    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    if(convMode != ConvMode::CROSS_CORRELATION)
    {
        auto* attrs = const_cast<ConvolutionFwdAttributes*>(
            graphWrap.getNode(0).attributes_as_ConvolutionFwdAttributes());
        ASSERT_NE(attrs, nullptr);
        ASSERT_TRUE(attrs->mutate_conv_mode(convMode));
    }
    if(computeEnum != DataType::FLOAT)
    {
        ASSERT_TRUE(const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(computeEnum));
    }

    const auto* nodeAttributes = graphWrap.getNode(0).attributes_as_ConvolutionFwdAttributes();
    const auto& tensorMap = graphWrap.getTensorMap();

    GpuConvolutionFwdParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->w_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                   padding,
                                   padding,
                                   stride,
                                   dilation,
                                   convMode,
                                   computeEnum);

    GpuConvolutionFwdPlan patient(std::move(params));

    const auto xCount = elementCount(xDims);
    const auto wCount = elementCount(wDims);
    const auto yCount = elementCount(yDims);

    // Prepare CPU tensors and fill with random data
    hipdnn_data_sdk::utilities::Tensor<XType> cpuX(xDims, xStrides);
    hipdnn_data_sdk::utilities::Tensor<WType> cpuW(wDims, wStrides);
    hipdnn_data_sdk::utilities::Tensor<YType> cpuY(yDims, yStrides);

    constexpr unsigned int SEED = 42;
    fillWithRandomValues(cpuX, static_cast<XType>(fillMin), static_cast<XType>(fillMax), SEED);
    fillWithRandomValues(cpuW, static_cast<WType>(fillMin), static_cast<WType>(fillMax), SEED + 1);

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dX(xCount * sizeof(XType));
    const hipdnn_data_sdk::utilities::Workspace dW(wCount * sizeof(WType));
    const hipdnn_data_sdk::utilities::Workspace dY(yCount * sizeof(YType));

    ASSERT_EQ(
        hipMemcpy(dX.get(), cpuX.rawHostData(), xCount * sizeof(XType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(dW.get(), cpuW.rawHostData(), wCount * sizeof(WType), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemset(dY.get(), 0, yCount * sizeof(YType)), hipSuccess);

    // Execute
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[X_UID] = dX.get();
    variantPack[W_UID] = dW.get();
    variantPack[Y_UID] = dY.get();

    patient.execute(variantPack);

    // Copy result back
    std::vector<YType> gpuYData(yCount);
    ASSERT_EQ(hipMemcpy(gpuYData.data(), dY.get(), yCount * sizeof(YType), hipMemcpyDeviceToHost),
              hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = cpuX.rawHostData();
    cpuVariantPack[W_UID] = cpuW.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();

    hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare
    const auto* cpuResult = static_cast<const YType*>(cpuY.rawHostData());
    for(size_t i = 0; i < yCount; ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuYData[i]), static_cast<float>(cpuResult[i]), tolerance)
            << "Mismatch at index " << i;
    }
}

} // anonymous namespace

// ============================================================================
// FP32 plan execution tests
// ============================================================================

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({1, 1, 4, 4},
                                                       {1, 1, 3, 3},
                                                       {1, 1, 2, 2},
                                                       {0, 0},
                                                       {1, 1},
                                                       {1, 1},
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       1e-5f);
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanMultiChannel)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 3, 8, 8}, // x: batch=1, channels=3, 8x8
        {6, 3, 3, 3}, // w: 6 output filters, 3 input channels, 3x3
        {1, 6, 8, 8}, // y: with pad=1 output is same spatial size
        {1, 1}, // padding
        {1, 1}, // stride
        {1, 1}, // dilation
        DataType::FLOAT,
        DataType::FLOAT,
        1e-5f);
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanStride2)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>(
        {1, 1, 8, 8}, // x
        {2, 1, 3, 3}, // w: 2 output filters
        {1, 2, 3, 3}, // y: stride-2 downsample => (8-3)/2+1 = 3
        {0, 0}, // padding
        {2, 2}, // stride
        {1, 1}, // dilation
        DataType::FLOAT,
        DataType::FLOAT,
        1e-5f);
}

// ============================================================================
// FP16 plan execution tests (Signatures #2 and #4)
// ============================================================================

TEST(TestGpuConvolutionFwdPlanDeviceFp16, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> wDims = {1, 1, 3, 3};
    const auto tolerance
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropTolerance<half, half, double>(
            -1.0, 1.0, -1.0, 1.0, wDims);

    // Signature #2: half/half/half/float
    runPlanExecuteVsCpuRef<half, half, half, float>({1, 1, 4, 4},
                                                    wDims,
                                                    {1, 1, 2, 2},
                                                    {0, 0},
                                                    {1, 1},
                                                    {1, 1},
                                                    DataType::HALF,
                                                    DataType::HALF,
                                                    tolerance);
}

TEST(TestGpuConvolutionFwdPlanDeviceFp16, ExecutePlanMixedOutput)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> wDims = {1, 1, 3, 3};
    const auto tolerance
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropTolerance<float, half, double>(
            -1.0, 1.0, -1.0, 1.0, wDims);

    // Signature #4: half/half/float/float (mixed output)
    runPlanExecuteVsCpuRef<half, half, float, float>({1, 1, 4, 4},
                                                     wDims,
                                                     {1, 1, 2, 2},
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::HALF,
                                                     DataType::FLOAT,
                                                     tolerance);
}

// ============================================================================
// BF16 plan execution tests (Signatures #3 and #5)
// ============================================================================

TEST(TestGpuConvolutionFwdPlanDeviceBfp16, ExecutePlan)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> wDims = {1, 1, 3, 3};
    const auto tolerance
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropTolerance<bfloat16, bfloat16, double>(
            -1.0, 1.0, -1.0, 1.0, wDims);

    // Signature #3: bfloat16/bfloat16/bfloat16/float
    runPlanExecuteVsCpuRef<bfloat16, bfloat16, bfloat16, float>({1, 1, 4, 4},
                                                                wDims,
                                                                {1, 1, 2, 2},
                                                                {0, 0},
                                                                {1, 1},
                                                                {1, 1},
                                                                DataType::BFLOAT16,
                                                                DataType::BFLOAT16,
                                                                tolerance);
}

TEST(TestGpuConvolutionFwdPlanDeviceBfp16, ExecutePlanMixedOutput)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> wDims = {1, 1, 3, 3};
    const auto tolerance
        = hipdnn_test_sdk::utilities::conv::calculateConvFpropTolerance<float, bfloat16, double>(
            -1.0, 1.0, -1.0, 1.0, wDims);

    // Signature #5: bfloat16/bfloat16/float/float (mixed output)
    runPlanExecuteVsCpuRef<bfloat16, bfloat16, float, float>({1, 1, 4, 4},
                                                             wDims,
                                                             {1, 1, 2, 2},
                                                             {0, 0},
                                                             {1, 1},
                                                             {1, 1},
                                                             DataType::BFLOAT16,
                                                             DataType::FLOAT,
                                                             tolerance);
}

// ============================================================================
// Rejection test: data types outside the shared rule
// ============================================================================

TEST(TestGpuConvolutionFwdPlanBuilder, IsNotApplicableForTypesOutsideRule)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 1, 2, 2};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};

    // INT8 tensors are outside acceptsConvolutionFwd, so the builder declines cleanly.
    const auto graphBuilder = createConvFwdGraph(X_UID,
                                                 W_UID,
                                                 Y_UID,
                                                 xDims,
                                                 wDims,
                                                 yDims,
                                                 generateStrides(xDims),
                                                 generateStrides(wDims),
                                                 generateStrides(yDims),
                                                 {0, 0},
                                                 {1, 1},
                                                 {1, 1},
                                                 DataType::INT8);
    const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());

    const GpuConvolutionFwdPlanBuilder patient;
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionFwdPlanBuilder, IsApplicableAcceptsConvolutionAndDeclinesUnsetMode)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 4, 4, 4};
    const std::vector<int64_t> wDims = {4, 2, 3, 3};
    const std::vector<int64_t> yDims = {1, 4, 2, 2};

    // NOLINTBEGIN(misc-const-correctness) written through const_cast below
    auto graphBuilder = createConvFwdGraph(X_UID,
                                           W_UID,
                                           Y_UID,
                                           xDims,
                                           wDims,
                                           yDims,
                                           generateStrides(xDims),
                                           generateStrides(wDims),
                                           generateStrides(yDims),
                                           {0, 0},
                                           {1, 1},
                                           {1, 1},
                                           DataType::FLOAT);

    auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
        graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
    // NOLINTEND(misc-const-correctness)

    const GpuConvolutionFwdPlanBuilder patient;

    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    auto* attributes = const_cast<ConvolutionFwdAttributes*>(
        graphWrap.getNode(0).attributes_as_ConvolutionFwdAttributes());
    ASSERT_NE(attributes, nullptr);

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::CONVOLUTION));
    EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

    ASSERT_TRUE(attributes->mutate_conv_mode(ConvMode::UNSET));
    EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
}

TEST(TestGpuConvolutionFwdPlanBuilder, IsApplicableAcceptsQuantizedAndRank6AndDeclinesInvalidShapes)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const std::vector<int64_t> xDims = {1, 4, 4, 4};
    const std::vector<int64_t> wDims = {4, 2, 3, 3};
    const std::vector<int64_t> yDims = {1, 4, 2, 2};

    // Quantized INT8 + INT32 compute accepted; INT64 declined
    {
        // NOLINTBEGIN(misc-const-correctness) written through const_cast below
        auto graphBuilder = createConvFwdGraph(X_UID,
                                               W_UID,
                                               Y_UID,
                                               xDims,
                                               wDims,
                                               yDims,
                                               generateStrides(xDims),
                                               generateStrides(wDims),
                                               generateStrides(yDims),
                                               {0, 0},
                                               {1, 1},
                                               {1, 1},
                                               DataType::INT8,
                                               DataType::INT32);
        auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        // NOLINTEND(misc-const-correctness)
        ASSERT_TRUE(
            const_cast<Node&>(graphWrap.getNode(0)).mutate_compute_data_type(DataType::INT32));

        const GpuConvolutionFwdPlanBuilder patient;
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));

        ASSERT_TRUE(const_cast<TensorAttributes*>(graphWrap.getTensorMap().at(X_UID))
                        ->mutate_data_type(DataType::INT64));
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Rank 6 (4D spatial) accepted
    {
        const std::vector<int64_t> x6 = {1, 2, 3, 3, 3, 3};
        const std::vector<int64_t> w6 = {2, 2, 2, 2, 2, 2};
        const std::vector<int64_t> y6 = {1, 2, 2, 2, 2, 2};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     x6,
                                                     w6,
                                                     y6,
                                                     generateStrides(x6),
                                                     generateStrides(w6),
                                                     generateStrides(y6),
                                                     {0, 0, 0, 0},
                                                     {1, 1, 1, 1},
                                                     {1, 1, 1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        const GpuConvolutionFwdPlanBuilder patient;
        EXPECT_TRUE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Bad group divisibility declined (cIn=4, w[1]=2 -> nGroups=2, w[0]=3)
    {
        const auto badW = std::vector<int64_t>{3, 2, 3, 3};
        const auto badY = std::vector<int64_t>{1, 3, 2, 2};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     xDims,
                                                     badW,
                                                     badY,
                                                     generateStrides(xDims),
                                                     generateStrides(badW),
                                                     generateStrides(badY),
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        const GpuConvolutionFwdPlanBuilder patient;
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Zero dimension declined
    {
        const std::vector<int64_t> zeroX = {1, 4, 0, 4};
        const std::vector<int64_t> zeroY = {1, 4, 0, 2};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     zeroX,
                                                     wDims,
                                                     zeroY,
                                                     generateStrides(zeroX),
                                                     generateStrides(wDims),
                                                     generateStrides(zeroY),
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        const GpuConvolutionFwdPlanBuilder patient;
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // Baked PBV operand declined
    {
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     xDims,
                                                     wDims,
                                                     yDims,
                                                     generateStrides(xDims),
                                                     generateStrides(wDims),
                                                     generateStrides(yDims),
                                                     {0, 0},
                                                     {1, 1},
                                                     {1, 1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        flatbuffers::FlatBufferBuilder bakedBuilder;
        const std::vector<int64_t> strides = generateStrides(xDims);
        bakedBuilder.Finish(CreateTensorAttributesDirect(bakedBuilder,
                                                         X_UID,
                                                         "baked",
                                                         DataType::FLOAT,
                                                         &strides,
                                                         &xDims,
                                                         false,
                                                         TensorValue::Float32Value,
                                                         0));
        auto tensorMap = graphWrap.getTensorMap();
        tensorMap[X_UID] = flatbuffers::GetRoot<TensorAttributes>(bakedBuilder.GetBufferPointer());
        const GpuConvolutionFwdPlanBuilder patient;
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), tensorMap));
    }
}

TEST(TestGpuConvolutionFwdPlanBuilder, IsApplicableDeclinesElementCountOverflow)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;
    constexpr int64_t POW2_30 = int64_t{1} << 30;
    const GpuConvolutionFwdPlanBuilder patient;

    // y overflows int64_t (x and w fit, each dim < INT32_MAX).
    {
        const std::vector<int64_t> xDims = {POW2_30, 1, POW2_30};
        const std::vector<int64_t> wDims = {POW2_30, 1, 1};
        const std::vector<int64_t> yDims = {POW2_30, POW2_30, POW2_30};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     xDims,
                                                     wDims,
                                                     yDims,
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

    // x overflows int64_t (w and y fit).
    {
        const std::vector<int64_t> xDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> wDims = {1, POW2_30, 1};
        const std::vector<int64_t> yDims = {POW2_30, 1, 32};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     xDims,
                                                     wDims,
                                                     yDims,
                                                     {1, 1, 1},
                                                     {POW2_30, 1, 1},
                                                     {32, 32, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }

    // w overflows int64_t (x and y fit).
    {
        const std::vector<int64_t> xDims = {1, POW2_30, 32};
        const std::vector<int64_t> wDims = {POW2_30, POW2_30, 32};
        const std::vector<int64_t> yDims = {1, POW2_30, 1};
        const auto graphBuilder = createConvFwdGraph(X_UID,
                                                     W_UID,
                                                     Y_UID,
                                                     xDims,
                                                     wDims,
                                                     yDims,
                                                     {POW2_30 * 32, 32, 1},
                                                     {1, 1, 1},
                                                     {POW2_30, 1, 1},
                                                     {0},
                                                     {1},
                                                     {1},
                                                     DataType::FLOAT);
        const auto graphWrap = hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper(
            graphBuilder.GetBufferPointer(), graphBuilder.GetSize());
        EXPECT_FALSE(patient.isApplicable(graphWrap.getNode(0), graphWrap.getTensorMap()));
    }
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanConvolutionMode)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({1, 2, 5, 5},
                                                       {4, 2, 3, 2},
                                                       {1, 4, 3, 4},
                                                       {0, 0},
                                                       {1, 1},
                                                       {1, 1},
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       1e-5f,
                                                       ConvMode::CONVOLUTION,
                                                       DataType::FLOAT);
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanRank6)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<float, float, float, float>({1, 2, 3, 4, 3, 4},
                                                       {4, 2, 2, 2, 2, 2},
                                                       {1, 4, 2, 3, 2, 3},
                                                       {0, 0, 0, 0},
                                                       {1, 1, 1, 1},
                                                       {1, 1, 1, 1},
                                                       DataType::FLOAT,
                                                       DataType::FLOAT,
                                                       1e-4f,
                                                       ConvMode::CONVOLUTION,
                                                       DataType::FLOAT);
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanQuantized)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<int8_t, int8_t, int32_t, int32_t>({1, 2, 4, 4},
                                                             {2, 2, 3, 3},
                                                             {1, 2, 2, 2},
                                                             {0, 0},
                                                             {1, 1},
                                                             {1, 1},
                                                             DataType::INT8,
                                                             DataType::INT32,
                                                             0.0f,
                                                             ConvMode::CONVOLUTION,
                                                             DataType::INT32);
}

TEST(TestGpuConvolutionFwdPlanDevice, ExecutePlanQuantizedNarrowOutput)
{
    SKIP_IF_NO_DEVICES();

    runPlanExecuteVsCpuRef<int8_t, int8_t, int8_t, int32_t>({1, 2, 4, 4},
                                                            {2, 2, 3, 3},
                                                            {1, 2, 2, 2},
                                                            {0, 0},
                                                            {1, 1},
                                                            {1, 1},
                                                            DataType::INT8,
                                                            DataType::INT8,
                                                            0.0f,
                                                            ConvMode::CONVOLUTION,
                                                            DataType::INT32,
                                                            -4.0f,
                                                            4.0f);
}
