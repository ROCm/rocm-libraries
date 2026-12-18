// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBatchnorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceLayernorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMatmul.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceRMSNorm.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceReduction.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <hipdnn-gpu-ref/GpuFpReferenceCommon.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>

#include "ConvolutionBwdGraphTestUtils.hpp"
#include "ConvolutionFwdGraphTestUtils.hpp"
#include "ConvolutionWrwGraphTestUtils.hpp"
#include "LayernormBwdGraphTestUtils.hpp"
#include "LayernormFwdGraphTestUtils.hpp"
#include "MatmulGraphTestUtils.hpp"
#include "RaggedGraphTestUtils.hpp"
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>

#include "harness/CpuReferenceGraphExecutorAdapter.hpp"
#include "harness/ReferenceCapabilityError.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuScalarOperand.hpp"

namespace
{

using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_integration_tests::test_utils;
using namespace hipdnn_gpu_ref::common::gpu_fp_reference_tensor;
using hipdnn_integration_tests::CpuReferenceGraphExecutorAdapter;
using hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor;

// Creates a minimal pointwise graph with two FLOAT tensors (input + output).
// The pointwise operation is RELU_FWD but the dummy plan ignores the operation.
// The runtime pass-by-value flags let a test flag the input or output operand
// PBV (Pointwise is fully supported, so a PBV operand alone is what makes the
// graph not-applicable). addUnconsumedPbvTensor adds a PBV tensor that NO node
// references, proving per-node rejection ignores tensors outside every op's
// operand set.
flatbuffers::FlatBufferBuilder createSimplePointwiseGraph(int64_t inputUid,
                                                          int64_t outputUid,
                                                          const std::vector<int64_t>& dims,
                                                          const std::vector<int64_t>& strides,
                                                          bool inputIsRuntimePassByValue = false,
                                                          bool outputIsRuntimePassByValue = false,
                                                          bool addUnconsumedPbvTensor = false)
{
    flatbuffers::FlatBufferBuilder builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   inputUid,
                                                   "in_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   inputIsRuntimePassByValue));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   outputUid,
                                                   "out_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   outputIsRuntimePassByValue));
    if(addUnconsumedPbvTensor)
    {
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       outputUid + 1000,
                                                       "unconsumed_pbv",
                                                       DataType::FLOAT,
                                                       &strides,
                                                       &dims,
                                                       /*virtual_=*/false,
                                                       TensorValue::NONE,
                                                       /*value=*/0,
                                                       /*is_runtime_pass_by_value=*/true));
    }

    const auto pointwiseAttrs
        = CreatePointwiseAttributes(builder,
                                    PointwiseMode::RELU_FWD, // operation (ignored by dummy plan)
                                    flatbuffers::nullopt, // relu_lower_clip
                                    flatbuffers::nullopt, // relu_upper_clip
                                    flatbuffers::nullopt, // relu_lower_clip_slope
                                    flatbuffers::nullopt, // axis_tensor_uid
                                    inputUid, // in_0_tensor_uid
                                    flatbuffers::nullopt, // in_1_tensor_uid (unary, not needed)
                                    flatbuffers::nullopt, // in_2_tensor_uid (not needed)
                                    outputUid); // out_0_tensor_uid

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));

    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);

    builder.Finish(graph);
    return builder;
}

// Minimal ConvolutionFwd graph with the x tensor flagged runtime pass-by-value.
// Conv fwd is a supported GPU op, so the PBV flag alone must reject it. Conv has
// no scalar operand today, so this uses the shared conv builder's tensor layout
// but re-emits x with the PBV flag set.
flatbuffers::FlatBufferBuilder createConvFwdGraphWithPbvInput()
{
    const std::vector<int64_t> xDims{1, 1, 3, 3};
    const std::vector<int64_t> wDims{1, 1, 1, 1};
    const std::vector<int64_t> yDims{1, 1, 3, 3};
    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> convStride{1, 1};
    const std::vector<int64_t> dilation{1, 1};

    flatbuffers::FlatBufferBuilder builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   1,
                                                   "x",
                                                   DataType::FLOAT,
                                                   &xStrides,
                                                   &xDims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   /*is_runtime_pass_by_value=*/true));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "w", DataType::FLOAT, &wStrides, &wDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 3, "y", DataType::FLOAT, &yStrides, &yDims));

    const auto convAttrs = CreateConvolutionFwdAttributesDirect(
        builder, 1, 2, 3, &padding, &padding, &convStride, &dilation, ConvMode::CROSS_CORRELATION);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_fwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     convAttrs.Union()));

    const auto graph = CreateGraphDirect(builder,
                                         "ConvFwdTestGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);
    return builder;
}

// Binary pointwise graph whose OPTIONAL second input (in_1) is runtime
// pass-by-value. This exercises the optional-operand branch of the per-op PBV
// scan: in_0/out_0 are PBV-free, only the optional operand is flagged.
flatbuffers::FlatBufferBuilder createPointwiseGraphWithPbvOptionalInput()
{
    const std::vector<int64_t> dims{4};
    const std::vector<int64_t> strides{1};

    flatbuffers::FlatBufferBuilder builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "in_0", DataType::FLOAT, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   2,
                                                   "in_1",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   /*is_runtime_pass_by_value=*/true));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 3, "out_0", DataType::FLOAT, &strides, &dims));

    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          PointwiseMode::ADD,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          flatbuffers::nullopt,
                                                          1, // in_0
                                                          2, // in_1 (optional, PBV)
                                                          flatbuffers::nullopt,
                                                          3); // out_0

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));

    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    builder.Finish(graph);
    return builder;
}

// Creates a minimal graph with a CustomOp node.
flatbuffers::FlatBufferBuilder createCustomOpGraph()
{
    flatbuffers::FlatBufferBuilder builder;

    const std::vector<int64_t> dims = {4};
    const std::vector<int64_t> strides = {1};

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "in_0", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "out_0", DataType::FLOAT, &strides, &dims));

    const std::vector<int64_t> inputUids = {1};
    const std::vector<int64_t> outputUids = {2};
    const std::vector<uint8_t> data;

    const auto customOpAttrs
        = CreateCustomOpAttributesDirect(builder, "test.custom_op", &inputUids, &outputUids, &data);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "custom_op_node",
                                     DataType::FLOAT,
                                     NodeAttributes::CustomOpAttributes,
                                     customOpAttrs.Union()));

    const auto graph = CreateGraphDirect(builder,
                                         "CustomOpTestGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);

    builder.Finish(graph);
    return builder;
}

inline size_t elementCount(const std::vector<int64_t>& dims)
{
    size_t count = 1;
    for(const auto d : dims)
    {
        count *= static_cast<size_t>(d);
    }
    return count;
}

template <typename T, typename ComputeT = float>
void runConvFwdExecutorVsCpu(const std::vector<int64_t>& xDims,
                             const std::vector<int64_t>& wDims,
                             const std::vector<int64_t>& yDims,
                             const std::vector<int64_t>& padding,
                             const std::vector<int64_t>& convStride,
                             const std::vector<int64_t>& dilation,
                             DataType dataType,
                             double tolerance)
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t Y_UID = 12;

    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);

    const auto graphBuilder = createConvFwdGraph(X_UID,
                                                 W_UID,
                                                 Y_UID,
                                                 xDims,
                                                 wDims,
                                                 yDims,
                                                 xStrides,
                                                 wStrides,
                                                 yStrides,
                                                 padding,
                                                 convStride,
                                                 dilation,
                                                 dataType);

    const auto xCount = elementCount(xDims);
    const auto wCount = elementCount(wDims);
    const auto yCount = elementCount(yDims);

    // Prepare CPU tensors and fill with deterministic data
    hipdnn_data_sdk::utilities::Tensor<T> cpuX(xDims, xStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuW(wDims, wStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuY(yDims, yStrides);

    for(size_t i = 0; i < xCount; ++i)
    {
        static_cast<T*>(cpuX.rawHostData())[i] = T(static_cast<float>(i + 1));
    }
    for(size_t i = 0; i < wCount; ++i)
    {
        static_cast<T*>(cpuW.rawHostData())[i] = T(1.0f);
    }

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dX(xCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dW(wCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dY(yCount * sizeof(T));

    ASSERT_EQ(hipMemset(dY.get(), 0, yCount * sizeof(T)), hipSuccess);
    ASSERT_EQ(hipMemcpy(dX.get(), cpuX.rawHostData(), xCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(dW.get(), cpuW.rawHostData(), wCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);

    // Run GPU graph executor with device pointers
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[X_UID] = dX.get();
    variantPack[W_UID] = dW.get();
    variantPack[Y_UID] = dY.get();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    // Copy GPU result back to host
    std::vector<T> gpuYData(yCount);
    ASSERT_EQ(hipMemcpy(gpuYData.data(), dY.get(), yCount * sizeof(T), hipMemcpyDeviceToHost),
              hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = cpuX.rawHostData();
    cpuVariantPack[W_UID] = cpuW.rawHostData();
    cpuVariantPack[Y_UID] = cpuY.rawHostData();

    CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare GPU executor output against CPU executor output
    const auto* cpuResult = static_cast<const T*>(cpuY.rawHostData());
    for(size_t i = 0; i < yCount; ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuYData[i]), static_cast<float>(cpuResult[i]), tolerance)
            << "Mismatch at index " << i;
    }
}

template <typename T, typename ComputeT = float>
void runConvBwdExecutorVsCpu(const std::vector<int64_t>& dyDims,
                             const std::vector<int64_t>& wDims,
                             const std::vector<int64_t>& dxDims,
                             const std::vector<int64_t>& padding,
                             const std::vector<int64_t>& convStride,
                             const std::vector<int64_t>& dilation,
                             const std::vector<int64_t>& postPaddingOverride = {})
{
    constexpr int64_t DY_UID = 10;
    constexpr int64_t W_UID = 11;
    constexpr int64_t DX_UID = 12;

    const auto dyStrides = generateStrides(dyDims);
    const auto wStrides = generateStrides(wDims);
    const auto dxStrides = generateStrides(dxDims);

    // An empty override means symmetric padding.
    const auto& postPadding = postPaddingOverride.empty() ? padding : postPaddingOverride;

    const auto graphBuilder
        = createConvBwdGraphWithPadding(DY_UID,
                                        W_UID,
                                        DX_UID,
                                        dyDims,
                                        wDims,
                                        dxDims,
                                        dyStrides,
                                        wStrides,
                                        dxStrides,
                                        padding,
                                        postPadding,
                                        convStride,
                                        dilation,
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<T>(),
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<T>());

    const auto dyCount = elementCount(dyDims);
    const auto wCount = elementCount(wDims);
    const auto dxCount = elementCount(dxDims);

    // Prepare CPU tensors and fill with deterministic data
    hipdnn_data_sdk::utilities::Tensor<T> cpuDy(dyDims, dyStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuW(wDims, wStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuDx(dxDims, dxStrides);

    for(size_t i = 0; i < dyCount; ++i)
    {
        // Convert size_t -> float -> T since the custom half/bfloat16 types provide explicit
        // conversions from float
        static_cast<T*>(cpuDy.rawHostData())[i] = T(static_cast<float>(i + 1));
    }
    for(size_t i = 0; i < wCount; ++i)
    {
        static_cast<T*>(cpuW.rawHostData())[i] = T(1.0f);
    }

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dDy(dyCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dW(wCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dDx(dxCount * sizeof(T));

    ASSERT_EQ(hipMemset(dDx.get(), 0, dxCount * sizeof(T)), hipSuccess);
    ASSERT_EQ(hipMemcpy(dDy.get(), cpuDy.rawHostData(), dyCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(dW.get(), cpuW.rawHostData(), wCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);

    // Run GPU graph executor with device pointers
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[DY_UID] = dDy.get();
    variantPack[W_UID] = dW.get();
    variantPack[DX_UID] = dDx.get();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    // Copy GPU result back to host
    std::vector<T> gpuDxData(dxCount);
    ASSERT_EQ(hipMemcpy(gpuDxData.data(), dDx.get(), dxCount * sizeof(T), hipMemcpyDeviceToHost),
              hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[DY_UID] = cpuDy.rawHostData();
    cpuVariantPack[W_UID] = cpuW.rawHostData();
    cpuVariantPack[DX_UID] = cpuDx.rawHostData();

    CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare GPU executor output against CPU executor output
    const auto* cpuResult = static_cast<const T*>(cpuDx.rawHostData());
    for(size_t i = 0; i < dxCount; ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuDxData[i]),
                    static_cast<float>(cpuResult[i]),
                    hipdnn_test_sdk::utilities::conv::getToleranceBwd<T>())
            << "Mismatch at index " << i;
    }
}

template <typename T, typename ComputeT = float>
void runConvWrwExecutorVsCpu(const std::vector<int64_t>& xDims,
                             const std::vector<int64_t>& dyDims,
                             const std::vector<int64_t>& dwDims,
                             const std::vector<int64_t>& padding,
                             const std::vector<int64_t>& convStride,
                             const std::vector<int64_t>& dilation,
                             const std::vector<int64_t>& postPaddingOverride = {})
{
    constexpr int64_t X_UID = 10;
    constexpr int64_t DY_UID = 11;
    constexpr int64_t DW_UID = 12;

    const auto xStrides = generateStrides(xDims);
    const auto dyStrides = generateStrides(dyDims);
    const auto dwStrides = generateStrides(dwDims);

    // An empty override means symmetric padding.
    const auto& postPadding = postPaddingOverride.empty() ? padding : postPaddingOverride;

    const auto graphBuilder
        = createConvWrwGraphWithPadding(X_UID,
                                        DY_UID,
                                        DW_UID,
                                        xDims,
                                        dyDims,
                                        dwDims,
                                        xStrides,
                                        dyStrides,
                                        dwStrides,
                                        padding,
                                        postPadding,
                                        convStride,
                                        dilation,
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<T>(),
                                        hipdnn_test_sdk::utilities::nativeTypeToDataType<T>());

    const auto xCount = elementCount(xDims);
    const auto dyCount = elementCount(dyDims);
    const auto dwCount = elementCount(dwDims);

    // Prepare CPU tensors and fill with deterministic data
    hipdnn_data_sdk::utilities::Tensor<T> cpuX(xDims, xStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuDy(dyDims, dyStrides);
    hipdnn_data_sdk::utilities::Tensor<T> cpuDw(dwDims, dwStrides);

    for(size_t i = 0; i < xCount; ++i)
    {
        // Convert size_t -> float -> T since custom half/bfloat16 types provide explicit
        // conversions from float
        static_cast<T*>(cpuX.rawHostData())[i] = T(static_cast<float>(i + 1));
    }
    for(size_t i = 0; i < dyCount; ++i)
    {
        static_cast<T*>(cpuDy.rawHostData())[i] = T(1.0f);
    }

    // Allocate device buffers (RAII — freed automatically)
    const hipdnn_data_sdk::utilities::Workspace dX(xCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dDy(dyCount * sizeof(T));
    const hipdnn_data_sdk::utilities::Workspace dDw(dwCount * sizeof(T));

    ASSERT_EQ(hipMemset(dDw.get(), 0, dwCount * sizeof(T)), hipSuccess);
    ASSERT_EQ(hipMemcpy(dX.get(), cpuX.rawHostData(), xCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(dDy.get(), cpuDy.rawHostData(), dyCount * sizeof(T), hipMemcpyHostToDevice),
              hipSuccess);

    // Run GPU graph executor with device pointers
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[X_UID] = dX.get();
    variantPack[DY_UID] = dDy.get();
    variantPack[DW_UID] = dDw.get();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);

    // Copy GPU result back to host
    std::vector<T> gpuDwData(dwCount);
    ASSERT_EQ(hipMemcpy(gpuDwData.data(), dDw.get(), dwCount * sizeof(T), hipMemcpyDeviceToHost),
              hipSuccess);

    // Run CPU reference executor with host pointers (same graph)
    std::unordered_map<int64_t, void*> cpuVariantPack;
    cpuVariantPack[X_UID] = cpuX.rawHostData();
    cpuVariantPack[DY_UID] = cpuDy.rawHostData();
    cpuVariantPack[DW_UID] = cpuDw.rawHostData();

    CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), cpuVariantPack);

    // Compare GPU executor output against CPU executor output
    const auto* cpuResult = static_cast<const T*>(cpuDw.rawHostData());
    for(size_t i = 0; i < dwCount; ++i)
    {
        EXPECT_NEAR(static_cast<float>(gpuDwData[i]),
                    static_cast<float>(cpuResult[i]),
                    hipdnn_test_sdk::utilities::conv::getToleranceWrw<T>())
            << "Mismatch at index " << i;
    }
}

template <typename IOType, typename ComputeType = float>
void runReductionExecutorVsCpu(const std::vector<int64_t>& inDims,
                               const std::vector<int64_t>& outDims,
                               hipdnn_flatbuffers_sdk::data_objects::ReductionMode mode)
{
    constexpr int64_t IN_UID = 1;
    constexpr int64_t OUT_UID = 2;

    const auto inStrides = generateStrides(inDims);
    const auto outStrides = generateStrides(outDims);

    // Build the reduction flatbuffer graph
    flatbuffers::FlatBufferBuilder builder;
    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::TensorAttributes>>
        tensorAttributes;
    const auto ioDataType = hipdnn_test_sdk::utilities::nativeTypeToDataType<IOType>();
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, IN_UID, "input", ioDataType, &inStrides, &inDims));
    tensorAttributes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateTensorAttributesDirect(
        builder, OUT_UID, "output", ioDataType, &outStrides, &outDims));

    const auto reductionAttr = hipdnn_flatbuffers_sdk::data_objects::CreateReductionAttributes(
        builder, mode, IN_UID, OUT_UID);

    std::vector<::flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Node>> nodes;
    const auto computeDataType = hipdnn_test_sdk::utilities::nativeTypeToDataType<ComputeType>();
    nodes.push_back(hipdnn_flatbuffers_sdk::data_objects::CreateNodeDirect(
        builder,
        "reduction_node",
        computeDataType,
        hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ReductionAttributes,
        reductionAttr.Union()));

    const auto graphOffset
        = hipdnn_flatbuffers_sdk::data_objects::CreateGraphDirect(builder,
                                                                  "ReductionTestGraph",
                                                                  computeDataType,
                                                                  computeDataType,
                                                                  ioDataType,
                                                                  &tensorAttributes,
                                                                  &nodes);
    builder.Finish(graphOffset);

    // Prepare tensors and fill input with random values
    hipdnn_data_sdk::utilities::Tensor<IOType> inputTensor(inDims, inStrides);
    hipdnn_data_sdk::utilities::Tensor<IOType> outputTensor(outDims, outStrides);
    fillWithRandomValues(inputTensor, static_cast<IOType>(-1.0f), static_cast<IOType>(1.0f), 42);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    // Run GPU Graph executor
    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    // Run CPU reference reduction
    hipdnn_data_sdk::utilities::Tensor<IOType> refOutputTensor(outDims, outStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceReduction::reduce<IOType, IOType, ComputeType>(
        inputTensor, refOutputTensor, mode);

    // Compare GPU output against CPU reference
    const auto* outputHost = static_cast<const IOType*>(outputTensor.rawHostData());
    const auto* refOutputHost = static_cast<const IOType*>(refOutputTensor.rawHostData());
    const auto tolerance = hipdnn_test_sdk::utilities::reduction::getTolerance<IOType>();
    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            static_cast<float>(outputHost[i]), static_cast<float>(refOutputHost[i]), tolerance)
            << "Mismatch in output at index " << i;
    }
}

void runResampleFwdExecutorVsCpu()
{
    constexpr int64_t X_UID = 1;
    constexpr int64_t Y_UID = 2;
    constexpr int64_t INDEX_UID = 3;
    const std::vector<int64_t> xDims{1, 1, 4, 4};
    const std::vector<int64_t> yDims{1, 1, 2, 2};
    const std::vector<int64_t> xStrides{16, 16, 4, 1};
    const std::vector<int64_t> yStrides{4, 4, 2, 1};

    const auto builder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    hipdnn_data_sdk::utilities::Tensor<float> xTensor(xDims, xStrides);
    hipdnn_data_sdk::utilities::Tensor<float> gpuYTensor(yDims, yStrides);
    hipdnn_data_sdk::utilities::Tensor<float> cpuYTensor(yDims, yStrides);
    hipdnn_data_sdk::utilities::Tensor<int32_t> gpuIndexTensor(yDims, yStrides);
    hipdnn_data_sdk::utilities::Tensor<int32_t> cpuIndexTensor(yDims, yStrides);
    fillWithRandomValues(xTensor, -1.0f, 1.0f, 42);

    const std::unordered_map<int64_t, void*> gpuVariantPack{
        {X_UID, xTensor.rawDeviceData()},
        {Y_UID, gpuYTensor.rawDeviceData()},
        {INDEX_UID, gpuIndexTensor.rawDeviceData()}};
    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), gpuVariantPack);
    gpuYTensor.markDeviceModified();
    gpuIndexTensor.markDeviceModified();

    const std::unordered_map<int64_t, void*> cpuVariantPack{
        {X_UID, xTensor.rawHostData()},
        {Y_UID, cpuYTensor.rawHostData()},
        {INDEX_UID, cpuIndexTensor.rawHostData()}};
    CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuYTensor.markHostModified();
    cpuIndexTensor.markHostModified();

    const auto tolerance = hipdnn_test_sdk::utilities::resample::getTolerance<float>();
    const auto* gpuY = static_cast<const float*>(gpuYTensor.rawHostData());
    const auto* cpuY = static_cast<const float*>(cpuYTensor.rawHostData());
    const auto* gpuIndex = static_cast<const int32_t*>(gpuIndexTensor.rawHostData());
    const auto* cpuIndex = static_cast<const int32_t*>(cpuIndexTensor.rawHostData());
    for(size_t i = 0; i < gpuYTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuY[i], cpuY[i], tolerance) << "Mismatch in y at index " << i;
        EXPECT_EQ(gpuIndex[i], cpuIndex[i]) << "Mismatch in index at " << i;
    }
}

void runResampleBwdExecutorVsCpu()
{
    constexpr int64_t DY_UID = 1;
    constexpr int64_t DX_UID = 2;
    constexpr int64_t INDEX_UID = 3;
    const std::vector<int64_t> dyDims{1, 1, 2, 2};
    const std::vector<int64_t> dxDims{1, 1, 4, 4};
    const std::vector<int64_t> dyStrides{4, 4, 2, 1};
    const std::vector<int64_t> dxStrides{16, 16, 4, 1};

    const auto builder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    hipdnn_data_sdk::utilities::Tensor<float> dyTensor(dyDims, dyStrides);
    hipdnn_data_sdk::utilities::Tensor<float> gpuDxTensor(dxDims, dxStrides);
    hipdnn_data_sdk::utilities::Tensor<float> cpuDxTensor(dxDims, dxStrides);
    hipdnn_data_sdk::utilities::Tensor<int32_t> indexTensor(dyDims, dyStrides);
    fillWithRandomValues(dyTensor, -1.0f, 1.0f, 42);
    std::fill_n(static_cast<int32_t*>(indexTensor.rawHostData()), indexTensor.elementCount(), 0);
    indexTensor.markHostModified();

    const std::unordered_map<int64_t, void*> gpuVariantPack{
        {DY_UID, dyTensor.rawDeviceData()},
        {DX_UID, gpuDxTensor.rawDeviceData()},
        {INDEX_UID, indexTensor.rawDeviceData()}};
    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), gpuVariantPack);
    gpuDxTensor.markDeviceModified();

    const std::unordered_map<int64_t, void*> cpuVariantPack{{DY_UID, dyTensor.rawHostData()},
                                                            {DX_UID, cpuDxTensor.rawHostData()},
                                                            {INDEX_UID, indexTensor.rawHostData()}};
    CpuReferenceGraphExecutorAdapter cpuExecutor;
    cpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), cpuVariantPack);
    cpuDxTensor.markHostModified();

    const auto tolerance = hipdnn_test_sdk::utilities::resample::getTolerance<float>();
    const auto* gpuDx = static_cast<const float*>(gpuDxTensor.rawHostData());
    const auto* cpuDx = static_cast<const float*>(cpuDxTensor.rawHostData());
    for(size_t i = 0; i < gpuDxTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(gpuDx[i], cpuDx[i], tolerance) << "Mismatch in dx at index " << i;
    }
}

} // namespace

TEST(TestGpuReferenceGraphExecutorDevice, CanBeConstructed)
{
    SKIP_IF_NO_DEVICES();

    const GpuReferenceGraphExecutor executor;
    static_cast<void>(executor);
}

TEST(TestGpuReferenceGraphExecutor, IsNotApplicableForRuntimePassByValueGraph)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdTrainingGraph(
        {588, 196, 14, 1},
        {1, 3, 14, 14},
        /*withMeanVariance=*/true,
        /*overrideShapeEnabled=*/false,
        /*runtimeEpsilon=*/true);
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsApplicableForBakedScalarGraph)
{
    const std::vector<int64_t> xDims{1, 1, 3, 3};
    const std::vector<int64_t> wDims{1, 1, 1, 1};
    const std::vector<int64_t> yDims{1, 1, 3, 3};
    const auto builder = createConvFwdGraph(1,
                                            2,
                                            3,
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
                                            DataType::FLOAT);
    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsApplicableWhenRuntimePassByValueTensorIsNotConsumed)
{
    const std::vector<int64_t> xDims{1, 1, 3, 3};
    const std::vector<int64_t> wDims{1, 1, 1, 1};
    const std::vector<int64_t> yDims{1, 1, 3, 3};
    const auto xStrides = generateStrides(xDims);
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);

    flatbuffers::FlatBufferBuilder builder;

    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "x", DataType::FLOAT, &xStrides, &xDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "w", DataType::FLOAT, &wStrides, &wDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 3, "y", DataType::FLOAT, &yStrides, &yDims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   999,
                                                   "unconsumed_pbv",
                                                   DataType::FLOAT,
                                                   &xStrides,
                                                   &xDims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   /*is_runtime_pass_by_value=*/true));

    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> convStride{1, 1};
    const std::vector<int64_t> dilation{1, 1};
    const auto convAttrs = CreateConvolutionFwdAttributesDirect(
        builder, 1, 2, 3, &padding, &padding, &convStride, &dilation, ConvMode::CROSS_CORRELATION);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_fwd_node",
                                     DataType::FLOAT,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     convAttrs.Union()));

    const auto graph = CreateGraphDirect(builder,
                                         "ConvFwdWithUnconsumedPbv",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsNotApplicableWhenSupportedOpTensorIsRuntimePassByValue)
{
    // Pointwise is fully supported by the GPU reference (see IsApplicableForBakedScalarGraph),
    // so flagging its input tensor runtime-PBV must be the sole cause of rejection.
    const auto builder
        = createSimplePointwiseGraph(1, 2, {4}, {1}, /*inputIsRuntimePassByValue=*/true);
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsNotApplicableWhenSupportedOpOutputIsRuntimePassByValue)
{
    // The per-node PBV scan must cover EVERY operand, not just the input:
    // flagging the output tensor runtime-PBV must also reject the graph.
    const auto builder = createSimplePointwiseGraph(1,
                                                    2,
                                                    {4},
                                                    {1},
                                                    /*inputIsRuntimePassByValue=*/false,
                                                    /*outputIsRuntimePassByValue=*/true);
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsNotApplicableWhenConvInputIsRuntimePassByValue)
{
    // ConvolutionFwd is a supported GPU op; flagging its x operand runtime-PBV
    // must reject the graph, proving the per-op scan is wired for conv too.
    const auto builder = createConvFwdGraphWithPbvInput();
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, IsNotApplicableWhenOptionalPointwiseOperandIsRuntimePassByValue)
{
    // Only the OPTIONAL in_1 operand is PBV (in_0/out_0 are PBV-free), exercising
    // the optional-operand branch of the scan — the flag must still reject.
    const auto builder = createPointwiseGraphWithPbvOptionalInput();
    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, MissingRequiredUidReturnsFalse)
{
    const std::vector<int64_t> xDims{1, 1, 3, 3};
    const std::vector<int64_t> wDims{1, 1, 1, 1};
    const std::vector<int64_t> yDims{1, 1, 3, 3};
    const auto wStrides = generateStrides(wDims);
    const auto yStrides = generateStrides(yDims);
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> convStride{1, 1};
    const std::vector<int64_t> dilation{1, 1};

    flatbuffers::FlatBufferBuilder builder;
    // Omit required tensor UID 1 (x) from tensors.
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 2, "w", DataType::FLOAT, &wStrides, &wDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 3, "y", DataType::FLOAT, &yStrides, &yDims));

    const auto convAttrs = CreateConvolutionFwdAttributesDirect(
        builder, 1, 2, 3, &padding, &padding, &convStride, &dilation, ConvMode::CROSS_CORRELATION);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "conv_missing_x",
                                     DataType::FLOAT,
                                     NodeAttributes::ConvolutionFwdAttributes,
                                     convAttrs.Union()));

    const auto graph = CreateGraphDirect(builder,
                                         "ConvMissingRequiredUid",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);

    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, MissingPresentOptionalUidReturnsFalse)
{
    const std::vector<int64_t> dims{2, 4};
    const std::vector<int64_t> strides = generateStrides(dims);
    const std::vector<int64_t> normDims{1, 4};
    const std::vector<int64_t> normStrides = generateStrides(normDims);
    const std::vector<int64_t> scalarDims{1};
    const std::vector<int64_t> scalarStrides{1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "x", DataType::FLOAT, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 2, "scale", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 3, "bias", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 4, "y", DataType::FLOAT, &strides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     5,
                                     "epsilon",
                                     DataType::FLOAT,
                                     &scalarStrides,
                                     &scalarDims,
                                     false,
                                     TensorValue::Float32Value,
                                     builder.CreateStruct(Float32Value(1e-5f)).Union()));
    // Node names optional mean_tensor_uid=99, omitted from tensors.

    const auto lnAttrs = CreateLayernormAttributes(
        builder, 1, 2, 3, 5, 4, 1, 99, flatbuffers::nullopt, NormFwdPhase::TRAINING);

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "ln_missing_opt_mean",
                                     DataType::FLOAT,
                                     NodeAttributes::LayernormAttributes,
                                     lnAttrs.Union()));

    const auto graph = CreateGraphDirect(builder,
                                         "LayernormMissingOptionalUid",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);

    GpuReferenceGraphExecutor executor;
    EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, UnsupportedOperationsReturnFalse)
{
    GpuReferenceGraphExecutor executor;

    const auto customBuilder = createCustomOpGraph();
    EXPECT_FALSE(executor.isApplicable(customBuilder.GetBufferPointer(), customBuilder.GetSize()));

    flatbuffers::FlatBufferBuilder gdnBuilder;
    const std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    const auto gdnAttrs = CreateGdnAttributes(gdnBuilder);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(
        gdnBuilder, "gdn_node", DataType::FLOAT, NodeAttributes::GdnAttributes, gdnAttrs.Union()));
    const auto gdnGraph = CreateGraphDirect(gdnBuilder,
                                            "GdnGraph",
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            DataType::FLOAT,
                                            &tensors,
                                            &nodes);
    gdnBuilder.Finish(gdnGraph);
    EXPECT_FALSE(executor.isApplicable(gdnBuilder.GetBufferPointer(), gdnBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutor, CorruptGraphBufferPropagatesInvalidArgument)
{
    std::vector<uint8_t> garbage(64, 0xFF);
    GpuReferenceGraphExecutor executor;
    EXPECT_THROW(executor.isApplicable(garbage.data(), garbage.size()), std::invalid_argument);
}

TEST(TestGpuReferenceGraphExecutor, SupportedHostScalarDataTypesMatchHostReader)
{
    using hipdnn_integration_tests::gpu_graph_executor::detail::isSupportedHostScalarDataType;

    for(const auto dt : {DataType::DOUBLE,
                         DataType::FLOAT,
                         DataType::HALF,
                         DataType::BFLOAT16,
                         DataType::INT32,
                         DataType::INT64,
                         DataType::BOOLEAN})
    {
        EXPECT_TRUE(isSupportedHostScalarDataType(dt));
    }

    for(const auto dt : {DataType::UNSET,
                         DataType::UINT8,
                         DataType::INT8,
                         DataType::FP8_E4M3,
                         DataType::FP8_E5M2,
                         DataType::FP8_E4M3_FNUZ,
                         DataType::FP8_E5M2_FNUZ,
                         DataType::FP8_E8M0,
                         DataType::FP4_E2M1,
                         DataType::FP6_E2M3,
                         DataType::FP6_E3M2,
                         DataType::INT4})
    {
        EXPECT_FALSE(isSupportedHostScalarDataType(dt));
    }
}

TEST(TestGpuReferenceGraphExecutor, ApplicableScalarOperandAcceptsValidAndRejectsInvalid)
{
    using hipdnn_integration_tests::gpu_graph_executor::detail::isApplicableScalarOperand;

    EXPECT_FALSE(isApplicableScalarOperand(nullptr));

    const auto buildTensor = [](const TensorAttributesT& attrs) {
        flatbuffers::FlatBufferBuilder fbb;
        fbb.Finish(CreateTensorAttributes(fbb, &attrs));
        return fbb.Release();
    };
    const auto rootOf = [](const flatbuffers::DetachedBuffer& buf) {
        return flatbuffers::GetRoot<TensorAttributes>(buf.data());
    };

    // Baked pass-by-value scalars matching FlatbufferUtils::convertTensorValue.
    {
        TensorAttributesT t;
        t.uid = 1;
        t.data_type = DataType::FLOAT;
        t.value.Set(Float32Value(1.5f));
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 2;
        t.data_type = DataType::DOUBLE;
        t.value.Set(Float64Value(2.5));
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 3;
        t.data_type = DataType::INT32;
        t.value.Set(Int32Value(7));
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 4;
        t.data_type = DataType::BOOLEAN;
        t.value.Set(BoolValue(true));
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 5;
        t.data_type = DataType::FP8_E4M3;
        t.value.Set(Float8Value(0x38));
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        // Mismatched value_type vs data_type must be rejected.
        TensorAttributesT t;
        t.uid = 6;
        t.data_type = DataType::FLOAT;
        t.value.Set(Float64Value(1.0));
        const auto buf = buildTensor(t);
        EXPECT_FALSE(isApplicableScalarOperand(rootOf(buf)));
    }

    // Pure runtime pass-by-value scalars.
    {
        TensorAttributesT t;
        t.uid = 7;
        t.data_type = DataType::DOUBLE;
        t.is_runtime_pass_by_value = true;
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 8;
        t.data_type = DataType::FP8_E4M3;
        t.is_runtime_pass_by_value = true;
        const auto buf = buildTensor(t);
        EXPECT_FALSE(isApplicableScalarOperand(rootOf(buf)));
    }

    // Device-resident scalars.
    {
        TensorAttributesT t;
        t.uid = 9;
        t.data_type = DataType::HALF;
        t.dims = {1, 1};
        t.strides = {1, 1};
        const auto buf = buildTensor(t);
        EXPECT_TRUE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 10;
        t.data_type = DataType::FLOAT;
        t.dims = {2};
        t.strides = {1};
        const auto buf = buildTensor(t);
        EXPECT_FALSE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 11;
        t.data_type = DataType::INT32;
        t.dims = {1};
        t.strides = {1};
        const auto buf = buildTensor(t);
        EXPECT_FALSE(isApplicableScalarOperand(rootOf(buf)));
    }
    {
        TensorAttributesT t;
        t.uid = 12;
        t.data_type = DataType::FLOAT;
        t.dims = {1};
        t.strides = {1};
        t.ragged_offset_tensor_uid = 99;
        const auto buf = buildTensor(t);
        EXPECT_FALSE(isApplicableScalarOperand(rootOf(buf)));
    }
}

TEST(TestGpuReferenceGraphExecutor, AnyNonScalarOperandIsPassByValueCatchesRuntimeAndBaked)
{
    using hipdnn_integration_tests::gpu_graph_executor::detail::anyNonScalarOperandIsPassByValue;

    const std::vector<int64_t> dims{2};
    const std::vector<int64_t> strides{1};
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 1, "normal", DataType::FLOAT, &strides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   2,
                                                   "runtime_pbv",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   false,
                                                   TensorValue::NONE,
                                                   0,
                                                   true));
    tensors.push_back(
        CreateTensorAttributesDirect(builder,
                                     3,
                                     "baked_pbv",
                                     DataType::FLOAT,
                                     &strides,
                                     &dims,
                                     false,
                                     TensorValue::Float32Value,
                                     builder.CreateStruct(Float32Value(1.0f)).Union()));
    const std::vector<flatbuffers::Offset<Node>> nodes;
    const auto graph = CreateGraphDirect(builder,
                                         "PbvScanGraph",
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         DataType::FLOAT,
                                         &tensors,
                                         &nodes);
    builder.Finish(graph);

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper wrapper(
        builder.GetBufferPointer(), builder.GetSize());
    const auto& tensorMap = wrapper.getTensorMap();

    EXPECT_FALSE(anyNonScalarOperandIsPassByValue(tensorMap, {1, 999}));
    EXPECT_TRUE(anyNonScalarOperandIsPassByValue(tensorMap, {1, 2}));
    EXPECT_TRUE(anyNonScalarOperandIsPassByValue(tensorMap, {1, 3}));
    const std::vector<int64_t> uidVec{3};
    EXPECT_TRUE(anyNonScalarOperandIsPassByValue(tensorMap, uidVec));
}

TEST(TestGpuReferenceGraphExecutor, ResolveDoubleScalarOperandHandlesPbvAndRejectsInvalidDevice)
{
    using hipdnn_integration_tests::gpu_graph_executor::detail::resolveDoubleScalarOperand;

    const std::unordered_map<int64_t, void*> emptyPack;

    // Baked scalar.
    {
        TensorAttributesT baked;
        baked.uid = 1;
        baked.data_type = DataType::FLOAT;
        baked.value.Set(Float32Value(0.25f));
        EXPECT_DOUBLE_EQ(resolveDoubleScalarOperand(baked, emptyPack, "epsilon"), 0.25);
    }

    // Pure runtime PBV scalars across host scalar types.
    {
        double hostDouble = 1.5;
        float hostFloat = 2.5f;
        hipdnn_data_sdk::types::half hostHalf(3.5f);
        hipdnn_data_sdk::types::bfloat16 hostBf16(4.0f);
        int32_t hostInt32 = -7;
        int64_t hostInt64 = 42;
        bool hostBool = true;

        const std::unordered_map<int64_t, void*> pack = {
            {10, &hostDouble},
            {11, &hostFloat},
            {12, &hostHalf},
            {13, &hostBf16},
            {14, &hostInt32},
            {15, &hostInt64},
            {16, &hostBool},
        };

        const auto makeRuntimePbv = [](int64_t uid, DataType dt) {
            TensorAttributesT t;
            t.uid = uid;
            t.data_type = dt;
            t.is_runtime_pass_by_value = true;
            return t;
        };

        EXPECT_DOUBLE_EQ(
            resolveDoubleScalarOperand(makeRuntimePbv(10, DataType::DOUBLE), pack, "s"), 1.5);
        EXPECT_DOUBLE_EQ(resolveDoubleScalarOperand(makeRuntimePbv(11, DataType::FLOAT), pack, "s"),
                         2.5);
        EXPECT_DOUBLE_EQ(resolveDoubleScalarOperand(makeRuntimePbv(12, DataType::HALF), pack, "s"),
                         3.5);
        EXPECT_DOUBLE_EQ(
            resolveDoubleScalarOperand(makeRuntimePbv(13, DataType::BFLOAT16), pack, "s"), 4.0);
        EXPECT_DOUBLE_EQ(resolveDoubleScalarOperand(makeRuntimePbv(14, DataType::INT32), pack, "s"),
                         -7.0);
        EXPECT_DOUBLE_EQ(resolveDoubleScalarOperand(makeRuntimePbv(15, DataType::INT64), pack, "s"),
                         42.0);
        EXPECT_DOUBLE_EQ(
            resolveDoubleScalarOperand(makeRuntimePbv(16, DataType::BOOLEAN), pack, "s"), 1.0);
        EXPECT_THROW(resolveDoubleScalarOperand(makeRuntimePbv(99, DataType::FLOAT), pack, "s"),
                     std::runtime_error);
    }

    // Invalid device scalar paths (host-only checks before hipMemcpy).
    {
        TensorAttributesT nonScalar;
        nonScalar.uid = 20;
        nonScalar.data_type = DataType::FLOAT;
        nonScalar.dims = {2};
        nonScalar.strides = {1};
        EXPECT_THROW(resolveDoubleScalarOperand(nonScalar, emptyPack, "s"), std::invalid_argument);

        TensorAttributesT nullDevPtr;
        nullDevPtr.uid = 21;
        nullDevPtr.data_type = DataType::FLOAT;
        nullDevPtr.dims = {1};
        nullDevPtr.strides = {1};
        const std::unordered_map<int64_t, void*> nullPack = {{21, nullptr}};
        EXPECT_THROW(resolveDoubleScalarOperand(nullDevPtr, nullPack, "s"), std::invalid_argument);

        TensorAttributesT badDevType;
        badDevType.uid = 22;
        badDevType.data_type = DataType::INT32;
        badDevType.dims = {1};
        badDevType.strides = {1};
        int32_t dummy = 1;
        const std::unordered_map<int64_t, void*> devPack = {{22, &dummy}};
        EXPECT_THROW(resolveDoubleScalarOperand(badDevType, devPack, "s"), std::invalid_argument);
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, ResolveDoubleScalarOperandReadsDeviceResidentScalars)
{
    SKIP_IF_NO_DEVICES();

    using hipdnn_integration_tests::gpu_graph_executor::detail::resolveDoubleScalarOperand;

    const auto makeDeviceScalarAttr = [](int64_t uid, DataType dt) {
        TensorAttributesT t;
        t.uid = uid;
        t.data_type = dt;
        t.dims = {1};
        t.strides = {1};
        return t;
    };

    hipdnn_data_sdk::utilities::Tensor<double> doubleScalar({1}, {1});
    hipdnn_data_sdk::utilities::Tensor<float> floatScalar({1}, {1});
    hipdnn_data_sdk::utilities::Tensor<hipdnn_data_sdk::types::half> halfScalar({1}, {1});
    hipdnn_data_sdk::utilities::Tensor<hipdnn_data_sdk::types::bfloat16> bf16Scalar({1}, {1});

    doubleScalar.fillWithValue(1.25);
    floatScalar.fillWithValue(2.5f);
    halfScalar.fillWithValue(hipdnn_data_sdk::types::half(3.5f));
    bf16Scalar.fillWithValue(hipdnn_data_sdk::types::bfloat16(4.0f));

    const std::unordered_map<int64_t, void*> scalarPack = {
        {1, doubleScalar.rawDeviceData()},
        {2, floatScalar.rawDeviceData()},
        {3, halfScalar.rawDeviceData()},
        {4, bf16Scalar.rawDeviceData()},
    };

    EXPECT_DOUBLE_EQ(
        resolveDoubleScalarOperand(makeDeviceScalarAttr(1, DataType::DOUBLE), scalarPack, "s"),
        1.25);
    EXPECT_DOUBLE_EQ(
        resolveDoubleScalarOperand(makeDeviceScalarAttr(2, DataType::FLOAT), scalarPack, "s"), 2.5);
    EXPECT_DOUBLE_EQ(
        resolveDoubleScalarOperand(makeDeviceScalarAttr(3, DataType::HALF), scalarPack, "s"), 3.5);
    EXPECT_DOUBLE_EQ(
        resolveDoubleScalarOperand(makeDeviceScalarAttr(4, DataType::BFLOAT16), scalarPack, "s"),
        4.0);

    // End-to-end execution of a LayerNorm Fwd graph whose epsilon is a device-resident FLOAT
    // scalar (TensorValue::NONE, is_runtime_pass_by_value = false, dims = {1}, strides = {1}).
    const std::vector<int64_t> dims = {2, 3, 4};
    const std::vector<int64_t> normDims = {1, 3, 4};
    const std::vector<int64_t> scalarDims = {1};
    const auto ioStrides = generateStrides(dims);
    const auto normStrides = generateStrides(normDims);
    const std::vector<int64_t> scalarStrides = {1};

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 10, "x", DataType::FLOAT, &ioStrides, &dims));
    tensors.push_back(
        CreateTensorAttributesDirect(builder, 11, "y", DataType::FLOAT, &ioStrides, &dims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 12, "scale", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 13, "bias", DataType::FLOAT, &normStrides, &normDims));
    tensors.push_back(CreateTensorAttributesDirect(
        builder, 14, "epsilon", DataType::FLOAT, &scalarStrides, &scalarDims));

    const auto lnAttrs = CreateLayernormAttributes(builder,
                                                   10,
                                                   12,
                                                   13,
                                                   14,
                                                   11,
                                                   2,
                                                   flatbuffers::nullopt,
                                                   flatbuffers::nullopt,
                                                   NormFwdPhase::INFERENCE);
    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "layernorm_fwd_dev_eps",
                                     DataType::FLOAT,
                                     NodeAttributes::LayernormAttributes,
                                     lnAttrs.Union()));
    builder.Finish(CreateGraphDirect(builder,
                                     "LayernormDeviceEpsilonGraph",
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     DataType::FLOAT,
                                     &tensors,
                                     &nodes));

    GpuReferenceGraphExecutor gpuExecutor;
    EXPECT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, ioStrides);
    hipdnn_data_sdk::utilities::Tensor<float> yTensor(dims, ioStrides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> biasTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> epsilonTensor(scalarDims, scalarStrides);

    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f);
    epsilonTensor.fillWithValue(static_cast<float>(LAYERNORM_DEFAULT_EPSILON));

    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[10] = xTensor.rawDeviceData();
    variantPack[11] = yTensor.rawDeviceData();
    variantPack[12] = scaleTensor.rawDeviceData();
    variantPack[13] = biasTensor.rawDeviceData();
    variantPack[14] = epsilonTensor.rawDeviceData();

    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    yTensor.markDeviceModified();

    hipdnn_data_sdk::utilities::Tensor<float> refYTensor(dims, ioStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceLayernorm::fprop(
        xTensor, &scaleTensor, &biasTensor, refYTensor, LAYERNORM_DEFAULT_EPSILON, 2);
    refYTensor.markHostModified();

    const auto* yData = static_cast<const float*>(yTensor.rawHostData());
    const auto* refYData = static_cast<const float*>(refYTensor.rawHostData());
    for(size_t i = 0; i < yTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            yData[i], refYData[i], hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in y at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, CustomOpThrows)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createCustomOpGraph();

    const std::unordered_map<int64_t, void*> variantPack;

    GpuReferenceGraphExecutor executor;
    EXPECT_THROW(executor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack),
                 std::runtime_error);
}

TEST(TestGpuReferenceGraphExecutorDevice, UnsupportedNodeTypeThrows)
{
    SKIP_IF_NO_DEVICES();

    // GDN has no GPU plan yet.
    const auto builder = hipdnn_test_sdk::utilities::createValidGdnGraph();

    const std::unordered_map<int64_t, void*> variantPack;

    GpuReferenceGraphExecutor executor;
    EXPECT_THROW(executor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack),
                 hipdnn_integration_tests::ReferenceCapabilityError);
}

TEST(TestGpuReferenceGraphExecutorDevice, ResampleFwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    GpuReferenceGraphExecutor executor;
    const auto maxPoolBuilder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(true);
    EXPECT_TRUE(executor.isApplicable(maxPoolBuilder.GetBufferPointer(), maxPoolBuilder.GetSize()));

    const auto avgPoolBuilder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(
        false, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    EXPECT_TRUE(executor.isApplicable(avgPoolBuilder.GetBufferPointer(), avgPoolBuilder.GetSize()));

    const auto avgPoolWithIndexBuilder = hipdnn_test_sdk::utilities::createValidResampleFwdGraph(
        true, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    EXPECT_FALSE(executor.isApplicable(avgPoolWithIndexBuilder.GetBufferPointer(),
                                       avgPoolWithIndexBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDevice, ResampleBwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    GpuReferenceGraphExecutor executor;
    const auto maxPoolBuilder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph();
    EXPECT_TRUE(executor.isApplicable(maxPoolBuilder.GetBufferPointer(), maxPoolBuilder.GetSize()));

    const auto avgPoolBuilder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(
        false, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    EXPECT_TRUE(executor.isApplicable(avgPoolBuilder.GetBufferPointer(), avgPoolBuilder.GetSize()));

    const auto avgPoolWithIndexBuilder = hipdnn_test_sdk::utilities::createValidResampleBwdGraph(
        true, ResampleMode::AVGPOOL_EXCLUDE_PADDING);
    EXPECT_FALSE(executor.isApplicable(avgPoolWithIndexBuilder.GetBufferPointer(),
                                       avgPoolWithIndexBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDevice, ResampleFwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runResampleFwdExecutorVsCpu();
}

TEST(TestGpuReferenceGraphExecutorDevice, ResampleBwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runResampleBwdExecutorVsCpu();
}

TEST(TestGpuReferenceGraphExecutorDevice, MissingVariantPackEntryThrows)
{
    SKIP_IF_NO_DEVICES();

    // Use a convolution graph (a real GPU plan) so execution reaches the
    // variant-pack lookup; an empty pack must surface as std::out_of_range.
    const std::vector<int64_t> xDims = {1, 1, 4, 4};
    const std::vector<int64_t> wDims = {1, 1, 3, 3};
    const std::vector<int64_t> yDims = {1, 1, 2, 2};
    const auto builder = createConvFwdGraph(10,
                                            11,
                                            12,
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

    const std::unordered_map<int64_t, void*> emptyPack;
    GpuReferenceGraphExecutor executor;
    EXPECT_THROW(executor.execute(builder.GetBufferPointer(), builder.GetSize(), emptyPack),
                 std::out_of_range);
}

TEST(TestGpuReferenceGraphExecutorDevice, PointwiseIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createSimplePointwiseGraph(1, 2, {4}, {1});

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

// Covers GpuPointwisePlan, which has no dedicated test file.
TEST(TestGpuReferenceGraphExecutorDevice, IsNotApplicableForRaggedGraph)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = createSimplePointwiseGraph(1, 2, {4}, {1});
    GpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    auto ragged = markFirstTensorRagged(builder.GetBufferPointer());
    EXPECT_FALSE(executor.isApplicable(ragged.data(), ragged.size()));
}

TEST(TestGpuReferenceGraphExecutorDevice, IsNotApplicableForRaggedBinaryGraph)
{
    SKIP_IF_NO_DEVICES();

    hipdnn_test_sdk::utilities::PointwiseGraphSpec spec;
    spec.mode = PointwiseMode::ADD;
    spec.secondInputDims = spec.inputDims;
    const auto builder = hipdnn_test_sdk::utilities::createPointwiseGraph(spec);

    GpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    auto ragged = markFirstTensorRagged(builder.GetBufferPointer());
    EXPECT_FALSE(executor.isApplicable(ragged.data(), ragged.size()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvFwdBasicExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvFwdExecutorVsCpu<float>({1, 1, 4, 4}, // xDims
                                   {1, 1, 3, 3}, // wDims
                                   {1, 1, 2, 2}, // yDims
                                   {0, 0}, // padding
                                   {1, 1}, // stride
                                   {1, 1}, // dilation
                                   DataType::FLOAT,
                                   1e-5);
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvFwdWithPaddingExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvFwdExecutorVsCpu<float>({1, 1, 4, 4}, // xDims
                                   {1, 1, 3, 3}, // wDims
                                   {1, 1, 4, 4}, // yDims (same as input due to padding=1)
                                   {1, 1}, // padding
                                   {1, 1}, // stride
                                   {1, 1}, // dilation
                                   DataType::FLOAT,
                                   1e-5);
}

TEST(TestGpuReferenceGraphExecutorDeviceFp16, ConvFwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvFwdExecutorVsCpu<hipdnn_data_sdk::types::half>({1, 1, 4, 4}, // xDims
                                                          {1, 1, 3, 3}, // wDims
                                                          {1, 1, 2, 2}, // yDims
                                                          {0, 0}, // padding
                                                          {1, 1}, // stride
                                                          {1, 1}, // dilation
                                                          DataType::HALF,
                                                          0.01);
}

TEST(TestGpuReferenceGraphExecutorDeviceBfp16, ConvFwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvFwdExecutorVsCpu<hipdnn_data_sdk::types::bfloat16>({1, 1, 4, 4}, // xDims
                                                              {1, 1, 3, 3}, // wDims
                                                              {1, 1, 2, 2}, // yDims
                                                              {0, 0}, // padding
                                                              {1, 1}, // stride
                                                              {1, 1}, // dilation
                                                              DataType::BFLOAT16,
                                                              0.1);
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvBwdBasicExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<float>(
        {1, 1, 2, 2}, {1, 1, 3, 3}, {1, 1, 4, 4}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvBwdWithPaddingExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<float>(
        {1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 4, 4}, {1, 1}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvBwdStride2Executes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<float>(
        {1, 2, 3, 3}, {2, 1, 3, 3}, {1, 1, 8, 8}, {0, 0}, {2, 2}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvBwdDilationExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<float>(
        {1, 3, 4, 4}, {3, 2, 3, 3}, {1, 2, 6, 6}, {1, 1}, {1, 1}, {2, 2});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvBwdAsymmetricPaddingExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<float>(
        {1, 3, 6, 5}, {3, 2, 3, 3}, {1, 2, 6, 6}, {2, 0}, {1, 1}, {1, 1}, {0, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp16, ConvBwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<hipdnn_data_sdk::types::half>(
        {1, 1, 2, 2}, {1, 1, 3, 3}, {1, 1, 4, 4}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceBfp16, ConvBwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvBwdExecutorVsCpu<hipdnn_data_sdk::types::bfloat16>(
        {1, 1, 2, 2}, {1, 1, 3, 3}, {1, 1, 4, 4}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvWrwBasicExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<float>(
        {1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 3, 3}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvWrwWithPaddingExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<float>(
        {1, 1, 4, 4}, {1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvWrwStride2Executes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<float>(
        {1, 1, 8, 8}, {1, 2, 3, 3}, {2, 1, 3, 3}, {0, 0}, {2, 2}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvWrwDilationExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<float>(
        {1, 2, 6, 6}, {1, 3, 4, 4}, {3, 2, 3, 3}, {1, 1}, {1, 1}, {2, 2});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ConvWrwAsymmetricPaddingExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<float>(
        {1, 2, 6, 6}, {1, 3, 6, 5}, {3, 2, 3, 3}, {2, 0}, {1, 1}, {1, 1}, {0, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp16, ConvWrwExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<hipdnn_data_sdk::types::half>(
        {1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 3, 3}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceBfp16, ConvWrwExecutes)
{
    SKIP_IF_NO_DEVICES();

    runConvWrwExecutorVsCpu<hipdnn_data_sdk::types::bfloat16>(
        {1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 3, 3}, {0, 0}, {1, 1}, {1, 1});
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, LayernormFwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 5, 7};
    const std::vector<int64_t> batchDims = {2, 1, 1, 1};
    const std::vector<int64_t> normDims = {1, 3, 5, 7};
    const auto strides = generateStrides(dims);
    auto batchStrides = generateStrides(batchDims);
    const auto normStrides = generateStrides(normDims);

    const auto graphBuilder = createLayernormFwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      dims,
                                                      dims,
                                                      normDims,
                                                      normDims,
                                                      batchDims,
                                                      batchDims,
                                                      strides,
                                                      strides,
                                                      normStrides,
                                                      normStrides,
                                                      batchStrides,
                                                      batchStrides,
                                                      LAYERNORM_DEFAULT_EPSILON,
                                                      3,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, LayernormFwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 5, 7};
    const std::vector<int64_t> batchDims = {2, 1, 1, 1};
    const std::vector<int64_t> normDims = {1, 3, 5, 7};
    const auto strides = generateStrides(dims);
    auto batchStrides = generateStrides(batchDims);
    const auto normStrides = generateStrides(normDims);

    const auto graphBuilder = createLayernormFwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      dims,
                                                      dims,
                                                      normDims,
                                                      normDims,
                                                      batchDims,
                                                      batchDims,
                                                      strides,
                                                      strides,
                                                      normStrides,
                                                      normStrides,
                                                      batchStrides,
                                                      batchStrides,
                                                      LAYERNORM_DEFAULT_EPSILON,
                                                      3,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> biasTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> yTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> meanTensor(batchDims, batchStrides);
    hipdnn_data_sdk::utilities::Tensor<float> rstdTensor(batchDims, batchStrides);
    hipdnn_data_sdk::utilities::Tensor<float> epsilonTensor({1}, {1});

    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f);
    epsilonTensor.fillWithValue(static_cast<float>(LAYERNORM_DEFAULT_EPSILON));

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[10] = xTensor.rawDeviceData();
    variantPack[11] = yTensor.rawDeviceData();
    variantPack[12] = scaleTensor.rawDeviceData();
    variantPack[13] = biasTensor.rawDeviceData();
    variantPack[14] = epsilonTensor.rawDeviceData();
    variantPack[15] = meanTensor.rawDeviceData();
    variantPack[16] = rstdTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);
    yTensor.markDeviceModified();
    meanTensor.markDeviceModified();
    rstdTensor.markDeviceModified();

    // Validate against CPU reference implementation
    hipdnn_data_sdk::utilities::Tensor<float> refYTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> refMeanTensor(batchDims, batchStrides);
    hipdnn_data_sdk::utilities::Tensor<float> refRstdTensor(batchDims, batchStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceLayernorm::fprop(xTensor,
                                                               &scaleTensor,
                                                               &biasTensor,
                                                               refYTensor,
                                                               LAYERNORM_DEFAULT_EPSILON,
                                                               3,
                                                               &refMeanTensor,
                                                               &refRstdTensor);
    refYTensor.markHostModified();
    refMeanTensor.markHostModified();
    refRstdTensor.markHostModified();

    auto* yData = static_cast<float*>(yTensor.rawHostData());
    auto* refYData = static_cast<float*>(refYTensor.rawHostData());
    for(size_t i = 0; i < yTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            yData[i], refYData[i], hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in y at index " << i;
    }

    auto* meanData = static_cast<float*>(meanTensor.rawHostData());
    auto* refMeanData = static_cast<float*>(refMeanTensor.rawHostData());
    for(size_t i = 0; i < meanTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(meanData[i],
                    refMeanData[i],
                    hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in mean at index " << i;
    }

    auto* rstdData = static_cast<float*>(rstdTensor.rawHostData());
    auto* refRstdData = static_cast<float*>(refRstdTensor.rawHostData());
    for(size_t i = 0; i < rstdTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(rstdData[i],
                    refRstdData[i],
                    hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in rstd at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, LayernormBwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 5, 7};
    const std::vector<int64_t> batchDims = {2, 1, 1, 1};
    const std::vector<int64_t> normDims = {1, 3, 5, 7};
    const auto strides = generateStrides(dims);
    auto batchStrides = generateStrides(batchDims);
    const auto normStrides = generateStrides(normDims);

    const auto graphBuilder = createLayernormBwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      17,
                                                      18,
                                                      dims,
                                                      dims,
                                                      normDims,
                                                      dims,
                                                      normDims,
                                                      normDims,
                                                      batchDims,
                                                      batchDims,
                                                      strides,
                                                      strides,
                                                      normStrides,
                                                      strides,
                                                      normStrides,
                                                      normStrides,
                                                      batchStrides,
                                                      batchStrides,
                                                      LAYERNORM_DEFAULT_EPSILON,
                                                      3,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, LayernormBwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 5, 7};
    const std::vector<int64_t> batchDims = {2, 1, 1, 1};
    const std::vector<int64_t> normDims = {1, 3, 5, 7};
    const auto strides = generateStrides(dims);
    auto batchStrides = generateStrides(batchDims);
    const auto normStrides = generateStrides(normDims);

    const auto graphBuilder = createLayernormBwdGraph(10,
                                                      11,
                                                      12,
                                                      13,
                                                      14,
                                                      15,
                                                      16,
                                                      17,
                                                      18,
                                                      dims,
                                                      dims,
                                                      normDims,
                                                      dims,
                                                      normDims,
                                                      normDims,
                                                      batchDims,
                                                      batchDims,
                                                      strides,
                                                      strides,
                                                      normStrides,
                                                      strides,
                                                      normStrides,
                                                      normStrides,
                                                      batchStrides,
                                                      batchStrides,
                                                      LAYERNORM_DEFAULT_EPSILON,
                                                      3,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT,
                                                      DataType::FLOAT);

    hipdnn_data_sdk::utilities::Tensor<float> dyTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> dxTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> dscaleTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> dbiasTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> epsilonTensor({1}, {1});
    hipdnn_data_sdk::utilities::Tensor<float> meanTensor(batchDims, batchStrides);
    hipdnn_data_sdk::utilities::Tensor<float> rstdTensor(batchDims, batchStrides);

    fillWithRandomValues(dyTensor, -1.0f, 1.0f);
    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, -1.0f, 1.0f);
    epsilonTensor.fillWithValue(static_cast<float>(LAYERNORM_DEFAULT_EPSILON));
    fillWithRandomValues(meanTensor, -1.0f, 1.0f);
    fillWithRandomValues(rstdTensor, -1.0f, 1.0f);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    meanTensor.memory().hostData();
    rstdTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[10] = dyTensor.rawDeviceData();
    variantPack[11] = xTensor.rawDeviceData();
    variantPack[12] = scaleTensor.rawDeviceData();
    variantPack[13] = dxTensor.rawDeviceData();
    variantPack[14] = dscaleTensor.rawDeviceData();
    variantPack[15] = dbiasTensor.rawDeviceData();
    variantPack[16] = epsilonTensor.rawDeviceData();
    variantPack[17] = meanTensor.rawDeviceData();
    variantPack[18] = rstdTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);
    dxTensor.markDeviceModified();
    dscaleTensor.markDeviceModified();
    dbiasTensor.markDeviceModified();

    // Validate against CPU reference implementation
    hipdnn_data_sdk::utilities::Tensor<float> refDxTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> refDscaleTensor(normDims, normStrides);
    hipdnn_data_sdk::utilities::Tensor<float> refDbiasTensor(normDims, normStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceLayernorm::bprop(dyTensor,
                                                               xTensor,
                                                               scaleTensor,
                                                               refDxTensor,
                                                               refDscaleTensor,
                                                               refDbiasTensor,
                                                               LAYERNORM_DEFAULT_EPSILON,
                                                               &meanTensor,
                                                               &rstdTensor,
                                                               3);
    refDxTensor.markHostModified();
    refDscaleTensor.markHostModified();
    refDbiasTensor.markHostModified();

    auto* dxData = static_cast<float*>(dxTensor.rawHostData());
    auto* refDxData = static_cast<float*>(refDxTensor.rawHostData());
    for(size_t i = 0; i < dxTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            dxData[i], refDxData[i], hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in dx at index " << i;
    }

    auto* dscaleData = static_cast<float*>(dscaleTensor.rawHostData());
    auto* refDscaleData = static_cast<float*>(refDscaleTensor.rawHostData());
    for(size_t i = 0; i < dscaleTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(dscaleData[i],
                    refDscaleData[i],
                    hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in dscale at index " << i;
    }

    auto* dbiasData = static_cast<float*>(dbiasTensor.rawHostData());
    auto* refDbiasData = static_cast<float*>(refDbiasTensor.rawHostData());
    for(size_t i = 0; i < dbiasTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(dbiasData[i],
                    refDbiasData[i],
                    hipdnn_test_sdk::utilities::layernorm::getTolerance<float>())
            << "Mismatch in dbias at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, MatmulIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> aDims = {2, 6, 5, 7};
    const std::vector<int64_t> bDims = {4, 3, 7, 11};
    const std::vector<int64_t> cDims = {4, 6, 5, 11};
    const auto aStrides = generateStrides(aDims);
    const auto bStrides = generateStrides(bDims);
    const auto cStrides = generateStrides(cDims);

    const auto graphBuilder = createMatmulGraph(10,
                                                11,
                                                12,
                                                aDims,
                                                aStrides,
                                                bDims,
                                                bStrides,
                                                cDims,
                                                cStrides,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graphBuilder.GetBufferPointer(), graphBuilder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, MatmulExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> aDims = {2, 6, 5, 7};
    const std::vector<int64_t> bDims = {4, 3, 7, 11};
    const std::vector<int64_t> cDims = {4, 6, 5, 11};
    const auto aStrides = generateStrides(aDims);
    const auto bStrides = generateStrides(bDims);
    const auto cStrides = generateStrides(cDims);

    const auto graphBuilder = createMatmulGraph(10,
                                                11,
                                                12,
                                                aDims,
                                                aStrides,
                                                bDims,
                                                bStrides,
                                                cDims,
                                                cStrides,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT,
                                                DataType::FLOAT);

    hipdnn_data_sdk::utilities::Tensor<float> aTensor(aDims, aStrides);
    hipdnn_data_sdk::utilities::Tensor<float> bTensor(bDims, bStrides);
    hipdnn_data_sdk::utilities::Tensor<float> cTensor(cDims, cStrides);

    fillWithRandomValues(aTensor, -1.0f, 1.0f);
    fillWithRandomValues(bTensor, -1.0f, 1.0f);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    aTensor.memory().hostData();
    bTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[10] = aTensor.rawDeviceData();
    variantPack[11] = bTensor.rawDeviceData();
    variantPack[12] = cTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(graphBuilder.GetBufferPointer(), graphBuilder.GetSize(), variantPack);
    cTensor.markDeviceModified();

    // Validate against CPU reference implementation
    hipdnn_data_sdk::utilities::Tensor<float> refCTensor(cDims, cStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceMatmul::matmul(aTensor, bTensor, refCTensor);
    refCTensor.markHostModified();

    auto* cData = static_cast<float*>(cTensor.rawHostData());
    auto* refCData = static_cast<float*>(refCTensor.rawHostData());
    for(size_t i = 0; i < cTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            cData[i], refCData[i], hipdnn_test_sdk::utilities::matmul::getTolerance<float>())
            << "Mismatch in c at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, PointwiseUnaryExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_UID = 10;
    constexpr int64_t OUT_UID = 11;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   IN_UID,
                                                   "in_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   false));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   OUT_UID,
                                                   "out_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   false));

    // Create an ABS unary pointwise operation
    const auto pointwiseAttrs
        = CreatePointwiseAttributes(builder,
                                    PointwiseMode::ABS, // operation
                                    flatbuffers::nullopt, // relu_lower_clip
                                    flatbuffers::nullopt, // relu_upper_clip
                                    flatbuffers::nullopt, // relu_lower_clip_slope
                                    flatbuffers::nullopt, // axis_tensor_uid
                                    IN_UID, // in_0_tensor_uid
                                    flatbuffers::nullopt, // in_1_tensor_uid (unary, not needed)
                                    flatbuffers::nullopt, // in_2_tensor_uid (not needed)
                                    OUT_UID); // out_0_tensor_uid

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));

    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);

    builder.Finish(graph);

    hipdnn_data_sdk::utilities::Tensor<float> inputTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> outputTensor(dims, strides);
    fillWithRandomValues(inputTensor, -1.0f, 1.0f);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    inputTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_UID] = inputTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const float expected = std::fabs(static_cast<float*>(inputTensor.rawHostData())[i]);
        EXPECT_EQ(expected, static_cast<float*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, PointwiseBinaryExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_0_UID = 10;
    constexpr int64_t IN_1_UID = 11;
    constexpr int64_t OUT_UID = 12;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   IN_0_UID,
                                                   "in_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   false));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   IN_1_UID,
                                                   "in_1",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   false));
    tensors.push_back(CreateTensorAttributesDirect(builder,
                                                   OUT_UID,
                                                   "out_0",
                                                   DataType::FLOAT,
                                                   &strides,
                                                   &dims,
                                                   /*virtual_=*/false,
                                                   TensorValue::NONE,
                                                   /*value=*/0,
                                                   false));

    // Create an Add binary pointwise operation
    const auto pointwiseAttrs
        = CreatePointwiseAttributes(builder,
                                    PointwiseMode::ADD, // operation
                                    flatbuffers::nullopt, // relu_lower_clip
                                    flatbuffers::nullopt, // relu_upper_clip
                                    flatbuffers::nullopt, // relu_lower_clip_slope
                                    flatbuffers::nullopt, // axis_tensor_uid
                                    IN_0_UID, // in_0_tensor_uid
                                    IN_1_UID, // in_1_tensor_uid (unary, not needed)
                                    flatbuffers::nullopt, // in_2_tensor_uid (not needed)
                                    OUT_UID); // out_0_tensor_uid

    std::vector<flatbuffers::Offset<Node>> nodes;
    nodes.push_back(CreateNodeDirect(builder,
                                     "pointwise_node",
                                     DataType::FLOAT,
                                     NodeAttributes::PointwiseAttributes,
                                     pointwiseAttrs.Union()));

    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);

    builder.Finish(graph);

    hipdnn_data_sdk::utilities::Tensor<float> input0Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> input1Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> outputTensor(dims, strides);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f);
    fillWithRandomValues(input1Tensor, -1.0f, 1.0f);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
    variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const float expected = static_cast<float*>(input0Tensor.rawHostData())[i]
                               + static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<float*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

// A fused fp16 bias or residual add: the conv output is a virtual fp32 tensor and the
// bias is fp16, so the ADD sees one fp32 and one fp16 operand.
TEST(TestGpuReferenceGraphExecutorDevice, PointwiseBinaryMixedOperandTypesExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_0_UID = 10;
    constexpr int64_t IN_1_UID = 11;
    constexpr int64_t OUT_UID = 12;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(const auto& [uid, name, type] : {std::tuple{IN_0_UID, "in_0", DataType::FLOAT},
                                         std::tuple{IN_1_UID, "in_1", DataType::HALF},
                                         std::tuple{OUT_UID, "out_0", DataType::FLOAT}})
    {
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       uid,
                                                       name,
                                                       type,
                                                       &strides,
                                                       &dims,
                                                       /*virtual_=*/false,
                                                       TensorValue::NONE,
                                                       /*value=*/0,
                                                       false));
    }

    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          PointwiseMode::ADD,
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
    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    builder.Finish(graph);

    GpuReferenceGraphExecutor gpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    hipdnn_data_sdk::utilities::Tensor<float> input0Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<hipdnn_data_sdk::types::half> input1Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> outputTensor(dims, strides);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f);
    fillWithRandomValues(
        input1Tensor, hipdnn_data_sdk::types::half(-1.0f), hipdnn_data_sdk::types::half(1.0f));
    outputTensor.fillWithValue(0);
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
    variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    const auto* in0 = static_cast<float*>(input0Tensor.rawHostData());
    const auto* in1 = static_cast<hipdnn_data_sdk::types::half*>(input1Tensor.rawHostData());
    const auto* out = static_cast<float*>(outputTensor.rawHostData());
    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        EXPECT_EQ(in0[i] + static_cast<float>(in1[i]), out[i]) << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, PointwiseMaxMinExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_0_UID = 1;
    constexpr int64_t OUT_UID = 2;
    constexpr int64_t IN_1_UID = 3;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    auto strides = generateStrides(dims);

    for(const auto mode : {PointwiseMode::MAX_OP, PointwiseMode::MIN_OP})
    {
        const auto spec = hipdnn_test_sdk::utilities::PointwiseGraphSpec::binary(
            mode, dims, strides, dims, strides, dims, strides);
        const auto builder = hipdnn_test_sdk::utilities::createPointwiseGraph(spec);

        hipdnn_data_sdk::utilities::Tensor<float> input0Tensor(dims, strides);
        hipdnn_data_sdk::utilities::Tensor<float> input1Tensor(dims, strides);
        hipdnn_data_sdk::utilities::Tensor<float> outputTensor(dims, strides);
        fillWithRandomValues(input0Tensor, -1.0f, 1.0f);
        fillWithRandomValues(input1Tensor, -1.0f, 1.0f);
        outputTensor.fillWithValue(0);

        // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
        input0Tensor.memory().hostData();
        input1Tensor.memory().hostData();

        std::unordered_map<int64_t, void*> variantPack;
        variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
        variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
        variantPack[OUT_UID] = outputTensor.rawDeviceData();

        GpuReferenceGraphExecutor gpuExecutor;
        ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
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

TEST(TestGpuReferenceGraphExecutorDeviceFp32, PointwiseCmpGtExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_0_UID = 10;
    constexpr int64_t IN_1_UID = 11;
    constexpr int64_t OUT_UID = 12;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<TensorAttributes>> tensors;
    for(const auto& [uid, name, type] : {std::tuple{IN_0_UID, "in_0", DataType::FLOAT},
                                         std::tuple{IN_1_UID, "in_1", DataType::FLOAT},
                                         std::tuple{OUT_UID, "out_0", DataType::BOOLEAN}})
    {
        tensors.push_back(CreateTensorAttributesDirect(builder,
                                                       uid,
                                                       name,
                                                       type,
                                                       &strides,
                                                       &dims,
                                                       /*virtual_=*/false,
                                                       TensorValue::NONE,
                                                       /*value=*/0,
                                                       false));
    }

    const auto pointwiseAttrs = CreatePointwiseAttributes(builder,
                                                          PointwiseMode::CMP_GT,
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
    const auto graph = CreateGraphDirect(
        builder, "TestGraph", DataType::FLOAT, DataType::FLOAT, DataType::FLOAT, &tensors, &nodes);
    builder.Finish(graph);

    GpuReferenceGraphExecutor gpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    hipdnn_data_sdk::utilities::Tensor<float> input0Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> input1Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<bool> outputTensor(dims, strides);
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

    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const bool expected = static_cast<float*>(input0Tensor.rawHostData())[i]
                              > static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<bool*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, PointwiseBinarySelectExecutes)
{
    SKIP_IF_NO_DEVICES();

    constexpr int64_t IN_0_UID = 1;
    constexpr int64_t OUT_UID = 2;
    constexpr int64_t IN_1_UID = 3;
    constexpr int64_t MASK_UID = 4;
    const std::vector<int64_t> dims = {2, 3, 4, 4};
    auto strides = generateStrides(dims);

    // The mask broadcasts along every dimension but the channels
    const std::vector<int64_t> maskDims = {1, 3, 1, 1};
    const auto maskStrides = generateStrides(maskDims);

    auto spec = hipdnn_test_sdk::utilities::PointwiseGraphSpec::binary(
        PointwiseMode::BINARY_SELECT, dims, strides, dims, strides, dims, strides);
    spec.thirdInputDims = maskDims;
    spec.thirdInputStrides = maskStrides;
    spec.thirdInputDataType = DataType::BOOLEAN;
    const auto builder = hipdnn_test_sdk::utilities::createPointwiseGraph(spec);

    GpuReferenceGraphExecutor gpuExecutor;
    ASSERT_TRUE(gpuExecutor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));

    hipdnn_data_sdk::utilities::Tensor<float> input0Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> input1Tensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<bool> maskTensor(maskDims, maskStrides);
    hipdnn_data_sdk::utilities::Tensor<float> outputTensor(dims, strides);
    fillWithRandomValues(input0Tensor, -1.0f, 1.0f, 1U);
    fillWithRandomValues(input1Tensor, -1.0f, 1.0f, 2U);
    maskTensor.setHostValue(true, 0, 0, 0, 0);
    maskTensor.setHostValue(false, 0, 1, 0, 0);
    maskTensor.setHostValue(true, 0, 2, 0, 0);
    outputTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    input0Tensor.memory().hostData();
    input1Tensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[IN_0_UID] = input0Tensor.rawDeviceData();
    variantPack[IN_1_UID] = input1Tensor.rawDeviceData();
    variantPack[MASK_UID] = maskTensor.rawDeviceData();
    variantPack[OUT_UID] = outputTensor.rawDeviceData();

    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    outputTensor.markDeviceModified();

    const auto channelCount = static_cast<size_t>(dims[1]);
    const auto spatialSize = static_cast<size_t>(dims[2] * dims[3]);
    for(size_t i = 0; i < outputTensor.elementCount(); ++i)
    {
        const size_t channel = (i / spatialSize) % channelCount;
        const float expected = (channel != 1) ? static_cast<float*>(input0Tensor.rawHostData())[i]
                                              : static_cast<float*>(input1Tensor.rawHostData())[i];
        EXPECT_EQ(expected, static_cast<float*>(outputTensor.rawHostData())[i])
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, RMSNormFwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, RMSNormFwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormGraph(strides, dims);

    std::vector<int64_t> scaleDims(dims);
    scaleDims[0] = 1;
    const auto scaleStrides = hipdnn_data_sdk::utilities::generateStrides(
        scaleDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> yTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(scaleDims, scaleStrides);

    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, 0.5f, 1.5f);
    yTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = xTensor.rawDeviceData();
    variantPack[2] = yTensor.rawDeviceData();
    variantPack[3] = scaleTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    yTensor.markDeviceModified();

    // Validate against CPU reference implementation
    hipdnn_data_sdk::utilities::Tensor<float> refYTensor(dims, strides);
    hipdnn_test_sdk::utilities::CpuFpReferenceRMSNorm::forward(
        xTensor, scaleTensor, refYTensor, 1e-5);

    auto* yHost = static_cast<float*>(yTensor.rawHostData());
    auto* refYHost = static_cast<float*>(refYTensor.rawHostData());
    for(size_t i = 0; i < yTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            yHost[i], refYHost[i], hipdnn_test_sdk::utilities::rmsnorm::getTolerance<float>())
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, RMSNormBwdIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, RMSNormBwdExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);

    const auto builder
        = hipdnn_test_sdk::utilities::createValidRMSNormBwdGraph(strides, dims, true);

    std::vector<int64_t> scaleDims(dims);
    scaleDims[0] = 1;
    const auto scaleStrides = hipdnn_data_sdk::utilities::generateStrides(
        scaleDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    std::vector<int64_t> statDims(dims.size(), 1);
    statDims[0] = dims[0];
    const auto statStrides = hipdnn_data_sdk::utilities::generateStrides(
        statDims, hipdnn_data_sdk::utilities::extractStrideOrder(strides));

    hipdnn_data_sdk::utilities::Tensor<float> dyTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(scaleDims, scaleStrides);
    hipdnn_data_sdk::utilities::Tensor<float> dxTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> dscaleTensor(scaleDims, scaleStrides);
    hipdnn_data_sdk::utilities::Tensor<float> dbiasTensor(scaleDims, scaleStrides);
    hipdnn_data_sdk::utilities::Tensor<float> invRmsTensor(statDims, statStrides);

    fillWithRandomValues(dyTensor, -1.0f, 1.0f);
    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, 0.5f, 1.5f);
    fillWithRandomValues(invRmsTensor, 0.1f, 1.0f);
    dxTensor.fillWithValue(0);
    dscaleTensor.fillWithValue(0);
    dbiasTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    dyTensor.memory().hostData();
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    invRmsTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = dyTensor.rawDeviceData();
    variantPack[2] = xTensor.rawDeviceData();
    variantPack[3] = scaleTensor.rawDeviceData();
    variantPack[4] = dxTensor.rawDeviceData();
    variantPack[5] = dscaleTensor.rawDeviceData();
    variantPack[6] = invRmsTensor.rawDeviceData();
    variantPack[7] = dbiasTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    dxTensor.markDeviceModified();
    dscaleTensor.markDeviceModified();
    dbiasTensor.markDeviceModified();

    // Validate against CPU reference implementation
    hipdnn_data_sdk::utilities::Tensor<float> refDxTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> refDscaleTensor(scaleDims, scaleStrides);
    hipdnn_data_sdk::utilities::Tensor<float> refDbiasTensor(scaleDims, scaleStrides);
    hipdnn_test_sdk::utilities::CpuFpReferenceRMSNorm::backward(dyTensor,
                                                                xTensor,
                                                                scaleTensor,
                                                                invRmsTensor,
                                                                refDxTensor,
                                                                refDscaleTensor,
                                                                &refDbiasTensor);

    auto* dxHost = static_cast<float*>(dxTensor.rawHostData());
    auto* refDxHost = static_cast<float*>(refDxTensor.rawHostData());
    const auto tolerance = hipdnn_test_sdk::utilities::rmsnorm::getTolerance<float>();
    for(size_t i = 0; i < dxTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(dxHost[i], refDxHost[i], tolerance) << "dx mismatch at index " << i;
    }

    auto* dscaleHost = static_cast<float*>(dscaleTensor.rawHostData());
    auto* refDscaleHost = static_cast<float*>(refDscaleTensor.rawHostData());
    auto* dbiasHost = static_cast<float*>(dbiasTensor.rawHostData());
    auto* refDbiasHost = static_cast<float*>(refDbiasTensor.rawHostData());
    for(size_t i = 0; i < dscaleTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(dscaleHost[i], refDscaleHost[i], tolerance) << "dscale mismatch at index " << i;
        EXPECT_NEAR(dbiasHost[i], refDbiasHost[i], tolerance) << "dbias mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, ReductionIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = hipdnn_test_sdk::utilities::createReductionGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ReductionExecutes)
{
    SKIP_IF_NO_DEVICES();

    runReductionExecutorVsCpu<float>({4, 16, 28, 28},
                                     {4, 16, 1, 1},
                                     hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MAX_OP);
}

TEST(TestGpuReferenceGraphExecutorDeviceFp16, ReductionExecutes)
{
    SKIP_IF_NO_DEVICES();

    runReductionExecutorVsCpu<hipdnn_data_sdk::types::half>(
        {4, 16, 28, 28}, {1, 1, 28, 28}, hipdnn_flatbuffers_sdk::data_objects::ReductionMode::MUL);
}

TEST(TestGpuReferenceGraphExecutorDeviceBfp16, ReductionExecutes)
{
    SKIP_IF_NO_DEVICES();

    runReductionExecutorVsCpu<hipdnn_data_sdk::types::bfloat16>(
        {4, 16, 28, 28},
        {1, 16, 1, 28},
        hipdnn_flatbuffers_sdk::data_objects::ReductionMode::NORM2);
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, ReductionWithDoubleComputeTypeExecutes)
{
    SKIP_IF_NO_DEVICES();

    runReductionExecutorVsCpu<float, double>(
        {4, 16, 28, 28}, {4, 16, 1, 1}, hipdnn_flatbuffers_sdk::data_objects::ReductionMode::AVG);
}

TEST(TestGpuReferenceGraphExecutorDevice, BatchnormFwdInfIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDevice, BatchnormFwdInfWithActivationIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder = hipdnn_test_sdk::utilities::createValidBatchnormFwdInferActGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, BatchnormFwdInfExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);
    const std::vector<int64_t> perChannelDims = {1, dims[1], 1, 1};
    const auto perChannelStrides = generateStrides(perChannelDims);

    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph(strides, dims);

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> yTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> biasTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> meanTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> invVarianceTensor(perChannelDims, perChannelStrides);

    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, 0.5f, 1.5f);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f);
    fillWithRandomValues(meanTensor, -0.5f, 0.5f);
    fillWithRandomValues(invVarianceTensor, 0.1f, 1.0f);
    yTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();
    meanTensor.memory().hostData();
    invVarianceTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = xTensor.rawDeviceData();
    variantPack[2] = yTensor.rawDeviceData();
    variantPack[3] = scaleTensor.rawDeviceData();
    variantPack[4] = biasTensor.rawDeviceData();
    variantPack[5] = meanTensor.rawDeviceData();
    variantPack[6] = invVarianceTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    yTensor.markDeviceModified();

    hipdnn_data_sdk::utilities::Tensor<float> refYTensor(dims, strides);
    hipdnn_test_sdk::utilities::CpuFpReferenceBatchnorm::fwdInference(
        xTensor, scaleTensor, biasTensor, meanTensor, invVarianceTensor, refYTensor);

    auto* yHost = static_cast<float*>(yTensor.rawHostData());
    auto* refYHost = static_cast<float*>(refYTensor.rawHostData());
    for(size_t i = 0; i < yTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(yHost[i],
                    refYHost[i],
                    hipdnn_test_sdk::utilities::batchnorm::getToleranceInference<float>())
            << "Mismatch at index " << i;
    }
}

TEST(TestGpuReferenceGraphExecutorDevice, BatchnormFwdInfVarianceIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDevice, BatchnormFwdInfVarianceWithActivationIsApplicable)
{
    SKIP_IF_NO_DEVICES();

    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceActivGraph();

    GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
}

TEST(TestGpuReferenceGraphExecutorDeviceFp32, BatchnormFwdInfVarianceExecutes)
{
    SKIP_IF_NO_DEVICES();

    const std::vector<int64_t> dims = {2, 3, 4, 4};
    const auto strides = generateStrides(dims);
    const std::vector<int64_t> perChannelDims = {1, dims[1], 1, 1};
    const auto perChannelStrides = generateStrides(perChannelDims);

    const auto builder
        = hipdnn_test_sdk::utilities::createValidBatchnormWithVarianceInferenceGraph(strides, dims);

    hipdnn_data_sdk::utilities::Tensor<float> xTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> yTensor(dims, strides);
    hipdnn_data_sdk::utilities::Tensor<float> scaleTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> biasTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> meanTensor(perChannelDims, perChannelStrides);
    hipdnn_data_sdk::utilities::Tensor<float> varianceTensor(perChannelDims, perChannelStrides);

    fillWithRandomValues(xTensor, -1.0f, 1.0f);
    fillWithRandomValues(scaleTensor, 0.5f, 1.5f);
    fillWithRandomValues(biasTensor, -1.0f, 1.0f);
    fillWithRandomValues(meanTensor, -0.5f, 0.5f);
    fillWithRandomValues(varianceTensor, 0.1f, 1.0f);
    yTensor.fillWithValue(0);

    // Single non-const access to trigger migration as, despite a comment claiming otherwise, MigratableMemory cannot migrate via a const access
    xTensor.memory().hostData();
    scaleTensor.memory().hostData();
    biasTensor.memory().hostData();
    meanTensor.memory().hostData();
    varianceTensor.memory().hostData();

    std::unordered_map<int64_t, void*> variantPack;
    variantPack[1] = xTensor.rawDeviceData();
    variantPack[2] = yTensor.rawDeviceData();
    variantPack[3] = scaleTensor.rawDeviceData();
    variantPack[4] = biasTensor.rawDeviceData();
    variantPack[5] = meanTensor.rawDeviceData();
    variantPack[6] = varianceTensor.rawDeviceData();

    GpuReferenceGraphExecutor gpuExecutor;
    gpuExecutor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
    yTensor.markDeviceModified();

    hipdnn_data_sdk::utilities::Tensor<float> refYTensor(dims, strides);
    hipdnn_test_sdk::utilities::CpuFpReferenceBatchnorm::fwdInferenceWithVariance(
        xTensor, scaleTensor, biasTensor, meanTensor, varianceTensor, refYTensor, 1e-5);

    auto* yHost = static_cast<float*>(yTensor.rawHostData());
    auto* refYHost = static_cast<float*>(refYTensor.rawHostData());
    for(size_t i = 0; i < yTensor.elementCount(); ++i)
    {
        EXPECT_NEAR(
            yHost[i],
            refYHost[i],
            hipdnn_test_sdk::utilities::batchnorm::getToleranceInferenceWithVariance<float>())
            << "Mismatch at index " << i;
    }
}
