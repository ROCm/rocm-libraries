// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;
namespace conv = hipdnn_test_sdk::utilities::conv;

namespace
{

// Loads only the MIOpen plugin, so every ranked engine comes from the MIOpen provider.
class IntegrationGpuTensorAlignmentFp32 : public ::testing::Test
{
protected:
    hipdnnHandle_t _handle = nullptr;
    hipStream_t _stream = nullptr;

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();

        ASSERT_EQ(hipInit(0), hipSuccess);

        const auto pluginPath = std::filesystem::weakly_canonical(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
        const std::string pluginPathStr = pluginPath.string();
        const std::array<const char*, 1> paths = {pluginPathStr.c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);

        ASSERT_EQ(hipdnnCreate(&_handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamCreate(&_stream), hipSuccess);
        ASSERT_EQ(hipdnnSetStream(_handle, _stream), HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            EXPECT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
        }
        if(_stream != nullptr)
        {
            EXPECT_EQ(hipStreamDestroy(_stream), hipSuccess);
        }
    }
};

struct ConvFwdGraph
{
    Graph graph;
    std::shared_ptr<TensorAttributes> x;
    std::shared_ptr<TensorAttributes> w;
    std::shared_ptr<TensorAttributes> y;
};

// fp32 2D forward convolution, NCHW, 3x3 kernel with padding 1: a graph the default MIOpen
// engine serves. Every tensor declares `alignment` bytes.
ConvFwdGraph makeConvFwdGraph(int64_t alignment)
{
    ConvFwdGraph result;
    result.graph.set_name("IntegrationGpuTensorAlignment");
    result.graph.set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const std::vector<int64_t> xDims = {2, 4, 8, 8};
    const std::vector<int64_t> wDims = {4, 4, 3, 3};
    result.x = std::make_shared<TensorAttributes>(
        makeTensorAttributes("x", DataType::FLOAT, xDims, generateStrides(xDims)));
    result.w = std::make_shared<TensorAttributes>(
        makeTensorAttributes("w", DataType::FLOAT, wDims, generateStrides(wDims)));
    result.x->set_alignment(alignment);
    result.w->set_alignment(alignment);

    ConvFpropAttributes convAttrs;
    convAttrs.set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1});
    result.y = result.graph.conv_fprop(result.x, result.w, convAttrs);
    result.y->set_output(true).set_data_type(DataType::FLOAT).set_alignment(alignment);
    return result;
}

} // namespace

// MIOpen pools channels-last tensors by transposing them to channels-first, and those transposes
// access the caller's buffers with vector loads of up to 16 bytes. A channels-last graph at
// element-size alignment therefore must not reach a plan even though the channels-first path serves
// the same alignment.
TEST_F(IntegrationGpuTensorAlignmentFp32, ChannelsLastPoolingAtElementSizeIsDeclined)
{
    Graph graph;
    graph.set_name("IntegrationGpuTensorAlignmentChannelsLast")
        .set_compute_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_io_data_type(DataType::FLOAT);

    const std::vector<int64_t> xDims = {2, 4, 8, 8};
    const std::vector<int64_t> xStrides = generateStrides(xDims, strideOrderNhwc(xDims.size()));
    const auto x = std::make_shared<TensorAttributes>(
        makeTensorAttributes("x", DataType::FLOAT, xDims, xStrides));
    x->set_alignment(4);

    ResampleFwdAttributes poolAttrs;
    poolAttrs.set_resample_mode(ResampleMode::MAXPOOL)
        .set_padding_mode(PaddingMode::NEG_INF_PAD)
        .set_window({3, 3})
        .set_stride({2, 2})
        .set_pre_padding({0, 0})
        .set_post_padding({0, 0});
    const auto y = graph.resample_fwd(x, poolAttrs);
    y->set_output(true).set_data_type(DataType::FLOAT).set_alignment(4);

    ASSERT_EQ(graph.validate().code, ErrorCode::OK);
    ASSERT_EQ(graph.build_operation_graph(_handle).code, ErrorCode::OK);
    std::vector<int64_t> engineIds;
    EXPECT_EQ(graph.get_ranked_engine_ids(engineIds).code, ErrorCode::GRAPH_NOT_SUPPORTED);
    EXPECT_TRUE(engineIds.empty());
    EXPECT_EQ(graph.build(_handle).code, ErrorCode::GRAPH_NOT_SUPPORTED);
}

TEST_F(IntegrationGpuTensorAlignmentFp32, ConvFwdOffsetFourMatchesCpuReference)
{
    constexpr size_t OFFSET_BYTES = 4;

    auto conv = makeConvFwdGraph(4);
    auto result = conv.graph.build(_handle);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    Tensor<float> xCpu(conv.x->get_dim(), conv.x->get_stride());
    Tensor<float> wCpu(conv.w->get_dim(), conv.w->get_stride());
    Tensor<float> yCpu(conv.y->get_dim(), conv.y->get_stride());
    Tensor<float> yGpuHost(conv.y->get_dim(), conv.y->get_stride());
    xCpu.fillWithRandomValues(-1.0f, 1.0f, 42);
    wCpu.fillWithRandomValues(-1.0f, 1.0f, 42);
    yCpu.fillWithSentinelValue();
    yGpuHost.fillWithSentinelValue();

    const size_t xBytes = xCpu.elementSpace() * sizeof(float);
    const size_t wBytes = wCpu.elementSpace() * sizeof(float);
    const size_t yBytes = yCpu.elementSpace() * sizeof(float);

    const Workspace<> xDev(xBytes + OFFSET_BYTES);
    const Workspace<> wDev(wBytes + OFFSET_BYTES);
    const Workspace<> yDev(yBytes + OFFSET_BYTES);
    void* const xPtr = static_cast<char*>(xDev.get()) + OFFSET_BYTES;
    void* const wPtr = static_cast<char*>(wDev.get()) + OFFSET_BYTES;
    void* const yPtr = static_cast<char*>(yDev.get()) + OFFSET_BYTES;
    ASSERT_EQ(reinterpret_cast<uintptr_t>(xPtr) % 16, OFFSET_BYTES);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(wPtr) % 16, OFFSET_BYTES);
    ASSERT_EQ(reinterpret_cast<uintptr_t>(yPtr) % 16, OFFSET_BYTES);

    ASSERT_EQ(hipMemcpy(xPtr, xCpu.rawHostData(), xBytes, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(wPtr, wCpu.rawHostData(), wBytes, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(yPtr, yGpuHost.rawHostData(), yBytes, hipMemcpyHostToDevice), hipSuccess);

    int64_t workspaceSize = 0;
    result = conv.graph.get_workspace_size(workspaceSize);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_GE(workspaceSize, 0);
    const Workspace<> executeWorkspace(static_cast<size_t>(workspaceSize));

    std::unordered_map<int64_t, void*> devicePack
        = {{conv.x->get_uid(), xPtr}, {conv.w->get_uid(), wPtr}, {conv.y->get_uid(), yPtr}};
    result = conv.graph.execute(_handle, devicePack, executeWorkspace.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

    ASSERT_EQ(hipMemcpy(yGpuHost.rawHostData(), yPtr, yBytes, hipMemcpyDeviceToHost), hipSuccess);
    yGpuHost.markHostModified();

    auto [serializedGraph, serializeError] = conv.graph.to_binary();
    ASSERT_EQ(serializeError.code, ErrorCode::OK) << serializeError.err_msg;
    const std::unordered_map<int64_t, void*> hostPack = {{conv.x->get_uid(), xCpu.rawHostData()},
                                                         {conv.w->get_uid(), wCpu.rawHostData()},
                                                         {conv.y->get_uid(), yCpu.rawHostData()}};
    hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor().execute(
        serializedGraph.data(), serializedGraph.size(), hostPack);

    const auto validator = hipdnn_test_sdk::utilities::createAllCloseValidator(
        hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
        conv::getToleranceFwd<float>(),
        conv::getRelativeToleranceFwd<float>());
    EXPECT_TRUE(validator->allClose(yCpu, yGpuHost));
}

// A ragged tensor is declined by every plan builder, so no engine is applicable. The same graph
// without the ragged tensor is the positive control: it is served, so the decline below comes from
// the ragged tensor and not from the graph or the environment.
TEST_F(IntegrationGpuTensorAlignmentFp32, RaggedConvFwdIsDeclined)
{
    auto control = makeConvFwdGraph(16);
    auto controlResult = control.graph.build_operation_graph(_handle);
    ASSERT_EQ(controlResult.code, ErrorCode::OK) << controlResult.err_msg;
    std::vector<int64_t> controlEngineIds;
    controlResult = control.graph.get_ranked_engine_ids(controlEngineIds);
    ASSERT_EQ(controlResult.code, ErrorCode::OK) << controlResult.err_msg;
    ASSERT_FALSE(controlEngineIds.empty());

    auto conv = makeConvFwdGraph(16);

    const std::vector<int64_t> raggedDims = {2, 1, 1, 1};
    const auto raggedOffset = std::make_shared<TensorAttributes>(makeTensorAttributes(
        "raggedOffset", DataType::INT64, raggedDims, std::vector<int64_t>{1, 1, 1, 1}));
    conv.x->set_ragged_offset(raggedOffset);

    auto result = conv.graph.validate();
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    result = conv.graph.build_operation_graph(_handle);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    std::vector<int64_t> engineIds;
    EXPECT_EQ(conv.graph.get_ranked_engine_ids(engineIds).code, ErrorCode::GRAPH_NOT_SUPPORTED);
    EXPECT_TRUE(engineIds.empty());
    EXPECT_EQ(conv.graph.build(_handle).code, ErrorCode::GRAPH_NOT_SUPPORTED);
}
