// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// WORKAROUND_ISSUE_16023: MIOpen keys a packed activation problem on its shape fields run
// together, so {8, 768} and {68, 9} share one key and the second problem can run the first
// problem's cached kernel and write past its output. The provider runs every standalone unary
// activation as one {1, 1, 1, N} view, whose key is unique per element count; this test is the
// end-to-end guard for that view and is deleted with the workaround.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;

namespace
{

class IntegrationGpuUnaryActivationCollision
    : public ::testing::TestWithParam<hipdnn_frontend::PointwiseMode>
{
protected:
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

    hipdnnHandle_t _handle = nullptr;
    hipStream_t _stream = nullptr;
};

float expectedActivation(hipdnn_frontend::PointwiseMode mode, float x)
{
    switch(mode)
    {
    case hipdnn_frontend::PointwiseMode::SIGMOID_FWD:
        return 1.0f / (1.0f + std::exp(-x));
    case hipdnn_frontend::PointwiseMode::TANH_FWD:
        return std::tanh(x);
    default:
        return std::max(x, 0.0f);
    }
}

void buildUnaryGraph(hipdnnHandle_t handle,
                     hipdnn_frontend::PointwiseMode mode,
                     const std::vector<int64_t>& dims,
                     const std::vector<int64_t>& strides,
                     Graph& graph,
                     int64_t& xUid,
                     int64_t& yUid)
{
    graph.set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    graph.set_preferred_engine_id_ext(MIOPEN_ENGINE_NAME);

    const auto x = std::make_shared<TensorAttributes>();
    x->set_dim(dims).set_stride(strides).set_data_type(DataType::FLOAT);

    PointwiseAttributes pwAttrs;
    pwAttrs.set_mode(mode);

    const auto y = graph.pointwise(x, pwAttrs);
    y->set_output(true);

    const auto result = graph.build(handle);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

    xUid = x->get_uid();
    yUid = y->get_uid();
}

} // namespace

TEST_P(IntegrationGpuUnaryActivationCollision, GuardElementsIntactAfterCollidingShape)
{
    constexpr size_t FIRST_COUNT = 8UL * 768UL;
    constexpr size_t SECOND_COUNT = 68UL * 9UL;
    constexpr float GUARD_SENTINEL = -999.0f;

    const auto mode = GetParam();

    // Graph 1: prime MIOpen's invoker cache for {8, 768}.
    Graph graph1;
    int64_t x1Uid = 0;
    int64_t y1Uid = 0;
    ASSERT_NO_FATAL_FAILURE(
        buildUnaryGraph(_handle, mode, {8, 768}, {768, 1}, graph1, x1Uid, y1Uid));

    int64_t workspaceSize1 = 0;
    auto result = graph1.get_workspace_size(workspaceSize1);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    const Workspace<> workspace1(static_cast<size_t>(workspaceSize1));

    const Workspace<> x1(FIRST_COUNT * sizeof(float));
    const Workspace<> y1(FIRST_COUNT * sizeof(float));
    const std::vector<float> hostX1(FIRST_COUNT, 1.0f);
    ASSERT_EQ(
        hipMemcpy(x1.get(), hostX1.data(), FIRST_COUNT * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    std::unordered_map<int64_t, void*> variantPack1 = {{x1Uid, x1.get()}, {y1Uid, y1.get()}};
    result = graph1.execute(_handle, variantPack1, workspace1.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

    // Graph 2: run colliding shape {68, 9} on the same handle with over-sized buffers
    // and sentinel guard elements past SECOND_COUNT.
    Graph graph2;
    int64_t x2Uid = 0;
    int64_t y2Uid = 0;
    ASSERT_NO_FATAL_FAILURE(buildUnaryGraph(_handle, mode, {68, 9}, {9, 1}, graph2, x2Uid, y2Uid));

    int64_t workspaceSize2 = 0;
    result = graph2.get_workspace_size(workspaceSize2);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    const Workspace<> workspace2(static_cast<size_t>(workspaceSize2));

    const Workspace<> x2(FIRST_COUNT * sizeof(float));
    const Workspace<> y2(FIRST_COUNT * sizeof(float));

    std::vector<float> hostX2(FIRST_COUNT, 0.0f);
    for(size_t i = 0; i < SECOND_COUNT; ++i)
    {
        hostX2[i] = (i % 2 == 0) ? -1.0f : 2.0f;
    }
    ASSERT_EQ(
        hipMemcpy(x2.get(), hostX2.data(), FIRST_COUNT * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    const std::vector<float> hostY2Init(FIRST_COUNT, GUARD_SENTINEL);
    ASSERT_EQ(
        hipMemcpy(y2.get(), hostY2Init.data(), FIRST_COUNT * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    std::unordered_map<int64_t, void*> variantPack2 = {{x2Uid, x2.get()}, {y2Uid, y2.get()}};
    result = graph2.execute(_handle, variantPack2, workspace2.get());
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);

    std::vector<float> hostY2(FIRST_COUNT);
    ASSERT_EQ(
        hipMemcpy(hostY2.data(), y2.get(), FIRST_COUNT * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);

    for(size_t i = 0; i < SECOND_COUNT; ++i)
    {
        const float expected = expectedActivation(mode, hostX2[i]);
        ASSERT_NEAR(hostY2[i], expected, 1e-5f) << "at output index " << i;
    }
    for(size_t i = SECOND_COUNT; i < FIRST_COUNT; ++i)
    {
        ASSERT_EQ(hostY2[i], GUARD_SENTINEL) << "guard overwritten at index " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(Full,
                         IntegrationGpuUnaryActivationCollision,
                         ::testing::Values(hipdnn_frontend::PointwiseMode::RELU_FWD,
                                           hipdnn_frontend::PointwiseMode::SIGMOID_FWD,
                                           hipdnn_frontend::PointwiseMode::TANH_FWD),
                         [](const ::testing::TestParamInfo<hipdnn_frontend::PointwiseMode>& info) {
                             switch(info.param)
                             {
                             case hipdnn_frontend::PointwiseMode::RELU_FWD:
                                 return std::string{"ReluFwd"};
                             case hipdnn_frontend::PointwiseMode::SIGMOID_FWD:
                                 return std::string{"SigmoidFwd"};
                             default:
                                 return std::string{"TanhFwd"};
                             }
                         });
