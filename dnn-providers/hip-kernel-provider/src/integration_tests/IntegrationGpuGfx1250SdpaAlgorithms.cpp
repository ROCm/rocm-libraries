// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>

#include "IntegrationGraphVerificationHarness.hpp"
#include "engines/gfx1250_sdpa_engine/AlgorithmEngine.hpp"

namespace hip_kernel_provider
{
namespace
{
using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hipdnn_data_sdk::utilities;
using namespace hipdnn_test_sdk::utilities;
using namespace test_utilities;

using gfx1250_sdpa_engine::GROUPED_BACKWARD_ENGINE_NAME;
using gfx1250_sdpa_engine::SPLIT_KV_ENGINE_NAME;

constexpr int64_t BATCH = 2;
constexpr int64_t QUERY_HEADS = 4;
constexpr int64_t KV_HEADS = 2;
constexpr int64_t HEAD_DIM = 64;
constexpr float SCALE = 0.125f; // 1 / sqrt(HEAD_DIM)

constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;
constexpr int64_t DO_UID = 5;
constexpr int64_t STATS_UID = 6;

enum class WorkspaceMode
{
    Default,
    Zero,
};

std::shared_ptr<TensorAttributes> makeTensor(int64_t uid,
                                            const char* name,
                                            DataType dtype,
                                            const std::vector<int64_t>& dims)
{
    auto tensor = std::make_shared<TensorAttributes>();
    tensor->set_uid(uid)
        .set_name(name)
        .set_data_type(dtype)
        .set_dim(dims)
        .set_stride(generateStrides(dims));
    return tensor;
}

void setOutput(const std::shared_ptr<TensorAttributes>& tensor,
               DataType dtype,
               const std::vector<int64_t>& dims)
{
    tensor->set_output(true).set_data_type(dtype).set_dim(dims).set_stride(generateStrides(dims));
}

struct CapturedGraph
{
    hipGraph_t graph = nullptr;
    hipGraphExec_t executable = nullptr;

    ~CapturedGraph()
    {
        if(executable != nullptr)
        {
            EXPECT_EQ(hipGraphExecDestroy(executable), hipSuccess);
        }
        if(graph != nullptr)
        {
            EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
        }
    }
};

class NativeSdpaVerification : public IntegrationGraphVerificationHarness<float, WorkspaceMode>
{
protected:
    void SetUp() override
    {
        IntegrationGraphVerificationHarness::SetUp();
        if(HasFatalFailure() || IsSkipped())
        {
            return;
        }
        const auto arch = hip_kernel_provider_common::getDeviceString(stream());
        if(arch != "gfx1250")
        {
            GTEST_SKIP() << "Native gfx1250 SDPA requires gfx1250; found " << arch;
        }
    }

    void initializeBundle(const Graph&, GraphTensorBundle& bundle, unsigned int seed) override
    {
        // Different operands must not have identical data (e.g. K and V).
        for(const auto& [uid, tensor] : bundle.tensors)
        {
            tensor->fillTensorWithRandomValues(-1.0f, 1.0f, seed + static_cast<unsigned int>(uid));
        }
    }

    void buildPinnedPlan(Graph& graph, const char* engine)
    {
        SCOPED_TRACE(engine);
        auto result = graph.validate();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_operation_graph(_handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const auto engineId = engineNameToId(engine);
        std::vector<int64_t> ranked;
        result = graph.get_ranked_engine_ids(ranked);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_NE(std::find(ranked.begin(), ranked.end(), engineId), ranked.end())
            << "The source-built engine declined its required gfx1250 test shape";

        std::vector<KnobSetting> knobs;
        if(GetParam() == WorkspaceMode::Zero)
        {
            knobs.emplace_back(hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME, int64_t{0});
        }
        result = graph.create_execution_plan_ext(engineId, knobs);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.check_support();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_plans();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    }

    void compareWithReference(VerificationRun& run, Graph& graph)
    {
        auto [serializedGraph, error] = graph.to_binary();
        ASSERT_TRUE(error.is_good()) << error.get_message();
        executeCpuReferenceGraph(
            serializedGraph.data(), serializedGraph.size(), run.cpuBundle.toHostVariantPack());
        for(const auto& output : run.outputs)
        {
            auto& actual = run.gpuBundle.getTensor(output.uid);
            actual.markDeviceModified();
            EXPECT_TRUE(output.validator->allClose(run.cpuBundle.getTensor(output.uid), actual))
                << "Mismatch in " << output.name << " (UID " << output.uid << ')';
        }
    }

    void verifyEagerAndReplay(Graph& graph,
                              GraphVerificationContext& context,
                              int64_t fallbackWorkspace = 0)
    {
        int64_t bytes = -1;
        auto result = graph.get_workspace_size(bytes);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        if(GetParam() == WorkspaceMode::Zero)
        {
            ASSERT_EQ(bytes, 0);
        }
        else
        {
            ASSERT_GT(bytes, fallbackWorkspace);
        }
        Workspace workspace(static_cast<size_t>(bytes)); // nullptr for the zero-cap case
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, 17, run));
        run.gpuBundle.sentinelFillOutputTensors();
        auto pack = run.gpuBundle.toDeviceVariantPack();
        {
            SCOPED_TRACE("eager execute");
            result = graph.execute(_handle, pack, workspace.get());
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, graph));
        }

        CapturedGraph capture;
        ASSERT_EQ(hipStreamBeginCapture(stream(), hipStreamCaptureModeThreadLocal), hipSuccess);
        result = graph.execute(_handle, pack, workspace.get());
        // End the capture even if submitting the pinned plan failed.
        const auto endStatus = hipStreamEndCapture(stream(), &capture.graph);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(endStatus, hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0),
                  hipSuccess);

        // Replay with updated operands in the same allocations, not the eager run's data.
        for(const auto seed : {71u, 113u})
        {
            SCOPED_TRACE(::testing::Message() << "capture replay, seed " << seed);
            initializeBundle(graph, run.cpuBundle, seed);
            initializeBundle(graph, run.gpuBundle, seed);
            run.gpuBundle.sentinelFillOutputTensors();
            ASSERT_TRUE(run.gpuBundle.toDeviceVariantPack() == pack);
            ASSERT_EQ(hipGraphLaunch(capture.executable, stream()), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, graph));
        }
    }
};

using IntegrationGpuGfx1250SdpaSplitKv = NativeSdpaVerification;

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, OutputAndStatsMatchCpuThroughCapture)
{
    // This odd KV tail exercises split and merge by default; the zero cap uses a single pass.
    constexpr auto DTYPE = DataType::BFLOAT16;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, 3, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 1031, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, 3, 1};
    Graph graph;
    graph.set_io_data_type(DTYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
    SdpaAttributes attributes;
    attributes.set_attn_scale(SCALE)
        .set_diagonal_alignment(DiagonalAlignment::BOTTOM_RIGHT)
        .set_diagonal_band_right_bound(0)
        .set_generate_stats(true);
    auto [o, stats] = graph.sdpa(q, k, v, attributes);
    o->set_name("O");
    stats->set_name("Stats");
    setOutput(o, DTYPE, qDims);
    setOutput(stats, DataType::FLOAT, statsDims);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, SPLIT_KV_ENGINE_NAME));

    GraphVerificationContext context(graph);
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, o, 3e-3f, 1e-2f));
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, stats, 2e-4f, 1e-5f));
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

class IntegrationGpuGfx1250SdpaGroupedBackward : public NativeSdpaVerification
{
protected:
    void initializeBundle(const Graph& graph, GraphTensorBundle& bundle, unsigned int seed) override
    {
        NativeSdpaVerification::initializeBundle(graph, bundle, seed);
        const auto view = [&bundle](int64_t uid) {
            auto& tensor = bundle.getTensor(uid);
            return ShallowTensor<float>(tensor.rawHostData(), tensor.dims(), tensor.strides());
        };
        auto o = view(O_UID);
        auto stats = view(STATS_UID);
        // Each backward run receives real saved O and natural-log LSE from an independent
        // CPU forward, rather than arbitrary saved state or output from another GPU engine.
        CpuFpReferenceSdpa::forward<float, float, float, float, double>(
            view(Q_UID),
            view(K_UID),
            view(V_UID),
            o,
            SdpaFwdOptions<double>{}.setScale(SCALE).setLse(&stats));
        bundle.getTensor(O_UID).markHostModified();
        bundle.getTensor(STATS_UID).markHostModified();
    }
};

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, AllGradientsMatchCpuThroughCapture)
{
    constexpr int64_t SEQ_Q = 17;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, SEQ_Q, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 67, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, SEQ_Q, 1};
    constexpr auto DTYPE = DataType::FLOAT;
    Graph graph;
    graph.set_io_data_type(DTYPE).set_intermediate_data_type(DTYPE).set_compute_data_type(DTYPE);
    auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
    auto o = makeTensor(O_UID, "O", DTYPE, qDims);
    auto dO = makeTensor(DO_UID, "dO", DTYPE, qDims);
    auto stats = makeTensor(STATS_UID, "Stats", DTYPE, statsDims);
    SdpaBackwardAttributes attributes;
    attributes.set_attn_scale(SCALE);
    auto [dq, dk, dv] = graph.sdpa_backward(q, k, v, o, dO, stats, attributes);
    dq->set_name("dQ");
    dk->set_name("dK");
    dv->set_name("dV");
    setOutput(dq, DTYPE, qDims);
    setOutput(dk, DTYPE, kvDims);
    setOutput(dv, DTYPE, kvDims);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, GROUPED_BACKWARD_ENGINE_NAME));

    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-4f));
    }
    // The grouped rocBLAS plan must actually have been selected with the default cap:
    // neither the scalar nor the one-float-per-query row-Delta fallback is sufficient.
    constexpr int64_t DELTA_WORKSPACE
        = BATCH * QUERY_HEADS * SEQ_Q * sizeof(float) + alignof(float) - 1;
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context, DELTA_WORKSPACE));
}

auto workspaceModeName(const ::testing::TestParamInfo<WorkspaceMode>& info)
{
    return info.param == WorkspaceMode::Zero ? "ZeroWorkspace" : "DefaultWorkspace";
}

INSTANTIATE_TEST_SUITE_P(Native,
                         IntegrationGpuGfx1250SdpaSplitKv,
                         ::testing::Values(WorkspaceMode::Default, WorkspaceMode::Zero),
                         workspaceModeName);

INSTANTIATE_TEST_SUITE_P(Native,
                         IntegrationGpuGfx1250SdpaGroupedBackward,
                         ::testing::Values(WorkspaceMode::Default, WorkspaceMode::Zero),
                         workspaceModeName);

} // namespace
} // namespace hip_kernel_provider
