// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hip_kernel_provider_common/HipDeviceUtils.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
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
constexpr int64_t BIAS_UID = 10;
constexpr int64_t DBIAS_UID = 11;

enum class WorkspaceMode
{
    DEFAULT,
    ZERO,
};

std::shared_ptr<TensorAttributes>
    makeTensor(int64_t uid, const char* name, DataType dtype, const std::vector<int64_t>& dims)
{
    auto tensor = std::make_shared<TensorAttributes>();
    tensor->set_uid(uid).set_name(name).set_data_type(dtype).set_dim(dims).set_stride(
        generateStrides(dims));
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

    void initializeBundle(const Graph& /*graph*/,
                          GraphTensorBundle& bundle,
                          unsigned int seed) override
    {
        // Different operands must not have identical data (e.g. K and V).
        for(const auto& [uid, tensor] : bundle.tensors)
        {
            tensor->fillTensorWithRandomValues(-1.0f, 1.0f, seed + static_cast<unsigned int>(uid));
        }
    }

    void buildPinnedPlan(Graph& graph, const char* engine, hipdnnHandle_t handleOverride = nullptr)
    {
        SCOPED_TRACE(engine);
        auto result = graph.validate();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_operation_graph(handleOverride != nullptr ? handleOverride : _handle);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;

        const auto engineId = engineNameToId(engine);
        std::vector<int64_t> ranked;
        result = graph.get_ranked_engine_ids(ranked);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_NE(std::find(ranked.begin(), ranked.end(), engineId), ranked.end())
            << "The source-built engine declined its required gfx1250 test shape";

        result = graph.create_execution_plan_ext(engineId, {});
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.check_support();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_plans();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    }

    virtual void compareWithReference(VerificationRun& run, const Graph& graph)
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
                              int64_t fallbackWorkspace = 0,
                              const Graph* referenceGraph = nullptr,
                              hipdnnHandle_t executionHandle = nullptr)
    {
        const auto& reference = referenceGraph == nullptr ? graph : *referenceGraph;
        const auto handle = executionHandle == nullptr ? _handle : executionHandle;
        int64_t bytes = -1;
        auto result = graph.get_workspace_size(bytes);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        if(GetParam() == WorkspaceMode::ZERO)
        {
            ASSERT_EQ(bytes, 0);
        }
        else
        {
            ASSERT_GT(bytes, fallbackWorkspace);
        }
        const Workspace workspace(static_cast<size_t>(bytes)); // nullptr for the zero-cap case
        VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, 17, run));
        if(bytes != 0)
        {
            ASSERT_EQ(hipMemsetAsync(workspace.get(), 0x3c, static_cast<size_t>(bytes), stream()),
                      hipSuccess);
        }
        run.gpuBundle.sentinelFillOutputTensors();
        auto pack = run.gpuBundle.toDeviceVariantPack();
        // Capture the first execute of the fresh/restored plan under global mode with no prior
        // eager warmup so lazy allocations/loads inside execute() are caught.
        CapturedGraph capture;
        ASSERT_EQ(hipStreamBeginCapture(stream(), hipStreamCaptureModeGlobal), hipSuccess);
        result = graph.execute(handle, pack, workspace.get());
        // End the capture even if submitting the pinned plan failed.
        const auto endStatus = hipStreamEndCapture(stream(), &capture.graph);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_EQ(endStatus, hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0),
                  hipSuccess);
        {
            SCOPED_TRACE("first-execute global capture launch");
            ASSERT_EQ(hipGraphLaunch(capture.executable, stream()), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, reference));
        }

        // Replay with updated operands in the same allocations, not the initial run's data.
        for(const auto seed : {71u, 113u})
        {
            SCOPED_TRACE(::testing::Message() << "capture replay, seed " << seed);
            initializeBundle(reference, run.cpuBundle, seed);
            initializeBundle(reference, run.gpuBundle, seed);
            run.gpuBundle.sentinelFillOutputTensors();
            ASSERT_TRUE(run.gpuBundle.toDeviceVariantPack() == pack);
            if(bytes != 0)
            {
                ASSERT_EQ(hipMemsetAsync(workspace.get(),
                                         static_cast<int>(seed),
                                         static_cast<size_t>(bytes),
                                         stream()),
                          hipSuccess);
            }
            ASSERT_EQ(hipGraphLaunch(capture.executable, stream()), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, reference));
        }

        {
            SCOPED_TRACE("eager execute");
            initializeBundle(reference, run.cpuBundle, 137u);
            initializeBundle(reference, run.gpuBundle, 137u);
            run.gpuBundle.sentinelFillOutputTensors();
            pack = run.gpuBundle.toDeviceVariantPack();
            if(bytes != 0)
            {
                ASSERT_EQ(
                    hipMemsetAsync(workspace.get(), 0x5a, static_cast<size_t>(bytes), stream()),
                    hipSuccess);
            }
            result = graph.execute(handle, pack, workspace.get());
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, reference));
        }
    }

#ifdef HKP_TEST_GFX1250_SPLIT_PLAN_SERIALIZATION
    void verifySavedPlan(Graph& source, GraphVerificationContext& context, int64_t workspace)
    {
        for(const bool planOnly : {false, true})
        {
            SCOPED_TRACE(planOnly ? "plan only" : "graph and plan");
            auto [bytes, saved] = planOnly ? source.to_compiled_plan_binary() : source.to_binary();
            ASSERT_TRUE(saved.is_good()) << saved.get_message();
            hipdnnHandle_t handle = nullptr;
            ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
            const std::unique_ptr<std::remove_pointer_t<hipdnnHandle_t>, decltype(&hipdnnDestroy)>
                fresh(handle, hipdnnDestroy);
            ASSERT_EQ(hipdnnSetStream(handle, stream()), HIPDNN_STATUS_SUCCESS);
            Graph restored;
            const auto loaded = planOnly ? restored.from_compiled_plan_binary(handle, bytes)
                                         : restored.from_binary(handle, bytes);
            ASSERT_TRUE(loaded.is_good()) << loaded.get_message();
            int64_t size = 0;
            const auto sized = restored.get_workspace_size(size);
            ASSERT_TRUE(sized.is_good()) << sized.get_message();
            ASSERT_EQ(size, workspace);
            ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(restored, context, 0, &source, handle));
        }
    }
#endif
};

using IntegrationGpuGfx1250SdpaSplitKv = NativeSdpaVerification;

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, OutputAndStatsMatchCpuThroughCapture)
{
    // This odd KV tail exercises split and merge with default workspace.
    constexpr auto DTYPE = DataType::BFLOAT16;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, 3, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 1031, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, 3, 1};
    Graph graph;
    graph.set_io_data_type(DTYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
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

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, DenseDecodeMatchesCpuThroughCapture)
{
    constexpr auto DTYPE = DataType::BFLOAT16;
    constexpr int64_t H = 32;
    constexpr int64_t HK = 8;
    constexpr int64_t KV = 2048;
    constexpr int64_t D = 128;
    const std::vector<int64_t> qDims{1, H, 1, D};
    const std::vector<int64_t> kvDims{1, HK, KV, D};
    Graph graph;
    graph.set_io_data_type(DTYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
    k->set_stride({KV * HK * D, D, HK * D, 1});
    v->set_stride(k->get_stride());
    auto [o, stats] = graph.sdpa(
        q,
        k,
        v,
        SdpaAttributes().set_attn_scale(1.0F / std::sqrt(float(D))).set_generate_stats(true));
    setOutput(o, DTYPE, qDims);
    setOutput(stats, DataType::FLOAT, {1, H, 1, 1});
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, SPLIT_KV_ENGINE_NAME));
    int64_t bytes = -1;
    const auto result = graph.get_workspace_size(bytes);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_GT(bytes, 0);
    GraphVerificationContext context(graph);
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, o, 3e-3f, 1e-2f));
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, stats, 2e-4f, 1e-5f));
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, FirstExecuteCapturesGloballyWithoutWarmup)
{
    constexpr auto DTYPE = DataType::BFLOAT16;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, 3, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 1031, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, 3, 1};
    Graph graph;
    graph.set_io_data_type(DTYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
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

    int64_t bytes = -1;
    auto result = graph.get_workspace_size(bytes);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_GT(bytes, 0);

    const Workspace workspace(static_cast<size_t>(bytes));
    GraphVerificationContext context(graph);
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, o, 3e-3f, 1e-2f));
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, stats, 2e-4f, 1e-5f));
    VerificationRun run;
    ASSERT_NO_FATAL_FAILURE(prepareVerification(context, 41, run));
    if(bytes != 0)
    {
        ASSERT_EQ(hipMemsetAsync(workspace.get(), 0x3c, static_cast<size_t>(bytes), stream()),
                  hipSuccess);
    }
    run.gpuBundle.sentinelFillOutputTensors();
    auto pack = run.gpuBundle.toDeviceVariantPack();

    // Capture the first execute of a fresh plan under global mode with no prior eager run.
    CapturedGraph capture;
    ASSERT_EQ(hipStreamBeginCapture(stream(), hipStreamCaptureModeGlobal), hipSuccess);
    result = graph.execute(_handle, pack, workspace.get());
    const auto endStatus = hipStreamEndCapture(stream(), &capture.graph);
    ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    ASSERT_EQ(endStatus, hipSuccess);
    ASSERT_EQ(hipGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_EQ(hipGraphLaunch(capture.executable, stream()), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(compareWithReference(run, graph));
}

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, ConcurrentCapturedGraphReplayAcrossIndependentStreams)
{
    constexpr auto DTYPE = DataType::BFLOAT16;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, 3, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 1031, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, 3, 1};

    struct StreamCase
    {
        hipStream_t stream = nullptr;
        hipdnnHandle_t handle = nullptr;
        Graph graph;
        std::unique_ptr<GraphVerificationContext> context;
        VerificationRun run;
        std::unique_ptr<Workspace<>> workspace;
        CapturedGraph capture;
        ~StreamCase()
        {
            if(handle != nullptr)
            {
                hipdnnDestroy(handle);
            }
            if(stream != nullptr)
            {
                static_cast<void>(hipStreamDestroy(stream));
            }
        }
    };

    std::array<StreamCase, 2> cases;
    const std::array<unsigned int, 2> seeds{53u, 97u};
    for(size_t i = 0; i < cases.size(); ++i)
    {
        auto& c = cases[i];
        ASSERT_EQ(hipStreamCreate(&c.stream), hipSuccess);
        ASSERT_EQ(hipdnnCreate(&c.handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnSetStream(c.handle, c.stream), HIPDNN_STATUS_SUCCESS);

        c.graph.set_io_data_type(DTYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
        const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
        const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
        SdpaAttributes attributes;
        attributes.set_attn_scale(SCALE)
            .set_diagonal_alignment(DiagonalAlignment::BOTTOM_RIGHT)
            .set_diagonal_band_right_bound(0)
            .set_generate_stats(true);
        auto [o, stats] = c.graph.sdpa(q, k, v, attributes);
        o->set_name("O");
        stats->set_name("Stats");
        setOutput(o, DTYPE, qDims);
        setOutput(stats, DataType::FLOAT, statsDims);
        ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(c.graph, SPLIT_KV_ENGINE_NAME, c.handle));

        int64_t bytes = -1;
        const auto wsErr = c.graph.get_workspace_size(bytes);
        ASSERT_EQ(wsErr.code, ErrorCode::OK) << wsErr.err_msg;
        c.workspace = std::make_unique<Workspace<>>(static_cast<size_t>(bytes));
        c.context = std::make_unique<GraphVerificationContext>(c.graph);
        ASSERT_NO_FATAL_FAILURE(registerValidator(*c.context, o, 3e-3f, 1e-2f));
        ASSERT_NO_FATAL_FAILURE(registerValidator(*c.context, stats, 2e-4f, 1e-5f));
        ASSERT_NO_FATAL_FAILURE(prepareVerification(*c.context, seeds[i], c.run));
        c.run.gpuBundle.sentinelFillOutputTensors();
        auto pack = c.run.gpuBundle.toDeviceVariantPack();

        ASSERT_EQ(hipStreamBeginCapture(c.stream, hipStreamCaptureModeThreadLocal), hipSuccess);
        const auto execErr = c.graph.execute(c.handle, pack, c.workspace->get());
        const auto endStatus = hipStreamEndCapture(c.stream, &c.capture.graph);
        ASSERT_EQ(execErr.code, ErrorCode::OK) << execErr.err_msg;
        ASSERT_EQ(endStatus, hipSuccess);
        ASSERT_EQ(hipGraphInstantiate(&c.capture.executable, c.capture.graph, nullptr, nullptr, 0),
                  hipSuccess);
    }

    // Replay both independent captured graphs concurrently on separate streams and workspaces.
    for(const auto& c : cases)
    {
        ASSERT_EQ(hipGraphLaunch(c.capture.executable, c.stream), hipSuccess);
    }
    for(size_t i = 0; i < cases.size(); ++i)
    {
        SCOPED_TRACE(::testing::Message() << "concurrent stream " << i);
        ASSERT_EQ(hipStreamSynchronize(cases[i].stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(compareWithReference(cases[i].run, cases[i].graph));
    }
}

TEST_P(IntegrationGpuGfx1250SdpaSplitKv, FloatPrefixOutputAndStatsMatchCpuThroughCapture)
{
    constexpr auto DTYPE = DataType::FLOAT;
    constexpr int64_t H = 8;
    constexpr int64_t HK = 2;
    constexpr int64_t SQ = 384;
    constexpr int64_t SK = 768;
    constexpr int64_t D = 128;
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));
    const std::vector<int64_t> qDims{1, H, SQ, D};
    const std::vector<int64_t> kvDims{1, HK, SK, D};
    const std::vector<int64_t> statsDims{1, H, SQ, 1};
    const auto setBshd
        = [](const std::shared_ptr<TensorAttributes>& tensor, const std::vector<int64_t>& dims) {
              tensor->set_stride({dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1});
          };

    Graph graph;
    graph.set_io_data_type(DTYPE).set_intermediate_data_type(DTYPE).set_compute_data_type(DTYPE);
    const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
    setBshd(q, qDims);
    setBshd(k, kvDims);
    setBshd(v, kvDims);
    SdpaAttributes attributes;
    attributes.set_attn_scale(scale)
        .set_diagonal_alignment(DiagonalAlignment::TOP_LEFT)
        .set_diagonal_band_right_bound(0)
        .set_generate_stats(true);
    auto [o, stats] = graph.sdpa(q, k, v, attributes);
    o->set_name("O");
    stats->set_name("Stats");
    setOutput(o, DTYPE, qDims);
    setOutput(stats, DTYPE, statsDims);
    setBshd(o, qDims);
    setBshd(stats, statsDims);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, SPLIT_KV_ENGINE_NAME));

    GraphVerificationContext context(graph);
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, o, 2e-4f));
    ASSERT_NO_FATAL_FAILURE(registerValidator(context, stats, 2e-4f));
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

class IntegrationGpuGfx1250SdpaPagedSplitKv : public NativeSdpaVerification
{
protected:
    void verifyPagedLargeValues(int64_t width, int32_t queryRows);
};

void IntegrationGpuGfx1250SdpaPagedSplitKv::verifyPagedLargeValues(int64_t width, int32_t queryRows)
{
    constexpr auto DTYPE = DataType::BFLOAT16;
    constexpr int32_t KV = 4096;
    constexpr int32_t PAGE = 32;
    constexpr int32_t PAGES = KV / PAGE;
    const auto d = width;
    constexpr uint16_t VALUE = (127 + 117) << 7; // BF16 bits for 2^117
    constexpr int64_t TABLE_UID = 7;
    constexpr int64_t Q_LEN_UID = 8;
    constexpr int64_t KV_LEN_UID = 9;
    const std::vector<int64_t> qDims{1, 1, queryRows, d};
    const std::vector<int64_t> cacheDims{PAGES, 1, PAGE, d};
    const auto outputElements = static_cast<size_t>(queryRows * d);
    const auto statsElements = static_cast<size_t>(queryRows);
    const auto cacheElements = static_cast<size_t>(KV * d);
    const auto outputBytes = outputElements * sizeof(uint16_t);
    const auto statsBytes = statsElements * sizeof(float);
    const Workspace qBuffer(outputBytes);
    const Workspace oBuffer(outputBytes);
    const auto cacheBytes = cacheElements * sizeof(uint16_t);
    const Workspace kBuffer(cacheBytes);
    const Workspace vBuffer(cacheBytes);
    const Workspace tableBuffer(PAGES * sizeof(int32_t));
    const Workspace statsBuffer(statsBytes);
    const Workspace qLengthBuffer(sizeof(int32_t));
    const Workspace kvLengthBuffer(sizeof(int32_t));
    std::vector<uint16_t> values(cacheElements);
    for(size_t i = 0; i < cacheElements; ++i)
    {
        values[i]
            = i % static_cast<size_t>(d) < static_cast<size_t>(d / 2) ? VALUE : VALUE - (1 << 7);
    }
    std::vector<int32_t> pages(PAGES);
    std::iota(pages.begin(), pages.end(), 0);
    const int32_t qLength = queryRows == 1 ? 1 : queryRows - 3;
    ASSERT_EQ(hipMemset(qBuffer.get(), 0, outputBytes), hipSuccess);
    ASSERT_EQ(hipMemset(kBuffer.get(), 0, cacheBytes), hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            vBuffer.get(), values.data(), values.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            tableBuffer.get(), pages.data(), pages.size() * sizeof(int32_t), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(kvLengthBuffer.get(), &KV, sizeof(KV), hipMemcpyHostToDevice), hipSuccess);

    {
        Graph graph;
        graph.set_io_data_type(DTYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto table = makeTensor(TABLE_UID, "PageTable", DataType::INT32, {1, 1, PAGES, 1});
        SdpaAttributes attributes;
        attributes.set_attn_scale(SCALE)
            .set_diagonal_alignment(DiagonalAlignment::BOTTOM_RIGHT)
            .set_diagonal_band_right_bound(0)
            .set_paged_attention_k_table(table)
            .set_paged_attention_v_table(table)
            .set_seq_len_q(makeTensor(Q_LEN_UID, "QLength", DataType::INT32, {1, 1, 1, 1}))
            .set_seq_len_kv(makeTensor(KV_LEN_UID, "KVLength", DataType::INT32, {1, 1, 1, 1}))
            .set_paged_attention_max_seq_len_kv(KV)
            .set_padding_mask(true)
            .set_generate_stats(true);
        auto [o, stats] = graph.sdpa(makeTensor(Q_UID, "Q", DTYPE, qDims),
                                     makeTensor(K_UID, "K", DTYPE, cacheDims),
                                     makeTensor(V_UID, "V", DTYPE, cacheDims),
                                     attributes);
        o->set_uid(O_UID);
        stats->set_uid(STATS_UID);
        setOutput(o, DTYPE, qDims);
        setOutput(stats, DataType::FLOAT, {1, 1, queryRows, 1});
        ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, SPLIT_KV_ENGINE_NAME));

        int64_t bytes = -1;
        auto result = graph.get_workspace_size(bytes);
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        ASSERT_GE(bytes, 0);
        const Workspace workspace(static_cast<size_t>(bytes));
        std::unordered_map<int64_t, void*> pack{{Q_UID, qBuffer.get()},
                                                {K_UID, kBuffer.get()},
                                                {V_UID, vBuffer.get()},
                                                {O_UID, oBuffer.get()},
                                                {STATS_UID, statsBuffer.get()},
                                                {TABLE_UID, tableBuffer.get()},
                                                {Q_LEN_UID, qLengthBuffer.get()},
                                                {KV_LEN_UID, kvLengthBuffer.get()}};
        for(const int32_t length : {qLength, int32_t{0}})
        {
            SCOPED_TRACE(length);
            ASSERT_EQ(
                hipMemcpy(qLengthBuffer.get(), &length, sizeof(length), hipMemcpyHostToDevice),
                hipSuccess);
            ASSERT_EQ(hipMemset(oBuffer.get(), 0xff, outputBytes), hipSuccess);
            ASSERT_EQ(hipMemset(statsBuffer.get(), 0xff, statsBytes), hipSuccess);
            result = graph.execute(_handle, pack, workspace.get());
            ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            std::vector<uint16_t> output(outputElements);
            std::vector<float> lse(statsElements);
            ASSERT_EQ(hipMemcpy(output.data(), oBuffer.get(), outputBytes, hipMemcpyDeviceToHost),
                      hipSuccess);
            ASSERT_EQ(hipMemcpy(lse.data(), statsBuffer.get(), statsBytes, hipMemcpyDeviceToHost),
                      hipSuccess);
            for(int32_t row = 0; row < queryRows; ++row)
            {
                const auto rowLse = lse[static_cast<size_t>(row)];
                ASSERT_TRUE(std::equal(output.begin() + row * d,
                                       output.begin() + (row + 1) * d,
                                       values.begin(),
                                       [active = row < length](uint16_t observed, uint16_t value) {
                                           return observed == (active ? value : 0);
                                       }))
                    << "query row " << row;
                if(row < length)
                {
                    EXPECT_NEAR(rowLse, std::log(static_cast<float>(KV - length + row + 1)), 2e-6f);
                }
                else
                {
                    EXPECT_TRUE(std::isinf(rowLse) && rowLse < 0);
                }
            }
        }
    }
}

TEST_P(IntegrationGpuGfx1250SdpaPagedSplitKv, LargeFiniteValuesRemainExactAcrossSplits)
{
    for(const auto& [width, rows] :
        std::array<std::pair<int64_t, int32_t>, 3>{{{128, 1}, {64, 64}, {256, 47}}})
    {
        SCOPED_TRACE(width);
        SCOPED_TRACE(rows);
        ASSERT_NO_FATAL_FAILURE(verifyPagedLargeValues(width, rows));
    }
}

class IntegrationGpuGfx1250SdpaGroupedBackward : public NativeSdpaVerification
{
protected:
    void initializeBundle(const Graph& graph, GraphTensorBundle& bundle, unsigned int seed) override
    {
        NativeSdpaVerification::initializeBundle(graph, bundle, seed);
        using Bfloat16 = hipdnn_data_sdk::types::bfloat16;
        auto& stats = dynamic_cast<TensorBase<float>&>(bundle.getTensor(STATS_UID));
        const auto bias = bundle.tensors.find(BIAS_UID);
        const auto* mask = bias == bundle.tensors.end()
                               ? nullptr
                               : &dynamic_cast<TensorBase<float>&>(*bias->second);
        auto options = SdpaFwdOptions<float>{}.setScale(_scale).setLse(&stats).setMask(mask);
        if(_causalTopLeft.has_value())
        {
            options.setBand(1024, 0, *_causalTopLeft);
        }
        // Recompute saved state with the actual input and output types. In particular, a float
        // view of packed BF16 would read beyond the allocation and skip rounding O to BF16.
        const auto forward = [&](auto value) {
            using T = decltype(value);
            const auto tensor = [&bundle](int64_t uid) -> TensorBase<T>& {
                return dynamic_cast<TensorBase<T>&>(bundle.getTensor(uid));
            };
            CpuFpReferenceSdpa::forward<T, T, T, T, double, float>(
                tensor(Q_UID), tensor(K_UID), tensor(V_UID), tensor(O_UID), options);
        };
        if(dynamic_cast<TensorBase<Bfloat16>*>(&bundle.getTensor(Q_UID)) != nullptr)
        {
            forward(Bfloat16{});
        }
        else
        {
            forward(0.0F);
        }
        bundle.getTensor(O_UID).markHostModified();
        bundle.getTensor(STATS_UID).markHostModified();
    }

    float _scale = SCALE;
    std::optional<bool> _causalTopLeft;
};

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, KvOwnedDispatchHonorsWorkspaceBoundary)
{
    constexpr std::array<std::array<int64_t, 3>, 5> CASES{{{32, 16, 264192},
                                                           {64, 8, 526336},
                                                           {128, 8, 2101248},
                                                           {64, 32, 2105344},
                                                           {128, 32, 8404992}}};
    for(const auto& geometry : CASES)
    {
        const auto seq = geometry[0];
        const auto heads = geometry[1];
        constexpr int64_t WORKSPACE_SLACK = 31;
        const auto bytes = geometry[2] + WORKSPACE_SLACK;
        SCOPED_TRACE(seq);
        SCOPED_TRACE(heads);
        constexpr auto DTYPE = DataType::BFLOAT16;
        const std::vector<int64_t> dims{1, heads, seq, HEAD_DIM};
        const std::vector<int64_t> bshd{seq * heads * HEAD_DIM, HEAD_DIM, heads * HEAD_DIM, 1};
        const auto makeGraph = [&] {
            auto graph = std::make_unique<Graph>();
            graph->set_io_data_type(DTYPE)
                .set_intermediate_data_type(DataType::FLOAT)
                .set_compute_data_type(DataType::FLOAT);
            const auto data = [&](int64_t uid, const char* name) {
                auto tensor = makeTensor(uid, name, DTYPE, dims);
                tensor->set_stride(bshd);
                return tensor;
            };
            SdpaBackwardAttributes attributes;
            attributes.set_attn_scale(SCALE);
            auto [dq, dk, dv] = graph->sdpa_backward(
                data(Q_UID, "Q"),
                data(K_UID, "K"),
                data(V_UID, "V"),
                data(O_UID, "O"),
                data(DO_UID, "dO"),
                makeTensor(STATS_UID, "Stats", DataType::FLOAT, {1, heads, seq, 1}),
                attributes);
            for(const auto& grad : {dq, dk, dv})
            {
                grad->set_output(true).set_data_type(DTYPE).set_dim(dims).set_stride(bshd);
            }
            return graph;
        };

        auto graph = makeGraph();
        ASSERT_TRUE(graph->validate().is_good());
        ASSERT_TRUE(graph->build_operation_graph(_handle).is_good());
        std::vector<int64_t> ranked;
        ASSERT_TRUE(graph->get_ranked_engine_ids(ranked).is_good());
        ASSERT_FALSE(ranked.empty());
        const auto native = engineNameToId(GROUPED_BACKWARD_ENGINE_NAME);
        const auto flydsl = engineNameToId("hipkernel:flydsl_sdpa_bwd_split");
        ASSERT_NE(std::find(ranked.begin(), ranked.end(), native), ranked.end());
        ASSERT_TRUE(graph->create_execution_plan_ext(native, {}).is_good());
        ASSERT_TRUE(graph->check_support().is_good());
        ASSERT_TRUE(graph->build_plans().is_good());
        int64_t selected{};
        int64_t workspace{};
        ASSERT_TRUE(graph->get_execution_plan_engine_id(selected).is_good());
        EXPECT_EQ(selected, native);
        ASSERT_TRUE(graph->get_workspace_size(workspace).is_good());
        EXPECT_EQ(workspace, bytes);
        if(std::find(ranked.begin(), ranked.end(), flydsl) != ranked.end())
        {
            auto limited = makeGraph();
            ASSERT_TRUE(limited->validate().is_good());
            ASSERT_TRUE(limited->build_operation_graph(_handle).is_good());
            limited->deselect_workspace_greater_than(bytes - 1);
            ASSERT_TRUE(limited->create_execution_plans({HeuristicMode::FALLBACK}).is_good());
            ASSERT_TRUE(limited->check_support().is_good());
            ASSERT_TRUE(limited->build_plans().is_good());
            ASSERT_TRUE(limited->get_execution_plan_engine_id(selected).is_good());
            EXPECT_NE(selected, native);
            ASSERT_TRUE(limited->get_workspace_size(workspace).is_good());
            EXPECT_LT(workspace, bytes);
        }
    }
}

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, AllGradientsMatchCpuThroughCapture)
{
    constexpr int64_t SEQ_Q = 17;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, SEQ_Q, HEAD_DIM};
    const std::vector<int64_t> kvDims{BATCH, KV_HEADS, 67, HEAD_DIM};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, SEQ_Q, 1};
    constexpr auto DTYPE = DataType::FLOAT;
    Graph graph;
    graph.set_io_data_type(DTYPE).set_intermediate_data_type(DTYPE).set_compute_data_type(DTYPE);
    const auto q = makeTensor(Q_UID, "Q", DTYPE, qDims);
    const auto k = makeTensor(K_UID, "K", DTYPE, kvDims);
    const auto v = makeTensor(V_UID, "V", DTYPE, kvDims);
    const auto o = makeTensor(O_UID, "O", DTYPE, qDims);
    const auto dO = makeTensor(DO_UID, "dO", DTYPE, qDims);
    const auto stats = makeTensor(STATS_UID, "Stats", DTYPE, statsDims);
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

    int64_t bytes = -1;
    ASSERT_TRUE(graph.get_workspace_size(bytes).is_good());
    // Pure-HIP FP32 backward uses the row-Delta workspace.
    constexpr int64_t DELTA_WORKSPACE
        = BATCH * QUERY_HEADS * SEQ_Q * sizeof(float) + alignof(float) - 1;
    EXPECT_EQ(bytes, DELTA_WORKSPACE);

    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-4f));
    }
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, FloatCausalUnequalHeadDimsMatchCpuThroughCapture)
{
    constexpr int64_t SEQ_Q = 19;
    constexpr int64_t SEQ_KV = 53;
    constexpr int64_t DQK = 48;
    constexpr int64_t DV = 32;
    constexpr auto DTYPE = DataType::FLOAT;
    _scale = 1.0F / std::sqrt(static_cast<float>(DQK));
    _causalTopLeft = false;
    const std::vector<int64_t> qDims{BATCH, QUERY_HEADS, SEQ_Q, DQK};
    const std::vector<int64_t> kDims{BATCH, KV_HEADS, SEQ_KV, DQK};
    const std::vector<int64_t> vDims{BATCH, KV_HEADS, SEQ_KV, DV};
    const std::vector<int64_t> oDims{BATCH, QUERY_HEADS, SEQ_Q, DV};
    const std::vector<int64_t> statsDims{BATCH, QUERY_HEADS, SEQ_Q, 1};

    Graph graph;
    graph.set_io_data_type(DTYPE).set_intermediate_data_type(DTYPE).set_compute_data_type(DTYPE);
    SdpaBackwardAttributes attributes;
    attributes.set_attn_scale(_scale)
        .set_diagonal_alignment(DiagonalAlignment::BOTTOM_RIGHT)
        .set_diagonal_band_right_bound(0);
    auto [dq, dk, dv] = graph.sdpa_backward(makeTensor(Q_UID, "Q", DTYPE, qDims),
                                            makeTensor(K_UID, "K", DTYPE, kDims),
                                            makeTensor(V_UID, "V", DTYPE, vDims),
                                            makeTensor(O_UID, "O", DTYPE, oDims),
                                            makeTensor(DO_UID, "dO", DTYPE, oDims),
                                            makeTensor(STATS_UID, "Stats", DTYPE, statsDims),
                                            attributes);
    dq->set_name("dQ");
    dk->set_name("dK");
    dv->set_name("dV");
    setOutput(dq, DTYPE, qDims);
    setOutput(dk, DTYPE, kDims);
    setOutput(dv, DTYPE, vDims);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, GROUPED_BACKWARD_ENGINE_NAME));

    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-4f));
    }
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, ShortMhaDirectAndKvOwnedMatchCpuThroughCapture)
{
    // Direct zero-workspace schedule runs at Sq=16 (H=8); KV-owned split schedule runs at
    // Sq=32 (H=16) and requires exact partial + Delta workspace.
    for(const bool direct : {true, false})
    {
        SCOPED_TRACE(direct ? "ShortMhaDirect" : "ShortMhaKvOwned");
        const int64_t heads = direct ? 8 : 16;
        const int64_t seq = direct ? 16 : 32;
        constexpr auto DTYPE = DataType::BFLOAT16;
        const std::vector<int64_t> dims{1, heads, seq, HEAD_DIM};
        const std::vector<int64_t> bshd{seq * heads * HEAD_DIM, HEAD_DIM, heads * HEAD_DIM, 1};
        const std::vector<int64_t> statsDims{1, heads, seq, 1};
        const auto makeBshd = [&](int64_t uid, const char* name) {
            auto tensor = makeTensor(uid, name, DTYPE, dims);
            tensor->set_stride(bshd);
            return tensor;
        };

        Graph graph;
        graph.set_io_data_type(DTYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        SdpaBackwardAttributes attributes;
        attributes.set_attn_scale(SCALE);
        auto [dq, dk, dv]
            = graph.sdpa_backward(makeBshd(Q_UID, "Q"),
                                  makeBshd(K_UID, "K"),
                                  makeBshd(V_UID, "V"),
                                  makeBshd(O_UID, "O"),
                                  makeBshd(DO_UID, "dO"),
                                  makeTensor(STATS_UID, "Stats", DataType::FLOAT, statsDims),
                                  attributes);
        dq->set_name("dQ");
        dk->set_name("dK");
        dv->set_name("dV");
        for(const auto& grad : {dq, dk, dv})
        {
            grad->set_output(true).set_data_type(DTYPE).set_dim(dims).set_stride(bshd);
        }
        ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, GROUPED_BACKWARD_ENGINE_NAME));

        int64_t bytes = -1;
        ASSERT_TRUE(graph.get_workspace_size(bytes).is_good());
        constexpr int64_t KV_OWNED_BYTES = 264192 + 31;
        EXPECT_EQ(bytes, direct ? int64_t{0} : KV_OWNED_BYTES);

        GraphVerificationContext context(graph);
        for(const auto& grad : {dq, dk, dv})
        {
            ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 3e-3f, 1e-2f));
        }
        ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context, direct ? int64_t{-1} : 0));
    }
}

#ifdef HKP_TEST_GFX1250_SPLIT_PLAN_SERIALIZATION
using IntegrationGpuGfx1250SdpaTrainingPair = NativeSdpaVerification;

TEST_P(IntegrationGpuGfx1250SdpaTrainingPair, SplitBackwardConsumesGeneralForwardSavedState)
{
    constexpr int64_t SQ = 17;
    constexpr int64_t SK = 67;
    const std::vector<int64_t> qDims{1, 4, SQ, HEAD_DIM};
    const std::vector<int64_t> kDims{1, 2, SK, HEAD_DIM};
    const std::vector<int64_t> statsDims{1, 4, SQ, 1};
    const std::vector<int64_t> biasDims{1, 1, SQ, SK};
    for(const auto dtype : {DataType::HALF, DataType::BFLOAT16})
    {
        for(const bool useBias : {false, true})
        {
            SCOPED_TRACE(::testing::Message()
                         << "dtype=" << static_cast<int>(dtype) << ", float bias=" << useBias);
            const std::vector<int64_t> vDims{1, useBias ? 2 : 1, SK, HEAD_DIM};
            const auto tensor = [&](int64_t uid, const char* name, const auto& dims) {
                return makeTensor(uid, name, dtype, dims);
            };
            const auto configure = [&](Graph& graph) {
                graph.set_io_data_type(dtype)
                    .set_intermediate_data_type(DataType::FLOAT)
                    .set_compute_data_type(DataType::FLOAT);
            };
            Graph forward;
            configure(forward);
            SdpaAttributes fwdAttributes;
            fwdAttributes.set_attn_scale(SCALE).set_generate_stats(true);
            if(useBias)
            {
                fwdAttributes.set_bias(makeTensor(BIAS_UID, "Bias", DataType::FLOAT, biasDims));
            }
            auto [o, stats] = forward.sdpa(tensor(Q_UID, "Q", qDims),
                                           tensor(K_UID, "K", kDims),
                                           tensor(V_UID, "V", vDims),
                                           fwdAttributes);
            o->set_uid(O_UID);
            stats->set_uid(STATS_UID);
            setOutput(o, dtype, qDims);
            setOutput(stats, DataType::FLOAT, statsDims);
            ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(forward, "hipkernel:flydsl_sdpa_gfx1250"));
            int64_t fwdBytes = -1;
            ASSERT_TRUE(forward.get_workspace_size(fwdBytes).is_good());
            ASSERT_GE(fwdBytes, 0);
            Workspace fwdWorkspace(static_cast<size_t>(fwdBytes));
            auto [referenceForward, saved] = forward.to_binary();
            ASSERT_TRUE(saved.is_good()) << saved.get_message();
            auto& forwardBinary = referenceForward;

            Graph backward;
            configure(backward);
            SdpaBackwardAttributes bwdAttributes;
            bwdAttributes.set_attn_scale(SCALE);
            std::shared_ptr<TensorAttributes> dbias;
            if(useBias)
            {
                dbias = makeTensor(DBIAS_UID, "dBias", DataType::FLOAT, biasDims);
                setOutput(dbias, DataType::FLOAT, biasDims);
                constexpr int64_t BIAS_ROW_STRIDE = (SK + 3) / 4 * 4;
                dbias->set_stride({SQ * BIAS_ROW_STRIDE, SQ * BIAS_ROW_STRIDE, BIAS_ROW_STRIDE, 1});
                bwdAttributes.set_bias(makeTensor(BIAS_UID, "Bias", DataType::FLOAT, biasDims))
                    .set_dbias(dbias);
            }
            auto [dq, dk, dv]
                = backward.sdpa_backward(tensor(Q_UID, "Q", qDims),
                                         tensor(K_UID, "K", kDims),
                                         tensor(V_UID, "V", vDims),
                                         tensor(O_UID, "O", qDims),
                                         tensor(DO_UID, "dO", qDims),
                                         makeTensor(STATS_UID, "Stats", DataType::FLOAT, statsDims),
                                         bwdAttributes);
            setOutput(dq, dtype, qDims);
            setOutput(dk, dtype, kDims);
            setOutput(dv, dtype, vDims);
            ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(backward, "hipkernel:flydsl_sdpa_bwd_split"));
            int64_t bwdBytes = -1;
            ASSERT_TRUE(backward.get_workspace_size(bwdBytes).is_good());
            ASSERT_GT(bwdBytes, 0);
            Workspace bwdWorkspace(static_cast<size_t>(bwdBytes));
            GraphVerificationContext context(backward);
            for(const auto& grad : {dq, dk, dv, dbias})
            {
                if(grad != nullptr)
                {
                    ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 3e-3f, 1e-2f));
                }
            }
            VerificationRun run;
            ASSERT_NO_FATAL_FAILURE(prepareVerification(context, 17, run));

            const auto generateSavedState = [&](unsigned int seed) {
                initializeBundle(backward, run.cpuBundle, seed);
                initializeBundle(backward, run.gpuBundle, seed);
                const auto gpuPack = run.gpuBundle.toDeviceVariantPack();
                const auto cpuPack = run.cpuBundle.toHostVariantPack();
                const auto forwardPack = [&](const auto& pack) {
                    std::unordered_map<int64_t, void*> inputs;
                    for(const auto uid : {Q_UID, K_UID, V_UID, O_UID, STATS_UID, BIAS_UID})
                    {
                        if(const auto it = pack.find(uid); it != pack.end())
                        {
                            inputs.emplace(uid, it->second);
                        }
                    }
                    return inputs;
                };
                auto gpuForwardPack = forwardPack(gpuPack);
                const auto result = forward.execute(_handle, gpuForwardPack, fwdWorkspace.get());
                ASSERT_TRUE(result.is_good()) << result.get_message();
                ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
                executeCpuReferenceGraph(
                    forwardBinary.data(), forwardBinary.size(), forwardPack(cpuPack));
                for(const auto uid : {O_UID, STATS_UID})
                {
                    auto& actual = run.gpuBundle.getTensor(uid);
                    auto& expected = run.cpuBundle.getTensor(uid);
                    actual.markDeviceModified();
                    auto checker = createAllCloseValidator(
                        frontendToSdkDataType(uid == O_UID ? dtype : DataType::FLOAT),
                        3e-3f,
                        1e-2f);
                    ASSERT_TRUE(checker->allClose(expected, actual)) << "saved UID " << uid;
                    const auto bytes = actual.elementSpace() * actual.elementSize();
                    ASSERT_EQ(expected.fillWithData(actual.rawHostData(), bytes), bytes);
                }
                run.gpuBundle.sentinelFillOutputTensors();
                ASSERT_EQ(hipMemsetAsync(
                              bwdWorkspace.get(), 0xa5, static_cast<size_t>(bwdBytes), stream()),
                          hipSuccess);
            };

            ASSERT_NO_FATAL_FAILURE(generateSavedState(23));
            auto pack = run.gpuBundle.toDeviceVariantPack();
            ASSERT_TRUE(backward.execute(_handle, pack, bwdWorkspace.get()).is_good());
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, backward));
            CapturedGraph capture;
            ASSERT_EQ(hipStreamBeginCapture(stream(), hipStreamCaptureModeThreadLocal), hipSuccess);
            const auto result = backward.execute(_handle, pack, bwdWorkspace.get());
            const auto end = hipStreamEndCapture(stream(), &capture.graph);
            ASSERT_TRUE(result.is_good()) << result.get_message();
            ASSERT_EQ(end, hipSuccess);
            ASSERT_EQ(hipGraphInstantiate(&capture.executable, capture.graph, nullptr, nullptr, 0),
                      hipSuccess);
            ASSERT_NO_FATAL_FAILURE(generateSavedState(47));
            ASSERT_EQ(run.gpuBundle.toDeviceVariantPack(), pack);
            ASSERT_EQ(hipGraphLaunch(capture.executable, stream()), hipSuccess);
            ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(compareWithReference(run, backward));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaTrainingPair,
                         ::testing::Values(WorkspaceMode::DEFAULT));
#endif

#ifdef HKP_TEST_GFX1250_SPLIT_PLAN_SERIALIZATION
TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, FlydslSplitPlanRoundTripsWithSharedWorkspace)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_split";
    constexpr auto TYPE = DataType::FLOAT;
    const auto checkRoundTrip = [&](int64_t width) {
        SCOPED_TRACE(width);
        const std::vector<int64_t> qDims{2, 4, 17, width};
        const std::vector<int64_t> kvDims{2, 2, 67, width};
        const auto useBshd = [](const auto& tensor, const auto& dims) {
            tensor->set_stride({dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1});
        };
        const auto makeGraph = [&](Graph& graph) {
            graph.set_io_data_type(TYPE).set_intermediate_data_type(TYPE).set_compute_data_type(
                TYPE);
            const auto k = makeTensor(K_UID, "K", TYPE, kvDims);
            useBshd(k, kvDims);
            auto [dq, dk, dv]
                = graph.sdpa_backward(makeTensor(Q_UID, "Q", TYPE, qDims),
                                      k,
                                      makeTensor(V_UID, "V", TYPE, kvDims),
                                      makeTensor(O_UID, "O", TYPE, qDims),
                                      makeTensor(DO_UID, "dO", TYPE, qDims),
                                      makeTensor(STATS_UID, "Stats", TYPE, {2, 4, 17, 1}),
                                      SdpaBackwardAttributes().set_attn_scale(SCALE));
            setOutput(dq, TYPE, qDims);
            setOutput(dk, TYPE, kvDims);
            setOutput(dv, TYPE, kvDims);
            useBshd(dq, qDims);
            useBshd(dv, kvDims);
            return std::array{dq, dk, dv};
        };
        Graph probe;
        makeGraph(probe);
        ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(probe, ENGINE));
        int64_t workspace = 0;
        ASSERT_TRUE(probe.get_workspace_size(workspace).is_good());
        ASSERT_GT(workspace, 0);

        Graph source;
        const auto gradients = makeGraph(source);
        ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(source, ENGINE));
        int64_t exact = 0;
        ASSERT_TRUE(source.get_workspace_size(exact).is_good());
        ASSERT_EQ(exact, workspace);
        GraphVerificationContext context(source);
        for(const auto& grad : gradients)
        {
            ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-4f));
        }
        ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, workspace));
    };
    ASSERT_NO_FATAL_FAILURE(checkRoundTrip(HEAD_DIM));
    ASSERT_NO_FATAL_FAILURE(checkRoundTrip(203));
}

class IntegrationGpuGfx1250SdpaMqaC4 : public NativeSdpaVerification
{
protected:
    static constexpr int64_t QLEN_UID = 12;
    static constexpr int64_t KLEN_UID = 13;

    void initializeBundle(const Graph& graph, GraphTensorBundle& bundle, unsigned int seed) override
    {
        NativeSdpaVerification::initializeBundle(graph, bundle, seed);
        auto& qLen = dynamic_cast<TensorBase<int32_t>&>(bundle.getTensor(QLEN_UID));
        auto& kLen = dynamic_cast<TensorBase<int32_t>&>(bundle.getTensor(KLEN_UID));
        const std::array<int32_t, 4> qCounts{63, 129, 33, 71};
        const std::array<int32_t, 4> kCounts{65, 35, 72, 109};
        const auto lengthBytes = static_cast<size_t>(_batch) * sizeof(int32_t);
        ASSERT_EQ(qLen.fillWithData(qCounts.data(), lengthBytes), lengthBytes);
        ASSERT_EQ(kLen.fillWithData(kCounts.data(), lengthBytes), lengthBytes);
        auto& stats = dynamic_cast<TensorBase<float>&>(bundle.getTensor(STATS_UID));
        auto options
            = SdpaFwdOptions<float>{}.setScale(_scale).setSeqLens(&qLen, &kLen).setLse(&stats);
        if(_causal)
        {
            options.setBand(1024, 0, true);
        }
        const auto forward = [&](auto value) {
            using T = decltype(value);
            const auto tensor = [&](int64_t uid) -> TensorBase<T>& {
                return dynamic_cast<TensorBase<T>&>(bundle.getTensor(uid));
            };
            CpuFpReferenceSdpa::forward<T, T, T, T, double, float>(
                tensor(Q_UID), tensor(K_UID), tensor(V_UID), tensor(O_UID), options);
            tensor(O_UID).markHostModified();
        };
        if(_causal)
        {
            forward(hipdnn_data_sdk::types::half{});
        }
        else
        {
            forward(hipdnn_data_sdk::types::bfloat16{});
        }
        stats.markHostModified();
    }

    void verifySplitRoundTrip(DataType type, int64_t batch, int64_t width, bool causal);

private:
    int64_t _batch = 0;
    float _scale = 0.0F;
    bool _causal = false;
};

void IntegrationGpuGfx1250SdpaMqaC4::verifySplitRoundTrip(DataType type,
                                                          int64_t batch,
                                                          int64_t width,
                                                          bool causal)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_split";
    constexpr int64_t H = 8;
    constexpr int64_t Q = 1023;
    constexpr int64_t K = 1024;
    _batch = batch;
    _scale = width == 64 ? 0.125F : 0.0625F;
    _causal = causal;
    const int64_t shared = batch * 65536;
    const int64_t splits = width == 64 ? 4 : 8;
    const int64_t exact
        = shared + 2 * batch * splits * K * width * static_cast<int64_t>(sizeof(float));
    const std::vector<int64_t> qDims{batch, H, Q, width};
    const std::vector<int64_t> kvDims{batch, 1, K, width};
    const auto useBshd = [width](const auto& tensor, const auto& dims) {
        tensor->set_stride({dims[1] * dims[2] * width, width, dims[1] * width, 1});
    };
    const auto makeGraph = [&](Graph& graph) {
        graph.set_io_data_type(type)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto packed = [&](int64_t uid, const char* name, const auto& dims) {
            auto tensor = makeTensor(uid, name, type, dims);
            useBshd(tensor, dims);
            return tensor;
        };
        auto [dq, dk, dv] = graph.sdpa_backward(
            packed(Q_UID, "Q", qDims),
            packed(K_UID, "K", kvDims),
            packed(V_UID, "V", kvDims),
            packed(O_UID, "O", qDims),
            packed(DO_UID, "dO", qDims),
            makeTensor(STATS_UID, "Stats", DataType::FLOAT, {batch, H, Q, 1}),
            SdpaBackwardAttributes()
                .set_attn_scale(_scale)
                .set_causal_mask(causal)
                .set_padding_mask(true)
                .set_seq_len_q(makeTensor(QLEN_UID, "QLength", DataType::INT32, {batch, 1, 1, 1}))
                .set_seq_len_kv(
                    makeTensor(KLEN_UID, "KVLength", DataType::INT32, {batch, 1, 1, 1})));
        setOutput(dq, type, qDims);
        setOutput(dk, type, kvDims);
        setOutput(dv, type, kvDims);
        useBshd(dq, qDims);
        useBshd(dk, kvDims);
        useBshd(dv, kvDims);
        return std::array{dq, dk, dv};
    };
    Graph source;
    const auto gradients = makeGraph(source);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(source, ENGINE));
    int64_t size = 0;
    ASSERT_TRUE(source.get_workspace_size(size).is_good());
    ASSERT_EQ(size, exact);
    GraphVerificationContext context(source);
    for(const auto& grad : gradients)
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 1e-2f));
    }
    ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, exact));
}

TEST_P(IntegrationGpuGfx1250SdpaMqaC4, Bf16D64PrivatePartialsSurviveSaveLoadAndDirtyReplay)
{
    ASSERT_NO_FATAL_FAILURE(verifySplitRoundTrip(DataType::BFLOAT16, 4, 64, false));
}

TEST_P(IntegrationGpuGfx1250SdpaMqaC4, HalfD256PrivatePartialsSurviveSaveLoadAndDirtyReplay)
{
    ASSERT_NO_FATAL_FAILURE(verifySplitRoundTrip(DataType::HALF, 1, 256, true));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaMqaC4,
                         ::testing::Values(WorkspaceMode::DEFAULT));

using IntegrationGpuGfx1250SdpaHeadSplitFp32 = IntegrationGpuGfx1250SdpaGroupedBackward;

TEST_P(IntegrationGpuGfx1250SdpaHeadSplitFp32, OddWidthPartialPlanesSurviveSaveLoad)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_split";
    constexpr auto TYPE = DataType::FLOAT;
    constexpr int64_t H = 10;
    constexpr int64_t HK = 2;
    constexpr int64_t Q = 143;
    constexpr int64_t K = 579;
    constexpr int64_t D = 203;
    constexpr int64_t REPACK = 8625664;
    constexpr int64_t PARTIALS = 2 * H * K * D * static_cast<int64_t>(sizeof(float));
    constexpr int64_t EXACT = REPACK + PARTIALS;
    const std::vector<int64_t> qDims{1, H, Q, D};
    const std::vector<int64_t> kvDims{1, HK, K, D};
    const auto makeGraph = [&](Graph& graph) {
        graph.set_io_data_type(TYPE).set_intermediate_data_type(TYPE).set_compute_data_type(TYPE);
        auto [dq, dk, dv] = graph.sdpa_backward(makeTensor(Q_UID, "Q", TYPE, qDims),
                                                makeTensor(K_UID, "K", TYPE, kvDims),
                                                makeTensor(V_UID, "V", TYPE, kvDims),
                                                makeTensor(O_UID, "O", TYPE, qDims),
                                                makeTensor(DO_UID, "dO", TYPE, qDims),
                                                makeTensor(STATS_UID, "Stats", TYPE, {1, H, Q, 1}),
                                                SdpaBackwardAttributes().set_attn_scale(SCALE));
        setOutput(dq, TYPE, qDims);
        setOutput(dk, TYPE, kvDims);
        setOutput(dv, TYPE, kvDims);
        return std::array{dq, dk, dv};
    };
    Graph source;
    const auto gradients = makeGraph(source);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(source, ENGINE));
    int64_t bytes = 0;
    ASSERT_TRUE(source.get_workspace_size(bytes).is_good());
    ASSERT_EQ(bytes, EXACT);
    GraphVerificationContext context(source);
    for(const auto& grad : gradients)
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 5e-5f, 5e-4f));
    }
    ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, EXACT));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaHeadSplitFp32,
                         ::testing::Values(WorkspaceMode::DEFAULT));

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, FlydslDecodePlanRoundTripsWithPrivateWorkspace)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_decode";
    constexpr auto TYPE = DataType::BFLOAT16;
    constexpr int64_t H = 32;
    constexpr int64_t HK = 8;
    constexpr int64_t S = 512;
    constexpr int64_t D = 128;
    constexpr int64_t TILES = 16;
    constexpr int64_t WORKSPACE = H * TILES * D * sizeof(float);
    const std::vector<int64_t> qDims{1, H, 1, D};
    const std::vector<int64_t> kvDims{1, HK, S, D};
    const auto useBshd = [](const auto& tensor, const auto& dims) {
        tensor->set_stride({dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1});
    };
    const auto makeGraph = [&](Graph& graph) {
        graph.set_io_data_type(TYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto makePacked = [&](auto uid, auto name, const auto& dims) {
            auto tensor = makeTensor(uid, name, TYPE, dims);
            useBshd(tensor, dims);
            return tensor;
        };
        auto [dq, dk, dv]
            = graph.sdpa_backward(makePacked(Q_UID, "Q", qDims),
                                  makePacked(K_UID, "K", kvDims),
                                  makePacked(V_UID, "V", kvDims),
                                  makePacked(O_UID, "O", qDims),
                                  makePacked(DO_UID, "dO", qDims),
                                  makeTensor(STATS_UID, "Stats", DataType::FLOAT, {1, H, 1, 1}),
                                  SdpaBackwardAttributes().set_attn_scale(SCALE));
        setOutput(dq, TYPE, qDims);
        setOutput(dk, TYPE, kvDims);
        setOutput(dv, TYPE, kvDims);
        useBshd(dq, qDims);
        useBshd(dk, kvDims);
        useBshd(dv, kvDims);
        return std::array{dq, dk, dv};
    };

    Graph source;
    const auto gradients = makeGraph(source);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(source, ENGINE));
    int64_t size = 0;
    ASSERT_TRUE(source.get_workspace_size(size).is_good());
    ASSERT_EQ(size, WORKSPACE);
    GraphVerificationContext context(source);
    for(const auto& grad : gradients)
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 1e-2f));
    }
    ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, WORKSPACE));
}

class IntegrationGpuGfx1250SdpaOddDecode : public NativeSdpaVerification
{
protected:
    static constexpr int64_t B = 4, H = 9, K = 147;
    static constexpr int64_t QLEN_UID = 12, KLEN_UID = 13;
    static constexpr float DECODE_SCALE = 0.0949158F;
    void verifyTightPitchRoundTrip(int64_t width);

    void initializeBundle(const Graph& graph, GraphTensorBundle& bundle, unsigned int seed) override
    {
        NativeSdpaVerification::initializeBundle(graph, bundle, seed);
        auto& qLen = dynamic_cast<TensorBase<int32_t>&>(bundle.getTensor(QLEN_UID));
        auto& kLen = dynamic_cast<TensorBase<int32_t>&>(bundle.getTensor(KLEN_UID));
        const std::array<int32_t, B> qCounts{1, 0, 1, 1};
        const std::array<int32_t, B> kCounts{147, 147, 0, 13};
        ASSERT_EQ(qLen.fillWithData(qCounts.data(), sizeof(qCounts)), sizeof(qCounts));
        ASSERT_EQ(kLen.fillWithData(kCounts.data(), sizeof(kCounts)), sizeof(kCounts));

        using T = hipdnn_data_sdk::types::bfloat16;
        const auto tensor = [&](int64_t uid) -> TensorBase<T>& {
            return dynamic_cast<TensorBase<T>&>(bundle.getTensor(uid));
        };
        auto& stats = dynamic_cast<TensorBase<float>&>(bundle.getTensor(STATS_UID));
        CpuFpReferenceSdpa::forward<T, T, T, T, double, float>(
            tensor(Q_UID),
            tensor(K_UID),
            tensor(V_UID),
            tensor(O_UID),
            SdpaFwdOptions<float>{}.setScale(DECODE_SCALE).setSeqLens(&qLen, &kLen).setLse(&stats));
        tensor(O_UID).markHostModified();
        stats.markHostModified();
    }
};

void IntegrationGpuGfx1250SdpaOddDecode::verifyTightPitchRoundTrip(int64_t width)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_decode";
    constexpr auto TYPE = DataType::BFLOAT16;
    SCOPED_TRACE(width);
    const int64_t workspace
        = B * H * 37 * ((width + 31) / 32) * 32 * static_cast<int64_t>(sizeof(float));
    const std::vector<int64_t> qDims{B, H, 1, width};
    const std::vector<int64_t> kvDims{B, H, K, width};
    const auto useBshd = [width](const auto& tensor, const auto& dims) {
        tensor->set_stride({dims[1] * dims[2] * width, width, dims[1] * width, 1});
    };
    const auto makeGraph = [&](Graph& graph) {
        graph.set_io_data_type(TYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto packed = [&](auto uid, auto name, const auto& dims) {
            auto tensor = makeTensor(uid, name, TYPE, dims);
            useBshd(tensor, dims);
            return tensor;
        };
        auto [dq, dk, dv] = graph.sdpa_backward(
            packed(Q_UID, "Q", qDims),
            packed(K_UID, "K", kvDims),
            packed(V_UID, "V", kvDims),
            packed(O_UID, "O", qDims),
            packed(DO_UID, "dO", qDims),
            makeTensor(STATS_UID, "Stats", DataType::FLOAT, {B, H, 1, 1}),
            SdpaBackwardAttributes()
                .set_attn_scale(DECODE_SCALE)
                .set_padding_mask(true)
                .set_seq_len_q(makeTensor(QLEN_UID, "QLength", DataType::INT32, {B, 1, 1, 1}))
                .set_seq_len_kv(makeTensor(KLEN_UID, "KVLength", DataType::INT32, {B, 1, 1, 1})));
        setOutput(dq, TYPE, qDims);
        setOutput(dk, TYPE, kvDims);
        setOutput(dv, TYPE, kvDims);
        useBshd(dq, qDims);
        useBshd(dk, kvDims);
        useBshd(dv, kvDims);
        return std::array{dq, dk, dv};
    };

    Graph source;
    const auto gradients = makeGraph(source);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(source, ENGINE));
    int64_t size = 0;
    ASSERT_TRUE(source.get_workspace_size(size).is_good());
    ASSERT_EQ(size, workspace);
    GraphVerificationContext context(source);
    for(const auto& grad : gradients)
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 1e-2f));
    }
    ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, workspace));
}

TEST_P(IntegrationGpuGfx1250SdpaOddDecode, TightPitchAndEmptyBatchesSurviveSaveLoad)
{
    verifyTightPitchRoundTrip(111);
}

TEST_P(IntegrationGpuGfx1250SdpaOddDecode, RuntimeWidthsKeepTightPitchAcrossBuckets)
{
    for(const auto width : {17, 61, 65, 128})
    {
        ASSERT_NO_FATAL_FAILURE(verifyTightPitchRoundTrip(width));
    }
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaOddDecode,
                         ::testing::Values(WorkspaceMode::DEFAULT));

class IntegrationGpuGfx1250SdpaOddDirect : public NativeSdpaVerification
{
protected:
    static constexpr int64_t B = 4, H = 6, S = 2048, D = 59;
    static constexpr auto TYPE = DataType::HALF;
    using Half = hipdnn_data_sdk::types::half;

    void initializeBundle(const Graph& /*graph*/,
                          GraphTensorBundle& bundle,
                          unsigned int seed) override
    {
        // Zero Q/K and constant V give uniform attention. Batch zero is an
        // empty saved row state (-inf LSE); it contributes nothing.
        for(const auto uid : {Q_UID, K_UID, V_UID, O_UID, DO_UID})
        {
            float value = 0.0f;
            if(uid == DO_UID)
            {
                value = static_cast<float>(1u + seed % 4u) * 0.125f;
            }
            else if(uid == V_UID || uid == O_UID)
            {
                value = 0.5f;
            }
            bundle.getTensor(uid).fillTensorWithValue(value);
        }
        std::vector<float> stats(B * H * S, static_cast<float>(std::log(S)));
        std::fill_n(stats.begin(), H * S, -std::numeric_limits<float>::infinity());
        const auto bytes = stats.size() * sizeof(float);
        ASSERT_EQ(bundle.getTensor(STATS_UID).fillWithData(stats.data(), bytes), bytes);
    }

    void compareWithReference(VerificationRun& run, const Graph& /*graph*/) override
    {
        const auto* dO = static_cast<const Half*>(run.cpuBundle.getTensor(DO_UID).rawHostData());
        std::vector<Half> expectedV(B * H * S * D, dO[0]);
        std::fill_n(expectedV.begin(), H * S * D, Half{0.0f});
        for(const auto& output : run.outputs)
        {
            auto& expected = run.cpuBundle.getTensor(output.uid);
            if(output.name == "dV")
            {
                const auto bytes = expectedV.size() * sizeof(Half);
                ASSERT_EQ(expected.fillWithData(expectedV.data(), bytes), bytes);
            }
            else
            {
                expected.fillTensorWithValue(0.0f);
            }
            auto& actual = run.gpuBundle.getTensor(output.uid);
            actual.markDeviceModified();
            EXPECT_TRUE(output.validator->allClose(expected, actual)) << output.name;
        }
    }
};

TEST_P(IntegrationGpuGfx1250SdpaOddDirect, ZeroCapSelectsDirectAndSavedPlanReplays)
{
    constexpr auto ENGINE = "hipkernel:flydsl_sdpa_bwd_direct";
    const std::vector<int64_t> dims{B, H, S, D};
    const std::vector<int64_t> strides{H * S * D, D, H * D, 1};
    const auto makeGraph = [&](Graph& graph) {
        graph.set_io_data_type(TYPE)
            .set_intermediate_data_type(DataType::FLOAT)
            .set_compute_data_type(DataType::FLOAT);
        const auto operand = [&](auto uid, auto name) {
            auto tensor = makeTensor(uid, name, TYPE, dims);
            tensor->set_stride(strides);
            return tensor;
        };
        auto [dq, dk, dv]
            = graph.sdpa_backward(operand(Q_UID, "Q"),
                                  operand(K_UID, "K"),
                                  operand(V_UID, "V"),
                                  operand(O_UID, "O"),
                                  operand(DO_UID, "dO"),
                                  makeTensor(STATS_UID, "Stats", DataType::FLOAT, {B, H, S, 1}),
                                  SdpaBackwardAttributes().set_attn_scale(0.13018891f));
        for(const auto& grad : {dq, dk, dv})
        {
            setOutput(grad, TYPE, dims);
            grad->set_stride(strides);
        }
        dq->set_name("dQ");
        dk->set_name("dK");
        dv->set_name("dV");
        return std::array{dq, dk, dv};
    };

    Graph source;
    const auto gradients = makeGraph(source);
    ASSERT_TRUE(source.validate().is_good());
    ASSERT_TRUE(source.build_operation_graph(_handle).is_good());
    std::vector<int64_t> ranked;
    ASSERT_TRUE(source.get_ranked_engine_ids(ranked).is_good());
    ASSERT_FALSE(ranked.empty());
    EXPECT_EQ(ranked.front(), engineNameToId(ENGINE));
    source.deselect_workspace_greater_than(0);
    ASSERT_TRUE(source.create_execution_plans({HeuristicMode::FALLBACK}).is_good());
    ASSERT_TRUE(source.check_support().is_good());
    ASSERT_TRUE(source.build_plans().is_good());
    int64_t selected = 0;
    ASSERT_TRUE(source.get_execution_plan_engine_id(selected).is_good());
    ASSERT_EQ(selected, engineNameToId(ENGINE));

    GraphVerificationContext context(source);
    for(const auto& grad : gradients)
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 1e-4f));
    }
    ASSERT_NO_FATAL_FAILURE(verifySavedPlan(source, context, 0));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaOddDirect,
                         ::testing::Values(WorkspaceMode::ZERO));

class IntegrationGpuGfx1250SdpaSelective : public NativeSdpaVerification
{
protected:
    static constexpr int64_t HQ = 28;
    static constexpr int64_t HKV = 4;
    static constexpr int64_t S = 2048;
    static constexpr int64_t D = 128;
    static constexpr auto TYPE = DataType::BFLOAT16;
    using Bfloat16 = hipdnn_data_sdk::types::bfloat16;

    void initializeBundle(const Graph& /*graph*/,
                          GraphTensorBundle& bundle,
                          unsigned int seed) override
    {
        // Zero Q/K and constant V = O = 0.5 with causal Stats[i] = log(i + 1) give P[i,j] =
        // 1/(i+1) for j <= i, D_i = dP_ij, so dS = 0 => dQ = 0, dK = 0, and exact dV.
        const float dOVal = static_cast<float>(1u + seed % 4u) * 0.125f;
        for(const auto uid : {Q_UID, K_UID, V_UID, O_UID, DO_UID})
        {
            float value = 0.0f;
            if(uid == DO_UID)
            {
                value = dOVal;
            }
            else if(uid == V_UID || uid == O_UID)
            {
                value = 0.5f;
            }
            bundle.getTensor(uid).fillTensorWithValue(value);
        }
        std::vector<float> stats(HQ * S);
        for(int64_t h = 0; h < HQ; ++h)
        {
            for(int64_t i = 0; i < S; ++i)
            {
                stats[static_cast<size_t>(h * S + i)] = std::log(static_cast<float>(i + 1));
            }
        }
        const auto bytes = stats.size() * sizeof(float);
        ASSERT_EQ(bundle.getTensor(STATS_UID).fillWithData(stats.data(), bytes), bytes);
    }

    void compareWithReference(VerificationRun& run, const Graph& /*graph*/) override
    {
        const auto* dO
            = static_cast<const Bfloat16*>(run.cpuBundle.getTensor(DO_UID).rawHostData());
        const double dOVal = static_cast<double>(static_cast<float>(dO[0]));
        const double groupSize = static_cast<double>(HQ / HKV);
        std::vector<double> suffix(S, 0.0);
        double accum = 0.0;
        for(int64_t j = S - 1; j >= 0; --j)
        {
            accum += 1.0 / static_cast<double>(j + 1);
            suffix[static_cast<size_t>(j)] = accum;
        }
        std::vector<Bfloat16> expectedV(static_cast<size_t>(HKV * S * D));
        for(int64_t j = 0; j < S; ++j)
        {
            const auto val = static_cast<Bfloat16>(
                static_cast<float>(groupSize * dOVal * suffix[static_cast<size_t>(j)]));
            for(int64_t h = 0; h < HKV; ++h)
            {
                const size_t base = static_cast<size_t>((j * HKV + h) * D);
                std::fill_n(expectedV.data() + base, D, val);
            }
        }
        for(const auto& output : run.outputs)
        {
            auto& expected = run.cpuBundle.getTensor(output.uid);
            if(output.name == "dV")
            {
                const auto bytes = expectedV.size() * sizeof(Bfloat16);
                ASSERT_EQ(expected.fillWithData(expectedV.data(), bytes), bytes);
            }
            else
            {
                expected.fillTensorWithValue(0.0f);
            }
            auto& actual = run.gpuBundle.getTensor(output.uid);
            actual.markDeviceModified();
            EXPECT_TRUE(output.validator->allClose(expected, actual)) << output.name;
        }
    }
};

TEST_P(IntegrationGpuGfx1250SdpaSelective, SelectiveEngineMatchesReferenceThroughCapture)
{
    constexpr const char* SELECTIVE_ENGINE = "hipkernel:flydsl_sdpa_bwd_selective";
    const std::vector<int64_t> qDims = {1, HQ, S, D};
    const std::vector<int64_t> kvDims = {1, HKV, S, D};
    const std::vector<int64_t> statsDims = {1, HQ, S, 1};
    const std::vector<int64_t> qStrides = {HQ * S * D, D, HQ * D, 1};
    const std::vector<int64_t> kvStrides = {HKV * S * D, D, HKV * D, 1};
    const std::vector<int64_t> statsStrides = {HQ * S, S, 1, 1};

    Graph graph;
    graph.set_io_data_type(TYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto makeBshd = [&](int64_t uid,
                              const char* name,
                              const std::vector<int64_t>& shape,
                              const std::vector<int64_t>& stride) {
        auto tensor = makeTensor(uid, name, TYPE, shape);
        tensor->set_stride(stride);
        return tensor;
    };
    auto stats = makeTensor(STATS_UID, "Stats", DataType::FLOAT, statsDims);
    stats->set_stride(statsStrides);
    SdpaBackwardAttributes attrs;
    attrs.set_name("sdpa_bwd_selective").set_attn_scale(0.0883883476f).set_causal_mask(true);
    auto [dq, dk, dv] = graph.sdpa_backward(makeBshd(Q_UID, "Q", qDims, qStrides),
                                            makeBshd(K_UID, "K", kvDims, kvStrides),
                                            makeBshd(V_UID, "V", kvDims, kvStrides),
                                            makeBshd(O_UID, "O", qDims, qStrides),
                                            makeBshd(DO_UID, "dO", qDims, qStrides),
                                            stats,
                                            attrs);
    setOutput(dq, TYPE, qDims);
    dq->set_name("dQ").set_stride(qStrides);
    setOutput(dk, TYPE, kvDims);
    dk->set_name("dK").set_stride(kvStrides);
    setOutput(dv, TYPE, kvDims);
    dv->set_name("dV").set_stride(kvStrides);

    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, SELECTIVE_ENGINE));
    int64_t selected = 0;
    ASSERT_TRUE(graph.get_execution_plan_engine_id(selected).is_good());
    ASSERT_EQ(selected, engineNameToId(SELECTIVE_ENGINE));

    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-2f, 2e-2f));
    }
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context, -1));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaSelective,
                         ::testing::Values(WorkspaceMode::DEFAULT));
#endif

TEST_P(IntegrationGpuGfx1250SdpaGroupedBackward, ScalarBiasGradientMatchesCpuThroughCapture)
{
    constexpr int64_t SQ = 37;
    constexpr int64_t SK = 73;
    constexpr auto TYPE = DataType::FLOAT;
    const std::vector<int64_t> qDims{1, 1, SQ, HEAD_DIM};
    const std::vector<int64_t> kvDims{1, 1, SK, HEAD_DIM};
    const std::vector<int64_t> scalarDims{1, 1, 1, 1};
    Graph graph;
    graph.set_io_data_type(TYPE).set_intermediate_data_type(TYPE).set_compute_data_type(TYPE);
    const auto bias = makeTensor(BIAS_UID, "Bias", TYPE, scalarDims);
    const auto dbias = makeTensor(DBIAS_UID, "dBias", TYPE, scalarDims);
    setOutput(dbias, TYPE, scalarDims);
    const auto tensor = [&](int64_t uid, const char* name, const std::vector<int64_t>& dims) {
        return makeTensor(uid, name, TYPE, dims);
    };
    auto [dq, dk, dv] = graph.sdpa_backward(
        tensor(Q_UID, "Q", qDims),
        tensor(K_UID, "K", kvDims),
        tensor(V_UID, "V", kvDims),
        tensor(O_UID, "O", qDims),
        tensor(DO_UID, "dO", qDims),
        tensor(STATS_UID, "Stats", {1, 1, SQ, 1}),
        SdpaBackwardAttributes().set_attn_scale(SCALE).set_bias(bias).set_dbias(dbias));
    setOutput(dq, TYPE, qDims);
    setOutput(dk, TYPE, kvDims);
    setOutput(dv, TYPE, kvDims);
    constexpr int64_t DELTA_ONLY = SQ * sizeof(float) + alignof(float) - 1;
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, GROUPED_BACKWARD_ENGINE_NAME));
    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv, dbias})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 2e-4f));
    }
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context, DELTA_ONLY));
}

class IntegrationGpuGfx1250SdpaPaddedDecodeBackward : public NativeSdpaVerification
{
};

TEST_P(IntegrationGpuGfx1250SdpaPaddedDecodeBackward, UsesSavedStateAndOverwritesAllGradients)
{
    constexpr int64_t B = 4;
    constexpr int64_t H = 9;
    constexpr int64_t K = 147;
    constexpr int64_t D = 128;
    constexpr int64_t DQ_UID = 7;
    constexpr int64_t DK_UID = 8;
    constexpr int64_t DV_UID = 9;
    constexpr int64_t QLEN_UID = 12;
    constexpr int64_t KLEN_UID = 13;
    constexpr auto TYPE = DataType::BFLOAT16;
    const auto packed = [](int64_t uid, const char* name, int64_t seq) {
        auto result = makeTensor(uid, name, TYPE, {B, H, seq, D});
        result->set_stride({seq * H * D, D, H * D, 1});
        return result;
    };
    Graph graph;
    graph.set_io_data_type(TYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    SdpaBackwardAttributes attributes;
    attributes.set_attn_scale(SCALE)
        .set_diagonal_alignment(DiagonalAlignment::TOP_LEFT)
        .set_diagonal_band_right_bound(0)
        .set_padding_mask(true)
        .set_seq_len_q(makeTensor(QLEN_UID, "QLength", DataType::INT32, {B, 1, 1, 1}))
        .set_seq_len_kv(makeTensor(KLEN_UID, "KVLength", DataType::INT32, {B, 1, 1, 1}));
    auto [dq, dk, dv]
        = graph.sdpa_backward(packed(Q_UID, "Q", 1),
                              packed(K_UID, "K", K),
                              packed(V_UID, "V", K),
                              packed(O_UID, "O", 1),
                              packed(DO_UID, "dO", 1),
                              makeTensor(STATS_UID, "Stats", DataType::FLOAT, {B, H, 1, 1}),
                              attributes);
    dq->set_uid(DQ_UID)
        .set_output(true)
        .set_data_type(TYPE)
        .set_dim({B, H, 1, D})
        .set_stride({H * D, D, H * D, 1});
    for(const auto& grad : {dk, dv})
    {
        grad->set_output(true)
            .set_data_type(TYPE)
            .set_dim({B, H, K, D})
            .set_stride({K * H * D, D, H * D, 1});
    }
    dk->set_uid(DK_UID);
    dv->set_uid(DV_UID);
    ASSERT_TRUE(graph.validate().is_good());
    ASSERT_TRUE(graph.build_operation_graph(_handle).is_good());
    // The preferred FlyDSL decode plan needs dQ partials. At zero workspace
    // ordinary plan selection must still reach the native implementation.
    graph.deselect_workspace_greater_than(0);
    ASSERT_TRUE(graph.create_execution_plans({HeuristicMode::FALLBACK}).is_good());
    ASSERT_TRUE(graph.check_support().is_good());
    ASSERT_TRUE(graph.build_plans().is_good());
    int64_t selected = 0;
    ASSERT_TRUE(graph.get_execution_plan_engine_id(selected).is_good());
    ASSERT_EQ(selected, engineNameToId(GROUPED_BACKWARD_ENGINE_NAME));
    int64_t scratch = -1;
    ASSERT_EQ(graph.get_workspace_size(scratch).code, ErrorCode::OK);
    ASSERT_EQ(scratch, 0);

    constexpr size_t Q_ELEMENTS = B * H * D;
    constexpr size_t KV_ELEMENTS = B * K * H * D;
    Workspace q(Q_ELEMENTS * 2);
    Workspace o(Q_ELEMENTS * 2);
    Workspace dout(Q_ELEMENTS * 2);
    Workspace dqOut(Q_ELEMENTS * 2);
    Workspace k(KV_ELEMENTS * 2);
    Workspace v(KV_ELEMENTS * 2);
    Workspace dkOut(KV_ELEMENTS * 2);
    Workspace dvOut(KV_ELEMENTS * 2);
    Workspace lse(B * H * sizeof(float));
    Workspace qlen(B * sizeof(int32_t));
    Workspace klen(B * sizeof(int32_t));
    const auto upload = [](Workspace<>& buffer, const auto& data) {
        EXPECT_EQ(hipMemcpy(buffer.get(),
                            data.data(),
                            data.size() * sizeof(data.front()),
                            hipMemcpyHostToDevice),
                  hipSuccess);
    };
    upload(q, std::vector<uint16_t>(Q_ELEMENTS, 0x3e80)); // 0.25
    upload(o, std::vector<uint16_t>(Q_ELEMENTS, 0));
    upload(dout, std::vector<uint16_t>(Q_ELEMENTS, 0x3c00)); // 1/128
    auto kv = std::vector<uint16_t>(KV_ELEMENTS, 0x7fc0); // Masked keys are NaN.
    for(size_t b = 0; b < B; ++b)
    {
        std::fill_n(kv.begin() + static_cast<std::ptrdiff_t>(b * K * H * D), H * D, 0x3f00);
    }
    upload(k, kv); // Key zero is 0.5.
    for(size_t b = 0; b < B; ++b)
    {
        std::fill_n(kv.begin() + static_cast<std::ptrdiff_t>(b * K * H * D), H * D, 0x3f80);
    }
    upload(v, kv); // Value zero is 1.
    std::vector<float> stats(B * H, 2.0f + std::log(2.0f));
    std::fill_n(stats.end() - H, H, -std::numeric_limits<float>::infinity());
    upload(lse, stats);
    upload(qlen, std::vector<int32_t>{1, 0, 1, 1});
    upload(klen, std::vector<int32_t>{147, 147, 0, 147});
    std::unordered_map<int64_t, void*> pack{{Q_UID, q.get()},
                                            {K_UID, k.get()},
                                            {V_UID, v.get()},
                                            {O_UID, o.get()},
                                            {DO_UID, dout.get()},
                                            {STATS_UID, lse.get()},
                                            {DQ_UID, dqOut.get()},
                                            {DK_UID, dkOut.get()},
                                            {DV_UID, dvOut.get()},
                                            {QLEN_UID, qlen.get()},
                                            {KLEN_UID, klen.get()}};
    const auto check = [](Workspace<>& out, size_t elements, uint16_t firstBatchValue) {
        std::vector<uint16_t> actual(elements);
        std::vector<uint16_t> expected(elements, 0);
        std::fill_n(expected.begin(), H * D, firstBatchValue);
        ASSERT_EQ(hipMemcpy(actual.data(), out.get(), elements * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
        EXPECT_EQ(mismatch.first - actual.begin(), static_cast<std::ptrdiff_t>(elements));
    };
    const auto poison = [&] {
        ASSERT_EQ(hipMemsetAsync(dqOut.get(), 0xff, Q_ELEMENTS * 2, stream()), hipSuccess);
        ASSERT_EQ(hipMemsetAsync(dkOut.get(), 0xff, KV_ELEMENTS * 2, stream()), hipSuccess);
        ASSERT_EQ(hipMemsetAsync(dvOut.get(), 0xff, KV_ELEMENTS * 2, stream()), hipSuccess);
    };
    ASSERT_NO_FATAL_FAILURE(poison());
    ASSERT_EQ(graph.execute(_handle, pack, nullptr).code, ErrorCode::OK);
    ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
    check(dqOut, Q_ELEMENTS, 0x3d00);
    check(dkOut, KV_ELEMENTS, 0x3c80);
    check(dvOut, KV_ELEMENTS, 0x3b80);
    CapturedGraph captured;
    ASSERT_EQ(hipStreamBeginCapture(stream(), hipStreamCaptureModeThreadLocal), hipSuccess);
    const auto result = graph.execute(_handle, pack, nullptr);
    ASSERT_EQ(hipStreamEndCapture(stream(), &captured.graph), hipSuccess);
    ASSERT_EQ(result.code, ErrorCode::OK);
    ASSERT_EQ(hipGraphInstantiate(&captured.executable, captured.graph, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_NO_FATAL_FAILURE(poison());
    ASSERT_EQ(hipGraphLaunch(captured.executable, stream()), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream()), hipSuccess);
    check(dqOut, Q_ELEMENTS, 0x3d00);
    check(dkOut, KV_ELEMENTS, 0x3c80);
    check(dvOut, KV_ELEMENTS, 0x3b80);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaPaddedDecodeBackward,
                         ::testing::Values(WorkspaceMode::ZERO));

using IntegrationGpuGfx1250SdpaSingleVisibleBackward = IntegrationGpuGfx1250SdpaGroupedBackward;

TEST_P(IntegrationGpuGfx1250SdpaSingleVisibleBackward, DenseMlaMatchesCpuThroughCapture)
{
    constexpr int64_t B = 2;
    constexpr int64_t H = 4;
    constexpr int64_t SK = 33;
    constexpr int64_t DQK = 576;
    constexpr int64_t DV = 512;
    constexpr auto DTYPE = DataType::BFLOAT16;
    _scale = 1.0F / std::sqrt(static_cast<float>(DQK));
    _causalTopLeft = true;

    const std::vector<int64_t> qDims{B, H, 1, DQK};
    const std::vector<int64_t> kDims{B, 1, SK, DQK};
    const std::vector<int64_t> vDims{B, 1, SK, DV};
    const std::vector<int64_t> oDims{B, H, 1, DV};
    const std::vector<int64_t> statsDims{B, H, 1, 1};
    const auto setBshd
        = [](const std::shared_ptr<TensorAttributes>& tensor, const std::vector<int64_t>& dims) {
              tensor->set_stride({dims[1] * dims[2] * dims[3], dims[3], dims[1] * dims[3], 1});
          };
    const auto makeBshd = [&](int64_t uid, const char* name, const std::vector<int64_t>& dims) {
        auto tensor = makeTensor(uid, name, DTYPE, dims);
        setBshd(tensor, dims);
        return tensor;
    };

    Graph graph;
    graph.set_io_data_type(DTYPE)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    SdpaBackwardAttributes attributes;
    attributes.set_attn_scale(_scale)
        .set_diagonal_alignment(DiagonalAlignment::TOP_LEFT)
        .set_diagonal_band_right_bound(0);
    const auto stats = makeTensor(STATS_UID, "Stats", DataType::FLOAT, statsDims);
    setBshd(stats, statsDims);
    auto [dq, dk, dv] = graph.sdpa_backward(makeBshd(Q_UID, "Q", qDims),
                                            makeBshd(K_UID, "K", kDims),
                                            makeBshd(V_UID, "V", vDims),
                                            makeBshd(O_UID, "O", oDims),
                                            makeBshd(DO_UID, "dO", oDims),
                                            stats,
                                            attributes);
    dq->set_name("dQ");
    dk->set_name("dK");
    dv->set_name("dV");
    setOutput(dq, DTYPE, qDims);
    setOutput(dk, DTYPE, kDims);
    setOutput(dv, DTYPE, vDims);
    setBshd(dq, qDims);
    setBshd(dk, kDims);
    setBshd(dv, vDims);
    ASSERT_NO_FATAL_FAILURE(buildPinnedPlan(graph, GROUPED_BACKWARD_ENGINE_NAME));

    GraphVerificationContext context(graph);
    for(const auto& grad : {dq, dk, dv})
    {
        ASSERT_NO_FATAL_FAILURE(registerValidator(context, grad, 3e-3f, 1e-2f));
    }
    ASSERT_NO_FATAL_FAILURE(verifyEagerAndReplay(graph, context));
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaSingleVisibleBackward,
                         ::testing::Values(WorkspaceMode::ZERO));

auto workspaceModeName(const ::testing::TestParamInfo<WorkspaceMode>& info)
{
    return info.param == WorkspaceMode::ZERO ? "ZeroWorkspace" : "DefaultWorkspace";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaPagedSplitKv,
                         ::testing::Values(WorkspaceMode::DEFAULT),
                         workspaceModeName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaSplitKv,
                         ::testing::Values(WorkspaceMode::DEFAULT),
                         workspaceModeName);

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx1250SdpaGroupedBackward,
                         ::testing::Values(WorkspaceMode::DEFAULT),
                         workspaceModeName);

} // namespace
} // namespace hip_kernel_provider
