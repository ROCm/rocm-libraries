// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_backend.h>
#include <hipdnn_frontend/Graph.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using namespace hip_kernel_provider::test_utilities;

/**
 * @file IntegrationGpuGfx942AttentionUnified3dMetadataFill.cpp
 * @brief hipkernel:Gfx942AttentionUnified3d with its seqused_k and cu_seqlens_q written by the
 *        on-stream metadata fill kernel instead of a host copy, end to end through the
 *        frontend on a gfx942 device.
 *
 * Two properties, each against the CPU reference:
 *
 *  - The fill runs on EVERY execute. One workspace is reused for two executes and filled with
 *    0xFF (-1 in every int the fill writes) before each, so an execute that left the arrays
 *    to a previous execute reads -1 lengths. Batch 1 and batch 257 are run: 257 is the first
 *    batch past the 256 entries the retired pinned query-offset buffer started with.
 *
 *  - A captured execute() replays correctly. The fill's arguments are baked into the graph
 *    at capture, so the graph is replayed twice with the workspace and the output poisoned
 *    before each replay, then again after the plan, the graph objects and the handle that
 *    built it are destroyed. The same flow runs under a global and a thread-local capture.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

constexpr ServedEngine ENGINE{"hipkernel:Gfx942AttentionUnified3d", "gfx942"};

struct FillCase
{
    const char* name;
    int64_t batch;
    hipStreamCaptureMode captureMode;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const FillCase& fillCase, std::ostream* os)
{
    *os << fillCase.name;
}

/// One single-token decode graph, GQA 32 / 8 at D128, a short key length so the CPU reference
/// stays cheap at batch 257. Q/O are BSHD, K/V BSHD, scale 1/sqrt(D), bottom-right causal band.
IngestorSdpaGraphSpec decodeSpec(int64_t batch)
{
    return IngestorSdpaGraphSpec{DataType::BFLOAT16,
                                 /*headSize=*/128,
                                 /*queryHeads=*/32,
                                 /*kvHeads=*/8,
                                 SdpaMask::BOUNDS_BOTTOM_RIGHT,
                                 batch,
                                 /*seqQ=*/1,
                                 /*seqKv=*/64};
}

template <typename Handle, typename Deleter>
using Owned = std::unique_ptr<std::remove_pointer_t<Handle>, Deleter>;

/// The engine's default plan for one graph, executed by hand on a workspace the test owns, so
/// that workspace can be poisoned between executes (the harness allocates a fresh one for
/// each execute).
template <typename Param>
class FillFixture : public ServedEngineHarness<Param>
{
protected:
    explicit FillFixture(const std::string& cacheTag)
        : ServedEngineHarness<Param>(ENGINE, cacheTag)
    {
    }

    /// 0xFF bytes: -1 in every int the fill writes, NaN in the f32 scratch.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemset(workspace, 0xFF, bytes), hipSuccess);
        }
    }

    /// The four frontend steps with the plan forced to this engine and its default knobs.
    void buildThePlan(Graph& graph)
    {
        ASSERT_NO_FATAL_FAILURE(this->buildOperationGraphTheEngineOffersToServe(graph));
        auto result = graph.create_execution_plan_ext(this->engineId(), {});
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.check_support();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        result = graph.build_plans();
        ASSERT_EQ(result.code, ErrorCode::OK) << result.err_msg;
    }

    /// Fills every output of @p run with 0xFF on the stream (NaN in bf16), so an output the
    /// next execution does not write fails the comparison.
    void poisonOutputs(VerificationRun& run, const std::unordered_map<int64_t, void*>& buffers)
    {
        for(const int64_t uid : run.gpuBundle.outputTensorIds)
        {
            const auto& tensor = run.gpuBundle.getTensor(uid);
            ASSERT_EQ(hipMemsetAsync(buffers.at(uid),
                                     0xFF,
                                     tensor.elementSpace() * tensor.elementSize(),
                                     this->_stream),
                      hipSuccess);
        }
    }

    /// Compares every output of @p run with the CPU reference the first harness execute made.
    void validateOutputs(VerificationRun& run)
    {
        for(const auto& output : run.outputs)
        {
            const auto& cpuTensor = run.cpuBundle.tensors.at(output.uid);
            const auto& gpuTensor = run.gpuBundle.tensors.at(output.uid);
            gpuTensor->markDeviceModified();
            ASSERT_TRUE(output.validator->allClose(*cpuTensor, *gpuTensor))
                << "Mismatch found in tensor with id: " << output.uid << ", name: " << output.name;
        }
    }

    int64_t workspaceBytes(Graph& graph)
    {
        int64_t bytes = -1;
        const auto result = graph.get_workspace_size(bytes);
        EXPECT_EQ(result.code, ErrorCode::OK) << result.err_msg;
        EXPECT_GT(bytes, 0) << "the plan has no workspace, so it has no metadata to fill";
        return bytes;
    }
};

class IntegrationGpuGfx942AttentionUnified3dMetadataFill : public FillFixture<FillCase>
{
protected:
    IntegrationGpuGfx942AttentionUnified3dMetadataFill()
        : FillFixture<FillCase>(std::string("gfx942-unified-3d-fill-") + GetParam().name)
    {
    }
};

class IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture : public FillFixture<FillCase>
{
protected:
    IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture()
        : FillFixture<FillCase>(std::string("gfx942-unified-3d-fill-capture-") + GetParam().name)
    {
    }
};

} // namespace

/// The first execute is the harness's (a fresh, poisoned workspace; it also makes the CPU
/// reference). Two more run on one workspace of the test's own, which is filled with 0xFF
/// again before each: the second of them would read -1 lengths if the fill ran only once.
TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFill,
       MatchesTheCpuReferenceWhenTheWorkspaceIsPoisonedBetweenExecutes)
{
    const auto& testCase = GetParam();
    const auto sdpa = detail::buildSdpaGraph(testCase.name, decodeSpec(testCase.batch));
    ASSERT_NO_FATAL_FAILURE(buildThePlan(*sdpa.graph));

    GraphVerificationContext context(*sdpa.graph);
    const float tolerance = detail::sdpaForwardTolerance(DataType::BFLOAT16);
    registerValidator(context, sdpa.output, tolerance, tolerance);
    VerificationRun run;
    ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/0, run));
    ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *sdpa.graph, _handle));

    const auto bytes = static_cast<size_t>(workspaceBytes(*sdpa.graph));
    void* rawWorkspace = nullptr;
    ASSERT_EQ(hipMalloc(&rawWorkspace, bytes), hipSuccess);
    const Owned<void*, hipError_t (*)(void*)> workspace(rawWorkspace, hipFree);
    auto buffers = run.gpuBundle.toDeviceVariantPack();

    for(int execution = 0; execution < 2; ++execution)
    {
        SCOPED_TRACE("execution " + std::to_string(execution) + " on the reused workspace");
        ASSERT_EQ(hipMemsetAsync(rawWorkspace, 0xFF, bytes, _stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(poisonOutputs(run, buffers));
        const auto executed = sdpa.graph->execute(_handle, buffers, rawWorkspace);
        ASSERT_EQ(executed.code, ErrorCode::OK) << executed.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(validateOutputs(run));
    }
}

/// An execute captured into a HIP graph keeps working with nothing of the plan left. Modelled
/// on the captured replay of the dgrad engine's record tables: instantiate once, replay twice
/// with the workspace and the output poisoned before each replay, then destroy the plan (its
/// graph objects), replay twice more, then destroy the handle and replay once more. The fill
/// kernel's arguments were copied into the graph at capture, so no replay may read anything the
/// plan or the capturing frame owned.
TEST_P(IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture,
       ReplaysAfterThePlanAndTheHandleAreDestroyed)
{
    const auto& testCase = GetParam();
    auto sdpa = detail::buildSdpaGraph(testCase.name, decodeSpec(testCase.batch));
    ASSERT_NO_FATAL_FAILURE(buildThePlan(*sdpa.graph));

    VerificationRun run;
    {
        GraphVerificationContext context(*sdpa.graph);
        const float tolerance = detail::sdpaForwardTolerance(DataType::BFLOAT16);
        registerValidator(context, sdpa.output, tolerance, tolerance);
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/0, run));
    }
    // The reference, from an ordinary execute.
    ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *sdpa.graph, _handle));

    const auto bytes = static_cast<size_t>(workspaceBytes(*sdpa.graph));
    void* rawWorkspace = nullptr;
    ASSERT_EQ(hipMalloc(&rawWorkspace, bytes), hipSuccess);
    const Owned<void*, hipError_t (*)(void*)> workspace(rawWorkspace, hipFree);
    auto buffers = run.gpuBundle.toDeviceVariantPack();

    hipGraph_t captured = nullptr;
    ASSERT_EQ(hipStreamBeginCapture(_stream, testCase.captureMode), hipSuccess);
    const auto executed = sdpa.graph->execute(_handle, buffers, rawWorkspace);
    const hipError_t ended = hipStreamEndCapture(_stream, &captured);
    const Owned<hipGraph_t, hipError_t (*)(hipGraph_t)> capturedOwner(captured, hipGraphDestroy);
    ASSERT_EQ(executed.code, ErrorCode::OK) << executed.err_msg;
    ASSERT_EQ(ended, hipSuccess) << hipGetErrorString(ended);
    ASSERT_NE(captured, nullptr);
    hipGraphExec_t rawInstance = nullptr;
    ASSERT_EQ(hipGraphInstantiate(&rawInstance, captured, nullptr, nullptr, 0), hipSuccess);
    const Owned<hipGraphExec_t, hipError_t (*)(hipGraphExec_t)> instance(rawInstance,
                                                                         hipGraphExecDestroy);

    const auto replay = [&](const std::string& label) {
        SCOPED_TRACE(label);
        ASSERT_EQ(hipMemsetAsync(rawWorkspace, 0xFF, bytes, _stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(poisonOutputs(run, buffers));
        ASSERT_EQ(hipGraphLaunch(rawInstance, _stream), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(validateOutputs(run));
    };

    ASSERT_NO_FATAL_FAILURE(replay("replay 0, plan alive"));
    ASSERT_NO_FATAL_FAILURE(replay("replay 1, plan alive"));

    // Nothing but the graph's own copy of the arguments may be used from here on. The graph
    // object must really go: it is the only owner of the plan.
    ASSERT_EQ(sdpa.graph.use_count(), 1);
    sdpa.graph.reset();
    ASSERT_NO_FATAL_FAILURE(replay("replay 2, plan destroyed"));
    ASSERT_NO_FATAL_FAILURE(replay("replay 3, plan destroyed"));

    ASSERT_EQ(hipdnnDestroy(_handle), HIPDNN_STATUS_SUCCESS);
    _handle = nullptr;
    ASSERT_NO_FATAL_FAILURE(replay("replay 4, plan and handle destroyed"));
}

namespace
{

std::vector<FillCase> reusedWorkspaceCases()
{
    return {
        {"Batch1", 1, hipStreamCaptureModeGlobal},
        {"Batch257", 257, hipStreamCaptureModeGlobal},
    };
}

std::vector<FillCase> captureCases()
{
    return {
        {"Batch1Global", 1, hipStreamCaptureModeGlobal},
        {"Batch1ThreadLocal", 1, hipStreamCaptureModeThreadLocal},
        {"Batch257Global", 257, hipStreamCaptureModeGlobal},
        {"Batch257ThreadLocal", 257, hipStreamCaptureModeThreadLocal},
    };
}

} // namespace

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified3dMetadataFill,
                         ::testing::ValuesIn(reusedWorkspaceCases()),
                         [](const ::testing::TestParamInfo<FillCase>& info) {
                             return std::string(info.param.name);
                         });

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuGfx942AttentionUnified3dMetadataFillCapture,
                         ::testing::ValuesIn(captureCases()),
                         [](const ::testing::TestParamInfo<FillCase>& info) {
                             return std::string(info.param.name);
                         });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
