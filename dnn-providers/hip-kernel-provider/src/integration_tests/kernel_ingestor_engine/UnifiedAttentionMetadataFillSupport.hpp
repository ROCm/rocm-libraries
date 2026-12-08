// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <unordered_map>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_backend.h>
#include <hipdnn_frontend/Graph.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "CapturedGraphNodes.hpp"
#include "IngestorIntegrationSupport.hpp"

/**
 * @file UnifiedAttentionMetadataFillSupport.hpp
 * @brief The fixture and the scenarios the unified attention engines' metadata tests share.
 *
 * Each unified attention engine writes int32 metadata arrays (block tables, sequence lengths,
 * query offsets) into the workspace the caller hands to execute(). These scenarios pin what
 * that must mean for a caller, whichever way the engine writes them:
 *
 *  - Every execute() writes them. One workspace is reused for two executes and filled with
 *    0xFF (-1 in every int the engine writes, NaN in an f32 scratch) before each, so an
 *    execute that left the arrays to a previous execute reads -1 lengths and indices.
 *
 *  - A captured execute() replays correctly while the plan is alive. Whatever the engine
 *    enqueued is baked into the graph at capture, so the graph is replayed twice with the
 *    workspace and the output poisoned before each replay. The captured graph holds no memcpy
 *    node and no memset node (expectCapturedGraphHasNoMemcpyOrMemsetNode): the metadata is
 *    written by a kernel, not copied from the host, and that holds whether or not the outputs
 *    happen to compare equal.
 *
 *  - A captured execute() keeps replaying after the plan, its graph objects and the handle that
 *    built it are destroyed (expectCapturedReplaysSurviveThePlanAndTheHandle). It holds only for
 *    an engine that enqueues nothing that reads memory the plan owns: an engine that copies a
 *    plan-owned host image with a captured copy fails it, because the replay reads freed memory.
 *    Every unified engine's tests run it, since every one writes its metadata on the stream (the
 *    gfx942 3D example carries its own copy).
 *
 * All three compare with the CPU reference the harness computes from the same inputs. The
 * including test file chooses the shapes: each is large enough that the identity block table
 * has more than 256 entries, which is more than one workgroup of a fill launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

template <typename Handle, typename Deleter>
using OwnedHandle = std::unique_ptr<std::remove_pointer_t<Handle>, Deleter>;

/// One engine, one graph and, for the captured scenario, the capture mode.
struct FillCase
{
    const char* name;
    ServedEngine engine;
    IngestorSdpaGraphSpec spec;
    hipStreamCaptureMode captureMode;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
inline void PrintTo(const FillCase& fillCase, std::ostream* os)
{
    *os << fillCase.name;
}

/// Names a test case's parameter for the gtest instantiation.
inline std::string fillCaseName(const ::testing::TestParamInfo<FillCase>& info)
{
    return info.param.name;
}

/// The engine's default plan for one graph, executed by hand on a workspace the test owns, so
/// that workspace can be poisoned between executes (the harness allocates a fresh one for each
/// execute of its own).
class MetadataFillFixture : public ServedEngineHarness<FillCase>
{
protected:
    /// @p cacheTagPrefix, then the case name, names the cache root private to this test case.
    explicit MetadataFillFixture(const std::string& cacheTagPrefix)
        : ServedEngineHarness<FillCase>(GetParam().engine, cacheTagPrefix + GetParam().name)
    {
    }

    /// 0xFF bytes: -1 in every int the engine writes, NaN in the f32 scratch.
    void prepareWorkspace(void* workspace, size_t bytes) override
    {
        if(bytes > 0)
        {
            ASSERT_EQ(hipMemset(workspace, 0xFF, bytes), hipSuccess);
        }
    }

    /// The four frontend steps with the plan forced to this engine and its default knobs.
    void buildThePlan(hipdnn_frontend::graph::Graph& graph)
    {
        ASSERT_NO_FATAL_FAILURE(this->buildOperationGraphTheEngineOffersToServe(graph));
        auto result = graph.create_execution_plan_ext(this->engineId(), {});
        ASSERT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
        result = graph.check_support();
        ASSERT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
        result = graph.build_plans();
        ASSERT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
    }

    /// Fills every output of @p run with 0xFF on the stream (NaN in bf16), so an output the
    /// next execution does not write fails the comparison.
    void poisonOutputs(test_utilities::VerificationRun& run,
                       const std::unordered_map<int64_t, void*>& buffers)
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
    static void validateOutputs(test_utilities::VerificationRun& run)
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

    static int64_t workspaceBytes(hipdnn_frontend::graph::Graph& graph)
    {
        int64_t bytes = -1;
        const auto result = graph.get_workspace_size(bytes);
        EXPECT_EQ(result.code, hipdnn_frontend::ErrorCode::OK) << result.err_msg;
        EXPECT_GT(bytes, 0) << "the plan has no workspace, so it has no metadata to write";
        return bytes;
    }

    /// The first execute is the harness's (a fresh, poisoned workspace; it also makes the CPU
    /// reference). Two more run on one workspace of the test's own, which is filled with 0xFF
    /// again before each: the second of them would read -1 metadata if the engine wrote it only
    /// once.
    void expectEveryExecuteWritesItsMetadata()
    {
        const auto& testCase = GetParam();
        const auto sdpa = detail::buildSdpaGraph(testCase.name, testCase.spec);
        ASSERT_NO_FATAL_FAILURE(buildThePlan(*sdpa.graph));

        test_utilities::GraphVerificationContext context(*sdpa.graph);
        const float tolerance = detail::sdpaForwardTolerance(testCase.spec.dataType);
        registerValidator(context, sdpa.output, tolerance, tolerance);
        test_utilities::VerificationRun run;
        ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/0, run));
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *sdpa.graph, _handle));

        const auto bytes = static_cast<size_t>(workspaceBytes(*sdpa.graph));
        void* rawWorkspace = nullptr;
        ASSERT_EQ(hipMalloc(&rawWorkspace, bytes), hipSuccess);
        const OwnedHandle<void*, hipError_t (*)(void*)> workspace(rawWorkspace, hipFree);
        auto buffers = run.gpuBundle.toDeviceVariantPack();

        for(int execution = 0; execution < 2; ++execution)
        {
            SCOPED_TRACE("execution " + std::to_string(execution) + " on the reused workspace");
            ASSERT_EQ(hipMemsetAsync(rawWorkspace, 0xFF, bytes, _stream), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(poisonOutputs(run, buffers));
            const auto executed = sdpa.graph->execute(_handle, buffers, rawWorkspace);
            ASSERT_EQ(executed.code, hipdnn_frontend::ErrorCode::OK) << executed.err_msg;
            ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(validateOutputs(run));
        }
    }

    /// An execute captured into a HIP graph replays correctly while the plan that was captured
    /// is still alive: instantiate once and replay twice, with the workspace and the output
    /// poisoned before each replay.
    void expectCapturedReplaysWhileThePlanIsAlive()
    {
        replayCaptured(/*thenDestroyThePlan=*/false);
    }

    /// An engine that copies a plan-owned host image fails it.
    ///
    /// An execute captured into a HIP graph keeps working with nothing of the plan left:
    /// instantiate once, replay twice with the workspace and the output poisoned before each
    /// replay, then destroy the plan (its graph objects), replay twice more, then destroy the
    /// handle and replay once more. Whatever the engine enqueued was copied into the graph at
    /// capture, so no replay may read anything the plan or the capturing frame owned: an engine
    /// that copies its metadata from memory the plan owns fails here, because the captured copy
    /// reads that memory at every replay, after the plan has freed it.
    void expectCapturedReplaysSurviveThePlanAndTheHandle()
    {
        replayCaptured(/*thenDestroyThePlan=*/true);
    }

private:
    void replayCaptured(bool thenDestroyThePlan)
    {
        const auto& testCase = GetParam();
        auto sdpa = detail::buildSdpaGraph(testCase.name, testCase.spec);
        ASSERT_NO_FATAL_FAILURE(buildThePlan(*sdpa.graph));

        test_utilities::VerificationRun run;
        {
            test_utilities::GraphVerificationContext context(*sdpa.graph);
            const float tolerance = detail::sdpaForwardTolerance(testCase.spec.dataType);
            registerValidator(context, sdpa.output, tolerance, tolerance);
            ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/0, run));
        }
        // The reference, from an ordinary execute. It also loads the engine's modules, which a
        // capture in global mode could not do.
        ASSERT_NO_FATAL_FAILURE(executeAndValidate(run, *sdpa.graph, _handle));

        const auto bytes = static_cast<size_t>(workspaceBytes(*sdpa.graph));
        void* rawWorkspace = nullptr;
        ASSERT_EQ(hipMalloc(&rawWorkspace, bytes), hipSuccess);
        const OwnedHandle<void*, hipError_t (*)(void*)> workspace(rawWorkspace, hipFree);
        auto buffers = run.gpuBundle.toDeviceVariantPack();

        hipGraph_t captured = nullptr;
        ASSERT_EQ(hipStreamBeginCapture(_stream, testCase.captureMode), hipSuccess);
        const auto executed = sdpa.graph->execute(_handle, buffers, rawWorkspace);
        const hipError_t ended = hipStreamEndCapture(_stream, &captured);
        const OwnedHandle<hipGraph_t, hipError_t (*)(hipGraph_t)> capturedOwner(captured,
                                                                                hipGraphDestroy);
        ASSERT_EQ(executed.code, hipdnn_frontend::ErrorCode::OK) << executed.err_msg;
        ASSERT_EQ(ended, hipSuccess) << hipGetErrorString(ended);
        ASSERT_NE(captured, nullptr);
        ASSERT_NO_FATAL_FAILURE(expectCapturedGraphHasNoMemcpyOrMemsetNode(captured));
        hipGraphExec_t rawInstance = nullptr;
        ASSERT_EQ(hipGraphInstantiate(&rawInstance, captured, nullptr, nullptr, 0), hipSuccess);
        const OwnedHandle<hipGraphExec_t, hipError_t (*)(hipGraphExec_t)> instance(
            rawInstance, hipGraphExecDestroy);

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
        if(!thenDestroyThePlan)
        {
            return;
        }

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
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
