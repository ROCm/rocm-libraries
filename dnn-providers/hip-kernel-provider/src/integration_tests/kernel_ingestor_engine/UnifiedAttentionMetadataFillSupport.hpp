// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <algorithm>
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
 *    Every unified engine's tests run it, since every one writes its metadata on the stream.
 *
 *  - A host with two or more devices of the engine's architecture runs a plan on each of them
 *    (MultiDeviceMetadataFillFixture), and the case skips on any other host. The fill kernel's
 *    module is loaded once per device ordinal, because a module belongs to the device that was
 *    current when it loaded and a launch of it from another device fails with an invalid
 *    resource handle. Each device runs a plan of its own, built on a handle whose stream is on
 *    that device, so every device's fill module is loaded by that device's own plan build:
 *    expectEachDeviceRunsItsOwnPlan runs them one after the other, and
 *    expectTwoDevicesRunTheirOwnPlansInterleaved keeps the plans of two devices alive together
 *    and runs them in turn. Every unified engine shares the per-ordinal module cache, so every
 *    engine's tests instantiate these. Run each of these cases alone, in a fresh process, to
 *    see the module of the second device load cold.
 *
 * All of them compare with the CPU reference the harness computes from the same inputs. The
 * including test file chooses the shapes: each is large enough that the identity block table
 * has more than 256 entries, which is more than one workgroup of a fill launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

template <typename Handle, typename Deleter>
using OwnedHandle = std::unique_ptr<std::remove_pointer_t<Handle>, Deleter>;

/// The most devices the multi-device cases use: enough to show that a third and a fourth
/// ordinal behave like the second, without making the run long on a full node.
constexpr int MAX_DEVICES = 4;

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

/// A handle with a stream of its own on one device. The stream is what names the device a
/// handle runs on: a plan builds for the device of its handle's stream.
struct DeviceSession
{
    DeviceSession() = default;
    DeviceSession(const DeviceSession&) = delete;
    DeviceSession& operator=(const DeviceSession&) = delete;
    DeviceSession(DeviceSession&&) = delete;
    DeviceSession& operator=(DeviceSession&&) = delete;

    ~DeviceSession()
    {
        if(handle != nullptr)
        {
            static_cast<void>(hipdnnDestroy(handle));
        }
        if(stream != nullptr)
        {
            static_cast<void>(hipStreamDestroy(stream));
        }
    }

    int ordinal = 0;
    hipdnnHandle_t handle = nullptr;
    hipStream_t stream = nullptr;
};

/// One device's side of a multi-device case: its session, its graph with the plan built on
/// that session's handle, the tensors and CPU reference of one run, and a workspace of its own
/// on that device. Members are listed in the order they must be destroyed in, reversed: the
/// workspace, the tensors and the plan go before the handle the plan was built on.
struct DevicePlan
{
    DeviceSession session;
    SdpaGraph sdpa;
    test_utilities::VerificationRun run;
    size_t workspaceBytes = 0;
    OwnedHandle<void*, hipError_t (*)(void*)> workspace{nullptr, hipFree};
};

/// The multi-device scenarios: each device gets a session (a handle with a stream on that
/// device) and a plan built on it, and the plan only ever runs under that session. The
/// harness's handle and stream stay device 0's; every step for a device runs with that device's
/// session swapped in, so the harness's own build and execute steps, and the reference
/// comparison of the single-device scenarios, serve each device.
class MultiDeviceMetadataFillFixture : public MetadataFillFixture
{
protected:
    explicit MultiDeviceMetadataFillFixture(const std::string& cacheTagPrefix)
        : MetadataFillFixture(cacheTagPrefix)
    {
    }

    /// Each of the first few devices builds a plan on a handle of its own and runs it: the fill
    /// module is loaded on that device's ordinal at plan build, and the launch finds that
    /// device's function. A cache that held one function per architecture instead of one per
    /// ordinal would hand the second device the first device's function, and the launch would
    /// fail.
    void expectEachDeviceRunsItsOwnPlan()
    {
        std::string skipReason;
        const auto ordinals = deviceOrdinals(skipReason);
        if(ordinals.empty())
        {
            GTEST_SKIP() << skipReason;
        }

        for(const int ordinal : ordinals)
        {
            SCOPED_TRACE("device " + std::to_string(ordinal));
            DevicePlan plan;
            ASSERT_NO_FATAL_FAILURE(buildPlanAndRunOnce(ordinal, plan));
            ASSERT_NO_FATAL_FAILURE(executeOnPoisonedWorkspace(plan));
        }
    }

    /// A plan on device 0 and a plan on device 1 are alive together and run in turn, twice
    /// each, so every launch finds the function of the device it runs on after the other
    /// device's module has loaded. Both are compared with the CPU reference after every
    /// execute.
    void expectTwoDevicesRunTheirOwnPlansInterleaved()
    {
        std::string skipReason;
        const auto ordinals = deviceOrdinals(skipReason);
        if(ordinals.empty())
        {
            GTEST_SKIP() << skipReason;
        }

        DevicePlan first;
        DevicePlan second;
        ASSERT_NO_FATAL_FAILURE(buildPlanAndRunOnce(ordinals[0], first));
        ASSERT_NO_FATAL_FAILURE(buildPlanAndRunOnce(ordinals[1], second));

        for(int round = 0; round < 2; ++round)
        {
            SCOPED_TRACE("round " + std::to_string(round));
            ASSERT_NO_FATAL_FAILURE(executeOnPoisonedWorkspace(first));
            ASSERT_NO_FATAL_FAILURE(executeOnPoisonedWorkspace(second));
        }
    }

private:
    /// The ordinals of the first min(count, MAX_DEVICES) devices. Empty, with the reason in
    /// @p skipReason, when this host cannot run a multi-device case: fewer than two devices,
    /// or a device that does not report device 0's architecture.
    static std::vector<int> deviceOrdinals(std::string& skipReason)
    {
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count < 2)
        {
            skipReason = "needs at least two devices, found " + std::to_string(count);
            return {};
        }

        std::vector<int> ordinals;
        std::string firstArch;
        for(int ordinal = 0; ordinal < std::min(count, MAX_DEVICES); ++ordinal)
        {
            hipDeviceProp_t properties{};
            if(hipGetDeviceProperties(&properties, ordinal) != hipSuccess)
            {
                skipReason = "cannot read the properties of device " + std::to_string(ordinal);
                return {};
            }
            const std::string arch = properties.gcnArchName;
            if(ordinal == 0)
            {
                firstArch = arch;
            }
            else if(arch != firstArch)
            {
                skipReason = "device " + std::to_string(ordinal);
                skipReason += " reports " + arch;
                skipReason += " and device 0 reports " + firstArch;
                return {};
            }
            ordinals.push_back(ordinal);
        }
        return ordinals;
    }

    /// Makes @p session's device current and its handle and stream the fixture's own for as
    /// long as it lives, then puts the test's device, handle and stream back.
    class ActiveSession
    {
    public:
        ActiveSession(MultiDeviceMetadataFillFixture& fixture, const DeviceSession& session)
            : _fixture(fixture)
            , _handle(fixture._handle)
            , _stream(fixture._stream)
            , _deviceId(fixture._deviceId)
        {
            EXPECT_EQ(hipSetDevice(session.ordinal), hipSuccess);
            fixture._handle = session.handle;
            fixture._stream = session.stream;
            fixture._deviceId = session.ordinal;
        }

        ActiveSession(const ActiveSession&) = delete;
        ActiveSession& operator=(const ActiveSession&) = delete;
        ActiveSession(ActiveSession&&) = delete;
        ActiveSession& operator=(ActiveSession&&) = delete;

        ~ActiveSession()
        {
            _fixture._handle = _handle;
            _fixture._stream = _stream;
            _fixture._deviceId = _deviceId;
            EXPECT_EQ(hipSetDevice(_deviceId), hipSuccess);
        }

    private:
        MultiDeviceMetadataFillFixture& _fixture;
        hipdnnHandle_t _handle;
        hipStream_t _stream;
        int _deviceId;
    };

    /// A handle whose stream is on device @p ordinal. The device that was current stays
    /// current only if the caller restores it: the next step does, through ActiveSession.
    static void createSession(int ordinal, DeviceSession& session)
    {
        session.ordinal = ordinal;
        ASSERT_EQ(hipSetDevice(ordinal), hipSuccess);
        ASSERT_EQ(hipdnnCreate(&session.handle), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamCreate(&session.stream), hipSuccess);
        ASSERT_EQ(hipdnnSetStream(session.handle, session.stream), HIPDNN_STATUS_SUCCESS);
    }

    /// Builds the plan on a handle of device @p ordinal and runs it once through the harness
    /// (a fresh, poisoned workspace; it also makes this device's CPU reference), then gives
    /// @p plan a workspace of its own for the executes the test drives by hand.
    void buildPlanAndRunOnce(int ordinal, DevicePlan& plan)
    {
        ASSERT_NO_FATAL_FAILURE(createSession(ordinal, plan.session));
        const ActiveSession active(*this, plan.session);

        const auto& testCase = GetParam();
        plan.sdpa = detail::buildSdpaGraph(
            std::string(testCase.name) + "-device-" + std::to_string(ordinal), testCase.spec);
        ASSERT_NO_FATAL_FAILURE(buildThePlan(*plan.sdpa.graph));

        {
            test_utilities::GraphVerificationContext context(*plan.sdpa.graph);
            const float tolerance = detail::sdpaForwardTolerance(testCase.spec.dataType);
            registerValidator(context, plan.sdpa.output, tolerance, tolerance);
            ASSERT_NO_FATAL_FAILURE(prepareVerification(context, /*seed=*/0, plan.run));
        }
        ASSERT_NO_FATAL_FAILURE(
            executeAndValidate(plan.run, *plan.sdpa.graph, plan.session.handle));

        plan.workspaceBytes = static_cast<size_t>(workspaceBytes(*plan.sdpa.graph));
        void* rawWorkspace = nullptr;
        ASSERT_EQ(hipMalloc(&rawWorkspace, plan.workspaceBytes), hipSuccess);
        plan.workspace.reset(rawWorkspace);
    }

    /// One execute of @p plan on its own device, on its own workspace and output filled with
    /// 0xFF first, compared with the CPU reference that device made.
    void executeOnPoisonedWorkspace(DevicePlan& plan)
    {
        const ActiveSession active(*this, plan.session);

        auto buffers = plan.run.gpuBundle.toDeviceVariantPack();
        ASSERT_EQ(hipMemsetAsync(plan.workspace.get(), 0xFF, plan.workspaceBytes, _stream),
                  hipSuccess);
        ASSERT_NO_FATAL_FAILURE(poisonOutputs(plan.run, buffers));
        const auto executed
            = plan.sdpa.graph->execute(plan.session.handle, buffers, plan.workspace.get());
        ASSERT_EQ(executed.code, hipdnn_frontend::ErrorCode::OK) << executed.err_msg;
        ASSERT_EQ(hipStreamSynchronize(_stream), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(validateOutputs(plan.run));
    }
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
