// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_frontend/Graph.hpp>

#include "../IntegrationGraphVerificationHarness.hpp"
#include "IngestorIntegrationSupport.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;

/**
 * @file IntegrationGpuUnifiedAttentionPlanBuildCapture.cpp
 * @brief Building and destroying a plan of each unified attention engine on one thread keeps a
 *        stream capture that another thread holds open in global mode valid.
 *
 * An application that captures a HIP graph in global mode forbids, for every thread of the
 * process, the calls that are not capture-safe: hipMalloc, hipHostMalloc, hipFree, a
 * synchronization, a module unload. An application that builds (or destroys) a plan while
 * another thread captures would see its capture invalidated by any of them. This test is the
 * guard for that: the engine's plan is built and destroyed on thread B inside a window in which
 * thread A's global-mode capture is open, and the capture must end valid.
 *
 * Window (barriers, no sleeps):
 *
 *   A: begin capture, enqueue a memset, open "captureBegun", wait for "bDone",
 *      enqueue a memset, end the capture.
 *   B: wait for "captureBegun", run its body, open "bDone".
 *
 * Each case runs the window three times, the treatment first:
 *
 *   treatment         B builds the engine's plan (build_operation_graph, create_execution_plan,
 *                     check_support, build_plans) and destroys it. The capture must stay valid
 *                     and the plan must build.
 *   negative control  B does host work only. The capture must stay valid.
 *   positive control  B calls hipMalloc. The capture MUST be invalidated. This is what proves
 *                     the window can see an invalidation at all: without it a harness that
 *                     never captured anything would pass the treatment.
 *
 * What the cases can see. A capture-unsafe call inside plan build (an allocation, or a compile
 * or the loading of a module that makes one) invalidates the capture. The fill kernel's module
 * and each engine's attention modules are cached per process, so the compile and the loading
 * of the modules happen on the first plan build of the engine in a process only (the fill
 * module once per device). A case therefore detects a compile, the loading of a module or an
 * allocation in plan build only when it is the FIRST plan build of its process: run it alone,
 * in a fresh process, so that its cold build is inside the window:
 *
 *     hip_kernel_provider_integration_tests --gtest_filter='*UnifiedAttentionPlanBuildCapture*<case>'
 *
 * In a process that has already built a plan of that engine on that device, the case is a
 * guard: it still catches a capture-unsafe call that every plan build makes (an allocation
 * made per build, a synchronization), but not one a warm cache skips.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

struct EngineCase
{
    const char* name;
    ServedEngine engine;
    IngestorSdpaGraphSpec spec;
};

// NOLINTNEXTLINE(readability-identifier-naming) -- gtest customization point
void PrintTo(const EngineCase& engineCase, std::ostream* os)
{
    *os << engineCase.name;
}

/// The decode / prefill graph each engine serves by default, one per engine.
std::vector<EngineCase> engineCases()
{
    constexpr auto BF16 = DataType::BFLOAT16;
    return {
#if defined(HKP_TEST_UNIFIED_CAPTURE_GFX942ATTENTIONUNIFIED2D)
        {"Gfx942Unified2D",
         {"hipkernel:Gfx942AttentionUnified2D", "gfx942"},
         IngestorSdpaGraphSpec{BF16, 128, 2, 2, SdpaMask::BOUNDS_BOTTOM_RIGHT, 1, 384, 384}},
#endif
#if defined(HKP_TEST_UNIFIED_CAPTURE_GFX942ATTENTIONUNIFIED3D)
        {"Gfx942Unified3d",
         {"hipkernel:Gfx942AttentionUnified3d", "gfx942"},
         IngestorSdpaGraphSpec{BF16, 128, 32, 8, SdpaMask::BOUNDS_BOTTOM_RIGHT, 2, 1, 512}},
#endif
#if defined(HKP_TEST_UNIFIED_CAPTURE_GFX950ATTENTIONUNIFIED2D)
        {"Gfx950Unified2D",
         {"hipkernel:Gfx950AttentionUnified2D", "gfx950"},
         IngestorSdpaGraphSpec{BF16, 128, 16, 16, SdpaMask::BOUNDS_TOP_LEFT, 1, 512, 512}},
#endif
#if defined(HKP_TEST_UNIFIED_CAPTURE_GFX950ATTENTIONUNIFIED3D)
        {"Gfx950Unified3D",
         {"hipkernel:Gfx950AttentionUnified3D", "gfx950"},
         IngestorSdpaGraphSpec{BF16, 128, 8, 2, SdpaMask::BOUNDS_BOTTOM_RIGHT, 2, 1, 512}},
#endif
    };
}

/// A one-shot gate: wait() blocks until open() has been called.
class Gate
{
public:
    void open()
    {
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _open = true;
        }
        _opened.notify_all();
    }

    void wait()
    {
        std::unique_lock<std::mutex> lock(_mutex);
        _opened.wait(lock, [this] { return _open; });
    }

private:
    std::mutex _mutex;
    std::condition_variable _opened;
    bool _open = false;
};

/// What thread A saw when it ended its capture.
struct WindowResult
{
    bool setUpFailed = false;
    hipError_t endError = hipSuccess;
    hipStreamCaptureStatus statusBeforeEnd = hipStreamCaptureStatusNone;
    bool graphNull = true;
    /// An error thread B's body reported, empty when it reported none.
    std::string bodyError;

    bool invalidated() const
    {
        return endError != hipSuccess || statusBeforeEnd != hipStreamCaptureStatusActive
               || graphNull;
    }
};

class IntegrationGpuUnifiedAttentionPlanBuildCapture : public ServedEngineHarness<EngineCase>
{
protected:
    IntegrationGpuUnifiedAttentionPlanBuildCapture()
        : ServedEngineHarness<EngineCase>(
              GetParam().engine, std::string("unified-plan-build-capture-") + GetParam().name)
    {
    }

    /// Runs @p body on thread B while thread A holds a global-mode capture of its own stream
    /// open, as described in the file comment. @p body returns an error text, or "".
    WindowResult runWindow(const std::function<std::string()>& body)
    {
        WindowResult result;

        // Everything persistent is made before the window: the stream and its buffer.
        hipStream_t rawCaptured = nullptr;
        if(hipStreamCreateWithFlags(&rawCaptured, hipStreamNonBlocking) != hipSuccess)
        {
            result.setUpFailed = true;
            return result;
        }
        const std::unique_ptr<std::remove_pointer_t<hipStream_t>, hipError_t (*)(hipStream_t)>
            captured(rawCaptured, hipStreamDestroy);
        void* rawBuffer = nullptr;
        if(hipMalloc(&rawBuffer, 4096) != hipSuccess)
        {
            result.setUpFailed = true;
            return result;
        }
        const std::unique_ptr<void, hipError_t (*)(void*)> buffer(rawBuffer, hipFree);
        if(hipMemset(rawBuffer, 0, 4096) != hipSuccess || hipDeviceSynchronize() != hipSuccess)
        {
            result.setUpFailed = true;
            return result;
        }

        Gate captureBegun;
        Gate bDone;
        std::string bodyError;
        const int device = _deviceId;
        std::thread threadB([&] {
            captureBegun.wait();
            // HIP's current device is per thread.
            if(hipSetDevice(device) != hipSuccess)
            {
                bodyError = "hipSetDevice failed on thread B";
            }
            else
            {
                bodyError = body();
            }
            bDone.open();
        });

        const hipError_t begun = hipStreamBeginCapture(rawCaptured, hipStreamCaptureModeGlobal);
        if(begun != hipSuccess)
        {
            result.setUpFailed = true;
        }
        else
        {
            // Something to capture, before and after B's work.
            static_cast<void>(hipMemsetAsync(rawBuffer, 1, 256, rawCaptured));
        }
        // B must still be released when the capture could not begin, or it never finishes.
        captureBegun.open();
        bDone.wait();
        threadB.join();

        if(begun == hipSuccess)
        {
            static_cast<void>(hipMemsetAsync(rawBuffer, 2, 256, rawCaptured));
            static_cast<void>(hipStreamIsCapturing(rawCaptured, &result.statusBeforeEnd));
            hipGraph_t graph = nullptr;
            result.endError = hipStreamEndCapture(rawCaptured, &graph);
            result.graphNull = graph == nullptr;
            if(graph != nullptr)
            {
                EXPECT_EQ(hipGraphDestroy(graph), hipSuccess);
            }
        }
        // A refused call leaves its error behind on this thread; it is not this test's failure.
        static_cast<void>(hipGetLastError());
        result.bodyError = bodyError;
        return result;
    }

    /// Thread B's treatment: the engine's plan, built and destroyed.
    std::string buildAndDestroyThePlan()
    {
        auto sdpa = detail::buildSdpaGraph(GetParam().name, GetParam().spec);
        auto result = sdpa.graph->build_operation_graph(_handle);
        if(result.code == ErrorCode::OK)
        {
            result = sdpa.graph->create_execution_plan_ext(engineId(), {});
        }
        if(result.code == ErrorCode::OK)
        {
            result = sdpa.graph->check_support();
        }
        if(result.code == ErrorCode::OK)
        {
            result = sdpa.graph->build_plans();
        }
        const std::string error = result.code == ErrorCode::OK ? "" : result.err_msg;
        // The plan is destroyed inside the window too.
        sdpa.graph.reset();
        return error;
    }
};

} // namespace

TEST_P(IntegrationGpuUnifiedAttentionPlanBuildCapture,
       BuildingAndDestroyingAPlanKeepsAnotherThreadsGlobalCaptureValid)
{
    // The treatment goes first, so a case run alone has the engine's first plan build of the
    // process inside the window (see the file comment).
    const WindowResult treatment = runWindow([this] { return buildAndDestroyThePlan(); });
    ASSERT_FALSE(treatment.setUpFailed) << "could not set up the capture window";
    EXPECT_TRUE(treatment.bodyError.empty())
        << "the plan did not build under another thread's capture: " << treatment.bodyError;
    EXPECT_FALSE(treatment.invalidated())
        << "building or destroying the plan on another thread invalidated the capture: end error "
        << hipGetErrorString(treatment.endError) << ", status before end "
        << static_cast<int>(treatment.statusBeforeEnd) << ", graph "
        << (treatment.graphNull ? "null" : "returned");

    // Negative control: host work on B leaves the capture valid.
    const WindowResult negative = runWindow([] { return std::string(); });
    ASSERT_FALSE(negative.setUpFailed);
    EXPECT_FALSE(negative.invalidated())
        << "a window with no HIP call on thread B invalidated the capture: end error "
        << hipGetErrorString(negative.endError);

    // Positive control: a hipMalloc on B invalidates a global-mode capture. If it does not,
    // the treatment above proved nothing.
    const WindowResult positive = runWindow([] {
        void* pointer = nullptr;
        const hipError_t status = hipMalloc(&pointer, 1024);
        if(status == hipSuccess)
        {
            static_cast<void>(hipFree(pointer));
        }
        return std::string();
    });
    ASSERT_FALSE(positive.setUpFailed);
    EXPECT_TRUE(positive.invalidated())
        << "a hipMalloc on thread B did not invalidate the global-mode capture, so this window "
           "cannot see an invalidation and the treatment result means nothing";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         IntegrationGpuUnifiedAttentionPlanBuildCapture,
                         ::testing::ValuesIn(engineCases()),
                         [](const ::testing::TestParamInfo<EngineCase>& info) {
                             return std::string(info.param.name);
                         });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)
