// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipdnn_graph.hpp"
#include "hipdnn_profiling.h"
#include "hipdnn_types.hpp"

#include "erase_outside_lock.hpp"
#include "insert_outside_lock.hpp"
#include "lru_cache.hpp"
#include "miopen_impl.h"
#include "routing.hpp"

#include <hipdnn_frontend.hpp>

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace miopen {
namespace wrapper {
namespace hipdnn {

namespace {

namespace fe = hipdnn_frontend;

// The knob ID hipDNN documents for benchmarking. hipdnn_plugin_sdk's
// GlobalKnobDefines.hpp defines it; the frontend's copy is in a detail namespace.
constexpr const char* kBenchmarkingKnob = "global.benchmarking";

struct PlanKeyHash
{
    size_t operator()(const PlanKey& key) const
    {
        size_t seed = std::hash<const void*>{}(key.handle);
        for(const int64_t value : key.problem)
            seed ^= static_cast<size_t>(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return key.benchmark ? ~seed : seed;
    }
};

// Everything hipDNN needs that is tied to one MIOpen handle. Reusing one
// workspace across calls is safe only because the calls are ordered: they share
// a stream, and AcquireHandleState orders them when the stream changes.
struct HandleState
{
    fe::HipdnnHandlePtr hipdnnHandle;
    hipStream_t stream = nullptr;
    // Marks the end of the last call's work. A call on a new stream waits on this
    // instead of the old stream, which the caller may have destroyed.
    hipEvent_t lastWork  = nullptr;
    void* workspace      = nullptr;
    size_t workspaceSize = 0;
    std::mutex mutex;

    ~HandleState()
    {
        if(workspace != nullptr)
            static_cast<void>(hipFree(workspace));
        if(lastWork != nullptr)
            static_cast<void>(hipEventDestroy(lastWork));
    }

    bool EnsureWorkspace(size_t bytes)
    {
        if(bytes <= workspaceSize)
            return true;
        void* grown = nullptr;
        if(hipMalloc(&grown, bytes) != hipSuccess)
            return false;
        // Work queued by an earlier call may still be using the old buffer.
        // hipFree happens to wait for it, but that is not a documented promise.
        if(workspace != nullptr)
        {
            static_cast<void>(hipStreamSynchronize(stream));
            static_cast<void>(hipFree(workspace));
        }
        workspace     = grown;
        workspaceSize = bytes;
        return true;
    }
};

// The locks and maps below are never freed. Destroying what they hold at exit
// would run hipDNN and its plugins while the process tears down, and a plugin
// built against MIOpen calls miopenDestroy from there, which lands in
// ReleaseHandle and would find these already destroyed. A handle still alive at
// exit is left to the operating system, as MIOpen leaves its own.
std::mutex& HandleMapMutex()
{
    static auto* const mutex = new std::mutex;
    return *mutex;
}

std::unordered_map<miopenHandle_t, std::unique_ptr<HandleState>>& HandleMap()
{
    static auto* const handles =
        new std::unordered_map<miopenHandle_t, std::unique_ptr<HandleState>>;
    return *handles;
}

std::mutex& HandleDeviceMutex()
{
    static std::mutex mutex;
    return mutex;
}

// The device current when each handle was created through the miopenCreate stubs. MIOpen keeps
// this itself, but no public entry point reports it, so the wrapper records its own copy.
std::unordered_map<miopenHandle_t, int>& HandleDevices()
{
    static std::unordered_map<miopenHandle_t, int> devices;
    return devices;
}

std::optional<int> RecordedHandleDevice(miopenHandle_t handle)
{
    const std::lock_guard<std::mutex> lock(HandleDeviceMutex());
    const auto found = HandleDevices().find(handle);
    if(found == HandleDevices().end())
        return std::nullopt;
    return found->second;
}

class ScopedDevice
{
public:
    ScopedDevice()                               = default;
    ScopedDevice(const ScopedDevice&)            = delete;
    ScopedDevice& operator=(const ScopedDevice&) = delete;

    ~ScopedDevice()
    {
        if(previous_ >= 0)
            static_cast<void>(hipSetDevice(previous_));
    }

    bool Set(int device)
    {
        int current = 0;
        if(hipGetDevice(&current) != hipSuccess)
            return false;
        if(current == device)
            return true;
        if(hipSetDevice(device) != hipSuccess)
            return false;
        previous_ = current;
        return true;
    }

private:
    int previous_ = -1;
};

// Creating a handle runs the plugin's code, and so does destroying one that is not kept. For a
// plugin built against the public libMIOpen.so that code calls miopenDestroy, which takes
// HandleMapMutex, so neither happens while the lock is held.
std::pair<std::unique_ptr<HandleState>, miopenStatus_t> CreateHandleState(hipStream_t stream)
{
    auto [created, error] = fe::createHipdnnHandle(stream);
    if(!error.is_good() || created == nullptr)
        return {nullptr,
                RecordFailure(miopenStatusInternalError, "could not create a hipDNN handle")};
    auto state = std::make_unique<HandleState>();
    if(hipEventCreateWithFlags(&state->lastWork, hipEventDisableTiming) != hipSuccess)
        return {nullptr,
                RecordFailure(miopenStatusInternalError,
                              "could not create the HIP event that orders hipDNN work")};
    state->hipdnnHandle = std::move(created);
    state->stream       = stream;
    return {std::move(state), miopenStatusSuccess};
}

// Created on first forwarded call rather than in miopenCreate, so a process that
// never forwards never pays for hipdnnCreate.
std::pair<HandleState*, miopenStatus_t> AcquireHandleState(miopenHandle_t handle,
                                                           hipStream_t stream)
{
    // Two threads using one MIOpen handle at once can both miss and both create a state;
    // the one that loses is dropped and the loop finds the winner's.
    for(;;)
    {
        {
            const std::lock_guard<std::mutex> lock(HandleMapMutex());
            const auto found = HandleMap().find(handle);
            if(found != HandleMap().end())
            {
                HandleState& state = *found->second;
                if(state.stream != stream)
                {
                    // Work still queued on the old stream may be using the shared workspace.
                    if(hipStreamWaitEvent(stream, state.lastWork, 0) != hipSuccess)
                        return {nullptr,
                                RecordFailure(
                                    miopenStatusInternalError,
                                    "could not make the MIOpen handle's new stream wait for the "
                                    "hipDNN work queued on its old stream")};
                    if(!fe::setHipdnnHandleStream(state.hipdnnHandle, stream).is_good())
                        return {nullptr,
                                RecordFailure(miopenStatusInternalError,
                                              "could not move the hipDNN handle to the MIOpen "
                                              "handle's new stream")};
                    state.stream = stream;
                }
                return {&state, miopenStatusSuccess};
            }
        }

        auto [created, status] = CreateHandleState(stream);
        if(created == nullptr)
            return {nullptr, status};
        HandleState* const raw = created.get();
        if(InsertDestroyingLoserOutsideLock(
               HandleMap(), HandleMapMutex(), handle, std::move(created)))
            return {raw, miopenStatusSuccess};
    }
}

using GraphPtr = std::shared_ptr<fe::graph::Graph>;

// Never freed, like HandleMap.
std::mutex& PlanMutex()
{
    static auto* const mutex = new std::mutex;
    return *mutex;
}

// Capped because a workload with changing shapes (varying batch size or input
// size) makes a new key per shape, and each built graph holds backend state for
// as long as it is cached. Evicting is always safe: a miss just rebuilds, and a
// call still running an evicted graph holds its own reference to it.
constexpr size_t kPlanCacheCapacity = 128;

LruCache<PlanKey, GraphPtr, PlanKeyHash>& PlanCache()
{
    // Never freed, like HandleMap.
    static auto* const plans = new LruCache<PlanKey, GraphPtr, PlanKeyHash>(kPlanCacheCapacity);
    return *plans;
}

struct LastForwardedError
{
    bool failed = false;
    miopenStatus_t status{};
};

// Per-thread so that one thread's forwarded failure cannot be attributed to
// another thread's miopenGetErrorString call.
LastForwardedError& LastError()
{
    static thread_local LastForwardedError last;
    return last;
}

struct ReentryState
{
    int depth = 0;
    // The entry point most recently rejected in the outermost scope; null means none.
    const char* rejected = nullptr;
};

ReentryState& Reentry()
{
    static thread_local ReentryState state;
    return state;
}

// Pointers into the set stay valid as it grows, because its elements are never
// moved.
struct InternedStrings
{
    std::mutex mutex;
    std::unordered_set<std::string> strings;
};

miopenStatus_t RecordHipdnnFailure(const fe::Error& error)
{
    return RecordFailure(TranslateHipdnnError(error), error.get_message());
}

std::optional<miopenStatus_t> FailureOfHipdnnResult(const fe::Error& error)
{
    if(error.is_good())
        return std::nullopt;
    return RecordHipdnnFailure(error);
}

// Builds `graph` like Graph::build, but on the first engine in heuristic order
// that exposes the benchmarking knob, with the knob on. Engines without the knob
// are skipped rather than used, because they would run the problem untuned.
fe::Error BuildBenchmarked(fe::graph::Graph& graph, hipdnnHandle_t hipdnnHandle)
{
    if(fe::Error error = graph.build_operation_graph(hipdnnHandle); !error.is_good())
        return error;
    std::vector<fe::EngineConfigInfo> configs;
    if(fe::Error error = graph.get_engine_configs(hipdnnHandle, configs); !error.is_good())
        return error;

    fe::Error error{fe::ErrorCode::GRAPH_NOT_SUPPORTED,
                    "no hipDNN engine can benchmark this problem"};
    for(const fe::EngineConfigInfo& config : configs)
    {
        if(!config.supportsExhaustive)
            continue;
        error = graph.create_execution_plan_ext(config.engineId,
                                                {fe::KnobSetting(kBenchmarkingKnob, int64_t{1})});
        if(error.is_good())
            error = graph.check_support();
        if(error.is_good())
            error = graph.build_plans();
        if(error.is_good())
            return error;
    }
    return error;
}

// Both ways of building run inside AcquireGraphWith's hipDNN call, so the benchmarked build,
// with its engine and plan calls, is marked and checked for re-entry like Graph::build.
std::pair<GraphPtr, miopenStatus_t>
AcquireGraph(const PlanKey& key, const PopulateGraphFn& populate, hipdnnHandle_t hipdnnHandle)
{
    return AcquireGraphWith<fe::graph::Graph>(
        PlanCache(),
        PlanMutex(),
        key,
        populate,
        [&](fe::graph::Graph& graph) {
            return key.benchmark ? BuildBenchmarked(graph, hipdnnHandle)
                                 : graph.build(hipdnnHandle);
        },
        FailureOfHipdnnResult);
}

// The event is tied to the GPU of the handle's first stream, so recording it fails once hipDNN
// has rejected a handle that moved GPUs. The status already reports that, so drop the HIP error
// the record leaves, unless one was already pending.
bool RecordLastWork(HandleState& state)
{
    const bool errorPending = hipPeekAtLastError() != hipSuccess;
    if(hipEventRecord(state.lastWork, state.stream) == hipSuccess)
        return true;
    if(!errorPending)
        static_cast<void>(hipGetLastError());
    return false;
}

// One graph of a sequence, with the variant pack it runs on and the function
// that adds the scratch pointers to that pack.
struct GraphRun
{
    GraphPtr graph;
    VariantPack* variantPack;
    const BindScratchFn* bindScratch;
};

// Runs `runs` in order. They share one workspace, big enough for any of them,
// and one scratch after it, so each run sees the scratch at the same address.
// With `kernelTime` set, each run is timed and it receives their total device
// time, or 0 if any run gave no usable measurement.
miopenStatus_t RunGraphs(HandleState& state,
                         const std::vector<GraphRun>& runs,
                         void* callerWorkspace,
                         size_t callerWorkspaceSize,
                         size_t scratchBytes,
                         float* kernelTime)
{
    // With scratch, the scratch follows the graph's workspace in the handle's own buffer, so
    // the caller's workspace is not offered and the query reports the whole buffer: the
    // largest workspace, aligned, then the scratch.
    size_t scratchOffset        = 0;
    float total                 = 0.0f;
    bool timed                  = true;
    const miopenStatus_t status = RunGraphWith(
        state.mutex,
        scratchBytes > 0 ? nullptr : callerWorkspace,
        scratchBytes > 0 ? size_t{0} : callerWorkspaceSize,
        [&](int64_t& needed) -> fe::Error {
            needed = 0;
            for(const GraphRun& run : runs)
            {
                int64_t runNeeded = 0;
                if(fe::Error error = run.graph->get_workspace_size(runNeeded); !error.is_good())
                    return error;
                needed = std::max(needed, runNeeded);
            }
            if(scratchBytes > 0)
            {
                scratchOffset = AlignScratch(static_cast<size_t>(needed));
                needed        = static_cast<int64_t>(scratchOffset + scratchBytes);
            }
            return {};
        },
        [&](size_t bytes) -> void* {
            return state.EnsureWorkspace(bytes) ? state.workspace : nullptr;
        },
        [&](void* workspace) -> fe::Error {
            void* const scratch =
                scratchBytes > 0 ? static_cast<char*>(workspace) + scratchOffset : nullptr;
            for(const GraphRun& run : runs)
            {
                if(scratch != nullptr && run.bindScratch != nullptr && *run.bindScratch)
                    (*run.bindScratch)(*run.variantPack, scratch);
                fe::Error error;
                if(kernelTime != nullptr)
                {
                    fe::ExecutionTiming timing;
                    error = run.graph->execute_timed_ext(
                        *state.hipdnnHandle, *run.variantPack, workspace, timing);
                    if(timing.elapsedMs)
                        total += *timing.elapsedMs;
                    else
                        timed = false;
                }
                else
                {
                    error = run.graph->execute(*state.hipdnnHandle, *run.variantPack, workspace);
                }
                // A failed run stops the sequence; RunGraphWith records the end of whatever
                // work was queued before the failure is reported.
                if(!error.is_good())
                    return error;
            }
            return {};
        },
        [&] { return RecordLastWork(state); },
        FailureOfHipdnnResult);

    if(status == miopenStatusSuccess && kernelTime != nullptr)
        *kernelTime = timed ? total : 0.0f;
    return status;
}

// One graph to look up or build, then run.
struct GraphRequest
{
    const PlanKey* key;
    const PopulateGraphFn* populate;
    VariantPack* variantPack;
    const BindScratchFn* bindScratch;
};

miopenStatus_t RunCachedRequests(miopenHandle_t handle,
                                 const std::vector<GraphRequest>& requests,
                                 void* workspace,
                                 size_t workspaceSize,
                                 size_t scratchBytes)
{
    hipStream_t stream = nullptr;
    if(miopenGetStream_impl(handle, &stream) != miopenStatusSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not read the MIOpen handle's stream");

    // MIOpen makes the handle's creation device current before each launch; do the same so
    // the workspace, event and hipDNN handle land on it. A default stream (null, legacy or
    // per-thread) names no device: its work runs on the current device, not the handle's, so
    // only there is the record needed, and without one the current device is used, as hipDNN
    // does. Any other stream names its own device, which is where its work has to run, also for
    // a handle made without the miopenCreate stubs, which has no record.
    const bool defaultStream =
        stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
    int device          = 0;
    const auto recorded = defaultStream ? RecordedHandleDevice(handle) : std::nullopt;
    if(recorded)
        device = *recorded;
    else if((defaultStream ? hipGetDevice(&device) : hipStreamGetDevice(stream, &device)) !=
            hipSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not find the MIOpen handle's device");

    ScopedDevice scopedDevice;
    if(!scopedDevice.Set(device))
        return RecordFailure(miopenStatusInternalError,
                             "could not make the MIOpen handle's device current");

    auto [state, acquired] = AcquireHandleState(handle, stream);
    if(state == nullptr)
        return acquired;

    // Every graph is built before any runs, so a sequence that cannot be built
    // does no work.
    std::vector<GraphRun> runs;
    runs.reserve(requests.size());
    for(const GraphRequest& request : requests)
    {
        auto [graph, status] = AcquireGraph(*request.key, *request.populate, *state->hipdnnHandle);
        if(graph == nullptr)
            return status;
        runs.push_back({graph, request.variantPack, request.bindScratch});
    }

    // A forwarded call runs on hipDNN's handle, not on `handle`, so with
    // profiling on it is timed here and the time stored on `handle`.
    bool profiling = false;
    if(miopenWrapperIsProfilingEnabled(handle, &profiling) != miopenStatusSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not read the MIOpen handle's profiling state");
    if(!profiling)
        return RunGraphs(*state, runs, workspace, workspaceSize, scratchBytes, nullptr);

    float kernelTime = 0.0f;
    const miopenStatus_t status =
        RunGraphs(*state, runs, workspace, workspaceSize, scratchBytes, &kernelTime);
    if(status != miopenStatusSuccess)
        return status;
    if(miopenWrapperSetKernelTime(handle, kernelTime) != miopenStatusSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not store the kernel time on the MIOpen handle");
    return status;
}

} // namespace

miopenStatus_t
RecordFailureTo(miopenStatus_t status, std::string_view reason, bool log, std::ostream& os)
{
    LastError() = LastForwardedError{true, status};
    if(log)
    {
        std::string line = "[MIOpen] [hipDNN-forwarded] ";
        line += miopenGetErrorString_impl(status);
        line += ": ";
        line += reason;
        line += '\n';
        os << line;
    }
    return status;
}

miopenStatus_t RecordFailure(miopenStatus_t status, std::string_view reason)
{
    return RecordFailureTo(status, reason, ErrorLoggingEnabled(), std::cerr);
}

miopenStatus_t ForwardingNotImplemented(const char* entryPoint)
{
    return RecordFailure(miopenStatusNotImplemented,
                         std::string(entryPoint) +
                             " is in the forwarding set but has no hipDNN implementation");
}

miopenStatus_t RecordCurrentException() noexcept
{
    try
    {
        try
        {
            throw;
        }
        catch(const std::exception& e)
        {
            return RecordFailure(miopenStatusUnknownError,
                                 std::string("unexpected exception: ") + e.what());
        }
        catch(...)
        {
            return RecordFailure(miopenStatusUnknownError, "unexpected exception");
        }
    }
    catch(...)
    {
        // Building the reason ran out of memory, so record the status alone.
        LastError() = LastForwardedError{true, miopenStatusUnknownError};
        return miopenStatusUnknownError;
    }
}

void ClearForwardedFailure() noexcept { LastError().failed = false; }

bool LastForwardedFailure(miopenStatus_t* status) noexcept
{
    const LastForwardedError& last = LastError();
    if(!last.failed)
        return false;
    *status = last.status;
    return true;
}

ScopedHipdnnCall::ScopedHipdnnCall() noexcept
{
    ReentryState& state = Reentry();
    if(state.depth == 0)
        state.rejected = nullptr;
    ++state.depth;
}

ScopedHipdnnCall::~ScopedHipdnnCall() { --Reentry().depth; }

bool ScopedHipdnnCall::ReentryDetected() const noexcept { return Reentry().rejected != nullptr; }

bool InHipdnnCall() noexcept { return Reentry().depth > 0; }

miopenStatus_t RejectReentrantCallTo(const char* entryPoint, bool trace, std::ostream& os) noexcept
{
    Reentry().rejected = entryPoint != nullptr ? entryPoint : "<null>";
    try
    {
        if(trace)
            ReportRouteDecision(entryPoint,
                                ForwardingMode::Enabled,
                                {Route::Rejected, RouteReason::ReentrantFromHipdnn},
                                os);
    }
    catch(...)
    {
        // A lost trace line must not turn the rejection into an exception.
    }
    return miopenStatusInternalError;
}

miopenStatus_t RejectReentrantCall(const char* entryPoint) noexcept
{
    return RejectReentrantCallTo(entryPoint, RouteTraceEnabled(), std::cerr);
}

miopenStatus_t RecordReentryFailureTo(bool log, std::ostream& os) noexcept
{
#ifdef _WIN32
    constexpr const char* publicLibrary  = "MIOpen.dll";
    constexpr const char* privateLibrary = "MIOpen_private.dll";
#else
    constexpr const char* publicLibrary  = "libMIOpen.so";
    constexpr const char* privateLibrary = "libMIOpen_private.so";
#endif
    try
    {
        const char* entryPoint = Reentry().rejected;
        return RecordFailureTo(
            miopenStatusInternalError,
            std::string("a hipDNN plugin called the public MIOpen entry point ") +
                (entryPoint != nullptr ? entryPoint : "<unknown>") +
                " while hipDNN was running a forwarded call. The plugin was built against " +
                publicLibrary + ", not " + privateLibrary +
                ", so it would call back into hipDNN forever. Rebuild or reinstall the plugin "
                "from the same build as MIOpen.",
            log,
            os);
    }
    catch(...)
    {
        // Building the reason ran out of memory, so record the status alone.
        LastError() = LastForwardedError{true, miopenStatusInternalError};
        return miopenStatusInternalError;
    }
}

miopenStatus_t RecordReentryFailure() noexcept
{
    return RecordReentryFailureTo(ErrorLoggingEnabled(), std::cerr);
}

miopenStatus_t RunCachedGraph(miopenHandle_t handle,
                              const PlanKey& key,
                              const PopulateGraphFn& populate,
                              VariantPack& variantPack,
                              void* workspace,
                              size_t workspaceSize,
                              const GraphScratch& scratch)
{
    return RunCachedRequests(handle,
                             {{&key, &populate, &variantPack, &scratch.bind}},
                             workspace,
                             workspaceSize,
                             scratch.bytes);
}

miopenStatus_t
RunCachedGraphs(miopenHandle_t handle, std::vector<GraphStep>& steps, size_t scratchBytes)
{
    std::vector<GraphRequest> requests;
    requests.reserve(steps.size());
    for(GraphStep& step : steps)
        requests.push_back({&step.key, &step.populate, &step.variantPack, &step.bindScratch});
    return RunCachedRequests(handle, requests, nullptr, 0, scratchBytes);
}

bool IsAvailable()
{
    static const bool available = [] {
        // Creating a handle makes the frontend load the backend, refuse it if its major
        // version differs, and then run hipdnnCreate, so this one call catches every way
        // the backend can be unusable. hipDNN always says why a load failed, but explains
        // a refused version only when its logging is on, hence the hint. The frontend's
        // message goes last because it ends in an empty "Backend error: " when no
        // backend was loaded.
        auto [handle, error] = fe::createHipdnnHandle();
        if(error.is_good() && handle != nullptr)
            return true;
        if(ErrorLoggingEnabled())
            std::cerr << "[MIOpen] hipDNN forwarding is unavailable (if hipDNN gives no reason, "
                         "set HIPDNN_LOG_LEVEL=error): " +
                             error.get_message() + "\n";
        return false;
    }();
    return available;
}

void RecordHandleDevice(miopenHandle_t handle) noexcept
{
    // Only forwarded calls read the record, so a process that does not forward builds no map
    // and takes no lock here.
    if(GetForwardingMode() != ForwardingMode::Enabled)
        return;
    int device = 0;
    if(hipGetDevice(&device) != hipSuccess)
        return;
    try
    {
        const std::lock_guard<std::mutex> lock(HandleDeviceMutex());
        HandleDevices().insert_or_assign(handle, device);
    }
    catch(...)
    {
        // miopenCreate must still succeed. The handle then falls back to its stream's device.
    }
}

void ReleaseHandle(miopenHandle_t handle) noexcept
{
    // The graphs and the handle state are destroyed only after their lock is
    // released. Destroying them runs hipDNN and its plugins, and a plugin built
    // against MIOpen may call miopenDestroy on its own handle, which lands back
    // here and would wait forever on a lock this thread still held.
    try
    {
        {
            std::vector<GraphPtr> graphs;
            {
                const std::lock_guard<std::mutex> lock(PlanMutex());
                graphs = PlanCache().EraseIf(
                    [handle](const PlanKey& key) { return key.handle == handle; });
            }
        }

        if(GetForwardingMode() == ForwardingMode::Enabled)
        {
            const std::lock_guard<std::mutex> lock(HandleDeviceMutex());
            HandleDevices().erase(handle);
        }

        EraseDestroyingOutsideLock(HandleMap(), HandleMapMutex(), handle);
    }
    catch(...)
    {
        // miopenDestroy must still succeed, so the state is left allocated.
        std::cerr << "[MIOpen] could not release the hipDNN state of a destroyed MIOpen handle\n";
    }
}

const char* PrefixedErrorString(miopenStatus_t status, const char* nativeMessage) noexcept
{
    const LastForwardedError& last = LastError();
    if(!last.failed || last.status != status || nativeMessage == nullptr)
        return nullptr;

    try
    {
        // Never freed, so a returned pointer stays valid for the whole process, as
        // MIOpen's own strings do. It holds at most one string per status.
        static auto* const prefixed = new InternedStrings;
        const std::lock_guard<std::mutex> lock(prefixed->mutex);
        return prefixed->strings.insert("[hipDNN-forwarded] " + std::string(nativeMessage))
            .first->c_str();
    }
    catch(...)
    {
        return nullptr;
    }
}

} // namespace hipdnn
} // namespace wrapper
} // namespace miopen
