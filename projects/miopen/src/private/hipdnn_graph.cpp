// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipdnn_graph.hpp"
#include "hipdnn_types.hpp"

#include "erase_outside_lock.hpp"
#include "insert_outside_lock.hpp"
#include "lru_cache.hpp"
#include "miopen_impl.h"
#include "miopen_private_accessors.h"
#include "routing.hpp"

#include <hipdnn_frontend.hpp>

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <atomic>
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
        seed ^= std::hash<uint64_t>{}(key.handleStateId) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        for(const int64_t value : key.problem)
            seed ^= static_cast<size_t>(value) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        return key.benchmark ? ~seed : seed;
    }
};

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

uint64_t NextHandleStateId()
{
    static std::atomic<uint64_t> nextId{1};
    return nextId.fetch_add(1, std::memory_order_relaxed);
}

// Constant-initialized flag so ReleaseHandle takes no locks and allocates no maps
// in processes that never forwarded a call.
std::atomic<bool> g_hasForwardingState{false};
std::atomic<bool> g_backendInitialized{false};
std::atomic<bool> g_backendAvailable{false};

// Everything hipDNN needs that is tied to one MIOpen handle. Reusing one
// workspace across calls is safe only because the calls are ordered under
// `mutex` and switched streams wait on `lastWork`.
struct HandleState
{
    uint64_t id = NextHandleStateId();
    int device  = -1;
    fe::HipdnnHandlePtr hipdnnHandle;
    hipStream_t stream = nullptr;
    // Marks the end of the last call's work. A call on a new stream waits on this
    // instead of the old stream, which the caller may have destroyed.
    hipEvent_t lastWork   = nullptr;
    bool lastWorkRecorded = false;
    WorkspaceBufferState workspaceBuffer;
    // Protected by PlanMutex(): stops an in-flight AcquireGraph from inserting
    // a plan after ReleaseHandle erased this handle's entries.
    bool released = false;
    std::mutex mutex;

    ~HandleState()
    {
        ScopedDevice scopedDevice;
        if(device >= 0)
            static_cast<void>(scopedDevice.Set(device));
        workspaceBuffer.Destroy(
            [&] {
                if(lastWork != nullptr && lastWorkRecorded)
                    static_cast<void>(hipEventSynchronize(lastWork));
            },
            [](void* ptr) { static_cast<void>(hipFree(ptr)); });
        if(lastWork != nullptr)
            static_cast<void>(hipEventDestroy(lastWork));
    }

    bool EnsureWorkspace(size_t bytes, bool capturing)
    {
        return workspaceBuffer.Ensure(
            bytes,
            capturing,
            [](size_t allocBytes) -> void* {
                void* grown = nullptr;
                return hipMalloc(&grown, allocBytes) == hipSuccess ? grown : nullptr;
            },
            [&] {
                if(lastWork != nullptr && lastWorkRecorded)
                    static_cast<void>(hipEventSynchronize(lastWork));
                else
                    static_cast<void>(hipStreamSynchronize(stream));
            },
            [](void* ptr) { static_cast<void>(hipFree(ptr)); });
    }
};

// The locks and maps below are intentionally leaked at process exit. Destroying
// them at exit would run HIP/plugin teardown under Windows DllMain loader lock
// or after libMIOpen_private / hipDNN statics have already been torn down.
std::mutex& HandleMapMutex()
{
    static auto* const mutex = new std::mutex;
    return *mutex;
}

std::unordered_map<miopenHandle_t, std::shared_ptr<HandleState>>& HandleMap()
{
    static auto* const handles =
        new std::unordered_map<miopenHandle_t, std::shared_ptr<HandleState>>;
    return *handles;
}

// Creating a handle runs the plugin's code, and so does destroying one that is not kept. For a
// plugin built against the public libMIOpen.so that code calls miopenDestroy, which takes
// HandleMapMutex, so neither happens while the lock is held.
std::pair<std::shared_ptr<HandleState>, miopenStatus_t> CreateHandleState(hipStream_t stream,
                                                                          int device)
{
    auto [created, error] = fe::createHipdnnHandle(stream);
    if(!error.is_good() || created == nullptr)
        return {nullptr,
                RecordFailure(miopenStatusInternalError, "could not create a hipDNN handle")};
    auto state = std::make_shared<HandleState>();
    if(hipEventCreateWithFlags(&state->lastWork, hipEventDisableTiming) != hipSuccess)
        return {nullptr,
                RecordFailure(miopenStatusInternalError,
                              "could not create the HIP event that orders hipDNN work")};
    state->device       = device;
    state->hipdnnHandle = std::move(created);
    state->stream       = stream;
    return {std::move(state), miopenStatusSuccess};
}

std::shared_ptr<HandleState> LookupHandleState(miopenHandle_t handle)
{
    const std::lock_guard<std::mutex> lock(HandleMapMutex());
    const auto found = HandleMap().find(handle);
    return found != HandleMap().end() ? found->second : nullptr;
}

// Created on first forwarded call rather than in miopenCreate, so a process that
// never forwards never pays for hipdnnCreate.
std::pair<std::shared_ptr<HandleState>, miopenStatus_t>
AcquireHandleState(miopenHandle_t handle, hipStream_t stream, int device)
{
    // Two threads using one MIOpen handle at once can both miss and both create a state;
    // the one that loses is dropped and the loop finds the winner's.
    for(;;)
    {
        if(auto existing = LookupHandleState(handle))
            return {std::move(existing), miopenStatusSuccess};

        auto [created, status] = CreateHandleState(stream, device);
        if(created == nullptr)
            return {nullptr, status};
        g_hasForwardingState.store(true, std::memory_order_release);
        if(InsertDestroyingLoserOutsideLock(HandleMap(), HandleMapMutex(), handle, created))
            return {std::move(created), miopenStatusSuccess};
    }
}

struct CachedGraph
{
    fe::graph::Graph graph;
    bool captureSafeOnFirstExecute = false;
    std::atomic<bool> warmedUp{false};
};

using GraphPtr = std::shared_ptr<CachedGraph>;

bool GraphSupportsCaptureOnFirstExecute(const fe::graph::Graph& graph)
{
    int64_t engineId = 0;
    if(!graph.get_execution_plan_engine_id(engineId).is_good())
        return false;
    std::vector<fe::BehaviorNote> notes;
    if(!graph.get_behavior_notes_for_engine(engineId, notes).is_good())
        return false;
    return std::find(notes.begin(), notes.end(), fe::BehaviorNote::SUPPORTS_GRAPH_CAPTURE) !=
           notes.end();
}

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

GraphPtr LookupCachedGraph(const PlanKey& key)
{
    const std::lock_guard<std::mutex> lock(PlanMutex());
    const auto* cached = PlanCache().Find(key);
    return cached != nullptr ? *cached : nullptr;
}

// Both ways of building run inside AcquireGraphWith's hipDNN call, so the benchmarked build,
// with its engine and plan calls, is marked and checked for re-entry like Graph::build.
std::pair<GraphPtr, miopenStatus_t>
AcquireGraph(HandleState& state, const PlanKey& key, const PopulateGraphFn& populate)
{
    return AcquireGraphWith<CachedGraph>(
        PlanCache(),
        PlanMutex(),
        key,
        [&populate](CachedGraph& entry) { return populate(entry.graph); },
        [&](CachedGraph& entry) {
            fe::Error error = key.benchmark ? BuildBenchmarked(entry.graph, *state.hipdnnHandle)
                                            : entry.graph.build(*state.hipdnnHandle);
            if(error.is_good())
                entry.captureSafeOnFirstExecute = GraphSupportsCaptureOnFirstExecute(entry.graph);
            return error;
        },
        FailureOfHipdnnResult,
        [&state] { return !state.released; });
}

// The event is tied to the GPU of the handle's first stream, so recording it fails once hipDNN
// has rejected a handle that moved GPUs. The status already reports that, so drop the HIP error
// the record leaves, unless one was already pending.
bool RecordLastWork(HandleState& state)
{
    const bool errorPending = hipPeekAtLastError() != hipSuccess;
    if(hipEventRecord(state.lastWork, state.stream) == hipSuccess)
    {
        state.lastWorkRecorded = true;
        return true;
    }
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
miopenStatus_t RunGraphs(HandleState& state,
                         hipStream_t stream,
                         bool capturing,
                         const std::vector<GraphRun>& runs,
                         void* callerWorkspace,
                         size_t callerWorkspaceSize,
                         size_t scratchBytes,
                         bool warnOnWorkspaceFallback)
{
    // With scratch, the scratch follows the graph's workspace in the handle's own buffer, so
    // the caller's workspace is not offered and the query reports the whole buffer: the
    // largest workspace, aligned, then the scratch.
    size_t scratchOffset        = 0;
    const miopenStatus_t status = RunGraphWith(
        state.mutex,
        scratchBytes > 0 ? nullptr : callerWorkspace,
        scratchBytes > 0 ? size_t{0} : callerWorkspaceSize,
        capturing,
        [&]() -> std::optional<miopenStatus_t> {
            if(state.stream == stream)
                return std::nullopt;
            // During capture, skip hipEventQuery (forbidden in Global capture mode) and
            // hipStreamWaitEvent (would bake a cross-stream wait node into the graph);
            // graph recording launches no GPU work on the workspace buffer.
            if(!capturing && state.lastWorkRecorded &&
               hipStreamWaitEvent(stream, state.lastWork, 0) != hipSuccess)
            {
                return RecordFailure(miopenStatusInternalError,
                                     "could not make the MIOpen handle's new stream wait for the "
                                     "hipDNN work queued on its old stream");
            }
            if(!fe::setHipdnnHandleStream(state.hipdnnHandle, stream).is_good())
                return RecordFailure(miopenStatusInternalError,
                                     "could not move the hipDNN handle to the MIOpen handle's "
                                     "new stream");
            state.stream = stream;
            return std::nullopt;
        },
        [&](int64_t& needed) -> fe::Error {
            needed = 0;
            for(const GraphRun& run : runs)
            {
                int64_t runNeeded = 0;
                if(fe::Error error = run.graph->graph.get_workspace_size(runNeeded);
                   !error.is_good())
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
        [&](size_t callerSize, size_t neededBytes) {
            if(warnOnWorkspaceFallback && scratchBytes == 0)
                WarnUndersizedWorkspace(callerSize, neededBytes);
        },
        [&](size_t bytes) -> void* {
            return state.EnsureWorkspace(bytes, capturing) ? state.workspaceBuffer.buffer : nullptr;
        },
        [&](void* workspace) -> fe::Error {
            void* const scratch =
                scratchBytes > 0 ? static_cast<char*>(workspace) + scratchOffset : nullptr;
            for(const GraphRun& run : runs)
            {
                if(scratch != nullptr && run.bindScratch != nullptr && *run.bindScratch)
                    (*run.bindScratch)(*run.variantPack, scratch);
                // A failed run stops the sequence; RunGraphWith records the end of whatever
                // work was queued before the failure is reported.
                if(fe::Error error =
                       run.graph->graph.execute(*state.hipdnnHandle, *run.variantPack, workspace);
                   !error.is_good())
                    return error;
            }
            return {};
        },
        [&] { return RecordLastWork(state); },
        FailureOfHipdnnResult);

    if(status == miopenStatusSuccess && !capturing)
    {
        for(const GraphRun& run : runs)
            run.graph->warmedUp.store(true, std::memory_order_release);
    }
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
                                 size_t scratchBytes,
                                 bool warnOnWorkspaceFallback)
{
    hipStream_t stream = nullptr;
    if(miopenGetStream_impl(handle, &stream) != miopenStatusSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not read the MIOpen handle's stream");

    // Default streams name no device, so read the handle's creation device directly from
    // MIOpen_private; any other stream names its own device via a single hipStreamGetDevice call.
    const bool defaultStream =
        stream == nullptr || stream == hipStreamLegacy || stream == hipStreamPerThread;
    int device = 0;
    if(defaultStream)
    {
        if(miopen_private_get_handle_device(handle, &device) != miopenStatusSuccess || device < 0)
            return RecordFailure(miopenStatusInternalError,
                                 "could not find the MIOpen handle's device");
    }
    else if(hipStreamGetDevice(stream, &device) != hipSuccess)
    {
        return RecordFailure(miopenStatusInternalError,
                             "could not find the MIOpen handle's device");
    }

    ScopedDevice scopedDevice;
    if(!scopedDevice.Set(device))
        return RecordFailure(miopenStatusInternalError,
                             "could not make the MIOpen handle's device current");

    hipStreamCaptureStatus captureStatus = hipStreamCaptureStatusNone;
    if(hipStreamIsCapturing(stream, &captureStatus) != hipSuccess)
        return RecordFailure(miopenStatusInternalError,
                             "could not query HIP stream capture status");
    const bool capturing = captureStatus != hipStreamCaptureStatusNone;

    std::shared_ptr<HandleState> state;
    if(capturing)
    {
        state = LookupHandleState(handle);
        if(state == nullptr)
            return RecordFailure(miopenStatusUnsupportedOp,
                                 "cannot initialize hipDNN forwarding state during HIP stream "
                                 "capture; warm up the handle before capture");
    }
    else
    {
        auto [acquiredState, acquiredStatus] = AcquireHandleState(handle, stream, device);
        if(acquiredState == nullptr)
            return acquiredStatus;
        state = std::move(acquiredState);
    }

    // Every graph is built before any runs, so a sequence that cannot be built
    // does no work.
    std::vector<GraphRun> runs;
    runs.reserve(requests.size());
    for(const GraphRequest& request : requests)
    {
        PlanKey key       = *request.key;
        key.handleStateId = state->id;
        GraphPtr graph;
        if(capturing)
        {
            graph = LookupCachedGraph(key);
            if(graph == nullptr)
                return RecordFailure(miopenStatusUnsupportedOp,
                                     "cannot build a hipDNN execution plan during HIP stream "
                                     "capture; warm up this shape before capture");
            if(!graph->captureSafeOnFirstExecute &&
               !graph->warmedUp.load(std::memory_order_acquire))
                return RecordFailure(miopenStatusUnsupportedOp,
                                     "the selected hipDNN engine cannot run its first execution "
                                     "during HIP stream capture; run this problem once before "
                                     "capture");
        }
        else
        {
            auto [acquiredGraph, status] = AcquireGraph(*state, key, *request.populate);
            if(acquiredGraph == nullptr)
                return status;
            graph = std::move(acquiredGraph);
        }
        runs.push_back({graph, request.variantPack, request.bindScratch});
    }

    return RunGraphs(*state,
                     stream,
                     capturing,
                     runs,
                     workspace,
                     workspaceSize,
                     scratchBytes,
                     warnOnWorkspaceFallback);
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

void WarnUndersizedWorkspaceTo(size_t callerSize,
                               size_t needed,
                               bool log,
                               std::ostream& os,
                               std::atomic<bool>& warned) noexcept
{
    if(!log || warned.exchange(true, std::memory_order_relaxed))
        return;
    try
    {
        os << "[MIOpen] Warning: forwarded hipDNN call needs " + std::to_string(needed) +
                  " bytes of workspace, but caller provided " + std::to_string(callerSize) +
                  " bytes; allocating a handle-owned fallback buffer (shown once per process).\n";
    }
    catch(...)
    {
    }
}

void WarnUndersizedWorkspace(size_t callerSize, size_t needed) noexcept
{
    static std::atomic<bool> warned{false};
    WarnUndersizedWorkspaceTo(callerSize, needed, ErrorLoggingEnabled(), std::cerr, warned);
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
                              const GraphScratch& scratch,
                              bool warnOnWorkspaceFallback)
{
    return RunCachedRequests(handle,
                             {{&key, &populate, &variantPack, &scratch.bind}},
                             workspace,
                             workspaceSize,
                             scratch.bytes,
                             warnOnWorkspaceFallback);
}

miopenStatus_t
RunCachedGraphs(miopenHandle_t handle, std::vector<GraphStep>& steps, size_t scratchBytes)
{
    std::vector<GraphRequest> requests;
    requests.reserve(steps.size());
    for(GraphStep& step : steps)
        requests.push_back({&step.key, &step.populate, &step.variantPack, &step.bindScratch});
    return RunCachedRequests(handle, requests, nullptr, 0, scratchBytes, false);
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
        const bool ok        = error.is_good() && handle != nullptr;
        if(!ok && ErrorLoggingEnabled())
            std::cerr << "[MIOpen] hipDNN forwarding is unavailable (if hipDNN gives no reason, "
                         "set HIPDNN_LOG_LEVEL=error): " +
                             error.get_message() + "\n";
        g_backendAvailable.store(ok, std::memory_order_relaxed);
        g_backendInitialized.store(true, std::memory_order_release);
        return ok;
    }();
    return available;
}

std::optional<bool> CachedAvailability() noexcept
{
    if(!g_backendInitialized.load(std::memory_order_acquire))
        return std::nullopt;
    return g_backendAvailable.load(std::memory_order_relaxed);
}

std::optional<miopenStatus_t> EnsureAvailableForCall(miopenHandle_t handle)
{
    if(!g_backendInitialized.load(std::memory_order_acquire))
    {
        hipStream_t stream = nullptr;
        if(miopenGetStream_impl(handle, &stream) == miopenStatusSuccess)
        {
            hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
            if(hipStreamIsCapturing(stream, &status) == hipSuccess &&
               status != hipStreamCaptureStatusNone)
                return RecordFailure(miopenStatusUnsupportedOp,
                                     "cannot initialize hipDNN forwarding state during HIP stream "
                                     "capture; warm up the handle before capture");
        }
    }
    if(!IsAvailable())
        return RecordFailure(miopenStatusInternalError, "hipDNN forwarding is unavailable");
    return std::nullopt;
}

void ReleaseHandle(miopenHandle_t handle) noexcept
{
    if(!g_hasForwardingState.load(std::memory_order_acquire))
        return;

    // Declared in this order so `graphs` is destroyed before `doomed`, and both
    // are destroyed after releasing all locks (destroying plugin objects may
    // call miopenDestroy re-entrantly).
    try
    {
        std::shared_ptr<HandleState> doomed;
        std::vector<GraphPtr> graphs;
        {
            const std::lock_guard<std::mutex> lock(HandleMapMutex());
            const auto found = HandleMap().find(handle);
            if(found != HandleMap().end())
            {
                doomed = std::move(found->second);
                HandleMap().erase(found);
            }
        }

        if(doomed != nullptr)
        {
            const std::lock_guard<std::mutex> lock(PlanMutex());
            doomed->released = true;
            graphs           = PlanCache().EraseIf(
                [id = doomed->id](const PlanKey& key) { return key.handleStateId == id; });
        }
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
