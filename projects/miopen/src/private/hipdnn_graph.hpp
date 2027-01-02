// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// The part of the hipDNN forwarding that does not depend on the operation. The
// first half is what the rest of the wrapper calls: probing the backend,
// releasing a handle's hipDNN state and prefixing forwarded error messages. The
// second half is what each operation's file (hipdnn_conv.cpp,
// hipdnn_batchnorm.cpp) uses: it describes its problem as a PlanKey and
// supplies the function that builds the graph for it, and RunCachedGraph does
// the rest.
//
// Compiled only into the public wrapper library; never installed.
#pragma once

#include <miopen/miopen.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Declared rather than included so that the wrapper's stub files and routing.cpp,
// which only need the first half of this header, do not pull in the hipDNN
// frontend.
namespace hipdnn_frontend {
namespace graph {
class Graph;
} // namespace graph
} // namespace hipdnn_frontend

namespace miopen {
namespace wrapper {
namespace hipdnn {

// True when hipDNN can serve a forwarded call. Loads the backend on first use, so
// a process that forwards nothing should never reach it. The answer is cached for
// the process, and a false one also prints one line to stderr saying why, unless
// MIOPEN_LOG_LEVEL hides errors.
bool IsAvailable();

// Returns the cached result of IsAvailable() if the backend has already been
// probed, or nullopt without loading hipDNN.
std::optional<bool> CachedAvailability() noexcept;

// Checks HIP stream capture before first-time hipDNN backend initialization so
// a cold capture fails with miopenStatusUnsupportedOp instead of calling
// fe::createHipdnnHandle() during capture. Returns nullopt when available.
std::optional<miopenStatus_t> EnsureAvailableForCall(miopenHandle_t handle);

// Drops whatever hipDNN state was created for this MIOpen handle. Called from
// the miopenDestroy stub on both routes, because a handle can be destroyed after
// MIOPEN_DISABLE_HIPDNN_FOR took its entry points back off the hipDNN path.
// Takes no locks when no handle state was ever created. In-flight calls hold a
// shared_ptr to their HandleState so a concurrent release does not cause a
// use-after-free, and cached plans are keyed by HandleState ID so handle
// address reuse cannot serve stale plans.
void ReleaseHandle(miopenHandle_t handle) noexcept;

// Replacement text for miopenGetErrorString when the last wrapped call on this
// thread was forwarded and failed with `status`, or null otherwise. The text is
// fixed per status and lives for the whole process, like MIOpen's own strings,
// so a caller may keep the pointer. The failure's reason, when recorded, goes to
// stderr instead.
//
// This lets a user reading a log tell a forwarded failure from the same status
// raised by MIOpen itself; programs can ask miopenGetLastForwardedError instead.
const char* PrefixedErrorString(miopenStatus_t status, const char* nativeMessage) noexcept;

// Every stub that MIOpen serves calls this, so a later MIOpen failure with the
// same status is not reported as forwarded.
void ClearForwardedFailure() noexcept;

// Writes the status of this thread's last forwarded failure and returns true, or
// returns false when the last wrapped call was not a failed forwarded one.
bool LastForwardedFailure(miopenStatus_t* status) noexcept;

// The hipDNN path for every entry point that has no forwarding of its own yet;
// each is swapped for a real implementation as it lands. Until then, an entry
// point added to the forwarding set fails loudly here, with its failure recorded
// like any other forwarded one, instead of silently running MIOpen.
miopenStatus_t ForwardingNotImplemented(const char* entryPoint);

// Marks this thread as inside a hipDNN build or execute call. A plugin built against the
// public libMIOpen.so binds to this wrapper, so its call to a forwarded entry point would be
// forwarded back into hipDNN, which calls the plugin again, without end (RFC 0001 section 4.7).
//
// Thread-local, so a plugin that hands the call to a thread of its own is not seen. Only
// build and execute are marked, which is where the provider calls forwarded entry points. A
// plugin also runs during workspace queries and handle creation and destruction, and a
// forwarded entry point called from there is not rejected.
class ScopedHipdnnCall
{
public:
    ScopedHipdnnCall() noexcept;
    ~ScopedHipdnnCall();
    ScopedHipdnnCall(const ScopedHipdnnCall&)            = delete;
    ScopedHipdnnCall& operator=(const ScopedHipdnnCall&) = delete;

    // True if RejectReentrantCall ran on this thread since the outermost scope opened.
    // Check it after hipDNN returns: the plugin may have swallowed the error it was given.
    bool ReentryDetected() const noexcept;
};

// True while a ScopedHipdnnCall is open on this thread.
bool InHipdnnCall() noexcept;

// What a forwarded entry point does instead of forwarding while InHipdnnCall() is true.
// Remembers the entry point for ReentryDetected, writes a route trace line if MIOPEN_LOG_LEVEL
// asks for one, and returns miopenStatusInternalError. It records no failure and prints no
// error line: the call that opened the scope reports once, through RecordReentryFailure.
miopenStatus_t RejectReentrantCall(const char* entryPoint) noexcept;

// Records that a hipDNN plugin re-entered the wrapper as a forwarded failure and returns
// miopenStatusInternalError. Call it when ReentryDetected() is true, whatever hipDNN returned.
miopenStatus_t RecordReentryFailure() noexcept;

// The two functions above with explicit output, so tests can run both the logging and the
// silent case: `trace` and `log` choose whether the trace line and the error line go to `os`.
miopenStatus_t RejectReentrantCallTo(const char* entryPoint, bool trace, std::ostream& os) noexcept;
miopenStatus_t RecordReentryFailureTo(bool log, std::ostream& os) noexcept;

// What a hipDNN build or execute call returned, and whether a forwarded entry point was
// rejected while it ran.
template <typename Result>
struct GuardedResult
{
    Result result;
    bool reentered;
};

// Runs `call`, a hipDNN build or execute, with this thread marked as inside hipDNN. The
// scope is opened here, not at each call site, so no call into hipDNN can go without one.
template <typename Call>
auto CallInsideHipdnn(Call&& call) -> GuardedResult<std::decay_t<decltype(call())>>
{
    const ScopedHipdnnCall scope;
    auto result = call();
    return {std::move(result), scope.ReentryDetected()};
}

// The failure to report for `guarded`, or nullopt when the call worked. `hipdnnFailure`
// maps what hipDNN returned to its failure, or nullopt. A re-entry takes precedence over
// it: a plugin that ignored the error it was given makes hipDNN report success for an
// output nobody wrote.
template <typename Result, typename HipdnnFailure>
std::optional<miopenStatus_t> FailureOfGuardedCall(const GuardedResult<Result>& guarded,
                                                   HipdnnFailure&& hipdnnFailure)
{
    if(guarded.reentered)
        return RecordReentryFailure();
    return hipdnnFailure(guarded.result);
}

// One value per kind of graph the wrapper builds. Kept in one list so that the
// values stay distinct as operations are added: it is the first element of
// every PlanKey.
enum class GraphKind : int64_t
{
    ConvFprop,
    ConvDgrad,
    ConvWgrad,
    ConvBiasActivation,
    BnFwdTraining,
    BnFwdInference,
    BnFwdInferenceInvVar,
    BnBackward,
    BnBackwardActivation,
    PoolFwd,
    PoolBwd,
};

// Identifies one cached graph. `problem` is everything that tells two problems
// apart, flattened to integers by the operation. It starts with the GraphKind,
// and every variable-length list in it is preceded by its length, so two
// different problems never flatten to the same sequence.
struct PlanKey
{
    miopenHandle_t handle  = nullptr;
    uint64_t handleStateId = 0;
    std::vector<int64_t> problem;
    // Build the plan with the engine's benchmarking knob on, which makes the
    // MIOpen provider run MIOpen under miopenTuningPolicySearch. Building fails
    // when no engine exposes the knob, so the problem never runs untuned.
    bool benchmark = false;

    bool operator==(const PlanKey& other) const
    {
        return handle == other.handle && handleStateId == other.handleStateId &&
               problem == other.problem && benchmark == other.benchmark;
    }
};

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

// Tracks whether a cached graph may execute for the first time during HIP
// stream capture (engines lacking SUPPORTS_GRAPH_CAPTURE must run once outside
// capture first).
struct CaptureWarmupState
{
    bool captureSafeOnFirstExecute = false;
    std::atomic<bool> warmedUp{false};

    bool ReadyForCapture() const noexcept
    {
        return captureSafeOnFirstExecute || warmedUp.load(std::memory_order_acquire);
    }

    void MarkWarmedUp() noexcept { warmedUp.store(true, std::memory_order_release); }
};

// Queries a built graph's selected engine behavior notes for `captureNote`
// without pulling hipDNN frontend types into this header.
template <typename Graph, typename NoteType>
bool GraphSupportsCaptureOnFirstExecuteWith(const Graph& graph, NoteType captureNote)
{
    int64_t engineId = 0;
    if(!graph.get_execution_plan_engine_id(engineId).is_good())
        return false;
    std::vector<NoteType> notes;
    if(!graph.get_behavior_notes_for_engine(engineId, notes).is_good())
        return false;
    return std::find(notes.begin(), notes.end(), captureNote) != notes.end();
}

// Records a forwarded failure for miopenGetErrorString and
// miopenGetLastForwardedError to report, writes `reason` to stderr unless
// MIOPEN_LOG_LEVEL hides errors, and returns `status`.
miopenStatus_t RecordFailure(miopenStatus_t status, std::string_view reason);

// Looks up a cached graph during HIP stream capture and rejects cache misses
// (including LRU evictions) and engines that require an eager warm-up run.
template <typename Graph, typename Cache>
std::pair<std::shared_ptr<Graph>, miopenStatus_t>
LookupCaptureReadyGraph(Cache& cache, std::mutex& mutex, const PlanKey& key)
{
    std::shared_ptr<Graph> graph;
    {
        const std::lock_guard<std::mutex> lock(mutex);
        const auto* cached = cache.Find(key);
        graph              = cached != nullptr ? *cached : nullptr;
    }
    if(graph == nullptr)
        return {nullptr,
                RecordFailure(miopenStatusUnsupportedOp,
                              "cannot build a hipDNN execution plan during HIP stream "
                              "capture; warm up this shape before capture")};
    if(!graph->warmup.ReadyForCapture())
        return {nullptr,
                RecordFailure(miopenStatusUnsupportedOp,
                              "the selected hipDNN engine cannot run its first execution "
                              "during HIP stream capture; run this problem once before "
                              "capture")};
    return {std::move(graph), miopenStatusSuccess};
}

// RecordFailure with explicit output: the error line goes to `os` if `log` is set.
miopenStatus_t
RecordFailureTo(miopenStatus_t status, std::string_view reason, bool log, std::ostream& os);

// Warns once that a forwarded call fell back to the handle-owned buffer because
// the caller's workspace was missing or smaller than needed.
void WarnUndersizedWorkspaceTo(size_t callerSize,
                               size_t needed,
                               bool log,
                               std::ostream& os,
                               std::atomic<bool>& warned) noexcept;
void WarnUndersizedWorkspace(size_t callerSize, size_t needed) noexcept;

// Records the exception being handled as a forwarded miopenStatusUnknownError,
// the status MIOpen returns for one, and returns it. Call only from a catch
// block.
miopenStatus_t RecordCurrentException() noexcept;

// Finds or builds the graph for `key`. `populate` fills in a new graph, `build(graph)`
// finalizes it in hipDNN, and `failureOf` turns what `build` returned into a recorded
// failure, or nullopt. They are parameters so that tests can stand in for hipDNN.
//
// The mutex is held across the build on purpose: a build can take seconds, but it happens
// once per problem, and serializing it is simpler than letting two threads race to build the
// same graph.
template <typename Graph, typename Cache, typename Build, typename FailureOf, typename ShouldCache>
std::pair<std::shared_ptr<Graph>, miopenStatus_t>
AcquireGraphWith(Cache& cache,
                 std::mutex& mutex,
                 const PlanKey& key,
                 const std::function<bool(Graph&)>& populate,
                 Build&& build,
                 FailureOf&& failureOf,
                 ShouldCache&& shouldCache)
{
    // Declared before the lock, so what they hold is destroyed after it is released. Destroying
    // a graph runs plugin code, and a plugin that called back into the wrapper from there would
    // wait on a lock its own thread holds. `graph` matters on the failure returns, where it is
    // the only reference; `displaced` is the graph the cache pushed out.
    std::shared_ptr<Graph> graph;
    decltype(cache.Insert(key, graph)) displaced;
    const std::lock_guard<std::mutex> lock(mutex);

    if(const auto* cached = cache.Find(key))
        return {*cached, miopenStatusSuccess};

    graph = std::make_shared<Graph>();
    if(!populate(*graph))
        return {nullptr,
                RecordFailure(miopenStatusUnsupportedOp,
                              "could not build a hipDNN graph for this problem")};

    const auto built = CallInsideHipdnn([&] { return build(*graph); });
    // Checked before caching: a graph built during a re-entry is not worth reusing.
    if(const auto failure = FailureOfGuardedCall(built, failureOf))
        return {nullptr, *failure};

    if(shouldCache())
        displaced = cache.Insert(key, graph);
    return {graph, miopenStatusSuccess};
}

template <typename Graph, typename Cache, typename Build, typename FailureOf>
std::pair<std::shared_ptr<Graph>, miopenStatus_t>
AcquireGraphWith(Cache& cache,
                 std::mutex& mutex,
                 const PlanKey& key,
                 const std::function<bool(Graph&)>& populate,
                 Build&& build,
                 FailureOf&& failureOf)
{
    return AcquireGraphWith<Graph>(cache,
                                   mutex,
                                   key,
                                   populate,
                                   std::forward<Build>(build),
                                   std::forward<FailureOf>(failureOf),
                                   [] { return true; });
}

// Runs a built graph under `mutex`. `queryWorkspace(needed)` reports the bytes needed,
// `ensureWorkspace(bytes)` returns a buffer owned by the handle or null, `execute` runs the
// graph on the given workspace, `recordEnd` marks the end of the work and returns whether it
// worked, and `failureOf` turns what hipDNN returned into a recorded failure, or nullopt.
// Reusable state machine for HandleState's workspace buffer, split out so host
// unit tests can exercise capture pinning and retired-buffer retention directly.
struct WorkspaceBufferState
{
    void* buffer          = nullptr;
    size_t size           = 0;
    bool pinnedForCapture = false;
    std::vector<void*> retiredCaptureBuffers;

    template <typename Alloc, typename SyncOld, typename Free>
    bool Ensure(size_t bytes, bool capturing, Alloc&& alloc, SyncOld&& syncOld, Free&& freeFn)
    {
        if(bytes <= size && (bytes == 0 || buffer != nullptr))
        {
            if(capturing && bytes > 0)
                pinnedForCapture = true;
            return true;
        }
        if(capturing)
            return false;

        void* grown = alloc(bytes);
        if(grown == nullptr)
            return false;

        if(buffer != nullptr)
        {
            if(pinnedForCapture)
            {
                // Keep buffers referenced by earlier captured graphs alive until miopenDestroy.
                retiredCaptureBuffers.push_back(buffer);
                pinnedForCapture = false;
            }
            else
            {
                syncOld();
                freeFn(buffer);
            }
        }
        buffer = grown;
        size   = bytes;
        return true;
    }

    template <typename SyncOld, typename Free>
    void Destroy(SyncOld&& syncOld, Free&& freeFn)
    {
        if(buffer != nullptr || !retiredCaptureBuffers.empty())
            syncOld();
        if(buffer != nullptr)
        {
            freeFn(buffer);
            buffer = nullptr;
            size   = 0;
        }
        for(void* retired : retiredCaptureBuffers)
            freeFn(retired);
        retiredCaptureBuffers.clear();
        pinnedForCapture = false;
    }
};

template <typename Prepare,
          typename QueryWorkspace,
          typename OnFallback,
          typename EnsureWorkspace,
          typename Execute,
          typename RecordEnd,
          typename FailureOf>
miopenStatus_t RunGraphWith(std::mutex& mutex,
                            void* callerWorkspace,
                            size_t callerWorkspaceSize,
                            bool capturing,
                            Prepare&& prepare,
                            QueryWorkspace&& queryWorkspace,
                            OnFallback&& onFallback,
                            EnsureWorkspace&& ensureWorkspace,
                            Execute&& execute,
                            RecordEnd&& recordEnd,
                            FailureOf&& failureOf)
{
    const std::lock_guard<std::mutex> lock(mutex);

    if(const auto failure = prepare())
        return *failure;

    int64_t needed = 0;
    if(const auto failure = failureOf(queryWorkspace(needed)))
        return *failure;

    void* workspace = callerWorkspace;
    if(needed > 0 &&
       (callerWorkspace == nullptr || callerWorkspaceSize < static_cast<size_t>(needed)))
    {
        if(!capturing)
        {
            const size_t provided = callerWorkspace == nullptr ? size_t{0} : callerWorkspaceSize;
            onFallback(provided, static_cast<size_t>(needed));
        }
        workspace = ensureWorkspace(static_cast<size_t>(needed));
        if(workspace == nullptr)
        {
            if(capturing)
                return RecordFailure(
                    miopenStatusUnsupportedOp,
                    "cannot grow the hipDNN workspace buffer during HIP stream capture; "
                    "pass a large enough workspace or run a warm-up call before capture");
            return RecordFailure(miopenStatusAllocFailed, "hipDNN workspace allocation failed");
        }
    }

    const auto executed = CallInsideHipdnn([&] { return execute(workspace); });
    // Skip recording lastWork during capture so we do not inject wrapper-internal
    // event nodes into the user's captured graph.
    const bool recorded = capturing ? true : recordEnd();
    if(const auto failure = FailureOfGuardedCall(executed, failureOf))
        return *failure;
    if(!recorded)
        return RecordFailure(miopenStatusInternalError,
                             "could not record the end of the hipDNN work on the MIOpen "
                             "handle's stream");

    ClearForwardedFailure();
    return miopenStatusSuccess;
}

template <typename Prepare,
          typename QueryWorkspace,
          typename OnFallback,
          typename EnsureWorkspace,
          typename Execute,
          typename RecordEnd,
          typename FailureOf>
miopenStatus_t RunGraphWith(std::mutex& mutex,
                            void* callerWorkspace,
                            size_t callerWorkspaceSize,
                            Prepare&& prepare,
                            QueryWorkspace&& queryWorkspace,
                            OnFallback&& onFallback,
                            EnsureWorkspace&& ensureWorkspace,
                            Execute&& execute,
                            RecordEnd&& recordEnd,
                            FailureOf&& failureOf)
{
    return RunGraphWith(mutex,
                        callerWorkspace,
                        callerWorkspaceSize,
                        /*capturing=*/false,
                        std::forward<Prepare>(prepare),
                        std::forward<QueryWorkspace>(queryWorkspace),
                        std::forward<OnFallback>(onFallback),
                        std::forward<EnsureWorkspace>(ensureWorkspace),
                        std::forward<Execute>(execute),
                        std::forward<RecordEnd>(recordEnd),
                        std::forward<FailureOf>(failureOf));
}

template <typename Prepare,
          typename QueryWorkspace,
          typename EnsureWorkspace,
          typename Execute,
          typename RecordEnd,
          typename FailureOf>
miopenStatus_t RunGraphWith(std::mutex& mutex,
                            void* callerWorkspace,
                            size_t callerWorkspaceSize,
                            Prepare&& prepare,
                            QueryWorkspace&& queryWorkspace,
                            EnsureWorkspace&& ensureWorkspace,
                            Execute&& execute,
                            RecordEnd&& recordEnd,
                            FailureOf&& failureOf)
{
    return RunGraphWith(
        mutex,
        callerWorkspace,
        callerWorkspaceSize,
        std::forward<Prepare>(prepare),
        std::forward<QueryWorkspace>(queryWorkspace),
        [](size_t, size_t) {},
        std::forward<EnsureWorkspace>(ensureWorkspace),
        std::forward<Execute>(execute),
        std::forward<RecordEnd>(recordEnd),
        std::forward<FailureOf>(failureOf));
}

template <typename QueryWorkspace,
          typename EnsureWorkspace,
          typename Execute,
          typename RecordEnd,
          typename FailureOf>
miopenStatus_t RunGraphWith(std::mutex& mutex,
                            void* callerWorkspace,
                            size_t callerWorkspaceSize,
                            QueryWorkspace&& queryWorkspace,
                            EnsureWorkspace&& ensureWorkspace,
                            Execute&& execute,
                            RecordEnd&& recordEnd,
                            FailureOf&& failureOf)
{
    return RunGraphWith(
        mutex,
        callerWorkspace,
        callerWorkspaceSize,
        []() -> std::optional<miopenStatus_t> { return std::nullopt; },
        std::forward<QueryWorkspace>(queryWorkspace),
        [](size_t, size_t) {},
        std::forward<EnsureWorkspace>(ensureWorkspace),
        std::forward<Execute>(execute),
        std::forward<RecordEnd>(recordEnd),
        std::forward<FailureOf>(failureOf));
}

using PopulateGraphFn = std::function<bool(hipdnn_frontend::graph::Graph&)>;
using VariantPack     = std::unordered_map<int64_t, void*>;
using BindScratchFn   = std::function<void(VariantPack&, void*)>;

// The scratch start's alignment. Offsets within the scratch that should keep
// it are multiples of this.
constexpr size_t kScratchAlignment = 256;

// `bytes` rounded up to a multiple of kScratchAlignment: where the next buffer
// starts if it is to stay aligned as the scratch start is.
inline size_t AlignScratch(size_t bytes)
{
    return (bytes + kScratchAlignment - 1) / kScratchAlignment * kScratchAlignment;
}

// Device scratch for graph outputs the caller has no buffer for. RunCachedGraph
// carves `bytes` from the handle's buffer and passes their start, aligned to
// kScratchAlignment, to `bind`, which adds the scratch pointers to the variant
// pack. Non-empty scratch puts the graph's workspace in that buffer too, so the
// caller's workspace is then not used. The scratch is reused by the next call on
// the handle, so its contents are lost.
struct GraphScratch
{
    size_t bytes = 0;
    BindScratchFn bind;
};

// Runs the graph for `key` on `handle`'s stream. On a cache miss, `populate`
// fills in a new graph, which is then built and cached. The caller's workspace
// is used when it is big enough and `scratch` is empty, and a buffer owned by
// the handle otherwise.
// Failures are recorded with RecordFailure.
miopenStatus_t RunCachedGraph(miopenHandle_t handle,
                              const PlanKey& key,
                              const PopulateGraphFn& populate,
                              VariantPack& variantPack,
                              void* workspace,
                              size_t workspaceSize,
                              const GraphScratch& scratch  = {},
                              bool warnOnWorkspaceFallback = true);

// One graph of a sequence for RunCachedGraphs. `bindScratch` may be empty.
struct GraphStep
{
    PlanKey key;
    PopulateGraphFn populate;
    VariantPack variantPack;
    BindScratchFn bindScratch;
};

// Runs `steps` in order on `handle`'s stream, as RunCachedGraph runs one graph,
// in the handle's buffer. Every step sees the same `scratchBytes` of scratch at
// the same kScratchAlignment-aligned address, so a step can read what an
// earlier one wrote there. No step runs unless every graph can be built.
miopenStatus_t
RunCachedGraphs(miopenHandle_t handle, std::vector<GraphStep>& steps, size_t scratchBytes);

} // namespace hipdnn
} // namespace wrapper
} // namespace miopen
