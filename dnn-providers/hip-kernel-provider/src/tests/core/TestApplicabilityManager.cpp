// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#ifdef __linux__
#include <dlfcn.h>
#include <pthread.h>

#include <cerrno>
#endif

#include "core/ApplicabilityManager.hpp"
#include "core/ApplicabilityPool.hpp"
#include "core/Container.hpp"
#include "core/GraphSchema.hpp"
#include "core/Handle.hpp"

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginVersionConstants.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/SdpaGraphMutators.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_plugin_sdk/ingestor/StagedApplicability.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#endif

using namespace hip_kernel_provider::core;

#ifdef __linux__
namespace
{
/// Thread creations left before pthread_create starts failing; negative means unlimited.
std::atomic<int> threadCreationsAllowed{-1};
} // namespace

/// Test-only interposer. The executable's definition wins over libpthread's for every
/// caller, std::thread included, so a test can make thread creation fail the way a
/// process at its thread limit does. Transparent unless a test arms it.
// The parameter names are glibc's own: readability-inconsistent-declaration-parameter-name
// reports a definition whose names differ at the declaration in <pthread.h>, where no NOLINT can
// reach it. They are reserved identifiers and break the parameter naming style.
// NOLINTBEGIN(bugprone-reserved-identifier, readability-identifier-naming)
extern "C" int pthread_create(pthread_t* __restrict __newthread,
                              const pthread_attr_t* __restrict __attr,
                              void* (*__start_routine)(void*),
                              void* __restrict __arg)
{
    using Real = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static const Real s_real = reinterpret_cast<Real>(dlsym(RTLD_NEXT, "pthread_create"));

    auto allowed = threadCreationsAllowed.load();
    while(allowed >= 0)
    {
        if(allowed == 0)
        {
            return EAGAIN;
        }
        if(threadCreationsAllowed.compare_exchange_weak(allowed, allowed - 1))
        {
            break;
        }
    }
    return s_real(__newthread, __attr, __start_routine, __arg);
}
// NOLINTEND(bugprone-reserved-identifier, readability-identifier-naming)
#endif

namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
using hipdnn_test_sdk::utilities::SharedLogRecorder;

/// Every task in this file finishes in milliseconds when the code under test is right. The
/// waits are bounded only so that a regression fails instead of hanging the binary.
constexpr auto RENDEZVOUS_TIMEOUT = std::chrono::seconds(5);

/// Runs a batch of @p taskCount on @p pool, calling @p extra for each index, and reports which
/// thread ran each one.
std::vector<std::thread::id> runOnPool(ApplicabilityPool& pool,
                                       std::size_t taskCount,
                                       std::size_t maxWorkers,
                                       bool& ran,
                                       const std::function<void(std::size_t)>& extra = {})
{
    std::vector<std::thread::id> threads(taskCount);
    ran = pool.tryRun(taskCount, maxWorkers, [&](std::size_t index) {
        threads[index] = std::this_thread::get_id();
        if(extra)
        {
            extra(index);
        }
    });
    return threads;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Knobs
// ---------------------------------------------------------------------------------------------

TEST(TestApplicabilityKnobs, MinOffloadVariantsDefaultsAndParses)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);

    EXPECT_EQ(parseMinOffloadVariants(""), DEFAULT_MIN_OFFLOAD_VARIANTS);
    EXPECT_EQ(parseMinOffloadVariants("0"), 0u);
    EXPECT_EQ(parseMinOffloadVariants("1000000000"), 1000000000u);
    EXPECT_EQ(recorder.countLogsAtLevel(HIPDNN_SEV_WARN), 0u) << recorder.getRecordedLogsAsString();

    const ScopedEnvironmentVariableSetter guard(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME);
    hipdnn_data_sdk::utilities::unsetEnv(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME);
    EXPECT_EQ(minOffloadVariantsFromEnv(), DEFAULT_MIN_OFFLOAD_VARIANTS);
}

TEST(TestApplicabilityKnobs, MinOffloadVariantsJunkFallsBackToTheDefaultWithAWarning)
{
    for(const std::string raw : {"many", "-1", "12abc"})
    {
        SCOPED_TRACE(raw);
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);

        EXPECT_EQ(parseMinOffloadVariants(raw), DEFAULT_MIN_OFFLOAD_VARIANTS);
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, raw))
            << recorder.getRecordedLogsAsString();
    }
}

TEST(TestApplicabilityKnobs, ThreadsAreCappedByPendingCpusAndNine)
{
    EXPECT_EQ(resolveTotalThreads(20, 64), 9u);
    EXPECT_EQ(resolveTotalThreads(3, 64), 3u);
    EXPECT_EQ(resolveTotalThreads(20, 4), 4u);
    EXPECT_EQ(resolveTotalThreads(1, 64), 1u);
    EXPECT_EQ(resolveTotalThreads(20, 0), 1u);
}

// ---------------------------------------------------------------------------------------------
// Pool and budget
// ---------------------------------------------------------------------------------------------

TEST(TestApplicabilityPool, BudgetGrantsWhatItHasAndNeverMore)
{
    WorkerBudget budget{3};

    EXPECT_EQ(budget.tryAcquire(2), 2u);
    EXPECT_EQ(budget.available(), 1u);
    EXPECT_EQ(budget.tryAcquire(5), 1u);
    EXPECT_EQ(budget.tryAcquire(1), 0u);

    budget.release(3);
    EXPECT_EQ(budget.available(), 3u);
}

TEST(TestApplicabilityPool, RunsEveryIndexExactlyOnceAndIndexZeroOnTheCaller)
{
    WorkerBudget budget{4};
    const auto baseline = ApplicabilityPool::liveThreads();
    {
        ApplicabilityPool pool{budget};
        constexpr std::size_t TASKS = 64;
        std::vector<std::atomic<int>> runs(TASKS);

        bool ran = false;
        const auto threads = runOnPool(pool, TASKS, 3, ran, [&](std::size_t index) {
            runs[index].fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        });

        ASSERT_TRUE(ran);
        for(std::size_t i = 0; i < TASKS; ++i)
        {
            EXPECT_EQ(runs[i].load(), 1) << "index " << i;
        }
        EXPECT_EQ(threads[0], std::this_thread::get_id());
        EXPECT_LE(pool.threadCount(), 3u);

        // The workers' grant is returned once the call has drained.
        EXPECT_EQ(budget.available(), 4u);
    }
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
}

TEST(TestApplicabilityPool, WorkersPickUpTasksWhileTheCallerIsBusy)
{
    WorkerBudget budget{2};
    ApplicabilityPool pool{budget};
    const auto caller = std::this_thread::get_id();

    std::mutex mutex;
    std::condition_variable cv;
    bool workerRan = false;

    bool ran = false;
    const auto threads = runOnPool(pool, 3, 2, ran, [&](std::size_t index) {
        if(index == 0)
        {
            // Hold the caller until a worker has run something, so the outcome cannot
            // depend on the caller draining the queue first.
            std::unique_lock<std::mutex> lock(mutex);
            cv.wait_for(lock, RENDEZVOUS_TIMEOUT, [&] { return workerRan; });
        }
        else if(std::this_thread::get_id() != caller)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            workerRan = true;
            cv.notify_all();
        }
    });

    ASSERT_TRUE(ran);
    EXPECT_TRUE(std::any_of(
        threads.begin(), threads.end(), [&](std::thread::id id) { return id != caller; }));
    EXPECT_GE(pool.threadCount(), 1u);
}

TEST(TestApplicabilityPool, RunsNothingWhenNoWorkerCanBeHad)
{
    WorkerBudget empty{0};
    ApplicabilityPool pool{empty};
    std::atomic<int> runs{0};

    EXPECT_FALSE(pool.tryRun(4, 3, [&](std::size_t) { runs.fetch_add(1); }));
    EXPECT_EQ(runs.load(), 0);
    EXPECT_EQ(pool.threadCount(), 0u);
}

TEST(TestApplicabilityPool, RunsNothingForFewerThanTwoTasksOrNoWorkers)
{
    WorkerBudget budget{4};
    ApplicabilityPool pool{budget};
    std::atomic<int> runs{0};

    EXPECT_FALSE(pool.tryRun(1, 3, [&](std::size_t) { runs.fetch_add(1); }));
    EXPECT_FALSE(pool.tryRun(4, 0, [&](std::size_t) { runs.fetch_add(1); }));
    EXPECT_EQ(runs.load(), 0);
    EXPECT_EQ(pool.threadCount(), 0u);
    EXPECT_EQ(budget.available(), 4u);
}

TEST(TestApplicabilityPool, DestructionJoinsEveryWorker)
{
    WorkerBudget budget{4};
    const auto baseline = ApplicabilityPool::liveThreads();
    {
        ApplicabilityPool pool{budget};
        bool ran = false;
        runOnPool(pool, 8, 3, ran, [](std::size_t) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        });
        ASSERT_TRUE(ran);
        ASSERT_GE(pool.threadCount(), 1u);

        // A warm pool keeps its workers between calls.
        EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline + pool.threadCount());
    }
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
}

#ifdef __linux__

namespace
{
/// Lets @p count more threads start, then fails every later creation until destroyed.
class ScopedThreadCreationLimit
{
public:
    explicit ScopedThreadCreationLimit(int count)
    {
        threadCreationsAllowed.store(count);
    }
    ~ScopedThreadCreationLimit()
    {
        threadCreationsAllowed.store(-1);
    }
    ScopedThreadCreationLimit(const ScopedThreadCreationLimit&) = delete;
    ScopedThreadCreationLimit& operator=(const ScopedThreadCreationLimit&) = delete;
};
} // namespace

TEST(TestApplicabilityPool, RunsNothingAndReturnsTheBudgetWhenNoThreadCanStart)
{
    WorkerBudget budget{4};
    const auto baseline = ApplicabilityPool::liveThreads();
    ApplicabilityPool pool{budget};
    std::atomic<int> runs{0};

    const ScopedThreadCreationLimit limit{0};
    EXPECT_FALSE(pool.tryRun(4, 3, [&](std::size_t) { runs.fetch_add(1); }));

    EXPECT_EQ(runs.load(), 0);
    EXPECT_EQ(pool.threadCount(), 0u);
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
    EXPECT_EQ(budget.available(), 4u);
}

TEST(TestApplicabilityPool, FinishesEveryTaskWithTheThreadsThatDidStart)
{
    WorkerBudget budget{4};
    const auto baseline = ApplicabilityPool::liveThreads();
    ApplicabilityPool pool{budget};
    std::array<std::atomic<int>, 6> runs{};

    {
        // Three workers are granted; only the first thread starts.
        const ScopedThreadCreationLimit limit{1};
        ASSERT_TRUE(
            pool.tryRun(runs.size(), 3, [&](std::size_t index) { runs[index].fetch_add(1); }));
    }

    for(const auto& count : runs)
    {
        EXPECT_EQ(count.load(), 1);
    }
    EXPECT_EQ(pool.threadCount(), 1u);
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline + 1);
    EXPECT_EQ(budget.available(), 4u);
}

#endif // __linux__

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

// ---------------------------------------------------------------------------------------------
// Manager over fake engines
// ---------------------------------------------------------------------------------------------

namespace
{

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::ApplicabilityScope;
using hipdnn_plugin_sdk::ingestor::IStagedApplicability;
using hipdnn_plugin_sdk::ingestor::PendingApplicability;
using hipdnn_plugin_sdk::ingestor::StagedApplicability;

using PlainEngine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;

/// A graph that counts reads of its tensor map, one of the lazily built views prewarmGraph
/// builds.
class CountingGraph : public hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper
{
public:
    using GraphWrapper::GraphWrapper;

    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        getTensorMap() const override
    {
        ++_tensorMapReads;
        return GraphWrapper::getTensorMap();
    }

    unsigned tensorMapReads() const
    {
        return _tensorMapReads.load();
    }

private:
    mutable std::atomic<unsigned> _tensorMapReads{0};
};

enum class Failure
{
    NONE,
    IN_BEGIN,
    IN_FINISH,
};

struct Thrown
{
    hipdnnPluginStatus_t status;
    std::string message;
};

/// What every fake engine reports into, shared across one test's engines so a finish can
/// wait for a sibling's finish on another thread.
class Journal
{
public:
    explicit Journal(std::thread::id caller)
        : _caller(caller)
    {
    }

    void recordFinish(int64_t engineId)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _finishes.emplace_back(engineId, std::this_thread::get_id());
        _cv.notify_all();
    }

    /// A call through the engine's plain isApplicable(), which the sequential loop makes and
    /// the staged path never does.
    void recordPlainCall(int64_t engineId)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _plainCalls.push_back(engineId);
    }

    /// How many times the graph's tensor map had been read when a finish started.
    void recordViewsAtFinish(unsigned reads)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _viewsAtFinish.push_back(reads);
    }

    std::vector<unsigned> viewsAtFinish() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _viewsAtFinish;
    }

    void recordHandWritten(int64_t engineId)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _handWritten.emplace_back(engineId, std::this_thread::get_id());
    }

    /// Blocks until some finish has run on a thread other than the current one.
    void awaitFinishOnAnotherThread()
    {
        const auto self = std::this_thread::get_id();
        std::unique_lock<std::mutex> lock(_mutex);
        _cv.wait_for(lock, RENDEZVOUS_TIMEOUT, [&] {
            return std::any_of(_finishes.begin(), _finishes.end(), [&](const auto& entry) {
                return entry.second != self;
            });
        });
    }

    /// Blocks until @p sameEngine finishes of @p engineId and @p otherEngines finishes of
    /// other engines have started, on any threads.
    void awaitMeeting(int64_t engineId, std::size_t sameEngine, std::size_t otherEngines)
    {
        std::unique_lock<std::mutex> lock(_mutex);
        _cv.wait_for(lock, RENDEZVOUS_TIMEOUT, [&] {
            const auto same = static_cast<std::size_t>(
                std::count_if(_finishes.begin(), _finishes.end(), [&](const auto& entry) {
                    return entry.first == engineId;
                }));
            return same >= sameEngine && _finishes.size() - same >= otherEngines;
        });
    }

    std::vector<std::pair<int64_t, std::thread::id>> finishes() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _finishes;
    }

    std::vector<std::pair<int64_t, std::thread::id>> handWritten() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _handWritten;
    }

    std::thread::id caller() const
    {
        return _caller;
    }

    bool anyFinishOffCaller() const
    {
        const auto all = finishes();
        return std::any_of(
            all.begin(), all.end(), [&](const auto& entry) { return entry.second != _caller; });
    }

    std::size_t finishCount(int64_t engineId) const
    {
        const auto all = finishes();
        return static_cast<std::size_t>(std::count_if(
            all.begin(), all.end(), [&](const auto& entry) { return entry.first == engineId; }));
    }

    std::size_t plainCallCount(int64_t engineId) const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return static_cast<std::size_t>(
            std::count(_plainCalls.begin(), _plainCalls.end(), engineId));
    }

    std::thread::id finishThread(int64_t engineId) const
    {
        for(const auto& entry : finishes())
        {
            if(entry.first == engineId)
            {
                return entry.second;
            }
        }
        return {};
    }

    void clear()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _finishes.clear();
        _handWritten.clear();
        _plainCalls.clear();
        _viewsAtFinish.clear();
    }

private:
    std::thread::id _caller;
    mutable std::mutex _mutex;
    std::condition_variable _cv;
    std::vector<std::pair<int64_t, std::thread::id>> _finishes;
    std::vector<std::pair<int64_t, std::thread::id>> _handWritten;
    std::vector<int64_t> _plainCalls;
    std::vector<unsigned> _viewsAtFinish;
};

/// The non-applicability half of the engine interface, which no test here reaches.
class FakeEngineBase : public PlainEngine
{
public:
    explicit FakeEngineBase(int64_t engineId)
        : _id(engineId)
    {
    }

    int64_t id() const override
    {
        return _id;
    }

    void getDetails(Handle& /*handle*/,
                    const IGraph& /*graph*/,
                    hipdnnPluginConstData_t& /*details*/) const override
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "not reached");
    }

    size_t getMaxWorkspaceSize(
        const Handle& /*handle*/,
        const IGraph& /*graph*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*config*/)
        const override
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "not reached");
    }

    void initializeExecutionContext(
        const Handle& /*handle*/,
        const IGraph& /*graph*/,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& /*config*/,
        Context& /*context*/) const override
    {
        throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "not reached");
    }

private:
    int64_t _id;
};

/// A hand-written engine: plain isApplicable only.
class FakeHandWrittenEngine : public FakeEngineBase
{
public:
    FakeHandWrittenEngine(int64_t engineId, bool verdict, Journal& journal)
        : FakeEngineBase(engineId)
        , _verdict(verdict)
        , _journal(journal)
    {
    }

    bool isApplicable(Handle& /*handle*/, const IGraph& /*graph*/) const override
    {
        _journal.recordHandWritten(id());
        return _verdict;
    }

private:
    bool _verdict;
    Journal& _journal;
};

struct StagedSpec
{
    int64_t id = 0;
    bool decided = false;
    bool verdict = false;
    std::size_t predictedVariants = 0;
    Failure failure = Failure::NONE;
    hipdnnPluginStatus_t failureStatus = HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR;
    std::string failureMessage;
    /// Hold this finish until a sibling's finish has run on another thread.
    bool awaitSibling = false;
    /// Hold this finish until this many finishes of its own engine and of other engines have
    /// started. Held on one engine, it makes concurrent calls meet inside the pool, and keeps
    /// their callers from draining the tasks that the workers must run.
    std::size_t holdForCallers = 0;
    std::size_t holdForOthers = 0;
};

/// An ingestor-style engine. Its plain isApplicable is begin-then-finish on the caller, which
/// is the invariant the real engines keep, so the sequential reference and the staged path
/// agree by construction and every difference is the manager's.
///
/// The spec is shared with the test, which may change it between calls -- never during one --
/// once the manager's iteration order is known.
class FakeStagedEngine : public FakeEngineBase, public IStagedApplicability<Handle>
{
public:
    FakeStagedEngine(std::shared_ptr<StagedSpec> spec, Journal& journal)
        : FakeEngineBase(spec->id)
        , _spec(std::move(spec))
        , _journal(journal)
    {
    }

    bool isApplicable(Handle& handle, const IGraph& graph) const override
    {
        _journal.recordPlainCall(id());
        ApplicabilityScope scope;
        auto staged = beginApplicability(handle, graph, scope);
        if(staged.decided)
        {
            return staged.verdict;
        }
        return finishApplicability(std::move(staged.pending));
    }

    StagedApplicability beginApplicability(Handle& /*handle*/,
                                           const IGraph& graph,
                                           ApplicabilityScope& /*scope*/) const override
    {
        if(_spec->failure == Failure::IN_BEGIN)
        {
            throw HipdnnPluginException(_spec->failureStatus, _spec->failureMessage);
        }

        StagedApplicability staged;
        if(_spec->decided)
        {
            staged.decided = true;
            staged.verdict = _spec->verdict;
            return staged;
        }

        auto state = std::make_unique<State>();
        state->predictedVariants = _spec->predictedVariants;
        state->verdict = _spec->verdict;
        state->owner = this;
        state->graph = &graph;
        staged.pending = PendingApplicability(std::move(state));
        return staged;
    }

    bool finishApplicability(PendingApplicability&& pending) const override
    {
        const auto released = pending.release();
        // The SDK's RTTI-free tag, as GenericPlanBuilder uses it.
        const auto* state = released != nullptr && released->owner == this
                                ? static_cast<const State*>(released.get())
                                : nullptr;

        _journal.recordFinish(id());
        if(state != nullptr)
        {
            if(const auto* counting = dynamic_cast<const CountingGraph*>(state->graph))
            {
                _journal.recordViewsAtFinish(counting->tensorMapReads());
            }
        }
        if(_spec->awaitSibling)
        {
            _journal.awaitFinishOnAnotherThread();
        }
        if(_spec->holdForCallers > 0)
        {
            _journal.awaitMeeting(id(), _spec->holdForCallers, _spec->holdForOthers);
        }
        // Long enough for the other tasks of the call to be in flight at the same time.
        std::this_thread::sleep_for(std::chrono::microseconds(300));

        if(_spec->failure == Failure::IN_FINISH)
        {
            throw HipdnnPluginException(_spec->failureStatus, _spec->failureMessage);
        }
        return state != nullptr && state->verdict;
    }

private:
    struct State : PendingApplicability::State
    {
        bool verdict = false;
        const IGraph* graph = nullptr;
    };

    std::shared_ptr<StagedSpec> _spec;
    Journal& _journal;
};

/// The outcome of one getApplicableEngineIds call: the ids, or what it threw.
struct Outcome
{
    std::vector<int64_t> ids;
    bool threw = false;
    bool threwPluginException = false;
    Thrown thrown{HIPDNN_PLUGIN_STATUS_SUCCESS, {}};
};

class TestApplicabilityManager : public ::testing::Test
{
protected:
    TestApplicabilityManager()
        : _graphBuffer(hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph())
        , _graph(_graphBuffer.GetBufferPointer(), _graphBuffer.GetSize())
        , _journal(std::this_thread::get_id())
    {
    }

    void addHandWritten(ApplicabilityManager& manager, int64_t engineId, bool verdict)
    {
        manager.addEngine(std::make_unique<FakeHandWrittenEngine>(engineId, verdict, _journal));
    }

    /// Registers a staged fake and returns its spec, for adjusting between calls.
    std::shared_ptr<StagedSpec> addStaged(ApplicabilityManager& manager, StagedSpec spec)
    {
        auto shared = std::make_shared<StagedSpec>(std::move(spec));
        manager.addEngine(std::make_unique<FakeStagedEngine>(shared, _journal));
        return shared;
    }

    static StagedSpec pending(int64_t engineId, bool verdict, std::size_t predicted)
    {
        StagedSpec spec;
        spec.id = engineId;
        spec.verdict = verdict;
        spec.predictedVariants = predicted;
        return spec;
    }

    static StagedSpec decided(int64_t engineId, bool verdict)
    {
        StagedSpec spec;
        spec.id = engineId;
        spec.decided = true;
        spec.verdict = verdict;
        return spec;
    }

    /// One call with the offload threshold set. An empty value means unset.
    Outcome run(ApplicabilityManager& manager, const std::string& minOffload)
    {
        const ScopedEnvironmentVariableSetter offloadKnob(
            APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME);
        setOrUnset(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME, minOffload);

        return call(manager, _handle, _graph);
    }

    /// One call through the base class's sequential loop: the answer every threaded call must
    /// match.
    Outcome runSequential(ApplicabilityManager& manager)
    {
        return capture([&] {
            auto ids = static_cast<ApplicabilityManager::Base&>(manager).getApplicableEngineIds(
                _handle, _graph);
            std::sort(ids.begin(), ids.end());
            return ids;
        });
    }

    /// One call, reporting what it returned or threw. It touches no environment, so
    /// concurrent callers can share it.
    static Outcome call(ApplicabilityManager& manager, Handle& handle, const IGraph& graph)
    {
        return capture([&] { return manager.getApplicableEngineIds(handle, graph); });
    }

    static Outcome capture(const std::function<std::vector<int64_t>()>& getIds)
    {
        Outcome outcome;
        try
        {
            outcome.ids = getIds();
        }
        catch(const HipdnnPluginException& e)
        {
            outcome.threw = true;
            outcome.threwPluginException = true;
            outcome.thrown = {e.getStatus(), e.what()};
        }
        catch(const std::exception& e)
        {
            outcome.threw = true;
            outcome.thrown = {HIPDNN_PLUGIN_STATUS_SUCCESS, e.what()};
        }
        return outcome;
    }

    /// Offloading needs a worker, which a one-CPU host never grants.
    static bool lacksASecondCpu()
    {
        return affinityCpuCount() < 2;
    }

    /// The manager's own iteration order, filtered to @p wanted: the order every
    /// getApplicableEngineIds result must come back in.
    static std::vector<int64_t> inIterationOrder(const ApplicabilityManager& manager,
                                                 const std::vector<int64_t>& wanted)
    {
        std::vector<int64_t> ordered;
        for(const auto engineId : manager.getAllEngineIds())
        {
            if(std::find(wanted.begin(), wanted.end(), engineId) != wanted.end())
            {
                ordered.push_back(engineId);
            }
        }
        std::sort(ordered.begin(), ordered.end());
        return ordered;
    }

    bool allFinishesOnCaller() const
    {
        return !_journal.anyFinishOffCaller();
    }

    flatbuffers::FlatBufferBuilder _graphBuffer;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper _graph;
    Handle _handle;
    Journal _journal;

private:
    static void setOrUnset(const char* name, const std::string& value)
    {
        if(value.empty())
        {
            hipdnn_data_sdk::utilities::unsetEnv(name);
        }
        else
        {
            hipdnn_data_sdk::utilities::setEnv(name, value.c_str());
        }
    }
};

constexpr int64_t HAND_YES = 0x1001;
constexpr int64_t HAND_NO = 0x1002;
constexpr int64_t DECIDED_YES = 0x2001;
constexpr int64_t DECIDED_NO = 0x2002;
constexpr int64_t PENDING_A = 0x3001;
constexpr int64_t PENDING_B = 0x3002;
constexpr int64_t PENDING_C = 0x3003;
constexpr int64_t PENDING_D = 0x3004;
constexpr int64_t PENDING_E = 0x3005;

} // namespace

TEST_F(TestApplicabilityManager, ThreadedResultsMatchSequentialAcrossEveryThreshold)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addHandWritten(manager, HAND_YES, true);
    addHandWritten(manager, HAND_NO, false);
    addStaged(manager, decided(DECIDED_YES, true));
    addStaged(manager, decided(DECIDED_NO, false));
    // Σ − max = 760: offloaded at T = 0 and 200, inline at 10^9.
    const auto largest = addStaged(manager, pending(PENDING_A, true, 900));
    addStaged(manager, pending(PENDING_B, false, 400));
    addStaged(manager, pending(PENDING_C, true, 300));
    addStaged(manager, pending(PENDING_D, true, 50));
    addStaged(manager, pending(PENDING_E, false, 10));
    ASSERT_EQ(manager.stagedEngineCount(), 7u);

    const auto expected
        = inIterationOrder(manager, {HAND_YES, DECIDED_YES, PENDING_A, PENDING_C, PENDING_D});

    const auto sequential = runSequential(manager);
    ASSERT_FALSE(sequential.threw) << sequential.thrown.message;
    ASSERT_EQ(sequential.ids, expected);

    for(const std::string minOffload : {"0", "200", "1000000000"})
    {
        SCOPED_TRACE("MIN_OFFLOAD_VARIANTS=" + minOffload);
        // A one-CPU host never grants a worker, so nothing is offloaded there.
        const bool gateOpens = minOffload != "1000000000" && !lacksASecondCpu();
        // Where the gate opens, hold the caller's engine until a worker has finished one, so
        // the threaded path is the one compared rather than a caller that drained the whole
        // batch before any worker woke.
        largest->awaitSibling = gateOpens;
        _journal.clear();

        const auto outcome = run(manager, minOffload);

        ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
        EXPECT_EQ(outcome.ids, sequential.ids);
        EXPECT_EQ(_journal.anyFinishOffCaller(), gateOpens);
        for(const auto& [engineId, thread] : _journal.handWritten())
        {
            EXPECT_EQ(thread, _journal.caller()) << "hand-written engine " << engineId;
        }
    }
    EXPECT_EQ(budget.available(), 8u);
}

TEST_F(TestApplicabilityManager, StaysInlineWithFewerThanTwoPending)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addStaged(manager, decided(DECIDED_YES, true));
    addStaged(manager, decided(DECIDED_NO, false));
    addStaged(manager, pending(PENDING_A, true, 1000000));

    const auto outcome = run(manager, "0");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {DECIDED_YES, PENDING_A}));
    EXPECT_TRUE(allFinishesOnCaller());
    EXPECT_EQ(pool.threadCount(), 0u);
    // A decided engine has nothing left to finish.
    EXPECT_EQ(_journal.finishCount(DECIDED_YES), 0u);
    EXPECT_EQ(_journal.finishCount(DECIDED_NO), 0u);
    EXPECT_EQ(_journal.finishCount(PENDING_A), 1u);
}

TEST_F(TestApplicabilityManager, StaysInlineWhenOffloadedVariantsAreBelowTheThreshold)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    // Σ − max = 200.
    addStaged(manager, pending(PENDING_A, true, 100));
    addStaged(manager, pending(PENDING_B, true, 100));
    addStaged(manager, pending(PENDING_C, false, 100));

    const auto outcome = run(manager, "201");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B}));
    EXPECT_TRUE(allFinishesOnCaller());
    EXPECT_EQ(pool.threadCount(), 0u);
}

TEST_F(TestApplicabilityManager, OffloadsWhenOffloadedVariantsReachTheThreshold)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    // Σ − max = 200, exactly T: the gate is inclusive.
    for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C})
    {
        auto spec = pending(engineId, engineId != PENDING_C, 100);
        spec.awaitSibling = true;
        addStaged(manager, std::move(spec));
    }

    const auto outcome = run(manager, "200");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B}));
    EXPECT_TRUE(_journal.anyFinishOffCaller());
}

TEST_F(TestApplicabilityManager, RunsTheLargestPendingEngineOnTheCaller)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    // The largest is added in the middle so neither first nor last position is mistaken
    // for "largest".
    addStaged(manager, pending(PENDING_A, true, 300));
    auto largest = pending(PENDING_B, true, 5000);
    largest.awaitSibling = true;
    addStaged(manager, std::move(largest));
    addStaged(manager, pending(PENDING_C, true, 300));
    addHandWritten(manager, HAND_YES, true);
    addStaged(manager, decided(DECIDED_NO, false));

    const auto outcome = run(manager, "0");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B, PENDING_C, HAND_YES}));
    EXPECT_EQ(_journal.finishThread(PENDING_B), _journal.caller());
    EXPECT_TRUE(_journal.anyFinishOffCaller());
    EXPECT_GE(pool.threadCount(), 1u);
    for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C})
    {
        EXPECT_EQ(_journal.finishCount(engineId), 1u) << "engine " << engineId;
    }
    EXPECT_EQ(_journal.finishCount(DECIDED_NO), 0u);
    for(const auto& [engineId, thread] : _journal.handWritten())
    {
        EXPECT_EQ(thread, _journal.caller()) << "hand-written engine " << engineId;
    }
    // Workers return their slots when the call drains.
    EXPECT_EQ(budget.available(), 8u);
}

TEST_F(TestApplicabilityManager, SkipsEnginesThatThrowInFinishThreadedOrNot)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    // Two throwers in finish, and each in turn the largest, so the outcome cannot depend on
    // "whichever ran on the caller" or "whichever finished first".
    for(const bool lowerIsLargest : {true, false})
    {
        SCOPED_TRACE(lowerIsLargest ? "lower index is the largest" : "higher index is the largest");

        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        _journal.clear();

        addHandWritten(manager, HAND_YES, true);
        addStaged(manager, pending(PENDING_C, true, 700));
        const auto specA = addStaged(manager, pending(PENDING_A, true, 0));
        const auto specB = addStaged(manager, pending(PENDING_B, true, 0));

        // The iteration order is the manager's to choose; read it back and assign the
        // failures by position.
        const auto order = inIterationOrder(manager, {PENDING_A, PENDING_B});
        ASSERT_EQ(order.size(), 2u);
        const auto& lower = order[0] == PENDING_A ? specA : specB;
        const auto& higher = order[0] == PENDING_A ? specB : specA;

        lower->failure = Failure::IN_FINISH;
        lower->failureStatus = HIPDNN_PLUGIN_STATUS_INVALID_VALUE;
        lower->failureMessage = "lower index failed";
        higher->failure = Failure::IN_FINISH;
        higher->failureStatus = HIPDNN_PLUGIN_STATUS_ALLOC_FAILED;
        higher->failureMessage = "higher index failed";
        const auto& largest = lowerIsLargest ? lower : higher;
        const auto& smaller = lowerIsLargest ? higher : lower;
        largest->predictedVariants = 5000;
        smaller->predictedVariants = 400;

        const auto sequential = runSequential(manager);
        largest->awaitSibling = true;
        const auto threaded = run(manager, "0");

        // Neither failure aborts the query: both engines drop out, the healthy ones stay, in
        // the manager's order.
        const auto expected = inIterationOrder(manager, {HAND_YES, PENDING_C});
        for(const auto* outcome : {&sequential, &threaded})
        {
            ASSERT_FALSE(outcome->threw) << outcome->thrown.message;
            EXPECT_EQ(outcome->ids, expected);
        }
        EXPECT_EQ(threaded.ids, sequential.ids);
        EXPECT_EQ(_journal.finishCount(PENDING_A), 2u);
        EXPECT_EQ(_journal.finishCount(PENDING_B), 2u);
        EXPECT_TRUE(_journal.anyFinishOffCaller());
        // The call returns its workers' slots.
        EXPECT_EQ(budget.available(), 8u);
    }
}

TEST_F(TestApplicabilityManager, SkipsEnginesThatThrowInBeginOrFinishThreadedOrNot)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addStaged(manager, pending(PENDING_C, true, 700));
    addStaged(manager, pending(PENDING_D, true, 700));
    const auto specA = addStaged(manager, pending(PENDING_A, true, 600));
    const auto specB = addStaged(manager, pending(PENDING_B, true, 600));

    const auto order = inIterationOrder(manager, {PENDING_A, PENDING_B});
    ASSERT_EQ(order.size(), 2u);
    const auto& lower = order[0] == PENDING_A ? specA : specB;
    const auto& higher = order[0] == PENDING_A ? specB : specA;

    // The lower index fails late, in its variant stage; the higher index fails early, in
    // begin on the caller. Both are inapplicable and the two healthy engines are reported,
    // whichever stage the failure came from.
    lower->failure = Failure::IN_FINISH;
    lower->failureStatus = HIPDNN_PLUGIN_STATUS_INVALID_VALUE;
    lower->failureMessage = "variant stage failed";
    higher->failure = Failure::IN_BEGIN;
    higher->failureStatus = HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    higher->failureMessage = "graph stage failed";

    const auto sequential = runSequential(manager);
    const auto threaded = run(manager, "0");

    const auto expected = inIterationOrder(manager, {PENDING_C, PENDING_D});
    for(const auto* outcome : {&sequential, &threaded})
    {
        ASSERT_FALSE(outcome->threw) << outcome->thrown.message;
        EXPECT_EQ(outcome->ids, expected);
    }
    EXPECT_EQ(threaded.ids, sequential.ids);
    EXPECT_EQ(budget.available(), 8u);
}

TEST_F(TestApplicabilityManager, ExhaustedBudgetRunsInlineWithTheSameResult)
{
    WorkerBudget budget{4};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addHandWritten(manager, HAND_NO, false);
    addStaged(manager, pending(PENDING_A, true, 5000));
    addStaged(manager, pending(PENDING_B, false, 5000));
    addStaged(manager, pending(PENDING_C, true, 5000));
    addStaged(manager, pending(PENDING_D, true, 5000));
    const auto expected = inIterationOrder(manager, {PENDING_A, PENDING_C, PENDING_D});

    // Another call holds every worker slot.
    const auto held = budget.tryAcquire(4);
    ASSERT_EQ(held, 4u);

    const auto outcome = run(manager, "0");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, expected);
    EXPECT_TRUE(allFinishesOnCaller());
    EXPECT_EQ(pool.threadCount(), 0u);
    EXPECT_EQ(budget.available(), 0u);

    budget.release(held);
}

TEST_F(TestApplicabilityManager, ZeroCapacityBudgetRunsInlineWithTheSameResult)
{
    WorkerBudget budget{0};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addStaged(manager, pending(PENDING_A, true, 5000));
    addStaged(manager, pending(PENDING_B, false, 5000));
    addStaged(manager, pending(PENDING_C, true, 5000));

    const auto outcome = run(manager, "0");

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_C}));
    EXPECT_TRUE(allFinishesOnCaller());
    EXPECT_EQ(pool.threadCount(), 0u);
}

TEST_F(TestApplicabilityManager, DestroyingThePoolOwnerJoinsEveryWorker)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    const auto baseline = ApplicabilityPool::liveThreads();
    {
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C, PENDING_D})
        {
            auto spec = pending(engineId, true, 5000);
            spec.awaitSibling = true;
            addStaged(manager, std::move(spec));
        }

        const auto outcome = run(manager, "0");

        ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
        ASSERT_TRUE(_journal.anyFinishOffCaller());
        ASSERT_GE(pool.threadCount(), 1u);
        EXPECT_GT(ApplicabilityPool::liveThreads(), baseline);
    }
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
}

TEST_F(TestApplicabilityManager, DestroyingTheContainerJoinsEveryWorker)
{
    // The container also holds the build's real engines, whose applicability checks may
    // resolve the device.
    SKIP_IF_NO_DEVICES();

    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    const auto baseline = ApplicabilityPool::liveThreads();
    {
        Container container;
        auto& manager = container.getEngineManager();
        for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C, PENDING_D})
        {
            auto spec = pending(engineId, true, 1000000);
            spec.awaitSibling = true;
            addStaged(manager, std::move(spec));
        }

        const auto outcome = run(manager, "0");

        ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
        for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C, PENDING_D})
        {
            EXPECT_NE(std::find(outcome.ids.begin(), outcome.ids.end(), engineId),
                      outcome.ids.end())
                << "engine " << engineId;
        }
        ASSERT_TRUE(_journal.anyFinishOffCaller());
        EXPECT_GT(ApplicabilityPool::liveThreads(), baseline);
    }
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
}

// A call that stays on the caller thread leaves the graph's lazily built views to the engines
// that read them, as the sequential loop does: it pays for none up front.
TEST_F(TestApplicabilityManager, ACallThatStaysInlineBuildsNoGraphViewsOfItsOwn)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    addStaged(manager, pending(PENDING_A, true, 1000));
    addStaged(manager, pending(PENDING_B, true, 1000));

    const flatbuffers::FlatBufferBuilder buffer
        = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const CountingGraph graph(buffer.GetBufferPointer(), buffer.GetSize());
    Handle handle;
    const ScopedEnvironmentVariableSetter offloadKnob(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME,
                                                      "1000000000");

    const auto outcome = call(manager, handle, graph);

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B}));
    EXPECT_TRUE(allFinishesOnCaller());
    EXPECT_EQ(graph.tensorMapReads(), 0u);
}

// Workers read the graph's views alongside the caller, so they must exist before any finish
// starts, on any thread.
TEST_F(TestApplicabilityManager, OffloadingBuildsTheGraphViewsBeforeAnyFinishRuns)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    for(const auto engineId : {PENDING_A, PENDING_B})
    {
        auto spec = pending(engineId, true, 1000);
        spec.awaitSibling = true;
        addStaged(manager, std::move(spec));
    }

    const flatbuffers::FlatBufferBuilder buffer
        = hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph();
    const CountingGraph graph(buffer.GetBufferPointer(), buffer.GetSize());
    Handle handle;
    const ScopedEnvironmentVariableSetter offloadKnob(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME,
                                                      "0");

    const auto outcome = call(manager, handle, graph);

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    ASSERT_TRUE(_journal.anyFinishOffCaller());
    const auto views = _journal.viewsAtFinish();
    ASSERT_EQ(views.size(), 2u);
    for(const auto reads : views)
    {
        EXPECT_GE(reads, 1u) << "a finish started before the graph's views were built";
    }
}

// A static gate: fewer than two staged engines can never have two pending, so they keep the
// base class's loop, which calls each engine's plain isApplicable(). The staged path calls
// begin and finish instead.
TEST_F(TestApplicabilityManager, FewerThanTwoStagedEnginesKeepTheSequentialLoop)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};

    addHandWritten(manager, HAND_YES, true);
    addStaged(manager, pending(PENDING_A, true, 1000000));
    ASSERT_EQ(manager.stagedEngineCount(), 1u);

    const auto single = run(manager, "0");

    ASSERT_FALSE(single.threw) << single.thrown.message;
    EXPECT_EQ(single.ids, inIterationOrder(manager, {HAND_YES, PENDING_A}));
    EXPECT_EQ(_journal.plainCallCount(PENDING_A), 1u);
    EXPECT_EQ(pool.threadCount(), 0u);

    // A second staged engine opens the gate: begin and finish replace the plain call.
    addStaged(manager, pending(PENDING_B, true, 1000000));
    _journal.clear();
    const auto pair = run(manager, "0");

    ASSERT_FALSE(pair.threw) << pair.thrown.message;
    EXPECT_EQ(pair.ids, inIterationOrder(manager, {HAND_YES, PENDING_A, PENDING_B}));
    EXPECT_EQ(_journal.plainCallCount(PENDING_A), 0u);
    EXPECT_EQ(_journal.plainCallCount(PENDING_B), 0u);
}

// Nothing configured: offloading starts at DEFAULT_MIN_OFFLOAD_VARIANTS offloadable variants,
// which is the second engine's here, since the largest stays on the caller.
TEST_F(TestApplicabilityManager, OffloadsByDefaultFromTheDefaultThreshold)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    for(const bool reachesDefault : {false, true})
    {
        SCOPED_TRACE(reachesDefault ? "offloadable variants at the default"
                                    : "offloadable variants one below the default");
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        _journal.clear();

        auto largest = pending(PENDING_A, true, 5000);
        largest.awaitSibling = reachesDefault;
        addStaged(manager, std::move(largest));
        auto second = pending(PENDING_B,
                              true,
                              reachesDefault ? DEFAULT_MIN_OFFLOAD_VARIANTS
                                             : DEFAULT_MIN_OFFLOAD_VARIANTS - 1);
        second.awaitSibling = reachesDefault;
        addStaged(manager, std::move(second));

        const auto outcome = run(manager, "");

        ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
        EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B}));
        EXPECT_EQ(_journal.anyFinishOffCaller(), reachesDefault);
    }
}

// One Container's pool serves every handle, so concurrent calls share it. Both callers
// must get the sequential answer, and the budget and the threads must come back whole.
TEST_F(TestApplicabilityManager, TwoCallersShareOnePoolAndEachGetTheSequentialAnswer)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    const auto baseline = ApplicabilityPool::liveThreads();
    {
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};

        addHandWritten(manager, HAND_YES, true);
        addStaged(manager, decided(DECIDED_NO, false));
        const auto largest = addStaged(manager, pending(PENDING_A, true, 900));
        addStaged(manager, pending(PENDING_B, false, 400));
        addStaged(manager, pending(PENDING_C, true, 300));
        const auto expected = inIterationOrder(manager, {HAND_YES, PENDING_A, PENDING_C});

        const auto sequential = runSequential(manager);
        ASSERT_FALSE(sequential.threw) << sequential.thrown.message;
        ASSERT_EQ(sequential.ids, expected);

        // Each call runs its largest engine, A, on its caller. Hold both callers there until
        // the pool has started the other four tasks, two per call. Only workers can run
        // them, so the pool serves both batches at once with neither caller free to drain
        // either.
        largest->holdForCallers = 2;
        largest->holdForOthers = 4;
        _journal.clear();

        const ScopedEnvironmentVariableSetter offloadKnob(
            APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME, "0");

        // A graph's lazily built views belong to its caller, so each caller has its own.
        struct Caller
        {
            Caller()
                : buffer(hipdnn_test_sdk::utilities::createValidBatchnormInferenceGraph())
                , graph(buffer.GetBufferPointer(), buffer.GetSize())
            {
            }

            flatbuffers::FlatBufferBuilder buffer;
            hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph;
            Handle handle;
            std::thread::id thread;
            Outcome outcome;
        };

        std::array<Caller, 2> callers;
        std::vector<std::thread> threads;
        threads.reserve(callers.size());
        for(auto& caller : callers)
        {
            threads.emplace_back([&manager, &caller] {
                caller.thread = std::this_thread::get_id();
                caller.outcome = call(manager, caller.handle, caller.graph);
            });
        }
        for(auto& thread : threads)
        {
            thread.join();
        }

        for(const auto& caller : callers)
        {
            ASSERT_FALSE(caller.outcome.threw) << caller.outcome.thrown.message;
            EXPECT_EQ(caller.outcome.ids, sequential.ids);
        }

        const auto onACaller = [&callers](std::thread::id thread) {
            return thread == callers[0].thread || thread == callers[1].thread;
        };
        std::vector<std::thread::id> largestThreads;
        for(const auto& [engineId, thread] : _journal.finishes())
        {
            if(engineId == PENDING_A)
            {
                largestThreads.push_back(thread);
                EXPECT_TRUE(onACaller(thread));
            }
            else
            {
                EXPECT_FALSE(onACaller(thread)) << "engine " << engineId << " ran on a caller";
            }
        }
        ASSERT_EQ(largestThreads.size(), 2u);
        EXPECT_NE(largestThreads[0], largestThreads[1]);
        for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C})
        {
            EXPECT_EQ(_journal.finishCount(engineId), 2u) << "engine " << engineId;
        }
        EXPECT_EQ(_journal.finishCount(DECIDED_NO), 0u);

        EXPECT_EQ(budget.available(), 8u);
        EXPECT_GE(pool.threadCount(), 1u);
        EXPECT_LE(pool.threadCount(), 4u);
    }
    EXPECT_EQ(ApplicabilityPool::liveThreads(), baseline);
}

// ---------------------------------------------------------------------------
// The provider's schema guard (GraphSchema.hpp)
// ---------------------------------------------------------------------------

namespace
{

/// Which cumulative-length tensors a test graph's SDPA node names.
enum class CuSides
{
    NONE,
    Q,
    KV,
    BOTH
};

/// The graph-schema fields a test graph uses: one FLOAT tensor carrying them.
struct SchemaFields
{
    int64_t alignment = 16;
    bool ragged = false;
    int64_t multiplier = 1;
    bool overrideShape = false;
    bool runtimePassByValue = false;
    /// The cumulative-length tensors an SDPA node carries.
    CuSides cuSeqLen = CuSides::NONE;
    /// A floor the writer stamped, when set.
    std::optional<hipdnn_data_sdk::utilities::Version> stamp;
};

flatbuffers::FlatBufferBuilder schemaGraph(const SchemaFields& fields)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    const std::vector<int64_t> dims{1, 1, 1, 1};
    const std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<flatbuffers::Offset<data_objects::TensorAttributes>> tensors;
    tensors.push_back(data_objects::CreateTensorAttributesDirect(
        builder,
        1,
        "x",
        data_objects::DataType::FLOAT,
        &strides,
        &dims,
        false,
        data_objects::TensorValue::NONE,
        0,
        fields.runtimePassByValue,
        fields.ragged ? flatbuffers::Optional<int64_t>(2) : flatbuffers::nullopt,
        fields.alignment,
        fields.multiplier));
    const auto tensorsVector = builder.CreateVector(tensors);
    std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
    if(fields.cuSeqLen != CuSides::NONE)
    {
        data_objects::SdpaAttributesBuilder sdpa(builder);
        if(fields.cuSeqLen == CuSides::Q || fields.cuSeqLen == CuSides::BOTH)
        {
            sdpa.add_cu_seq_len_q_tensor_uid(1);
        }
        if(fields.cuSeqLen == CuSides::KV || fields.cuSeqLen == CuSides::BOTH)
        {
            sdpa.add_cu_seq_len_kv_tensor_uid(1);
        }
        const auto attributes = sdpa.Finish();
        nodes.push_back(data_objects::CreateNodeDirect(builder,
                                                       "sdpa_fwd",
                                                       data_objects::DataType::FLOAT,
                                                       data_objects::NodeAttributes::SdpaAttributes,
                                                       attributes.Union()));
    }
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graph(builder);
    graph.add_tensors(tensorsVector);
    graph.add_nodes(nodesVector);
    graph.add_is_override_shape_enabled(fields.overrideShape);
    std::optional<data_objects::EngineApiVersion> stamp;
    if(fields.stamp.has_value())
    {
        stamp = hipdnn_plugin_sdk::toEngineApiVersion(*fields.stamp);
        graph.add_min_required_engine_api_version(&*stamp);
    }
    builder.Finish(graph.Finish());
    return builder;
}

SchemaFields withAlignment(int64_t alignment)
{
    SchemaFields fields;
    fields.alignment = alignment;
    return fields;
}

SchemaFields withRagged(int64_t multiplier = 1)
{
    SchemaFields fields;
    fields.ragged = true;
    fields.multiplier = multiplier;
    return fields;
}

SchemaFields withCuSeqLen(CuSides sides)
{
    SchemaFields fields;
    fields.cuSeqLen = sides;
    return fields;
}

SchemaFields withOverrideShape()
{
    SchemaFields fields;
    fields.overrideShape = true;
    return fields;
}

SchemaFields withPassByValue()
{
    SchemaFields fields;
    fields.runtimePassByValue = true;
    return fields;
}

SchemaFields stamped(const char* version, SchemaFields fields = {})
{
    fields.stamp = hipdnn_data_sdk::utilities::Version{std::string(version)};
    return fields;
}

constexpr int64_t BASELINE_HAND = 0x4001;
constexpr int64_t BASELINE_STAGED = 0x4002;
constexpr int64_t OPTED_IN_1_3 = 0x4003;
constexpr int64_t OPTED_IN_1_4 = 0x4004;

} // namespace

TEST(TestGraphSchemaGuard, TheProviderBaselineIsTheSchemaItDeclaredBeforeTheBump)
{
    EXPECT_EQ(hip_kernel_provider::core::providerBaselineGraphSchema().str(), "1.2.0");
}

TEST(TestGraphSchemaGuard, AGraphsFloorIsItsFieldsOrItsStampWhicheverIsNewer)
{
    const auto floorOf = [](const SchemaFields& fields) {
        const auto buffer = schemaGraph(fields);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            buffer.GetBufferPointer(), buffer.GetSize());
        return hip_kernel_provider::core::graphSchemaFloor(graph).str();
    };
    EXPECT_EQ(floorOf({}), "1.0.0");
    EXPECT_EQ(floorOf(withOverrideShape()), "1.1.0");
    EXPECT_EQ(floorOf(withPassByValue()), "1.2.0");
    EXPECT_EQ(floorOf(withAlignment(8)), "1.3.0");
    EXPECT_EQ(floorOf(withRagged()), "1.3.0");
    EXPECT_EQ(floorOf(withRagged(4)), "1.4.0");
    EXPECT_EQ(floorOf(withCuSeqLen(CuSides::Q)), "1.6.0");
    EXPECT_EQ(floorOf(withCuSeqLen(CuSides::KV)), "1.6.0");
    EXPECT_EQ(floorOf(withCuSeqLen(CuSides::BOTH)), "1.6.0");
    EXPECT_EQ(floorOf(withCuSeqLen(CuSides::NONE)), "1.0.0");
    EXPECT_EQ(floorOf(stamped("1.4.0")), "1.4.0");
    EXPECT_EQ(floorOf(stamped("1.2.0", withRagged())), "1.3.0");
    EXPECT_EQ(floorOf(stamped("1.7.0", withCuSeqLen(CuSides::BOTH))), "1.7.0");
}

// Every engine applies to every graph here; the guard alone decides, and an engine it holds back
// is never asked.
TEST_F(TestApplicabilityManager, EnginesBelowAGraphsSchemaDeclineItWithoutRunning)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    using hipdnn_data_sdk::utilities::Version;
    addHandWritten(manager, BASELINE_HAND, true);
    addStaged(manager, decided(BASELINE_STAGED, true));
    manager.addEngine(std::make_unique<FakeHandWrittenEngine>(OPTED_IN_1_3, true, _journal),
                      "opted in at 1.3.0",
                      Version{std::string("1.3.0")});
    manager.addEngine(std::make_unique<FakeHandWrittenEngine>(OPTED_IN_1_4, true, _journal),
                      "opted in at 1.4.0",
                      Version{std::string("1.4.0")});
    EXPECT_EQ(manager.maxGraphSchema(BASELINE_HAND).str(), "1.2.0");
    EXPECT_EQ(manager.maxGraphSchema(OPTED_IN_1_4).str(), "1.4.0");

    struct Case
    {
        const char* name;
        SchemaFields fields;
        std::vector<int64_t> applicable;
    };
    const std::vector<int64_t> every{BASELINE_HAND, BASELINE_STAGED, OPTED_IN_1_3, OPTED_IN_1_4};
    for(const auto& c : std::vector<Case>{
            {"plain", {}, every},
            {"override shapes (1.1.0)", withOverrideShape(), every},
            {"pass-by-value (1.2.0)", withPassByValue(), every},
            {"declared alignment (1.3.0)", withAlignment(8), {OPTED_IN_1_3, OPTED_IN_1_4}},
            {"ragged (1.3.0)", withRagged(), {OPTED_IN_1_3, OPTED_IN_1_4}},
            {"ragged multiplier (1.4.0)", withRagged(4), {OPTED_IN_1_4}},
            {"stamped 1.4.0", stamped("1.4.0"), {OPTED_IN_1_4}}})
    {
        SCOPED_TRACE(c.name);
        const auto buffer = schemaGraph(c.fields);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            buffer.GetBufferPointer(), buffer.GetSize());
        _journal.clear();
        EXPECT_EQ(manager.getApplicableEngineIds(_handle, graph),
                  inIterationOrder(manager, c.applicable));
        for(const auto& [engineId, thread] : _journal.handWritten())
        {
            static_cast<void>(thread);
            EXPECT_TRUE(std::find(c.applicable.begin(), c.applicable.end(), engineId)
                        != c.applicable.end())
                << "engine " << engineId << " was asked about a graph past its schema";
        }
    }
}

TEST_F(TestApplicabilityManager, GatesUnstampedSdpaBackwardExtensionsAtVersion17)
{
    using hipdnn_data_sdk::utilities::Version;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_test_sdk::utilities::createValidSdpaBwdGraph;
    using hipdnn_test_sdk::utilities::sdpa::withRaggedTensors;

    constexpr int64_t PRIOR_ENGINE = 0x4005;
    constexpr int64_t CURRENT_ENGINE = 0x4006;
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    manager.addEngine(std::make_unique<FakeHandWrittenEngine>(PRIOR_ENGINE, true, _journal),
                      "opted in at 1.6.0",
                      Version{std::string("1.6.0")});
    manager.addEngine(std::make_unique<FakeHandWrittenEngine>(CURRENT_ENGINE, true, _journal),
                      "opted in at 1.7.0",
                      Version{std::string("1.7.0")});

    enum class Feature
    {
        NONE,
        SINK,
        DSINK,
        RNG_DUMP,
        DETERMINISM,
        PACKED_TOTALS
    };
    struct Case
    {
        const char* name;
        std::string_view floor;
        Feature feature;
    };
    constexpr std::array CASES{
        Case{"default backward", "1.0.0", Feature::NONE},
        Case{"sink only", "1.0.0", Feature::SINK},
        Case{"dSink with its required sink", "1.7.0", Feature::DSINK},
        Case{"rng dump", "1.7.0", Feature::RNG_DUMP},
        Case{"deterministic backward", "1.7.0", Feature::DETERMINISM},
        Case{"packed totals only", "1.4.0", Feature::PACKED_TOTALS},
    };
    // BSHD strides also let the packed-totals control use real ragged offsets.
    const std::vector<int64_t> dims{2, 8, 16, 64};
    const std::vector<int64_t> strides{8192, 64, 512, 1};
    for(const auto& c : CASES)
    {
        SCOPED_TRACE(c.name);
        const bool withPackedTotals = c.feature == Feature::PACKED_TOTALS;
        const auto total
            = withPackedTotals ? flatbuffers::Optional<int64_t>(32) : flatbuffers::nullopt;
        auto base
            = createValidSdpaBwdGraph(dims,
                                      strides,
                                      dims,
                                      strides,
                                      dims,
                                      strides,
                                      dims,
                                      strides,
                                      DataType::HALF,
                                      /*withScale=*/false,
                                      /*alibiMask=*/false,
                                      /*paddingMask=*/false,
                                      /*causalMask=*/false,
                                      /*overrideShapeEnabled=*/false,
                                      c.feature == Feature::SINK || c.feature == Feature::DSINK,
                                      c.feature == Feature::DSINK,
                                      c.feature == Feature::RNG_DUMP,
                                      c.feature == Feature::DETERMINISM,
                                      total,
                                      total);
        const auto buffer = withPackedTotals
                                ? withRaggedTensors(std::move(base), {"q", "k", "v", "o"})
                                : std::move(base);
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
            buffer.GetBufferPointer(), buffer.GetSize());
        ASSERT_EQ(graph.getGraph().min_required_engine_api_version(), nullptr);
        EXPECT_EQ(graphSchemaFloor(graph).str(), c.floor);

        const auto expected = c.floor == "1.7.0"
                                  ? std::vector<int64_t>{CURRENT_ENGINE}
                                  : inIterationOrder(manager, {PRIOR_ENGINE, CURRENT_ENGINE});
        _journal.clear();
        EXPECT_EQ(manager.getApplicableEngineIds(_handle, graph), expected);
        std::vector<int64_t> called;
        for(const auto& entry : _journal.handWritten())
        {
            called.push_back(entry.first);
        }
        std::sort(called.begin(), called.end());
        EXPECT_EQ(called, expected);
    }
}

// The guard's loop skips an admitted engine that throws, as the base class's loop does, and
// still reports the others.
TEST_F(TestApplicabilityManager, TheGuardsLoopSkipsAnAdmittedEngineThatThrows)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    using hipdnn_data_sdk::utilities::Version;
    addHandWritten(manager, BASELINE_HAND, true);
    const auto throwing = std::make_shared<StagedSpec>(decided(OPTED_IN_1_3, true));
    throwing->failure = Failure::IN_BEGIN;
    throwing->failureStatus = HIPDNN_PLUGIN_STATUS_BAD_PARAM;
    throwing->failureMessage = "graph stage failed";
    manager.addEngine(std::make_unique<FakeStagedEngine>(throwing, _journal),
                      "opted in at 1.3.0, throws",
                      Version{std::string("1.3.0")});
    manager.addEngine(std::make_unique<FakeHandWrittenEngine>(OPTED_IN_1_4, true, _journal),
                      "opted in at 1.4.0",
                      Version{std::string("1.4.0")});

    // Declared alignment needs 1.3.0, so the baseline engine is held back and the guard's loop
    // runs.
    const auto buffer = schemaGraph(withAlignment(8));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        buffer.GetBufferPointer(), buffer.GetSize());
    const auto outcome = capture([&] { return manager.getApplicableEngineIds(_handle, graph); });
    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {OPTED_IN_1_4}));
}

// A graph past some engines' schema still takes the staged path: the guard holds those engines
// back one by one, and the engines it admits finish on pool threads as for any other graph.
TEST_F(TestApplicabilityManager, TheGuardKeepsTheThreadedPathForTheEnginesItAdmits)
{
    if(lacksASecondCpu())
    {
        GTEST_SKIP() << "offloading needs a second CPU";
    }

    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    using hipdnn_data_sdk::utilities::Version;
    // Held back from a 1.4.0 graph: a staged engine at the baseline and a hand-written one.
    addStaged(manager, pending(BASELINE_STAGED, true, 500));
    addHandWritten(manager, BASELINE_HAND, true);
    // Admitted: three pending staged engines at 1.4.0, the largest held until a sibling has
    // finished on another thread, so the threaded finish is what this call takes.
    for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C})
    {
        const auto spec
            = std::make_shared<StagedSpec>(pending(engineId, engineId != PENDING_C, 100));
        spec->predictedVariants = engineId == PENDING_A ? 300 : 100;
        spec->awaitSibling = engineId == PENDING_A;
        manager.addEngine(std::make_unique<FakeStagedEngine>(spec, _journal),
                          "opted in at 1.4.0",
                          Version{std::string("1.4.0")});
    }

    const auto buffer = schemaGraph(withRagged(4));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        buffer.GetBufferPointer(), buffer.GetSize());
    _journal.clear();
    const ScopedEnvironmentVariableSetter offloadKnob(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME);
    hipdnn_data_sdk::utilities::setEnv(APPLICABILITY_MIN_OFFLOAD_VARIANTS_ENV_NAME, "0");
    const auto outcome = call(manager, _handle, graph);

    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
    EXPECT_EQ(outcome.ids, inIterationOrder(manager, {PENDING_A, PENDING_B}));
    EXPECT_TRUE(_journal.anyFinishOffCaller());
    for(const auto engineId : {PENDING_A, PENDING_B, PENDING_C})
    {
        EXPECT_EQ(_journal.finishCount(engineId), 1u) << engineId;
        EXPECT_EQ(_journal.plainCallCount(engineId), 0u) << engineId;
    }
    // The held-back engines were never asked.
    EXPECT_EQ(_journal.finishCount(BASELINE_STAGED), 0u);
    EXPECT_EQ(_journal.plainCallCount(BASELINE_STAGED), 0u);
    EXPECT_TRUE(_journal.handWritten().empty());
}

// ---------------------------------------------------------------------------
// Engine order rules
//
// The two engines of each ENGINE_ORDER_RULES pair serve the same graphs, and hipDNN keeps a
// provider's order between engines it has no rule for, so the provider states which comes
// first.
// ---------------------------------------------------------------------------

namespace
{

using hip_kernel_provider::kernel_ingestor_engine::ENGINE_ORDER_RULES;
using hip_kernel_provider::kernel_ingestor_engine::EngineOrderRule;

int64_t preferredId(const EngineOrderRule& rule)
{
    return hipdnn_data_sdk::utilities::engineNameToId(rule.preferred);
}

int64_t otherId(const EngineOrderRule& rule)
{
    return hipdnn_data_sdk::utilities::engineNameToId(rule.other);
}

std::string describe(const EngineOrderRule& rule)
{
    return std::string(rule.preferred) + " before " + std::string(rule.other);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

} // namespace

TEST(TestEngineOrderRules, PreferredEngineComesBeforeTheOtherInEveryArrangement)
{
    for(const auto& rule : ENGINE_ORDER_RULES)
    {
        SCOPED_TRACE(describe(rule));
        constexpr int64_t BEFORE = 0x41;
        constexpr int64_t BETWEEN = 0x42;
        constexpr int64_t AFTER = 0x43;
        std::vector<int64_t> arrangement{BEFORE, BETWEEN, AFTER, preferredId(rule), otherId(rule)};
        std::sort(arrangement.begin(), arrangement.end());
        do
        {
            auto ids = arrangement;
            applyEngineOrderRules(ids);

            EXPECT_LT(position(ids, preferredId(rule)), position(ids, otherId(rule)));
            // Nothing else moves relative to anything else.
            const auto others = [&rule](std::vector<int64_t> list) {
                list.erase(std::remove_if(list.begin(),
                                          list.end(),
                                          [&rule](int64_t id) {
                                              return id == preferredId(rule) || id == otherId(rule);
                                          }),
                           list.end());
                return list;
            };
            EXPECT_EQ(others(ids), others(arrangement));
        } while(std::next_permutation(arrangement.begin(), arrangement.end()));
    }
}

TEST(TestEngineOrderRules, LeavesAnOrderThatNeedsNoChangeAlone)
{
    for(const auto& rule : ENGINE_ORDER_RULES)
    {
        SCOPED_TRACE(describe(rule));
        for(const std::vector<int64_t>& original :
            std::vector<std::vector<int64_t>>{{},
                                              {0x41, 0x42},
                                              {0x41, otherId(rule), 0x42},
                                              {preferredId(rule), 0x41},
                                              {preferredId(rule), 0x41, otherId(rule)}})
        {
            auto ids = original;
            applyEngineOrderRules(ids);
            EXPECT_EQ(ids, original);
        }
    }
}

// Names the gfx942 engines directly, not through the table, so emptying or editing the table
// cannot pass: the gfx942 Dense engine must be listed ahead of Unified2D.
TEST(TestEngineOrderRules, Gfx942DenseComesBeforeUnified2D)
{
    namespace engines = hip_kernel_provider::kernel_ingestor_engine;
    const auto dense
        = hipdnn_data_sdk::utilities::engineNameToId(engines::GFX942_ATTENTION_DENSE_ENGINE_NAME);
    const auto unified = hipdnn_data_sdk::utilities::engineNameToId(
        engines::GFX942_ATTENTION_UNIFIED_2D_ENGINE_NAME);
    std::vector<int64_t> ids{0x41, unified, 0x42, dense};
    applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, dense), position(ids, unified));
}

// Names the RMSNorm engines directly, as above: each FlyDSL RMSNorm engine must be listed ahead
// of the hand-written HIP engine of the same direction, and neither rule moves the other
// direction's engines.
TEST(TestEngineOrderRules, FlydslRmsNormComesBeforeTheHandWrittenRmsNorm)
{
    namespace engines = hip_kernel_provider::kernel_ingestor_engine;
    const auto id
        = [](std::string_view name) { return hipdnn_data_sdk::utilities::engineNameToId(name); };
    const auto hipFwd = id(engines::RMS_NORM_FWD_ENGINE_NAME);
    const auto hipBwd = id(engines::RMS_NORM_BWD_ENGINE_NAME);
    const auto flydslFwd = id(engines::FLYDSL_RMSNORM_ENGINE_NAME);
    const auto flydslBwd = id(engines::FLYDSL_RMSNORM_BWD_ENGINE_NAME);

    std::vector<int64_t> ids{hipBwd, 0x41, hipFwd, flydslBwd, 0x42, flydslFwd};
    applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, flydslFwd), position(ids, hipFwd));
    EXPECT_LT(position(ids, flydslBwd), position(ids, hipBwd));
    EXPECT_EQ(ids, (std::vector<int64_t>{flydslBwd, hipBwd, 0x41, flydslFwd, hipFwd, 0x42}));

    // One direction's pair alone: the rule for the other direction has nothing to do.
    std::vector<int64_t> forwardOnly{hipFwd, 0x41, flydslFwd};
    applyEngineOrderRules(forwardOnly);
    EXPECT_EQ(forwardOnly, (std::vector<int64_t>{flydslFwd, hipFwd, 0x41}));
    std::vector<int64_t> backwardOnly{0x41, hipBwd, flydslBwd};
    applyEngineOrderRules(backwardOnly);
    EXPECT_EQ(backwardOnly, (std::vector<int64_t>{0x41, flydslBwd, hipBwd}));
}

TEST(TestEngineOrderRules, AppliesEveryRuleToOneList)
{
    // Every pair listed the wrong way round, a bystander between the pairs.
    std::vector<int64_t> ids;
    for(const auto& rule : ENGINE_ORDER_RULES)
    {
        ids.push_back(otherId(rule));
        ids.push_back(preferredId(rule));
    }
    ids.push_back(0x41);
    applyEngineOrderRules(ids);
    for(const auto& rule : ENGINE_ORDER_RULES)
    {
        EXPECT_LT(position(ids, preferredId(rule)), position(ids, otherId(rule))) << describe(rule);
    }
}

// Every path getApplicableEngineIds takes lists the pair in order: the base class's loop, the
// staged walk, and each of those behind the schema guard (a graph past a registered engine's
// schema), whichever order the pair was registered in.
TEST_F(TestApplicabilityManager, ListsThePreferredEngineAheadOfTheOtherOnEveryPath)
{
    using hipdnn_data_sdk::utilities::Version;
    for(const auto& rule : ENGINE_ORDER_RULES)
    {
        for(const bool preferredRegisteredFirst : {true, false})
        {
            for(const bool staged : {false, true})
            {
                for(const bool guarded : {false, true})
                {
                    SCOPED_TRACE(describe(rule)
                                 + (preferredRegisteredFirst ? ", preferred registered first"
                                                             : ", other registered first")
                                 + (staged ? ", staged path" : ", sequential path")
                                 + (guarded ? ", behind the schema guard" : ""));
                    WorkerBudget budget{8};
                    ApplicabilityPool pool{budget};
                    ApplicabilityManager manager{pool};

                    // Behind the guard the graph is 1.4.0: the engines under test opt in to
                    // it, and a baseline engine is what makes the guard hold anything back.
                    const Version schema
                        = guarded ? Version{std::string("1.4.0")} : providerBaselineGraphSchema();
                    const auto add = [&](int64_t id, bool asStaged) {
                        if(asStaged)
                        {
                            manager.addEngine(
                                std::make_unique<FakeStagedEngine>(
                                    std::make_shared<StagedSpec>(decided(id, true)), _journal),
                                "under test",
                                schema);
                        }
                        else
                        {
                            manager.addEngine(
                                std::make_unique<FakeHandWrittenEngine>(id, true, _journal),
                                "under test",
                                schema);
                        }
                    };
                    addHandWritten(manager, guarded ? BASELINE_HAND : HAND_YES, true);
                    const std::array<int64_t, 2> order
                        = preferredRegisteredFirst
                              ? std::array<int64_t, 2>{preferredId(rule), otherId(rule)}
                              : std::array<int64_t, 2>{otherId(rule), preferredId(rule)};
                    for(const auto id : order)
                    {
                        add(id, staged);
                    }
                    if(staged)
                    {
                        // The staged walk needs a second staged engine to be taken.
                        add(DECIDED_YES, true);
                    }
                    ASSERT_EQ(manager.stagedEngineCount(), staged ? 3u : 0u);

                    Outcome outcome;
                    if(guarded)
                    {
                        const auto buffer = schemaGraph(withRagged(4));
                        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
                            buffer.GetBufferPointer(), buffer.GetSize());
                        outcome = call(manager, _handle, graph);
                    }
                    else
                    {
                        outcome = run(manager, "");
                    }
                    ASSERT_FALSE(outcome.threw) << outcome.thrown.message;
                    // The guard holds the baseline hand-written engine back; nothing else.
                    ASSERT_EQ(outcome.ids.size(), (staged ? 3u : 2u) + (guarded ? 0u : 1u));
                    EXPECT_LT(position(outcome.ids, preferredId(rule)),
                              position(outcome.ids, otherId(rule)));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The per-graph plan-serialization note (ApplicabilityManager::getEngineDetails)
// ---------------------------------------------------------------------------

namespace
{

constexpr int32_t SERIALIZATION_NOTE
    = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);
constexpr int32_t OTHER_NOTE = SERIALIZATION_NOTE + 1;
constexpr int64_t SAVING_ENGINE = 0x5001;

/// A knob with a default and a constraint, as the attention engines declare.
hipdnn_flatbuffers_sdk::data_objects::KnobT tuningKnob()
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    data_objects::KnobT knob;
    knob.knob_id = "test.tile";
    knob.description = "tile rows";
    data_objects::IntValueT defaultValue;
    defaultValue.value = 64;
    knob.default_value.Set(defaultValue);
    data_objects::IntConstraintT constraint;
    constraint.min_value = 16;
    constraint.max_value = 256;
    constraint.step = 16;
    knob.constraint.Set(constraint);
    return knob;
}

/// A candidate page past its first entry, with one candidate naming a knob setting.
hipdnn_flatbuffers_sdk::data_objects::EngineCandidatePageT candidatePage()
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    data_objects::EngineCandidatePageT page;
    page.graph_id = "graph";
    page.device_id = "device";
    page.device_arch = "gfx950";
    page.problem_features = "{\"s_q\":128}";
    page.device_features = "{\"cu\":256}";
    page.total_count = 3;
    page.offset = 1;
    page.engine_name = "saving";
    auto candidate = std::make_unique<data_objects::EngineCandidateT>();
    candidate->id = "candidate-1";
    candidate->kernel_features = "{\"tile\":128}";
    auto setting = std::make_unique<data_objects::KnobSettingT>();
    setting->knob_id = "test.tile";
    data_objects::IntValueT value;
    value.value = 128;
    setting->value.Set(value);
    candidate->knob_settings.push_back(std::move(setting));
    page.candidates.push_back(std::move(candidate));
    return page;
}

/// An engine that writes the same notes for every graph, as the SDK's engines do.
class FakeDetailsEngine : public FakeEngineBase
{
public:
    FakeDetailsEngine(std::optional<std::vector<int32_t>> numericalNotes, bool withKnobsAndPage)
        : FakeEngineBase(SAVING_ENGINE)
        , _numericalNotes(std::move(numericalNotes))
        , _withKnobsAndPage(withKnobsAndPage)
    {
    }

    bool isApplicable(Handle& /*handle*/, const IGraph& /*graph*/) const override
    {
        return true;
    }

    void getDetails(Handle& handle,
                    const IGraph& /*graph*/,
                    hipdnnPluginConstData_t& details) const override
    {
        namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
        flatbuffers::FlatBufferBuilder builder;
        const std::vector<int32_t> notes{OTHER_NOTE, SERIALIZATION_NOTE};
        std::vector<flatbuffers::Offset<data_objects::Knob>> knobs;
        flatbuffers::Offset<data_objects::EngineCandidatePage> page;
        if(_withKnobsAndPage)
        {
            const auto knob = tuningKnob();
            knobs.push_back(data_objects::Knob::Pack(builder, &knob));
            const auto candidates = candidatePage();
            page = data_objects::EngineCandidatePage::Pack(builder, &candidates);
        }
        builder.Finish(data_objects::CreateEngineDetailsDirect(
            builder,
            id(),
            _withKnobsAndPage ? &knobs : nullptr,
            &notes,
            "saving",
            page,
            _numericalNotes.has_value() ? &*_numericalNotes : nullptr));
        auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
        details.ptr = buffer->data();
        details.size = buffer->size();
        handle.storeEngineDetailsDetachedBuffer(details.ptr, std::move(buffer));
    }

private:
    std::optional<std::vector<int32_t>> _numericalNotes;
    bool _withKnobsAndPage;
};

flatbuffers::FlatBufferBuilder sdpaGraph(bool withDump)
{
    namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder builder;
    data_objects::SdpaAttributesBuilder sdpa(builder);
    if(withDump)
    {
        sdpa.add_rng_dump_tensor_uid(1);
    }
    const auto attributes = sdpa.Finish();
    const std::vector<flatbuffers::Offset<data_objects::Node>> nodes{
        data_objects::CreateNodeDirect(builder,
                                       "sdpa_fwd",
                                       data_objects::DataType::FLOAT,
                                       data_objects::NodeAttributes::SdpaAttributes,
                                       attributes.Union())};
    const auto nodesVector = builder.CreateVector(nodes);
    data_objects::GraphBuilder graph(builder);
    graph.add_nodes(nodesVector);
    builder.Finish(graph.Finish());
    return builder;
}

struct DetailsRead
{
    std::vector<int32_t> behaviorNotes;
    /// Absent when the details carry no numerical_notes field.
    std::optional<std::vector<int32_t>> numericalNotes;
    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> knobs;
    std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::EngineCandidatePageT> candidatePage;
};

DetailsRead detailsFor(bool withDump,
                       std::optional<std::vector<int32_t>> numericalNotes = {},
                       bool withKnobsAndPage = false)
{
    WorkerBudget budget{1};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    manager.addEngine(
        std::make_unique<FakeDetailsEngine>(std::move(numericalNotes), withKnobsAndPage));
    const auto buffer = sdpaGraph(withDump);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        buffer.GetBufferPointer(), buffer.GetSize());
    EXPECT_EQ(graphWritesDropoutDump(graph), withDump);

    Handle handle;
    hipdnnPluginConstData_t details{nullptr, 0};
    manager.getEngineDetails(handle, graph, SAVING_ENGINE, details);
    flatbuffers::Verifier verifier(static_cast<const uint8_t*>(details.ptr), details.size);
    EXPECT_TRUE(verifier.VerifyBuffer<hipdnn_flatbuffers_sdk::data_objects::EngineDetails>());
    const auto* read
        = flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::EngineDetails>(details.ptr);
    EXPECT_EQ(read->engine_id(), SAVING_ENGINE);
    EXPECT_EQ(read->name()->str(), "saving");
    DetailsRead result;
    result.behaviorNotes.assign(read->behavior_notes()->begin(), read->behavior_notes()->end());
    if(const auto* numerical = read->numerical_notes())
    {
        result.numericalNotes.emplace(numerical->begin(), numerical->end());
    }
    if(const auto* knobs = read->knobs())
    {
        for(const auto* knob : *knobs)
        {
            const std::unique_ptr<hipdnn_flatbuffers_sdk::data_objects::KnobT> unpacked(
                knob->UnPack());
            result.knobs.push_back(*unpacked);
        }
    }
    if(const auto* page = read->candidate_page())
    {
        result.candidatePage.reset(page->UnPack());
    }
    handle.removeEngineDetailsDetachedBuffer(details.ptr);
    return result;
}

} // namespace

TEST(TestEngineDetailsNotes, AGraphWithAnRngDumpLosesOnlyThePlanSerializationNote)
{
    EXPECT_EQ(detailsFor(true).behaviorNotes, std::vector<int32_t>{OTHER_NOTE});
}

TEST(TestEngineDetailsNotes, AGraphWithoutAnRngDumpKeepsTheEnginesNotes)
{
    EXPECT_EQ(detailsFor(false).behaviorNotes,
              (std::vector<int32_t>{OTHER_NOTE, SERIALIZATION_NOTE}));
}

// An empty numerical_notes claims no numerical caveats; an absent one leaves them unknown.
TEST(TestEngineDetailsNotes, DroppingTheNoteKeepsTheNumericalNotesPresentOrAbsent)
{
    EXPECT_EQ(detailsFor(true, std::vector<int32_t>{}).numericalNotes, std::vector<int32_t>{});
    EXPECT_EQ(detailsFor(true, std::vector<int32_t>{7}).numericalNotes, std::vector<int32_t>{7});
    EXPECT_FALSE(detailsFor(true).numericalNotes.has_value());
}

// The rebuild writes every field anew, and an engine's knobs and candidate page are what a
// caller tunes and enumerates the plan with.
TEST(TestEngineDetailsNotes, DroppingTheNoteKeepsTheKnobsAndTheCandidatePage)
{
    const auto read = detailsFor(true, std::nullopt, true);
    EXPECT_EQ(read.behaviorNotes, std::vector<int32_t>{OTHER_NOTE});
    ASSERT_EQ(read.knobs.size(), 1U);
    EXPECT_TRUE(read.knobs.front() == tuningKnob());
    ASSERT_NE(read.candidatePage, nullptr);
    EXPECT_TRUE(*read.candidatePage == candidatePage());
}

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
