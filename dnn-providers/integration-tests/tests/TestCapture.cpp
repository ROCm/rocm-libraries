// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "BundleFixtureFiles.hpp"
#include "HarnessTestSupport.hpp"
#include "harness/Capture.hpp"
#include "harness/CaptureReport.hpp"
#include "harness/GraphCapture.hpp"

// NOLINTBEGIN(readability-identifier-naming)

using namespace hipdnn_integration_tests;
using namespace hipdnn_integration_tests::bundle;

// ---- resolveCapture -------------------------------------------------------

TEST(TestResolveCapture, OffHasNoSettingsAndNoError)
{
    const auto resolution = resolveCapture(CaptureRequest{});

    EXPECT_FALSE(resolution.settings.has_value());
    EXPECT_FALSE(resolution.error.has_value());
}

TEST(TestResolveCapture, EnabledAloneUsesTheDefaults)
{
    CaptureRequest request;
    request.enabled = true;
    const auto resolution = resolveCapture(request);

    EXPECT_FALSE(resolution.error.has_value());
    ASSERT_TRUE(resolution.settings.has_value());
    EXPECT_EQ(resolution.settings->replays, CaptureSettings::DEFAULT_REPLAYS);
    EXPECT_FALSE(resolution.settings->firstExecute);
}

TEST(TestResolveCapture, BenchmarkIsRefused)
{
    CaptureRequest request;
    request.benchmark = true;
    EXPECT_FALSE(resolveCapture(request).error.has_value());

    request.enabled = true;
    const auto resolution = resolveCapture(request);
    EXPECT_FALSE(resolution.settings.has_value());
    ASSERT_TRUE(resolution.error.has_value());
    EXPECT_NE(resolution.error->find("--benchmark"), std::string::npos);
}

TEST(TestResolveCapture, ModesThatDoNotExecuteAreRefused)
{
    CaptureRequest skip;
    skip.skipGraphValidation = true;
    CaptureRequest bundles;
    bundles.captureBundles = true;
    CaptureRequest write;
    write.writeSupportClaims = true;

    for(auto request : {skip, bundles, write})
    {
        EXPECT_FALSE(resolveCapture(request).error.has_value());

        request.enabled = true;
        const auto resolution = resolveCapture(request);
        EXPECT_FALSE(resolution.settings.has_value());
        ASSERT_TRUE(resolution.error.has_value());
        EXPECT_NE(resolution.error->find("do not execute the graph"), std::string::npos);
    }
}

TEST(TestResolveCapture, DisabledBundlesAreRefused)
{
    CaptureRequest request;
    request.bundlesDisabled = true;
    EXPECT_FALSE(resolveCapture(request).error.has_value());

    request.enabled = true;
    const auto resolution = resolveCapture(request);
    EXPECT_FALSE(resolution.settings.has_value());
    ASSERT_TRUE(resolution.error.has_value());
    EXPECT_NE(resolution.error->find("HIPDNN_TEST_ALLOW_BUNDLES"), std::string::npos);
}

TEST(TestResolveCapture, FirstExecuteAloneSelectsTheFirstExecuteLane)
{
    CaptureRequest request;
    request.firstExecute = true;
    const auto resolution = resolveCapture(request);

    EXPECT_FALSE(resolution.error.has_value());
    ASSERT_TRUE(resolution.settings.has_value());
    EXPECT_TRUE(resolution.settings->firstExecute);
}

TEST(TestResolveCapture, TheTwoLanesCannotBeCombined)
{
    CaptureRequest request;
    request.enabled = true;
    request.firstExecute = true;
    const auto resolution = resolveCapture(request);

    EXPECT_FALSE(resolution.settings.has_value());
    ASSERT_TRUE(resolution.error.has_value());
    EXPECT_NE(resolution.error->find("--graph-capture-first-execute"), std::string::npos)
        << *resolution.error;
}

// Every refusal that --graph-capture shares with the first-execute lane has to name
// the flag the user actually typed.
TEST(TestResolveCapture, FirstExecuteSharesTheRefusalsAndNamesItsOwnFlag)
{
    CaptureRequest benchmark;
    benchmark.benchmark = true;
    CaptureRequest skip;
    skip.skipGraphValidation = true;
    CaptureRequest bundles;
    bundles.captureBundles = true;
    CaptureRequest write;
    write.writeSupportClaims = true;
    CaptureRequest disabled;
    disabled.bundlesDisabled = true;

    for(auto request : {benchmark, skip, bundles, write, disabled})
    {
        request.firstExecute = true;
        const auto resolution = resolveCapture(request);
        EXPECT_FALSE(resolution.settings.has_value());
        ASSERT_TRUE(resolution.error.has_value());
        EXPECT_NE(resolution.error->find("--graph-capture-first-execute"), std::string::npos)
            << *resolution.error;
    }
}

TEST(TestDeclinedForMissingNote, NamesTheEngineAndTheIdTheRunnerReported)
{
    constexpr int64_t ENGINE_ID = 0x1234567890abcdefLL;
    const auto result = declinedForMissingNote(ENGINE_ID);

    EXPECT_EQ(result.status, CaptureResult::Status::DECLINED);
    EXPECT_NE(result.message.find(hipdnn_data_sdk::utilities::engineNameOrHex(ENGINE_ID)),
              std::string::npos)
        << result.message;
    EXPECT_NE(result.message.find("(id " + std::to_string(ENGINE_ID) + ")"), std::string::npos)
        << result.message;
    EXPECT_NE(result.message.find("SUPPORTS_GRAPH_CAPTURE"), std::string::npos);
}

// ---- allocationObserved ---------------------------------------------------

TEST(TestAllocationObserved, IsFalseOutsideTheFirstExecuteLaneWhateverTheReadings)
{
    CaptureSettings settings;
    settings.firstExecute = false;

    EXPECT_FALSE(allocationObserved(settings, 8192, 4096));
    EXPECT_FALSE(allocationObserved(settings, 4096, 8192));
}

TEST(TestAllocationObserved, IsTrueWhenFreeMemoryChangedInTheFirstExecuteLane)
{
    CaptureSettings settings;
    settings.firstExecute = true;

    EXPECT_TRUE(allocationObserved(settings, 8192, 4096)) << "an allocation";
    EXPECT_TRUE(allocationObserved(settings, 4096, 8192)) << "a free";
}

TEST(TestAllocationObserved, IsFalseWhenTheReadingsAreEqual)
{
    CaptureSettings settings;
    settings.firstExecute = true;

    EXPECT_FALSE(allocationObserved(settings, 4096, 4096));
}

// ---- bundle harness -------------------------------------------------------

namespace
{

struct OracleCase
{
    const char* name;
    VerificationMode mode;
    bool hasGoldenOutput;
    Verifier verifier;

    friend void PrintTo(const OracleCase& oracleCase, std::ostream* os)
    {
        *os << oracleCase.name;
    }
};

/// The replay is judged by the oracle that judged the eager run, so each way of
/// verifying a bundle needs its own coverage.
const std::array<OracleCase, 3> ORACLE_CASES{{
    {"AutoGolden", VerificationMode::AUTO, true, Verifier::GOLDEN},
    {"AutoReference", VerificationMode::AUTO, false, Verifier::GPU_REFERENCE},
    {"GoldenMode", VerificationMode::GOLDEN, true, Verifier::GOLDEN},
}};

/// What the mocked runner does inside captureReplay().
enum class Replay
{
    /// Reset, write the expected value, let the harness check it.
    MATCHES,
    /// Reset, write a value the oracle rejects.
    WRITES_WRONG_VALUE,
    /// Reset, write nothing: only the sentinel is left to check.
    WRITES_NOTHING,
    /// Like MATCHES, but the result reports a device allocation inside execute().
    ALLOCATES,
    /// Like WRITES_WRONG_VALUE, and the result also reports a device allocation inside
    /// execute().
    ALLOCATES_AND_WRONG,
    DECLINES,
    FAILS,
    THROWS,
};

class TestBundleHarnessCapture : public ::testing::TestWithParam<OracleCase>
{
protected:
    std::optional<hipdnn_test_sdk::utilities::ScopedDirectory> _scopedDir;
    testing_support::HarnessMocks _mocks;

    Replay _replay = Replay::MATCHES;
    int _captureCalls = 0;
    std::vector<int> _settingsSeen;
    bool _sawVerifiedOutput = false;
    /// Whether the output was back at the sentinel after the reset hook ran.
    bool _outputWasResetByHook = false;
    std::vector<Verifier> _verifiers;
    std::vector<hipStreamCaptureMode> _modesSeen;
    /// The session each capture ran on, and each session a plan was built for, in call
    /// order. openGraph() tags every session it hands out with a number of its own.
    std::vector<int64_t> _sessionsCaptured;
    std::vector<int64_t> _sessionsBuilt;
    int64_t _sessionsOpened = 0;
    /// When set, `_replay` applies only to captures in this mode; the others match.
    std::optional<hipStreamCaptureMode> _replayOnlyIn;

    static constexpr const char* FAILED_STEP = "hipGraphLaunch failed: hipErrorLaunchFailure";
    static constexpr const char* DECLINE_REASON
        = "engine 7 does not report the SUPPORTS_GRAPH_CAPTURE note";

    void SetUp() override
    {
        using ::testing::_;
        testing_support::ensureTestConfigInitialized();
        _scopedDir.emplace(hipdnn_test_sdk::utilities::claimScratchDirectory("bundle_capture"));
        testing_support::captureVerifiers(_mocks.reporter, _verifiers);
        CaptureTally::get().reset();

        ON_CALL(_mocks.engineRunner, openGraph(_, _))
            .WillByDefault(
                [this](const IntegrationTestBundle&, const std::optional<LoadedEngine>&) {
                    auto session = testing_support::acceptedSession();
                    session.engines.rankedIds = {++_sessionsOpened};
                    return session;
                });
        ON_CALL(_mocks.engineRunner, buildPlans(_, _))
            .WillByDefault([this](GraphSession& session, const std::optional<LoadedEngine>&) {
                _sessionsBuilt.push_back(sessionTag(session));
                return EngineOpResult::succeeded();
            });

        ON_CALL(_mocks.engineRunner, captureReplay(_, _, _, _))
            .WillByDefault([this](GraphSession& session,
                                  VariantPack& variantPack,
                                  const CaptureSettings& settings,
                                  const ReplayHooks& hooks) {
                ++_captureCalls;
                _settingsSeen.push_back(settings.replays);
                _modesSeen.push_back(settings.mode);
                _sessionsCaptured.push_back(sessionTag(session));
                _sawVerifiedOutput = variantPack.count(fixtures::K_OUTPUT_UID) == 1;
                const Replay replay = replayFor(settings.mode);
                switch(replay)
                {
                case Replay::DECLINES:
                    return CaptureResult::declined(DECLINE_REASON);
                case Replay::FAILS:
                    return CaptureResult::failed(FAILED_STEP);
                case Replay::THROWS:
                    throw std::runtime_error("hipStreamBeginCapture exploded");
                default:
                    break;
                }

                auto* output = static_cast<float*>(variantPack.at(fixtures::K_OUTPUT_UID));
                hooks.resetOutputs();
                _outputWasResetByHook = std::isnan(output[0]);
                if(replay == Replay::MATCHES || replay == Replay::ALLOCATES)
                {
                    std::fill(output, output + fixtures::K_OUTPUT_ELEMS, fixtures::K_OUTPUT_VALUE);
                }
                else if(replay == Replay::WRITES_WRONG_VALUE
                        || replay == Replay::ALLOCATES_AND_WRONG)
                {
                    std::fill(output,
                              output + fixtures::K_OUTPUT_ELEMS,
                              fixtures::K_OUTPUT_VALUE + 100.f);
                }

                auto result = CaptureResult::replayed();
                result.outputsMismatched = !hooks.checkOutputs();
                if(replay == Replay::ALLOCATES || replay == Replay::ALLOCATES_AND_WRONG)
                {
                    result.allocatedDuringCapture = true;
                    result.message = "free device memory changed by 4096 bytes";
                }
                return result;
            });

        for(auto* reference : {&_mocks.cpuReference, &_mocks.gpuReference})
        {
            ON_CALL(*reference, execute(_, _, _))
                .WillByDefault([](void*, size_t, const VariantPack& variantPack) {
                    auto* ptr = static_cast<float*>(variantPack.at(fixtures::K_OUTPUT_UID));
                    std::fill(ptr, ptr + fixtures::K_OUTPUT_ELEMS, fixtures::K_OUTPUT_VALUE);
                });
        }
    }

    void TearDown() override
    {
        CaptureTally::get().reset();
    }

    void run(float engineOutput,
             std::optional<CaptureSettings> capture,
             ::testing::TestPartResultArray* results)
    {
        testing_support::engineWrites(_mocks.engineRunner, &fixtures::writeOutput, engineOutput);

        auto policy = testing_support::hostPolicy(GetParam().mode);
        policy.graphCapture = capture;
        IntegrationBundleVerificationHarness harness(_mocks.dependencies(policy));
        harness.setBundle(
            fixtures::loadBundle(_scopedDir->path(), "capture", GetParam().hasGoldenOutput),
            "capture");

        testing_support::driveHarness(harness, results);
    }

    static CaptureSettings replays(int count)
    {
        CaptureSettings settings;
        settings.replays = count;
        return settings;
    }

    static CaptureSettings firstExecute(int count)
    {
        auto settings = replays(count);
        settings.firstExecute = true;
        return settings;
    }

    static int64_t sessionTag(const GraphSession& session)
    {
        return session.engines.rankedIds.empty() ? -1 : session.engines.rankedIds.front();
    }

    /// The state string the running test recorded under `key`, or "<absent>".
    static std::string recordedProperty(const char* key)
    {
        const auto* result = ::testing::UnitTest::GetInstance()->current_test_info()->result();
        for(int i = 0; i < result->test_property_count(); ++i)
        {
            const auto& property = result->GetTestProperty(i);
            if(std::string(property.key()) == key)
            {
                return property.value();
            }
        }
        return "<absent>";
    }

    Replay replayFor(hipStreamCaptureMode mode) const
    {
        return !_replayOnlyIn.has_value() || *_replayOnlyIn == mode ? _replay : Replay::MATCHES;
    }

    /// A first-execute run in which only the capture in `mode` does `fault`.
    void runFirstExecuteWithFault(hipStreamCaptureMode mode,
                                  Replay fault,
                                  ::testing::TestPartResultArray* results)
    {
        _replay = fault;
        _replayOnlyIn = mode;
        run(fixtures::K_OUTPUT_VALUE, firstExecute(2), results);
    }

    static constexpr const char* BUILD_FAILURE = "plan compilation exploded";

    /// A first-execute run in which the `failingBuild`th buildPlans() call fails: the
    /// first is the Global-mode plan, the second the ThreadLocal one, the third the
    /// Relaxed one.
    void runFirstExecuteWithBuildFailure(size_t failingBuild,
                                         ::testing::TestPartResultArray* results)
    {
        using ::testing::_;
        ON_CALL(_mocks.engineRunner, buildPlans(_, _))
            .WillByDefault([this, failingBuild](GraphSession& session,
                                                const std::optional<LoadedEngine>&) {
                _sessionsBuilt.push_back(sessionTag(session));
                return _sessionsBuilt.size() == failingBuild ? EngineOpResult::failed(BUILD_FAILURE)
                                                             : EngineOpResult::succeeded();
            });
        run(fixtures::K_OUTPUT_VALUE, firstExecute(2), results);
    }
};

} // namespace

TEST_P(TestBundleHarnessCapture, WithoutTheLaneNothingIsCaptured)
{
    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, std::nullopt, &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_EQ(_captureCalls, 0);
}

TEST_P(TestBundleHarnessCapture, AVerifiedPassIsCapturedOnTheVerifiedTensors)
{
    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(5), &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
    ASSERT_EQ(_captureCalls, 1);
    EXPECT_EQ(_settingsSeen, std::vector<int>{5});
    EXPECT_TRUE(_sawVerifiedOutput);
    EXPECT_TRUE(_outputWasResetByHook) << "the reset hook must put the sentinel back in place";
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, AMismatchedEagerRunIsNotCaptured)
{
    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE + 100.0f, replays(3), &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_EQ(_captureCalls, 0);
}

TEST_P(TestBundleHarnessCapture, AReplayThatWritesAWrongValueFails)
{
    _replay = Replay::WRITES_WRONG_VALUE;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_EQ(_captureCalls, 1);
    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_NE(testing_support::allMessages(results).find("graph-capture replay"), std::string::npos)
        << "the failure must say it came from the replay: "
        << testing_support::allMessages(results);
}

// The replay's value is wrong and the engine allocated: both facts must reach the report
// and the tally, which counts the capture as neither replayed nor only mismatched.
TEST_P(TestBundleHarnessCapture, AReplayThatWritesAWrongValueAndAllocatesReportsBoth)
{
    _replay = Replay::ALLOCATES_AND_WRONG;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_EQ(_captureCalls, 1);
    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_NE(
        testing_support::allMessages(results).find("free device memory changed by 4096 bytes"),
        std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(recordedProperty("graph_capture"), "mismatch,allocated");
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.mismatch, 1u);
    EXPECT_EQ(counts.allocated, 1u);
    EXPECT_EQ(counts.replayed, 0u);
    EXPECT_EQ(counts.failed, 0u);
}

// The eager run already left the right values in the buffer, so a replay that writes
// nothing only fails if the outputs were reset first.
TEST_P(TestBundleHarnessCapture, AReplayThatWritesNothingFails)
{
    _replay = Replay::WRITES_NOTHING;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_TRUE(_outputWasResetByHook);
    EXPECT_TRUE(testing_support::anyFailed(results));
}

TEST_P(TestBundleHarnessCapture, AnEngineWithoutTheNoteIsSkippedNotFailed)
{
    _replay = Replay::DECLINES;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_TRUE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find("SUPPORTS_GRAPH_CAPTURE"),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier})
        << "the verified outcome must still be recorded";
}

TEST_P(TestBundleHarnessCapture, ACaptureFailureFailsAndNamesTheStep)
{
    _replay = Replay::FAILS;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(FAILED_STEP), std::string::npos)
        << testing_support::allMessages(results);
}

// A throw from the runner must not turn the verified PASS into a harness failure,
// which would also change the support-claim verdict.
TEST_P(TestBundleHarnessCapture, AThrowingCaptureFailsButKeepsTheVerifiedOutcome)
{
    _replay = Replay::THROWS;

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, replays(3), &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_NE(testing_support::allMessages(results).find("hipStreamBeginCapture exploded"),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

// ---- first execute --------------------------------------------------------

// The first capture is the verified run itself, so the engine's eager execute() must
// never be used; the other two modes each need a plan and a session of their own.
TEST_P(TestBundleHarnessCapture, FirstExecuteCapturesAFreshPlanInEveryModeAndNeverExecutes)
{
    EXPECT_CALL(_mocks.engineRunner, execute(::testing::_, ::testing::_, ::testing::_)).Times(0);

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, firstExecute(2), &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_EQ(_modesSeen,
              (std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal,
                                                 hipStreamCaptureModeThreadLocal,
                                                 hipStreamCaptureModeRelaxed}));
    EXPECT_EQ(_sessionsBuilt, _sessionsCaptured)
        << "every capture must run on a plan built for it and not executed since";
    EXPECT_EQ(std::set<int64_t>(_sessionsCaptured.begin(), _sessionsCaptured.end()).size(), 3u);
    EXPECT_EQ(_settingsSeen, (std::vector<int>{1, 2, 2}))
        << "the Global-mode capture replays once to produce the verified outputs; the other "
           "modes replay the lane's configured count";
    EXPECT_EQ(CaptureTally::get().counts().replayed, 3u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteThreadLocalReplayThatTheOracleRejectsFails)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeThreadLocal, Replay::WRITES_WRONG_VALUE, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_EQ(_modesSeen.size(), 3u) << "a rejected replay must not stop the other modes";
    EXPECT_EQ(CaptureTally::get().counts().mismatch, 1u);
    EXPECT_EQ(CaptureTally::get().counts().replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "mismatch");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
}

TEST_P(TestBundleHarnessCapture, FirstExecuteRelaxedReplayThatTheOracleRejectsFails)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeRelaxed, Replay::WRITES_WRONG_VALUE, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_EQ(_modesSeen.size(), 3u);
    EXPECT_EQ(CaptureTally::get().counts().mismatch, 1u);
    EXPECT_EQ(CaptureTally::get().counts().replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "mismatch");
}

TEST_P(TestBundleHarnessCapture, FirstExecuteAllocationFailsAndIsNotCountedAsReplayed)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeThreadLocal, Replay::ALLOCATES, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.allocated, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "allocated");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
    EXPECT_EQ(counts.mismatch, 0u);
    EXPECT_EQ(counts.failed, 0u);
}

// The Global-mode capture is the verified run, so a fault in it is graded before any
// other mode runs.
TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalAllocationFailsAndIsStillRecorded)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeGlobal, Replay::ALLOCATES, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.allocated, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(counts.mismatch, 0u);
    EXPECT_EQ(counts.failed, 0u);
    EXPECT_EQ(_modesSeen.size(), 3u) << "the allocation does not change the verdict";
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier})
        << "the verified outcome must still be recorded";
    EXPECT_EQ(recordedProperty("graph_capture_global"), "allocated");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
}

TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalReplayThatTheOracleRejectsFailsAndStopsThere)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeGlobal, Replay::WRITES_WRONG_VALUE, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_EQ(_modesSeen, std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal})
        << "no other mode runs after a failed verdict";
    EXPECT_EQ(CaptureTally::get().counts().replayed, 1u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "<absent>");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "<absent>");
}

TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalDeclineSkipsWithoutFailing)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeGlobal, Replay::DECLINES, &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_TRUE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find("SUPPORTS_GRAPH_CAPTURE"),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen, std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal});
    EXPECT_EQ(recordedProperty("graph_capture_global"), "<absent>");
}

TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalCaptureFailureFailsAndNamesTheStep)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeGlobal, Replay::FAILS, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(FAILED_STEP), std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen, std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal});
    EXPECT_EQ(recordedProperty("graph_capture_global"), "<absent>");
}

// The Global-mode plan is the engine run itself, so its build failing is the engine
// failing: the test fails before any capture runs or is reported.
TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalBuildFailureFailsBeforeAnyCapture)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithBuildFailure(1, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    const std::string messages = testing_support::allMessages(results);
    EXPECT_NE(messages.find("Engine failed on bundle"), std::string::npos) << messages;
    EXPECT_NE(messages.find(BUILD_FAILURE), std::string::npos) << messages;
    EXPECT_EQ(_sessionsBuilt.size(), 1u);
    EXPECT_EQ(_captureCalls, 0);
    EXPECT_TRUE(_modesSeen.empty());
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.replayed, 0u);
    EXPECT_EQ(counts.failed, 0u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "<absent>");
}

// An engine that declines while building the Global-mode plan is answering "not mine":
// the test skips, and nothing is captured.
TEST_P(TestBundleHarnessCapture, FirstExecuteGlobalBuildDeclineSkipsBeforeAnyCapture)
{
    using ::testing::_;
    static constexpr const char* BUILD_DECLINE = "engine declined the fresh plan";
    ON_CALL(_mocks.engineRunner, buildPlans(_, _))
        .WillByDefault([this](GraphSession& session, const std::optional<LoadedEngine>&) {
            _sessionsBuilt.push_back(sessionTag(session));
            return EngineOpResult::declinedBy(BUILD_DECLINE);
        });

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, firstExecute(2), &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_TRUE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(BUILD_DECLINE), std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_sessionsBuilt.size(), 1u);
    EXPECT_EQ(_captureCalls, 0);
    EXPECT_TRUE(_modesSeen.empty());
    EXPECT_EQ(CaptureTally::get().counts().declined, 0u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "<absent>");
}

// A graph no engine accepts is declined from openGraph()'s answer alone: no plan is
// built and nothing is captured.
TEST_P(TestBundleHarnessCapture, FirstExecuteDeclinedGraphSkipsWithoutBuildingAPlan)
{
    using ::testing::_;
    ON_CALL(_mocks.engineRunner, openGraph(_, _))
        .WillByDefault([](const IntegrationTestBundle&, const std::optional<LoadedEngine>&) {
            return testing_support::declinedSession();
        });
    EXPECT_CALL(_mocks.engineRunner, buildPlans(_, _)).Times(0);

    ::testing::TestPartResultArray results;
    run(fixtures::K_OUTPUT_VALUE, firstExecute(2), &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_TRUE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find("No engine supports this graph"),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_captureCalls, 0);
    EXPECT_TRUE(_modesSeen.empty());
    EXPECT_EQ(recordedProperty("graph_capture_global"), "<absent>");
}

// A mode after the Global one cannot change the verdict the Global capture decided, and
// a decline there is recorded, not turned into a skip. An engine without the note
// declines every mode alike, so the remaining modes are not tried.
TEST_P(TestBundleHarnessCapture, FirstExecuteThreadLocalDeclineIsRecordedAndStopsTheLaterModes)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeThreadLocal, Replay::DECLINES, &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_EQ(_modesSeen,
              (std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal,
                                                 hipStreamCaptureModeThreadLocal}))
        << "no Relaxed capture runs after a decline";
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.replayed, 1u);
    EXPECT_EQ(counts.declined, 1u);
    EXPECT_EQ(counts.failed, 0u);
    EXPECT_EQ(counts.mismatch, 0u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "declined");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "<absent>");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteRelaxedDeclineIsRecordedWithoutFailing)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeRelaxed, Replay::DECLINES, &results);

    EXPECT_FALSE(testing_support::anyFailed(results)) << testing_support::allMessages(results);
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_EQ(_modesSeen.size(), 3u);
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(counts.declined, 1u);
    EXPECT_EQ(counts.failed, 0u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "declined");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteThreadLocalCaptureFailureFailsAndKeepsTheVerdict)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeThreadLocal, Replay::FAILS, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(
                  std::string("graph capture failed: first execute, ThreadLocal: ") + FAILED_STEP),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen.size(), 3u) << "a failed capture must not stop the other modes";
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "failed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteRelaxedCaptureFailureFailsAndKeepsTheVerdict)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeRelaxed, Replay::FAILS, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(
                  std::string("graph capture failed: first execute, Relaxed: ") + FAILED_STEP),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen.size(), 3u);
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "failed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

// A throw from the runner in a later mode must not reach TestBody()'s catch, which would
// replace the verified PASS the Global-mode capture decided with a harness failure.
TEST_P(TestBundleHarnessCapture, FirstExecuteThreadLocalThrowFailsWithoutEscapingTheVerdict)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeThreadLocal, Replay::THROWS, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(
                  "graph capture failed: first execute, ThreadLocal: "
                  "hipStreamBeginCapture exploded"),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen.size(), 3u) << "a throwing capture must not stop the other modes";
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "failed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteRelaxedThrowFailsWithoutEscapingTheVerdict)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithFault(hipStreamCaptureModeRelaxed, Replay::THROWS, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(
        testing_support::allMessages(results).find("graph capture failed: first execute, Relaxed: "
                                                   "hipStreamBeginCapture exploded"),
        std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen.size(), 3u);
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "failed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

// The fresh plan of a later mode is built after the Global verdict, and a build that
// fails there fails that mode's capture without running it.
TEST_P(TestBundleHarnessCapture, FirstExecuteThreadLocalBuildFailureFailsAndSkipsItsCapture)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithBuildFailure(2, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(
                  std::string("building a fresh plan failed: ") + BUILD_FAILURE),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen,
              (std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal,
                                                 hipStreamCaptureModeRelaxed}))
        << "no capture runs on the plan that failed to build";
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "failed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "replayed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

TEST_P(TestBundleHarnessCapture, FirstExecuteRelaxedBuildFailureFailsAndSkipsItsCapture)
{
    ::testing::TestPartResultArray results;
    runFirstExecuteWithBuildFailure(3, &results);

    EXPECT_TRUE(testing_support::anyFailed(results));
    EXPECT_FALSE(testing_support::anySkipped(results));
    EXPECT_NE(testing_support::allMessages(results).find(
                  std::string("building a fresh plan failed: ") + BUILD_FAILURE),
              std::string::npos)
        << testing_support::allMessages(results);
    EXPECT_EQ(_modesSeen,
              (std::vector<hipStreamCaptureMode>{hipStreamCaptureModeGlobal,
                                                 hipStreamCaptureModeThreadLocal}));
    const auto counts = CaptureTally::get().counts();
    EXPECT_EQ(counts.failed, 1u);
    EXPECT_EQ(counts.replayed, 2u);
    EXPECT_EQ(recordedProperty("graph_capture_global"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_thread_local"), "replayed");
    EXPECT_EQ(recordedProperty("graph_capture_relaxed"), "failed");
    EXPECT_EQ(_verifiers, std::vector<Verifier>{GetParam().verifier});
}

INSTANTIATE_TEST_SUITE_P(Oracles,
                         TestBundleHarnessCapture,
                         ::testing::ValuesIn(ORACLE_CASES),
                         [](const ::testing::TestParamInfo<OracleCase>& info) {
                             return std::string(info.param.name);
                         });

// NOLINTEND(readability-identifier-naming)
