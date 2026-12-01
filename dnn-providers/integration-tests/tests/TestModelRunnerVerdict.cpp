// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <utility>

#include "model-runner/RunRecord.hpp"
#include "model-runner/Verdict.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

// The outcome of a mock engine that accepted the case, ran it, and matched the oracle.
mr::CaseOutcome acceptedAndCompared()
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    outcome.accepted = true;
    outcome.engineRan = true;
    outcome.oracle = mr::CaseOutcome::Oracle::Ran;
    outcome.compared = true;
    return outcome;
}

// The outcome of a mock engine that declined the case.
mr::CaseOutcome declined()
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    outcome.declineReason = "engine not in the ranked list";
    return outcome;
}

mr::CaseOutcome builderRejected()
{
    mr::CaseOutcome outcome;
    outcome.graphError = "from_binary: bad";
    return outcome;
}

void expectVerdict(const mr::VerdictResult& result,
                   const char* verdict,
                   const char* cause,
                   bool fails)
{
    EXPECT_EQ(result.verdict, verdict);
    EXPECT_EQ(result.cause, cause);
    EXPECT_EQ(result.fails, fails);
}

const mr::VerdictContext NONE{};
const mr::VerdictContext IN_LEDGER{true, false};
const mr::VerdictContext PIN_NAMES_ENGINE{false, true};
const mr::VerdictContext INSIDE{false, false, mr::VerdictContext::Envelope::Inside};
const mr::VerdictContext OUTSIDE{false, false, mr::VerdictContext::Envelope::Outside};

mr::CaseOutcome declinedAt(mr::CaseOutcome::DeclineStage stage)
{
    mr::CaseOutcome outcome = declined();
    outcome.declineStage = stage;
    return outcome;
}

} // namespace

TEST(TestModelRunnerVerdict, BuilderRejectionFailsWhetherOrNotTheEngineAccepts)
{
    expectVerdict(mr::verdictOf(builderRejected(), NONE), "FAIL", "builder_rejected", true);
    mr::CaseOutcome accepted = builderRejected();
    accepted.accepted = true;
    expectVerdict(mr::verdictOf(accepted, NONE), "FAIL", "builder_rejected", true);
    EXPECT_EQ(mr::verdictOf(accepted, NONE).detail, "builder rejected: from_binary: bad");
}

TEST(TestModelRunnerVerdict, OracleSupportedAcceptedComparesOutputs)
{
    expectVerdict(mr::verdictOf(acceptedAndCompared(), NONE), "PASS", "accepted", false);

    mr::CaseOutcome mismatch = acceptedAndCompared();
    mismatch.mismatches = {"\nuid=3 differs\n\nmax abs diff 0.5\n"};
    const mr::VerdictResult result = mr::verdictOf(mismatch, NONE);
    expectVerdict(result, "FAIL", "mismatch", true);
    EXPECT_EQ(result.detail, "uid=3 differs | max abs diff 0.5");
}

TEST(TestModelRunnerVerdict, DeclinePassesUnlessTheLedgerOrAPinNamesTheEngine)
{
    expectVerdict(mr::verdictOf(declined(), NONE), "PASS", "declined", false);
    expectVerdict(mr::verdictOf(declined(), IN_LEDGER), "FAIL", "ledger_declined", true);
    expectVerdict(mr::verdictOf(declined(), PIN_NAMES_ENGINE), "FAIL", "pin_declined", true);

    mr::CaseOutcome refused = declined();
    refused.validateRefused = true;
    expectVerdict(mr::verdictOf(refused, NONE), "PASS", "declined", false);
}

TEST(TestModelRunnerVerdict, ReferenceUnsupportedAcceptedFailsAndDeclinedPasses)
{
    mr::CaseOutcome accepted = acceptedAndCompared();
    accepted.engineRan = false;
    accepted.compared = false;
    accepted.oracle = mr::CaseOutcome::Oracle::Unsupported;
    const mr::VerdictResult result = mr::verdictOf(accepted, NONE);
    expectVerdict(result, "FAIL", "reference_unsupported", true);
    EXPECT_NE(result.detail.find("accepted, reference-unsupported, no skip"), std::string::npos);

    mr::CaseOutcome refused = declined();
    refused.oracle = mr::CaseOutcome::Oracle::Unsupported;
    expectVerdict(mr::verdictOf(refused, NONE), "PASS", "declined", false);
}

TEST(TestModelRunnerVerdict, CpuOracleSizeLimitIsCountedNotFailed)
{
    mr::CaseOutcome accepted = acceptedAndCompared();
    accepted.oracle = mr::CaseOutcome::Oracle::OverSizeLimit;
    expectVerdict(mr::verdictOf(accepted, NONE), "NOT_CHECKED_SIZE", "over_size", false);

    mr::CaseOutcome refused = declined();
    refused.oracle = mr::CaseOutcome::Oracle::OverSizeLimit;
    expectVerdict(mr::verdictOf(refused, NONE), "PASS", "declined", false);
}

TEST(TestModelRunnerVerdict, DefectSkipGivesSkippedWithTheTicket)
{
    const mr::SkipHit hit{"findings#F1", "engine", "wrong output\nsecond line"};
    const mr::VerdictResult result = mr::skippedVerdict(hit);
    expectVerdict(result, "SKIPPED", "defect_skip", false);
    EXPECT_EQ(result.ticket, "findings#F1");
    EXPECT_EQ(result.detail, "engine: wrong output");

    const mr::SkipHit reference{"findings#F2", "reference", "no GPU reference"};
    EXPECT_EQ(mr::skippedVerdict(reference).verdict, "SKIPPED");
}

TEST(TestModelRunnerVerdict, RunFailuresAfterAcceptanceFail)
{
    mr::CaseOutcome engine = acceptedAndCompared();
    engine.engineErrored = true;
    engine.engineError = "plan build: launch";
    expectVerdict(mr::verdictOf(engine, NONE), "FAIL", "engine_error", true);

    mr::CaseOutcome reference = acceptedAndCompared();
    reference.oracle = mr::CaseOutcome::Oracle::Error;
    expectVerdict(mr::verdictOf(reference, NONE), "FAIL", "reference_error", true);

    mr::CaseOutcome harness = acceptedAndCompared();
    harness.harnessError = true;
    expectVerdict(mr::verdictOf(harness, NONE), "FAIL", "harness_error", true);
}

TEST(TestModelRunnerVerdict, AcceptedCaseWithoutOutputFails)
{
    mr::CaseOutcome accepted = acceptedAndCompared();
    accepted.compared = false;
    expectVerdict(mr::verdictOf(accepted, NONE), "FAIL", "no_output", true);
}

TEST(TestModelRunnerVerdict, LateDeclineHasItsOwnCause)
{
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::PlanBuild, mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        expectVerdict(mr::verdictOf(declinedAt(stage), NONE), "PASS", "late_decline", false);
        expectVerdict(mr::verdictOf(declinedAt(stage), IN_LEDGER), "FAIL", "ledger_declined", true);
        expectVerdict(
            mr::verdictOf(declinedAt(stage), PIN_NAMES_ENGINE), "FAIL", "pin_declined", true);
    }
    expectVerdict(mr::verdictOf(declinedAt(mr::CaseOutcome::DeclineStage::Ranking), NONE),
                  "PASS",
                  "declined",
                  false);
}

TEST(TestModelRunnerVerdict, ProbeAcceptsPassWithoutOracle)
{
    mr::CaseOutcome probe;
    probe.graphBuilt = true;
    probe.accepted = true;
    probe.probed = true;
    expectVerdict(mr::verdictOf(probe, NONE), "PASS", "probe_accepted", false);
    expectVerdict(mr::verdictOf(probe, IN_LEDGER), "PASS", "probe_accepted", false);
    expectVerdict(mr::verdictOf(probe, PIN_NAMES_ENGINE), "PASS", "probe_accepted", false);
}

TEST(TestModelRunnerVerdict, ProbeDeclinesFollowTheDeclineRules)
{
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::Ranking, mr::CaseOutcome::DeclineStage::PlanBuild})
    {
        mr::CaseOutcome probe = declined();
        probe.declineStage = stage;
        SCOPED_TRACE(mr::declineStageName(stage));
        expectVerdict(mr::verdictOf(probe, NONE),
                      "PASS",
                      stage == mr::CaseOutcome::DeclineStage::Ranking ? "declined" : "late_decline",
                      false);
        expectVerdict(mr::verdictOf(probe, IN_LEDGER), "FAIL", "ledger_declined", true);
        expectVerdict(mr::verdictOf(probe, PIN_NAMES_ENGINE), "FAIL", "pin_declined", true);
    }
}

TEST(TestModelRunnerVerdict, ProbeEngineErrorFails)
{
    mr::CaseOutcome planError;
    planError.graphBuilt = true;
    planError.accepted = true;
    planError.engineErrored = true;
    planError.engineError = "plan build: launch";
    expectVerdict(mr::verdictOf(planError, NONE), "FAIL", "engine_error", true);

    planError.probed = true;
    expectVerdict(mr::verdictOf(planError, NONE), "FAIL", "engine_error", true);
}

TEST(TestModelRunnerVerdict, DeclineStageNames)
{
    EXPECT_EQ(mr::declineStageName(mr::CaseOutcome::DeclineStage::None), "");
    EXPECT_EQ(mr::declineStageName(mr::CaseOutcome::DeclineStage::Ranking), "ranking");
    EXPECT_EQ(mr::declineStageName(mr::CaseOutcome::DeclineStage::PlanBuild), "plan_build");
    EXPECT_EQ(mr::declineStageName(mr::CaseOutcome::DeclineStage::Execute), "execute");
}

TEST(TestModelRunnerVerdict, RecordCarriesDeclineStageAndProbe)
{
    mr::CaseRecord record;
    EXPECT_EQ(record.declineStage, "");
    EXPECT_EQ(mr::toJsonLine(record).find("decline_stage"), std::string::npos);
    EXPECT_EQ(mr::toJsonLine(record).find("probe"), std::string::npos);
    record.declineStage = "plan_build";
    record.probe = "plan";
    const std::string line = mr::toJsonLine(record);
    EXPECT_NE(line.find(R"("decline_stage":"plan_build")"), std::string::npos);
    EXPECT_NE(line.find(R"("probe":"plan")"), std::string::npos);
}

TEST(TestModelRunnerVerdict, EnvelopeTableInside)
{
    expectVerdict(mr::verdictOf(acceptedAndCompared(), INSIDE), "PASS", "accepted", false);

    mr::CaseOutcome mismatch = acceptedAndCompared();
    mismatch.mismatches = {"uid=3 differs"};
    expectVerdict(mr::verdictOf(mismatch, INSIDE), "FAIL", "mismatch", true);

    const mr::VerdictResult ranking
        = mr::verdictOf(declinedAt(mr::CaseOutcome::DeclineStage::Ranking), INSIDE);
    expectVerdict(ranking, "FAIL", "envelope_declined", true);
    EXPECT_NE(ranking.detail.find("inside the envelope"), std::string::npos);

    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::PlanBuild, mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        expectVerdict(mr::verdictOf(declinedAt(stage), INSIDE), "FAIL", "late_decline", true);
    }
}

TEST(TestModelRunnerVerdict, EnvelopeTableOutside)
{
    expectVerdict(
        mr::verdictOf(acceptedAndCompared(), OUTSIDE), "PASS", "unclaimed_support", false);

    mr::CaseOutcome mismatch = acceptedAndCompared();
    mismatch.mismatches = {"uid=3 differs"};
    expectVerdict(mr::verdictOf(mismatch, OUTSIDE), "FAIL", "unclaimed_support_mismatch", true);

    expectVerdict(mr::verdictOf(declinedAt(mr::CaseOutcome::DeclineStage::Ranking), OUTSIDE),
                  "PASS",
                  "declined",
                  false);
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::PlanBuild, mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        expectVerdict(mr::verdictOf(declinedAt(stage), OUTSIDE), "PASS", "late_decline", false);
    }
}

TEST(TestModelRunnerVerdict, EngineErrorsFailInsideAndOutside)
{
    mr::CaseOutcome engine = acceptedAndCompared();
    engine.engineErrored = true;
    engine.engineError = "execute: fault";
    for(const auto& context : {NONE, INSIDE, OUTSIDE})
    {
        expectVerdict(mr::verdictOf(engine, context), "FAIL", "engine_error", true);
    }
}

TEST(TestModelRunnerVerdict, LedgerAndPinKeepADeclineFailingOutsideTheEnvelope)
{
    for(const auto stage : {mr::CaseOutcome::DeclineStage::Ranking,
                            mr::CaseOutcome::DeclineStage::PlanBuild,
                            mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        for(const auto side :
            {mr::VerdictContext::Envelope::Inside, mr::VerdictContext::Envelope::Outside})
        {
            const mr::VerdictContext ledger{true, false, side};
            const mr::VerdictContext pin{false, true, side};
            expectVerdict(
                mr::verdictOf(declinedAt(stage), ledger), "FAIL", "ledger_declined", true);
            expectVerdict(mr::verdictOf(declinedAt(stage), pin), "FAIL", "pin_declined", true);
        }
    }
}

TEST(TestModelRunnerVerdict, ProbeAcceptsPassInsideAndOutside)
{
    mr::CaseOutcome probe;
    probe.graphBuilt = true;
    probe.accepted = true;
    probe.probed = true;
    expectVerdict(mr::verdictOf(probe, INSIDE), "PASS", "probe_accepted", false);
    expectVerdict(mr::verdictOf(probe, OUTSIDE), "PASS", "probe_accepted", false);
}

TEST(TestModelRunnerVerdict, EnvelopeSideNames)
{
    EXPECT_EQ(mr::envelopeSideName(mr::VerdictContext::Envelope::None), "");
    EXPECT_EQ(mr::envelopeSideName(mr::VerdictContext::Envelope::Inside), "inside");
    EXPECT_EQ(mr::envelopeSideName(mr::VerdictContext::Envelope::Outside), "outside");
}

TEST(TestModelRunnerVerdict, RecordCarriesTheEnvelopeSide)
{
    mr::CaseRecord record;
    EXPECT_EQ(mr::toJsonLine(record).find("envelope"), std::string::npos);
    record.envelope = "outside";
    EXPECT_NE(mr::toJsonLine(record).find(R"("envelope":"outside")"), std::string::npos);
}

TEST(TestModelRunnerVerdict, SummaryCountsEnvelopeSidesLateDeclinesAndUnclaimedSupport)
{
    mr::RunSummary summary;
    summary.add("PASS", "accepted", "inside");
    summary.add("FAIL", "late_decline", "inside");
    summary.add("PASS", "late_decline", "outside");
    summary.add("PASS", "unclaimed_support", "outside");
    summary.add("FAIL", "unclaimed_support_mismatch", "outside");
    summary.add("PASS", "declined", "");
    std::ostringstream out;
    summary.print(out);
    const std::string text = out.str();
    EXPECT_NE(text.find("MR-SUMMARY envelope_inside=2 envelope_outside=3\n"), std::string::npos);
    EXPECT_NE(text.find("MR-SUMMARY late_decline=2\n"), std::string::npos);
    EXPECT_NE(text.find("MR-SUMMARY unclaimed_support=2\n"), std::string::npos);
    EXPECT_NE(text.find("MR-SUMMARY total=6\n"), std::string::npos);
}

namespace
{

const std::string PLUGIN_NOT_APPLICABLE
    = "Failed to finalize any execution plan (policy=HEURISTICS_CHOICE): engine 42: "
      "Backend error: Failed to create execution context. Status: "
      "HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE(5), Error: exceeds the workspace limit";
const std::string PLUGIN_INTERNAL_ERROR
    = "Failed to finalize any execution plan (policy=HEURISTICS_CHOICE): engine 42: "
      "Backend error: Failed to create execution context. Status: "
      "HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR(3), Error: kpack_open failed";

// The outcome of a mock engine that was ranked and then failed at `stage`.
mr::CaseOutcome failedAt(mr::CaseOutcome::DeclineStage stage,
                         hipdnn_frontend::ErrorCode code,
                         const std::string& message)
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    mr::recordEngineFailure(outcome, stage, code, message);
    return outcome;
}

} // namespace

TEST(TestModelRunnerVerdict, NotSupportedPlanBuildOrExecuteIsALateDecline)
{
    using hipdnn_frontend::ErrorCode;
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::PlanBuild, mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        for(const auto& [code, message] :
            {std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, PLUGIN_NOT_APPLICABLE},
             std::pair{ErrorCode::HIPDNN_BACKEND_ERROR, PLUGIN_NOT_APPLICABLE},
             std::pair{ErrorCode::GRAPH_NOT_SUPPORTED, std::string("no engine")}})
        {
            SCOPED_TRACE(message);
            const mr::CaseOutcome outcome = failedAt(stage, code, message);
            EXPECT_EQ(outcome.declineStage, stage);
            EXPECT_FALSE(outcome.engineErrored);
            expectVerdict(mr::verdictOf(outcome, INSIDE), "FAIL", "late_decline", true);
            expectVerdict(mr::verdictOf(outcome, OUTSIDE), "PASS", "late_decline", false);
        }
    }
}

TEST(TestModelRunnerVerdict, OtherPlanBuildOrExecuteFailuresAreEngineErrors)
{
    using hipdnn_frontend::ErrorCode;
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::PlanBuild, mr::CaseOutcome::DeclineStage::Execute})
    {
        SCOPED_TRACE(mr::declineStageName(stage));
        for(const auto& [code, message] :
            {std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, PLUGIN_INTERNAL_ERROR},
             std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                       PLUGIN_NOT_APPLICABLE + "; " + PLUGIN_INTERNAL_ERROR},
             std::pair{ErrorCode::GRAPH_EXECUTION_FAILED, std::string("not supported")},
             std::pair{ErrorCode::OK, std::string("no workspace")}})
        {
            SCOPED_TRACE(message);
            const mr::CaseOutcome outcome = failedAt(stage, code, message);
            EXPECT_EQ(outcome.declineStage, mr::CaseOutcome::DeclineStage::None);
            EXPECT_TRUE(outcome.engineErrored);
            for(const auto& context : {NONE, INSIDE, OUTSIDE})
            {
                expectVerdict(mr::verdictOf(outcome, context), "FAIL", "engine_error", true);
            }
        }
    }
}
