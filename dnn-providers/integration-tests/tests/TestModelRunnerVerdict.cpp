// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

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

TEST(TestModelRunnerVerdict, DeclineAtExecuteHasItsOwnCause)
{
    mr::CaseOutcome late = declined();
    late.declineStage = mr::CaseOutcome::DeclineStage::Execute;
    expectVerdict(mr::verdictOf(late, NONE), "PASS", "execute_declined", false);
    expectVerdict(mr::verdictOf(late, IN_LEDGER), "FAIL", "ledger_declined", true);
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
        expectVerdict(mr::verdictOf(probe, NONE), "PASS", "declined", false);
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
