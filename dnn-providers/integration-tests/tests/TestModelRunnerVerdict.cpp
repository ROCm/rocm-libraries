// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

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

TEST(TestModelRunnerVerdict, OverCapacityIsNotCheckedNotFailed)
{
    const std::string message = "does not fit: host memory needs 20 bytes, 10 available";

    mr::CaseOutcome accepted = acceptedAndCompared();
    accepted.engineRan = false;
    accepted.compared = false;
    accepted.oracle = mr::CaseOutcome::Oracle::NotRun;
    accepted.capacityProblem = message;
    const mr::VerdictResult result = mr::verdictOf(accepted, NONE);
    expectVerdict(result, "NOT_CHECKED_SIZE", "over_capacity", false);
    EXPECT_EQ(result.detail, message);

    mr::CaseOutcome refused = declined();
    refused.capacityProblem = message;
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
    const auto planBuild = mr::CaseOutcome::DeclineStage::PlanBuild;
    expectVerdict(mr::verdictOf(declinedAt(planBuild), NONE), "PASS", "late_decline", false);
    expectVerdict(mr::verdictOf(declinedAt(planBuild), IN_LEDGER), "FAIL", "ledger_declined", true);
    expectVerdict(
        mr::verdictOf(declinedAt(planBuild), PIN_NAMES_ENGINE), "FAIL", "pin_declined", true);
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

TEST(TestModelRunnerVerdict, RecordWritesGapsOnlyWhenSet)
{
    mr::CaseRecord record;
    EXPECT_EQ(record.gaps, "");
    EXPECT_EQ(mr::toJsonLine(record).find("gaps"), std::string::npos);
    record.gaps = "MR-A,MR-B";
    const std::string line = mr::toJsonLine(record);
    EXPECT_NE(line.find(R"("gaps":"MR-A,MR-B")"), std::string::npos);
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

    expectVerdict(mr::verdictOf(declinedAt(mr::CaseOutcome::DeclineStage::PlanBuild), INSIDE),
                  "FAIL",
                  "late_decline",
                  true);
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
    expectVerdict(mr::verdictOf(declinedAt(mr::CaseOutcome::DeclineStage::PlanBuild), OUTSIDE),
                  "PASS",
                  "late_decline",
                  false);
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
    for(const auto stage :
        {mr::CaseOutcome::DeclineStage::Ranking, mr::CaseOutcome::DeclineStage::PlanBuild})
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

// The re-check of applicability when only the engine under test's plan is created, as the
// frontend reports it.
const std::string ENGINE_NOT_APPLICABLE
    = "Failed to finalize engine descriptor Backend error: EngineDescriptor::finalize() failed: "
      "Engine id is not applicable to this graph (no engine plugin offered it; see the log for "
      "plugin warnings)";

// A message that says "not applicable" in other words.
const std::string OTHER_NOT_APPLICABLE
    = "Failed to finalize engine descriptor Backend error: engine 42 is not applicable to this "
      "graph";

// The outcome of a mock engine that was ranked and then failed at plan build.
mr::CaseOutcome failedAtPlanBuild(hipdnn_frontend::ErrorCode code, const std::string& message)
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    mr::recordPlanBuildFailure(outcome, code, message);
    return outcome;
}

} // namespace

TEST(TestModelRunnerVerdict, NotSupportedAtPlanBuildIsALateDecline)
{
    using hipdnn_frontend::ErrorCode;
    for(const auto& [code, message] :
        {std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, PLUGIN_NOT_APPLICABLE},
         std::pair{ErrorCode::HIPDNN_BACKEND_ERROR, PLUGIN_NOT_APPLICABLE},
         std::pair{ErrorCode::HIPDNN_BACKEND_ERROR, ENGINE_NOT_APPLICABLE},
         std::pair{ErrorCode::GRAPH_NOT_SUPPORTED, std::string("no engine")}})
    {
        SCOPED_TRACE(message);
        const mr::CaseOutcome outcome = failedAtPlanBuild(code, message);
        EXPECT_EQ(outcome.declineStage, mr::CaseOutcome::DeclineStage::PlanBuild);
        EXPECT_FALSE(outcome.engineErrored);
        expectVerdict(mr::verdictOf(outcome, INSIDE), "FAIL", "late_decline", true);
        expectVerdict(mr::verdictOf(outcome, OUTSIDE), "PASS", "late_decline", false);
    }
}

TEST(TestModelRunnerVerdict, OtherPlanBuildFailuresAreEngineErrors)
{
    using hipdnn_frontend::ErrorCode;
    for(const auto& [code, message] :
        {std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, PLUGIN_INTERNAL_ERROR},
         std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                   PLUGIN_NOT_APPLICABLE + "; " + PLUGIN_INTERNAL_ERROR},
         std::pair{ErrorCode::HIPDNN_BACKEND_ERROR, OTHER_NOT_APPLICABLE},
         std::pair{ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, ENGINE_NOT_APPLICABLE},
         std::pair{ErrorCode::GRAPH_EXECUTION_FAILED, std::string("not supported")},
         std::pair{ErrorCode::OK, std::string("no workspace")}})
    {
        SCOPED_TRACE(message);
        const mr::CaseOutcome outcome = failedAtPlanBuild(code, message);
        EXPECT_EQ(outcome.declineStage, mr::CaseOutcome::DeclineStage::None);
        EXPECT_TRUE(outcome.engineErrored);
        EXPECT_EQ(outcome.engineError, "plan build: " + message);
        for(const auto& context : {NONE, INSIDE, OUTSIDE})
        {
            expectVerdict(mr::verdictOf(outcome, context), "FAIL", "engine_error", true);
        }
    }
}

TEST(TestModelRunnerVerdict, StartedThenFinishedWritesExactlyTwoLinesPerCaseInOrder)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(),
        "model_runner_started_records");
    const std::filesystem::path file = scratch.path() / "records.jsonl";

    const auto writeCase = [](std::ofstream& out,
                              std::uint64_t position,
                              const std::string& key,
                              const std::string& values) {
        mr::CaseRecord record;
        record.key = key;
        record.values = values;
        record.position = position;
        record.verdict = "PASS";
        record.cause = "accepted";
        out << mr::startedJsonLine(position, record.key, record.values) << "\n";
        out << mr::toJsonLine(record) << "\n";
    };

    {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        writeCase(out, 0, "aaaaaaaaaaaaaaaa", "x=1");
        writeCase(out, 1, "bbbbbbbbbbbbbbbb", "x=2");
        writeCase(out, 2, "cccccccccccccccc", "x=3");
    }

    std::ifstream in(file);
    std::vector<std::string> lines;
    std::string line;
    while(std::getline(in, line))
    {
        if(!line.empty())
        {
            lines.push_back(line);
        }
    }
    ASSERT_EQ(lines.size(), 6U);
    for(std::uint64_t k = 0; k < 3; ++k)
    {
        const std::string& started = lines[2 * k];
        const std::string& finished = lines[(2 * k) + 1];
        EXPECT_NE(started.find(R"("started":true)"), std::string::npos) << started;
        EXPECT_EQ(started.find("\"verdict\""), std::string::npos) << started;
        EXPECT_NE(finished.find("\"verdict\""), std::string::npos) << finished;
        const std::string positionTag = ",\"i\":" + std::to_string(k);
        EXPECT_NE(started.find(positionTag), std::string::npos) << started;
        EXPECT_NE(finished.find(positionTag), std::string::npos) << finished;
    }
}

TEST(TestModelRunnerVerdict, RecordsFileNameCarriesTheShardOnlyWhenSharded)
{
    EXPECT_EQ(mr::recordsFileName({1, 0}), "records.jsonl");
    EXPECT_EQ(mr::recordsFileName({4, 0}), "records.0of4.jsonl");
    EXPECT_EQ(mr::recordsFileName({4, 3}), "records.3of4.jsonl");
}

namespace
{

std::vector<std::string> readNonEmptyLines(const std::filesystem::path& file)
{
    std::ifstream in(file, std::ios::binary);
    std::vector<std::string> lines;
    std::string line;
    while(std::getline(in, line))
    {
        if(!line.empty())
        {
            lines.push_back(line);
        }
    }
    return lines;
}

void writeStartedAndFinished(std::ofstream& out, std::uint64_t position)
{
    mr::CaseRecord record;
    record.key = "key" + std::to_string(position);
    record.values = "x=1";
    record.position = position;
    record.verdict = "PASS";
    record.cause = "accepted";
    out << mr::startedJsonLine(position, record.key, record.values) << "\n";
    out << mr::toJsonLine(record) << "\n";
    out.flush();
}

void expectCompleteJsonLines(const std::vector<std::string>& lines)
{
    for(const std::string& line : lines)
    {
        EXPECT_EQ(line.front(), '{') << line;
        EXPECT_EQ(line.back(), '}') << line;
        EXPECT_EQ(line.find('\0'), std::string::npos) << line;
    }
}

void expectPositions(const std::vector<std::string>& lines,
                     std::uint64_t first,
                     std::uint64_t second)
{
    ASSERT_EQ(lines.size(), 4U);
    const std::string firstTag = ",\"i\":" + std::to_string(first);
    const std::string secondTag = ",\"i\":" + std::to_string(second);
    EXPECT_NE(lines[0].find(firstTag), std::string::npos) << lines[0];
    EXPECT_NE(lines[1].find(firstTag), std::string::npos) << lines[1];
    EXPECT_NE(lines[2].find(secondTag), std::string::npos) << lines[2];
    EXPECT_NE(lines[3].find(secondTag), std::string::npos) << lines[3];
}

} // namespace

TEST(TestModelRunnerVerdict, TwoShardsInOneReportDirectoryKeepTheirOwnFiles)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(),
        "model_runner_two_shards_records");
    const std::string dir = scratch.path().string();

    {
        std::ofstream shard0 = mr::openRecords(dir, {2, 0}, false);
        writeStartedAndFinished(shard0, 0);
        std::ofstream shard1 = mr::openRecords(dir, {2, 1}, false);
        writeStartedAndFinished(shard1, 1);
        writeStartedAndFinished(shard0, 2);
        writeStartedAndFinished(shard1, 3);
    }

    const std::filesystem::path file0 = scratch.path() / "records.0of2.jsonl";
    const std::filesystem::path file1 = scratch.path() / "records.1of2.jsonl";
    ASSERT_TRUE(std::filesystem::exists(file0));
    ASSERT_TRUE(std::filesystem::exists(file1));
    EXPECT_FALSE(std::filesystem::exists(scratch.path() / "records.jsonl"));

    const std::vector<std::string> lines0 = readNonEmptyLines(file0);
    const std::vector<std::string> lines1 = readNonEmptyLines(file1);
    expectCompleteJsonLines(lines0);
    expectCompleteJsonLines(lines1);
    expectPositions(lines0, 0, 2);
    expectPositions(lines1, 1, 3);
}

TEST(TestModelRunnerVerdict, UnshardedRunKeepsRecordsJsonlAndTruncatesIt)
{
    auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(),
        "model_runner_unsharded_records");
    const std::string dir = scratch.path().string();
    const std::filesystem::path file = scratch.path() / "records.jsonl";

    {
        std::ofstream first = mr::openRecords(dir, {1, 0}, false);
        writeStartedAndFinished(first, 0);
    }
    ASSERT_EQ(readNonEmptyLines(file).size(), 2U);

    {
        std::ofstream second = mr::openRecords(dir, {1, 0}, false);
    }
    ASSERT_TRUE(std::filesystem::exists(file));
    EXPECT_TRUE(readNonEmptyLines(file).empty());

    {
        std::ofstream appended = mr::openRecords(dir, {1, 0}, false);
        writeStartedAndFinished(appended, 0);
    }
    {
        std::ofstream appended = mr::openRecords(dir, {1, 0}, true);
        writeStartedAndFinished(appended, 1);
    }
    EXPECT_EQ(readNonEmptyLines(file).size(), 4U);
}
