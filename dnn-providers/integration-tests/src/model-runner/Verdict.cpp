// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Verdict.hpp"

#include <algorithm>

namespace hipdnn_integration_tests::model_runner
{
namespace
{

// The first line of a report, so that a record stays on one line.
std::string firstLine(const std::string& text)
{
    return text.substr(0, text.find('\n'));
}

// The non-empty lines of a report joined by " | ", at most 1000 characters, so that a record stays on
// one line.
std::string joinedLines(const std::string& text)
{
    std::string out;
    std::size_t start = 0;
    while(start <= text.size() && out.size() < 1000)
    {
        const std::size_t end = std::min(text.find('\n', start), text.size());
        const std::string line = text.substr(start, end - start);
        if(line.find_first_not_of(" \t\r") != std::string::npos)
        {
            out += (out.empty() ? "" : " | ") + line;
        }
        start = end + 1;
    }
    return out.substr(0, 1000);
}

VerdictResult failed(const char* cause, const std::string& detail)
{
    return {"FAIL", cause, firstLine(detail), "", true};
}

} // namespace

std::string declineStageName(CaseOutcome::DeclineStage stage)
{
    switch(stage)
    {
    case CaseOutcome::DeclineStage::Ranking:
        return "ranking";
    case CaseOutcome::DeclineStage::PlanBuild:
        return "plan_build";
    case CaseOutcome::DeclineStage::Execute:
        return "execute";
    default:
        return "";
    }
}

VerdictResult verdictOf(const CaseOutcome& outcome, const VerdictContext& context)
{
    if(!outcome.graphBuilt)
    {
        return failed("builder_rejected", "builder rejected: " + outcome.graphError);
    }
    if(!outcome.accepted)
    {
        if(context.inLedger)
        {
            return failed("ledger_declined",
                          "declined a case that the ledger lists: " + outcome.declineReason);
        }
        if(context.pinRequiresEngine)
        {
            return failed("pin_declined",
                          "declined a pin that names this engine: " + outcome.declineReason);
        }
        return {"PASS",
                outcome.declineStage == CaseOutcome::DeclineStage::Execute ? "execute_declined"
                                                                           : "declined",
                firstLine(outcome.declineReason),
                "",
                false};
    }
    if(outcome.probed && !outcome.engineErrored)
    {
        return {"PASS", "probe_accepted", "", "", false};
    }
    switch(outcome.oracle)
    {
    case CaseOutcome::Oracle::Unsupported:
        return failed("reference_unsupported",
                      "accepted, reference-unsupported, no skip: " + outcome.oracleMessage);
    case CaseOutcome::Oracle::OverSizeLimit:
        return {"NOT_CHECKED_SIZE", "over_size", outcome.oracleMessage, "", false};
    default:
        break;
    }
    if(outcome.harnessError)
    {
        return failed("harness_error", outcome.harnessMessage);
    }
    if(outcome.engineErrored)
    {
        return failed("engine_error", outcome.engineError);
    }
    if(outcome.oracle == CaseOutcome::Oracle::Error)
    {
        return failed("reference_error", outcome.oracleMessage);
    }
    if(!outcome.mismatches.empty())
    {
        VerdictResult result = failed("mismatch", "");
        result.detail = joinedLines(outcome.mismatches.front());
        return result;
    }
    if(!outcome.compared)
    {
        return failed("no_output", "the graph has no output to compare");
    }
    return {"PASS", "accepted", "", "", false};
}

VerdictResult skippedVerdict(const SkipHit& hit)
{
    return {"SKIPPED", "defect_skip", hit.cause + ": " + firstLine(hit.reason), hit.ticket, false};
}

} // namespace hipdnn_integration_tests::model_runner
