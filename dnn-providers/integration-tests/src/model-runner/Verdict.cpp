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

// The backend names a plugin's status in its failure message as "HIPDNN_PLUGIN_STATUS_<NAME>"; it
// passes no plugin or backend status code to the frontend.
bool isNotSupported(hipdnn_frontend::ErrorCode code, const std::string& message)
{
    if(code == hipdnn_frontend::ErrorCode::GRAPH_NOT_SUPPORTED)
    {
        return true;
    }
    const std::string prefix = "HIPDNN_PLUGIN_STATUS_";
    const std::string notApplicable = prefix + "NOT_APPLICABLE";
    bool named = false;
    for(auto at = message.find(prefix); at != std::string::npos; at = message.find(prefix, at + 1))
    {
        if(message.compare(at, notApplicable.size(), notApplicable) != 0)
        {
            return false;
        }
        named = true;
    }
    return named;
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

std::string envelopeSideName(VerdictContext::Envelope side)
{
    switch(side)
    {
    case VerdictContext::Envelope::Inside:
        return "inside";
    case VerdictContext::Envelope::Outside:
        return "outside";
    default:
        return "";
    }
}

void recordEngineFailure(CaseOutcome& out,
                         CaseOutcome::DeclineStage stage,
                         hipdnn_frontend::ErrorCode code,
                         const std::string& message)
{
    const bool planBuild = stage == CaseOutcome::DeclineStage::PlanBuild;
    if(isNotSupported(code, message))
    {
        out.accepted = false;
        out.declineStage = stage;
        out.declineReason = (planBuild ? "plan build: " : "execute: ") + message;
        return;
    }
    out.accepted = true;
    out.engineErrored = true;
    out.engineError = planBuild ? "plan build: " + message : message;
}

VerdictResult verdictOf(const CaseOutcome& outcome, const VerdictContext& context)
{
    const bool inside = context.envelope == VerdictContext::Envelope::Inside;
    const bool outside = context.envelope == VerdictContext::Envelope::Outside;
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
        const bool late = outcome.declineStage == CaseOutcome::DeclineStage::PlanBuild
                          || outcome.declineStage == CaseOutcome::DeclineStage::Execute;
        if(inside)
        {
            return late ? failed("late_decline",
                                 "declined late a case inside the envelope: "
                                     + outcome.declineReason)
                        : failed("envelope_declined",
                                 "declined a case inside the envelope: " + outcome.declineReason);
        }
        return {"PASS",
                late ? "late_decline" : "declined",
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
        VerdictResult result = failed(outside ? "unclaimed_support_mismatch" : "mismatch", "");
        result.detail = joinedLines(outcome.mismatches.front());
        return result;
    }
    if(!outcome.compared)
    {
        return failed("no_output", "the graph has no output to compare");
    }
    return {"PASS", outside ? "unclaimed_support" : "accepted", "", "", false};
}

VerdictResult skippedVerdict(const SkipHit& hit)
{
    return {"SKIPPED", "defect_skip", hit.cause + ": " + firstLine(hit.reason), hit.ticket, false};
}

} // namespace hipdnn_integration_tests::model_runner
