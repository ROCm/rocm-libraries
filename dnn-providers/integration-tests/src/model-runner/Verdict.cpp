// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Verdict.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

// The first line of a report, so that a record stays on one line.
std::string firstLine(const std::string& text)
{
    return text.substr(0, text.find('\n'));
}

VerdictResult failed(const char* cause, const std::string& detail)
{
    return {"FAIL", cause, firstLine(detail), "", true};
}

} // namespace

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
                outcome.declinedAtExecute ? "execute_declined" : "declined",
                firstLine(outcome.declineReason),
                "",
                false};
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
        return failed("mismatch", outcome.mismatches.front());
    }
    if(!outcome.compared)
    {
        return {"NOT_CHECKED_SIZE", "no_output", "the graph has no output to compare", "", false};
    }
    return {"PASS", "accepted", "", "", false};
}

VerdictResult skippedVerdict(const SkipHit& hit)
{
    return {"SKIPPED", "defect_skip", hit.cause + ": " + firstLine(hit.reason), hit.ticket, false};
}

} // namespace hipdnn_integration_tests::model_runner
