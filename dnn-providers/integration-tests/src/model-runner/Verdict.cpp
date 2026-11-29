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

} // namespace

VerdictResult verdictOf(const CaseOutcome& outcome)
{
    if(!outcome.graphBuilt)
    {
        return {"BUILDER_REJECTED", firstLine(outcome.graphError), true};
    }
    if(!outcome.accepted)
    {
        return {"DECLINED", firstLine(outcome.declineReason), false};
    }
    switch(outcome.oracle)
    {
    case CaseOutcome::Oracle::Unsupported:
        return {"REF_UNSUPPORTED", firstLine(outcome.oracleMessage), true};
    case CaseOutcome::Oracle::OverSizeLimit:
        return {"NOT_CHECKED_SIZE", outcome.oracleMessage, false};
    default:
        break;
    }
    if(outcome.harnessError)
    {
        return {"HARNESS_ERROR", firstLine(outcome.harnessMessage), true};
    }
    if(outcome.engineErrored)
    {
        return {"ENGINE_ERROR", firstLine(outcome.engineError), true};
    }
    if(outcome.oracle == CaseOutcome::Oracle::Error)
    {
        return {"REF_ERROR", firstLine(outcome.oracleMessage), true};
    }
    if(!outcome.mismatches.empty())
    {
        return {"FAIL", firstLine(outcome.mismatches.front()), true};
    }
    return {"PASS", "", false};
}

} // namespace hipdnn_integration_tests::model_runner
