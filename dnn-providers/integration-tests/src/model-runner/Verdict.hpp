// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "model-runner/CaseExecutor.hpp"
#include "model-runner/EngineConfig.hpp"

namespace hipdnn_integration_tests::model_runner
{

// verdict: PASS, FAIL, SKIPPED or NOT_CHECKED_SIZE.
// cause: the cell of the verdict table that gave the verdict:
//   accepted                PASS: the engine accepted the case and the outputs match
//   declined                PASS: the engine declined the case at ranking or plan build
//   execute_declined        PASS: the engine built a plan and declined the case at execute
//   probe_accepted          PASS: a probe run stopped after the engine accepted the case
//   mismatch                FAIL: the outputs do not match the oracle
//   builder_rejected        FAIL: the graph does not build
//   ledger_declined         FAIL: the engine declined a case that the ledger lists
//   pin_declined            FAIL: the engine declined a pin that names it
//   reference_unsupported   FAIL: the engine accepted a case that the oracle does not support
//   engine_error            FAIL: plan build or execution failed
//   reference_error         FAIL: the oracle failed
//   harness_error           FAIL: input fill or comparison failed
//   over_size               NOT_CHECKED_SIZE: too large for the CPU oracle
//   defect_skip             SKIPPED: a [[defect_skips]] entry matches
struct VerdictResult
{
    std::string verdict;
    std::string cause;
    std::string detail;
    std::string ticket;
    bool fails = false;
};

struct VerdictContext
{
    // The ledger lists the case key for this engine and GPU.
    bool inLedger = false;
    // The case is a pin that names this engine.
    bool pinRequiresEngine = false;
};

// ranking, plan_build or execute; empty for DeclineStage::None.
std::string declineStageName(CaseOutcome::DeclineStage stage);

VerdictResult verdictOf(const CaseOutcome& outcome, const VerdictContext& context);

// The verdict of a case that a [[defect_skips]] entry matches. The case does not run.
VerdictResult skippedVerdict(const SkipHit& hit);

} // namespace hipdnn_integration_tests::model_runner
