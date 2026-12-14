// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include <hipdnn_frontend/Error.hpp>

#include "model-runner/CaseExecutor.hpp"
#include "model-runner/EngineConfig.hpp"

namespace hipdnn_integration_tests::model_runner
{

// verdict: PASS, FAIL, SKIPPED or NOT_CHECKED_SIZE.
// cause: the cell of the verdict table that gave the verdict:
//   accepted                    PASS: the engine accepted the case and the outputs match
//   unclaimed_support           PASS: as accepted, for a case outside the envelope
//   declined                    PASS: the engine declined the case at ranking
//   late_decline                PASS: the engine ranked the case, then declined it at plan build.
//                               FAIL for a case inside the envelope
//   probe_accepted              PASS: a probe run stopped after the engine accepted the case
//   gap_accepted                FAIL: a probe run found the engine accepting a case of a declared
//                               model-reference gap
//   mismatch                    FAIL: the outputs do not match the oracle
//   unclaimed_support_mismatch  FAIL: as mismatch, for a case outside the envelope
//   envelope_declined           FAIL: the engine declined a case inside the envelope at ranking
//   builder_rejected            FAIL: the graph does not build
//   ledger_declined             FAIL: the engine declined a case that the ledger lists
//   pin_declined                FAIL: the engine declined a pin that names it
//   reference_unsupported       FAIL: the engine accepted a case that the oracle does not support
//   engine_error                FAIL: plan build or execution failed
//   reference_error             FAIL: the oracle failed
//   harness_error               FAIL: input fill or comparison failed
//   over_size                   NOT_CHECKED_SIZE: too large for the CPU oracle
//   over_capacity               NOT_CHECKED_SIZE: the case does not fit the memory of the machine
//   defect_skip                 SKIPPED: a [[defect_skips]] entry matches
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
    // Where the case lies against the engine's envelope for this GPU. None when the engine has no
    // envelope for this GPU.
    enum class Envelope
    {
        None,
        Inside,
        Outside
    };
    Envelope envelope = Envelope::None;
    // The case breaks a declared model-reference gap.
    bool gapCase = false;
    // The engine under test is the GPU reference.
    bool gpuReferenceEngine = false;
};

// inside or outside; empty for VerdictContext::Envelope::None.
std::string envelopeSideName(VerdictContext::Envelope side);

// ranking or plan_build; empty for DeclineStage::None.
std::string declineStageName(CaseOutcome::DeclineStage stage);

// Records a plan build that did not succeed. An explicit not-supported status declines the case
// at plan build: the frontend code GRAPH_NOT_SUPPORTED, or a message whose only named plugin
// status is HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE. The backend's HIPDNN_BACKEND_ERROR "Engine id is
// not applicable to this graph" from EngineDescriptor::finalize() declines it at plan build too.
// Any other failure is an engine error.
void recordPlanBuildFailure(CaseOutcome& out,
                            hipdnn_frontend::ErrorCode code,
                            const std::string& message);

VerdictResult verdictOf(const CaseOutcome& outcome, const VerdictContext& context);

// The verdict of a case that a [[defect_skips]] entry matches. The case does not run.
VerdictResult skippedVerdict(const SkipHit& hit);

} // namespace hipdnn_integration_tests::model_runner
