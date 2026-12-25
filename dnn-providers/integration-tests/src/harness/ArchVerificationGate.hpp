// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <iostream>
#include <optional>
#include <ostream>
#include <string>

#include "harness/Capture.hpp"
#include "harness/CaptureReport.hpp"
#include "harness/bundle/SupportVerdict.hpp"
#include "harness/bundle/VerifierTally.hpp"

namespace hipdnn_integration_tests
{

/// Inputs to evaluateArchVerificationGate(), collected after RUN_ALL_TESTS() finishes.
struct ArchVerificationGateRequest
{
    /// Value passed to --require-verified-on-arch, or std::nullopt when the flag was omitted.
    std::optional<std::string> requireVerifiedOnArch;
    /// Current device architecture string (e.g. "gfx1250:sramecc+:xnack-").
    std::string currentArch;
    /// Per-oracle bundle verification counts for the run.
    bundle::VerifierTally::Counts verifiers;
    /// Active graph-capture settings, or std::nullopt when capture was not enabled.
    std::optional<CaptureSettings> graphCapture;
    /// Graph-capture replay/failure counts for the run.
    CaptureTally::Counts captures;
    /// Total GTest passed test count (used to detect capturable passes that skipped capture).
    int passedTests = 0;
};

/// Evaluates post-run verification requirements:
///   1. When --require-verified-on-arch names the current base GPU architecture, requires at
///      least one bundle to have been verified by a numerical oracle (golden, GPU ref, or CPU
///      ref; expected rejections and none do not count). On any other architecture, the
///      requirement is a no-op so engine-pinned lanes that skip by design still pass.
///   2. When graph capture is enabled, requires at least one verified capture replay if either
///      the arch verification gate is active on this architecture or any non-rejection test
///      passed.
///
/// Writes diagnostic messages to `err` and returns 0 when all active gates pass, or 1 on
/// failure.
inline int evaluateArchVerificationGate(const ArchVerificationGateRequest& request,
                                        std::ostream& err = std::cerr)
{
    int exitCode = 0;

    const std::string requiredBaseArch = request.requireVerifiedOnArch.has_value()
                                             ? bundle::baseArchToken(*request.requireVerifiedOnArch)
                                             : std::string{};
    const std::string currentBaseArch = bundle::baseArchToken(request.currentArch);
    const bool requireVerified = !requiredBaseArch.empty() && !currentBaseArch.empty()
                                 && currentBaseArch == requiredBaseArch;

    if(requireVerified
       && request.verifiers.golden + request.verifiers.gpuReference + request.verifiers.cpuReference
              == 0)
    {
        err << "Error: no bundle was verified by a numerical oracle.\n";
        exitCode = 1;
    }

    if(request.graphCapture.has_value())
    {
        // A pass that never reached the capture step (an enforcement-level rung,
        // or a C++ graph test) checks nothing the capture flag asked for. A run
        // whose passes were all of that kind would otherwise report success
        // having captured nothing. A run where every test skipped is left
        // alone: on another architecture an engine-pinned lane skips by design.
        //
        // An expected rejection passes for any engine that declines the graph and
        // has nothing to capture, so it does not count: an engine that serves none
        // of the selected cases would otherwise fail on the rejection cases alone.
        const size_t passedCount
            = request.passedTests > 0 ? static_cast<size_t>(request.passedTests) : size_t{0};
        const size_t capturablePasses = passedCount > request.verifiers.rejected
                                            ? passedCount - request.verifiers.rejected
                                            : size_t{0};
        if((requireVerified || capturablePasses > 0) && request.captures.replayed == 0)
        {
            err << "\nFATAL: "
                << (request.graphCapture->firstExecute ? "--graph-capture-first-execute"
                                                       : "--graph-capture");
            if(requireVerified && capturablePasses == 0)
            {
                err << " with --require-verified-on-arch required at least one "
                       "verified graph capture replay, but 0 graphs were captured "
                       "and replayed.\n";
            }
            else
            {
                err << " is active and " << capturablePasses
                    << " test(s) passed other than expected rejections, but not one "
                       "graph was captured and replayed.\n";
            }
            exitCode = 1;
        }
    }

    return exitCode;
}

} // namespace hipdnn_integration_tests
