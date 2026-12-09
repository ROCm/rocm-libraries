// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>

namespace rocblaslt
{
    /**
     * Whether a solution can run on the device: its own hardware predicate
     * holds, or an ExternalUID stub of a file selected for the device names
     * it, as for a target tuned for another compute-unit count. The answer
     * does not depend on which queries the process has made.
     *
     * @param library  The library the solution is from.
     * @param solution The solution.
     * @param problem  The problem to run.
     * @param hardware The device's hardware.
     * @return True when the solution can run on `hardware`.
     * @throws What the predicate or loading a shard throws.
     */
    inline bool runsOnHardware(
        TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm> const& library,
        TensileLite::ContractionSolution const&                                        solution,
        TensileLite::ContractionProblemGemm const&                                     problem,
        TensileLite::Hardware const&                                                   hardware)
    {
        return (*solution.hardwarePredicate)(hardware)
               || library.externalTargetApplies(problem, hardware, solution.index);
    }
}
