// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <Tensile/ContractionSolution.hpp>

namespace TensileLite
{
    // The settings solve() would hand a launch of this solution: the problem's GSU,
    // or the automatic one when it gives none.
    inline GSUSettings resolvedGSU(ContractionSolution const&          solution,
                                   ContractionSolution::Problem const& problem,
                                   Hardware const&                     hardware,
                                   size_t                              globalAccumulation = 0)
    {
        auto const autoGsu = solution.calculateAutoGSU(problem, &hardware);
        auto const gsu     = problem.getParams().gsu() > 0 ? problem.getParams().gsu() : autoGsu;
        return {globalAccumulation, GSUSettings::Split{.autoGsu = autoGsu, .gsu = gsu}};
    }
}
