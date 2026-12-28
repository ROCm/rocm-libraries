// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>
#include <utility>

#include <miopen/conv/solvers.hpp>
#include <miopen/errors.hpp>

namespace miopen {
namespace unit_tests {

/// Runs a V4R1 solver with one given config. The search samples configs at random and keeps the
/// fastest, so a test that relies on it may or may not run the config it is meant to cover.
template <class Solver>
class ConvHipImplicitGemmV4R1FixedConfig final
    : public miopen::solver::conv::ConvTunableSolver<
          miopen::solver::conv::PerformanceImplicitGemmV4R1>
{
    using Config  = miopen::solver::conv::PerformanceImplicitGemmV4R1;
    using Problem = miopen::conv::ProblemDescription;

public:
    /// \param config_ the config in the form used by the perf db, e.g. "8,64,16,..."
    explicit ConvHipImplicitGemmV4R1FixedConfig(std::string config_) : config(std::move(config_)) {}

    const std::string& SolverDbId() const override { return solver.SolverDbId(); }

    bool IsApplicable(const ExecutionContext& ctx, const Problem& problem) const override
    {
        return solver.IsApplicable(ctx, problem);
    }

    Config GetDefaultPerformanceConfig(const ExecutionContext& ctx,
                                       const Problem& problem) const override
    {
        auto c = solver.GetDefaultPerformanceConfig(ctx, problem);
        if(!c.Deserialize(config) || !solver.IsValidPerformanceConfig(ctx, problem, c))
            MIOPEN_THROW("The config under test is not one the search could pick: " + config);
        return c;
    }

    bool IsValidPerformanceConfig(const ExecutionContext& ctx,
                                  const Problem& problem,
                                  const Config& c) const override
    {
        return solver.IsValidPerformanceConfig(ctx, problem, c);
    }

    Config Search(const ExecutionContext& ctx,
                  const Problem& problem,
                  const AnyInvokeParams&) const override
    {
        return GetDefaultPerformanceConfig(ctx, problem);
    }

    miopen::solver::ConvSolution
    GetSolution(const ExecutionContext& ctx, const Problem& problem, const Config& c) const override
    {
        return solver.GetSolution(ctx, problem, c);
    }

private:
    Solver solver{};
    std::string config;
};

} // namespace unit_tests
} // namespace miopen
