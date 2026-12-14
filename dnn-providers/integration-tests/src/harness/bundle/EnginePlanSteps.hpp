// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <string>
#include <vector>

#include <hipdnn_frontend/Error.hpp>

#include "harness/EngineNotApplicableError.hpp"
#include "harness/PlanWorkspace.hpp"
#include "harness/VariantPack.hpp"
#include "harness/bundle/IGraphEngineRunner.hpp"
#include "harness/bundle/LoadedEngine.hpp"

namespace hipdnn_integration_tests::bundle
{

/// Creates, checks and builds the plans of `graph`.
///
/// With an engine under test, only that engine's plan is created, so build_plans()
/// has no other ranked engine to fall back to and a failure carries that engine's
/// own reason. Without one, the heuristic picks from every ranked engine.
///
/// A template over the graph so the call sequence is testable without a device.
template <typename GraphT>
EngineOpResult buildEnginePlans(GraphT& graph, const std::optional<LoadedEngine>& engineUnderTest)
{
    // Each stage returns the frontend's own Error; the first bad one is the answer
    // and carries its message out.
    const auto firstFailure
        = [](const hipdnn_frontend::Error& result) -> std::optional<EngineOpResult> {
        if(!result.is_good())
        {
            return EngineOpResult::failed(result.get_message(), result.get_code());
        }
        return std::nullopt;
    };

    try
    {
        const hipdnn_frontend::Error created
            = engineUnderTest.has_value() ? graph.create_execution_plan_ext(engineUnderTest->id, {})
                                          : graph.create_execution_plans();
        if(auto failed = firstFailure(created))
        {
            return *failed;
        }
        if(auto failed = firstFailure(graph.check_support()))
        {
            return *failed;
        }
        if(auto failed = firstFailure(graph.build_plans()))
        {
            return *failed;
        }
    }
    // A provider is free to decline later than the ranked list suggested. That is
    // an answer, not a break, so it is returned rather than allowed to escape.
    catch(const EngineNotApplicableError& e)
    {
        return EngineOpResult::declinedBy(e.what());
    }

    return EngineOpResult::succeeded();
}

/// Runs the plan buildEnginePlans() built on `variantPack`. Builds nothing.
///
/// Every answer is one the engine gave after its plan was built, so the result
/// always has plansBuilt set.
template <typename GraphT, typename HandleT>
EngineOpResult executeBuiltPlan(GraphT& graph, HandleT handle, VariantPack& variantPack)
{
    auto result = [&]() -> EngineOpResult {
        try
        {
            std::string error;
            auto workspace = allocatePlanWorkspace(graph, error);
            if(!workspace.has_value())
            {
                return EngineOpResult::failed(error);
            }

            if(const auto status = graph.execute(handle, variantPack, workspace->get());
               !status.is_good())
            {
                return EngineOpResult::failed(status.get_message(), status.get_code());
            }
        }
        catch(const EngineNotApplicableError& e)
        {
            return EngineOpResult::declinedBy(e.what());
        }

        return EngineOpResult::succeeded();
    }();

    result.plansBuilt = true;
    return result;
}

} // namespace hipdnn_integration_tests::bundle
