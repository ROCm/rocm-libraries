// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The plan steps the production runner drives on a hipdnn_frontend Graph, run on a
// fake graph that falls back the way build_plans() does: when the active plan fails
// to build, the next created plan is tried.

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>

#include "harness/VariantPack.hpp"
#include "harness/bundle/EnginePlanSteps.hpp"

using hipdnn_frontend::Error;
using hipdnn_frontend::ErrorCode;
using hipdnn_integration_tests::VariantPack;
using hipdnn_integration_tests::bundle::buildEnginePlans;
using hipdnn_integration_tests::bundle::EngineOpResult;
using hipdnn_integration_tests::bundle::executeBuiltPlan;
using hipdnn_integration_tests::bundle::LoadedEngine;

// NOLINTBEGIN(readability-identifier-naming)

namespace
{

constexpr int64_t UNDER_TEST_ID = 42;
constexpr int64_t OTHER_ID = 7;

const std::optional<LoadedEngine> ENGINE{LoadedEngine{UNDER_TEST_ID, "ENGINE_UNDER_TEST"}};
const std::optional<LoadedEngine> UNPINNED{};

struct FakeGraph
{
    // The heuristic ranks the other engine first, so a fallback lands on it.
    std::vector<int64_t> ranked{OTHER_ID, UNDER_TEST_ID};
    std::set<int64_t> failingEngines;
    Error executeStatus{ErrorCode::OK, ""};

    std::vector<int64_t> plans;
    std::optional<int64_t> builtEngine;
    int heuristicCreates = 0;
    int singleCreates = 0;
    int builds = 0;
    int executes = 0;

    Error create_execution_plans()
    {
        ++heuristicCreates;
        plans = ranked;
        builtEngine.reset();
        return {ErrorCode::OK, ""};
    }

    Error create_execution_plan_ext(int64_t engineId,
                                    const std::vector<hipdnn_frontend::KnobSetting>& settings)
    {
        ++singleCreates;
        EXPECT_TRUE(settings.empty());
        plans = {engineId};
        builtEngine.reset();
        return {ErrorCode::OK, ""};
    }

    Error check_support() const
    {
        return plans.empty() ? Error{ErrorCode::HIPDNN_BACKEND_ERROR, "no plan"}
                             : Error{ErrorCode::OK, ""};
    }

    Error build_plans()
    {
        ++builds;
        std::string failures;
        for(const int64_t id : plans)
        {
            if(failingEngines.count(id) != 0)
            {
                failures += "engine " + std::to_string(id) + " failed to finalize; ";
                continue;
            }
            builtEngine = id;
            return {ErrorCode::OK, ""};
        }
        return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED, failures};
    }

    Error get_workspace_size(int64_t& size) const
    {
        size = 0;
        return {ErrorCode::OK, ""};
    }

    Error execute(int /*handle*/, VariantPack& /*variantPack*/, void* /*workspace*/)
    {
        ++executes;
        return executeStatus;
    }
};

} // namespace

TEST(TestEnginePlanSteps, PinnedBuildCreatesOnlyTheEngineUnderTestsPlan)
{
    FakeGraph graph;

    const EngineOpResult result = buildEnginePlans(graph, ENGINE);

    ASSERT_TRUE(result.ok) << result.message;
    EXPECT_EQ(graph.heuristicCreates, 0);
    EXPECT_EQ(graph.singleCreates, 1);
    EXPECT_EQ(graph.plans, std::vector<int64_t>{UNDER_TEST_ID});
    EXPECT_EQ(graph.builtEngine, UNDER_TEST_ID);
}

TEST(TestEnginePlanSteps, PinnedEngineFailureIsItsOwnErrorNotAFallback)
{
    FakeGraph graph;
    graph.failingEngines = {UNDER_TEST_ID};

    const EngineOpResult result = buildEnginePlans(graph, ENGINE);

    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.declined);
    EXPECT_FALSE(result.plansBuilt);
    EXPECT_EQ(result.code, ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED);
    EXPECT_NE(result.message.find("engine " + std::to_string(UNDER_TEST_ID)), std::string::npos)
        << result.message;
    EXPECT_FALSE(graph.builtEngine.has_value()) << "built engine " << *graph.builtEngine;
}

TEST(TestEnginePlanSteps, UnpinnedBuildUsesEveryRankedEngine)
{
    FakeGraph graph;

    const EngineOpResult result = buildEnginePlans(graph, UNPINNED);

    ASSERT_TRUE(result.ok) << result.message;
    EXPECT_EQ(graph.heuristicCreates, 1);
    EXPECT_EQ(graph.singleCreates, 0);
    EXPECT_EQ(graph.plans, graph.ranked);
}

TEST(TestEnginePlanSteps, ExecutingTheBuiltPlanDoesNotBuildAgain)
{
    FakeGraph graph;
    VariantPack pack;
    ASSERT_TRUE(buildEnginePlans(graph, ENGINE).ok);

    const EngineOpResult result = executeBuiltPlan(graph, 0, pack);

    EXPECT_TRUE(result.ok) << result.message;
    EXPECT_TRUE(result.plansBuilt);
    EXPECT_EQ(graph.executes, 1);
    EXPECT_EQ(graph.singleCreates + graph.heuristicCreates, 1);
    EXPECT_EQ(graph.builds, 1);
}

TEST(TestEnginePlanSteps, ExecuteFailureIsReportedAsAnExecuteFailure)
{
    FakeGraph graph;
    graph.executeStatus = Error{ErrorCode::HIPDNN_BACKEND_ERROR, "kernel launch failed"};
    VariantPack pack;
    ASSERT_TRUE(buildEnginePlans(graph, ENGINE).ok);

    const EngineOpResult result = executeBuiltPlan(graph, 0, pack);

    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.declined);
    EXPECT_TRUE(result.plansBuilt);
    EXPECT_EQ(result.code, ErrorCode::HIPDNN_BACKEND_ERROR);
    EXPECT_EQ(result.message, "kernel launch failed");
    EXPECT_EQ(graph.builds, 1);
}

// NOLINTEND(readability-identifier-naming)
