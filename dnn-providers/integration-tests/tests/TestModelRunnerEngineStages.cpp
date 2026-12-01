// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// A case builds its plans once and executes what was built, so a failure is labelled
// with the stage that produced it.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>

#include "harness/VariantPack.hpp"
#include "harness/bundle/GraphSession.hpp"
#include "mocks/MockGraphEngineRunner.hpp"
#include "model-runner/EngineStages.hpp"

using hipdnn_frontend::ErrorCode;
using hipdnn_integration_tests::VariantPack;
using hipdnn_integration_tests::bundle::EngineOpResult;
using hipdnn_integration_tests::bundle::GraphSession;
using hipdnn_integration_tests::bundle::LoadedEngine;
using hipdnn_integration_tests::bundle::MockGraphEngineRunner;
using hipdnn_integration_tests::model_runner::buildCasePlans;
using hipdnn_integration_tests::model_runner::CaseOutcome;
using hipdnn_integration_tests::model_runner::executeCasePlans;
using ::testing::_;
using ::testing::Return;

// NOLINTBEGIN(readability-identifier-naming)

namespace
{

const std::optional<LoadedEngine> ENGINE{LoadedEngine{42, "ENGINE_UNDER_TEST"}};

EngineOpResult executeFailure()
{
    EngineOpResult result
        = EngineOpResult::failed("kernel launch failed", ErrorCode::HIPDNN_BACKEND_ERROR);
    result.plansBuilt = true;
    return result;
}

} // namespace

TEST(TestModelRunnerEngineStages, ACaseBuildsItsPlansOnceAndExecutesThem)
{
    ::testing::StrictMock<MockGraphEngineRunner> runner;
    GraphSession session;
    VariantPack pack;
    CaseOutcome out;

    EXPECT_CALL(runner, buildPlans(_, _)).WillOnce(Return(EngineOpResult::succeeded()));
    EXPECT_CALL(runner, executeBuilt(_, _)).WillOnce(Return(EngineOpResult::succeeded()));

    ASSERT_TRUE(buildCasePlans(runner, session, ENGINE, out));
    EXPECT_TRUE(executeCasePlans(runner, session, pack, out));
    EXPECT_TRUE(out.accepted);
    EXPECT_FALSE(out.engineErrored);
}

TEST(TestModelRunnerEngineStages, AnExecuteFailureIsLabelledExecute)
{
    ::testing::StrictMock<MockGraphEngineRunner> runner;
    GraphSession session;
    VariantPack pack;
    CaseOutcome out;

    EXPECT_CALL(runner, buildPlans(_, _)).WillOnce(Return(EngineOpResult::succeeded()));
    EXPECT_CALL(runner, executeBuilt(_, _)).WillOnce(Return(executeFailure()));

    ASSERT_TRUE(buildCasePlans(runner, session, ENGINE, out));
    EXPECT_FALSE(executeCasePlans(runner, session, pack, out));
    EXPECT_TRUE(out.engineErrored);
    EXPECT_EQ(out.engineError, "kernel launch failed");
}

TEST(TestModelRunnerEngineStages, APlanBuildFailureIsLabelledPlanBuildAndNothingExecutes)
{
    ::testing::StrictMock<MockGraphEngineRunner> runner;
    GraphSession session;
    CaseOutcome out;

    EXPECT_CALL(runner, buildPlans(_, _))
        .WillOnce(Return(EngineOpResult::failed("engine 42 failed to finalize",
                                                ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED)));

    EXPECT_FALSE(buildCasePlans(runner, session, ENGINE, out));
    EXPECT_TRUE(out.engineErrored);
    EXPECT_EQ(out.engineError, "plan build: engine 42 failed to finalize");
}

// NOLINTEND(readability-identifier-naming)
