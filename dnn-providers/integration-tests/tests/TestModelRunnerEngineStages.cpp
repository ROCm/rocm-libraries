// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// A case builds its plans once and executes what was built, so a failure is labelled
// with the stage that produced it.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "harness/VariantPack.hpp"
#include "harness/bundle/GraphSession.hpp"
#include "mocks/MockGraphEngineRunner.hpp"
#include "model-runner/EngineStages.hpp"
#include "model-runner/Verdict.hpp"

using hipdnn_frontend::ErrorCode;
using hipdnn_integration_tests::VariantPack;
using hipdnn_integration_tests::bundle::EngineOpResult;
using hipdnn_integration_tests::bundle::GraphSession;
using hipdnn_integration_tests::bundle::LoadedEngine;
using hipdnn_integration_tests::bundle::MockGraphEngineRunner;
using hipdnn_integration_tests::model_runner::buildCasePlans;
using hipdnn_integration_tests::model_runner::CaseOutcome;
using hipdnn_integration_tests::model_runner::executeCasePlans;
using hipdnn_integration_tests::model_runner::VerdictContext;
using hipdnn_integration_tests::model_runner::verdictOf;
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

const std::string PLAN_BUILD_NOT_APPLICABLE = "Failed to create execution context. Status: "
                                              "HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE(5), Error: no";
const std::string EXECUTE_NOT_APPLICABLE
    = "Failed to execute graph. Status: HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE(5), Error: no";

const VerdictContext INSIDE{false, false, VerdictContext::Envelope::Inside};
const VerdictContext OUTSIDE{false, false, VerdictContext::Envelope::Outside};

void expectCause(const CaseOutcome& out,
                 const char* insideVerdict,
                 const char* outsideVerdict,
                 const char* cause)
{
    EXPECT_EQ(verdictOf(out, INSIDE).verdict, insideVerdict);
    EXPECT_EQ(verdictOf(out, INSIDE).cause, cause);
    EXPECT_EQ(verdictOf(out, OUTSIDE).verdict, outsideVerdict);
    EXPECT_EQ(verdictOf(out, OUTSIDE).cause, cause);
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

TEST(TestModelRunnerEngineStages, NotSupportedAtPlanBuildIsALateDecline)
{
    for(const auto& result :
        {EngineOpResult::failed(PLAN_BUILD_NOT_APPLICABLE, ErrorCode::HIPDNN_BACKEND_ERROR),
         EngineOpResult::failed("no engine", ErrorCode::GRAPH_NOT_SUPPORTED)})
    {
        SCOPED_TRACE(result.message);
        ::testing::StrictMock<MockGraphEngineRunner> runner;
        GraphSession session;
        CaseOutcome out;
        out.graphBuilt = true;

        EXPECT_CALL(runner, buildPlans(_, _)).WillOnce(Return(result));

        EXPECT_FALSE(buildCasePlans(runner, session, ENGINE, out));
        EXPECT_FALSE(out.engineErrored);
        expectCause(out, "FAIL", "PASS", "late_decline");
    }
}

TEST(TestModelRunnerEngineStages, AnyOtherPlanBuildAnswerIsAnEngineError)
{
    for(const auto& result : {EngineOpResult::declinedBy("not mine"),
                              EngineOpResult::failed("Engine id is not applicable to this graph",
                                                     ErrorCode::HIPDNN_BACKEND_ERROR)})
    {
        SCOPED_TRACE(result.message);
        ::testing::StrictMock<MockGraphEngineRunner> runner;
        GraphSession session;
        CaseOutcome out;
        out.graphBuilt = true;

        EXPECT_CALL(runner, buildPlans(_, _)).WillOnce(Return(result));

        EXPECT_FALSE(buildCasePlans(runner, session, ENGINE, out));
        EXPECT_TRUE(out.engineErrored);
        EXPECT_EQ(out.declineStage, CaseOutcome::DeclineStage::None);
        expectCause(out, "FAIL", "FAIL", "engine_error");
    }
}

TEST(TestModelRunnerEngineStages, AnyExecuteFailureIsAnEngineError)
{
    EngineOpResult declined = EngineOpResult::declinedBy("not mine");
    declined.plansBuilt = true;
    EngineOpResult notApplicable
        = EngineOpResult::failed(EXECUTE_NOT_APPLICABLE, ErrorCode::HIPDNN_BACKEND_ERROR);
    notApplicable.plansBuilt = true;
    EngineOpResult notSupported
        = EngineOpResult::failed("no engine", ErrorCode::GRAPH_NOT_SUPPORTED);
    notSupported.plansBuilt = true;

    for(const auto& result : {declined, notApplicable, notSupported, executeFailure()})
    {
        SCOPED_TRACE(result.message);
        ::testing::StrictMock<MockGraphEngineRunner> runner;
        GraphSession session;
        VariantPack pack;
        CaseOutcome out;
        out.graphBuilt = true;

        EXPECT_CALL(runner, buildPlans(_, _)).WillOnce(Return(EngineOpResult::succeeded()));
        EXPECT_CALL(runner, executeBuilt(_, _)).WillOnce(Return(result));

        ASSERT_TRUE(buildCasePlans(runner, session, ENGINE, out));
        EXPECT_FALSE(executeCasePlans(runner, session, pack, out));
        EXPECT_TRUE(out.accepted);
        EXPECT_TRUE(out.engineErrored);
        EXPECT_EQ(out.engineError, result.message);
        EXPECT_EQ(out.declineStage, CaseOutcome::DeclineStage::None);
        expectCause(out, "FAIL", "FAIL", "engine_error");
    }
}

TEST(TestModelRunnerEngineStages, AcceptedGapCaseFailsAndDeclinedPasses)
{
    VerdictContext inside = INSIDE;
    inside.gapCase = true;
    VerdictContext outside = OUTSIDE;
    outside.gapCase = true;

    CaseOutcome accepted;
    accepted.graphBuilt = true;
    accepted.accepted = true;
    accepted.probed = true;
    for(const VerdictContext& context : {inside, outside})
    {
        const auto result = verdictOf(accepted, context);
        EXPECT_EQ(result.verdict, "FAIL");
        EXPECT_EQ(result.cause, "gap_accepted");
        EXPECT_TRUE(result.fails);
        EXPECT_THAT(result.detail, ::testing::HasSubstr("engine accepts a case of a declared"));
    }
    VerdictContext gpuReference = outside;
    gpuReference.gpuReferenceEngine = true;
    EXPECT_THAT(verdictOf(accepted, gpuReference).detail,
                ::testing::HasSubstr("the gap has narrowed"));
    EXPECT_EQ(verdictOf(accepted, INSIDE).cause, "probe_accepted");

    CaseOutcome declined;
    declined.graphBuilt = true;
    declined.declineStage = CaseOutcome::DeclineStage::Ranking;
    declined.declineReason = "not applicable";
    EXPECT_EQ(verdictOf(declined, outside).verdict, "PASS");
    EXPECT_EQ(verdictOf(declined, outside).cause, "declined");
    EXPECT_FALSE(verdictOf(declined, outside).fails);
    EXPECT_EQ(verdictOf(declined, inside).verdict, "FAIL");
    EXPECT_EQ(verdictOf(declined, inside).cause, "envelope_declined");
}

// NOLINTEND(readability-identifier-naming)
