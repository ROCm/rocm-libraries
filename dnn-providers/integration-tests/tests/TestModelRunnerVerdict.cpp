// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "model-runner/Verdict.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

mr::CaseOutcome compared()
{
    mr::CaseOutcome outcome;
    outcome.graphBuilt = true;
    outcome.accepted = true;
    outcome.engineRan = true;
    outcome.oracle = mr::CaseOutcome::Oracle::Ran;
    outcome.compared = true;
    return outcome;
}

} // namespace

TEST(TestModelRunnerVerdict, EachOutcomeMapsToOneVerdict)
{
    mr::CaseOutcome outcome = compared();
    EXPECT_EQ(mr::verdictOf(outcome).verdict, "PASS");
    EXPECT_FALSE(mr::verdictOf(outcome).fails);

    outcome.mismatches = {"uid=3 differs\nmore lines"};
    EXPECT_EQ(mr::verdictOf(outcome).verdict, "FAIL");
    EXPECT_EQ(mr::verdictOf(outcome).detail, "uid=3 differs");
    EXPECT_TRUE(mr::verdictOf(outcome).fails);

    mr::CaseOutcome builder;
    builder.graphError = "from_binary: bad";
    EXPECT_EQ(mr::verdictOf(builder).verdict, "BUILDER_REJECTED");
    EXPECT_TRUE(mr::verdictOf(builder).fails);

    mr::CaseOutcome declined;
    declined.graphBuilt = true;
    declined.validateRefused = true;
    EXPECT_EQ(mr::verdictOf(declined).verdict, "DECLINED");
    EXPECT_FALSE(mr::verdictOf(declined).fails);

    mr::CaseOutcome unsupported = compared();
    unsupported.oracle = mr::CaseOutcome::Oracle::Unsupported;
    EXPECT_EQ(mr::verdictOf(unsupported).verdict, "REF_UNSUPPORTED");
    EXPECT_TRUE(mr::verdictOf(unsupported).fails);

    mr::CaseOutcome size = compared();
    size.oracle = mr::CaseOutcome::Oracle::OverSizeLimit;
    EXPECT_EQ(mr::verdictOf(size).verdict, "NOT_CHECKED_SIZE");
    EXPECT_FALSE(mr::verdictOf(size).fails);

    mr::CaseOutcome engine = compared();
    engine.engineErrored = true;
    EXPECT_EQ(mr::verdictOf(engine).verdict, "ENGINE_ERROR");

    mr::CaseOutcome reference = compared();
    reference.oracle = mr::CaseOutcome::Oracle::Error;
    EXPECT_EQ(mr::verdictOf(reference).verdict, "REF_ERROR");

    mr::CaseOutcome harness = compared();
    harness.harnessError = true;
    EXPECT_EQ(mr::verdictOf(harness).verdict, "HARNESS_ERROR");
}
