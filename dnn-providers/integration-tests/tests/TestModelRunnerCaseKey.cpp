// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "model-runner/CaseKey.hpp"

using hipdnn_integration_tests::model_runner::caseKey;
using hipdnn_integration_tests::model_runner::fnv1a64;
using hipdnn_integration_tests::model_runner::toHex16;

TEST(TestModelRunnerCaseKey, Fnv1aMatchesPublishedValues)
{
    EXPECT_EQ(fnv1a64(""), 0xcbf29ce484222325ULL);
    EXPECT_EQ(fnv1a64("a"), 0xaf63dc4c8601ec8cULL);
    EXPECT_EQ(fnv1a64("foobar"), 0x85944171f73967e8ULL);
}

TEST(TestModelRunnerCaseKey, Fnv1aContinuesFromAGivenHash)
{
    EXPECT_EQ(fnv1a64("bar", fnv1a64("foo")), fnv1a64("foobar"));
}

TEST(TestModelRunnerCaseKey, KeyHashesSortedAxisValueLines)
{
    EXPECT_EQ(caseKey({{"b", "2"}, {"a", "1"}}), fnv1a64("a=1\nb=2\n"));
    EXPECT_EQ(caseKey({{"a", "1"}, {"b", "2"}}), caseKey({{"b", "2"}, {"a", "1"}}));
    EXPECT_NE(caseKey({{"a", "1"}, {"b", "2"}}), caseKey({{"a", "2"}, {"b", "1"}}));
}

TEST(TestModelRunnerCaseKey, HexHasSixteenLowercaseDigits)
{
    EXPECT_EQ(toHex16(0), "0000000000000000");
    EXPECT_EQ(toHex16(0xcbf29ce484222325ULL), "cbf29ce484222325");
    EXPECT_EQ(toHex16(0xABCULL), "0000000000000abc");
}
