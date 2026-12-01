// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>

using hipdnn_plugin_sdk::archMatches;
using hipdnn_plugin_sdk::ArchMatchMode;
using hipdnn_plugin_sdk::stripArchFeatures;

TEST(TestPluginArchMatchPrefix, MatchesBareArchExactly)
{
    EXPECT_TRUE(archMatches("gfx942", "gfx942", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, MatchesBaseArchAgainstFeatureSuffix)
{
    EXPECT_TRUE(archMatches("gfx942:sramecc+:xnack-", "gfx942", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, MatchesFullFeatureStringExactly)
{
    EXPECT_TRUE(
        archMatches("gfx942:sramecc+:xnack-", "gfx942:sramecc+:xnack-", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, RejectsPartialArchName)
{
    EXPECT_FALSE(archMatches("gfx942:sramecc+:xnack-", "gfx94", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, RejectsDifferentArch)
{
    EXPECT_FALSE(archMatches("gfx1100", "gfx942", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, RejectsDifferingFeatureFlags)
{
    EXPECT_FALSE(
        archMatches("gfx942:sramecc-:xnack-", "gfx942:sramecc+:xnack-", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, CandidateLongerThanDeviceRejected)
{
    EXPECT_FALSE(archMatches("gfx94", "gfx942", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, EmptyDeviceArchRejectsRealCandidate)
{
    EXPECT_FALSE(archMatches("", "gfx942", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, FamilyStemDoesNotMatchWiderArch)
{
    // Documents the intended limitation: a bare family stem cannot be expressed
    // with PREFIX. "gfx115" does NOT match "gfx1150" because the next char is
    // '0', not ':'. Family matching must use SUBSTRING (see below).
    EXPECT_FALSE(archMatches("gfx1150", "gfx115", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, HyphenatedTargetDoesNotMatchItsBaseArch)
{
    EXPECT_FALSE(archMatches("gfx1250-strict", "gfx1250", ArchMatchMode::PREFIX));
    EXPECT_FALSE(archMatches("gfx1250-strict:sramecc+", "gfx1250", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, BaseArchDoesNotMatchHyphenatedTarget)
{
    EXPECT_FALSE(archMatches("gfx1250", "gfx1250-strict", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, HyphenatedTargetMatchesItselfAgainstFeatureSuffix)
{
    EXPECT_TRUE(archMatches("gfx1250-strict:sramecc+", "gfx1250-strict", ArchMatchMode::PREFIX));
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesKeepsHyphenatedTargetName)
{
    EXPECT_EQ(stripArchFeatures("gfx1250-strict:sramecc+"), "gfx1250-strict");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesStripsFeatureSuffix)
{
    EXPECT_EQ(stripArchFeatures("gfx942:sramecc+:xnack-"), "gfx942");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesLeavesBareArchUnchanged)
{
    EXPECT_EQ(stripArchFeatures("gfx942"), "gfx942");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesOnEmptyInputReturnsEmpty)
{
    EXPECT_EQ(stripArchFeatures(""), "");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesOnTrailingColonYieldsBaseId)
{
    EXPECT_EQ(stripArchFeatures("gfx942:"), "gfx942");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesLeavesLlvmGenericTargetUnchanged)
{
    EXPECT_EQ(stripArchFeatures("gfx9-4-generic"), "gfx9-4-generic");
}

TEST(TestPluginArchMatchPrefix, StripArchFeaturesResultNeverContainsColon)
{
    // ':' is illegal in Windows filenames since the result becomes a path component.
    EXPECT_EQ(stripArchFeatures("gfx942:sramecc+:xnack-").find(':'), std::string_view::npos);
}

TEST(TestPluginArchMatchSubstring, MatchesBaseArchAgainstFeatureSuffix)
{
    EXPECT_TRUE(archMatches("gfx942:sramecc+:xnack-", "gfx942", ArchMatchMode::SUBSTRING));
}

TEST(TestPluginArchMatchSubstring, MatchesFamilyStem)
{
    EXPECT_TRUE(archMatches("gfx1030", "gfx10", ArchMatchMode::SUBSTRING));
    EXPECT_TRUE(archMatches("gfx1100", "gfx11", ArchMatchMode::SUBSTRING));
}

TEST(TestPluginArchMatchSubstring, RejectsNonSubstring)
{
    EXPECT_FALSE(archMatches("gfx942:sramecc+:xnack-", "gfx942:xnack-", ArchMatchMode::SUBSTRING));
}

TEST(TestPluginArchMatchSubstring, RejectsDifferentArch)
{
    EXPECT_FALSE(archMatches("gfx942:sramecc+:xnack-", "gfx1100", ArchMatchMode::SUBSTRING));
}

TEST(TestPluginArchMatchSubstring, FailsAgainstEmptyDeviceArch)
{
    EXPECT_FALSE(archMatches("", "gfx942", ArchMatchMode::SUBSTRING));
}
