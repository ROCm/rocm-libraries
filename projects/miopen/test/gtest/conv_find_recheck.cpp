// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/conv/find_recheck.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

using miopen::conv::detail::RecheckFindPair;

struct Candidate
{
    float time;
    std::size_t workspace;

    float GetTime() const { return time; }
    void SetTime(float t) { time = t; }
    std::size_t GetWorkspaceSize() const { return workspace; }
};

bool Comparable(const Candidate&, const Candidate&) { return true; }

struct CPU_ConvFindRecheck_NONE : testing::TestWithParam<int>
{
    std::vector<Candidate> candidates = {
        {63.0715f, 0}, {60.7156f, 1844121600}, {60.8524f, 55296000}};
};

} // namespace

TEST_P(CPU_ConvFindRecheck_NONE, ReversesTransientLead)
{
    const std::array<float, 4> samples = {61.0f, 53.0f, 54.0f, 62.0f};
    std::vector<std::size_t> order;
    const auto best = RecheckFindPair(candidates, Comparable, [&](const Candidate& s) {
        order.push_back(s.GetWorkspaceSize());
        return samples.at(order.size() - 1);
    });
    EXPECT_EQ(order, (std::vector<std::size_t>{1844121600, 55296000, 55296000, 1844121600}));
    ASSERT_TRUE(best);
    EXPECT_FLOAT_EQ(*best, 54.0f);
    EXPECT_FLOAT_EQ(candidates[0].time, 63.0715f);
    EXPECT_FLOAT_EQ(candidates[1].time, 61.0f);
    EXPECT_FLOAT_EQ(candidates[2].time, 54.0f);
}

TEST_P(CPU_ConvFindRecheck_NONE, RetainsFasterLargeWorkspaceDespiteOneSpike)
{
    const std::array<float, 4> samples = {60.0f, 61.0f, 62.0f, 99.0f};
    std::size_t i                      = 0;
    const auto best =
        RecheckFindPair(candidates, Comparable, [&](const Candidate&) { return samples.at(i++); });
    ASSERT_TRUE(best);
    EXPECT_FLOAT_EQ(*best, 60.7156f);
    EXPECT_FLOAT_EQ(candidates[2].time, 61.0f);
}

TEST_P(CPU_ConvFindRecheck_NONE, SkipsIneligiblePairs)
{
    const auto unexpected = [](const Candidate&) {
        ADD_FAILURE() << "unexpected timing probe";
        return 1.0f;
    };
    for(auto group : std::vector<std::vector<Candidate>>{{},
                                                         {{1, 0}},
                                                         {{1, 8}, {1.02f, 1}},
                                                         {{1, 7}, {1, 1}},
                                                         {{1, 0}, {1, 0}},
                                                         {{100, 8}, {101, 1}},
                                                         {{0, 8}, {0, 1}},
                                                         {{1, 0}, {1.001f, 8}}})
        EXPECT_FALSE(RecheckFindPair(group, Comparable, unexpected));
    EXPECT_FALSE(
        RecheckFindPair(candidates, [](const auto&, const auto&) { return false; }, unexpected));
}

TEST_P(CPU_ConvFindRecheck_NONE, RejectsIncompleteOrConflictingUpdates)
{
    for(float probe : {0.0f,
                       -1.0f,
                       std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       65.0f})
    {
        EXPECT_FALSE(RecheckFindPair(candidates, Comparable, [&](const Candidate& s) {
            return s.GetWorkspaceSize() == 55296000 ? probe : 59.0f;
        }));
        EXPECT_FLOAT_EQ(candidates[1].time, 60.7156f);
        EXPECT_FLOAT_EQ(candidates[2].time, 60.8524f);
    }
}

INSTANTIATE_TEST_SUITE_P(Quick, CPU_ConvFindRecheck_NONE, testing::Values(0));
