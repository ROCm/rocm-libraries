// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include "model-runner/Positions.hpp"

using hipdnn_integration_tests::model_runner::Selection;
using hipdnn_integration_tests::model_runner::ShardSpec;

namespace
{

std::vector<std::uint64_t> selected(const Selection& selection, std::uint64_t length)
{
    std::vector<std::uint64_t> out;
    for(std::uint64_t j = 0; j < length; ++j)
    {
        if(selection.pastEnd(j))
        {
            break;
        }
        if(selection.selects(j))
        {
            out.push_back(j);
        }
    }
    return out;
}

} // namespace

TEST(TestModelRunnerPositions, ShardsAreDisjointCoverAllAndDifferByAtMostOne)
{
    constexpr std::uint64_t LENGTH = 103;
    for(std::uint64_t total = 1; total <= 8; ++total)
    {
        std::set<std::uint64_t> seen;
        std::size_t smallest = LENGTH;
        std::size_t largest = 0;
        for(std::uint64_t index = 0; index < total; ++index)
        {
            Selection selection;
            selection.shard = ShardSpec{total, index};
            const auto positions = selected(selection, LENGTH);
            for(const std::uint64_t j : positions)
            {
                EXPECT_TRUE(seen.insert(j).second) << "position " << j << " is in two shards";
            }
            smallest = std::min(smallest, positions.size());
            largest = std::max(largest, positions.size());
        }
        EXPECT_EQ(seen.size(), LENGTH) << "total " << total;
        EXPECT_LE(largest - smallest, 1U) << "total " << total;
    }
}

TEST(TestModelRunnerPositions, StartAndCountSelectAContiguousSlice)
{
    Selection selection;
    selection.start = 10;
    selection.count = 5;
    EXPECT_EQ(selected(selection, 50), (std::vector<std::uint64_t>{10, 11, 12, 13, 14}));
}

TEST(TestModelRunnerPositions, CountPastTheEndStopsAtTheLength)
{
    Selection selection;
    selection.start = 47;
    selection.count = 10;
    EXPECT_EQ(selected(selection, 50), (std::vector<std::uint64_t>{47, 48, 49}));
}

TEST(TestModelRunnerPositions, ShardAppliesToPositionsOfTheSlice)
{
    Selection selection;
    selection.start = 10;
    selection.count = 6;
    selection.shard = ShardSpec{2, 1};
    EXPECT_EQ(selected(selection, 50), (std::vector<std::uint64_t>{11, 13, 15}));
}
