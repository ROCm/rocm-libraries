// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "model-runner/Positions.hpp"

using hipdnn_integration_tests::model_runner::Selection;
using hipdnn_integration_tests::model_runner::selectionOfPositions;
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

std::string messageOf(const std::string& list)
{
    try
    {
        selectionOfPositions(list);
    }
    catch(const std::invalid_argument& e)
    {
        return e.what();
    }
    return "no error";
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

TEST(TestModelRunnerPositions, PositionsSelectExactlyTheListedPositionsInOrder)
{
    const Selection selection = selectionOfPositions("3,7-9,42");
    EXPECT_EQ(selected(selection, 100), (std::vector<std::uint64_t>{3, 7, 8, 9, 42}));
    EXPECT_EQ(selection.start, 3u);
    ASSERT_TRUE(selection.count.has_value());
    EXPECT_EQ(*selection.count, 40u);
    EXPECT_FALSE(selection.pastEnd(42));
    EXPECT_TRUE(selection.pastEnd(43));

    EXPECT_EQ(selected(selectionOfPositions("0"), 10), (std::vector<std::uint64_t>{0}));
    EXPECT_EQ(selected(selectionOfPositions("5-5"), 10), (std::vector<std::uint64_t>{5}));
    EXPECT_EQ(selected(selectionOfPositions("3,4,5-6"), 10),
              (std::vector<std::uint64_t>{3, 4, 5, 6}));
}

TEST(TestModelRunnerPositions, ShardAppliesToTheListedPositions)
{
    Selection selection = selectionOfPositions("3,7-9,42");
    selection.shard = ShardSpec{2, 1};
    EXPECT_EQ(selected(selection, 100), (std::vector<std::uint64_t>{3, 7, 9}));
}

TEST(TestModelRunnerPositions, LargestPositionIsAcceptedAndOneMoreIsRefused)
{
    const Selection largest = selectionOfPositions("18446744073709551614");
    EXPECT_EQ(largest.start, 18446744073709551614ULL);
    EXPECT_TRUE(largest.selects(18446744073709551614ULL));
    EXPECT_EQ(messageOf("18446744073709551615"),
              "'18446744073709551615' is above the largest position, 18446744073709551614");
    EXPECT_EQ(messageOf("99999999999999999999"),
              "'99999999999999999999' is above the largest position, 18446744073709551614");
}

TEST(TestModelRunnerPositions, AMalformedOrUnorderedListIsRefused)
{
    EXPECT_EQ(messageOf(""), "the list is empty");
    for(const char* list : {"3,,4", "3,", ",3", "a", "-3", "3-", "3 ", " 3", "1-2-3", "+3", "0x3"})
    {
        SCOPED_TRACE(list);
        EXPECT_NE(messageOf(list).find("is not a position or a range a-b"), std::string::npos);
    }
    EXPECT_EQ(messageOf("3,,4"), "'' is not a position or a range a-b");
    EXPECT_EQ(messageOf("1-2-3"), "'1-2-3' is not a position or a range a-b");
    EXPECT_EQ(messageOf("9-7"), "'9-7' ends before it starts");
    EXPECT_EQ(messageOf("7,3"), "'3' does not start above the position before it, 7");
    EXPECT_EQ(messageOf("3,3"), "'3' does not start above the position before it, 3");
    EXPECT_EQ(messageOf("3-9,5"), "'5' does not start above the position before it, 9");
    EXPECT_EQ(messageOf("3-9,9-12"), "'9-12' does not start above the position before it, 9");
}

TEST(TestModelRunnerPositions, ALineBreakInABadEntryIsWrittenAsAnEscape)
{
    EXPECT_EQ(messageOf("3\n4"), "'3\\n4' is not a position or a range a-b");
    EXPECT_EQ(messageOf("3\r"), "'3\\r' is not a position or a range a-b");
}

TEST(TestModelRunnerPositions, NextSelectedIsTheFirstSelectedPositionAtOrAfter)
{
    std::vector<Selection> selections;
    selections.push_back(selectionOfPositions("3,7-9,42"));
    const std::vector<ShardSpec> shards = {{2, 0}, {2, 1}, {3, 0}, {5, 2}};
    for(const ShardSpec& shard : shards)
    {
        Selection listed = selectionOfPositions("3,7-9,12-30,42");
        listed.shard = shard;
        selections.push_back(listed);
        Selection slice;
        slice.start = 10;
        slice.count = 15;
        slice.shard = shard;
        selections.push_back(slice);
        Selection open;
        open.shard = shard;
        selections.push_back(open);
    }
    for(const Selection& selection : selections)
    {
        for(std::uint64_t j = 0; j < 100; ++j)
        {
            std::optional<std::uint64_t> expected;
            for(std::uint64_t k = j; k < 400 && !expected; ++k)
            {
                if(selection.selects(k))
                {
                    expected = k;
                }
            }
            EXPECT_EQ(selection.nextSelected(j), expected) << "from " << j;
        }
    }
}

TEST(TestModelRunnerPositions, NextSelectedDoesNotWrapAtTheLargestPosition)
{
    constexpr std::uint64_t MAX = std::numeric_limits<std::uint64_t>::max();
    Selection evenOnly;
    evenOnly.shard = ShardSpec{2, 0};
    EXPECT_EQ(evenOnly.nextSelected(MAX), std::nullopt);
    EXPECT_EQ(evenOnly.nextSelected(MAX - 1), MAX - 1);
    Selection last = selectionOfPositions("18446744073709551614");
    last.shard = ShardSpec{2, 1};
    EXPECT_EQ(last.nextSelected(0), std::nullopt);
}

TEST(TestModelRunnerPositions, NextSelectedStepsToTheShardIndexWithAHugeShardTotal)
{
    constexpr std::uint64_t MAX = std::numeric_limits<std::uint64_t>::max();
    Selection above;
    above.shard = ShardSpec{MAX, 12001};
    EXPECT_EQ(above.nextSelected(12000), 12001u);
    Selection listed = selectionOfPositions("12000,12001");
    listed.shard = ShardSpec{MAX, 12001};
    EXPECT_EQ(listed.nextSelected(12000), 12001u);
    EXPECT_EQ(listed.nextSelected(12002), std::nullopt);
    Selection below;
    below.shard = ShardSpec{MAX, 0};
    EXPECT_EQ(below.nextSelected(1), MAX);
}
