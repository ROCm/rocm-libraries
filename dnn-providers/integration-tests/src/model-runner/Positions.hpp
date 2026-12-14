// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hipdnn_integration_tests::model_runner
{

inline constexpr std::array<std::string_view, 4> TIER_NAMES
    = {"quick", "standard", "comprehensive", "full"};

// Tier counts in TIER_NAMES order. Each tier is a prefix of the next one.
using TierCounts = std::array<std::uint64_t, 4>;

// Generated positions [begin, end) of one run.
struct PositionRange
{
    std::uint64_t begin = 0;
    std::uint64_t end = 0;
};

// The tier of each generated position, from position 0. Tier t ends at position counts[t] at the
// latest. A generator can end a tier sooner. The next tier then starts at the next position and
// also ends at its count. Positions past the full tier belong to the full tier.
class TierCursor
{
public:
    explicit TierCursor(const TierCounts& counts);

    std::size_t tier() const
    {
        return _tier;
    }

    // Positions of the current tier so far.
    std::uint64_t used() const
    {
        return _used;
    }

    // The most positions that the current tier can hold: its count minus the positions before it.
    std::uint64_t share() const;

    // Counts one position of the current tier. Returns true when the position fills the tier.
    bool advance();

    // Ends the current tier early. Returns false in the full tier, which does not end.
    bool endTier();

private:
    void skipFilledTiers();

    TierCounts _counts;
    std::size_t _tier = 0;
    std::uint64_t _start = 0;
    std::uint64_t _used = 0;
};

// The positions of `tier`. With `increment`, only the positions from `start`, the position where
// the tier starts at run time. Throws std::invalid_argument for an unknown tier name.
PositionRange
    tierRange(const TierCounts& counts, std::string_view tier, bool increment, std::uint64_t start);

// As above, for a run where each tier below `tier` holds its full count.
PositionRange tierRange(const TierCounts& counts, std::string_view tier, bool increment);

struct ShardSpec
{
    std::uint64_t total = 1;
    std::uint64_t index = 0;
};

// Reads GTEST_TOTAL_SHARDS and GTEST_SHARD_INDEX. Both unset gives one shard.
// Throws std::invalid_argument for a malformed or inconsistent pair.
ShardSpec shardFromEnvironment();

// Picks positions of a run sequence. Position j is a 0-based index into the sequence.
struct Selection
{
    std::uint64_t start = 0;
    std::optional<std::uint64_t> count;
    ShardSpec shard;

    // When not empty, the positions of a --positions list as ascending, disjoint ranges; start
    // and count span them.
    std::vector<PositionRange> ranges;

    // True when j is in [start, start + count), in `ranges` when it is not empty, and j mod total
    // equals index.
    bool selects(std::uint64_t j) const;

    // True when no position at or after j can be selected.
    bool pastEnd(std::uint64_t j) const;

    // The smallest position at or after j for which selects() is true; none when there is no such
    // position. It steps over the gaps between `ranges` and over the positions of other shards
    // without visiting them one by one.
    std::optional<std::uint64_t> nextSelected(std::uint64_t j) const;
};

// The selection of a comma-separated list of positions and ranges a-b (both ends included), for
// example "3,7-9,42". The entries must ascend: each one starts above the last position of the
// one before. Throws std::invalid_argument for an empty list, a malformed entry, a range that
// ends before it starts, an entry out of order, or a position above 2^64 - 2.
Selection selectionOfPositions(const std::string& list);

} // namespace hipdnn_integration_tests::model_runner
