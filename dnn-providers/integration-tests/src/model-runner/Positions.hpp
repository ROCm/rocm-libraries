// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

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

// The positions of `tier`. With `increment`, only the positions that the tier below lacks.
// Throws std::invalid_argument for an unknown tier name.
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

    // True when j is in [start, start + count) and j mod total equals index.
    bool selects(std::uint64_t j) const;

    // True when no position at or after j can be selected.
    bool pastEnd(std::uint64_t j) const;
};

} // namespace hipdnn_integration_tests::model_runner
