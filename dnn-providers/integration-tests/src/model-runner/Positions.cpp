// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Positions.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

namespace hipdnn_integration_tests::model_runner
{
namespace
{

std::uint64_t parseCount(const std::string& text, const char* name)
{
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch(const std::exception&)
    {
        used = 0;
    }
    if(text.empty() || used != text.size() || text[0] == '-')
    {
        throw std::invalid_argument(std::string(name) + " is not a non-negative integer: '" + text
                                    + "'");
    }
    return value;
}

} // namespace

TierCursor::TierCursor(const TierCounts& counts)
    : _counts(counts)
{
    skipFilledTiers();
}

std::uint64_t TierCursor::share() const
{
    return _counts[_tier] > _start ? _counts[_tier] - _start : 0;
}

bool TierCursor::advance()
{
    ++_used;
    const bool filled = _used == share();
    skipFilledTiers();
    return filled;
}

bool TierCursor::endTier()
{
    if(_tier + 1 >= _counts.size())
    {
        return false;
    }
    _start += _used;
    ++_tier;
    _used = 0;
    skipFilledTiers();
    return true;
}

void TierCursor::skipFilledTiers()
{
    while(_tier + 1 < _counts.size() && _used >= share())
    {
        _start += _used;
        ++_tier;
        _used = 0;
    }
}

PositionRange
    tierRange(const TierCounts& counts, std::string_view tier, bool increment, std::uint64_t start)
{
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        if(TIER_NAMES[t] == tier)
        {
            const std::uint64_t begin = (increment && t > 0) ? std::min(start, counts[t]) : 0;
            return {begin, counts[t]};
        }
    }
    throw std::invalid_argument("unknown tier '" + std::string(tier) + "'");
}

PositionRange tierRange(const TierCounts& counts, std::string_view tier, bool increment)
{
    for(std::size_t t = 1; t < TIER_NAMES.size(); ++t)
    {
        if(TIER_NAMES[t] == tier)
        {
            return tierRange(counts, tier, increment, counts[t - 1]);
        }
    }
    return tierRange(counts, tier, increment, 0);
}

ShardSpec shardFromEnvironment()
{
    const std::string total = hipdnn_data_sdk::utilities::getEnv("GTEST_TOTAL_SHARDS", "");
    const std::string index = hipdnn_data_sdk::utilities::getEnv("GTEST_SHARD_INDEX", "");
    if(total.empty() && index.empty())
    {
        return {};
    }
    if(total.empty() || index.empty())
    {
        throw std::invalid_argument(
            "set both GTEST_TOTAL_SHARDS and GTEST_SHARD_INDEX, or neither");
    }
    ShardSpec spec{parseCount(total, "GTEST_TOTAL_SHARDS"), parseCount(index, "GTEST_SHARD_INDEX")};
    if(spec.total == 0 || spec.index >= spec.total)
    {
        throw std::invalid_argument("GTEST_SHARD_INDEX must be below GTEST_TOTAL_SHARDS");
    }
    return spec;
}

bool Selection::selects(std::uint64_t j) const
{
    if(j < start || pastEnd(j))
    {
        return false;
    }
    return j % shard.total == shard.index;
}

bool Selection::pastEnd(std::uint64_t j) const
{
    return count.has_value() && j >= start && j - start >= *count;
}

} // namespace hipdnn_integration_tests::model_runner
