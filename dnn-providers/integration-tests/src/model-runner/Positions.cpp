// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Positions.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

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

// `entry` in single quotes, with each line break written as \n or \r so that a diagnostic that
// names it stays on one line.
std::string quoted(std::string_view entry)
{
    std::string out = "'";
    for(const char c : entry)
    {
        if(c == '\n')
        {
            out += "\\n";
        }
        else if(c == '\r')
        {
            out += "\\r";
        }
        else
        {
            out += c;
        }
    }
    return out + "'";
}

// The first of the ascending, disjoint `ranges` that begins above j.
std::vector<PositionRange>::const_iterator
    firstBeginningAbove(const std::vector<PositionRange>& ranges, std::uint64_t j)
{
    return std::upper_bound(
        ranges.begin(), ranges.end(), j, [](std::uint64_t value, const PositionRange& range) {
            return value < range.begin;
        });
}

constexpr std::uint64_t MAX_POSITION = std::numeric_limits<std::uint64_t>::max() - 1;

bool isDigits(std::string_view text)
{
    return !text.empty()
           && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

std::uint64_t parsePosition(std::string_view digits, std::string_view entry)
{
    std::uint64_t value = 0;
    for(const char c : digits)
    {
        const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
        if(value > (MAX_POSITION - digit) / 10)
        {
            throw std::invalid_argument(quoted(entry) + " is above the largest position, "
                                        + std::to_string(MAX_POSITION));
        }
        value = value * 10 + digit;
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
    if(!ranges.empty())
    {
        const auto after = firstBeginningAbove(ranges, j);
        if(after == ranges.begin() || j >= std::prev(after)->end)
        {
            return false;
        }
    }
    return j % shard.total == shard.index;
}

bool Selection::pastEnd(std::uint64_t j) const
{
    return count.has_value() && j >= start && j - start >= *count;
}

std::optional<std::uint64_t> Selection::nextSelected(std::uint64_t j) const
{
    j = std::max(j, start);
    while(!pastEnd(j))
    {
        if(!ranges.empty())
        {
            const auto after = firstBeginningAbove(ranges, j);
            if(after == ranges.begin() || j >= std::prev(after)->end)
            {
                if(after == ranges.end())
                {
                    return std::nullopt;
                }
                j = after->begin;
            }
        }
        const std::uint64_t remainder = j % shard.total;
        if(remainder == shard.index)
        {
            return j;
        }
        const std::uint64_t step = shard.index > remainder
                                       ? shard.index - remainder
                                       : shard.total - (remainder - shard.index);
        if(step > std::numeric_limits<std::uint64_t>::max() - j)
        {
            return std::nullopt;
        }
        j += step;
    }
    return std::nullopt;
}

Selection selectionOfPositions(const std::string& list)
{
    if(list.empty())
    {
        throw std::invalid_argument("the list is empty");
    }
    Selection selection;
    for(std::size_t at = 0;;)
    {
        const std::size_t comma = list.find(',', at);
        const std::string_view entry
            = std::string_view(list).substr(at, comma == std::string::npos ? comma : comma - at);
        const std::size_t dash = entry.find('-');
        const std::string_view firstText = entry.substr(0, dash);
        const std::string_view lastText
            = dash == std::string_view::npos ? firstText : entry.substr(dash + 1);
        if(!isDigits(firstText) || !isDigits(lastText))
        {
            throw std::invalid_argument(quoted(entry) + " is not a position or a range a-b");
        }
        const std::uint64_t first = parsePosition(firstText, entry);
        const std::uint64_t last = parsePosition(lastText, entry);
        if(last < first)
        {
            throw std::invalid_argument(quoted(entry) + " ends before it starts");
        }
        if(!selection.ranges.empty() && first < selection.ranges.back().end)
        {
            throw std::invalid_argument(quoted(entry)
                                        + " does not start above the position before it, "
                                        + std::to_string(selection.ranges.back().end - 1));
        }
        selection.ranges.push_back({first, last + 1});
        if(comma == std::string::npos)
        {
            break;
        }
        at = comma + 1;
    }
    selection.start = selection.ranges.front().begin;
    selection.count = selection.ranges.back().end - selection.start;
    return selection;
}

} // namespace hipdnn_integration_tests::model_runner
