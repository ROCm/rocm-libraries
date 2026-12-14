// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/PocListing.hpp"

#include <limits>
#include <stdexcept>

#include "model-runner/SplitMix64.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

namespace
{

constexpr std::uint64_t LIMIT = std::numeric_limits<std::uint64_t>::max() >> 1U;

} // namespace

ChangeLayers::ChangeLayers(std::vector<std::size_t> valueCounts, std::size_t maxChanges)
    : _valueCounts(std::move(valueCounts))
    , _maxChanges(maxChanges)
{
    const std::size_t settings = _valueCounts.size();
    const std::size_t width = _maxChanges + 1;
    _ways.assign((settings + 1) * width, 0);
    _ways[settings * width] = 1;
    for(std::size_t j = settings; j-- > 0;)
    {
        const std::uint64_t m = _valueCounts[j];
        for(std::size_t t = 0; t <= _maxChanges; ++t)
        {
            std::uint64_t total = ways(j + 1, t);
            if(t > 0 && m > 0)
            {
                const std::uint64_t below = ways(j + 1, t - 1);
                if(below > (LIMIT - total) / m)
                {
                    throw std::overflow_error("a change layer holds more than 2^63 candidates");
                }
                total += m * below;
            }
            _ways[j * width + t] = total;
        }
    }
}

std::uint64_t ChangeLayers::layerSize(std::size_t k) const
{
    return ways(0, k);
}

void ChangeLayers::unrank(std::size_t k, std::uint64_t r, std::vector<SettingChange>& out) const
{
    out.clear();
    std::size_t t = k;
    for(std::size_t j = 0; j < _valueCounts.size() && t > 0; ++j)
    {
        const std::uint64_t rest = ways(j + 1, t - 1);
        const std::uint64_t here = _valueCounts[j] * rest;
        if(r < here)
        {
            out.emplace_back(j, static_cast<std::size_t>(r / rest));
            r %= rest;
            --t;
        }
        else
        {
            r -= here;
        }
    }
}

Scramble::Scramble(std::uint64_t size, std::uint64_t seed)
    : _size(size)
{
    while(_halfBits < 32U && (std::uint64_t{1} << (2U * _halfBits)) < size)
    {
        ++_halfBits;
    }
    SplitMix64 keys(splitMix64(seed));
    for(std::uint64_t& key : _keys)
    {
        key = keys.next();
    }
}

std::uint64_t Scramble::permute(std::uint64_t x) const
{
    const std::uint64_t mask = (std::uint64_t{1} << _halfBits) - 1;
    std::uint64_t left = x >> _halfBits;
    std::uint64_t right = x & mask;
    for(const std::uint64_t key : _keys)
    {
        const std::uint64_t next = left ^ (splitMix64(right ^ key) & mask);
        left = right;
        right = next;
    }
    return (left << _halfBits) | right;
}

std::uint64_t Scramble::operator()(std::uint64_t x) const
{
    if(_size <= 1)
    {
        return x;
    }
    std::uint64_t y = permute(x);
    while(y >= _size)
    {
        y = permute(y);
    }
    return y;
}

} // namespace hipdnn_integration_tests::model_runner::detail
