// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Coverage.hpp"

#include <utility>

namespace hipdnn_integration_tests::model_runner
{
namespace
{

std::vector<std::size_t> valueCounts(const Model& model)
{
    std::vector<std::size_t> counts;
    counts.reserve(model.axes.size());
    for(const Axis& axis : model.axes)
    {
        counts.push_back(axis.values.size());
    }
    return counts;
}

} // namespace

PairCoverage::PairCoverage(const Model& model, const detail::CaseBuilder& builder)
    : _space(valueCounts(model))
    , _valid(_space.size(), 0)
    , _covered(_space.size(), 0)
{
    constexpr std::uint64_t ATTEMPTS = 4;
    Case c;
    for(const auto& block : _space.blocks())
    {
        for(std::uint64_t local = 0; local < block.size; ++local)
        {
            const std::uint64_t i = block.offset + local;
            if(_valid[i] != 0)
            {
                continue;
            }
            const auto values = _space.decode(block, local);
            const std::vector<detail::Assignment> fixed
                = {{static_cast<int>(block.dims[0]), static_cast<int>(values[0])},
                   {static_cast<int>(block.dims[1]), static_cast<int>(values[1])}};
            if(builder.buildWithRetries(fixed, detail::BuildLimits{}, ATTEMPTS, c))
            {
                // Every pair of the built case is valid too.
                for(std::size_t a = 0; a < c.size(); ++a)
                {
                    if(c[a] == INACTIVE)
                    {
                        continue;
                    }
                    for(std::size_t b = a + 1; b < c.size(); ++b)
                    {
                        if(c[b] == INACTIVE)
                        {
                            continue;
                        }
                        const std::uint64_t j
                            = index(static_cast<int>(a), c[a], static_cast<int>(b), c[b]);
                        if(_valid[j] == 0)
                        {
                            _valid[j] = 1;
                            ++_validCount;
                        }
                    }
                }
            }
        }
    }
}

std::uint64_t PairCoverage::index(int a, int va, int b, int vb) const
{
    if(a > b)
    {
        std::swap(a, b);
        std::swap(va, vb);
    }
    return _space.index({static_cast<std::size_t>(a), static_cast<std::size_t>(b)},
                        {static_cast<std::size_t>(va), static_cast<std::size_t>(vb)});
}

std::uint64_t PairCoverage::add(const Case& c)
{
    std::uint64_t added = 0;
    for(std::size_t a = 0; a < c.size(); ++a)
    {
        if(c[a] == INACTIVE)
        {
            continue;
        }
        for(std::size_t b = a + 1; b < c.size(); ++b)
        {
            if(c[b] == INACTIVE)
            {
                continue;
            }
            const std::uint64_t i = index(static_cast<int>(a), c[a], static_cast<int>(b), c[b]);
            if(_covered[i] == 0)
            {
                _covered[i] = 1;
                ++_coveredCount;
                ++added;
                if(_valid[i] == 0)
                {
                    _valid[i] = 1;
                    ++_validCount;
                }
            }
        }
    }
    return added;
}

} // namespace hipdnn_integration_tests::model_runner
