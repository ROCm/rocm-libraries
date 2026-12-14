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
    , _sizeClassAxis(model.sizeClassAxis)
    , _shapeTiers(model.shapeTiers)
{
    std::uint64_t shapePairs = 0;
    for(const Axis& axis : model.axes)
    {
        _shapeOffset.push_back(shapePairs);
        shapePairs += axis.values.size() * _shapeTiers.size();
    }
    _shapeValid.assign(shapePairs, 0);
    _shapeCovered.assign(shapePairs, 0);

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
            if(!builder.buildWithRetries(fixed, detail::BuildLimits{}, ATTEMPTS, c))
            {
                continue;
            }
            // Every pair of the built case is valid too.
            markValid(c);
            for(std::size_t tier = 0; tier < _shapeTiers.size(); ++tier)
            {
                Case shaped = c;
                shaped[static_cast<std::size_t>(_sizeClassAxis)] = _shapeTiers[tier];
                if(rulesOfAxisHold(model, shaped, _sizeClassAxis))
                {
                    markShapeTierValid(c, tier);
                }
            }
        }
    }
}

void PairCoverage::markValid(const Case& c)
{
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
            const std::uint64_t j = index(static_cast<int>(a), c[a], static_cast<int>(b), c[b]);
            if(_valid[j] == 0)
            {
                _valid[j] = 1;
                ++_validCount;
            }
        }
    }
}

void PairCoverage::markShapeTierValid(const Case& c, std::size_t tier)
{
    for(std::size_t a = 0; a < c.size(); ++a)
    {
        if(c[a] == INACTIVE || static_cast<int>(a) == _sizeClassAxis)
        {
            continue;
        }
        const std::uint64_t j = shapeTierIndex(a, c[a], tier);
        if(_shapeValid[j] == 0)
        {
            _shapeValid[j] = 1;
            ++_shapeValidCount;
        }
    }
}

std::uint64_t PairCoverage::shapeTierIndex(std::size_t a, int va, std::size_t tier) const
{
    return _shapeOffset[a] + static_cast<std::uint64_t>(va) * _shapeTiers.size() + tier;
}

int PairCoverage::shapeTierOf(const Case& c) const
{
    if(_shapeTiers.empty())
    {
        return -1;
    }
    const int value = c[static_cast<std::size_t>(_sizeClassAxis)];
    for(std::size_t tier = 0; tier < _shapeTiers.size(); ++tier)
    {
        if(_shapeTiers[tier] == value)
        {
            return static_cast<int>(tier);
        }
    }
    return -1;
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
    const int tier = shapeTierOf(c);
    std::uint64_t added = 0;
    for(std::size_t a = 0; a < c.size(); ++a)
    {
        if(c[a] == INACTIVE)
        {
            continue;
        }
        if(tier >= 0 && static_cast<int>(a) != _sizeClassAxis)
        {
            const std::uint64_t j = shapeTierIndex(a, c[a], static_cast<std::size_t>(tier));
            if(_shapeCovered[j] == 0)
            {
                _shapeCovered[j] = 1;
                ++_shapeCoveredCount;
                if(_shapeValid[j] == 0)
                {
                    _shapeValid[j] = 1;
                    ++_shapeValidCount;
                }
            }
        }
        for(std::size_t b = a + 1; b < c.size(); ++b)
        {
            if(c[b] == INACTIVE)
            {
                continue;
            }
            if(tier >= 0
               && (static_cast<int>(a) == _sizeClassAxis || static_cast<int>(b) == _sizeClassAxis))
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
