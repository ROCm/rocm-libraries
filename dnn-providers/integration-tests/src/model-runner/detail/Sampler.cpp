// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/Sampler.hpp"

#include <algorithm>
#include <stdexcept>

#include "model-runner/CaseScope.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

Sampler::Sampler(const Model& model, std::array<std::uint64_t, 3> usageWeights)
    : _model(model)
    , _cumulative(model.axes.size())
    , _rulesAt(model.axes.size())
{
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        std::uint64_t total = 0;
        for(std::size_t v = 0; v < model.axes[a].values.size(); ++v)
        {
            if(!model.dead[a][v])
            {
                total += usageWeights[static_cast<std::size_t>(model.axes[a].values[v].usage)];
            }
            _cumulative[a].push_back(total);
        }
    }
    std::vector<std::size_t> position(model.axes.size(), 0);
    for(std::size_t p = 0; p < model.topoOrder.size(); ++p)
    {
        position[static_cast<std::size_t>(model.topoOrder[p])] = p;
    }
    for(std::size_t r = 0; r < model.rules.size(); ++r)
    {
        std::size_t last = 0;
        for(const auto& term : model.rules[r].terms)
        {
            last = std::max(last, position[static_cast<std::size_t>(term.first)]);
        }
        _rulesAt[last].push_back(static_cast<int>(r));
    }
}

bool Sampler::draw(SplitMix64& rng, Case& out) const
{
    for(std::size_t p = 0; p < _model.topoOrder.size(); ++p)
    {
        const auto a = static_cast<std::size_t>(_model.topoOrder[p]);
        const int parent = _model.axes[a].parent;
        const bool active = parent < 0
                            || (out[static_cast<std::size_t>(parent)] != INACTIVE
                                && _model.axes[a].activatingParentValues[static_cast<std::size_t>(
                                    out[static_cast<std::size_t>(parent)])]);
        if(!active)
        {
            out[a] = INACTIVE;
        }
        else
        {
            const std::vector<std::uint64_t>& cumulative = _cumulative[a];
            const std::uint64_t total = cumulative.back();
            if(total == 0)
            {
                return false;
            }
            const std::uint64_t r = rng.below(total);
            std::size_t v = 0;
            while(cumulative[v] <= r)
            {
                ++v;
            }
            out[a] = static_cast<int>(v);
        }
        for(const int rule : _rulesAt[p])
        {
            if(ruleMatches(_model.rules[static_cast<std::size_t>(rule)], out))
            {
                return false;
            }
        }
    }
    return limitsHold(_model.limits, _model, out);
}

void Sampler::sample(SplitMix64& rng, Case& out) const
{
    out.assign(_model.axes.size(), INACTIVE);
    constexpr std::uint64_t MAX_DRAWS = 100000000;
    for(std::uint64_t i = 0; i < MAX_DRAWS; ++i)
    {
        if(draw(rng, out))
        {
            return;
        }
    }
    throw std::runtime_error("random sampling found no valid case in 100000000 draws");
}

bool Sampler::sampleWithin(SplitMix64& rng,
                           Case& out,
                           std::uint64_t limit,
                           std::uint64_t maxDraws) const
{
    out.assign(_model.axes.size(), INACTIVE);
    for(std::uint64_t i = 0; i < maxDraws; ++i)
    {
        if(draw(rng, out) && costFits(caseCost(_model, out), limit))
        {
            return true;
        }
    }
    return false;
}

} // namespace hipdnn_integration_tests::model_runner::detail
