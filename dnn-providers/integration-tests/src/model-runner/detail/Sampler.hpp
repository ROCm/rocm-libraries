// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "model-runner/Model.hpp"
#include "model-runner/SplitMix64.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

// Random whole cases with rule rejection. Axes are drawn parents first; a draw stops as soon
// as a rule whose axes are all drawn is broken, and the next draw starts again from scratch.
class Sampler
{
public:
    // usageWeights: integer weight of a common, rare and fringe value.
    Sampler(const Model& model, std::array<std::uint64_t, 3> usageWeights);

    // Draws until a valid case comes out.
    void sample(SplitMix64& rng, Case& out) const;

    // Draws until a valid case that costs at most `limit` comes out. Returns false when none
    // does in `maxDraws` draws. The model must have a cost.
    bool
        sampleWithin(SplitMix64& rng, Case& out, std::uint64_t limit, std::uint64_t maxDraws) const;

private:
    bool draw(SplitMix64& rng, Case& out) const;

    const Model& _model;
    // Per axis: cumulative weights over its values (dead values weigh 0).
    std::vector<std::vector<std::uint64_t>> _cumulative;
    // Per position in the draw order: the rules whose last drawn axis is at that position.
    std::vector<std::vector<int>> _rulesAt;
};

} // namespace hipdnn_integration_tests::model_runner::detail
