// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "model-runner/Coverage.hpp"
#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Produces the ordered case list one case at a time, from position 0.
class CaseGenerator
{
public:
    virtual ~CaseGenerator() = default;

    // Writes the next case to `out`. Returns false when the list has no more cases.
    virtual bool next(Case& out) = 0;

    // Name of the step that produced the last case; empty for a generator with one step.
    virtual const char* phase() const
    {
        return "";
    }
};

// From `base`, pairwise over common values (size classes are values too, so common means small
// sizes), then over common and rare values, then 3-way over common and rare values, then the
// remaining valid pairs (fringe values, large sizes), then a usage-weighted random fill with no
// repeated keys. `pairs` gives the valid pairs.
std::unique_ptr<CaseGenerator>
    makePlanGenerator(const Model& model, const Case& base, const PairCoverage& pairs);

// Every case changes at most 3 settings from `base` (an axis group counts as one setting); the
// limit rises only for a pair that needs more. Pairwise over settings with common values, then
// common and rare, then all; then one change at a time from the base; then a usage-weighted
// random fill of cases that change 1 to 3 settings.
std::unique_ptr<CaseGenerator> makePocGenerator(const Model& model, const Case& base);

// Random sampling with rule rejection. Case i depends only on (seed, i).
std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed);

// The generator named plan, poc or random. Throws std::invalid_argument for another name.
std::unique_ptr<CaseGenerator>
    makeGenerator(const std::string& name, const Model& model, const Case& base);

} // namespace hipdnn_integration_tests::model_runner
