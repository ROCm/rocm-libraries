// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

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

    // Values that no case of the full tier can hold, one line each: setting, value, smallest
    // cost and full ceiling. Empty for a generator without a cost limit.
    virtual std::vector<std::string> neverFit() const
    {
        return {};
    }
};

// From `base`, pairwise over common values (size classes are values too, so common means small
// sizes), then over common and rare values, then 3-way over common and rare values, then the
// remaining valid pairs (fringe values, large sizes), then a usage-weighted random fill with no
// repeated keys. `pairs` gives the valid pairs.
std::unique_ptr<CaseGenerator>
    makePlanGenerator(const Model& model, const Case& base, const PairCoverage& pairs);

// The name of the default generator.
inline constexpr const char* SETTINGS_STEPWISE_NEAR_BASE = "settings_stepwise_near_base";

// The name of the generator that changes only the shape axes and keeps every other axis at the
// base. It first takes each shape value once per shape context value, then covers pairs of shape
// values. Each case stays within the cost limit of its tier. The list ends when no open pair fits.
inline constexpr const char* SHAPES_AT_BASE = "shapes_at_base";

// The settings_stepwise_near_base generator. Goes through the tiers quick, standard, comprehensive
// and full. Each tier covers the setting-value pairs of its usage limit that a case can hold, with
// low-change rows. A row starts from the value with the most open pairs and changes at most 3
// settings from `base`. The limit rises only for a pair that needs more. A row of any size then
// covers each pair that is still open. Comprehensive and full then add one-change rows. With shape
// tiers, every row holds the base size class. Each new row comes out at shape tier S. After the new
// rows of a tier, every row so far gets the shape tiers H, M and L of the tier that it lacks, all H
// cases first. After the full tier, a list follows of the rows that change 1 to `maxChanges`
// settings. Rows with fewer changes come first, in a fixed scrambled order. Each listed row comes
// out at every shape tier. The list skips the rows of the earlier steps. A shape tier case that
// breaks a rule is left out. A group that applies only in some tiers makes its axes one setting in
// those tiers and separate settings in the other tiers.
std::unique_ptr<CaseGenerator>
    makeSettingsStepwiseNearBaseGenerator(const Model& model, const Case& base, int maxChanges = 3);

// Random sampling with rule rejection. Case i depends only on (seed, i).
std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed);

// The generator named settings_stepwise_near_base, shapes_at_base, plan or random. `maxChanges`
// applies to settings_stepwise_near_base only. Throws std::invalid_argument for another name.
std::unique_ptr<CaseGenerator> makeGenerator(const std::string& name,
                                             const Model& model,
                                             const Case& base,
                                             int maxChanges = 3);

} // namespace hipdnn_integration_tests::model_runner
