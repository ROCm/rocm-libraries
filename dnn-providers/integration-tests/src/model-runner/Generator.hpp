// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"
#include "model-runner/Positions.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Produces the ordered case list one case at a time, from position 0.
class CaseGenerator
{
public:
    virtual ~CaseGenerator() = default;

    // Writes the next case to `out`. Returns false when the list has no more cases.
    virtual bool next(Case& out) = 0;

    // True after next() returns false when only the current tier has no more cases. The tiers
    // follow TierCursor. The next call of next() gives the first case of the next tier.
    virtual bool tierEnded() const
    {
        return false;
    }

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

    // True when the generator has a walk. Walk case k sits at position counts[full] + k, counted
    // from position 0.
    virtual bool walks() const
    {
        return false;
    }

    // Writes walk case k to `out`. Call it only after next() ends the list. Returns false when
    // the generator finds no walk case k.
    virtual bool walkCase(std::uint64_t /*k*/, Case& /*out*/)
    {
        return false;
    }
};

// The name of the default generator.
inline constexpr const char* SETTINGS_STEPWISE_NEAR_BASE = "settings_stepwise_near_base";

// The name of the generator that changes only the shape axes and keeps every other axis at the
// base. It first takes each shape value once per shape context value, then covers pairs of shape
// values. The seed breaks ties between values that cover equal numbers of open pairs. Each case
// stays within the cost limit of its tier. Each tier above quick runs both steps again under its
// larger limit. A value or pair that had to shrink to fit the tier below then gets a larger case.
// A tier ends when no other case fits, and the next tier starts at once. The list ends with the
// full tier. No tier holds a walk case. The walk starts at the full tier's count. Walk case k
// depends only on the seed, k and the keys of the list. Each walk case takes one value per shape
// setting, drawn uniformly. It stays within the full tier's cost limit, and its key is not in the
// list. The walk is robustness fuzzing, not production coverage.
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
// those tiers and separate settings in the other tiers. The seed breaks ties between setting values
// with equal numbers of open pairs, and between the open partners of the chosen value. With a cost,
// each case stays within the cost limit of the tier of its position, found from the tier counts.
// A pair counts as covered only by a case that comes out. A row over the limit gives way to the
// smallest row for its pair, the base with the two changes of the pair and no optional extra
// change. A pair that no row within the limit covers stays open. Whenever the tier of the
// position changes, the pairs and cases left out for cost are tried again under the larger limit.
std::unique_ptr<CaseGenerator> makeSettingsStepwiseNearBaseGenerator(const Model& model,
                                                                     const Case& base,
                                                                     int maxChanges,
                                                                     std::uint64_t seed);

// Random sampling with rule rejection. Case i depends only on (seed, i) and, with a cost, on the
// cost limit of the tier of position i. A case over that limit is drawn again from the same seeded
// stream. When no draw within a bounded number fits, the tier ends early, and the list ends in
// the full tier.
std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed);

// The generator named settings_stepwise_near_base, shapes_at_base or random. `maxChanges`
// applies to settings_stepwise_near_base only. `seed` applies to settings_stepwise_near_base
// and shapes_at_base. Without `seed`, they use the model's seed. `shapes` selects the steps of
// shapes_at_base: Real runs only the shape group step, Synthetic skips it, All runs every step.
// The other generators have no real-model cases: Real gives them no case, the others ignore
// `shapes`. Throws std::invalid_argument for another name.
std::unique_ptr<CaseGenerator> makeGenerator(const std::string& name,
                                             const Model& model,
                                             const Case& base,
                                             int maxChanges = 3,
                                             std::optional<std::uint64_t> seed = std::nullopt,
                                             ShapesMode shapes = ShapesMode::All);

// The position where tier `tier` of `counts` starts when `generator` runs from position 0. Gives
// counts[tier - 1] when the generator ends before the tier starts.
std::uint64_t tierStart(CaseGenerator& generator, const TierCounts& counts, std::size_t tier);

// Runs `generator` from position 0 and calls `visit` with each case of `range` and its index j
// in the range. `range` holds positions of tier `tier` of `counts`, as tierRange gives them. A
// range that starts after position 0 starts where the tier starts at run time (tierStart). The
// run stops after range.end - range.begin cases, when `visit` returns false, or when the
// generator ends. A range that ends at or before counts[tier] also stops at the end of the tier.
// Writes a shortfall line to `err` for a tier that the generator ends early and for a generator
// that ends before the run does, unless the run reaches the walk. The walk continues at position
// counts[full] when the range reaches it. Positions between the end of the list and the walk hold
// no case. A run that reaches the walk writes one line to `err` with the run positions where the
// list ends and the walk starts. The walk starts at index `selection.start` or later and ends at
// the first index that has no case or that `visit` refuses. When `selection` holds a list of
// positions (Selection::ranges), the walk instead builds only the cases at the listed indices
// (Selection::nextSelected, which also applies the shard) and goes on after an index with no
// case. With a list, a position of a tier above `tier` that lies below counts[tier] is not
// visited, whether or not the run reaches past the end of the tier; that is what a run of that
// one position does. With a non-empty `reportDir`, then writes the generator's never-fit values
// there (writeNeverFitReport).
void forEachGenerated(CaseGenerator& generator,
                      const std::string& name,
                      const TierCounts& counts,
                      std::size_t tier,
                      const PositionRange& range,
                      const std::filesystem::path& reportDir,
                      std::ostream& err,
                      const std::function<bool(std::uint64_t, const Case&)>& visit,
                      const Selection& selection = {});

} // namespace hipdnn_integration_tests::model_runner
