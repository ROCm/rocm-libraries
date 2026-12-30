// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_corpus_gen/FeasibleShapeSet.hpp>
#include <hipdnn_corpus_gen/OperationMetadata.hpp>
#include <hipdnn_corpus_gen/ProblemSpace.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>
#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

/// @file RegimeFocus.hpp
/// @brief Generating problems in one named regime, for a corpus asked to fill a quota there.
///
/// Regimes defined by an equality (`decode` is `seqlen_q == 1`) are almost never hit by a free
/// walk, so a focus pins/ties those parameters and walks the rest. Every candidate is still
/// checked with `regimeLabel` (or, for a form, the form's own facet), so a focus never puts a
/// point in the wrong regime.
namespace hipdnn_corpus_gen
{

/// @brief The relations a regime label pins, and the label itself as the final word.
///
/// Also the focus of a form label (`--form-floor`): @ref formAxis then names the axis whose
/// facet @ref label is read from, instead of the joined regime.
struct RegimeFocus
{
    std::string label;

    /// The form axis @ref label belongs to; empty means @ref label is a joined regime label.
    std::string formAxis;

    /// Numeric parameters a clause fixes to a constant (`seqlen_q == 1`).
    std::map<std::string, int64_t> pins;

    /// Categorical parameters a clause fixes to a value (`is_causal == true`). A combination
    /// holding another value cannot be in the regime, so it is not searched.
    std::map<std::string, ParameterValue> categoricalPins;

    /// Numeric parameters a clause sets equal to another (`heads_kv == heads`): dependent to
    /// source. The dependent is not searched; it is copied from its source.
    std::map<std::string, std::string> ties;
};

namespace detail
{

/// Which declared label each axis would take for the joined @p label, or nullopt when none
/// spells it. Tried rather than split on `_`, because a declared label may contain one.
inline std::optional<std::vector<std::string>>
    splitRegimeLabel(const std::vector<RegimeAxis>& axes, const std::string& label, size_t axis = 0)
{
    if(axis == axes.size())
    {
        return label.empty() ? std::optional<std::vector<std::string>>(std::vector<std::string>{})
                             : std::nullopt;
    }
    std::vector<std::string> options = axes[axis].labels;
    options.push_back(axes[axis].otherwise);
    for(const auto& option : options)
    {
        if(option.empty() || label.rfind(option, 0) != 0)
        {
            continue;
        }
        auto rest = label.substr(option.size());
        if(axis + 1 < axes.size())
        {
            if(rest.empty() || rest.front() != '_')
            {
                continue;
            }
            rest.erase(0, 1);
        }
        if(auto tail = splitRegimeLabel(axes, rest, axis + 1))
        {
            tail->insert(tail->begin(), option);
            return tail;
        }
    }
    return std::nullopt;
}

/// A declared constant as a parameter value, or nullopt for anything that is not one.
inline std::optional<ParameterValue> constantValue(const nlohmann::json& operand)
{
    if(operand.is_boolean())
    {
        return ParameterValue(operand.get<bool>());
    }
    if(operand.is_number_integer())
    {
        return ParameterValue(operand.get<int64_t>());
    }
    if(operand.is_number_float())
    {
        return ParameterValue(operand.get<double>());
    }
    if(operand.is_string() && queryReference(operand.get<std::string>()).empty())
    {
        return ParameterValue(operand.get<std::string>());
    }
    return std::nullopt;
}

inline bool isNumeric(const OperationMetadata& metadata, const std::string& name)
{
    const auto* parameter = metadata.find(name);
    return parameter != nullptr
           && (parameter->type == ParameterType::INT64
               || parameter->type == ParameterType::FLOAT64);
}

/// The equalities @p when asserts, folded into @p focus. Only `==` and a conjunction of them
/// are read; any other relation is left to the label check, which is exact where this is not.
inline void foldEqualities(const OperationMetadata& metadata,
                           const nlohmann::json& when,
                           RegimeFocus& focus)
{
    if(!when.is_object() || when.size() != 1)
    {
        return;
    }
    const auto entry = when.begin();
    const auto& op = entry.key();
    const auto& operands = entry.value();
    if(op == "and" && operands.is_array())
    {
        for(const auto& inner : operands)
        {
            foldEqualities(metadata, inner, focus);
        }
        return;
    }
    if(op != "==" || !operands.is_array() || operands.size() != 2)
    {
        return;
    }
    const auto reference = [](const nlohmann::json& operand) {
        return operand.is_string() ? queryReference(operand.get<std::string>()) : std::string();
    };
    const auto left = reference(operands[0]);
    const auto right = reference(operands[1]);
    if(left.empty() && right.empty())
    {
        return;
    }
    if(!left.empty() && !right.empty())
    {
        if(!isNumeric(metadata, left) || !isNumeric(metadata, right) || left == right)
        {
            return;
        }
        // The left operand is the dependent. A tie that would close a cycle or re-tie a fixed
        // parameter is dropped; the label check still enforces it.
        std::string source = right;
        for(auto hop = focus.ties.find(source); hop != focus.ties.end();
            hop = focus.ties.find(source))
        {
            source = hop->second;
        }
        if(source == left || focus.ties.count(left) > 0 || focus.pins.count(left) > 0)
        {
            return;
        }
        focus.ties[left] = right;
        return;
    }
    const auto& name = left.empty() ? right : left;
    const auto value = constantValue(left.empty() ? operands[0] : operands[1]);
    if(!value.has_value() || metadata.find(name) == nullptr)
    {
        return;
    }
    if(isNumeric(metadata, name))
    {
        if(const auto* integer = std::get_if<int64_t>(&*value))
        {
            focus.ties.erase(name);
            focus.pins[name] = *integer;
        }
        return;
    }
    focus.categoricalPins[name] = *value;
}

} // namespace detail

namespace detail
{

/// Folds into @p focus what @p axis's clause for @p label pins. Only a label named by exactly
/// one clause pins anything: several clauses are a disjunction, and `otherwise` implies only
/// negations.
inline void foldLabelClause(const OperationMetadata& metadata,
                            const RegimeAxis& axis,
                            const std::string& label,
                            RegimeFocus& focus)
{
    std::vector<size_t> clauses;
    for(size_t i = 0; i < axis.labels.size(); ++i)
    {
        if(axis.labels[i] == label)
        {
            clauses.push_back(i);
        }
    }
    if(clauses.size() == 1 && clauses.front() < axis.whens.size())
    {
        foldEqualities(metadata, axis.whens[clauses.front()], focus);
    }
}

} // namespace detail

/// @brief The focus for @p label under @p metadata's declared facets, or nullopt with @p error
/// set when no assignment of the declared labels spells it.
///
/// An impossible label is refused rather than searched, which would report it as saturated.
inline std::optional<RegimeFocus> compileRegimeFocus(const OperationMetadata& metadata,
                                                     const std::string& label,
                                                     std::string& error)
{
    const auto chosen = detail::splitRegimeLabel(metadata.regimeLabel, label);
    if(!chosen.has_value())
    {
        error = "'" + label + "' is not a regime " + metadata.operation
                + " declares: no assignment of its regime_label facets spells it";
        return std::nullopt;
    }
    RegimeFocus focus;
    focus.label = label;
    for(size_t axis = 0; axis < chosen->size(); ++axis)
    {
        detail::foldLabelClause(metadata, metadata.regimeLabel[axis], (*chosen)[axis], focus);
    }
    return focus;
}

/// @brief The focus for form @p label of @p axis under @p metadata's `form_label`, or nullopt
/// with @p error set when @p metadata declares no such axis or label.
inline std::optional<RegimeFocus> compileFormFocus(const OperationMetadata& metadata,
                                                   const std::string& axis,
                                                   const std::string& label,
                                                   std::string& error)
{
    const auto declared
        = std::find_if(metadata.formLabel.begin(),
                       metadata.formLabel.end(),
                       [&](const auto& candidate) { return candidate.name == axis; });
    if(declared == metadata.formLabel.end())
    {
        error = "'" + axis + "' is not a form axis " + metadata.operation + " declares";
        return std::nullopt;
    }
    if(label != declared->otherwise
       && std::find(declared->labels.begin(), declared->labels.end(), label)
              == declared->labels.end())
    {
        error
            = "'" + label + "' is not a label of form axis '" + axis + "' of " + metadata.operation;
        return std::nullopt;
    }
    RegimeFocus focus;
    focus.label = label;
    focus.formAxis = axis;
    detail::foldLabelClause(metadata, *declared, label, focus);
    return focus;
}

/// @brief Every label @p metadata's regime facets can spell: each facet's declared labels and its
/// `otherwise`, crossed in declaration order and joined as `regimeLabel` joins them.
///
/// A label may still name nothing the engine serves or a constraint admits; a focused search
/// reports that as a shortfall.
inline std::vector<std::string> declaredRegimeLabels(const OperationMetadata& metadata)
{
    std::vector<std::string> joined;
    if(metadata.regimeLabel.empty())
    {
        return joined;
    }
    joined.emplace_back();
    for(const auto& axis : metadata.regimeLabel)
    {
        std::vector<std::string> options;
        options.reserve(axis.labels.size() + 1);
        for(const auto& label : axis.labels)
        {
            if(std::find(options.begin(), options.end(), label) == options.end())
            {
                options.push_back(label);
            }
        }
        if(!axis.otherwise.empty()
           && std::find(options.begin(), options.end(), axis.otherwise) == options.end())
        {
            options.push_back(axis.otherwise);
        }
        std::vector<std::string> next;
        next.reserve(joined.size() * options.size());
        for(const auto& prefix : joined)
        {
            for(const auto& option : options)
            {
                if(prefix.empty())
                {
                    next.push_back(option);
                    continue;
                }
                std::string label = prefix;
                label += '_';
                label += option;
                next.push_back(std::move(label));
            }
        }
        joined = std::move(next);
    }
    return joined;
}

/// @brief A focus per regime @p metadata spells that @p quotas does not already name, for
/// `--regime-floor`. A label no assignment can satisfy is left out rather than refused.
inline std::map<std::string, RegimeFocus> regimeFloors(const OperationMetadata& metadata,
                                                       const std::map<std::string, int64_t>& quotas)
{
    std::map<std::string, RegimeFocus> floors;
    for(const auto& regime : declaredRegimeLabels(metadata))
    {
        if(quotas.count(regime) > 0)
        {
            continue;
        }
        std::string error;
        auto focus = compileRegimeFocus(metadata, regime, error);
        if(focus.has_value())
        {
            floors.emplace(regime, std::move(*focus));
        }
    }
    return floors;
}

/// @brief A focus per label of every form axis @p metadata declares, keyed `<axis>:<label>` (see
/// formQuotaKey), for `--form-floor`. Each axis's declared labels and its `otherwise`; a label
/// that compiles to nothing is left out rather than refused, as regimeFloors leaves one out.
inline std::map<std::string, RegimeFocus> formFloors(const OperationMetadata& metadata)
{
    std::map<std::string, RegimeFocus> floors;
    for(const auto& axis : metadata.formLabel)
    {
        std::vector<std::string> options = axis.labels;
        options.push_back(axis.otherwise);
        for(const auto& label : options)
        {
            std::string error;
            auto focus = compileFormFocus(metadata, axis.name, label, error);
            if(focus.has_value())
            {
                floors.emplace(formQuotaKey(axis.name, label), std::move(*focus));
            }
        }
    }
    return floors;
}

/// @brief What a focused search delivered for one regime.
struct RegimeSearchResult
{
    std::vector<ProblemPoint> problems;

    /// The regime is shown to hold no more problems than were found: the focus enumerated every
    /// candidate, every combination's categorical values leave it empty, or the declared
    /// constraints refuse every proposal in it. A search that only stopped, because a probe
    /// found nothing or doubling its budget added nothing, shows nothing of an engine or a
    /// region a walk reaches rarely, and leaves this false: the regime was not reached.
    bool saturated = false;

    /// A combination stopped at the budget limit while still finding points. More exist.
    bool searchCapped = false;

    /// Engine queries made: candidates that reached @p admits.
    int64_t queries = 0;

    /// The search stopped because ExplorationRequest::focusQueryLimit was spent. Like
    /// @ref searchCapped this is no proof of saturation, but unlike it this says nothing of
    /// whether the walk was still finding points.
    bool queryLimitReached = false;

    /// Candidates proposed and labelled, and how many landed in the regime. A low ratio means
    /// the focus compiled too little of the declaration.
    int64_t proposed = 0;
    int64_t inRegime = 0;
    /// In the regime and inside the declared constraints. Zero with `inRegime` above zero means
    /// the declaration itself excludes the regime: no engine was ever asked.
    int64_t admissible = 0;
};

namespace detail
{

/// The label @p point carries for @p focus: its form axis's facet, or the joined regime label.
inline std::string focusedLabel(const OperationMetadata& metadata,
                                const RegimeFocus& focus,
                                const ProblemPoint& point)
{
    if(focus.formAxis.empty())
    {
        return regimeLabel(metadata, point);
    }
    for(auto& facet : regimeFacets(metadata.formLabel, point))
    {
        if(facet.first == focus.formAxis)
        {
            return std::move(facet.second);
        }
    }
    return {};
}

} // namespace detail

/// @brief Up to @p wanted problems in @p focus's regime that @p admits accepts, none of them
/// @p held.
///
/// Walks the parameters the focus leaves free, seeded by @p anchors (served points in any
/// regime) projected onto them. Grows like `exploreProblemSpace`, stopping at the growth limit
/// or, short of the want, saturated only with a proof (RegimeSearchResult::saturated); the two
/// are reported apart.
inline RegimeSearchResult exploreRegime(const OperationMetadata& metadata,
                                        const RegimeFocus& focus,
                                        const ExplorationRequest& request,
                                        int64_t wanted,
                                        const ProblemOracle& admits,
                                        const ProblemOracle& held,
                                        const std::vector<ProblemPoint>& anchors)
{
    RegimeSearchResult outcome;
    if(wanted <= 0)
    {
        return outcome;
    }

    const auto window = detail::numericWindow(metadata, request);
    std::vector<ShapeDimension> free;
    for(const auto& dimension : window)
    {
        if(focus.pins.count(dimension.name) == 0 && focus.ties.count(dimension.name) == 0)
        {
            free.push_back(dimension);
        }
    }

    size_t totalCombinations = 0;
    size_t constraintEmpty = 0;
    std::vector<ProblemPoint> combinations;
    for(auto& combination : detail::categoricalCombinations(
            metadata.parameters,
            request.maxCombinations,
            request.seed,
            totalCombinations,
            [&metadata](const ProblemPoint& candidate) {
                return !detail::excludedByCategoricals(metadata, candidate);
            },
            request.keep,
            &constraintEmpty))
    {
        bool matches = true;
        for(const auto& [name, value] : focus.categoricalPins)
        {
            const auto found = combination.find(name);
            matches = matches && found != combination.end() && found->second == value;
        }
        if(matches)
        {
            combinations.push_back(std::move(combination));
        }
    }
    // Only combinations some anchor shows are served; a declined dtype would burn a whole
    // budget again. With no anchors, every combination is tried.
    std::vector<ProblemPoint> served;
    for(const auto& combination : combinations)
    {
        const bool anchored = std::any_of(anchors.begin(), anchors.end(), [&](const auto& point) {
            return std::all_of(combination.begin(), combination.end(), [&](const auto& value) {
                const auto found = point.find(value.first);
                return found != point.end() && found->second == value.second;
            });
        });
        if(anchored)
        {
            served.push_back(combination);
        }
    }
    if(served.empty())
    {
        served = combinations;
    }
    if(served.empty())
    {
        // Past the bound the sample holds only combinations that can hold a problem, so a keep
        // the declared constraints empty entirely leaves no lane: that is a proof too.
        outcome.saturated = totalCombinations > 0 && constraintEmpty == totalCombinations;
        return outcome;
    }

    struct FocusDivisorGroup
    {
        size_t freeIndex;
        std::vector<std::string> divisors;
    };
    std::vector<FocusDivisorGroup> focusDivisors;
    for(const auto& [dividend, divisor] : metadata.parameterDivisors)
    {
        for(size_t i = 0; i < free.size(); ++i)
        {
            if(free[i].name != dividend)
            {
                continue;
            }
            const auto existing
                = std::find_if(focusDivisors.begin(),
                               focusDivisors.end(),
                               [i](const FocusDivisorGroup& g) { return g.freeIndex == i; });
            if(existing == focusDivisors.end())
            {
                focusDivisors.push_back({i, {divisor}});
            }
            else if(std::find(existing->divisors.begin(), existing->divisors.end(), divisor)
                    == existing->divisors.end())
            {
                existing->divisors.push_back(divisor);
            }
            break;
        }
    }

    const auto applyTies = [&](ProblemPoint& point) {
        // Resolved in as many passes as there are ties, so a chain (a := b := c) settles
        // whatever order the map iterates in.
        for(size_t pass = 0; pass < focus.ties.size(); ++pass)
        {
            for(const auto& [dependent, source] : focus.ties)
            {
                const auto found = point.find(source);
                if(found != point.end())
                {
                    point[dependent] = found->second;
                }
            }
        }
    };

    const auto complete = [&](const ProblemPoint& categorical, const Shape& shape) {
        auto point = categorical;
        for(size_t i = 0; i < free.size(); ++i)
        {
            point[free[i].name] = shape[i];
        }
        for(const auto& [name, value] : focus.pins)
        {
            point[name] = value;
        }
        applyTies(point);
        // Snap free parameters constrained by `dividend % divisor == 0` onto multiples of the
        // lcm of their declared step and all positive divisors within their search bounds so
        // unanchored grouped/GQA regimes do not reject nearly every log-uniform draw.
        for(size_t pass = 0; pass < focusDivisors.size(); ++pass)
        {
            for(const auto& group : focusDivisors)
            {
                const auto& dimension = free[group.freeIndex];
                const auto dividend = detail::integerAt(point, dimension.name);
                if(!dividend.has_value())
                {
                    continue;
                }
                int64_t effectiveStep = dimension.step;
                bool overflowed = false;
                for(const auto& divisorName : group.divisors)
                {
                    const auto divisor = detail::integerAt(point, divisorName);
                    if(divisor.has_value() && *divisor > 1)
                    {
                        const auto nextStep = detail::safeLcm(effectiveStep, *divisor);
                        if(!nextStep.has_value())
                        {
                            overflowed = true;
                            break;
                        }
                        effectiveStep = *nextStep;
                    }
                }
                if(overflowed || effectiveStep <= 1)
                {
                    continue;
                }
                const auto snapped
                    = detail::snapToStep(*dividend, effectiveStep, dimension.low, dimension.high);
                if(snapped >= dimension.low && snapped <= dimension.high
                   && snapped % effectiveStep == 0)
                {
                    point[dimension.name] = snapped;
                }
            }
        }
        if(!focusDivisors.empty() && !focus.ties.empty())
        {
            applyTies(point);
        }
        return point;
    };
    const auto project = [&](const ProblemPoint& point) {
        Shape shape;
        shape.reserve(free.size());
        for(const auto& dimension : free)
        {
            const auto value = detail::integerAt(point, dimension.name).value_or(dimension.low);
            shape.push_back(std::clamp(value, dimension.low, dimension.high));
        }
        return shape;
    };

    // A limit of 0 never runs out. Once spent, the engine is not asked again: candidates are
    // refused unmemoized, and every probe, run and doubling still to come is skipped.
    const auto spent = [&]() {
        return request.focusQueryLimit > 0 && outcome.queries >= request.focusQueryLimit;
    };

    std::set<std::string> taken;
    if(free.empty())
    {
        // Everything numeric is pinned or tied: one candidate per combination.
        for(const auto& categorical : served)
        {
            const auto point = complete(categorical, Shape{});
            ++outcome.proposed;
            if(detail::focusedLabel(metadata, focus, point) == focus.label)
            {
                ++outcome.inRegime;
                if(!detail::satisfiesConstraints(metadata, point))
                {
                    continue;
                }
                if(spent())
                {
                    outcome.queryLimitReached = true;
                    break;
                }
                ++outcome.queries;
                if(admits(point) && !(held && held(point))
                   && taken.insert(detail::describe(point)).second)
                {
                    outcome.problems.push_back(point);
                }
            }
        }
        outcome.saturated
            = static_cast<int64_t>(outcome.problems.size()) < wanted && !outcome.queryLimitReached;
        return outcome;
    }

    // One lane per combination, kept across rounds. The memo lets a longer walk that retraces
    // a shorter one reuse answers instead of querying the engine again.
    struct Lane
    {
        ProblemPoint categorical;
        FeasibleSetRequest search;
        std::map<Shape, bool> memo;
        std::vector<ProblemPoint> fresh;
        int64_t held = 0;
        /// Cells the last search returned, and the distinct points it observed.
        int64_t cells = 0;
        int64_t reached = 0;
        bool saturated = false;
        /// The categorical values leave the lane empty (excludedByCategoricals): it holds
        /// nothing, which a search that merely stopped does not show.
        bool excluded = false;
        bool capped = false;
        /// Probed already; the weighted search probes a lane when it first has a share to grow.
        bool probed = false;
    };
    std::vector<Lane> lanes(served.size());

    std::vector<std::string> names;
    names.reserve(window.size());
    for(const auto& dimension : window)
    {
        names.push_back(dimension.name);
    }
    size_t skeletonTotal = 0;
    const auto skeleton
        = detail::regimeSkeleton(metadata, window, names, request.maxSkeleton, skeletonTotal);

    for(size_t index = 0; index < lanes.size(); ++index)
    {
        auto& lane = lanes[index];
        lane.categorical = served[index];
        lane.search.dimensions = free;
        lane.search.oracleBudget = request.budgetPerCombination;
        lane.search.restarts = request.restarts;
        lane.search.stepsPerStart = request.stepsPerStart;
        // Offset from the first pass's seeds so the focus does not retrace the walk that missed
        // this regime; still deterministic in `seed`.
        lane.search.seed = request.seed + 0x5eed + index;
        for(const auto& anchor : anchors)
        {
            const bool here = std::all_of(
                lane.categorical.begin(), lane.categorical.end(), [&](const auto& value) {
                    const auto found = anchor.find(value.first);
                    return found != anchor.end() && found->second == value.second;
                });
            if(here)
            {
                lane.search.seeds.push_back(project(anchor));
            }
        }
        for(const auto& shape : skeleton)
        {
            ProblemPoint point = lane.categorical;
            for(size_t i = 0; i < names.size(); ++i)
            {
                point[names[i]] = shape[i];
            }
            lane.search.seeds.push_back(project(point));
        }
    }

    const auto total = [&lanes]() {
        int64_t sum = 0;
        for(const auto& lane : lanes)
        {
            sum += static_cast<int64_t>(lane.fresh.size());
        }
        return sum;
    };

    // Told after each lane search and, while one runs, whenever a report falls due.
    detail::ProgressReporter reporter(request);
    const auto report = [&]() {
        // Named as the quota it fills is keyed.
        reporter.tell(SearchProgress{"focus "
                                         + (focus.formAxis.empty()
                                                ? focus.label
                                                : formQuotaKey(focus.formAxis, focus.label)),
                                     total(),
                                     wanted,
                                     "problems",
                                     outcome.queries});
    };

    const auto run = [&](Lane& lane) {
        const ShapeOracle oracle = [&](const Shape& shape) {
            if(reporter.due())
            {
                report();
            }
            const auto point = complete(lane.categorical, shape);
            const auto canonical = focusDivisors.empty() ? shape : project(point);
            const auto known = lane.memo.find(canonical);
            if(known != lane.memo.end())
            {
                return known->second;
            }
            // Refused without labelling or memoizing: the engine was not asked, and the walk
            // spends the rest of its budget on calls that cost nothing.
            if(spent())
            {
                outcome.queryLimitReached = true;
                return false;
            }
            ++outcome.proposed;
            bool verdict = false;
            if(detail::focusedLabel(metadata, focus, point) == focus.label)
            {
                ++outcome.inRegime;
                if(detail::satisfiesConstraints(metadata, point))
                {
                    ++outcome.admissible;
                    ++outcome.queries;
                    verdict = admits(point);
                }
            }
            lane.memo.emplace(canonical, verdict);
            return verdict;
        };
        // Held points (and shapes that collapse onto an already-kept canonical point under
        // divisor snapping) come back from the search and are set aside, so the target includes
        // them.
        lane.search.targetCount += lane.held;
        const auto found = buildFeasibleShapeSet(oracle, lane.search);
        lane.search.targetCount -= lane.held;
        lane.cells = static_cast<int64_t>(found.shapes.size());
        lane.fresh.clear();
        lane.held = 0;
        std::set<Shape> laneSeen;
        for(const auto& shape : found.shapes)
        {
            auto point = complete(lane.categorical, shape);
            if(!focusDivisors.empty() && !laneSeen.insert(project(point)).second)
            {
                ++lane.held;
                continue;
            }
            if(held && held(point))
            {
                ++lane.held;
                continue;
            }
            lane.fresh.push_back(std::move(point));
        }
        report();
        return found.stats.distinct;
    };

    // Probe a lane at the first pass's probe budget, as the main search does: a combination the
    // engine does not serve in this regime is set aside before it is given the full budget and
    // its doublings. The memo keeps the probe's answers for the lanes that go on.
    const auto probe = [&](Lane& lane) {
        lane.probed = true;
        if(request.probeBudget < request.budgetPerCombination)
        {
            lane.search.oracleBudget = request.probeBudget;
            lane.search.targetCount = 1;
            lane.reached = run(lane);
            lane.search.oracleBudget = request.budgetPerCombination;
            // A probe the query limit cut short shows nothing about the lane.
            if(lane.cells == 0 && !outcome.queryLimitReached)
            {
                lane.saturated = true;
            }
        }
    };

    // Unweighted, every lane is probed up front and the need is split evenly. Weighted (864 lanes
    // for SDPA), the need is split by combination size over every open lane, as apportion
    // splits it (the rounded-up units drawn in the order of a seeded hash, not by position), and
    // only a lane that receives a share is probed and run: at most `need` lanes, however many
    // are declared, and a share each way that keeps the realised share of every value at its
    // weight. A lane that declines hands its share back, and the next round splits what is still
    // missing.
    const bool weighted = detail::anyWeighted(metadata.parameters);
    const auto sizes = detail::combinationSizes(metadata, served);
    // The regime is part of the key seed: otherwise every regime draws its lanes in the same
    // order, and a sparse regime is built from the same few lanes each time (or fails the same
    // way for all of them).
    uint64_t labelHash = 0xcbf29ce484222325ULL; // FNV-1a
    for(const auto character : focus.label)
    {
        labelHash = (labelHash ^ static_cast<unsigned char>(character)) * 0x100000001b3ULL;
    }
    std::vector<uint64_t> tieKeys(lanes.size());
    for(size_t i = 0; i < lanes.size(); ++i)
    {
        tieKeys[i] = detail::tieKey(request.seed ^ labelHash, i);
        // A lane its categorical values leave empty is never tried, and is not an untried lane
        // a saturated regime could be hiding.
        if(sizes[i] <= 0.0)
        {
            lanes[i].excluded = true;
            lanes[i].saturated = true;
        }
    }
    if(!weighted)
    {
        for(auto& lane : lanes)
        {
            if(outcome.queryLimitReached)
            {
                break;
            }
            if(!lane.saturated)
            {
                probe(lane);
            }
        }
    }

    // Split what is still wanted over the lanes not yet spent, so a combination that cannot
    // serve the regime hands its share to those that can.
    while(true)
    {
        const auto need = wanted - total();
        std::vector<Lane*> open;
        std::vector<double> openSizes;
        std::vector<uint64_t> openKeys;
        for(size_t i = 0; i < lanes.size(); ++i)
        {
            auto& lane = lanes[i];
            if(!lane.saturated && !lane.capped)
            {
                open.push_back(&lane);
                openSizes.push_back(sizes[i]);
                openKeys.push_back(tieKeys[i]);
            }
        }
        if(need <= 0 || open.empty() || outcome.queryLimitReached)
        {
            break;
        }
        const auto shares = detail::splitNeed(need, weighted, openSizes, openKeys);
        for(size_t slot = 0; slot < open.size() && !outcome.queryLimitReached; ++slot)
        {
            auto* lane = open[slot];
            const auto share = shares[slot];
            if(share == 0)
            {
                continue;
            }
            if(!lane->probed)
            {
                probe(*lane);
                if(lane->saturated || outcome.queryLimitReached)
                {
                    continue;
                }
            }
            const auto target = static_cast<int64_t>(lane->fresh.size()) + share;
            lane->search.targetCount = target;
            // Run at the current budget first (a larger target re-tessellates existing
            // observations), then double while new points keep appearing.
            lane->reached = run(*lane);
            while(!outcome.queryLimitReached && static_cast<int64_t>(lane->fresh.size()) < target)
            {
                if(lane->cells < lane->reached)
                {
                    // Selection, not search, was the limit: held points took some cells. Ask
                    // for more cells over the same observations before spending more budget.
                    const auto cellsBefore = lane->cells;
                    const auto fresh = static_cast<int64_t>(lane->fresh.size());
                    const auto deficit = target - fresh;
                    const auto extra
                        = fresh > 0 ? (deficit * cellsBefore + fresh - 1) / fresh : lane->reached;
                    // run() pads the request by the held count it last saw.
                    lane->search.targetCount
                        = std::min(cellsBefore + extra, lane->reached) - lane->held;
                    lane->reached = run(*lane);
                    if(lane->cells > cellsBefore || outcome.queryLimitReached)
                    {
                        continue;
                    }
                }
                if(lane->search.oracleBudget
                   >= request.budgetPerCombination * request.budgetGrowthLimit)
                {
                    lane->capped = true;
                    break;
                }
                const auto before = lane->reached;
                lane->search.oracleBudget *= 2;
                lane->search.stepsPerStart *= 2;
                lane->reached = run(*lane);
                // A doubling the query limit cut short shows nothing about the lane.
                if(outcome.queryLimitReached)
                {
                    break;
                }
                if(lane->reached <= before)
                {
                    lane->saturated = true;
                    break;
                }
            }
        }
    }

    for(auto& lane : lanes)
    {
        outcome.searchCapped = outcome.searchCapped || lane.capped;
        for(auto& point : lane.fresh)
        {
            if(taken.insert(detail::describe(point)).second)
            {
                outcome.problems.push_back(std::move(point));
            }
        }
    }
    // Short of the want, saturated only on a proof: no lane can hold anything, or the declared
    // constraints refuse every proposal in the regime. A lane whose search stopped is no proof.
    const bool shown
        = std::all_of(lanes.begin(), lanes.end(), [](const Lane& lane) { return lane.excluded; })
          || (outcome.inRegime > 0 && outcome.admissible == 0);
    outcome.saturated = static_cast<int64_t>(outcome.problems.size()) < wanted
                        && !outcome.searchCapped && !outcome.queryLimitReached && shown;
    return outcome;
}

} // namespace hipdnn_corpus_gen
