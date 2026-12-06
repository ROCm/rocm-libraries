// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/ShapesGenerator.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

#include "model-runner/CaseScope.hpp"
#include "model-runner/SplitMix64.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/CoverageSpace.hpp"
#include "model-runner/detail/ShapesView.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

constexpr std::size_t TIERS = TIER_NAMES.size();
constexpr std::size_t LAST_TIER = TIERS - 1;
constexpr std::uint64_t WALK_ATTEMPTS = 1000000;

using Value = std::vector<Assignment>;

std::size_t idx(int i)
{
    return static_cast<std::size_t>(i);
}

bool fits(std::int64_t cost, std::uint64_t limit)
{
    return cost < 0 || static_cast<std::uint64_t>(cost) <= limit;
}

bool holds(const Case& c, const Value& value)
{
    return std::all_of(value.begin(), value.end(), [&](const Assignment& a) {
        return c[idx(a.first)] == a.second;
    });
}

Value joined(const Value& a, const Value& b)
{
    Value out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

// Applies the assignments when every axis keeps its held state, every child keeps its held
// state, and no rule that names a changed axis breaks.
bool apply(const Model& m, Case& c, const Value& value)
{
    Case next = c;
    for(const auto& [axis, v] : value)
    {
        const int old = c[idx(axis)];
        if((old == INACTIVE) != (v == INACTIVE))
        {
            return false;
        }
        for(const int child : m.children[idx(axis)])
        {
            const std::vector<bool>& activating = m.axes[idx(child)].activatingParentValues;
            if(v != INACTIVE && activating[idx(old)] != activating[idx(v)])
            {
                return false;
            }
        }
        next[idx(axis)] = v;
    }
    for(const auto& assignment : value)
    {
        if(!rulesOfAxisHold(m, next, assignment.first))
        {
            return false;
        }
    }
    c = std::move(next);
    return true;
}

// The cost state of one item of the value step or the group step.
struct StepItem
{
    // The smallest cost of the item's case after a shrink that did not fit; 0 before.
    std::uint64_t minCost = 0;
    // The cost of the item's case before the shrink; 0 before the first build.
    std::int64_t rawCost = 0;
    // The ceiling under which the item last got its case; 0 before.
    std::uint64_t ceiling = 0;
    bool done = false;
};

struct ValueItem
{
    std::size_t pass = 0;
    // The index of the setting in the span's shape settings, or -1 for the context alone.
    int setting = -1;
    std::size_t value = 0;
    StepItem step;
};

// One case of a shape group: the group values and one value of each pair_with setting.
struct GroupCase
{
    std::size_t group = 0;
    Value fixed;
    // The pair_with values, as setting=value, that this case is the first to hold.
    std::vector<std::string> items;
    StepItem step;
};

struct Pass
{
    std::string setting;
    std::string value;
    Value context;
    std::uint64_t cases = 0;
};

// The state of the tiers that share one set of settings.
struct Span
{
    Span(Model shapes, const Case& base, std::size_t first)
        : view(std::move(shapes))
        , builder(view, base)
        , lastTier(first)
    {
        std::vector<std::size_t> counts;
        for(std::size_t s = 0; s < view.settingAxes.size(); ++s)
        {
            const int axis = view.settingAxes[s][0];
            if(std::find(view.shapeAxes.begin(), view.shapeAxes.end(), axis)
               != view.shapeAxes.end())
            {
                settings.push_back(static_cast<int>(s));
                values.push_back(settingValues(view, base, static_cast<int>(s)));
                counts.push_back(values.back().size());
            }
        }
        pairs = std::make_unique<PairSpace>(counts);
        state.assign(pairs->size(), 0);
        covered.assign(pairs->size(), false);
        minCost.assign(pairs->size(), 0);
        rawCost.assign(pairs->size(), 0);
        ceiling.assign(pairs->size(), 0);
        for(const auto& b : pairs->blocks())
        {
            for(std::uint64_t at = 0; at < b.size; ++at)
            {
                const auto v = pairs->decode(b, at);
                const Value fixed = joined(values[b.dims[0]][v[0]], values[b.dims[1]][v[1]]);
                Case c;
                if(builder.buildWithRetries(fixed, BuildLimits{}, 4, c))
                {
                    state[b.offset + at] = 1;
                    rawCost[b.offset + at] = caseCost(view, c);
                }
            }
        }
        addItems(base);
        addGroupCases();
    }

    // The axis ids of the setting, joined by "+".
    std::string settingName(std::size_t k) const
    {
        std::string out;
        for(const int axis : view.settingAxes[idx(settings[k])])
        {
            out += (out.empty() ? "" : "+") + view.axes[idx(axis)].id;
        }
        return out;
    }

    std::string valueName(const Value& value) const
    {
        std::string out;
        for(const auto& [axis, v] : value)
        {
            out += (out.empty() ? "" : "+")
                   + (v == INACTIVE ? std::string("-") : view.axes[idx(axis)].values[idx(v)].id);
        }
        return out;
    }

    // The index of the value of each setting that the case holds, or -1.
    std::vector<int> valueIndices(const Case& c) const
    {
        std::vector<int> out(settings.size(), -1);
        for(std::size_t k = 0; k < settings.size(); ++k)
        {
            for(std::size_t i = 0; i < values[k].size() && out[k] < 0; ++i)
            {
                out[k] = holds(c, values[k][i]) ? static_cast<int>(i) : -1;
            }
        }
        return out;
    }

    std::uint64_t pairIndex(std::size_t k1, int v1, std::size_t k2, int v2) const
    {
        return k1 < k2 ? pairs->index({k1, k2}, {idx(v1), idx(v2)})
                       : pairs->index({k2, k1}, {idx(v2), idx(v1)});
    }

    bool open(std::size_t k1, int v1, std::size_t k2, int v2) const
    {
        const std::uint64_t i = pairIndex(k1, v1, k2, v2);
        return state[i] == 1 && !covered[i];
    }

    // Marks the pairs of the case covered. A pair covered for the first time takes `limit` as
    // the ceiling it was served under.
    void cover(const std::vector<int>& indices, std::uint64_t limit)
    {
        for(std::size_t a = 0; a < indices.size(); ++a)
        {
            for(std::size_t b = a + 1; b < indices.size(); ++b)
            {
                if(indices[a] >= 0 && indices[b] >= 0)
                {
                    const std::uint64_t i = pairIndex(a, indices[a], b, indices[b]);
                    state[i] = 1;
                    covered[i] = true;
                    ceiling[i] = ceiling[i] == 0 ? limit : ceiling[i];
                }
            }
        }
    }

    // Axes of the assignments and every ancestor of them.
    std::vector<bool> lockedAxes(const Value& fixed) const
    {
        std::vector<bool> locked(view.axes.size(), false);
        for(const auto& assignment : fixed)
        {
            for(int a = assignment.first; a >= 0; a = view.axes[idx(a)].parent)
            {
                locked[idx(a)] = true;
            }
        }
        return locked;
    }

    bool settingLocked(std::size_t k, const std::vector<bool>& locked) const
    {
        const std::vector<int>& members = view.settingAxes[idx(settings[k])];
        return std::any_of(members.begin(), members.end(), [&](int a) { return locked[idx(a)]; });
    }

    // Lowers the cost with changes of the unlocked settings until it is at most `limit`.
    std::int64_t shrink(Case& c, const std::vector<bool>& locked, std::uint64_t limit) const
    {
        std::int64_t cost = caseCost(view, c);
        for(bool changed = true; changed && !fits(cost, limit);)
        {
            changed = false;
            for(std::size_t k = 0; k < settings.size() && !fits(cost, limit); ++k)
            {
                if(settingLocked(k, locked))
                {
                    continue;
                }
                for(const Value& value : values[k])
                {
                    Case next = c;
                    if(!apply(view, next, value))
                    {
                        continue;
                    }
                    const std::int64_t nextCost = caseCost(view, next);
                    if(nextCost < cost)
                    {
                        c = std::move(next);
                        cost = nextCost;
                        changed = true;
                        if(fits(cost, limit))
                        {
                            break;
                        }
                    }
                }
            }
            if(!changed && !fits(cost, limit))
            {
                changed = shrinkTwo(c, locked, cost);
            }
        }
        return cost;
    }

    // Takes the cheapest change of two unlocked settings together if it lowers the cost. A rule
    // can forbid each of the two changes alone and allow both together.
    bool shrinkTwo(Case& c, const std::vector<bool>& locked, std::int64_t& cost) const
    {
        Case best;
        std::int64_t bestCost = cost;
        for(std::size_t k1 = 0; k1 < settings.size(); ++k1)
        {
            for(std::size_t k2 = k1 + 1; k2 < settings.size(); ++k2)
            {
                if(settingLocked(k1, locked) || settingLocked(k2, locked))
                {
                    continue;
                }
                for(const Value& first : values[k1])
                {
                    for(const Value& second : values[k2])
                    {
                        Case next = c;
                        if(!apply(view, next, joined(first, second)))
                        {
                            continue;
                        }
                        const std::int64_t nextCost = caseCost(view, next);
                        if(nextCost < bestCost)
                        {
                            best = std::move(next);
                            bestCost = nextCost;
                        }
                    }
                }
            }
        }
        if(bestCost >= cost)
        {
            return false;
        }
        c = std::move(best);
        cost = bestCost;
        return true;
    }

    // Each unlocked setting takes the value that covers the most open pairs within the limit.
    // Among values with equal gains, the first in an order drawn from the seed, the position and
    // the setting wins.
    void extend(Case& c,
                std::vector<int>& indices,
                const std::vector<bool>& locked,
                std::uint64_t limit,
                std::uint64_t seed,
                std::uint64_t position) const
    {
        for(std::size_t k = 0; k < settings.size(); ++k)
        {
            if(indices[k] < 0 || settingLocked(k, locked))
            {
                continue;
            }
            const int old = indices[k];
            long bestGain = 0;
            int best = old;
            Case bestCase;
            std::vector<std::size_t> order(values[k].size());
            std::iota(order.begin(), order.end(), std::size_t{0});
            SplitMix64 rng(splitMix64(splitMix64(seed + splitMix64(position)) + k));
            for(std::size_t i = order.size(); i > 1; --i)
            {
                std::swap(order[i - 1], order[rng.below(i)]);
            }
            for(const std::size_t w : order)
            {
                const int value = static_cast<int>(w);
                long gain = 0;
                for(std::size_t b = 0; b < settings.size(); ++b)
                {
                    if(b != k && indices[b] >= 0)
                    {
                        gain += open(k, value, b, indices[b]) ? 1 : 0;
                        gain -= open(k, old, b, indices[b]) ? 1 : 0;
                    }
                }
                if(gain <= bestGain)
                {
                    continue;
                }
                Case next = c;
                if(apply(view, next, values[k][w]) && fits(caseCost(view, next), limit))
                {
                    bestGain = gain;
                    best = value;
                    bestCase = std::move(next);
                }
            }
            if(best != old)
            {
                c = std::move(bestCase);
                indices[k] = best;
            }
        }
    }

    // One value of each setting, drawn uniformly. A one-axis child setting whose parent value
    // does not hold it is left out.
    Value walkDraw(SplitMix64& rng) const
    {
        Case drawn = builder.base();
        std::vector<const Value*> picked;
        for(const std::vector<Value>& options : values)
        {
            if(options.empty())
            {
                continue;
            }
            const Value& value = options[rng.below(options.size())];
            for(const auto& [axis, v] : value)
            {
                drawn[idx(axis)] = v;
            }
            picked.push_back(&value);
        }
        Value fixed;
        for(const Value* value : picked)
        {
            if(value->size() == 1)
            {
                const Axis& axis = view.axes[idx(value->front().first)];
                if(axis.parent >= 0
                   && (drawn[idx(axis.parent)] == INACTIVE
                       || !axis.activatingParentValues[idx(drawn[idx(axis.parent)])]))
                {
                    drawn[idx(value->front().first)] = INACTIVE;
                    continue;
                }
            }
            fixed.insert(fixed.end(), value->begin(), value->end());
        }
        return fixed;
    }

    void addItems(const Case& base)
    {
        std::vector<int> contexts;
        for(const int s : contextSettings(view))
        {
            contexts.push_back(static_cast<int>(std::find(settings.begin(), settings.end(), s)
                                                - settings.begin()));
        }
        if(contexts.empty())
        {
            passes.push_back({"none", "", {}, 0});
            addPassItems(base, contexts, false);
            return;
        }
        for(const int k : contexts)
        {
            const auto rank = [&](std::size_t i) {
                if(holds(base, values[idx(k)][i]))
                {
                    return 0;
                }
                int level = 1;
                for(const auto& [axis, v] : values[idx(k)][i])
                {
                    if(v != INACTIVE)
                    {
                        level = std::max(
                            level, 1 + static_cast<int>(view.axes[idx(axis)].values[idx(v)].usage));
                    }
                }
                return level;
            };
            for(int level = 0; level <= 1 + static_cast<int>(Usage::Fringe); ++level)
            {
                for(std::size_t i = 0; i < values[idx(k)].size(); ++i)
                {
                    const Value& context = values[idx(k)][i];
                    if(rank(i) == level)
                    {
                        passes.push_back({settingName(idx(k)), valueName(context), context, 0});
                        addPassItems(base, contexts, level > 0);
                    }
                }
            }
        }
    }

    void addPassItems(const Case& base, const std::vector<int>& contexts, bool alone)
    {
        const std::size_t pass = passes.size() - 1;
        if(alone)
        {
            items.push_back({pass, -1, 0, {}});
        }
        for(std::size_t k = 0; k < settings.size(); ++k)
        {
            if(std::find(contexts.begin(), contexts.end(), static_cast<int>(k)) != contexts.end())
            {
                continue;
            }
            for(std::size_t i = 0; i < values[k].size(); ++i)
            {
                if(!holds(base, values[k][i]))
                {
                    items.push_back({pass, static_cast<int>(k), i, {}});
                }
            }
        }
    }

    // For each group in file order, cases until each admissible pair_with value has one. Each case
    // takes, per setting, its first value without a case, else its first admissible value. A group
    // whose values the view kills or that builds no case is left out.
    void addGroupCases()
    {
        for(std::size_t g = 0; g < view.shapeGroups.size(); ++g)
        {
            const Value& groupValues = view.shapeGroups[g].values;
            Case c;
            if(std::any_of(
                   groupValues.begin(),
                   groupValues.end(),
                   [&](const Assignment& a) { return view.dead[idx(a.first)][idx(a.second)]; })
               || !builder.buildWithRetries(groupValues, BuildLimits{}, 4, c))
            {
                continue;
            }
            ++groups;
            std::vector<std::vector<int>> admissible;
            for(const auto& [axis, picked] : view.shapeGroupPairs)
            {
                admissible.emplace_back();
                for(const int v : picked)
                {
                    if(!view.dead[idx(axis)][idx(v)]
                       && builder.buildWithRetries(
                           joined(groupValues, {{axis, v}}), BuildLimits{}, 4, c))
                    {
                        admissible.back().push_back(v);
                    }
                }
            }
            std::vector<std::vector<bool>> served;
            for(const std::vector<int>& list : admissible)
            {
                served.emplace_back(list.size(), false);
            }
            for(;;)
            {
                GroupCase item{g, groupValues, {}, {}};
                std::vector<int> fresh(admissible.size(), -1);
                for(std::size_t p = 0; p < admissible.size(); ++p)
                {
                    const auto open = std::find(served[p].begin(), served[p].end(), false);
                    if(open != served[p].end())
                    {
                        fresh[p] = static_cast<int>(open - served[p].begin());
                    }
                    if(!admissible[p].empty())
                    {
                        item.fixed.emplace_back(view.shapeGroupPairs[p].first,
                                                admissible[p][idx(std::max(fresh[p], 0))]);
                    }
                }
                const auto first
                    = std::find_if(fresh.begin(), fresh.end(), [](int i) { return i >= 0; });
                if(first == fresh.end())
                {
                    break;
                }
                if(!builder.buildWithRetries(item.fixed, BuildLimits{}, 4, c))
                {
                    const auto p = static_cast<std::size_t>(first - fresh.begin());
                    const int i = fresh[p];
                    std::vector<int> kept(fresh.size(), -1);
                    kept[p] = i;
                    item.fixed = joined(groupValues,
                                        {{view.shapeGroupPairs[p].first, admissible[p][idx(i)]}});
                    lockSizeClass(admissible, fresh, p, item.fixed, kept);
                    fresh = kept;
                }
                for(std::size_t p = 0; p < fresh.size(); ++p)
                {
                    if(fresh[p] >= 0)
                    {
                        const int axis = view.shapeGroupPairs[p].first;
                        const int v = admissible[p][idx(fresh[p])];
                        served[p][idx(fresh[p])] = true;
                        item.items.push_back(view.axes[idx(axis)].id + "="
                                             + view.axes[idx(axis)].values[idx(v)].id);
                    }
                }
                groupCases.push_back(std::move(item));
            }
        }
    }

    // Adds a size class to a group case that holds one pair_with value of another setting. It
    // tries the case's own size class first, then the other admissible ones. The first that
    // builds stays in the case. If none builds, the case keeps the first and does not build.
    void lockSizeClass(const std::vector<std::vector<int>>& admissible,
                       const std::vector<int>& fresh,
                       std::size_t p,
                       Value& fixed,
                       std::vector<int>& kept)
    {
        const auto pair
            = std::find_if(view.shapeGroupPairs.begin(),
                           view.shapeGroupPairs.end(),
                           [&](const auto& entry) { return entry.first == view.sizeClassAxis; });
        const auto sc = static_cast<std::size_t>(pair - view.shapeGroupPairs.begin());
        if(pair == view.shapeGroupPairs.end() || sc == p || admissible[sc].empty())
        {
            return;
        }
        const int own = std::max(fresh[sc], 0);
        std::vector<int> order{own};
        for(int k = 0; k < static_cast<int>(admissible[sc].size()); ++k)
        {
            if(k != own)
            {
                order.push_back(k);
            }
        }
        const Value without = fixed;
        fixed = joined(without, {{view.sizeClassAxis, admissible[sc][idx(own)]}});
        Case c;
        for(const int k : order)
        {
            const Value with = joined(without, {{view.sizeClassAxis, admissible[sc][idx(k)]}});
            if(builder.buildWithRetries(with, BuildLimits{}, 4, c))
            {
                fixed = with;
                kept[sc] = k == fresh[sc] ? k : -1;
                return;
            }
        }
    }

    Model view;
    CaseBuilder builder;
    std::size_t lastTier;
    std::vector<int> settings;
    std::vector<std::vector<Value>> values;
    std::unique_ptr<PairSpace> pairs;
    // 1 when a case can hold the pair.
    std::vector<std::uint8_t> state;
    std::vector<bool> covered;
    // The smallest cost of the pair's case after a shrink that did not fit; 0 before.
    std::vector<std::uint64_t> minCost;
    // The cost of the pair's case before the shrink.
    std::vector<std::int64_t> rawCost;
    // The ceiling under which the pair was first covered or last got a case of its own; 0 before.
    std::vector<std::uint64_t> ceiling;
    std::vector<Pass> passes;
    std::vector<ValueItem> items;
    std::size_t itemCursor = 0;
    bool valuesReported = false;
    // The number of groups that the span uses.
    std::size_t groups = 0;
    std::vector<GroupCase> groupCases;
    std::size_t groupCursor = 0;
    // The last tier whose group step ended; TIERS before.
    std::size_t groupsReported = TIERS;
    // 0 covers open pairs; 1 makes larger cases of covered pairs.
    int sweep = 0;
    std::size_t block = 0;
    std::uint64_t local = 0;
};

class ShapesGenerator final : public CaseGenerator
{
public:
    ShapesGenerator(const Model& model, const Case& base, std::uint64_t seed, ShapesMode shapes)
        : _model(model)
        , _seed(seed)
        , _shapes(shapes)
        , _cursor(model.tierCounts)
    {
        if(model.shapeAxes.empty() || !model.cost)
        {
            throw std::invalid_argument(
                "the shapes_at_base generator needs shape_axes and cost in the model");
        }
        for(std::size_t t = 0; t < TIERS; ++t)
        {
            Model tierModel = modelForTier(model, t);
            if(!_spans.empty() && tierModel.settingAxes == _spans.back()->view.settingAxes)
            {
                _spans.back()->lastTier = t;
                continue;
            }
            _spans.push_back(std::make_unique<Span>(shapesView(tierModel, base), base, t));
        }
    }

    bool next(Case& out) override
    {
        _tierEnded = false;
        if(_ended)
        {
            return false;
        }
        const std::size_t t = _cursor.tier();
        if(t != _tier)
        {
            _tier = t;
            while(_spans[_span]->lastTier < t)
            {
                ++_span;
            }
            Span& s = *_spans[_span];
            s.itemCursor = 0;
            s.groupCursor = 0;
            s.sweep = 0;
            s.block = 0;
            s.local = 0;
        }
        Span& s = *_spans[_span];
        const bool placed = (_shapes != ShapesMode::Real && nextValueCase(s, t, out))
                            || (_shapes != ShapesMode::Synthetic && nextGroupCase(s, t, out))
                            || (_shapes != ShapesMode::Real && nextPairCase(s, t, out));
        if(!placed)
        {
            reportPairs(s, t);
            _tierEnded = _cursor.endTier();
            _ended = !_tierEnded;
            return false;
        }
        ++_position;
        if(_cursor.advance())
        {
            reportPairs(s, t);
        }
        return true;
    }

    bool tierEnded() const override
    {
        return _tierEnded;
    }

    const char* phase() const override
    {
        return _phase;
    }

    std::vector<std::string> neverFit() const override
    {
        std::vector<std::string> lines;
        for(const auto& entry : _neverFit)
        {
            lines.push_back(entry.first + " " + std::to_string(entry.second) + " "
                            + std::to_string(_model.costLimits[LAST_TIER]));
        }
        return lines;
    }

    bool walks() const override
    {
        return _shapes != ShapesMode::Real;
    }

    // Draws until a case is valid, fits the full ceiling and has a key that the list does not
    // hold.
    bool walkCase(std::uint64_t k, Case& out) override
    {
        const Span& s = *_spans.back();
        const std::uint64_t limit = _model.costLimits[LAST_TIER];
        const std::uint64_t stream = splitMix64(_seed + splitMix64(k));
        for(std::uint64_t a = 0; a < WALK_ATTEMPTS; ++a)
        {
            SplitMix64 rng(splitMix64(stream + a));
            Case c;
            if(s.builder.buildWithRetries(s.walkDraw(rng), BuildLimits{}, 4, c)
               && fits(caseCost(s.view, c), limit) && _seen.count(caseKeyOf(_model, c)) == 0)
            {
                _phase = "walk";
                out = std::move(c);
                return true;
            }
        }
        std::cerr << "shape walk: no case at walk index " << k << " after " << WALK_ATTEMPTS
                  << " draws\n";
        return false;
    }

private:
    enum class Placed
    {
        No,
        Case,
        NeverFits
    };

    // Each item runs once per tier. An item with a case so far runs again only when its case
    // before the shrink is above the ceiling under which it got that case. Its new case must then
    // be above that ceiling too. The shrink keeps every setting of `fixed`.
    Placed place(Span& s,
                 StepItem& item,
                 const Value& fixed,
                 std::size_t t,
                 Case& c,
                 bool& grow,
                 std::int64_t& cost) const
    {
        const std::uint64_t limit = _model.costLimits[t];
        grow = item.done && item.ceiling > 0 && item.ceiling < limit
               && !fits(item.rawCost, item.ceiling);
        if((item.done && !grow) || item.minCost > limit)
        {
            return Placed::No;
        }
        if(!s.builder.buildWithRetries(fixed, BuildLimits{}, 4, c))
        {
            item.done = true;
            return Placed::No;
        }
        item.rawCost = caseCost(s.view, c);
        cost = s.shrink(c, s.lockedAxes(fixed), limit);
        if(!fits(cost, limit))
        {
            item.minCost = static_cast<std::uint64_t>(cost);
            if(!fits(cost, _model.costLimits[LAST_TIER]))
            {
                item.done = true;
                return Placed::NeverFits;
            }
            return Placed::No;
        }
        if(grow && fits(cost, item.ceiling))
        {
            return Placed::No;
        }
        item.done = true;
        item.ceiling = limit;
        s.cover(s.valueIndices(c), limit);
        return Placed::Case;
    }

    bool nextValueCase(Span& s, std::size_t t, Case& out)
    {
        for(; s.itemCursor < s.items.size(); ++s.itemCursor)
        {
            ValueItem& item = s.items[s.itemCursor];
            const Pass& pass = s.passes[item.pass];
            const Value fixed = item.setting < 0
                                    ? pass.context
                                    : joined(pass.context, s.values[idx(item.setting)][item.value]);
            Case c;
            bool grow = false;
            std::int64_t cost = 0;
            const Placed placed = place(s, item.step, fixed, t, c, grow, cost);
            if(placed == Placed::NeverFits)
            {
                const std::size_t k = item.setting < 0 ? 0 : idx(item.setting);
                recordNeverFit(item.setting < 0
                                   ? pass.setting + " " + pass.value
                                   : s.settingName(k) + " " + s.valueName(s.values[k][item.value]),
                               cost);
            }
            if(placed != Placed::Case)
            {
                continue;
            }
            if(_seen.insert(caseKeyOf(_model, c)).second)
            {
                if(!grow)
                {
                    ++s.passes[item.pass].cases;
                }
                _phase = "values";
                out = c;
                ++s.itemCursor;
                return true;
            }
        }
        if(!s.valuesReported)
        {
            s.valuesReported = true;
            std::uint64_t total = 0;
            for(const Pass& pass : s.passes)
            {
                std::cerr << "shape values: context " << pass.setting
                          << (pass.value.empty() ? "" : "=") << pass.value << " cases "
                          << pass.cases << "\n";
                total += pass.cases;
            }
            const std::uint64_t quick = _model.tierCounts[0];
            std::cerr << "shape values: total " << total << " (quick " << quick << ": "
                      << (total <= quick ? std::string("fits")
                                         : "overflows by " + std::to_string(total - quick))
                      << ")\n";
        }
        return false;
    }

    // Each group case runs as a value-step item does. It is not paired with other shape values.
    bool nextGroupCase(Span& s, std::size_t t, Case& out)
    {
        for(; s.groupCursor < s.groupCases.size(); ++s.groupCursor)
        {
            GroupCase& item = s.groupCases[s.groupCursor];
            if(_model.shapeGroups[item.group].minTier > t)
            {
                continue;
            }
            Case c;
            bool grow = false;
            std::int64_t cost = 0;
            const Placed placed = place(s, item.step, item.fixed, t, c, grow, cost);
            if(placed == Placed::NeverFits)
            {
                for(const std::string& name : item.items)
                {
                    recordNeverFit("group " + _model.shapeGroups[item.group].id + " " + name, cost);
                }
            }
            if(placed == Placed::Case && _seen.insert(caseKeyOf(_model, c)).second)
            {
                _phase = "groups";
                out = c;
                ++s.groupCursor;
                return true;
            }
        }
        if(s.groupsReported != t && !s.groupCases.empty())
        {
            s.groupsReported = t;
            std::size_t covered = 0;
            std::size_t items = 0;
            std::size_t over = 0;
            for(const GroupCase& item : s.groupCases)
            {
                if(_model.shapeGroups[item.group].minTier > t)
                {
                    continue;
                }
                items += item.items.size();
                covered += item.step.ceiling > 0 ? item.items.size() : 0;
                over += item.step.ceiling == 0 && item.step.minCost > _model.costLimits[t]
                            ? item.items.size()
                            : 0;
            }
            std::cerr << "shape groups: " << s.groups << " groups, items covered " << covered
                      << " of " << items << " (" << over << " over the ceiling)\n";
        }
        return false;
    }

    // The first sweep covers open pairs. Above quick, a second sweep takes the covered pairs
    // whose case before the shrink is above the ceiling they were served under, as the value step
    // does. A pair gets at most one case of its own per tier.
    bool admits(const Span& s, std::uint64_t i, std::size_t t) const
    {
        const std::uint64_t limit = _model.costLimits[t];
        if(s.state[i] != 1 || s.minCost[i] > limit)
        {
            return false;
        }
        return s.sweep == 0
                   ? !s.covered[i]
                   : s.covered[i] && s.ceiling[i] < limit && !fits(s.rawCost[i], s.ceiling[i]);
    }

    bool nextPairCase(Span& s, std::size_t t, Case& out)
    {
        const std::uint64_t limit = _model.costLimits[t];
        const auto& blocks = s.pairs->blocks();
        for(; s.sweep < (t == 0 ? 1 : 2); ++s.sweep, s.block = 0, s.local = 0)
        {
            for(; s.block < blocks.size(); ++s.block, s.local = 0)
            {
                const auto& block = blocks[s.block];
                for(; s.local < block.size; ++s.local)
                {
                    const std::uint64_t i = block.offset + s.local;
                    if(!admits(s, i, t))
                    {
                        continue;
                    }
                    const auto v = s.pairs->decode(block, s.local);
                    const Value fixed
                        = joined(s.values[block.dims[0]][v[0]], s.values[block.dims[1]][v[1]]);
                    Case c;
                    if(!s.builder.buildWithRetries(fixed, BuildLimits{}, 4, c))
                    {
                        s.state[i] = 0;
                        continue;
                    }
                    const std::vector<bool> locked = s.lockedAxes(fixed);
                    const std::int64_t cost = s.shrink(c, locked, limit);
                    if(!fits(cost, limit))
                    {
                        s.minCost[i] = static_cast<std::uint64_t>(cost);
                        continue;
                    }
                    if(s.sweep == 1 && fits(cost, s.ceiling[i]))
                    {
                        continue;
                    }
                    std::vector<int> indices = s.valueIndices(c);
                    s.extend(c, indices, locked, limit, _seed, _position);
                    s.cover(indices, limit);
                    s.covered[i] = true;
                    s.ceiling[i] = limit;
                    if(_seen.insert(caseKeyOf(_model, c)).second)
                    {
                        _phase = "pairs";
                        out = c;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void reportPairs(const Span& s, std::size_t t) const
    {
        if(_shapes == ShapesMode::Real)
        {
            return;
        }
        std::uint64_t covered = 0;
        std::uint64_t valid = 0;
        std::uint64_t over = 0;
        for(std::size_t i = 0; i < s.state.size(); ++i)
        {
            valid += s.state[i];
            covered += s.covered[i] ? 1 : 0;
            over += s.state[i] == 1 && !s.covered[i] && s.minCost[i] > _model.costLimits[t] ? 1 : 0;
        }
        std::cerr << "shape pairs: " << TIER_NAMES[t] << " covered " << covered << " of " << valid
                  << " (" << over << " over the ceiling)\n";
    }

    void recordNeverFit(const std::string& name, std::int64_t cost)
    {
        const auto [at, added] = _neverFit.emplace(name, cost);
        if(!added && cost >= at->second)
        {
            return;
        }
        at->second = cost;
        std::cerr << "shape value never fits: " << name << " smallest cost " << cost
                  << " full ceiling " << _model.costLimits[LAST_TIER] << "\n";
    }

    const Model& _model;
    std::uint64_t _seed;
    ShapesMode _shapes;
    std::vector<std::unique_ptr<Span>> _spans;
    std::size_t _span = 0;
    TierCursor _cursor;
    // The tier that the spans were last set up for.
    std::size_t _tier = TIERS;
    bool _tierEnded = false;
    bool _ended = false;
    const char* _phase = "values";
    std::set<std::uint64_t> _seen;
    std::map<std::string, std::int64_t> _neverFit;
    // The number of cases that next() has given.
    std::uint64_t _position = 0;
};

} // namespace

std::unique_ptr<CaseGenerator>
    makeShapesGenerator(const Model& model, const Case& base, std::uint64_t seed, ShapesMode shapes)
{
    return std::make_unique<ShapesGenerator>(model, base, seed, shapes);
}

bool writeNeverFitReport(const std::filesystem::path& dir, const std::vector<std::string>& lines)
{
    if(lines.empty())
    {
        return true;
    }
    std::filesystem::create_directories(dir);
    std::ofstream file(dir / "shapes-never-fit.txt", std::ios::binary | std::ios::trunc);
    for(const std::string& line : lines)
    {
        file << line << "\n";
    }
    return static_cast<bool>(file);
}

} // namespace hipdnn_integration_tests::model_runner::detail
