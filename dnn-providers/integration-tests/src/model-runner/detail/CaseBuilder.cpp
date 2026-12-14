// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/CaseBuilder.hpp"

#include <algorithm>

#include "model-runner/SplitMix64.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

std::size_t idx(int i)
{
    return static_cast<std::size_t>(i);
}

} // namespace

CaseBuilder::CaseBuilder(const Model& model, const Case& base)
    : _model(model)
    , _base(base)
{
}

int CaseBuilder::pickValue(int axis, Usage maxUsage, const std::vector<bool>* allowed) const
{
    const Axis& ax = _model.axes[idx(axis)];
    auto acceptable = [&](int v) {
        const auto u = idx(v);
        return !_model.dead[idx(axis)][u] && ax.values[u].usage <= maxUsage
               && (allowed == nullptr || (*allowed)[u]);
    };
    const int baseValue = _base[idx(axis)] != INACTIVE ? _base[idx(axis)] : ax.baseValue;
    if(baseValue != INACTIVE && acceptable(baseValue))
    {
        return baseValue;
    }
    for(std::size_t v = 0; v < ax.values.size(); ++v)
    {
        if(acceptable(static_cast<int>(v)))
        {
            return static_cast<int>(v);
        }
    }
    return INACTIVE;
}

struct CaseBuilder::Constraints
{
    // The values each axis may hold.
    std::vector<std::vector<bool>> allowed;
    // The caller fixed the axis, so a repair does not change it.
    std::vector<bool> pinned;
    // The axis must hold a value.
    std::vector<bool> active;
    // The axis must be absent.
    std::vector<bool> absent;
};

int CaseBuilder::pickWithFallback(int axis, Usage maxUsage, const std::vector<bool>* allowed) const
{
    const int v = pickValue(axis, maxUsage, allowed);
    return v != INACTIVE ? v : pickValue(axis, Usage::Fringe, allowed);
}

bool CaseBuilder::constrain(const std::vector<Assignment>& fixed,
                            Usage maxUsage,
                            Constraints& constraints,
                            Case& c) const
{
    for(const auto& [axis, value] : fixed)
    {
        const auto a = idx(axis);
        if(constraints.pinned[a] && c[a] != value)
        {
            return false;
        }
        constraints.pinned[a] = true;
        c[a] = value;
        const int parent = _model.axes[a].parent;
        if(value == INACTIVE)
        {
            constraints.absent[a] = true;
            if(parent >= 0)
            {
                const std::vector<bool>& holds = _model.axes[a].activatingParentValues;
                std::vector<bool>& set = constraints.allowed[idx(parent)];
                for(std::size_t v = 0; v < set.size(); ++v)
                {
                    set[v] = set[v] && !holds[v];
                }
            }
            continue;
        }
        if(_model.dead[a][idx(value)] || !constraints.allowed[a][idx(value)])
        {
            return false;
        }
        constraints.active[a] = true;
        std::fill(constraints.allowed[a].begin(), constraints.allowed[a].end(), false);
        constraints.allowed[a][idx(value)] = true;
        // Each ancestor keeps only the values that hold the axis below it.
        for(int child = axis, p = parent; p >= 0; child = p, p = _model.axes[idx(p)].parent)
        {
            constraints.active[idx(p)] = true;
            const std::vector<bool>& holds = _model.axes[idx(child)].activatingParentValues;
            std::vector<bool>& set = constraints.allowed[idx(p)];
            bool any = false;
            for(std::size_t v = 0; v < set.size(); ++v)
            {
                set[v] = set[v] && holds[v];
                any = any || set[v];
            }
            if(!any)
            {
                return false;
            }
        }
    }
    // Moves each constrained axis onto an allowed value: the base value, else the first one.
    for(const int axis : _model.topoOrder)
    {
        const auto a = idx(axis);
        const bool needed = constraints.active[a] || (c[a] != INACTIVE && !constraints.absent[a]);
        if(needed && (c[a] == INACTIVE || !constraints.allowed[a][idx(c[a])]))
        {
            const int v = pickWithFallback(axis, maxUsage, &constraints.allowed[a]);
            if(v == INACTIVE)
            {
                return false;
            }
            c[a] = v;
        }
    }
    return true;
}

bool CaseBuilder::settle(Case& c, const Constraints& constraints, Usage maxUsage) const
{
    for(const int axis : _model.topoOrder)
    {
        const auto a = idx(axis);
        const int parent = _model.axes[a].parent;
        const bool active = parent < 0
                            || (c[idx(parent)] != INACTIVE
                                && _model.axes[a].activatingParentValues[idx(c[idx(parent)])]);
        if(active && constraints.absent[a])
        {
            return false;
        }
        if(active && c[a] == INACTIVE)
        {
            const int v = pickWithFallback(axis, maxUsage, &constraints.allowed[a]);
            if(v == INACTIVE)
            {
                return false;
            }
            c[a] = v;
        }
        else if(!active && c[a] != INACTIVE)
        {
            if(constraints.active[a])
            {
                return false;
            }
            c[a] = INACTIVE;
        }
        else if(active && !constraints.allowed[a][idx(c[a])])
        {
            return false;
        }
    }
    return true;
}

bool CaseBuilder::normalize(Case& c, const std::vector<bool>& locked, Usage maxUsage) const
{
    for(const int axis : _model.topoOrder)
    {
        const auto a = idx(axis);
        const int parent = _model.axes[a].parent;
        const bool active = parent < 0
                            || (c[idx(parent)] != INACTIVE
                                && _model.axes[a].activatingParentValues[idx(c[idx(parent)])]);
        if(active && c[a] == INACTIVE)
        {
            int v = pickValue(axis, maxUsage, nullptr);
            if(v == INACTIVE)
            {
                v = pickValue(axis, Usage::Fringe, nullptr);
            }
            if(v == INACTIVE || locked[a])
            {
                return false;
            }
            c[a] = v;
        }
        else if(!active && c[a] != INACTIVE)
        {
            if(locked[a])
            {
                return false;
            }
            c[a] = INACTIVE;
        }
    }
    return true;
}

bool CaseBuilder::build(const std::vector<Assignment>& fixed,
                        const BuildLimits& limits,
                        std::uint64_t attempt,
                        Case& out) const
{
    Case c = _base;
    const std::size_t n = _model.axes.size();
    Constraints constraints;
    constraints.allowed.reserve(n);
    for(const Axis& ax : _model.axes)
    {
        constraints.allowed.emplace_back(ax.values.size(), true);
    }
    constraints.pinned.assign(n, false);
    constraints.active.assign(n, false);
    constraints.absent.assign(n, false);
    if(!constrain(fixed, limits.maxUsage, constraints, c)
       || !settle(c, constraints, limits.maxUsage))
    {
        return false;
    }

    SplitMix64 rng(splitMix64(attempt));
    std::vector<Assignment> candidates;
    const std::size_t maxIterations = 4 * _model.axes.size() + 16;
    for(std::size_t iteration = 0; iteration < maxIterations; ++iteration)
    {
        const int r = firstViolatedRule(_model, c);
        if(r < 0)
        {
            break;
        }
        if(idx(r) >= _model.rules.size())
        {
            return false;
        }
        const ForbidRule& rule = _model.rules[idx(r)];
        candidates.clear();
        auto addValues = [&](int axis, const std::vector<bool>& keep) {
            const Axis& ax = _model.axes[idx(axis)];
            const int baseValue = _base[idx(axis)];
            auto ok = [&](std::size_t v) {
                return keep[v] && constraints.allowed[idx(axis)][v] && !_model.dead[idx(axis)][v]
                       && ax.values[v].usage <= limits.maxUsage
                       && static_cast<int>(v) != c[idx(axis)];
            };
            if(baseValue != INACTIVE && ok(idx(baseValue)))
            {
                candidates.emplace_back(axis, baseValue);
            }
            for(std::size_t v = 0; v < ax.values.size(); ++v)
            {
                if(static_cast<int>(v) != baseValue && ok(v))
                {
                    candidates.emplace_back(axis, static_cast<int>(v));
                }
            }
        };
        for(const auto& [axis, forbidden] : rule.terms)
        {
            if(!constraints.pinned[idx(axis)])
            {
                std::vector<bool> keep(forbidden.size());
                for(std::size_t v = 0; v < keep.size(); ++v)
                {
                    keep[v] = !forbidden[v];
                }
                addValues(axis, keep);
            }
            const int parent = _model.axes[idx(axis)].parent;
            if(parent >= 0 && !constraints.pinned[idx(parent)])
            {
                const std::vector<bool>& activating = _model.axes[idx(axis)].activatingParentValues;
                std::vector<bool> keep(activating.size());
                for(std::size_t v = 0; v < keep.size(); ++v)
                {
                    keep[v] = !activating[v];
                }
                addValues(parent, keep);
            }
        }
        if(attempt > 0)
        {
            for(std::size_t i = candidates.size(); i > 1; --i)
            {
                std::swap(candidates[i - 1], candidates[static_cast<std::size_t>(rng.below(i))]);
            }
        }
        if(limits.maxChanges >= 0)
        {
            // Prefer changes that do not add a changed setting.
            std::stable_partition(candidates.begin(), candidates.end(), [&](const Assignment& a) {
                const int setting = _model.settingOfAxis[idx(a.first)];
                return a.second == _base[idx(a.first)] || settingDiffers(_model, c, _base, setting);
            });
        }
        bool accepted = false;
        for(const auto& [axis, value] : candidates)
        {
            Case trial = c;
            trial[idx(axis)] = value;
            if(!settle(trial, constraints, limits.maxUsage) || ruleMatches(rule, trial))
            {
                continue;
            }
            c = std::move(trial);
            accepted = true;
            break;
        }
        if(!accepted)
        {
            return false;
        }
    }
    if(firstViolatedRule(_model, c) >= 0)
    {
        return false;
    }
    if(limits.maxChanges >= 0
       && settingChanges(_model, c, _base) > static_cast<std::size_t>(limits.maxChanges))
    {
        return false;
    }
    out = std::move(c);
    return true;
}

bool CaseBuilder::buildWithRetries(const std::vector<Assignment>& fixed,
                                   const BuildLimits& limits,
                                   std::uint64_t attempts,
                                   Case& out) const
{
    for(std::uint64_t attempt = 0; attempt < attempts; ++attempt)
    {
        if(build(fixed, limits, attempt, out))
        {
            return true;
        }
    }
    return false;
}

} // namespace hipdnn_integration_tests::model_runner::detail
