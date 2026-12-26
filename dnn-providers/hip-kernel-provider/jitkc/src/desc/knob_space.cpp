// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "desc/knob_space.h"

#include "core/env.h"
#include "core/secure_env.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <map>
#include <optional>
#include <ranges>
#include <set>
#include <tuple>
#include <utility>

namespace jitkc::desc
{

uint64_t knobWalkBudget(std::string& err, bool secure)
{
    const auto v = jitkc::getSecureEnv("JITKC_KNOB_WALK_BUDGET", secure);
    if(!v || v->empty())
    {
        return DEFAULT_KNOB_WALK_BUDGET;
    }
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v->c_str(), &end, 10);
    if(end == nullptr || *end != 0 || v->front() == '-')
    {
        err = "JITKC_KNOB_WALK_BUDGET: '" + *v + "' is not a number of visited nodes";
        return DEFAULT_KNOB_WALK_BUDGET;
    }
    return n == 0 || n > MAX_KNOB_WALK_BUDGET ? MAX_KNOB_WALK_BUDGET : n;
}

uint64_t knobWalkBudget(std::string& err)
{
    return knobWalkBudget(err, jitkc::isSecureExecution());
}

bool knobSpaceSize(const std::vector<KnobAxis>& axes, uint64_t& out)
{
    out = 1;
    for(const KnobAxis& a : axes)
    {
        const auto n = static_cast<uint64_t>(a.values.size());
        if(n != 0 && out > UINT64_MAX / n)
        {
            return false;
        }
        out *= n;
    }
    return true;
}

bool knobIndexLess(const std::vector<size_t>& x, const std::vector<size_t>& y)
{
    return std::ranges::lexicographical_compare(x | std::views::reverse, y | std::views::reverse);
}

namespace
{

bool allows(const std::vector<bool>& mask, size_t digit)
{
    return mask.empty() || mask[digit];
}

// One constraint: the axes it reads (through lets) and where in the binding order it becomes evaluable.
struct Gate
{
    const Expr* expr = nullptr;
    std::vector<size_t> axes;
    bool never
        = false; // reads a knob that is no axis and has no default: only the full check decides
    int readyAt = -1; // binding position after which it is evaluated; -1 = before any axis is bound
};

class Walker
{
public:
    Walker(const Descriptor& d,
           const std::vector<KnobAxis>& axes,
           const KnobWalk& w,
           const KnobPointFn& onPoint)
        : _d(d)
        , _axes(axes)
        , _w(w)
        , _onPoint(onPoint)
        , _bound(axes.size())
        , _digits(axes.size(), 0)
    {
    }

    KnobWalkResult run()
    {
        const size_t n = _axes.size();
        for(size_t i = 0; i < n; ++i)
        {
            _axisOf[_axes[i].name] = i;
            if(_axes[i].values.empty())
            {
                return _res; // an empty axis: no points
            }
        }
        for(const Expr& c : _d.constraints)
        {
            Gate g;
            g.expr = &c;
            for(const std::string& name : _d.baseNames(c))
            {
                if(const auto it = _axisOf.find(name); it != _axisOf.end())
                {
                    g.axes.push_back(it->second);
                }
                else if(const Knob* k = _d.knob(name); (k != nullptr) && !k->def)
                {
                    g.never = true;
                }
            }
            _gates.push_back(std::move(g));
        }
        chooseOrder();
        // Slot 0 is the root (no axis bound), slot p + 1 follows the binding of position p. A gate is evaluated
        // in full at the slot where its last axis binds, and partially (Expr::mayHold, its unbound knobs unknown)
        // at the root and wherever one of its other axes binds: an implication such as
        // `variant != "floor" || (kd == 0 && ...)` fails as soon as variant and kd are bound.
        _readyAt.assign(n + 1, {});
        _touch.assign(n + 1, {});
        for(size_t gi = 0; gi < _gates.size(); ++gi)
        {
            Gate& g = _gates[gi];
            if(g.never)
            {
                continue;
            }
            int at = -1;
            for(const size_t a : g.axes)
            {
                at = std::max(at, static_cast<int>(_posOf[a]));
            }
            g.readyAt = at;
            _readyAt[at < 0 ? 0 : static_cast<size_t>(at) + 1].push_back(gi);
            if(at >= 0)
            {
                _touch[0].push_back(gi);
                for(const size_t a : g.axes)
                {
                    if(std::cmp_not_equal(_posOf[a], at))
                    {
                        _touch[_posOf[a] + 1].push_back(gi);
                    }
                }
            }
        }
        for(auto& t : _touch)
        {
            std::ranges::sort(t);
            t.erase(std::ranges::unique(t).begin(), t.end());
        }
        // The axes each let reads (through other lets): a let is unknown while one of them is unbound.
        for(const LetDecl& l : _d.lets)
        {
            std::vector<size_t> deps;
            for(const std::string& name : _d.baseNames(l.expr))
            {
                if(const auto it = _axisOf.find(name); it != _axisOf.end())
                {
                    deps.push_back(it->second);
                }
            }
            _letAxes[l.name] = std::move(deps);
        }
        _unknown = [this](const std::string& name) {
            if(const auto it = _axisOf.find(name); it != _axisOf.end())
            {
                return !_bound[it->second].has_value();
            }
            if(const auto it = _letAxes.find(name); it != _letAxes.end())
            {
                return std::ranges::any_of(it->second,
                                           [this](size_t a) { return !_bound[a].has_value(); });
            }
            return false;
        };
        // One environment per target, reading the bound axes, the defaults of the knobs that are no axis, and
        // the target's facts, with the descriptor's lets on top: the environment resolveKnobs evaluates in.
        const size_t nt = _w.targets.size();
        std::vector<char> aliveT(nt, 0);
        for(size_t t = 0; t < nt; ++t)
        {
            const std::string& target = _w.targets[t];
            _envs.push_back(_d.withLets(
                [this, target](const std::string& name) -> std::optional<Val> {
                    if(const auto it = _axisOf.find(name); it != _axisOf.end())
                    {
                        return _bound[it->second];
                    }
                    if(const Knob* k = _d.knob(name))
                    {
                        return k->def;
                    }
                    if(name.starts_with("target."))
                    {
                        return targetFact(target, name.substr(7));
                    }
                    return std::nullopt;
                },
                /*memo=*/false));
            aliveT[t] = static_cast<char>((findTarget(target) != nullptr)
                                          && parseTargetFeatures(target).empty());
        }
        prune(0, aliveT);
        if(std::ranges::none_of(aliveT, [](char c) { return c != 0; }))
        {
            return _res;
        }
        const std::vector<char> aliveE(_w.filter.size(), 1);
        descend(0, aliveT, aliveE);
        return _res;
    }

private:
    // Binding order: by index (most significant first), or greedily the axis that makes the most constraints
    // evaluable, then the one in the most constraints, then the one the most filter entries restrict.
    void chooseOrder()
    {
        const size_t n = _axes.size();
        _order.clear();
        if(_w.indexOrder)
        {
            for(size_t i = n; i-- > 0;)
            {
                _order.push_back(i);
            }
        }
        else
        {
            std::vector<char> bound(n, 0);
            for(size_t step = 0; step < n; ++step)
            {
                size_t best = n;
                std::tuple<int, int, int, size_t> bestKey{-1, -1, -1, 0};
                for(size_t a = 0; a < n; ++a)
                {
                    if(bound[a] != 0)
                    {
                        continue;
                    }
                    int ready = 0;
                    int touch = 0;
                    for(const Gate& g : _gates)
                    {
                        if(g.never || std::ranges::find(g.axes, a) == g.axes.end())
                        {
                            continue;
                        }
                        const bool done = std::ranges::all_of(
                            g.axes, [&](size_t x) { return x == a || bound[x] != 0; });
                        const bool already = std::ranges::all_of(
                            g.axes, [&](size_t x) { return x != a && bound[x] != 0; });
                        ready += static_cast<int>(done && !already);
                        touch += static_cast<int>(!already);
                    }
                    int restrict = 0;
                    for(const auto& entry : _w.filter)
                    {
                        const auto& m = entry[a];
                        restrict += static_cast<int>(
                            !m.empty() && std::ranges::any_of(m, [](bool b) { return !b; }));
                    }
                    const std::tuple<int, int, int, size_t> key{ready, touch, restrict, a};
                    if(best == n || key > bestKey)
                    {
                        best = a;
                        bestKey = key;
                    }
                }
                bound[best] = 1;
                _order.push_back(best);
            }
        }
        _posOf.assign(n, 0);
        for(size_t p = 0; p < n; ++p)
        {
            _posOf[_order[p]] = p;
        }
    }

    bool holds(const Expr& c, size_t t) const
    {
        std::string err;
        const auto v = c.eval(_envs[t], err);
        return v && std::holds_alternative<bool>(*v) && std::get<bool>(*v);
    }

    // Drops the targets on which a constraint already fails at `slot` (0: before any axis is bound): the ones that
    // became fully evaluable there, and the ones a binding there may decide early.
    void prune(size_t slot, std::vector<char>& aliveT) const
    {
        for(const size_t gi : _readyAt[slot])
        {
            for(size_t t = 0; t < aliveT.size(); ++t)
            {
                if(aliveT[t] != 0 && !holds(*_gates[gi].expr, t))
                {
                    aliveT[t] = 0;
                }
            }
        }
        for(const size_t gi : _touch[slot])
        {
            for(size_t t = 0; t < aliveT.size(); ++t)
            {
                if(aliveT[t] != 0 && !_gates[gi].expr->mayHold(_envs[t], _unknown))
                {
                    aliveT[t] = 0;
                }
            }
        }
    }

    void descend(size_t pos, const std::vector<char>& aliveT, const std::vector<char>& aliveE)
    {
        const size_t n = _axes.size();
        if(pos == n)
        {
            leaf(aliveT);
            return;
        }
        const size_t a = _order[pos];
        const KnobAxis& ax = _axes[a];
        std::vector<char> nextT(aliveT.size());
        std::vector<char> nextE(aliveE.size());
        for(size_t x = 0; x < ax.values.size(); ++x)
        {
            if(_w.maxVisits != 0 && _res.visited >= _w.maxVisits)
            {
                _res.budgetHit = true;
                break;
            }
            ++_res.visited;
            if(!aliveE.empty())
            {
                bool any = false;
                for(size_t e = 0; e < aliveE.size(); ++e)
                {
                    nextE[e] = static_cast<char>(aliveE[e] != 0 && allows(_w.filter[e][a], x));
                    any |= nextE[e] != 0;
                }
                if(!any)
                {
                    continue;
                }
            }
            _bound[a] = ax.values[x];
            _digits[a] = x;
            nextT = aliveT;
            prune(pos + 1, nextT);
            if(std::ranges::any_of(nextT, [](char c) { return c != 0; }))
            {
                descend(pos + 1, nextT, nextE);
            }
            if(_res.stopped || _res.budgetHit)
            {
                break;
            }
        }
        _bound[a].reset();
    }

    void leaf(const std::vector<char>& aliveT)
    {
        KnobValues given;
        for(size_t i = 0; i < _axes.size(); ++i)
        {
            given[_axes[i].name] = *_bound[i];
        }
        std::vector<char> valid(aliveT.size(), 0);
        bool any = false;
        KnobValues out;
        for(size_t t = 0; t < aliveT.size(); ++t)
        {
            if(aliveT[t] != 0 && resolveKnobs(_d, given, _w.targets[t], out).empty())
            {
                valid[t] = 1;
                any = true;
            }
        }
        if(!any)
        {
            return;
        }
        uint64_t index = 0;
        uint64_t radix = 1;
        for(size_t i = 0; i < _axes.size(); ++i)
        {
            index += _digits[i] * radix;
            radix *= _axes[i].values.size();
        }
        if(!_onPoint(index, _digits, valid))
        {
            _res.stopped = true;
        }
    }

    const Descriptor& _d;
    const std::vector<KnobAxis>& _axes;
    const KnobWalk& _w;
    const KnobPointFn& _onPoint;
    std::map<std::string, size_t> _axisOf;
    std::vector<Gate> _gates;
    std::vector<size_t> _order; // binding position -> axis
    std::vector<size_t> _posOf; // axis -> binding position
    std::vector<std::vector<size_t>>
        _readyAt; // slot (position + 1, 0 = root) -> gates evaluated there in full
    std::vector<std::vector<size_t>> _touch; // slot -> gates evaluated there partially
    std::map<std::string, std::vector<size_t>> _letAxes;
    std::function<bool(const std::string&)> _unknown;
    std::vector<Expr::Env> _envs;
    std::vector<std::optional<Val>> _bound;
    std::vector<size_t> _digits;
    KnobWalkResult _res;
};

} // namespace

KnobWalkResult walkKnobSpace(const Descriptor& d,
                             const std::vector<KnobAxis>& axes,
                             const KnobWalk& w,
                             const KnobPointFn& onPoint)
{
    Walker walker(d, axes, w, onPoint);
    return walker.run();
}

uint64_t filterSize(const std::vector<KnobAxis>& axes,
                    const std::vector<std::vector<std::vector<bool>>>& filter)
{
    uint64_t product = 0;
    knobSpaceSize(axes, product);
    if(filter.empty())
    {
        return product;
    }
    // The union of the entries' boxes, axis by axis: the digits of an axis fall into classes by the set of live
    // entries that allow them; each class continues with that set. Memoised on (axis, live set).
    std::map<std::pair<size_t, std::vector<bool>>, uint64_t> memo;
    const std::function<uint64_t(size_t, const std::vector<bool>&)> count
        = [&](size_t pos, const std::vector<bool>& live) -> uint64_t {
        if(std::ranges::none_of(live, [](bool b) { return b; }))
        {
            return 0;
        }
        if(pos == axes.size())
        {
            return 1;
        }
        const auto key = std::make_pair(pos, live);
        if(const auto it = memo.find(key); it != memo.end())
        {
            return it->second;
        }
        std::map<std::vector<bool>, uint64_t> classes;
        for(size_t x = 0; x < axes[pos].values.size(); ++x)
        {
            std::vector<bool> next(live.size());
            for(size_t e = 0; e < live.size(); ++e)
            {
                next[e] = live[e] && allows(filter[e][pos], x);
            }
            ++classes[next];
        }
        uint64_t total = 0;
        for(const auto& [next, digits] : classes)
        {
            total += digits * count(pos + 1, next);
        }
        memo[key] = total;
        return total;
    };
    return count(0, std::vector<bool>(filter.size(), true));
}

std::string knobWalkBudgetDiagnostic(const Descriptor& d,
                                     const std::string& command,
                                     const std::vector<std::string>& targets,
                                     uint64_t visited,
                                     std::optional<uint64_t> product)
{
    std::string ts;
    for(const std::string& t : targets)
    {
        ts += (ts.empty() ? "" : ",") + t;
    }
    return "knob space: the walk of descriptor '" + d.name + "' for " + ts + " ('jitkc " + command
           + "') stopped at its budget of " + std::to_string(visited)
           + " visited nodes, in a space of "
           + (product ? std::to_string(*product) : std::string("more than 2^64"))
           + " points; a descriptor or jitkc defect to root-cause (kb/policy/memory.md): a "
             "constraint that "
             "prunes only late in the walk, or a catalog entry that leaves knobs unnamed. "
             "--walk-budget N or "
             "JITKC_KNOB_WALK_BUDGET=N changes the budget (0: none)";
}

} // namespace jitkc::desc
