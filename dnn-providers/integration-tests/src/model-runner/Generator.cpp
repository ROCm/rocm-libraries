// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Generator.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "model-runner/SplitMix64.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/CoverageSpace.hpp"
#include "model-runner/detail/Sampler.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::Assignment;
using detail::BuildLimits;

constexpr std::array<std::uint64_t, 3> USAGE_WEIGHTS = {4, 2, 1};

std::size_t sz(int i)
{
    return static_cast<std::size_t>(i);
}

int toInt(std::size_t i)
{
    return static_cast<int>(i);
}

Usage usageOf(const Model& m, int axis, int value)
{
    return m.axes[sz(axis)].values[sz(value)].usage;
}

Usage maxUsage(Usage a, Usage b)
{
    return a < b ? b : a;
}

std::uint8_t level(Usage u)
{
    return static_cast<std::uint8_t>(static_cast<int>(u) + 1);
}

// True when moving `axis` to `value` leaves every child axis held or not held as before.
bool keepsActivation(const Model& m, const Case& c, int axis, int value)
{
    for(const int child : m.children[sz(axis)])
    {
        const std::vector<bool>& activating = m.axes[sz(child)].activatingParentValues;
        if(activating[sz(c[sz(axis)])] != activating[sz(value)])
        {
            return false;
        }
    }
    return true;
}

std::vector<bool> lockedAxes(const Model& m, const std::vector<Assignment>& fixed)
{
    std::vector<bool> locked(m.axes.size(), false);
    for(const auto& assignment : fixed)
    {
        locked[sz(assignment.first)] = true;
    }
    return locked;
}

std::vector<std::size_t> axisValueCounts(const Model& m)
{
    std::vector<std::size_t> counts;
    for(const Axis& axis : m.axes)
    {
        counts.push_back(axis.values.size());
    }
    return counts;
}

class PlanGenerator final : public CaseGenerator
{
public:
    PlanGenerator(const Model& model, const PairCoverage& pairs)
        : _m(model)
        , _builder(model, model.baseCase())
        , _pairs(pairs)
        , _pairFailed(pairs.space().size(), 0)
        , _triples(axisValueCounts(model))
        , _tripleState(_triples.size(), 0)
        , _sampler(model, USAGE_WEIGHTS)
        , _rng(splitMix64(model.seed ^ 0x504c414eULL))
    {
    }

    bool next(Case& out) override
    {
        while(_phase != Phase::Done)
        {
            bool got = false;
            switch(_phase)
            {
            case Phase::PairsCommon:
                got = nextPairCase(Usage::Common, out);
                break;
            case Phase::PairsRare:
                got = nextPairCase(Usage::Rare, out);
                break;
            case Phase::Triples:
                got = nextTripleCase(out);
                break;
            case Phase::PairsAll:
                got = nextPairCase(Usage::Fringe, out);
                break;
            case Phase::Fill:
                got = nextFillCase(out);
                break;
            default:
                break;
            }
            if(got)
            {
                record(out);
                return true;
            }
            _phase = static_cast<Phase>(static_cast<int>(_phase) + 1);
            _block = 0;
            _local = 0;
        }
        return false;
    }

    const char* phase() const override
    {
        static constexpr const char* NAMES[]
            = {"pairs_common", "pairs_rare", "triples_rare", "pairs_all", "fill", "done"};
        return NAMES[static_cast<int>(_phase)];
    }

private:
    enum class Phase
    {
        PairsCommon,
        PairsRare,
        Triples,
        PairsAll,
        Fill,
        Done
    };

    // Triple state: 0 open, 1 covered, 2 not a target.
    static constexpr std::uint8_t TRIPLE_OPEN = 0;
    static constexpr std::uint8_t TRIPLE_COVERED = 1;
    static constexpr std::uint8_t TRIPLE_CLOSED = 2;

    bool pairTarget(int a, int va, int b, int vb, Usage u) const
    {
        const std::uint64_t i = _pairs.index(a, va, b, vb);
        return _pairs.valid(i) && !_pairs.covered(i)
               && maxUsage(usageOf(_m, a, va), usageOf(_m, b, vb)) <= u;
    }

    std::uint64_t tripleIndex(std::array<std::pair<int, int>, 3> t) const
    {
        std::sort(t.begin(), t.end());
        return _triples.index({sz(t[0].first), sz(t[1].first), sz(t[2].first)},
                              {sz(t[0].second), sz(t[1].second), sz(t[2].second)});
    }

    bool tripleOpen(int a, int va, int b, int vb, int c, int vc) const
    {
        if(maxUsage(maxUsage(usageOf(_m, a, va), usageOf(_m, b, vb)), usageOf(_m, c, vc))
           > Usage::Rare)
        {
            return false;
        }
        return _tripleState[tripleIndex({{{a, va}, {b, vb}, {c, vc}}})] == TRIPLE_OPEN;
    }

    long gain(const Case& c, int x, int oldValue, int newValue, Usage u, int strength) const
    {
        long total = 0;
        const int n = toInt(_m.axes.size());
        for(int b = 0; b < n; ++b)
        {
            if(b == x || c[sz(b)] == INACTIVE)
            {
                continue;
            }
            if(strength == 2)
            {
                total += pairTarget(x, newValue, b, c[sz(b)], u) ? 1 : 0;
                total -= pairTarget(x, oldValue, b, c[sz(b)], u) ? 1 : 0;
                continue;
            }
            for(int d = b + 1; d < n; ++d)
            {
                if(d == x || c[sz(d)] == INACTIVE)
                {
                    continue;
                }
                total += tripleOpen(x, newValue, b, c[sz(b)], d, c[sz(d)]) ? 1 : 0;
                total -= tripleOpen(x, oldValue, b, c[sz(b)], d, c[sz(d)]) ? 1 : 0;
            }
        }
        return total;
    }

    // One pass over the axes; each free axis takes the value that adds the most targets.
    void extend(Case& c, const std::vector<bool>& locked, Usage u, int strength) const
    {
        for(std::size_t x = 0; x < _m.axes.size(); ++x)
        {
            if(locked[x] || c[x] == INACTIVE)
            {
                continue;
            }
            const int oldValue = c[x];
            int best = oldValue;
            long bestGain = 0;
            for(std::size_t w = 0; w < _m.axes[x].values.size(); ++w)
            {
                const int value = toInt(w);
                if(value == oldValue || _m.dead[x][w] || _m.axes[x].values[w].usage > u
                   || !keepsActivation(_m, c, toInt(x), value))
                {
                    continue;
                }
                c[x] = value;
                if(rulesOfAxisHold(_m, c, toInt(x)))
                {
                    const long g = gain(c, toInt(x), oldValue, value, u, strength);
                    if(g > bestGain)
                    {
                        bestGain = g;
                        best = value;
                    }
                }
                c[x] = oldValue;
            }
            c[x] = best;
        }
    }

    bool isNew(const Case& c) const
    {
        return _seen.count(caseKeyOf(_m, c)) == 0;
    }

    bool nextPairCase(Usage u, Case& out)
    {
        const auto& blocks = _pairs.space().blocks();
        for(; _block < blocks.size(); ++_block, _local = 0)
        {
            const auto& block = blocks[_block];
            for(; _local < block.size; ++_local)
            {
                const std::uint64_t i = block.offset + _local;
                if(!_pairs.valid(i) || _pairs.covered(i) || _pairFailed[i] >= level(u))
                {
                    continue;
                }
                const auto v = _pairs.space().decode(block, _local);
                const std::vector<Assignment> fixed
                    = {{toInt(block.dims[0]), toInt(v[0])}, {toInt(block.dims[1]), toInt(v[1])}};
                if(maxUsage(usageOf(_m, fixed[0].first, fixed[0].second),
                            usageOf(_m, fixed[1].first, fixed[1].second))
                   > u)
                {
                    continue;
                }
                if(_builder.buildWithRetries(fixed, BuildLimits{u, -1}, 4, out))
                {
                    extend(out, lockedAxes(_m, fixed), u, 2);
                    if(isNew(out))
                    {
                        return true;
                    }
                }
                _pairFailed[i] = level(u);
            }
        }
        return false;
    }

    bool nextTripleCase(Case& out)
    {
        const auto& blocks = _triples.blocks();
        for(; _block < blocks.size(); ++_block, _local = 0)
        {
            const auto& block = blocks[_block];
            for(; _local < block.size; ++_local)
            {
                const std::uint64_t i = block.offset + _local;
                if(_tripleState[i] != TRIPLE_OPEN)
                {
                    continue;
                }
                const auto v = _triples.decode(block, _local);
                const std::vector<Assignment> fixed = {{toInt(block.dims[0]), toInt(v[0])},
                                                       {toInt(block.dims[1]), toInt(v[1])},
                                                       {toInt(block.dims[2]), toInt(v[2])}};
                Usage u = Usage::Common;
                for(const auto& [axis, value] : fixed)
                {
                    u = maxUsage(u, usageOf(_m, axis, value));
                }
                const bool pairsValid
                    = _pairs.valid(_pairs.index(
                          fixed[0].first, fixed[0].second, fixed[1].first, fixed[1].second))
                      && _pairs.valid(_pairs.index(
                          fixed[0].first, fixed[0].second, fixed[2].first, fixed[2].second))
                      && _pairs.valid(_pairs.index(
                          fixed[1].first, fixed[1].second, fixed[2].first, fixed[2].second));
                if(u <= Usage::Rare && pairsValid
                   && _builder.buildWithRetries(fixed, BuildLimits{Usage::Rare, -1}, 2, out))
                {
                    extend(out, lockedAxes(_m, fixed), Usage::Rare, 3);
                    if(isNew(out))
                    {
                        return true;
                    }
                }
                _tripleState[i] = TRIPLE_CLOSED;
            }
        }
        return false;
    }

    bool nextFillCase(Case& out)
    {
        constexpr int MAX_TRIES = 1000000;
        for(int tries = 0; tries < MAX_TRIES; ++tries)
        {
            _sampler.sample(_rng, out, _rejected);
            if(isNew(out))
            {
                return true;
            }
        }
        return false;
    }

    void record(const Case& c)
    {
        _seen.insert(caseKeyOf(_m, c));
        _pairs.add(c);
        if(_phase > Phase::Triples)
        {
            return;
        }
        const std::size_t n = c.size();
        for(std::size_t a = 0; a < n; ++a)
        {
            for(std::size_t b = a + 1; b < n && c[a] != INACTIVE; ++b)
            {
                for(std::size_t d = b + 1; d < n && c[b] != INACTIVE; ++d)
                {
                    if(c[d] != INACTIVE)
                    {
                        _tripleState[_triples.index({a, b, d}, {sz(c[a]), sz(c[b]), sz(c[d])})]
                            = TRIPLE_COVERED;
                    }
                }
            }
        }
    }

    const Model& _m;
    detail::CaseBuilder _builder;
    PairCoverage _pairs;
    std::vector<std::uint8_t> _pairFailed;
    detail::TripleSpace _triples;
    std::vector<std::uint8_t> _tripleState;
    detail::Sampler _sampler;
    SplitMix64 _rng;
    std::uint64_t _rejected = 0;
    std::unordered_set<std::uint64_t> _seen;
    Phase _phase = Phase::PairsCommon;
    std::size_t _block = 0;
    std::uint64_t _local = 0;
};

struct SettingValue
{
    std::vector<Assignment> assigns;
    Usage usage = Usage::Common;
};

class PocGenerator final : public CaseGenerator
{
public:
    explicit PocGenerator(const Model& model)
        : _m(model)
        , _base(model.baseCase())
        , _builder(model, _base)
        , _rng(splitMix64(model.seed ^ 0x504f43ULL))
    {
        buildSettingValues();
        std::vector<std::size_t> counts;
        for(const auto& values : _values)
        {
            counts.push_back(values.size());
        }
        _space = std::make_unique<detail::PairSpace>(counts);
        _covered.assign(_space->size(), 0);
        _failed.assign(_space->size(), 0);
        for(std::size_t s = 0; s < _values.size(); ++s)
        {
            _baseValue.push_back(settingValueOf(_base, s));
        }
    }

    bool next(Case& out) override
    {
        while(_phase != Phase::Done)
        {
            bool got = false;
            switch(_phase)
            {
            case Phase::PairsCommon:
                got = nextPairCase(Usage::Common, out);
                break;
            case Phase::PairsRare:
                got = nextPairCase(Usage::Rare, out);
                break;
            case Phase::PairsAll:
                got = nextPairCase(Usage::Fringe, out);
                break;
            case Phase::OneAtATime:
                got = nextOneAtATimeCase(out);
                break;
            case Phase::Fill:
                got = nextFillCase(out);
                break;
            default:
                break;
            }
            if(got)
            {
                record(out);
                return true;
            }
            _phase = static_cast<Phase>(static_cast<int>(_phase) + 1);
            _block = 0;
            _local = 0;
        }
        return false;
    }

    const char* phase() const override
    {
        static constexpr const char* NAMES[]
            = {"pairs_common", "pairs_rare", "pairs_all", "one_at_a_time", "fill", "done"};
        return NAMES[static_cast<int>(_phase)];
    }

private:
    enum class Phase
    {
        PairsCommon,
        PairsRare,
        PairsAll,
        OneAtATime,
        Fill,
        Done
    };

    static constexpr int CHANGE_LIMIT = 3;

    void enumerateGroup(std::size_t s,
                        std::size_t member,
                        std::vector<Assignment>& assigns,
                        Usage usage)
    {
        const std::vector<int>& members = _m.settingAxes[s];
        if(member == members.size())
        {
            Case probe;
            if(_builder.buildWithRetries(assigns, BuildLimits{}, 4, probe))
            {
                std::vector<int> key;
                for(const auto& assignment : assigns)
                {
                    key.push_back(assignment.second);
                }
                _groupIndex[s].emplace(std::move(key), toInt(_values[s].size()));
                _values[s].push_back({assigns, usage});
            }
            return;
        }
        const int axis = members[member];
        const Axis& ax = _m.axes[sz(axis)];
        if(ax.parent >= 0)
        {
            assigns.emplace_back(axis, INACTIVE);
            enumerateGroup(s, member + 1, assigns, usage);
            assigns.pop_back();
        }
        for(std::size_t v = 0; v < ax.values.size(); ++v)
        {
            if(_m.dead[sz(axis)][v])
            {
                continue;
            }
            assigns.emplace_back(axis, toInt(v));
            enumerateGroup(s, member + 1, assigns, maxUsage(usage, ax.values[v].usage));
            assigns.pop_back();
        }
    }

    void buildSettingValues()
    {
        const std::size_t settings = _m.settingAxes.size();
        _values.assign(settings, {});
        _groupIndex.assign(settings, {});
        _axisValueIndex.assign(_m.axes.size(), {});
        for(std::size_t s = 0; s < settings; ++s)
        {
            const std::vector<int>& members = _m.settingAxes[s];
            if(members.size() == 1)
            {
                const auto a = sz(members[0]);
                _axisValueIndex[a].assign(_m.axes[a].values.size(), -1);
                for(std::size_t v = 0; v < _m.axes[a].values.size(); ++v)
                {
                    if(!_m.dead[a][v])
                    {
                        _axisValueIndex[a][v] = toInt(_values[s].size());
                        _values[s].push_back(
                            {{{members[0], toInt(v)}}, _m.axes[a].values[v].usage});
                    }
                }
                continue;
            }
            std::vector<Assignment> assigns;
            enumerateGroup(s, 0, assigns, Usage::Common);
        }
    }

    int settingValueOf(const Case& c, std::size_t s) const
    {
        const std::vector<int>& members = _m.settingAxes[s];
        if(members.size() == 1)
        {
            const int v = c[sz(members[0])];
            return v == INACTIVE ? -1 : _axisValueIndex[sz(members[0])][sz(v)];
        }
        std::vector<int> key;
        for(const int axis : members)
        {
            key.push_back(c[sz(axis)]);
        }
        const auto it = _groupIndex[s].find(key);
        return it == _groupIndex[s].end() ? -1 : it->second;
    }

    std::uint64_t pairIndex(std::size_t s, int u, std::size_t t, int w) const
    {
        if(s > t)
        {
            std::swap(s, t);
            std::swap(u, w);
        }
        return _space->index({s, t}, {sz(u), sz(w)});
    }

    bool target(std::size_t s, int u, std::size_t t, int w, Usage limit) const
    {
        const std::uint64_t i = pairIndex(s, u, t, w);
        return _covered[i] == 0 && _failed[i] < level(limit)
               && maxUsage(_values[s][sz(u)].usage, _values[t][sz(w)].usage) <= limit;
    }

    bool isNew(const Case& c) const
    {
        return _seen.count(caseKeyOf(_m, c)) == 0;
    }

    bool lockedSetting(const std::vector<bool>& locked, std::size_t s) const
    {
        for(const int axis : _m.settingAxes[s])
        {
            if(locked[sz(axis)])
            {
                return true;
            }
        }
        return false;
    }

    // Applies a setting value to `c`. Returns false when it would change which axes are held.
    bool apply(Case& c, const SettingValue& value) const
    {
        for(const auto& [axis, v] : value.assigns)
        {
            const int current = c[sz(axis)];
            if((v == INACTIVE) != (current == INACTIVE))
            {
                return false;
            }
            if(v != INACTIVE && !keepsActivation(_m, c, axis, v))
            {
                return false;
            }
            c[sz(axis)] = v;
        }
        for(const auto& assignment : value.assigns)
        {
            if(!rulesOfAxisHold(_m, c, assignment.first))
            {
                return false;
            }
        }
        return true;
    }

    void extend(Case& c, const std::vector<bool>& locked, Usage limit, int cap) const
    {
        const std::size_t settings = _values.size();
        std::vector<int> current(settings);
        for(std::size_t t = 0; t < settings; ++t)
        {
            current[t] = settingValueOf(c, t);
        }
        for(std::size_t s = 0; s < settings; ++s)
        {
            if(current[s] < 0 || lockedSetting(locked, s))
            {
                continue;
            }
            long bestGain = 0;
            int best = current[s];
            Case bestCase;
            for(std::size_t u = 0; u < _values[s].size(); ++u)
            {
                if(toInt(u) == current[s] || _values[s][u].usage > limit)
                {
                    continue;
                }
                Case trial = c;
                if(!apply(trial, _values[s][u])
                   || settingChanges(_m, trial, _base) > static_cast<std::size_t>(cap))
                {
                    continue;
                }
                long g = 0;
                for(std::size_t t = 0; t < settings; ++t)
                {
                    if(t == s || current[t] < 0)
                    {
                        continue;
                    }
                    g += target(s, toInt(u), t, current[t], limit) ? 1 : 0;
                    g -= target(s, current[s], t, current[t], limit) ? 1 : 0;
                }
                if(g > bestGain)
                {
                    bestGain = g;
                    best = toInt(u);
                    bestCase = std::move(trial);
                }
            }
            if(best != current[s])
            {
                c = std::move(bestCase);
                current[s] = best;
            }
        }
    }

    bool nextPairCase(Usage limit, Case& out)
    {
        const auto& blocks = _space->blocks();
        for(; _block < blocks.size(); ++_block, _local = 0)
        {
            const auto& block = blocks[_block];
            for(; _local < block.size; ++_local)
            {
                const std::uint64_t i = block.offset + _local;
                if(_covered[i] != 0 || _failed[i] >= level(limit))
                {
                    continue;
                }
                const auto v = _space->decode(block, _local);
                const SettingValue& first = _values[block.dims[0]][v[0]];
                const SettingValue& second = _values[block.dims[1]][v[1]];
                if(maxUsage(first.usage, second.usage) > limit)
                {
                    continue;
                }
                std::vector<Assignment> fixed = first.assigns;
                fixed.insert(fixed.end(), second.assigns.begin(), second.assigns.end());
                int cap = CHANGE_LIMIT;
                bool built
                    = _builder.buildWithRetries(fixed, BuildLimits{limit, CHANGE_LIMIT}, 2, out);
                if(!built)
                {
                    Case unlimited;
                    if(_builder.buildWithRetries(fixed, BuildLimits{limit, -1}, 4, unlimited))
                    {
                        const int needed = toInt(settingChanges(_m, unlimited, _base));
                        for(cap = CHANGE_LIMIT + 1; cap < needed && !built; ++cap)
                        {
                            built
                                = _builder.buildWithRetries(fixed, BuildLimits{limit, cap}, 2, out);
                        }
                        if(built)
                        {
                            --cap;
                        }
                        else
                        {
                            out = std::move(unlimited);
                            cap = needed;
                            built = true;
                        }
                    }
                }
                if(built)
                {
                    extend(out, lockedAxes(_m, fixed), limit, cap);
                    if(isNew(out))
                    {
                        return true;
                    }
                }
                _failed[i] = level(limit);
            }
        }
        return false;
    }

    bool nextOneAtATimeCase(Case& out)
    {
        for(; _block < _values.size(); ++_block, _local = 0)
        {
            while(_local < _values[_block].size())
            {
                const SettingValue& value = _values[_block][static_cast<std::size_t>(_local++)];
                if(_builder.buildWithRetries(value.assigns, BuildLimits{}, 4, out) && isNew(out))
                {
                    return true;
                }
            }
        }
        return false;
    }

    bool nextFillCase(Case& out)
    {
        constexpr int MAX_TRIES = 200000;
        const std::size_t settings = _values.size();
        for(int tries = 0; tries < MAX_TRIES; ++tries)
        {
            const std::size_t k = 1 + static_cast<std::size_t>(_rng.below(CHANGE_LIMIT));
            std::vector<std::size_t> chosen;
            while(chosen.size() < k)
            {
                const auto s = static_cast<std::size_t>(_rng.below(settings));
                if(std::find(chosen.begin(), chosen.end(), s) == chosen.end())
                {
                    chosen.push_back(s);
                }
            }
            std::vector<Assignment> fixed;
            for(const std::size_t s : chosen)
            {
                std::uint64_t total = 0;
                for(std::size_t u = 0; u < _values[s].size(); ++u)
                {
                    if(toInt(u) != _baseValue[s])
                    {
                        total += USAGE_WEIGHTS[static_cast<std::size_t>(_values[s][u].usage)];
                    }
                }
                if(total == 0)
                {
                    continue;
                }
                std::uint64_t r = _rng.below(total);
                for(std::size_t u = 0; u < _values[s].size(); ++u)
                {
                    if(toInt(u) == _baseValue[s])
                    {
                        continue;
                    }
                    const std::uint64_t w
                        = USAGE_WEIGHTS[static_cast<std::size_t>(_values[s][u].usage)];
                    if(r < w)
                    {
                        fixed.insert(fixed.end(),
                                     _values[s][u].assigns.begin(),
                                     _values[s][u].assigns.end());
                        break;
                    }
                    r -= w;
                }
            }
            if(_builder.build(fixed, BuildLimits{Usage::Fringe, CHANGE_LIMIT}, 0, out)
               && isNew(out))
            {
                return true;
            }
        }
        return false;
    }

    void record(const Case& c)
    {
        _seen.insert(caseKeyOf(_m, c));
        const std::size_t settings = _values.size();
        std::vector<int> current(settings);
        for(std::size_t t = 0; t < settings; ++t)
        {
            current[t] = settingValueOf(c, t);
        }
        for(std::size_t s = 0; s < settings; ++s)
        {
            if(current[s] < 0)
            {
                continue;
            }
            for(std::size_t t = s + 1; t < settings; ++t)
            {
                if(current[t] >= 0)
                {
                    _covered[pairIndex(s, current[s], t, current[t])] = 1;
                }
            }
        }
    }

    const Model& _m;
    Case _base;
    detail::CaseBuilder _builder;
    SplitMix64 _rng;
    std::vector<std::vector<SettingValue>> _values;
    std::vector<std::map<std::vector<int>, int>> _groupIndex;
    std::vector<std::vector<int>> _axisValueIndex;
    std::vector<int> _baseValue;
    std::unique_ptr<detail::PairSpace> _space;
    std::vector<std::uint8_t> _covered;
    std::vector<std::uint8_t> _failed;
    std::unordered_set<std::uint64_t> _seen;
    Phase _phase = Phase::PairsCommon;
    std::size_t _block = 0;
    std::uint64_t _local = 0;
};

class RandomGenerator final : public CaseGenerator
{
public:
    RandomGenerator(const Model& model, std::uint64_t seed)
        : _sampler(model, {1, 1, 1})
        , _seed(seed)
    {
    }

    bool next(Case& out) override
    {
        SplitMix64 rng(splitMix64(_seed + splitMix64(_index++)));
        _sampler.sample(rng, out, _rejected);
        return true;
    }

private:
    detail::Sampler _sampler;
    std::uint64_t _seed;
    std::uint64_t _index = 0;
    std::uint64_t _rejected = 0;
};

} // namespace

EnumerationGenerator::EnumerationGenerator(const Model& model)
    : _model(model)
    , _current(model.axes.size(), 0)
    , _done(model.axes.empty())
{
}

bool EnumerationGenerator::next(Case& out)
{
    if(_done)
    {
        return false;
    }
    out = _current;
    std::size_t a = _model.axes.size();
    while(a > 0)
    {
        --a;
        if(static_cast<std::size_t>(++_current[a]) < _model.axes[a].values.size())
        {
            return true;
        }
        _current[a] = 0;
    }
    _done = true;
    return true;
}

std::unique_ptr<CaseGenerator> makePlanGenerator(const Model& model, const PairCoverage& pairs)
{
    return std::make_unique<PlanGenerator>(model, pairs);
}

std::unique_ptr<CaseGenerator> makePocGenerator(const Model& model)
{
    return std::make_unique<PocGenerator>(model);
}

std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed)
{
    return std::make_unique<RandomGenerator>(model, seed);
}

} // namespace hipdnn_integration_tests::model_runner
