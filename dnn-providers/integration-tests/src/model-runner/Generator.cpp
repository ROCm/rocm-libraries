// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Generator.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "model-runner/Fuzz.hpp"
#include "model-runner/SplitMix64.hpp"
#include "model-runner/TierCap.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/CoverageSpace.hpp"
#include "model-runner/detail/PocListing.hpp"
#include "model-runner/detail/ShapesGenerator.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::Assignment;
using detail::BuildLimits;

std::size_t sz(int i)
{
    return static_cast<std::size_t>(i);
}

int toInt(std::size_t i)
{
    return static_cast<int>(i);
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

struct SettingValue
{
    std::vector<Assignment> assigns;
    Usage usage = Usage::Common;
};

// A setting row and its shape tiers, as bits in S, H, M, L order.
struct PocRow
{
    Case values;
    std::uint8_t shapes = 0;
    std::uint8_t emitted = 0;
};

// Per tier: the largest value usage, the shape tiers, and whether one-at-a-time rows are made.
constexpr std::array<Usage, TIER_NAMES.size()> TIER_USAGE
    = {Usage::Common, Usage::Rare, Usage::Rare, Usage::Fringe};
constexpr std::array<std::uint8_t, TIER_NAMES.size()> TIER_SHAPES = {0x1, 0x7, 0xf, 0xf};
constexpr std::array<bool, TIER_NAMES.size()> TIER_ONE_AT_A_TIME = {false, false, true, true};
constexpr std::uint8_t ALL_SHAPES = 0xf;
constexpr std::uint8_t ONE_AT_A_TIME_SHAPES = 0x9;

class PocGenerator final : public CaseGenerator
{
public:
    // Makes the tiers firstTier to lastTier. A generator with firstTier above 0 starts in
    // continueFrom().
    PocGenerator(const Model& model,
                 const Case& base,
                 int maxChanges,
                 std::uint64_t seed,
                 std::size_t firstTier = 0,
                 std::size_t lastTier = TIER_NAMES.size() - 1)
        : _m(model)
        , _base(base)
        , _builder(model, _base)
        , _noLocks(model.axes.size(), false)
        , _lastTier(lastTier)
        , _seed(seed)
        , _tierCap(model)
        , _runnerTier(_tierCap.tier())
    {
        if(maxChanges < 1)
        {
            throw std::invalid_argument("settings_stepwise_near_base needs at least 1 change");
        }
        if(!_m.shapeTiers.empty())
        {
            _pinned = _m.settingOfAxis[sz(_m.sizeClassAxis)];
            _pin.emplace_back(_m.sizeClassAxis, _base[sz(_m.sizeClassAxis)]);
            _shapeCount = _m.shapeTiers.size();
        }
        buildSettingValues();
        std::vector<std::size_t> counts;
        for(const auto& values : _values)
        {
            _featureOffset.push_back(_featureCount);
            _featureCount += values.size();
            counts.push_back(values.size());
        }
        _space = std::make_unique<detail::PairSpace>(counts);
        _covered.assign(_space->size(), 0);
        _failed.assign(_space->size(), 0);
        _round.assign(_space->size(), 0);
        _partners.assign(_featureCount, 0);
        for(std::size_t s = 0; s < _values.size(); ++s)
        {
            _baseValue.push_back(settingValueOf(_base, s));
        }
        for(const std::string_view tier : TIER_NAMES)
        {
            for(const char* part :
                {"low_change", "packed", "one_at_a_time", "shape_H", "shape_M", "shape_L"})
            {
                _phaseNames.push_back(std::string(tier) + "." + part);
            }
        }
        _phaseNames.emplace_back("listing");
        _phaseNames.emplace_back("done");
        _listShape = _shapeCount;
        setUpListing(static_cast<std::size_t>(maxChanges));
        if(firstTier == 0)
        {
            startTier(0);
        }
    }

    // Takes the rows of `earlier`, which stopped after its last tier, and starts the next tier.
    void continueFrom(const PocGenerator& earlier)
    {
        for(const PocRow& r : earlier._rows)
        {
            record(r.values);
        }
        _rows = earlier._rows;
        _tierCap = earlier._tierCap;
        _runnerTier = earlier._runnerTier;
        startTier(earlier._tier + 1);
    }

    bool next(Case& out) override
    {
        if(!produce(out))
        {
            return false;
        }
        if(_tierCap.active())
        {
            _tierCap.advance();
            if(_tierCap.tier() != _runnerTier)
            {
                _runnerTier = _tierCap.tier();
                reopenLeftOut();
            }
        }
        return true;
    }

    const char* phase() const override
    {
        return _phaseNames[_phase].c_str();
    }

private:
    bool produce(Case& out)
    {
        for(;;)
        {
            Case row;
            switch(_step)
            {
            case Step::LowChange:
                if(nextLowChangeRow(row))
                {
                    if(emitNewRow(std::move(row), ALL_SHAPES, out))
                    {
                        return true;
                    }
                    break;
                }
                startPacked();
                break;
            case Step::Packed:
                if(nextPackedRow(row))
                {
                    if(emitNewRow(std::move(row), ALL_SHAPES, out))
                    {
                        return true;
                    }
                    break;
                }
                _step = Step::OneAtATime;
                _block = 0;
                _local = 0;
                break;
            case Step::OneAtATime:
                if(TIER_ONE_AT_A_TIME[_tier] && nextOneAtATimeRow(row))
                {
                    if(emitNewRow(std::move(row), ONE_AT_A_TIME_SHAPES, out))
                    {
                        return true;
                    }
                    break;
                }
                _step = Step::Shapes;
                _block = 1;
                _local = 0;
                break;
            case Step::Shapes:
                if(nextShapeCase(out))
                {
                    return true;
                }
                if(_tier < _lastTier)
                {
                    startTier(_tier + 1);
                }
                else
                {
                    _step = _lastTier + 1 < TIER_NAMES.size() ? Step::Done : Step::Listing;
                }
                break;
            case Step::Listing:
                if(nextListingCase(out))
                {
                    _phase = _phaseNames.size() - 2;
                    return true;
                }
                _step = Step::Done;
                _phase = _phaseNames.size() - 1;
                break;
            default:
                return false;
            }
        }
    }

    enum class Step
    {
        LowChange,
        Packed,
        OneAtATime,
        Shapes,
        Listing,
        Done
    };

    static constexpr std::uint8_t START_CAP = 3;
    static constexpr std::uint8_t PACKED = 255;
    static constexpr std::size_t PARTS = 6;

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
                    if(_m.dead[a][v] || (toInt(s) == _pinned && toInt(v) != _base[a]))
                    {
                        continue;
                    }
                    _axisValueIndex[a][v] = toInt(_values[s].size());
                    _values[s].push_back({{{members[0], toInt(v)}}, _m.axes[a].values[v].usage});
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

    std::size_t feature(std::size_t s, std::size_t u) const
    {
        return _featureOffset[s] + u;
    }

    // True for a pair that the current low-change round or the packed step must cover.
    bool target(std::size_t s, int u, std::size_t t, int w) const
    {
        return _round[pairIndex(s, u, t, w)] == _cap;
    }

    // Takes pair i out of the current round and gives it round `round` (0 for none).
    void movePair(std::uint64_t i,
                  std::size_t s,
                  std::size_t u,
                  std::size_t t,
                  std::size_t w,
                  std::uint8_t round)
    {
        if(_round[i] == _cap && _cap != PACKED)
        {
            --_partners[feature(s, u)];
            --_partners[feature(t, w)];
        }
        _round[i] = round;
    }

    // Opens each pair of the tier that a case can hold. One build with no change cap gives the
    // changes that the pair needs. The pair waits for the round whose cap is that number, at least 3.
    void startTier(std::size_t tier)
    {
        _tier = tier;
        _step = Step::LowChange;
        _cap = START_CAP;
        _costLeftOut.clear();
        _costSkippedCase = false;
        const Usage limit = TIER_USAGE[tier];
        for(const auto& block : _space->blocks())
        {
            const bool pinned = toInt(block.dims[0]) == _pinned || toInt(block.dims[1]) == _pinned;
            for(std::uint64_t local = 0; local < block.size; ++local)
            {
                const std::uint64_t i = block.offset + local;
                const auto v = _space->decode(block, local);
                const bool open = !pinned && _covered[i] == 0 && _failed[i] < level(limit)
                                  && maxUsage(_values[block.dims[0]][v[0]].usage,
                                              _values[block.dims[1]][v[1]].usage)
                                         <= limit;
                _round[i] = 0;
                if(!open)
                {
                    continue;
                }
                Case c;
                if(!_builder.buildWithRetries(
                       pairAssignments(_values[block.dims[0]][v[0]], _values[block.dims[1]][v[1]]),
                       BuildLimits{limit, -1},
                       4,
                       c))
                {
                    _failed[i] = level(limit);
                    continue;
                }
                const std::size_t needed = settingChanges(_m, c, _base);
                _round[i] = static_cast<std::uint8_t>(
                    std::min(std::max(needed, static_cast<std::size_t>(START_CAP)),
                             static_cast<std::size_t>(PACKED - 1)));
            }
        }
        countPartners();
    }

    // True when the case that the row gives at shape tier `shape` is within the cost limit of
    // the next position. Always true for a model without a cost.
    bool shapeFits(const Case& row, std::size_t shape) const
    {
        if(!_tierCap.active())
        {
            return true;
        }
        return _shapeCount <= 1 ? _tierCap.fits(_m, row) : _tierCap.fits(_m, caseAt(row, shape));
    }

    // Keeps `row` when its shape tier S case is within the cost limit; else uses `minimal`, the
    // row before its optional extra changes. Returns false when neither is within the limit.
    bool keepWithinCap(Case& row, Case& minimal) const
    {
        if(shapeFits(row, 0))
        {
            return true;
        }
        row = std::move(minimal);
        return shapeFits(row, 0);
    }

    // Called when the runner's tier has changed. Starts the passes of the current tier again when
    // a pair, a value or a shape tier case was left out for cost and may fit the larger limit.
    void reopenLeftOut()
    {
        bool open = _costSkippedCase;
        for(std::size_t k = 0; !open && k < _costLeftOut.size(); ++k)
        {
            open = _covered[_costLeftOut[k]] == 0;
        }
        if(open)
        {
            startTier(_tier);
        }
    }

    void countPartners()
    {
        std::fill(_partners.begin(), _partners.end(), 0);
        for(const auto& block : _space->blocks())
        {
            for(std::uint64_t local = 0; local < block.size; ++local)
            {
                if(_round[block.offset + local] == _cap)
                {
                    const auto v = _space->decode(block, local);
                    ++_partners[feature(block.dims[0], v[0])];
                    ++_partners[feature(block.dims[1], v[1])];
                }
            }
        }
    }

    bool isNewRow(const Case& row) const
    {
        return _seen.count(caseKeyOf(_m, row)) == 0;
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
                    g += target(s, toInt(u), t, current[t]) ? 1 : 0;
                    g -= target(s, current[s], t, current[t]) ? 1 : 0;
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

    bool seededOpenPartner(std::size_t s, std::size_t u, std::size_t& t, std::size_t& w) const
    {
        bool found = false;
        std::uint64_t bestKey = 0;
        for(std::size_t p = 0; p < _values.size(); ++p)
        {
            for(std::size_t q = 0; p != s && q < _values[p].size(); ++q)
            {
                if(!target(s, toInt(u), p, toInt(q)))
                {
                    continue;
                }
                const std::uint64_t key = splitMix64(_seed ^ pairIndex(s, toInt(u), p, toInt(q)));
                if(!found || key < bestKey)
                {
                    found = true;
                    bestKey = key;
                    t = p;
                    w = q;
                }
            }
        }
        return found;
    }

    std::vector<Assignment> pairAssignments(const SettingValue& a, const SettingValue& b) const
    {
        std::vector<Assignment> fixed = a.assigns;
        fixed.insert(fixed.end(), b.assigns.begin(), b.assigns.end());
        fixed.insert(fixed.end(), _pin.begin(), _pin.end());
        return fixed;
    }

    // Seeds each row with the setting value that has the most open partners in the round, then its
    // open partner with the smallest seeded key. Then it extends the row while the row stays
    // within the change cap.
    bool nextLowChangeRow(Case& row)
    {
        const Usage limit = TIER_USAGE[_tier];
        for(;;)
        {
            std::size_t s = 0;
            std::size_t u = 0;
            std::uint32_t most = 0;
            std::uint64_t bestKey = 0;
            for(std::size_t a = 0; a < _values.size(); ++a)
            {
                for(std::size_t b = 0; b < _values[a].size(); ++b)
                {
                    const std::uint32_t partners = _partners[feature(a, b)];
                    if(partners < most || partners == 0)
                    {
                        continue;
                    }
                    const std::uint64_t key = splitMix64(_seed ^ feature(a, b));
                    if(partners > most || key < bestKey)
                    {
                        most = partners;
                        bestKey = key;
                        s = a;
                        u = b;
                    }
                }
            }
            if(most == 0)
            {
                if(!startNextRound())
                {
                    return false;
                }
                continue;
            }
            std::size_t t = 0;
            std::size_t w = 0;
            if(!seededOpenPartner(s, u, t, w))
            {
                _partners[feature(s, u)] = 0;
                continue;
            }
            const std::uint64_t i = pairIndex(s, toInt(u), t, toInt(w));
            const std::vector<Assignment> fixed = pairAssignments(_values[s][u], _values[t][w]);
            if(_builder.buildWithRetries(fixed, BuildLimits{limit, _cap}, 2, row))
            {
                Case minimal = _tierCap.active() ? row : Case();
                extend(row, lockedAxes(_m, fixed), limit, _cap);
                if(_tierCap.active() && !keepWithinCap(row, minimal))
                {
                    _costLeftOut.push_back(i);
                    movePair(i, s, u, t, w, 0);
                    continue;
                }
                if(isNewRow(row))
                {
                    return true;
                }
                _failed[i] = level(limit);
                movePair(i, s, u, t, w, 0);
                continue;
            }
            movePair(i, s, u, t, w, PACKED);
        }
    }

    // Moves the cap to the lowest round that still has open pairs. Returns false when none has.
    bool startNextRound()
    {
        std::uint8_t next = PACKED;
        for(const std::uint8_t round : _round)
        {
            if(round > _cap && round < next)
            {
                next = round;
            }
        }
        if(next == PACKED)
        {
            return false;
        }
        _cap = next;
        countPartners();
        return true;
    }

    void startPacked()
    {
        _step = Step::Packed;
        _cap = PACKED;
        _block = 0;
        _local = 0;
    }

    // Covers each pair that no low-change round covered with a row of any number of changes.
    bool nextPackedRow(Case& row)
    {
        const Usage limit = TIER_USAGE[_tier];
        const auto& blocks = _space->blocks();
        for(; _block < blocks.size(); ++_block, _local = 0)
        {
            const auto& block = blocks[_block];
            for(; _local < block.size; ++_local)
            {
                const std::uint64_t i = block.offset + _local;
                if(_round[i] != PACKED)
                {
                    continue;
                }
                const auto v = _space->decode(block, _local);
                const std::vector<Assignment> fixed
                    = pairAssignments(_values[block.dims[0]][v[0]], _values[block.dims[1]][v[1]]);
                if(_builder.buildWithRetries(fixed, BuildLimits{limit, -1}, 4, row))
                {
                    Case minimal = _tierCap.active() ? row : Case();
                    extend(
                        row, lockedAxes(_m, fixed), limit, toInt(settingChanges(_m, row, _base)));
                    if(_tierCap.active() && !keepWithinCap(row, minimal))
                    {
                        _costLeftOut.push_back(i);
                        _round[i] = 0;
                        continue;
                    }
                    if(isNewRow(row))
                    {
                        return true;
                    }
                }
                _failed[i] = level(limit);
                _round[i] = 0;
            }
        }
        return false;
    }

    bool nextOneAtATimeRow(Case& row)
    {
        const Usage limit = TIER_USAGE[_tier];
        for(; _block < _values.size(); ++_block, _local = 0)
        {
            while(_local < _values[_block].size())
            {
                const std::size_t u = static_cast<std::size_t>(_local++);
                const SettingValue& value = _values[_block][u];
                if(toInt(u) == _baseValue[_block] || value.usage > limit)
                {
                    continue;
                }
                std::vector<Assignment> fixed = value.assigns;
                fixed.insert(fixed.end(), _pin.begin(), _pin.end());
                if(!_builder.buildWithRetries(fixed, BuildLimits{limit, -1}, 4, row)
                   || !isNewRow(row))
                {
                    continue;
                }
                if(shapeFits(row, 0))
                {
                    return true;
                }
                _costSkippedCase = true;
            }
        }
        return false;
    }

    Case caseAt(const Case& row, std::size_t shape) const
    {
        Case c = row;
        if(_shapeCount > 1)
        {
            c[sz(_m.sizeClassAxis)] = _m.shapeTiers[shape];
        }
        return c;
    }

    // Rows hold the base size class, so a shape tier case can break only a rule on the size class.
    bool shapeAllowed(const Case& row, std::size_t shape) const
    {
        return _shapeCount <= 1 || rulesOfAxisHold(_m, caseAt(row, shape), _m.sizeClassAxis);
    }

    // Adds the row. Writes its shape tier S case to `out` and returns true, unless that case
    // breaks a rule.
    bool emitNewRow(Case row, std::uint8_t shapes, Case& out)
    {
        record(row);
        _phase = _tier * PARTS + static_cast<std::size_t>(_step);
        const bool allowed = shapeAllowed(row, 0);
        if(allowed)
        {
            out = caseAt(row, 0);
        }
        _rows.push_back({std::move(row), shapes, 1});
        return allowed;
    }

    // Gives every row so far its missing shape tiers of the tier: all H cases, then M, then L.
    bool nextShapeCase(Case& out)
    {
        const unsigned tierShapes = TIER_SHAPES[_tier] & ((1U << _shapeCount) - 1U);
        for(; _block < _shapeCount; ++_block, _local = 0)
        {
            const auto bit = static_cast<std::uint8_t>(1U << _block);
            if((tierShapes & bit) == 0)
            {
                continue;
            }
            for(; _local < _rows.size(); ++_local)
            {
                PocRow& r = _rows[static_cast<std::size_t>(_local)];
                if((r.shapes & bit) != 0 && (r.emitted & bit) == 0)
                {
                    const bool allowed = shapeAllowed(r.values, _block);
                    if(allowed && !shapeFits(r.values, _block))
                    {
                        _costSkippedCase = true;
                        continue;
                    }
                    r.emitted = static_cast<std::uint8_t>(r.emitted | bit);
                    if(!allowed)
                    {
                        continue;
                    }
                    out = caseAt(r.values, _block);
                    _phase = _tier * PARTS + 2 + _block;
                    ++_local;
                    return true;
                }
            }
        }
        return false;
    }

    void setUpListing(std::size_t maxChanges)
    {
        std::vector<std::size_t> counts;
        for(std::size_t s = 0; s < _values.size(); ++s)
        {
            if(toInt(s) != _pinned && _baseValue[s] >= 0 && _values[s].size() > 1)
            {
                _listed.push_back(s);
                counts.push_back(_values[s].size() - 1);
            }
        }
        _layers = std::make_unique<detail::ChangeLayers>(counts, maxChanges);
        _listSeed = splitMix64(_m.seed ^ 0x504f434cULL);
        _scramble = std::make_unique<detail::Scramble>(_layers->layerSize(1), _listSeed + 1);
    }

    // The cases that change 1 to maxChanges listed settings, fewest changes first, each row at
    // every shape tier in turn. A row that the earlier steps made is skipped.
    bool nextListingCase(Case& out)
    {
        for(;;)
        {
            while(_listShape < _shapeCount)
            {
                const std::size_t shape = _listShape++;
                if(shapeAllowed(_listRow, shape) && shapeFits(_listRow, shape))
                {
                    out = caseAt(_listRow, shape);
                    return true;
                }
            }
            if(!nextListedRow())
            {
                return false;
            }
            _listShape = 0;
        }
    }

    bool nextListedRow()
    {
        while(_layer <= _layers->maxChanges())
        {
            if(_rank >= _layers->layerSize(_layer))
            {
                ++_layer;
                _rank = 0;
                if(_layer <= _layers->maxChanges())
                {
                    _scramble = std::make_unique<detail::Scramble>(_layers->layerSize(_layer),
                                                                   _listSeed + _layer);
                }
                continue;
            }
            _layers->unrank(_layer, (*_scramble)(_rank++), _changes);
            if(listedRow(_listRow))
            {
                return true;
            }
        }
        return false;
    }

    // Writes the candidate in _changes into `row` from the base. Returns false when the case is
    // not valid, does not change exactly the chosen settings to the chosen values, or is a row of
    // the earlier steps.
    bool listedRow(Case& row) const
    {
        row = _base;
        for(const auto& [j, q] : _changes)
        {
            const std::size_t s = _listed[j];
            const std::size_t u = toInt(q) < _baseValue[s] ? q : q + 1;
            for(const auto& [axis, v] : _values[s][u].assigns)
            {
                row[sz(axis)] = v;
            }
        }
        if(!_builder.normalize(row, _noLocks, Usage::Common) || firstViolatedRule(_m, row) >= 0
           || settingChanges(_m, row, _base) != _changes.size())
        {
            return false;
        }
        for(const auto& [j, q] : _changes)
        {
            const std::size_t s = _listed[j];
            const std::size_t u = toInt(q) < _baseValue[s] ? q : q + 1;
            if(settingValueOf(row, s) != toInt(u))
            {
                return false;
            }
        }
        return isNewRow(row);
    }

    void record(const Case& row)
    {
        _seen.insert(caseKeyOf(_m, row));
        const std::size_t settings = _values.size();
        std::vector<int> current(settings);
        for(std::size_t t = 0; t < settings; ++t)
        {
            current[t] = settingValueOf(row, t);
        }
        for(std::size_t s = 0; s < settings; ++s)
        {
            if(current[s] < 0)
            {
                continue;
            }
            for(std::size_t t = s + 1; t < settings; ++t)
            {
                if(current[t] < 0)
                {
                    continue;
                }
                const std::uint64_t i = pairIndex(s, current[s], t, current[t]);
                if(_covered[i] == 0)
                {
                    _covered[i] = 1;
                    movePair(i, s, sz(current[s]), t, sz(current[t]), 0);
                }
            }
        }
    }

    const Model& _m;
    Case _base;
    detail::CaseBuilder _builder;
    std::vector<bool> _noLocks;
    // The size class setting when the model has shape tiers; its rows hold the base size class.
    int _pinned = -1;
    std::vector<Assignment> _pin;
    std::size_t _shapeCount = 1;
    std::vector<std::vector<SettingValue>> _values;
    std::vector<std::map<std::vector<int>, int>> _groupIndex;
    std::vector<std::vector<int>> _axisValueIndex;
    std::vector<int> _baseValue;
    std::vector<std::size_t> _featureOffset;
    std::size_t _featureCount = 0;
    std::unique_ptr<detail::PairSpace> _space;
    std::vector<std::uint8_t> _covered;
    std::vector<std::uint8_t> _failed;
    // The low-change round (change cap) of each open pair, PACKED, or 0 for none.
    std::vector<std::uint8_t> _round;
    // Open pairs of the current round per setting value.
    std::vector<std::uint32_t> _partners;
    std::uint8_t _cap = START_CAP;
    // Row keys of the rows so far. A row holds the base size class, so no case has a row key.
    std::unordered_set<std::uint64_t> _seen;
    std::vector<PocRow> _rows;
    std::size_t _tier = 0;
    std::size_t _lastTier;
    std::uint64_t _seed;
    TierCap _tierCap;
    // The tier of the next position when the last case came out.
    std::size_t _runnerTier;
    // The pairs left out for cost since the passes last started, and whether a value or a shape
    // tier case was left out.
    std::vector<std::uint64_t> _costLeftOut;
    bool _costSkippedCase = false;
    Step _step = Step::LowChange;
    std::size_t _block = 0;
    std::uint64_t _local = 0;
    std::vector<std::string> _phaseNames;
    std::size_t _phase = 0;
    std::vector<std::size_t> _listed;
    std::unique_ptr<detail::ChangeLayers> _layers;
    std::unique_ptr<detail::Scramble> _scramble;
    std::uint64_t _listSeed = 0;
    std::size_t _layer = 1;
    std::uint64_t _rank = 0;
    std::vector<detail::SettingChange> _changes;
    Case _listRow;
    std::size_t _listShape = 0;
};

// Runs each span of tiers that has the same settings on its own settings_stepwise_near_base
// generator. Each one takes the rows of the one before it.
class TieredPocGenerator final : public CaseGenerator
{
public:
    TieredPocGenerator(std::vector<std::unique_ptr<Model>> models,
                       const std::vector<std::size_t>& lastTiers,
                       const Case& base,
                       int maxChanges,
                       std::uint64_t seed)
        : _models(std::move(models))
    {
        std::size_t first = 0;
        for(std::size_t i = 0; i < _models.size(); ++i)
        {
            _parts.push_back(std::make_unique<PocGenerator>(
                *_models[i], base, maxChanges, seed, first, lastTiers[i]));
            first = lastTiers[i] + 1;
        }
    }

    bool next(Case& out) override
    {
        while(!_parts[_part]->next(out))
        {
            if(_part + 1 == _parts.size())
            {
                return false;
            }
            _parts[_part + 1]->continueFrom(*_parts[_part]);
            ++_part;
        }
        return true;
    }

    const char* phase() const override
    {
        return _parts[_part]->phase();
    }

private:
    std::vector<std::unique_ptr<Model>> _models;
    std::vector<std::unique_ptr<PocGenerator>> _parts;
    std::size_t _part = 0;
};

class RandomGenerator final : public CaseGenerator
{
public:
    RandomGenerator(const Model& model, std::uint64_t seed)
        : _sampler(model)
        , _seed(seed)
        , _cap(model)
    {
    }

    bool next(Case& out) override
    {
        _tierEnded = false;
        if(!_cap.active())
        {
            _sampler.caseAt(_seed, _index++, out);
            return true;
        }
        if(_sampler.caseAtWithin(_seed, _index, _cap.limit(), MAX_DRAWS, out))
        {
            ++_index;
            _cap.advance();
            return true;
        }
        _tierEnded = _cap.endTier();
        return false;
    }

    bool tierEnded() const override
    {
        return _tierEnded;
    }

private:
    static constexpr std::uint64_t MAX_DRAWS = 100000;

    FuzzSampler _sampler;
    std::uint64_t _seed;
    TierCap _cap;
    std::uint64_t _index = 0;
    bool _tierEnded = false;
};

} // namespace

std::unique_ptr<CaseGenerator> makeSettingsStepwiseNearBaseGenerator(const Model& model,
                                                                     const Case& base,
                                                                     int maxChanges,
                                                                     std::uint64_t seed)
{
    std::vector<std::unique_ptr<Model>> models;
    std::vector<std::size_t> lastTiers;
    bool tiered = false;
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        auto tierModel = std::make_unique<Model>(modelForTier(model, t));
        tiered = tiered || tierModel->settingAxes != model.settingAxes;
        if(!models.empty() && tierModel->settingAxes == models.back()->settingAxes)
        {
            lastTiers.back() = t;
            continue;
        }
        models.push_back(std::move(tierModel));
        lastTiers.push_back(t);
    }
    if(!tiered)
    {
        return std::make_unique<PocGenerator>(model, base, maxChanges, seed);
    }
    return std::make_unique<TieredPocGenerator>(
        std::move(models), lastTiers, base, maxChanges, seed);
}

std::unique_ptr<CaseGenerator> makeRandomGenerator(const Model& model, std::uint64_t seed)
{
    return std::make_unique<RandomGenerator>(model, seed);
}

namespace
{

class EmptyGenerator final : public CaseGenerator
{
public:
    bool next(Case& /*out*/) override
    {
        return false;
    }
};

} // namespace

std::unique_ptr<CaseGenerator> makeGenerator(const std::string& name,
                                             const Model& model,
                                             const Case& base,
                                             int maxChanges,
                                             std::optional<std::uint64_t> seed,
                                             ShapesMode shapes)
{
    if(name == SHAPES_AT_BASE)
    {
        return detail::makeShapesGenerator(model, base, seed.value_or(model.seed), shapes);
    }
    const bool known = name == SETTINGS_STEPWISE_NEAR_BASE || name == "random";
    if(known && shapes == ShapesMode::Real)
    {
        return std::make_unique<EmptyGenerator>();
    }
    if(name == SETTINGS_STEPWISE_NEAR_BASE)
    {
        return makeSettingsStepwiseNearBaseGenerator(
            model, base, maxChanges, seed.value_or(model.seed));
    }
    if(name == "random")
    {
        return makeRandomGenerator(model, model.seed);
    }
    throw std::invalid_argument("unknown generator '" + name
                                + "'; use settings_stepwise_near_base, shapes_at_base or random");
}

std::uint64_t tierStart(CaseGenerator& generator, const TierCounts& counts, std::size_t tier)
{
    TierCursor cursor(counts);
    Case c;
    std::uint64_t p = 0;
    while(cursor.tier() < tier)
    {
        if(generator.next(c))
        {
            cursor.advance();
            ++p;
            continue;
        }
        if(!generator.tierEnded() || !cursor.endTier())
        {
            return counts[tier - 1];
        }
    }
    return p;
}

void forEachGenerated(CaseGenerator& generator,
                      const std::string& name,
                      const TierCounts& counts,
                      std::size_t tier,
                      const PositionRange& range,
                      const std::filesystem::path& reportDir,
                      std::ostream& err,
                      const std::function<bool(std::uint64_t, const Case&)>& visit,
                      const Selection& selection)
{
    const std::uint64_t count = range.end - range.begin;
    const bool pastTier = range.end > counts[tier];
    const bool listed = !selection.ranges.empty();
    TierCursor cursor(counts);
    Case c;
    for(std::uint64_t p = 0, j = 0; j < count && (pastTier || cursor.tier() <= tier);)
    {
        if(!generator.next(c))
        {
            const std::size_t ended = cursor.tier();
            const std::uint64_t used = cursor.used();
            const std::uint64_t share = cursor.share();
            if(generator.tierEnded() && cursor.endTier())
            {
                err << "shortfall: generator " << name << " ends tier " << TIER_NAMES[ended]
                    << " at position " << p << " with " << used << " of its " << share
                    << " cases\n";
                continue;
            }
            const std::uint64_t walkStart = counts.back();
            if(range.end > walkStart && generator.walks())
            {
                err << "shape walk: positions from " << walkStart - range.begin
                    << " (robustness fuzzing, not production coverage); the list ends before "
                       "position "
                    << p - range.begin << "\n";
                const std::uint64_t walkFrom
                    = std::max({j, walkStart - range.begin, selection.start});
                if(listed)
                {
                    for(std::optional<std::uint64_t> k = selection.nextSelected(walkFrom);
                        k && *k < count;
                        k = selection.nextSelected(*k + 1))
                    {
                        if(generator.walkCase(range.begin + *k - walkStart, c) && !visit(*k, c))
                        {
                            break;
                        }
                    }
                }
                else
                {
                    for(j = walkFrom; j < count; ++j)
                    {
                        if(!generator.walkCase(range.begin + j - walkStart, c) || !visit(j, c))
                        {
                            break;
                        }
                    }
                }
                break;
            }
            err << "shortfall: generator " << name << " gives " << p << " cases; the run needs "
                << range.end << "\n";
            break;
        }
        const std::size_t at = cursor.tier();
        const bool filled = cursor.advance();
        ++p;
        if(range.begin > 0 && at < tier)
        {
            continue;
        }
        if(listed && at > tier && range.begin < counts[tier] && j < counts[tier] - range.begin)
        {
            ++j;
            continue;
        }
        if(!visit(j++, c) || (!pastTier && at == tier && filled))
        {
            break;
        }
    }
    if(!reportDir.empty() && !detail::writeNeverFitReport(reportDir, generator.neverFit()))
    {
        err << "cannot write shapes-never-fit.txt in " << reportDir.string() << "\n";
    }
}

} // namespace hipdnn_integration_tests::model_runner
