// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Gaps.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "model-runner/detail/CaseBuilder.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

std::size_t idx(int i)
{
    return static_cast<std::size_t>(i);
}

bool isReferenceGap(const ForbidRule& rule)
{
    return rule.gap && rule.gap->category == ExclusionCategory::ReferenceUnsupported;
}

// An axis of a gap record and the values that the record marks, in the order the entry lists them.
struct GapTerm
{
    int axis = -1;
    std::vector<int> values;
};

std::vector<GapTerm> termsOf(const ForbidRule& rule)
{
    std::vector<GapTerm> terms;
    for(std::size_t t = 0; t < rule.terms.size(); ++t)
    {
        terms.push_back({rule.terms[t].first, rule.gap->declaredValues[t]});
    }
    return terms;
}

Model withoutRule(const Model& model, std::size_t index)
{
    Model copy = model;
    copy.rules.erase(copy.rules.begin() + static_cast<std::ptrdiff_t>(index));
    finalizeModel(copy, false);
    return copy;
}

std::vector<std::string> gapIdsOf(const Model& model, const Case& c)
{
    std::vector<std::string> ids;
    for(const ForbidRule& rule : model.rules)
    {
        if(!isReferenceGap(rule) || !ruleMatches(rule, c))
        {
            continue;
        }
        if(std::find(ids.begin(), ids.end(), rule.id) == ids.end())
        {
            ids.push_back(rule.id);
        }
    }
    return ids;
}

// Builds the cases of one gap record.
class RecordCases
{
public:
    RecordCases(const Model& model, std::size_t ruleIndex)
        : _model(model)
        , _record(model.rules[ruleIndex])
        , _terms(termsOf(_record))
        , _relaxed(withoutRule(model, ruleIndex))
        , _builder(_relaxed, _relaxed.baseCase())
    {
    }

    const ForbidRule& record() const
    {
        return _record;
    }

    const std::vector<GapTerm>& terms() const
    {
        return _terms;
    }

    // The case that holds, for each term, the value at its position in `positions`, breaks no
    // rule of the model except the record itself, and differs from the plain base only where a
    // rule asks for it; empty when the search finds no such case.
    std::optional<Case> build(const std::vector<std::size_t>& positions) const
    {
        std::vector<detail::Assignment> fixed;
        for(std::size_t t = 0; t < _terms.size(); ++t)
        {
            fixed.emplace_back(_terms[t].axis, _terms[t].values[positions[t]]);
        }
        Case c;
        if(_builder.build(fixed, detail::BuildLimits{}, 0, c) && ruleMatches(_record, c))
        {
            return c;
        }
        return search(fixed);
    }

    std::string describe(const std::vector<std::size_t>& positions) const
    {
        std::string text;
        for(std::size_t t = 0; t < _terms.size(); ++t)
        {
            const Axis& axis = _model.axes[idx(_terms[t].axis)];
            text += (t == 0 ? "" : ",") + axis.id + "="
                    + axis.values[idx(_terms[t].values[positions[t]])].id;
        }
        return text;
    }

private:
    // One state of the search that still has changes to try.
    struct Frame
    {
        Case state;
        const ForbidRule* rule;
        std::vector<detail::Assignment> changes;
        std::size_t next = 0;
    };

    // The changes of one axis (or of the parent of one) that end the break of `rule`, in the order
    // of the builder: the base value first, then the values in the order of the axis.
    std::vector<detail::Assignment>
        changesFor(const ForbidRule& rule, const Case& c, const std::vector<bool>& pinned) const
    {
        std::vector<detail::Assignment> changes;
        const auto addValues = [&](int axis, const std::vector<bool>& keep) {
            const std::size_t a = idx(axis);
            if(pinned[a])
            {
                return;
            }
            const int baseValue = _builder.base()[a];
            const auto ok = [&](std::size_t v) {
                return keep[v] && !_relaxed.dead[a][v] && static_cast<int>(v) != c[a];
            };
            if(baseValue != INACTIVE && ok(idx(baseValue)))
            {
                changes.emplace_back(axis, baseValue);
            }
            for(std::size_t v = 0; v < _relaxed.axes[a].values.size(); ++v)
            {
                if(static_cast<int>(v) != baseValue && ok(v))
                {
                    changes.emplace_back(axis, static_cast<int>(v));
                }
            }
        };
        for(const auto& [axis, marked] : rule.terms)
        {
            std::vector<bool> keep(marked.size());
            for(std::size_t v = 0; v < keep.size(); ++v)
            {
                keep[v] = !marked[v];
            }
            addValues(axis, keep);
            const int parent = _relaxed.axes[idx(axis)].parent;
            if(parent >= 0)
            {
                const std::vector<bool>& activating
                    = _relaxed.axes[idx(axis)].activatingParentValues;
                std::vector<bool> keepParent(activating.size());
                for(std::size_t v = 0; v < keepParent.size(); ++v)
                {
                    keepParent[v] = !activating[v];
                }
                addValues(parent, keepParent);
            }
        }
        return changes;
    }

    // A depth-first search over repairs. A state is a case. From a state that breaks a rule, the
    // next states are the cases that one change (changesFor) of the first broken rule gives and
    // that no longer break that rule; a state that was visited is not visited again. The search
    // ends at the first case that breaks no rule, or when every state that it can reach was
    // visited. Only these changes are tried, so in a model with a deep chain of dependent axes it
    // can miss a legal case. The axes of the fixed values do not change; their ancestors may, as
    // long as the fixed axes stay held.
    std::optional<Case> search(const std::vector<detail::Assignment>& fixed) const
    {
        std::vector<bool> pinned(_relaxed.axes.size(), false);
        Case start = _builder.base();
        for(const auto& [axis, value] : fixed)
        {
            if(_relaxed.dead[idx(axis)][idx(value)])
            {
                return std::nullopt;
            }
            start[idx(axis)] = value;
            pinned[idx(axis)] = true;
            int child = axis;
            for(int p = _relaxed.axes[idx(child)].parent; p >= 0;
                child = p, p = _relaxed.axes[idx(p)].parent)
            {
                const std::vector<bool>& activating
                    = _relaxed.axes[idx(child)].activatingParentValues;
                if(start[idx(p)] == INACTIVE || !activating[idx(start[idx(p)])])
                {
                    for(std::size_t v = 0; v < activating.size(); ++v)
                    {
                        if(activating[v] && !_relaxed.dead[idx(p)][v])
                        {
                            start[idx(p)] = static_cast<int>(v);
                            break;
                        }
                    }
                }
            }
        }
        if(!_builder.normalize(start, pinned, Usage::Fringe))
        {
            return std::nullopt;
        }
        for(const auto& [axis, value] : fixed)
        {
            if(start[idx(axis)] != value)
            {
                return std::nullopt;
            }
        }

        std::set<Case> seen;
        std::vector<Frame> stack;
        Case found;
        const auto visit = [&](const Case& c) {
            if(!seen.insert(c).second)
            {
                return false;
            }
            const int broken = firstViolatedRule(_relaxed, c);
            if(broken < 0)
            {
                found = c;
                return true;
            }
            if(idx(broken) < _relaxed.rules.size())
            {
                const ForbidRule& rule = _relaxed.rules[idx(broken)];
                stack.push_back({c, &rule, changesFor(rule, c, pinned), 0});
            }
            return false;
        };
        if(visit(start))
        {
            return found;
        }
        while(!stack.empty())
        {
            Frame& top = stack.back();
            if(top.next == top.changes.size())
            {
                stack.pop_back();
                continue;
            }
            const auto [axis, value] = top.changes[top.next++];
            Case trial = top.state;
            trial[idx(axis)] = value;
            if(!_builder.normalize(trial, pinned, Usage::Fringe) || ruleMatches(*top.rule, trial))
            {
                continue;
            }
            if(visit(trial))
            {
                return found;
            }
        }
        return std::nullopt;
    }

    const Model& _model;
    const ForbidRule& _record;
    std::vector<GapTerm> _terms;
    Model _relaxed;
    detail::CaseBuilder _builder;
};

// Moves `positions` to the next combination in odometer order: the last term changes fastest.
// Returns false after the last combination, with `positions` back at the first.
bool advance(std::vector<std::size_t>& positions, const std::vector<GapTerm>& terms)
{
    for(std::size_t t = terms.size(); t > 0; --t)
    {
        if(++positions[t - 1] < terms[t - 1].values.size())
        {
            return true;
        }
        positions[t - 1] = 0;
    }
    return false;
}

void appendRecordCases(const Model& model,
                       std::size_t ruleIndex,
                       std::vector<GapCase>& out,
                       std::vector<std::string>& summaryLines,
                       std::vector<std::string>& unbuildable)
{
    const RecordCases record(model, ruleIndex);
    const std::vector<GapTerm>& terms = record.terms();
    const std::size_t termCount = terms.size();
    if(termCount == 0 || std::any_of(terms.begin(), terms.end(), [](const GapTerm& term) {
           return term.values.empty();
       }))
    {
        return;
    }

    std::uint64_t total = 1;
    for(const GapTerm& term : terms)
    {
        const std::uint64_t n = term.values.size();
        total = total > std::numeric_limits<std::uint64_t>::max() / n
                    ? std::numeric_limits<std::uint64_t>::max()
                    : total * n;
    }

    const std::size_t firstOfRecord = out.size();
    const std::size_t unbuildableBefore = unbuildable.size();
    std::size_t skipped = 0;
    std::set<std::vector<std::size_t>> tried;
    std::set<std::array<std::size_t, 4>> covered;

    auto built = [&] { return out.size() - firstOfRecord; };
    auto hasRoom = [&] { return built() < GAP_COMBINATION_CAP; };
    auto pairsOf = [&](const std::vector<std::size_t>& positions) {
        std::vector<std::array<std::size_t, 4>> pairs;
        for(std::size_t i = 0; i + 1 < termCount; ++i)
        {
            for(std::size_t j = i + 1; j < termCount; ++j)
            {
                pairs.push_back({i, positions[i], j, positions[j]});
            }
        }
        return pairs;
    };
    auto coversNewPair = [&](const std::vector<std::size_t>& positions) {
        const auto pairs = pairsOf(positions);
        return std::any_of(
            pairs.begin(), pairs.end(), [&](const auto& pair) { return covered.count(pair) == 0; });
    };
    auto tryAdd = [&](const std::vector<std::size_t>& positions, bool mustBuild) {
        tried.insert(positions);
        std::optional<Case> c = record.build(positions);
        if(!c)
        {
            if(mustBuild)
            {
                unbuildable.push_back("gap record " + record.record().id
                                      + ": cannot build the case " + record.describe(positions));
            }
            else
            {
                ++skipped;
            }
            return;
        }
        for(const auto& pair : pairsOf(positions))
        {
            covered.insert(pair);
        }
        out.push_back({*c, gapIdsOf(model, *c)});
    };

    tryAdd(std::vector<std::size_t>(termCount, 0), true);
    for(std::size_t t = 0; t < termCount; ++t)
    {
        for(std::size_t p = 1; p < terms[t].values.size(); ++p)
        {
            std::vector<std::size_t> oneAtATime(termCount, 0);
            oneAtATime[t] = p;
            tryAdd(oneAtATime, true);
        }
    }
    if(unbuildable.size() != unbuildableBefore)
    {
        return;
    }
    const std::size_t requiredCases = built();

    if(termCount > 1)
    {
        for(int pass = 0; pass < 2; ++pass)
        {
            std::vector<std::size_t> positions(termCount, 0);
            do
            {
                if(!hasRoom())
                {
                    break;
                }
                if(tried.count(positions) != 0 || (pass == 0 && !coversNewPair(positions)))
                {
                    continue;
                }
                tryAdd(positions, false);
            } while(advance(positions, terms));
        }
    }

    if(built() < total || requiredCases > GAP_COMBINATION_CAP)
    {
        std::string line = "record " + record.record().id + ": " + std::to_string(built()) + " of "
                           + std::to_string(total) + " combinations covered";
        if(skipped > 0)
        {
            line += "; " + std::to_string(skipped) + " skipped (break a legality rule)";
        }
        if(requiredCases > GAP_COMBINATION_CAP)
        {
            line += "; the base and one-at-a-time cases alone are over the cap of "
                    + std::to_string(GAP_COMBINATION_CAP);
        }
        summaryLines.push_back(std::move(line));
    }
}

} // namespace

std::string gapIdsText(const GapCase& gapCase)
{
    std::string text;
    for(const std::string& id : gapCase.gaps)
    {
        text += (text.empty() ? "" : ",") + id;
    }
    return text;
}

std::vector<GapCase> modelReferenceGapCases(const Model& model,
                                            std::vector<std::string>& summaryLines)
{
    std::vector<GapCase> cases;
    std::vector<std::string> unbuildable;
    for(std::size_t r = 0; r < model.rules.size(); ++r)
    {
        if(isReferenceGap(model.rules[r]))
        {
            appendRecordCases(model, r, cases, summaryLines, unbuildable);
        }
    }
    if(!unbuildable.empty())
    {
        std::string message;
        for(const std::string& entry : unbuildable)
        {
            message += (message.empty() ? "" : "; ") + entry;
        }
        throw std::runtime_error(message);
    }
    return cases;
}

} // namespace hipdnn_integration_tests::model_runner
