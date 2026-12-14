// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/EngineConfig.hpp"

#include <algorithm>
#include <ostream>
#include <stdexcept>
#include <utility>

#include <hipdnn_test_sdk/utilities/ArchMatch.hpp>

#include "harness/TestSettings.hpp"

namespace hipdnn_integration_tests::model_runner
{

namespace detail
{

bool skipTermsHold(const std::vector<SkipTerm>& terms, const Case& c)
{
    for(const SkipTerm& term : terms)
    {
        const int value = c[static_cast<std::size_t>(term.axis)];
        if(value == INACTIVE)
        {
            return false;
        }
        const bool marked = term.marked[static_cast<std::size_t>(value)];
        if(marked == term.negated)
        {
            return false;
        }
    }
    return true;
}

} // namespace detail

namespace
{

// Turns the 'when' terms of one entry into axis lookups on `model`. `entry` names the entry in
// messages. A key that is not an axis of the model writes one line to `warnings` and sets
// `scope.appliesToModel` to false; a value that the axis does not hold throws.
detail::ResolvedScope resolveScope(const std::string& entry,
                                   const std::vector<std::string>& archs,
                                   const std::vector<std::string>& platforms,
                                   const std::vector<DefectSkipCondition>& when,
                                   const Model& model,
                                   std::ostream& warnings)
{
    detail::ResolvedScope scope;
    scope.archs = archs;
    scope.platforms = platforms;
    for(const DefectSkipCondition& condition : when)
    {
        const int axis = model.axisIndex(condition.key);
        if(axis < 0)
        {
            warnings << "hipdnn_model_runner_tests: " << entry << ": '" << condition.key
                     << "' is not a setting of " << model.operation
                     << "; the entry matches no case\n";
            scope.appliesToModel = false;
            break;
        }
        const Axis& ax = model.axes[static_cast<std::size_t>(axis)];
        detail::SkipTerm term;
        term.axis = axis;
        term.negated = condition.negated;
        term.marked.assign(ax.values.size(), false);
        for(const std::string& id : condition.values)
        {
            const auto it = std::find_if(
                ax.values.begin(), ax.values.end(), [&](const AxisValue& v) { return v.id == id; });
            if(it == ax.values.end())
            {
                throw std::runtime_error(entry + ": setting '" + condition.key + "' has no value '"
                                         + id + "'");
            }
            term.marked[static_cast<std::size_t>(it - ax.values.begin())] = true;
        }
        scope.terms.push_back(std::move(term));
    }
    return scope;
}

bool scopeHolds(const detail::ResolvedScope& scope,
                const Case& c,
                const std::string& arch,
                const std::string& platform)
{
    if(!scope.appliesToModel)
    {
        return false;
    }
    const bool archMatches
        = scope.archs.empty()
          || std::any_of(scope.archs.begin(), scope.archs.end(), [&](const std::string& a) {
                 return hipdnn_test_sdk::utilities::archMatches(
                     arch, a, hipdnn_test_sdk::utilities::ArchMatchMode::SUBSTRING);
             });
    const bool platformMatches
        = scope.platforms.empty()
          || std::find(scope.platforms.begin(), scope.platforms.end(), platform)
                 != scope.platforms.end();
    return archMatches && platformMatches && detail::skipTermsHold(scope.terms, c);
}

} // namespace

EngineConfig::EngineConfig(const std::filesystem::path& toml,
                           const Model& model,
                           const std::string& op,
                           std::ostream& warnings)
{
    const TestSettings settings(toml);
    if(const auto named = settings.modelRunnerBase(op); named.has_value())
    {
        // Throws for a name that the model does not define.
        static_cast<void>(model.baseCase(*named));
        _base = *named;
    }
    for(const DefectSkip& entry : settings.defectSkips())
    {
        if(!entry.op.empty() && entry.op != op)
        {
            continue;
        }
        detail::ResolvedSkip skip;
        skip.hit = {entry.ticket, entry.cause, entry.reason};
        skip.scope = resolveScope("[[defect_skips]] " + entry.ticket,
                                  entry.archs,
                                  entry.platforms,
                                  entry.when,
                                  model,
                                  warnings);
        _skips.push_back(std::move(skip));
    }
    for(const ToleranceRule& entry : settings.toleranceRules())
    {
        const bool forThisOp = entry.op.empty() || entry.op == op;
        if(!forThisOp)
        {
            continue;
        }
        detail::ResolvedTolerance rule;
        rule.filters = entry.filters;
        rule.tensors = entry.tensors;
        rule.hit = {entry.atol, entry.rtol};
        rule.scope = resolveScope("[[tolerance_overrides]] "
                                      + (entry.ticket.empty() ? entry.reason : entry.ticket),
                                  entry.archs,
                                  entry.platforms,
                                  entry.when,
                                  model,
                                  warnings);
        _tolerances.push_back(std::move(rule));
    }
}

const std::string& EngineConfig::base() const
{
    return _base;
}

std::optional<SkipHit> EngineConfig::findSkip(const Case& c,
                                              const std::string& arch,
                                              const std::string& platform) const
{
    for(const detail::ResolvedSkip& skip : _skips)
    {
        if(scopeHolds(skip.scope, c, arch, platform))
        {
            return skip.hit;
        }
    }
    return std::nullopt;
}

std::optional<ToleranceHit> EngineConfig::findTolerance(const std::string& testName,
                                                        const std::string& tensorLabel,
                                                        const Case& c,
                                                        const std::string& arch,
                                                        const std::string& platform) const
{
    const auto anyGlobMatches = [](const std::vector<std::string>& globs, const std::string& text) {
        return globs.empty() || std::any_of(globs.begin(), globs.end(), [&](const std::string& g) {
                   return globMatch(g, text);
               });
    };
    std::optional<ToleranceHit> result;
    for(const detail::ResolvedTolerance& rule : _tolerances)
    {
        if(anyGlobMatches(rule.filters, testName) && anyGlobMatches(rule.tensors, tensorLabel)
           && scopeHolds(rule.scope, c, arch, platform))
        {
            result = rule.hit;
        }
    }
    return result;
}

} // namespace hipdnn_integration_tests::model_runner
