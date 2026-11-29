// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/EngineConfig.hpp"

#include <algorithm>
#include <ostream>
#include <stdexcept>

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
        skip.archs = entry.archs;
        skip.platforms = entry.platforms;
        for(const DefectSkipCondition& condition : entry.when)
        {
            const int axis = model.axisIndex(condition.key);
            if(axis < 0)
            {
                warnings << "hipdnn_model_runner_tests: [[defect_skips]] " << entry.ticket << ": '"
                         << condition.key << "' is not a setting of " << model.operation
                         << "; the entry matches no case\n";
                skip.appliesToModel = false;
                break;
            }
            const Axis& ax = model.axes[static_cast<std::size_t>(axis)];
            detail::SkipTerm term;
            term.axis = axis;
            term.negated = condition.negated;
            term.marked.assign(ax.values.size(), false);
            for(const std::string& id : condition.values)
            {
                const auto it = std::find_if(ax.values.begin(),
                                             ax.values.end(),
                                             [&](const AxisValue& v) { return v.id == id; });
                if(it == ax.values.end())
                {
                    throw std::runtime_error("[[defect_skips]] " + entry.ticket + ": setting '"
                                             + condition.key + "' has no value '" + id + "'");
                }
                term.marked[static_cast<std::size_t>(it - ax.values.begin())] = true;
            }
            skip.terms.push_back(std::move(term));
        }
        _skips.push_back(std::move(skip));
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
        if(!skip.appliesToModel)
        {
            continue;
        }
        const bool archMatches
            = skip.archs.empty()
              || std::any_of(skip.archs.begin(), skip.archs.end(), [&](const std::string& a) {
                     return hipdnn_test_sdk::utilities::archMatches(
                         arch, a, hipdnn_test_sdk::utilities::ArchMatchMode::SUBSTRING);
                 });
        const bool platformMatches
            = skip.platforms.empty()
              || std::find(skip.platforms.begin(), skip.platforms.end(), platform)
                     != skip.platforms.end();
        if(archMatches && platformMatches && detail::skipTermsHold(skip.terms, c))
        {
            return skip.hit;
        }
    }
    return std::nullopt;
}

} // namespace hipdnn_integration_tests::model_runner
