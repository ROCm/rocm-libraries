// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Model.hpp"

#include <functional>
#include <stdexcept>
#include <utility>

#include "model-runner/CaseKey.hpp"

namespace hipdnn_integration_tests::model_runner
{

int Model::axisIndex(const std::string& id) const
{
    for(std::size_t a = 0; a < axes.size(); ++a)
    {
        if(axes[a].id == id)
        {
            return static_cast<int>(a);
        }
    }
    return -1;
}

Case Model::baseCase() const
{
    Case c(axes.size(), INACTIVE);
    for(std::size_t a = 0; a < axes.size(); ++a)
    {
        c[a] = axes[a].baseValue;
    }
    return c;
}

void assignDtypeAxis(Model& model)
{
    model.dtypeAxis = -1;
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(model.axes[a].id.rfind("dtype", 0) == 0)
        {
            model.dtypeAxis = static_cast<int>(a);
            return;
        }
    }
}

void addRequiresRule(Model& model,
                     const std::string& id,
                     std::vector<std::pair<int, std::vector<bool>>> when,
                     int axis,
                     const std::vector<bool>& allowed)
{
    std::vector<bool> forbidden(allowed.size());
    for(std::size_t v = 0; v < allowed.size(); ++v)
    {
        forbidden[v] = !allowed[v];
    }
    when.emplace_back(axis, std::move(forbidden));
    model.rules.push_back({id, std::move(when)});
}

void finalizeModel(Model& model)
{
    const std::size_t n = model.axes.size();
    model.children.assign(n, {});
    for(std::size_t a = 0; a < n; ++a)
    {
        const int parent = model.axes[a].parent;
        if(parent >= 0)
        {
            model.children[static_cast<std::size_t>(parent)].push_back(static_cast<int>(a));
        }
    }

    model.topoOrder.clear();
    std::vector<int> state(n, 0);
    std::function<void(std::size_t)> visit = [&](std::size_t a) {
        if(state[a] == 2)
        {
            return;
        }
        if(state[a] == 1)
        {
            throw std::runtime_error("axis " + model.axes[a].id + " is its own ancestor");
        }
        state[a] = 1;
        if(model.axes[a].parent >= 0)
        {
            visit(static_cast<std::size_t>(model.axes[a].parent));
        }
        state[a] = 2;
        model.topoOrder.push_back(static_cast<int>(a));
    };
    for(std::size_t a = 0; a < n; ++a)
    {
        visit(a);
    }

    model.rulesOfAxis.assign(n, {});
    model.dead.assign(n, {});
    for(std::size_t a = 0; a < n; ++a)
    {
        model.dead[a].assign(model.axes[a].values.size(), false);
    }
    for(std::size_t r = 0; r < model.rules.size(); ++r)
    {
        const ForbidRule& rule = model.rules[r];
        for(const auto& term : rule.terms)
        {
            model.rulesOfAxis[static_cast<std::size_t>(term.first)].push_back(static_cast<int>(r));
        }
        if(rule.terms.size() == 1)
        {
            const auto a = static_cast<std::size_t>(rule.terms[0].first);
            for(std::size_t v = 0; v < rule.terms[0].second.size(); ++v)
            {
                if(rule.terms[0].second[v])
                {
                    model.dead[a][v] = true;
                }
            }
        }
    }

    model.settingOfAxis.assign(n, -1);
    model.settingAxes.clear();
    std::vector<int> groupSetting(model.groups.size(), -1);
    for(std::size_t a = 0; a < n; ++a)
    {
        int group = -1;
        for(std::size_t g = 0; g < model.groups.size(); ++g)
        {
            for(const int member : model.groups[g].axes)
            {
                if(member == static_cast<int>(a))
                {
                    group = static_cast<int>(g);
                }
            }
        }
        if(group >= 0 && groupSetting[static_cast<std::size_t>(group)] >= 0)
        {
            const int setting = groupSetting[static_cast<std::size_t>(group)];
            model.settingOfAxis[a] = setting;
            model.settingAxes[static_cast<std::size_t>(setting)].push_back(static_cast<int>(a));
            continue;
        }
        const int setting = static_cast<int>(model.settingAxes.size());
        model.settingAxes.push_back({static_cast<int>(a)});
        model.settingOfAxis[a] = setting;
        if(group >= 0)
        {
            groupSetting[static_cast<std::size_t>(group)] = setting;
        }
    }

    const Case base = model.baseCase();
    for(const int axis : model.topoOrder)
    {
        const auto a = static_cast<std::size_t>(axis);
        const int parent = model.axes[a].parent;
        const bool active = parent < 0
                            || (base[static_cast<std::size_t>(parent)] != INACTIVE
                                && model.axes[a].activatingParentValues[static_cast<std::size_t>(
                                    base[static_cast<std::size_t>(parent)])]);
        if(active != (base[a] != INACTIVE))
        {
            throw std::runtime_error("base: axis " + model.axes[a].id
                                     + (active
                                            ? " is held but has no base value"
                                            : " has a base value but its parent does not hold it"));
        }
    }
    const int broken = firstViolatedRule(model, base);
    if(broken >= 0)
    {
        throw std::runtime_error("base breaks rule "
                                 + model.rules[static_cast<std::size_t>(broken)].id);
    }
}

bool ruleMatches(const ForbidRule& rule, const Case& c)
{
    for(const auto& [axis, forbidden] : rule.terms)
    {
        const int v = c[static_cast<std::size_t>(axis)];
        if(v == INACTIVE || !forbidden[static_cast<std::size_t>(v)])
        {
            return false;
        }
    }
    return true;
}

int firstViolatedRule(const Model& model, const Case& c)
{
    for(std::size_t r = 0; r < model.rules.size(); ++r)
    {
        if(ruleMatches(model.rules[r], c))
        {
            return static_cast<int>(r);
        }
    }
    return -1;
}

bool rulesOfAxisHold(const Model& model, const Case& c, int axis)
{
    for(const int r : model.rulesOfAxis[static_cast<std::size_t>(axis)])
    {
        if(ruleMatches(model.rules[static_cast<std::size_t>(r)], c))
        {
            return false;
        }
    }
    return true;
}

bool settingDiffers(const Model& model, const Case& c, const Case& base, int setting)
{
    for(const int axis : model.settingAxes[static_cast<std::size_t>(setting)])
    {
        const int value = c[static_cast<std::size_t>(axis)];
        const int baseValue = base[static_cast<std::size_t>(axis)];
        if(value != INACTIVE && baseValue != INACTIVE && value != baseValue)
        {
            return true;
        }
    }
    return false;
}

std::size_t settingChanges(const Model& model, const Case& c, const Case& base)
{
    std::size_t changes = 0;
    for(std::size_t s = 0; s < model.settingAxes.size(); ++s)
    {
        if(settingDiffers(model, c, base, static_cast<int>(s)))
        {
            ++changes;
        }
    }
    return changes;
}

std::uint64_t caseKeyOf(const Model& model, const Case& c)
{
    std::vector<std::pair<std::string, std::string>> pairs;
    pairs.reserve(model.axes.size());
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(c[a] != INACTIVE)
        {
            pairs.emplace_back(model.axes[a].id,
                               model.axes[a].values[static_cast<std::size_t>(c[a])].id);
        }
    }
    return caseKey(std::move(pairs));
}

std::string caseName(const Model& model, const Case& c, std::uint64_t key)
{
    std::string dtype = "none";
    if(model.dtypeAxis >= 0)
    {
        const auto a = static_cast<std::size_t>(model.dtypeAxis);
        if(c[a] != INACTIVE)
        {
            dtype = model.axes[a].values[static_cast<std::size_t>(c[a])].id;
        }
    }
    return model.operation + "." + dtype + "_" + toHex16(key);
}

std::string caseValues(const Model& model, const Case& c)
{
    std::string out;
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        if(c[a] == INACTIVE)
        {
            continue;
        }
        if(!out.empty())
        {
            out += ',';
        }
        out += model.axes[a].id;
        out += '=';
        out += model.axes[a].values[static_cast<std::size_t>(c[a])].id;
    }
    return out;
}

} // namespace hipdnn_integration_tests::model_runner
