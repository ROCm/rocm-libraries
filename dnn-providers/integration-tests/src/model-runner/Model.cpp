// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/Model.hpp"

#include <functional>
#include <map>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "harness/input-init/InputFillRecipes.hpp"
#include "model-runner/CaseKey.hpp"
#include "model-runner/CaseScope.hpp"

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

int Model::variableIndex(const std::string& id) const
{
    for(std::size_t v = 0; v < variables.size(); ++v)
    {
        if(variables[v].id == id)
        {
            return static_cast<int>(v);
        }
    }
    return -1;
}

Case Model::baseCase() const
{
    return completeFromPlainBase(*this, Case(axes.size(), INACTIVE), "plain base");
}

Case Model::baseCase(const std::string& name) const
{
    if(name.empty())
    {
        return baseCase();
    }
    for(const NamedBase& base : namedBases)
    {
        if(base.id == name)
        {
            return base.values;
        }
    }
    throw std::runtime_error("model " + operation + " has no base named '" + name + "'");
}

bool conditionHolds(const Condition& condition, const Case& c)
{
    for(const auto& [axis, marked] : condition)
    {
        const int v = c[static_cast<std::size_t>(axis)];
        if(v == INACTIVE || !marked[static_cast<std::size_t>(v)])
        {
            return false;
        }
    }
    return true;
}

Case completeFromPlainBase(const Model& model, const Case& partial, const std::string& what)
{
    Case c(model.axes.size(), INACTIVE);
    for(const int axis : model.topoOrder)
    {
        const auto a = static_cast<std::size_t>(axis);
        const Axis& ax = model.axes[a];
        const bool active = ax.parent < 0
                            || (c[static_cast<std::size_t>(ax.parent)] != INACTIVE
                                && ax.activatingParentValues[static_cast<std::size_t>(
                                    c[static_cast<std::size_t>(ax.parent)])]);
        if(!active)
        {
            if(partial[a] != INACTIVE)
            {
                throw std::runtime_error(what + ": axis " + ax.id
                                         + " is set but its parent does not hold it");
            }
            continue;
        }
        c[a] = partial[a] != INACTIVE ? partial[a] : ax.baseValue;
        if(c[a] == INACTIVE)
        {
            throw std::runtime_error(what + ": axis " + ax.id + " is held but has no base value");
        }
    }
    const int broken = firstViolatedRule(model, c);
    if(broken >= 0)
    {
        throw std::runtime_error(what + " breaks rule " + violatedRuleId(model, broken));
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

ForbidRule
    requiresRule(const std::string& id, Condition when, int axis, const std::vector<bool>& allowed)
{
    std::vector<bool> forbidden(allowed.size());
    for(std::size_t v = 0; v < allowed.size(); ++v)
    {
        forbidden[v] = !allowed[v];
    }
    when.emplace_back(axis, std::move(forbidden));
    return {id, std::move(when)};
}

namespace
{

// Joins the axes of each group that applies in `tier` into one setting. Tier -1 takes only the
// groups that apply in every tier.
void assignSettings(Model& model, int tier)
{
    const std::size_t n = model.axes.size();
    model.settingOfAxis.assign(n, -1);
    model.settingAxes.clear();
    std::vector<int> groupSetting(model.groups.size(), -1);
    for(std::size_t a = 0; a < n; ++a)
    {
        int group = -1;
        for(std::size_t g = 0; g < model.groups.size(); ++g)
        {
            const unsigned tiers = model.groups[g].tiers;
            if(tiers != 0 && (tier < 0 || (tiers & (1U << static_cast<unsigned>(tier))) == 0))
            {
                continue;
            }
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
}

} // namespace

void finalizeModel(Model& model, bool checkPlainBase)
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
    for(const int v : model.shapeTiers)
    {
        model.dead[static_cast<std::size_t>(model.sizeClassAxis)][static_cast<std::size_t>(v)]
            = true;
    }
    for(std::size_t a = 0; a < n; ++a)
    {
        for(std::size_t v = 0; v < model.axes[a].values.size(); ++v)
        {
            if(model.axes[a].values[v].shapesOnly)
            {
                model.dead[a][v] = true;
            }
        }
    }

    assignSettings(model, -1);

    for(const Axis& axis : model.axes)
    {
        if(axis.parent >= 0
           && axis.activatingParentValues.size()
                  != model.axes[static_cast<std::size_t>(axis.parent)].values.size())
        {
            throw std::runtime_error("axis " + axis.id + ": parent value mask has the wrong size");
        }
    }
    if(checkPlainBase)
    {
        model.baseCase();
    }
}

Model modelForTier(const Model& model, std::size_t tier)
{
    Model copy = model;
    assignSettings(copy, static_cast<int>(tier));
    return copy;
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

namespace
{

int firstBrokenLimit(const std::vector<NumericLimit>& limits, const Model& model, const Case& c)
{
    if(limits.empty())
    {
        return -1;
    }
    const CaseScope scope(model, c);
    for(std::size_t k = 0; k < limits.size(); ++k)
    {
        const std::int64_t value
            = limits[k].expr.evaluate([&scope](const std::string& n) { return scope.variable(n); });
        if(value > limits[k].max)
        {
            return static_cast<int>(k);
        }
    }
    return -1;
}

} // namespace

int firstViolatedRule(const Model& model, const Case& c)
{
    for(std::size_t r = 0; r < model.rules.size(); ++r)
    {
        if(ruleMatches(model.rules[r], c))
        {
            return static_cast<int>(r);
        }
    }
    const int k = firstBrokenLimit(model.limits, model, c);
    return k < 0 ? -1 : static_cast<int>(model.rules.size()) + k;
}

const std::string& violatedRuleId(const Model& model, int index)
{
    const auto i = static_cast<std::size_t>(index);
    return i < model.rules.size() ? model.rules[i].id : model.limits[i - model.rules.size()].id;
}

bool limitsHold(const std::vector<NumericLimit>& limits, const Model& model, const Case& c)
{
    return firstBrokenLimit(limits, model, c) < 0;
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
    return limitsHold(model.limits, model, c);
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
    return caseKeyOf(model, c, FillRecipes{});
}

std::uint64_t caseKeyOf(const Model& model, const Case& c, const FillRecipes& pinFill)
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
    return caseKey(std::move(pairs), pinFill);
}

namespace
{

void addRecipes(const Model& model,
                const Case& c,
                const FillRecipes& recipes,
                std::map<std::int64_t, const std::string*>& out)
{
    for(const auto& [tensorId, text] : recipes)
    {
        for(const TensorDef& tensor : model.tensors)
        {
            if(tensor.id == tensorId && conditionHolds(tensor.when, c))
            {
                out[tensor.uid] = &text;
            }
        }
    }
}

} // namespace

std::map<std::int64_t, const std::string*>
    fillRecipesOf(const Model& model, const Case& c, const FillRecipes& pinFill)
{
    std::map<std::int64_t, const std::string*> out;
    for(const FillProfileSet& set : model.fillProfiles)
    {
        const int value = c[static_cast<std::size_t>(set.axis)];
        if(value != INACTIVE && set.byValue[static_cast<std::size_t>(value)].has_value())
        {
            addRecipes(model, c, *set.byValue[static_cast<std::size_t>(value)], out);
        }
    }
    addRecipes(model, c, pinFill, out);
    return out;
}

std::string canonicalFillRecipe(const std::string& text, const std::string& where)
{
    const nlohmann::json recipe = nlohmann::json::parse(text, nullptr, false);
    if(!recipe.is_object())
    {
        throw std::runtime_error(where + ": '" + text + "' is not a JSON object");
    }
    try
    {
        static_cast<void>(parseInputFillSpec(recipe));
    }
    catch(const std::invalid_argument& e)
    {
        throw std::runtime_error(where + ": " + e.what());
    }
    return recipe.dump();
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
