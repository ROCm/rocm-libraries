// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/ShapesView.hpp"

#include <algorithm>
#include <cstddef>

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

std::size_t idx(int i)
{
    return static_cast<std::size_t>(i);
}

void enumerateGroup(const Model& view,
                    const CaseBuilder& builder,
                    const std::vector<int>& members,
                    std::size_t member,
                    std::vector<Assignment>& assigns,
                    std::vector<std::vector<Assignment>>& out)
{
    if(member == members.size())
    {
        Case probe;
        if(builder.buildWithRetries(assigns, BuildLimits{}, 4, probe))
        {
            out.push_back(assigns);
        }
        return;
    }
    const int axis = members[member];
    const Axis& ax = view.axes[idx(axis)];
    if(ax.parent >= 0)
    {
        assigns.emplace_back(axis, INACTIVE);
        enumerateGroup(view, builder, members, member + 1, assigns, out);
        assigns.pop_back();
    }
    for(std::size_t v = 0; v < ax.values.size(); ++v)
    {
        if(view.dead[idx(axis)][v])
        {
            continue;
        }
        assigns.emplace_back(axis, static_cast<int>(v));
        enumerateGroup(view, builder, members, member + 1, assigns, out);
        assigns.pop_back();
    }
}

} // namespace

Model shapesView(const Model& model, const Case& base)
{
    Model view = model;
    std::vector<bool> shape(model.axes.size(), false);
    for(const int a : model.shapeAxes)
    {
        shape[idx(a)] = true;
    }
    for(std::size_t a = 0; a < model.axes.size(); ++a)
    {
        const int kept = base[a] != INACTIVE ? base[a] : model.axes[a].baseValue;
        for(std::size_t v = 0; v < model.axes[a].values.size(); ++v)
        {
            view.dead[a][v] = !shape[a] && static_cast<int>(v) != kept;
        }
    }
    for(const ForbidRule& rule : model.rules)
    {
        if(rule.terms.size() != 1)
        {
            continue;
        }
        const auto a = idx(rule.terms[0].first);
        for(std::size_t v = 0; v < rule.terms[0].second.size(); ++v)
        {
            if(rule.terms[0].second[v])
            {
                view.dead[a][v] = true;
            }
        }
    }
    for(const int v : model.shapeTiers)
    {
        view.dead[idx(model.sizeClassAxis)][idx(v)] = true;
    }
    return view;
}

Model shapesView(const Model& model)
{
    return shapesView(model, model.baseCase());
}

std::vector<std::vector<Assignment>> settingValues(const Model& view, const Case& base, int setting)
{
    const std::vector<int>& members = view.settingAxes[idx(setting)];
    std::vector<std::vector<Assignment>> out;
    if(members.size() == 1)
    {
        const auto a = idx(members[0]);
        for(std::size_t v = 0; v < view.axes[a].values.size(); ++v)
        {
            if(!view.dead[a][v])
            {
                out.push_back({{members[0], static_cast<int>(v)}});
            }
        }
        return out;
    }
    const CaseBuilder builder(view, base);
    std::vector<Assignment> assigns;
    enumerateGroup(view, builder, members, 0, assigns, out);
    return out;
}

std::vector<int> contextSettings(const Model& view)
{
    std::vector<int> settings;
    for(const int axis : view.shapeContexts)
    {
        const int s = view.settingOfAxis[idx(axis)];
        if(std::find(settings.begin(), settings.end(), s) == settings.end())
        {
            settings.push_back(s);
        }
    }
    return settings;
}

} // namespace hipdnn_integration_tests::model_runner::detail
