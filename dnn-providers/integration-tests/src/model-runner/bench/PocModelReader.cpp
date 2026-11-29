// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/bench/PocModelReader.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner::bench
{
namespace
{

using detail::YamlNode;

int valueIndex(const Axis& axis, const std::string& id)
{
    for(std::size_t v = 0; v < axis.values.size(); ++v)
    {
        if(axis.values[v].id == id)
        {
            return static_cast<int>(v);
        }
    }
    return -1;
}

int requireAxis(const Model& model, const std::string& id, const std::string& where)
{
    const int a = model.axisIndex(id);
    if(a < 0)
    {
        throw std::runtime_error(where + ": unknown axis '" + id + "'");
    }
    return a;
}

// A list of value ids, or one value id, as a mask over the axis values.
std::vector<bool> valueMask(const Axis& axis, const YamlNode& node, const std::string& where)
{
    std::vector<bool> mask(axis.values.size(), false);
    auto mark = [&](const YamlNode& item) {
        const std::string& id = item.asScalar(where);
        const int v = valueIndex(axis, id);
        if(v < 0)
        {
            throw std::runtime_error(where + ": unknown value " + axis.id + "=" + id);
        }
        mask[static_cast<std::size_t>(v)] = true;
    };
    if(node.isSeq())
    {
        for(const YamlNode& item : node.seq)
        {
            mark(item);
        }
    }
    else
    {
        mark(node);
    }
    return mask;
}

Usage usageOf(const std::string& label, const std::string& where)
{
    if(label == "common")
    {
        return Usage::Common;
    }
    if(label == "rare")
    {
        return Usage::Rare;
    }
    if(label == "fringe")
    {
        return Usage::Fringe;
    }
    throw std::runtime_error(where + ": unknown usage label '" + label + "'");
}

ForbidRule readConjunction(const Model& model,
                           const std::string& id,
                           const YamlNode& node,
                           const std::string& where)
{
    if(!node.isMap())
    {
        throw std::runtime_error(where + ": a forbid entry must be a map");
    }
    ForbidRule rule;
    rule.id = id;
    for(const auto& [axisId, values] : node.map)
    {
        const int a = requireAxis(model, axisId, where);
        rule.terms.emplace_back(a,
                                valueMask(model.axes[static_cast<std::size_t>(a)], values, where));
    }
    return rule;
}

} // namespace

Model readPocModel(const std::filesystem::path& modelFile, const std::filesystem::path& rulesFile)
{
    const YamlNode root = detail::loadYamlFile(modelFile);
    const std::string where = modelFile.string();
    Model model;
    model.operation = "SdpaFwd";

    const YamlNode& axes = root.at("axes", where);
    for(const YamlNode& node : axes.seq)
    {
        Axis axis;
        axis.id = node.at("id", where).asScalar(where + ": axis id");
        const std::string axisWhere = where + ": axis " + axis.id;
        const YamlNode* labels = node.find("labels");
        for(const YamlNode& v : node.at("values", axisWhere).seq)
        {
            AxisValue value;
            value.id = v.at("id", axisWhere).asScalar(axisWhere + ": value id");
            if(labels != nullptr)
            {
                const YamlNode* label = labels->find(value.id);
                if(label != nullptr && label->isSeq() && !label->seq.empty())
                {
                    value.usage = usageOf(label->seq[0].asScalar(axisWhere), axisWhere);
                }
            }
            axis.values.push_back(value);
        }
        model.axes.push_back(std::move(axis));
    }

    for(std::size_t i = 0; i < axes.seq.size(); ++i)
    {
        const YamlNode& node = axes.seq[i];
        const YamlNode* parent = node.find("parent");
        if(parent == nullptr)
        {
            continue;
        }
        Axis& axis = model.axes[i];
        const std::string axisWhere = where + ": axis " + axis.id;
        if(!parent->isMap() || parent->map.size() != 1)
        {
            throw std::runtime_error(axisWhere + ": parent must name one axis");
        }
        const int p = requireAxis(model, parent->map[0].first, axisWhere);
        axis.parent = p;
        axis.activatingParentValues
            = valueMask(model.axes[static_cast<std::size_t>(p)], parent->map[0].second, axisWhere);
    }

    const YamlNode& baseCases = root.at("base_cases", where);
    if(!baseCases.isMap() || baseCases.map.empty())
    {
        throw std::runtime_error(where + ": base_cases is empty");
    }
    const YamlNode& baseValues = baseCases.map[0].second.at("values", where + ": base case");
    for(const auto& [axisId, valueNode] : baseValues.map)
    {
        const int a = requireAxis(model, axisId, where + ": base case");
        Axis& axis = model.axes[static_cast<std::size_t>(a)];
        axis.baseValue = valueIndex(axis, valueNode.asScalar(where + ": base case"));
        if(axis.baseValue < 0)
        {
            throw std::runtime_error(where + ": base case: unknown value for " + axisId);
        }
    }

    if(const YamlNode* levels = root.find("levels"); levels != nullptr)
    {
        for(const YamlNode& level : levels->seq)
        {
            const YamlNode* super = level.find("super_setting");
            if(super == nullptr)
            {
                continue;
            }
            AxisGroup group;
            group.id = super->at("id", where + ": super_setting").asScalar(where);
            for(const YamlNode& member : super->at("axes", where + ": super_setting").seq)
            {
                group.axes.push_back(requireAxis(model, member.asScalar(where), where));
            }
            model.groups.push_back(std::move(group));
            break;
        }
    }

    const YamlNode rulesRoot = detail::loadYamlFile(rulesFile);
    const std::string rulesWhere = rulesFile.string();
    for(const YamlNode& rule : rulesRoot.at("rules", rulesWhere).seq)
    {
        const std::string id = rule.at("id", rulesWhere).asScalar(rulesWhere + ": rule id");
        const std::string ruleWhere = rulesWhere + ": rule " + id;
        if(const YamlNode* forbid = rule.find("forbid"); forbid != nullptr)
        {
            model.rules.push_back(readConjunction(model, id, *forbid, ruleWhere));
        }
        if(const YamlNode* forbidAny = rule.find("forbid_any"); forbidAny != nullptr)
        {
            for(const YamlNode& entry : forbidAny->seq)
            {
                model.rules.push_back(readConjunction(model, id, entry, ruleWhere));
            }
        }
    }

    assignDtypeAxis(model);
    finalizeModel(model);
    return model;
}

} // namespace hipdnn_integration_tests::model_runner::bench
