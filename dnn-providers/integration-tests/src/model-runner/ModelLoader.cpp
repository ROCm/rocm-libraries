// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/ModelLoader.hpp"

#include <stdexcept>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include "model-runner/detail/Yaml.hpp"

namespace hipdnn_integration_tests::model_runner
{
namespace
{

using detail::YamlNode;

std::uint64_t toCount(const YamlNode& node, const std::string& where)
{
    const std::string& text = node.asScalar(where);
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch(const std::exception&)
    {
        used = 0;
    }
    if(text.empty() || used != text.size() || text[0] == '-')
    {
        throw std::runtime_error(where + ": expected a non-negative integer, got '" + text + "'");
    }
    return value;
}

Usage toUsage(const std::string& text, const std::string& where)
{
    if(text == "common")
    {
        return Usage::Common;
    }
    if(text == "rare")
    {
        return Usage::Rare;
    }
    if(text == "fringe")
    {
        return Usage::Fringe;
    }
    throw std::runtime_error(where + ": usage must be common, rare or fringe, got '" + text + "'");
}

Axis readAxis(const YamlNode& node, const std::string& where)
{
    Axis axis;
    axis.id = node.at("id", where).asScalar(where + ".id");
    const std::string axisWhere = where + " (" + axis.id + ")";
    const YamlNode& values = node.at("values", axisWhere);
    if(!values.isSeq() || values.seq.empty())
    {
        throw std::runtime_error(axisWhere + ": values must be a non-empty list");
    }
    for(const YamlNode& v : values.seq)
    {
        AxisValue value;
        value.id = v.at("id", axisWhere).asScalar(axisWhere + ".values.id");
        value.usage
            = toUsage(v.at("usage", axisWhere).asScalar(axisWhere + ".values.usage"), axisWhere);
        for(const AxisValue& seen : axis.values)
        {
            if(seen.id == value.id)
            {
                throw std::runtime_error(axisWhere + ": duplicate value '" + value.id + "'");
            }
        }
        axis.values.push_back(value);
    }
    const std::string& base = node.at("base", axisWhere).asScalar(axisWhere + ".base");
    for(std::size_t i = 0; i < axis.values.size(); ++i)
    {
        if(axis.values[i].id == base)
        {
            axis.baseValue = static_cast<int>(i);
        }
    }
    if(axis.baseValue < 0)
    {
        throw std::runtime_error(axisWhere + ": base value '" + base + "' is not a value");
    }
    return axis;
}

} // namespace

std::filesystem::path modelDirectory(const std::string& op)
{
    std::string dir = op;
    for(std::size_t i = 1; i < dir.size(); ++i)
    {
        if(dir[i] == '_')
        {
            dir[i] = '-';
        }
    }
    return hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
           / "../lib/integration-test-bundles/models" / dir;
}

Model loadModel(const std::filesystem::path& dir)
{
    const std::filesystem::path file = dir / "model.yaml";
    const YamlNode root = detail::loadYamlFile(file);
    const std::string where = file.string();

    Model model;
    model.operation = root.at("operation", where).asScalar(where + ": operation");

    const YamlNode& axes = root.at("axes", where);
    if(!axes.isSeq() || axes.seq.empty())
    {
        throw std::runtime_error(where + ": axes must be a non-empty list");
    }
    for(std::size_t i = 0; i < axes.seq.size(); ++i)
    {
        Axis axis = readAxis(axes.seq[i], where + ": axes[" + std::to_string(i) + "]");
        if(model.axisIndex(axis.id) >= 0)
        {
            throw std::runtime_error(where + ": duplicate axis '" + axis.id + "'");
        }
        model.axes.push_back(std::move(axis));
    }

    const YamlNode& tiers = root.at("tiers", where);
    for(std::size_t t = 0; t < TIER_NAMES.size(); ++t)
    {
        const std::string name(TIER_NAMES[t]);
        model.tierCounts[t] = toCount(tiers.at(name, where + ": tiers"), where + ": tiers." + name);
        if(t > 0 && model.tierCounts[t] < model.tierCounts[t - 1])
        {
            throw std::runtime_error(where + ": tier " + name
                                     + " has fewer cases than the tier below it");
        }
    }

    const YamlNode& generation = root.at("generation", where);
    model.seed
        = toCount(generation.at("seed", where + ": generation"), where + ": generation.seed");
    model.generatorVersion = toCount(generation.at("generator_version", where + ": generation"),
                                     where + ": generation.generator_version");

    assignDtypeAxis(model);
    finalizeModel(model);
    return model;
}

} // namespace hipdnn_integration_tests::model_runner
