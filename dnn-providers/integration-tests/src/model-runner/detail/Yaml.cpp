// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/Yaml.hpp"

#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

std::string lineOf(const YAML::Node& node)
{
    return "line " + std::to_string(node.Mark().line + 1);
}

YamlNode convert(const YAML::Node& node)
{
    YamlNode out;
    if(node.IsMap())
    {
        out.kind = YamlNode::Kind::Map;
        std::set<std::string> seen;
        for(const auto& entry : node)
        {
            if(!entry.first.IsScalar())
            {
                throw std::runtime_error(lineOf(entry.first) + ": a map key must be a scalar");
            }
            const std::string& key = entry.first.Scalar();
            if(!seen.insert(key).second)
            {
                throw std::runtime_error(lineOf(entry.first) + ": duplicate key '" + key + "'");
            }
            out.map.emplace_back(key, convert(entry.second));
        }
    }
    else if(node.IsSequence())
    {
        out.kind = YamlNode::Kind::Seq;
        for(const auto& child : node)
        {
            out.seq.push_back(convert(child));
        }
    }
    else if(node.IsScalar())
    {
        out.kind = YamlNode::Kind::Scalar;
        out.scalar = node.Scalar();
    }
    return out;
}

} // namespace

const YamlNode* YamlNode::find(std::string_view key) const
{
    if(kind != Kind::Map)
    {
        return nullptr;
    }
    for(const auto& [k, v] : map)
    {
        if(k == key)
        {
            return &v;
        }
    }
    return nullptr;
}

const YamlNode& YamlNode::at(std::string_view key, std::string_view where) const
{
    const YamlNode* node = find(key);
    if(node == nullptr)
    {
        throw std::runtime_error(std::string(where) + ": missing key '" + std::string(key) + "'");
    }
    return *node;
}

const std::string& YamlNode::asScalar(std::string_view where) const
{
    if(kind != Kind::Scalar)
    {
        throw std::runtime_error(std::string(where) + ": expected a scalar");
    }
    return scalar;
}

YamlNode parseYaml(std::string_view text, const std::string& sourceName)
{
    try
    {
        return convert(YAML::Load(std::string(text)));
    }
    catch(const std::exception& e)
    {
        throw std::runtime_error(sourceName + ": YAML error: " + e.what());
    }
}

std::string readFileBytes(const std::filesystem::path& path)
{
    std::ifstream in(path, std::ios::binary);
    if(!in)
    {
        throw std::runtime_error("cannot open " + path.string());
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

YamlNode loadYamlFile(const std::filesystem::path& path)
{
    return parseYaml(readFileBytes(path), path.string());
}

} // namespace hipdnn_integration_tests::model_runner::detail
