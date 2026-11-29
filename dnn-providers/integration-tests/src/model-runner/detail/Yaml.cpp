// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/detail/Yaml.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <ryml.hpp>
#include <ryml_std.hpp>

namespace hipdnn_integration_tests::model_runner::detail
{
namespace
{

std::string toString(ryml::csubstr s)
{
    return {s.str, s.len};
}

YamlNode convert(ryml::ConstNodeRef node)
{
    YamlNode out;
    if(node.is_map())
    {
        out.kind = YamlNode::Kind::Map;
        for(ryml::ConstNodeRef child : node.children())
        {
            out.map.emplace_back(toString(child.key()), convert(child));
        }
    }
    else if(node.is_seq())
    {
        out.kind = YamlNode::Kind::Seq;
        for(ryml::ConstNodeRef child : node.children())
        {
            out.seq.push_back(convert(child));
        }
    }
    else if(node.has_val() && !node.val_is_null())
    {
        out.kind = YamlNode::Kind::Scalar;
        out.scalar = toString(node.val());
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
        ryml::Tree tree = ryml::parse_in_arena(ryml::csubstr(sourceName.data(), sourceName.size()),
                                               ryml::csubstr(text.data(), text.size()));
        tree.resolve();
        return convert(tree.crootref());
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
