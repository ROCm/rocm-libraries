// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace hipdnn_integration_tests::model_runner::detail
{

// An owned copy of a parsed YAML document. Anchors and aliases are resolved.
struct YamlNode
{
    enum class Kind
    {
        Null,
        Scalar,
        Map,
        Seq
    };

    Kind kind = Kind::Null;
    std::string scalar;
    std::vector<std::pair<std::string, YamlNode>> map;
    std::vector<YamlNode> seq;

    bool isScalar() const
    {
        return kind == Kind::Scalar;
    }
    bool isMap() const
    {
        return kind == Kind::Map;
    }
    bool isSeq() const
    {
        return kind == Kind::Seq;
    }

    // Returns nullptr when this node is not a map or has no such key.
    const YamlNode* find(std::string_view key) const;

    // Throws std::runtime_error naming `where` when the key is missing.
    const YamlNode& at(std::string_view key, std::string_view where) const;

    // Throws std::runtime_error naming `where` when the node is not a scalar.
    const std::string& asScalar(std::string_view where) const;
};

YamlNode parseYaml(std::string_view text, const std::string& sourceName);

YamlNode loadYamlFile(const std::filesystem::path& path);

std::string readFileBytes(const std::filesystem::path& path);

} // namespace hipdnn_integration_tests::model_runner::detail
