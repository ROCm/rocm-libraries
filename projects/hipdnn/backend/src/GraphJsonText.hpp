// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cmath>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>

namespace hipdnn_backend::graph_json_text
{
namespace detail
{
inline bool findNonFiniteNumber(const nlohmann::json& value, std::string& path)
{
    if(value.is_number_float())
    {
        return !std::isfinite(value.get<nlohmann::json::number_float_t>());
    }

    // Build the path while unwinding from a failure, not while visiting valid values.
    if(value.is_object())
    {
        for(auto it = value.cbegin(); it != value.cend(); ++it)
        {
            if(findNonFiniteNumber(it.value(), path))
            {
                path.insert(0, "." + it.key());
                return true;
            }
        }
    }
    else if(value.is_array())
    {
        for(std::size_t i = 0; i < value.size(); ++i)
        {
            if(findNonFiniteNumber(value[i], path))
            {
                path.insert(0, "[" + std::to_string(i) + "]");
                return true;
            }
        }
    }
    return false;
}
} // namespace detail

// nlohmann::json::dump() silently replaces non-finite numbers with null.
inline std::optional<std::string> findNonFiniteNumberPath(const nlohmann::json& value)
{
    std::string path;
    if(!detail::findNonFiniteNumber(value, path))
    {
        return std::nullopt;
    }
    path.insert(0, "$");
    return path;
}
} // namespace hipdnn_backend::graph_json_text
