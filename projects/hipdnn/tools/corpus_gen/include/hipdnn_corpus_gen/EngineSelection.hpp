// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <string_view>
#include <vector>

/// @file EngineSelection.hpp
/// @brief Which loaded engines a run leaves out of its applicability queries.
///
/// A plugin answers an engine's applicability question by evaluating every engine it
/// registered, so a run that asks one engine still pays for all of them. The kernel ingestor
/// skips any engine named in `HIPDNN_DISABLE_ENGINES` when it loads, so corpus_gen names every
/// engine it was not asked about there and reloads the plugins.
namespace hipdnn_corpus_gen
{

/// @brief The `HIPDNN_DISABLE_ENGINES` value for a run that asks only @p asked.
///
/// @p existing (the caller's own value) is kept as written, followed by every engine of
/// @p loaded that is neither asked nor already listed, comma-separated. Returns @p existing
/// unchanged when nothing is added, so the caller can tell whether a reload buys anything.
/// Entries the ingestor does not register (engines a plugin implements in code) are harmless:
/// the variable ignores names that match nothing.
inline std::string disabledEngines(const std::vector<std::string>& loaded,
                                   const std::vector<std::string>& asked,
                                   const std::string& existing)
{
    std::set<std::string, std::less<>> listed;
    for(size_t begin = 0; begin <= existing.size();)
    {
        const auto comma = std::min(existing.find(',', begin), existing.size());
        auto entry = std::string_view{existing}.substr(begin, comma - begin);
        begin = comma + 1;
        while(!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front())) != 0)
        {
            entry.remove_prefix(1);
        }
        while(!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back())) != 0)
        {
            entry.remove_suffix(1);
        }
        if(!entry.empty())
        {
            listed.emplace(entry);
        }
    }

    std::string result = existing;
    for(const auto& name : loaded)
    {
        if(name.empty() || std::find(asked.begin(), asked.end(), name) != asked.end()
           || !listed.insert(name).second)
        {
            continue;
        }
        if(!result.empty())
        {
            result += ',';
        }
        result += name;
    }
    return result;
}

} // namespace hipdnn_corpus_gen
