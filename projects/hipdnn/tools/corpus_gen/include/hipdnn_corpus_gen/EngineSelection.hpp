// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <set>
#include <string>
#include <string_view>
#include <vector>

/// @file EngineSelection.hpp
/// @brief Which loaded engines a run leaves out of its applicability queries, and how a point
/// is put to the engines it asks.
///
/// A plugin answers an engine's applicability question by evaluating every engine it
/// registered, so a run that asks one engine still pays for all of them. The kernel ingestor
/// skips any engine named in `HIPDNN_DISABLE_ENGINES` when it loads, so corpus_gen names every
/// engine it was not asked about there and reloads the plugins.
namespace hipdnn_corpus_gen
{

namespace detail
{
/// @brief The non-empty, whitespace-trimmed entries of a `HIPDNN_DISABLE_ENGINES` value.
///
/// Mirrors the split in the descriptor loader's `isEngineDisabled` (DescriptorLoader.hpp),
/// which is a plugin SDK internal, so that corpus_gen reads the list as the loader does.
inline std::vector<std::string_view> disabledEntries(std::string_view list)
{
    std::vector<std::string_view> entries;
    for(size_t begin = 0; begin <= list.size();)
    {
        const auto comma = std::min(list.find(',', begin), list.size());
        auto entry = list.substr(begin, comma - begin);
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
            entries.push_back(entry);
        }
    }
    return entries;
}

/// @brief Whether one of @p entries names the engine @p name, as `isEngineDisabled` matches
/// it: the name itself, or the 64-bit id it hashes to in decimal or (any case) `0x` hex.
///
/// The loader also matches the engine's UED UUID, which a loaded engine does not report; an
/// engine the caller lists by UUID alone is then listed again by name, which disables nothing
/// more.
inline bool namesEngine(const std::vector<std::string_view>& entries, const std::string& name)
{
    const auto id = hipdnn_data_sdk::utilities::engineNameToId(name);
    const auto decimal = std::to_string(id);
    const auto hex = hipdnn_data_sdk::utilities::formatEngineIdHex(id);
    const auto isHex = [&hex](std::string_view entry) {
        return entry.size() == hex.size()
               && std::equal(entry.begin(), entry.end(), hex.begin(), [](char a, char b) {
                      return std::tolower(static_cast<unsigned char>(a))
                             == std::tolower(static_cast<unsigned char>(b));
                  });
    };
    return std::any_of(entries.begin(), entries.end(), [&](std::string_view entry) {
        return entry == name || entry == decimal || isHex(entry);
    });
}
} // namespace detail

/// @brief The `HIPDNN_DISABLE_ENGINES` value for a run that asks only @p asked.
///
/// @p existing (the caller's own value) is kept as written, followed by every engine of
/// @p loaded that is neither asked nor already listed (by name or id, as the loader reads the
/// list), comma-separated. Returns @p existing unchanged when nothing is added, so the caller
/// can tell whether a reload buys anything. Entries the ingestor does not register (engines a
/// plugin implements in code) are harmless: the variable ignores names that match nothing.
inline std::string disabledEngines(const std::vector<std::string>& loaded,
                                   const std::vector<std::string>& asked,
                                   const std::string& existing)
{
    const auto listed = detail::disabledEntries(existing);
    std::set<std::string, std::less<>> added;
    std::string result = existing;
    for(const auto& name : loaded)
    {
        if(name.empty() || std::find(asked.begin(), asked.end(), name) != asked.end()
           || detail::namesEngine(listed, name) || !added.insert(name).second)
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

/// @brief Whether each of the @p engines a run asks serves a point.
///
/// @p prepare makes what the engines are asked about (the point's graph) once and says whether
/// it could; @p ask(index) asks engine @p index about it. The engines are asked in order and
/// the first refusal ends it: a point is admitted only if every engine serves it, and the
/// engines after a refusal are not asked. Nothing is asked when @p prepare fails.
template <typename Prepare, typename Ask>
bool everyEngineServes(size_t engines, Prepare&& prepare, Ask&& ask)
{
    if(!prepare())
    {
        return false;
    }
    for(size_t index = 0; index < engines; ++index)
    {
        if(!ask(index))
        {
            return false;
        }
    }
    return true;
}

} // namespace hipdnn_corpus_gen
