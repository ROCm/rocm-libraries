// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheConfig.hpp"

#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>

#include <limits>
#include <regex>

namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::getSecureEnv;
using hipdnn_data_sdk::utilities::toLower;
using hipdnn_data_sdk::utilities::trim;

bool isTruthy(const std::string& raw)
{
    const auto value = toLower(trim(raw));
    return value == "1" || value == "true" || value == "on" || value == "yes" || value == "enable"
           || value == "enabled";
}

std::optional<NamespaceMode> parseMode(std::string_view text)
{
    const auto value = toLower(trim(std::string(text)));
    if(value == "off")
    {
        return NamespaceMode::OFF;
    }
    if(value == "memory")
    {
        return NamespaceMode::MEMORY;
    }
    if(value == "local")
    {
        return NamespaceMode::LOCAL;
    }
    if(value == "full")
    {
        return NamespaceMode::FULL;
    }
    return std::nullopt;
}

std::vector<std::string_view> splitComponents(std::string_view text)
{
    std::vector<std::string_view> parts;
    size_t start = 0;
    while(start <= text.size())
    {
        const auto end = text.find('/', start);
        const auto stop = end == std::string_view::npos ? text.size() : end;
        parts.push_back(text.substr(start, stop - start));
        if(end == std::string_view::npos)
        {
            break;
        }
        start = end + 1;
    }
    return parts;
}

bool patternMatches(std::string_view pattern, std::string_view nameSpace)
{
    const auto patternParts = splitComponents(pattern);
    const auto nameParts = splitComponents(nameSpace);
    if(patternParts.size() != nameParts.size())
    {
        return false;
    }
    for(size_t i = 0; i < patternParts.size(); ++i)
    {
        if(patternParts[i] != "*" && patternParts[i] != nameParts[i])
        {
            return false;
        }
    }
    return true;
}

} // namespace

NamespaceMode CacheConfig::modeFor(std::string_view nameSpace) const
{
    if(selectionDisabled && nameSpace == "selection")
    {
        return NamespaceMode::OFF;
    }
    auto mode = NamespaceMode::FULL;
    for(const auto& [pattern, patternMode] : namespaceModes)
    {
        if(patternMatches(pattern, nameSpace))
        {
            mode = patternMode;
        }
    }
    return mode;
}

std::optional<uint64_t> parseCacheSize(std::string_view text)
{
    const auto value = trim(std::string(text));
    if(value.empty())
    {
        return std::nullopt;
    }

    uint64_t number = 0;
    size_t index = 0;
    for(; index < value.size() && value[index] >= '0' && value[index] <= '9'; ++index)
    {
        const auto digit = static_cast<uint64_t>(value[index] - '0');
        if(number > (std::numeric_limits<uint64_t>::max() - digit) / 10)
        {
            return std::nullopt;
        }
        number = number * 10 + digit;
    }
    if(index == 0)
    {
        return std::nullopt;
    }

    uint32_t shift = 0;
    const auto suffix = toLower(value.substr(index));
    if(suffix == "k" || suffix == "kb" || suffix == "kib")
    {
        shift = 10;
    }
    else if(suffix == "m" || suffix == "mb" || suffix == "mib")
    {
        shift = 20;
    }
    else if(suffix == "g" || suffix == "gb" || suffix == "gib")
    {
        shift = 30;
    }
    else if(suffix == "t" || suffix == "tb" || suffix == "tib")
    {
        shift = 40;
    }
    else if(!suffix.empty())
    {
        return std::nullopt;
    }

    if(number == 0 || number > (std::numeric_limits<uint64_t>::max() >> shift))
    {
        return std::nullopt;
    }
    return number << shift;
}

std::vector<std::pair<std::string, NamespaceMode>>
    parseNamespaceModes(std::string_view text, std::vector<std::string>& rejected)
{
    std::vector<std::pair<std::string, NamespaceMode>> modes;
    size_t start = 0;
    while(start < text.size())
    {
        const auto end = text.find(';', start);
        const auto stop = end == std::string_view::npos ? text.size() : end;
        const auto item = trim(std::string(text.substr(start, stop - start)));
        start = stop + 1;
        if(item.empty())
        {
            continue;
        }
        const auto equals = item.find('=');
        const auto mode
            = equals == std::string::npos ? std::nullopt : parseMode(item.substr(equals + 1));
        auto pattern = equals == std::string::npos ? std::string{} : trim(item.substr(0, equals));
        if(!mode || pattern.empty())
        {
            rejected.push_back(item);
            continue;
        }
        modes.emplace_back(std::move(pattern), *mode);
    }
    return modes;
}

CacheConfig resolveCacheConfig()
{
    CacheConfig config;
    config.persistenceDisabled = hipdnn_data_sdk::utilities::cacheDisabledByEnv();
    if(!config.persistenceDisabled)
    {
        auto resolved = hipdnn_data_sdk::utilities::resolveCacheRoot();
        config.root = std::move(resolved.path);
        config.explicitRoot = resolved.fromEnv;
    }
    config.maxBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_SIZE"));
    config.maxEntries = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_ENTRIES"));
    std::vector<std::string> rejected;
    config.namespaceModes = parseNamespaceModes(getSecureEnv("HIPDNN_CACHE_NAMESPACES"), rejected);
    config.selectionDisabled = isTruthy(getSecureEnv("HIPDNN_DISABLE_EXACT_ENGINE_CACHE"));
    config.trace = isTruthy(getSecureEnv("HIPDNN_CACHE_TRACE"));
    config.verify = isTruthy(getSecureEnv("HIPDNN_CACHE_VERIFY"));
    config.salt = getSecureEnv("HIPDNN_CACHE_SALT");
    config.storeUrl = getSecureEnv("HIPDNN_CACHE_STORE_URL");
    return config;
}

std::string redactStoreUrl(const std::string& url)
{
    try
    {
        static const std::regex s_uriPassword(R"(^([A-Za-z][A-Za-z0-9+.-]*://[^:/@]*):[^@]*@)");
        static const std::regex s_secretParam(
            R"(((?:^|[?&;\s])(?:password|passwd|token|access_token|api_key|secret|signature|x-amz-signature))\s*=\s*('[^']*'|"[^"]*"|[^&;\s]+))",
            std::regex::icase);
        const auto redacted = std::regex_replace(url, s_uriPassword, "$1:***@");
        return std::regex_replace(redacted, s_secretParam, "$1=***");
    }
    catch(...)
    {
        return "<store url>";
    }
}

} // namespace hipdnn_backend::cache
