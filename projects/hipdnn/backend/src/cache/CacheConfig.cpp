// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheConfig.hpp"
#include "HipdnnException.hpp"
#include "logging/Logging.hpp"

#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>

#include <array>
#include <charconv>
#include <limits>
#include <mutex>
#include <unordered_set>

namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::getEnv;
using hipdnn_data_sdk::utilities::getSecureEnv;
using hipdnn_data_sdk::utilities::toLower;
using hipdnn_data_sdk::utilities::trim;

bool isTruthy(const std::string& raw)
{
    const auto value = toLower(trim(raw));
    return value == "1" || value == "true" || value == "on" || value == "yes" || value == "enable"
           || value == "enabled";
}

bool isUriSchemeChar(char c, bool first) noexcept
{
    const bool alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if(first)
    {
        return alpha;
    }
    return alpha || (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.';
}

bool hasValidUriScheme(std::string_view scheme) noexcept
{
    if(scheme.empty() || !isUriSchemeChar(scheme.front(), true))
    {
        return false;
    }
    for(size_t i = 1; i < scheme.size(); ++i)
    {
        if(!isUriSchemeChar(scheme[i], false))
        {
            return false;
        }
    }
    return true;
}

constexpr std::string_view WHITESPACE = " \t\n\r\f\v";
constexpr std::string_view PARAMETER_SEPARATORS = "?&;# \t\n\r\f\v";

// Decode only the name, once, after finding the raw delimiters. In particular, %26 and %3B
// in a value are data, not the start of another parameter. Keep the original spelling for logs.
bool isSecretParameter(std::string_view name)
{
    constexpr std::string_view LONGEST_NAME = "x-amz-signature";
    std::array<char, LONGEST_NAME.size()> decoded{};
    size_t length = 0;
    while(!name.empty())
    {
        char c = name.front();
        name.remove_prefix(1);
        if(c == '%')
        {
            const auto hex = name.substr(0, 2);
            unsigned int byte = 0;
            if(hex.size() != 2
               || std::from_chars(hex.data(), hex.data() + hex.size(), byte, 16).ptr
                      != hex.data() + hex.size())
            {
                return false;
            }
            c = static_cast<char>(byte);
            name.remove_prefix(2);
        }
        if(length == decoded.size())
        {
            return false;
        }
        decoded[length++] = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    }
    const std::string_view key(decoded.data(), length);
    return key == "password" || key == "passwd" || key == "token" || key == "access_token"
           || key == "api_key" || key == "secret" || key == "signature" || key == LONGEST_NAME;
}

struct StoreParameter
{
    std::string_view name;
    size_t valueStart;
};

std::optional<StoreParameter> storeParameter(std::string_view text)
{
    const auto end = text.find_first_of("=?&;# \t\n\r\f\v");
    if(end == 0 || end == std::string_view::npos)
    {
        return std::nullopt;
    }
    const auto equals = text.find_first_not_of(WHITESPACE, end);
    if(equals == std::string_view::npos || text[equals] != '=')
    {
        return std::nullopt;
    }
    return StoreParameter{text.substr(0, end), equals + 1};
}

// A closing quote isn't the end of a value: hide any following bytes too. An unterminated
// quote consumes the rest rather than leaking a suffix after an embedded delimiter.
size_t secretValueLength(std::string_view value, bool connectionString)
{
    // Whitespace immediately after '=' is padding, not a connection-string separator, even
    // when the secret itself looks like another assignment (e.g. a padded base64 token).
    const auto first = value.find_first_not_of(WHITESPACE);
    char quote = '\0';
    for(size_t i = first; i < value.size(); ++i)
    {
        const char c = value[i];
        if(c == '\\' && i + 1 < value.size())
        {
            ++i;
        }
        else if(quote != '\0')
        {
            if(c == quote)
            {
                quote = '\0';
            }
        }
        else if((c == '\'' || c == '"') && (i == first || value[i - 1] == c))
        {
            // An apostrophe within an unquoted word is data, not an opening quote.
            quote = c;
        }
        else if(c == '&' || c == '#')
        {
            return i;
        }
        else if(c == ';' || (connectionString && WHITESPACE.find(c) != std::string_view::npos))
        {
            // Semicolons can also be password data. Only resume at another assignment.
            const auto next = value.find_first_not_of(WHITESPACE, i + 1);
            if(next == std::string_view::npos)
            {
                break;
            }
            if(storeParameter(value.substr(next)))
            {
                return i;
            }
            i = next - 1;
        }
    }
    return value.size();
}

void appendRedactedParameters(std::string& result, std::string_view text, bool connectionString)
{
    while(!text.empty())
    {
        const auto param = storeParameter(text);
        if(param && isSecretParameter(param->name))
        {
            result.append(param->name);
            result += "=***";
            text.remove_prefix(param->valueStart);
            text.remove_prefix(secretValueLength(text, connectionString));
            continue;
        }
        const auto separator = text.find_first_of(PARAMETER_SEPARATORS);
        if(separator == std::string_view::npos)
        {
            break;
        }
        result.append(text.substr(0, separator + 1));
        text.remove_prefix(separator + 1);
    }
    result.append(text);
}

#if defined(_WIN32)
bool isAsciiAlpha(char c) noexcept
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
#endif

void warnOnceForSetting(const char* tag, const std::string& key, const std::string& message)
{
    static auto* s_mutex = new std::mutex();
    static auto* s_seen = new std::unordered_set<std::string>();
    std::string composite(tag);
    composite.push_back('\0');
    composite.append(key);
    {
        const std::lock_guard<std::mutex> lock(*s_mutex);
        if(!s_seen->insert(std::move(composite)).second)
        {
            return;
        }
    }
    HIPDNN_BACKEND_LOG_WARN("unified cache: {}", message);
}

constexpr std::string_view FILE_SCHEME = "file://";
constexpr std::string_view LOCALHOST_AUTHORITY = "localhost";

} // namespace

std::optional<std::filesystem::path> parseFileStoreUrl(std::string_view text,
                                                       bool* unsupportedAuthority)
{
    if(unsupportedAuthority != nullptr)
    {
        *unsupportedAuthority = false;
    }
    if(text.size() < FILE_SCHEME.size())
    {
        return std::nullopt;
    }
    if(toLower(std::string(text.substr(0, FILE_SCHEME.size()))) != FILE_SCHEME)
    {
        return std::nullopt;
    }
    auto rawPath = trim(std::string(text.substr(FILE_SCHEME.size())));
    if(rawPath.empty())
    {
        return std::filesystem::path{};
    }
    // RFC 8089 §2: "file://localhost/<path>" is equivalent to "file:///<path>".
    if(rawPath.size() > LOCALHOST_AUTHORITY.size()
       && toLower(rawPath.substr(0, LOCALHOST_AUTHORITY.size())) == LOCALHOST_AUTHORITY
       && (rawPath[LOCALHOST_AUTHORITY.size()] == '/'
           || rawPath[LOCALHOST_AUTHORITY.size()] == '\\'))
    {
        rawPath.erase(0, LOCALHOST_AUTHORITY.size());
    }
#if defined(_WIN32)
    // RFC 8089 §E.2: "file:///C:/path" -> "C:/path".
    if(rawPath.size() >= 3 && (rawPath[0] == '/' || rawPath[0] == '\\') && isAsciiAlpha(rawPath[1])
       && rawPath[2] == ':')
    {
        rawPath.erase(0, 1);
    }
    const bool isLocalWin
        = rawPath[0] == '/' || rawPath[0] == '\\' || rawPath[0] == '~'
          || (rawPath.size() >= 2 && isAsciiAlpha(rawPath[0]) && rawPath[1] == ':')
          || toLower(rawPath.substr(0, 13)) == "%userprofile%";
    if(!isLocalWin)
    {
        const auto sep = rawPath.find_first_of("/\\");
        if(sep == std::string::npos || rawPath.substr(0, sep).find(':') != std::string::npos)
        {
            if(unsupportedAuthority != nullptr)
            {
                *unsupportedAuthority = true;
            }
            return std::filesystem::path{};
        }
        // Non-empty authority on Windows maps to UNC "\\server\share\...".
        return std::filesystem::path("\\\\" + rawPath);
    }
    return hipdnn_data_sdk::utilities::expandCacheRootPath(rawPath);
#else
    if(rawPath[0] != '/' && rawPath[0] != '~')
    {
        if(unsupportedAuthority != nullptr)
        {
            *unsupportedAuthority = true;
        }
        return std::filesystem::path{};
    }
    return hipdnn_data_sdk::utilities::expandCacheRootPath(rawPath);
#endif
}

namespace
{

struct ProgrammaticState
{
    std::mutex mutex;
    ProgrammaticCacheConfig config;
};

ProgrammaticState& programmaticState()
{
    static auto* s_state = new ProgrammaticState();
    return *s_state;
}

ProgrammaticCacheConfig snapshotProgrammaticConfig()
{
    auto& state = programmaticState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    return state.config;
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

std::optional<uint64_t> parseCacheSize(std::string_view text, bool allowZero)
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

    if((number == 0 && !allowZero) || number > (std::numeric_limits<uint64_t>::max() >> shift))
    {
        return std::nullopt;
    }
    return number << shift;
}

std::optional<uint64_t> parseCachePercent(std::string_view text)
{
    auto value = trim(std::string(text));
    if(!value.empty() && value.back() == '%')
    {
        value.pop_back();
    }
    if(value.empty() || value.size() > 2)
    {
        return std::nullopt;
    }
    uint64_t number = 0;
    for(const char c : value)
    {
        if(c < '0' || c > '9')
        {
            return std::nullopt;
        }
        number = number * 10 + static_cast<uint64_t>(c - '0');
    }
    return number;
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

void setProgrammaticCacheConfig(const ProgrammaticCacheConfig& next, bool hasActiveHandles)
{
    auto& state = programmaticState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if(state.config == next)
    {
        return;
    }
    if(hasActiveHandles)
    {
        throw HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED,
                              "Cannot set cache configuration with an active handle.");
    }
    state.config = next;
}

bool isCacheConfigOverriddenByEnv()
{
    if(hipdnn_data_sdk::utilities::cacheDisabledByEnv())
    {
        return true;
    }
    if(!trim(getSecureEnv("HIPDNN_CACHE_STORE_URL")).empty())
    {
        return true;
    }
    if(hipdnn_data_sdk::utilities::resolveCacheRoot().fromEnv)
    {
        return true;
    }
    for(const char* size : {"HIPDNN_CACHE_MAX_SIZE",
                            "HIPDNN_CACHE_MAX_ENTRIES",
                            "HIPDNN_CACHE_MAX_PINNED_SIZE",
                            "HIPDNN_CACHE_MAX_PINNED_ENTRIES",
                            "HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE",
                            "HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE"})
    {
        if(parseCacheSize(getSecureEnv(size)).has_value())
        {
            return true;
        }
    }
    if(parseCacheSize(getSecureEnv("HIPDNN_CACHE_L0_MAX_SIZE"), true).has_value()
       || parseCacheSize(getSecureEnv("HIPDNN_CACHE_L0_MAX_ENTRIES"), true).has_value()
       || parseCachePercent(getSecureEnv("HIPDNN_CACHE_MIN_FREE_PERCENT")).has_value())
    {
        return true;
    }
    std::vector<std::string> rejected;
    if(!parseNamespaceModes(getSecureEnv("HIPDNN_CACHE_NAMESPACES"), rejected).empty())
    {
        return true;
    }
    if(isTruthy(getEnv("HIPDNN_DISABLE_EXACT_ENGINE_CACHE"))
       || isTruthy(getSecureEnv("HIPDNN_CACHE_SHARED_L1"))
       || !getSecureEnv("HIPDNN_CACHE_SALT").empty())
    {
        return true;
    }
    return false;
}

CacheConfig resolveCacheConfig()
{
    const auto prog = snapshotProgrammaticConfig();
    CacheConfig config;

    const bool envDisabled = hipdnn_data_sdk::utilities::cacheDisabledByEnv();
    const auto envStoreUrl = trim(getSecureEnv("HIPDNN_CACHE_STORE_URL"));
    auto resolved = hipdnn_data_sdk::utilities::resolveCacheRoot();

    // RFC 0026 §11.2: HIPDNN_DISABLE_CACHE ranks above everything, and explicit location
    // variables (HIPDNN_CACHE_STORE_URL, HIPDNN_CACHE_DIR) rank above programmatic
    // hipdnnBackendSetCacheConfig_ext() settings, including persistenceDisabled = 1.
    if(envDisabled)
    {
        config.persistenceDisabled = true;
    }
    else if(!envStoreUrl.empty())
    {
        bool badAuthority = false;
        if(const auto filePath = parseFileStoreUrl(envStoreUrl, &badAuthority))
        {
            if(filePath->empty())
            {
                if(badAuthority)
                {
                    warnOnceForSetting("store_url_auth",
                                       envStoreUrl,
                                       "ignoring HIPDNN_CACHE_STORE_URL with unsupported file:// "
                                       "authority '"
                                           + redactStoreUrl(envStoreUrl)
                                           + "'; persistent cache disabled");
                }
                else
                {
                    warnOnceForSetting(
                        "store_url_empty",
                        envStoreUrl,
                        "HIPDNN_CACHE_STORE_URL '" + redactStoreUrl(envStoreUrl)
                            + "' resolved to an empty path; persistent cache disabled");
                }
                config.persistenceDisabled = true;
            }
            else
            {
                config.persistenceDisabled = false;
                config.root = *filePath;
                config.explicitRoot = true;
            }
        }
        else
        {
            config.persistenceDisabled = false;
            config.storeUrl = envStoreUrl;
        }
    }
    else if(resolved.fromEnv)
    {
        if(resolved.path.empty())
        {
            config.persistenceDisabled = true;
        }
        else
        {
            config.persistenceDisabled = false;
            config.root = std::move(resolved.path);
            config.explicitRoot = true;
        }
    }
    else
    {
        config.persistenceDisabled = prog.persistenceDisabled;
        if(!config.persistenceDisabled)
        {
            if(!prog.storeUrl.empty())
            {
                if(const auto filePath = parseFileStoreUrl(prog.storeUrl))
                {
                    config.root = *filePath;
                    config.explicitRoot = true;
                }
                else if(prog.storeUrl.find("://") == std::string::npos)
                {
                    config.root = hipdnn_data_sdk::utilities::expandCacheRootPath(prog.storeUrl);
                    config.explicitRoot = true;
                }
                else
                {
                    config.storeUrl = prog.storeUrl;
                }
            }
            else
            {
                config.root = std::move(resolved.path);
                config.explicitRoot = false;
            }
        }
    }

    const auto envMaxBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_SIZE"));
    const auto envMaxEntries = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_ENTRIES"));
    config.maxBytes = envMaxBytes ? envMaxBytes : prog.maxBytes;
    config.maxEntries = envMaxEntries ? envMaxEntries : prog.maxEntries;
    // The other limits have no programmatic setting; zero means "keep nothing" only for L0.
    config.l0MaxBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_L0_MAX_SIZE"), true);
    config.l0MaxEntries = parseCacheSize(getSecureEnv("HIPDNN_CACHE_L0_MAX_ENTRIES"), true);
    config.pinnedMaxBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_PINNED_SIZE"));
    config.pinnedMaxEntries = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_PINNED_ENTRIES"));
    config.maxRecordEntryBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE"));
    config.maxCodeEntryBytes = parseCacheSize(getSecureEnv("HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE"));
    config.minFreePercent = parseCachePercent(getSecureEnv("HIPDNN_CACHE_MIN_FREE_PERCENT"));

    const auto rawNamespaces = getSecureEnv("HIPDNN_CACHE_NAMESPACES");
    std::vector<std::string> rejected;
    config.namespaceModes = parseNamespaceModes(rawNamespaces, rejected);
    if(!rejected.empty())
    {
        std::string joined;
        for(size_t i = 0; i < rejected.size(); ++i)
        {
            if(i > 0)
            {
                joined += ", ";
            }
            joined += "'" + rejected[i] + "'";
        }
        warnOnceForSetting("namespaces",
                           rawNamespaces,
                           "ignoring malformed HIPDNN_CACHE_NAMESPACES item(s): " + joined);
    }
    config.selectionDisabled = isTruthy(getEnv("HIPDNN_DISABLE_EXACT_ENGINE_CACHE"));
    config.trace = isTruthy(getSecureEnv("HIPDNN_CACHE_TRACE"));
    config.verify = isTruthy(getSecureEnv("HIPDNN_CACHE_VERIFY"));
    config.salt = getSecureEnv("HIPDNN_CACHE_SALT");
    return config;
}

std::string redactStoreUrl(const std::string& url)
{
    try
    {
        std::string redacted;
        redacted.reserve(url.size());
        std::string_view remaining = url;
        // RFC 3986 §3.2: the authority component begins after "scheme://" and is terminated by
        // the next '/', '?', or '#', or the end of the URI. Stopping at '?' and '#' even when
        // '/path' is absent prevents '@' in query/fragment parameters (e.g.
        // "host:5432?user=a@b" or "u:p@host?user=a@b") from being mistaken for userinfo, while
        // percent-encoded delimiters inside userinfo (e.g. "%3F%23%2F") stay inside authority.
        const auto schemeEnd = remaining.find("://");
        if(schemeEnd != std::string_view::npos && hasValidUriScheme(remaining.substr(0, schemeEnd)))
        {
            const size_t authStart = schemeEnd + 3;
            const auto afterScheme = remaining.substr(authStart);
            const auto authority = afterScheme.substr(0, afterScheme.find_first_of("/?#"));
            const auto atPos = authority.rfind('@');
            if(atPos != std::string_view::npos)
            {
                const auto colonPos = authority.substr(0, atPos).find(':');
                if(colonPos != std::string_view::npos)
                {
                    redacted.append(remaining.substr(0, authStart + colonPos + 1));
                    redacted += "***";
                    remaining.remove_prefix(authStart + atPos);
                }
            }
        }
        const bool connectionString
            = schemeEnd == std::string_view::npos && url.find('?') == std::string::npos;
        appendRedactedParameters(redacted, remaining, connectionString);
        return redacted;
    }
    catch(...)
    {
        return "<store url>";
    }
}

} // namespace hipdnn_backend::cache
