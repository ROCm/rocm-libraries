// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CacheConfig.hpp"
#include "PlatformUtils.hpp"
#include "heuristics/DeviceProperties.hpp"
#include "logging/Logging.hpp"

#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/CacheRoot.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>

#include <algorithm>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <regex>
#include <system_error>
#if defined(_WIN32)
#include <aclapi.h>
#include <sddl.h>
#endif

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

bool isFalsy(const std::string& raw)
{
    const auto value = toLower(trim(raw));
    return value == "0" || value == "false" || value == "off" || value == "no" || value == "disable"
           || value == "disabled";
}

constexpr std::string_view FILE_SCHEME = "file://";
/// Longest cache-l2.conf read; anything beyond is ignored.
constexpr std::streamsize MAX_CONF_BYTES = std::streamsize{64} * 1024;

/// True if @p text starts with `scheme://`, the scheme being a letter followed by letters,
/// digits, `+`, `-` or `.` (RFC 3986).
bool hasScheme(std::string_view text)
{
    const auto separator = text.find("://");
    if(separator == std::string_view::npos || separator == 0)
    {
        return false;
    }
    const auto isAlpha = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
    const auto isSchemeChar = [&isAlpha](char c) {
        return isAlpha(c) || (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.';
    };
    if(!isAlpha(text.front()))
    {
        return false;
    }
    for(size_t i = 1; i < separator; ++i)
    {
        if(!isSchemeChar(text[i]))
        {
            return false;
        }
    }
    return true;
}

std::vector<std::string> splitSources(std::string_view text, char separator)
{
    std::vector<std::string> sources;
    size_t start = 0;
    while(start < text.size())
    {
        const auto end = text.find(separator, start);
        const auto stop = end == std::string_view::npos ? text.size() : end;
        const auto item = trim(std::string(text.substr(start, stop - start)));
        start = stop + 1;
        if(item.empty() || (separator == '\n' && item.front() == '#'))
        {
            continue;
        }
        sources.push_back(normalizeL2Source(item));
    }
    return sources;
}

/// The `gcnArchName` of each visible HIP device, in device order, or nothing if the devices
/// cannot be enumerated. A failure is logged; the caller runs once per process, so it is logged
/// once. No device at all is not a failure: such a process has no shipped code to read.
std::optional<std::vector<std::string>> visibleDeviceArches()
{
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if(status != hipSuccess)
    {
        // Leave no error behind for the caller's hipGetLastError().
        (void)hipGetLastError();
        if(status == hipErrorNoDevice)
        {
            return std::vector<std::string>{};
        }
        HIPDNN_BACKEND_LOG_WARN("unified cache: cannot enumerate HIP devices ({}); no shipped "
                                "cache is read",
                                hipGetErrorString(status));
        return std::nullopt;
    }
    std::vector<std::string> arches;
    arches.reserve(static_cast<size_t>(std::max(count, 0)));
    try
    {
        for(int device = 0; device < count; ++device)
        {
            arches.push_back(heuristics::queryDeviceProperties(device).architecture_name);
        }
    }
    catch(const std::exception& error)
    {
        HIPDNN_BACKEND_LOG_WARN("unified cache: {}; no shipped cache is read", error.what());
        return std::nullopt;
    }
    return arches;
}

std::vector<std::string> readSiteConfAt(const std::filesystem::path& path)
{
    std::ifstream conf(path, std::ios::binary);
    if(!conf)
    {
        return {};
    }
    std::string text(static_cast<size_t>(MAX_CONF_BYTES), '\0');
    conf.read(text.data(), MAX_CONF_BYTES);
    text.resize(static_cast<size_t>(conf.gcount()));
    return parseL2ConfFile(text);
}

#if defined(_WIN32)
/// True when @p target is not a reparse point, is owned by Administrators or SYSTEM, and has a
/// non-null DACL whose write-capable ACEs belong only to Administrators, SYSTEM or
/// TrustedInstaller (§11.2).
bool isAdminOnlyWindowsPath(const std::filesystem::path& target, bool mustBeDirectory)
{
    constexpr DWORD WRITE_MASK = FILE_WRITE_DATA | FILE_APPEND_DATA | FILE_WRITE_EA
                                 | FILE_WRITE_ATTRIBUTES | DELETE | WRITE_DAC | WRITE_OWNER
                                 | GENERIC_WRITE | GENERIC_ALL;
    HANDLE handle = ::CreateFileW(target.c_str(),
                                  READ_CONTROL | FILE_READ_ATTRIBUTES,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr,
                                  OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                                  nullptr);
    if(handle == INVALID_HANDLE_VALUE)
    {
        return false;
    }
    BY_HANDLE_FILE_INFORMATION info{};
    if(!::GetFileInformationByHandle(handle, &info)
       || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
       || (((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) != mustBeDirectory))
    {
        ::CloseHandle(handle);
        return false;
    }

    PSID ownerSid = nullptr;
    PACL dacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    const DWORD status = ::GetSecurityInfo(handle,
                                           SE_FILE_OBJECT,
                                           OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                                           &ownerSid,
                                           nullptr,
                                           &dacl,
                                           nullptr,
                                           &sd);
    ::CloseHandle(handle);
    if(status != ERROR_SUCCESS)
    {
        return false;
    }
    PSID trustedInstallerSid = nullptr;
    ::ConvertStringSidToSidW(L"S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",
                             &trustedInstallerSid);
    const auto isAdminPrincipal = [&](PSID sid) {
        if(sid == nullptr || !::IsValidSid(sid))
        {
            return false;
        }
        if(::IsWellKnownSid(sid, WinLocalSystemSid) != FALSE
           || ::IsWellKnownSid(sid, WinBuiltinAdministratorsSid) != FALSE)
        {
            return true;
        }
        return trustedInstallerSid != nullptr && ::EqualSid(sid, trustedInstallerSid) != FALSE;
    };

    bool ok = isAdminPrincipal(ownerSid) && dacl != nullptr;
    if(ok)
    {
        ACL_SIZE_INFORMATION aclInfo{};
        ok = ::GetAclInformation(dacl, &aclInfo, sizeof(aclInfo), AclSizeInformation) != FALSE;
        for(DWORD i = 0; ok && i < aclInfo.AceCount; ++i)
        {
            void* rawAce = nullptr;
            if(!::GetAce(dacl, i, &rawAce))
            {
                ok = false;
                break;
            }
            const auto* header = static_cast<const ACE_HEADER*>(rawAce);
            if(header->AceType == ACCESS_ALLOWED_ACE_TYPE)
            {
                const auto* allowed = static_cast<const ACCESS_ALLOWED_ACE*>(rawAce);
                PSID aceSid = const_cast<DWORD*>(&allowed->SidStart);
                if((allowed->Mask & WRITE_MASK) != 0 && !isAdminPrincipal(aceSid))
                {
                    ok = false;
                }
            }
        }
    }
    if(trustedInstallerSid != nullptr)
    {
        ::LocalFree(trustedInstallerSid);
    }
    if(sd != nullptr)
    {
        ::LocalFree(sd);
    }
    return ok;
}
#endif

/// Site L2 sources from `<install prefix>/etc/hipdnn/cache-l2.conf` followed by the system-wide
/// file (`/etc/hipdnn/cache-l2.conf` on Linux; `%ProgramData%\hipdnn\cache-l2.conf` on Windows if
/// admin-only), read once per process with no HIP calls (§11.2).
const std::vector<std::string>& defaultSiteL2Sources()
{
    static const std::vector<std::string> s_site = [] {
        std::vector<std::string> site;
        try
        {
            const auto moduleDirectory
                = hipdnn_backend::platform_utilities::getCurrentModuleDirectory();
            std::filesystem::path installConf;
            if(!moduleDirectory.empty() && moduleDirectory.has_parent_path())
            {
                installConf = moduleDirectory.parent_path() / "etc" / "hipdnn" / "cache-l2.conf";
                site = readSiteConfAt(installConf);
            }
#if defined(_WIN32)
            auto programData = hipdnn_data_sdk::utilities::getSecureEnvW(L"ProgramData");
            if(programData.empty())
            {
                programData = L"C:\\ProgramData";
            }
            const auto systemDir = std::filesystem::path(programData) / "hipdnn";
            const auto systemConf = systemDir / "cache-l2.conf";
            std::error_code sameErr;
            if((installConf.empty()
                || !std::filesystem::equivalent(installConf, systemConf, sameErr))
               && isAdminOnlyWindowsPath(systemDir, true)
               && isAdminOnlyWindowsPath(systemConf, false))
            {
                auto sys = readSiteConfAt(systemConf);
                site.insert(site.end(),
                            std::make_move_iterator(sys.begin()),
                            std::make_move_iterator(sys.end()));
            }
#else
            const std::filesystem::path systemConf("/etc/hipdnn/cache-l2.conf");
            std::error_code sameErr;
            if(installConf.empty()
               || !std::filesystem::equivalent(installConf, systemConf, sameErr))
            {
                auto sys = readSiteConfAt(systemConf);
                site.insert(site.end(),
                            std::make_move_iterator(sys.begin()),
                            std::make_move_iterator(sys.end()));
            }
#endif
        }
        catch(...)
        {
            return site;
        }
        return site;
    }();
    return s_site;
}

/// True if @p arch can name a directory as it is: letters, digits, `-` and `_` only. The arch
/// comes from the driver, so nothing else may reach a path.
bool isPlainArchName(std::string_view arch)
{
    return !arch.empty() && std::all_of(arch.begin(), arch.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
               || c == '-' || c == '_';
    });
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
    config.l2Sources = parseL2SourceList(getSecureEnv("HIPDNN_CACHE_L2"));
    config.l2Defaults = !isFalsy(getSecureEnv("HIPDNN_CACHE_L2_DEFAULTS"));
    if(config.l2Defaults)
    {
        config.l2SiteSources = defaultSiteL2Sources();
        config.resolveDefaultShipped = true;
    }
    const auto writer = getSecureEnv("HIPDNN_CACHE_L2_WRITER");
    if(const auto mode = parseL2WriterMode(writer))
    {
        config.l2Writer = *mode;
    }
    else
    {
        config.l2WriterUnrecognized = writer;
    }
    return config;
}

std::optional<L2WriterMode> parseL2WriterMode(std::string_view text)
{
    const auto value = toLower(trim(std::string(text)));
    if(value.empty() || value == "off")
    {
        return L2WriterMode::OFF;
    }
    if(value == "this-process")
    {
        return L2WriterMode::THIS_PROCESS;
    }
    if(value == "all")
    {
        return L2WriterMode::ALL;
    }
    return std::nullopt;
}

std::string normalizeL2Source(std::string_view text)
{
    auto source = trim(std::string(text));
    if(source.empty() || hasScheme(source))
    {
        return source;
    }
    return std::string(FILE_SCHEME) + source;
}

std::vector<std::string> parseL2SourceList(std::string_view text)
{
    return splitSources(text, ';');
}

std::vector<std::string> parseL2ConfFile(std::string_view text)
{
    // Items are trimmed, which also drops the '\r' of a file written on Windows.
    return splitSources(text, '\n');
}

std::optional<std::filesystem::path> fileSourcePath(const std::string& url)
{
    if(url.compare(0, FILE_SCHEME.size(), FILE_SCHEME) != 0 || url.size() == FILE_SCHEME.size())
    {
        return std::nullopt;
    }
    return std::filesystem::u8path(url.substr(FILE_SCHEME.size()));
}

const std::vector<std::string>& defaultShippedL2Sources()
{
    static const std::vector<std::string> s_shipped = [] {
        try
        {
            const auto moduleDirectory
                = hipdnn_backend::platform_utilities::getCurrentModuleDirectory();
            if(moduleDirectory.empty() || !moduleDirectory.has_parent_path())
            {
                return std::vector<std::string>{};
            }
            const auto prefix = moduleDirectory.parent_path();
            std::error_code dirError;
            if(!std::filesystem::is_directory(prefix / "share" / "hipdnn" / "cache", dirError))
            {
                // Avoid initializing HIP when no shipped cache directory is installed at all.
                return std::vector<std::string>{};
            }
            const auto arches = visibleDeviceArches();
            return readInstalledL2Sources(prefix, arches.value_or(std::vector<std::string>{}))
                .shipped;
        }
        catch(...)
        {
            return std::vector<std::string>{};
        }
    }();
    return s_shipped;
}

InstalledL2Sources readInstalledL2Sources(const std::filesystem::path& prefix,
                                          const std::vector<std::string>& arches)
{
    InstalledL2Sources sources;
    try
    {
        sources.site = readSiteConfAt(prefix / "etc" / "hipdnn" / "cache-l2.conf");
        const auto shippedRoot = prefix / "share" / "hipdnn" / "cache";
        std::vector<std::string_view> seen;
        for(const auto& arch : arches)
        {
            const auto base = hipdnn_plugin_sdk::stripArchFeatures(arch);
            if(!isPlainArchName(base) || std::find(seen.begin(), seen.end(), base) != seen.end())
            {
                continue;
            }
            seen.push_back(base);
            const auto shipped = shippedRoot / std::filesystem::u8path(base.begin(), base.end());
            std::error_code failed;
            if(std::filesystem::is_directory(shipped, failed))
            {
                sources.shipped.push_back(std::string(FILE_SCHEME) + shipped.u8string());
            }
        }
    }
    catch(...)
    {
        return sources;
    }
    return sources;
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
