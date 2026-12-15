// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// CacheRoot resolves the single root directory hipDNN's on-disk caches (winner cache,
// autotune cache, and future consumers) share, one subdirectory per consumer beneath it.

#if defined(_WIN32)
#include <algorithm>
#include <cwctype>
#endif
#include <atomic>
#include <filesystem>
#include <hipdnn_data_sdk/Visibility.hpp>
#include <hipdnn_data_sdk/logging/Logger.hpp>
#include <hipdnn_data_sdk/utilities/CacheRootDefaults.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <string>
#include <string_view>
#include <system_error>

namespace hipdnn_data_sdk::utilities
{

/// True if `HIPDNN_DISABLE_CACHE` is set to a recognized truthy value, matching the token
/// set `HIPDNN_FORCE_BENCHMARKING` accepts (case-insensitive, whitespace-trimmed). Unset,
/// empty, or any other value is treated as not-disabled, so a typo fails open rather than
/// silently disabling the cache.
inline bool cacheDisabledByEnv()
{
    const std::string normalized = toLower(trim(getEnv("HIPDNN_DISABLE_CACHE")));
    return normalized == "1" || normalized == "true" || normalized == "on" || normalized == "yes"
           || normalized == "enable" || normalized == "enabled";
}

namespace detail
{

/// Set once this shared object has warned that the cache root still starts with an unexpanded
/// '~', so the warning is not repeated on every cache access. Tests reset it to observe the
/// warning again.
HIPDNN_HIDDEN inline std::atomic<bool>& unexpandedCacheRootWarned()
{
    static std::atomic<bool> s_warned{false};
    return s_warned;
}

/// Warns, once per shared object while WARN logging is enabled, that @p rawPath still starts
/// with an unexpanded home token, so on-disk caching is off. @p fromEnv tells whether @p rawPath
/// is the value of HIPDNN_CACHE_DIR or the built-in default. @p homeIsSet tells whether
/// @p homeVariable is set: when it is unset no token can be expanded, and when it is set the
/// token is a form the expansion does not handle, such as `~user`.
inline void warnUnexpandedCacheRoot(const std::string& rawPath,
                                    bool fromEnv,
                                    const char* homeVariable,
                                    bool homeIsSet)
{
    if(!::hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_WARN)
       || unexpandedCacheRootWarned().exchange(true))
    {
        return;
    }

    const std::string subject = fromEnv
                                    ? "HIPDNN_CACHE_DIR='" + rawPath + "'"
                                    : "HIPDNN_CACHE_DIR is unset and its default '" + rawPath + "'";
    const std::string reason
        = homeIsSet ? std::string(" starts with a '~' form that is not expanded (only a leading '~'"
                                  " alone or followed by a path separator is)")
                    : " cannot be expanded because " + std::string(homeVariable) + " is unset";
    HIPDNN_SDK_LOG_WARN(subject << reason << "; on-disk caching is disabled");
}

} // namespace detail

#if defined(_WIN32)
namespace detail
{
/// True if @p path still begins with the literal token `%userprofile%`, matched
/// case-insensitively exactly as expandUserW() matches it, and followed by `/`, `\`, or
/// end-of-string. expandUserW() replaces a qualifying leading token with USERPROFILE's
/// value, so a path that still starts with the token means USERPROFILE was unset -- not
/// that the caller asked for a directory literally named "%userprofile%".
inline bool startsWithUserProfileToken(const std::wstring& path)
{
    static const std::wstring s_kUserProfileToken = L"%userprofile%";
    std::wstring lowerPath = path;
    std::transform(lowerPath.begin(), lowerPath.end(), lowerPath.begin(), ::towlower);
    return lowerPath.size() >= s_kUserProfileToken.size()
           && lowerPath.compare(0, s_kUserProfileToken.size(), s_kUserProfileToken) == 0
           && (lowerPath.size() == s_kUserProfileToken.size()
               || path[s_kUserProfileToken.size()] == L'/'
               || path[s_kUserProfileToken.size()] == L'\\');
}
} // namespace detail
#endif

/// Expands a UTF-8 cache root path string (`~` on POSIX; `~` or `%USERPROFILE%` on Windows)
/// without creating anything. Returns an empty path if @p utf8Path is empty or still starts with
/// an unexpanded home token (`~user`, or unset `HOME`/`USERPROFILE`), so callers never create a
/// literal `~` directory in the working directory. Never throws.
inline std::filesystem::path expandCacheRootPath(std::string_view utf8Path)
{
    try
    {
        if(utf8Path.empty())
        {
            return {};
        }
#if defined(_WIN32)
        const std::wstring rawWide
            = std::filesystem::u8path(utf8Path.begin(), utf8Path.end()).wstring();
        std::wstring expanded = expandUserW(rawWide);
        if(expanded.empty() || expanded.front() == L'~'
           || detail::startsWithUserProfileToken(expanded))
        {
            return {};
        }
        return {std::move(expanded)};
#else
        std::string expanded = expandUser(std::string(utf8Path));
        if(expanded.empty() || expanded.front() == '~')
        {
            return {};
        }
        return {std::move(expanded)};
#endif
    }
    catch(...)
    {
        return {};
    }
}

/// The cache root as configured, before anything is created.
struct ResolvedCacheRoot
{
    /// The root, or empty if caching is disabled or the root cannot be resolved.
    std::filesystem::path path;
    /// True if the root came from `HIPDNN_CACHE_DIR` rather than the built-in default.
    bool fromEnv = false;
};

/// Resolves hipDNN's shared on-disk cache root without creating anything.
///
/// `HIPDNN_DISABLE_CACHE` is checked first: if set to a truthy value, this returns an
/// empty path unconditionally -- see cacheDisabledByEnv(). Otherwise, resolution order is:
/// `HIPDNN_CACHE_DIR` if set to a non-empty value, otherwise a CMake-baked per-platform
/// default (`~/.cache/hipdnn/` on Linux, `%USERPROFILE%\.hipdnn\cache\` on Windows),
/// passed through expandUser() so a leading `~`/`%USERPROFILE%` follows $HOME at run
/// time. `HIPDNN_CACHE_DIR` is read with getSecureEnv(): a cache can hold code that runs on
/// the GPU, so a setuid process ignores it (RFC 0026 §9.3).
///
/// On Windows this is composed entirely in UTF-16 (getSecureEnvW()/expandUserW()), never
/// through the narrow getEnv()/expandUser(): GetEnvironmentVariableA transcodes the
/// natively-UTF-16 environment through the process ANSI code page, while
/// std::filesystem::path's narrow constructor is interpreted as UTF-8 by MSVC's
/// implementation. Those two encodings disagree for any non-ASCII byte -- e.g. a
/// non-ASCII account name in `%USERPROFILE%` -- which would otherwise corrupt the path
/// and fail `create_directories` silently, defeating the CreateFileW the design
/// (LineStore.hpp) chose specifically to support such paths.
///
/// Never throws. Reading a cache must create nothing (RFC 0026 contract rule C3), so readers
/// use this and create the root only when they first write.
inline ResolvedCacheRoot resolveCacheRoot()
{
    if(cacheDisabledByEnv())
    {
        return {};
    }

#if defined(_WIN32)
    // HIPDNN_DATA_SDK_CACHE_ROOT_DEFAULT is a CMake-baked literal composed only of ASCII
    // characters (see data_sdk/CMakeLists.txt), so widening it byte-for-byte is exact --
    // no transcoding step is involved, unlike the environment reads below.
    std::wstring rawPath = getSecureEnvW(L"HIPDNN_CACHE_DIR");
    const bool fromEnv = !rawPath.empty();
    if(!fromEnv)
    {
        const std::string_view defaultNarrow = HIPDNN_DATA_SDK_CACHE_ROOT_DEFAULT;
        rawPath.assign(defaultNarrow.begin(), defaultNarrow.end());
    }

    const std::wstring expanded = expandUserW(rawPath);
    // expandUserW() returns its input unchanged when USERPROFILE is unset, and for a '~' not
    // followed by a separator (`~user`), so a surviving leading '~' or '%userprofile%' is a
    // home directory that cannot be resolved, not a request for a directory with that literal
    // name. Creating it would silently make the cache per-working-directory. Empty is what
    // every caller already treats as "no disk cache".
    if(expanded.empty() || expanded.front() == L'~' || detail::startsWithUserProfileToken(expanded))
    {
        detail::warnUnexpandedCacheRoot(detail::pathForDiagnostic(std::filesystem::path(rawPath)),
                                        fromEnv,
                                        "USERPROFILE",
                                        !getEnvW(L"USERPROFILE").empty());
        return {{}, fromEnv};
    }

    return {std::filesystem::path(expanded), fromEnv};
#else
    std::string rawPath = getSecureEnv("HIPDNN_CACHE_DIR");
    const bool fromEnv = !rawPath.empty();
    if(!fromEnv)
    {
        rawPath = HIPDNN_DATA_SDK_CACHE_ROOT_DEFAULT;
    }

    const std::string expanded = expandUser(rawPath);
    // expandUser() returns its input unchanged when HOME is unset, and for a '~' not followed by
    // '/' (`~user`), so a surviving leading '~' is a home directory that cannot be resolved, not a
    // request for a directory named "~". Creating it would silently make the cache
    // per-working-directory. Empty is what every caller already treats as "no disk cache".
    if(expanded.empty() || expanded.front() == '~')
    {
        detail::warnUnexpandedCacheRoot(rawPath, fromEnv, "HOME", !getEnv("HOME").empty());
        return {{}, fromEnv};
    }

    return {std::filesystem::path(expanded), fromEnv};
#endif
}

/// Resolves and ensures the existence of hipDNN's shared on-disk cache root directory.
///
/// Resolution is resolveCacheRoot(); the directory is then created if absent.
///
/// Never throws. If the resolved path cannot be created or is unusable (e.g. it exists as
/// a file), returns an empty/invalid path -- callers must fall back to in-memory-only
/// behavior. This is also the caching-disabled return value, so every caller already
/// treats an empty root as "no disk cache" without a separate disabled check.
///
/// @return The cache root directory, guaranteed to exist, on success; an empty/invalid
///     path if disabled via `HIPDNN_DISABLE_CACHE`, or on any resolution or filesystem
///     failure.
inline std::filesystem::path cacheRoot()
{
    std::filesystem::path resolved = resolveCacheRoot().path;
    if(resolved.empty())
    {
        return {};
    }

    std::error_code failed;
    std::filesystem::create_directories(resolved, failed);
    // The error_code overload of is_directory(): the throwing one would break this
    // function's never-throws contract if the path became unreadable after creation.
    std::error_code queryFailed;
    if(failed || !std::filesystem::is_directory(resolved, queryFailed))
    {
        // Creation failed, or the path already existed as something other than a
        // directory -- either way, no on-disk cache is available.
        return {};
    }

    return resolved;
}

} // namespace hipdnn_data_sdk::utilities
