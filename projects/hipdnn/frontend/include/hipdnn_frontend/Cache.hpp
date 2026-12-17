// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file Cache.hpp
 * @brief Frontend C++ API for discovering and configuring hipDNN cache backends (RFC 0026 §11.2).
 *
 * Provides process-wide C++ wrappers for enumerating available cache backends (the built-in
 * `file` backend plus any loaded `HIPDNN_PLUGIN_TYPE_CACHE` store plugins) and getting or setting
 * the active cache configuration.
 *
 * @code{.cpp}
 * #include <hipdnn_frontend.hpp>
 *
 * auto [backends, err] = hipdnn_frontend::getAvailableCacheBackends();
 *
 * hipdnn_frontend::CacheConfig cfg;
 * cfg.storeUrl = "postgresql://localhost:5432/hipdnn_cache";
 * auto setErr = hipdnn_frontend::setCacheConfig(cfg);
 * @endcode
 * @since 0.7.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/detail/BackendWrapper.hpp>

namespace hipdnn_frontend
{

/**
 * @struct CacheBackendInfo
 * @brief Metadata for an available hipDNN cache backend.
 * @since 0.7.0
 */
struct CacheBackendInfo
{
    /// Lowercase URL schemes served by this backend (e.g., `{"file"}` or `{"postgresql", "postgres"}`).
    std::vector<std::string> schemes;

    /// Owning component or plugin name (e.g., `"hipdnn_backend"` or `"custom_cache_plugin"`).
    std::string pluginName;

    /// Implementation version string.
    std::string pluginVersion;

    /// Plugin SDK C ABI version string.
    std::string apiVersion;

    /// True for hipDNN's built-in `"file"` store; false for dynamically loaded cache-store plugins.
    bool isBuiltIn = false;
};

/**
 * @struct CacheConfig
 * @brief Process-wide persistent cache configuration passed to `setCacheConfig()`.
 *
 * Environment variables (`HIPDNN_DISABLE_CACHE`, `HIPDNN_CACHE_STORE_URL`, `HIPDNN_CACHE_DIR`,
 * `HIPDNN_CACHE_MAX_SIZE`, `HIPDNN_CACHE_MAX_ENTRIES`, `HIPDNN_CACHE_NAMESPACES`,
 * `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`, `HIPDNN_CACHE_SHARED_L1`, `HIPDNN_CACHE_SALT`), when set,
 * override programmatic settings.
 * @since 0.7.0
 */
struct CacheConfig
{
    /// True to disable persistent caching while keeping in-process L0 memoization active.
    bool persistenceDisabled = false;

    /// Store location: empty for hipDNN's shipped `file://` default, a directory path or
    /// `"file://<path>"` for an explicit file-store root, or `"<scheme>://..."` for a loaded
    /// cache-store plugin.
    std::string storeUrl;

    /// Persistent store byte limit (`0` uses hipDNN's default: 10 GiB local, 256 MiB RAM-backed).
    uint64_t maxSizeBytes = 0;

    /// Persistent store entry limit (`0` uses hipDNN's default: 100,000).
    uint64_t maxEntries = 0;
};

/**
 * @struct EffectiveCacheConfig
 * @brief Effective process-wide cache configuration returned by `getCacheConfig()`.
 * @since 0.7.0
 */
struct EffectiveCacheConfig
{
    /// True when persistent caching is disabled.
    bool persistenceDisabled = false;

    /// Active store scheme (`"file"`, a plugin scheme such as `"postgresql"`, or empty when
    /// running in process memory only).
    std::string activeScheme;

    /// Effective store URL (with credentials redacted), or empty when running in memory only.
    std::string storeUrl;

    /// Effective persistent byte limit.
    uint64_t maxSizeBytes = 0;

    /// Effective persistent entry limit.
    uint64_t maxEntries = 0;

    /// True when one or more `HIPDNN_CACHE_*` / `HIPDNN_DISABLE_CACHE` environment variables are
    /// overriding programmatic cache configuration.
    bool overriddenByEnv = false;
};

namespace detail
{

inline std::vector<std::string> splitCacheSchemes(std::string_view text)
{
    std::vector<std::string> out;
    size_t start = 0;
    while(start <= text.size())
    {
        const auto end = std::min(text.find(';', start), text.size());
        if(end > start)
        {
            out.emplace_back(text.substr(start, end - start));
        }
        start = end + 1;
    }
    return out;
}

inline Error formatCacheBackendFailure(const std::shared_ptr<IHipdnnBackend>& backend,
                                       hipdnnStatus_t status,
                                       std::string_view prefix)
{
    std::array<char, 1024> backendErrMsg{};
    backend->getLastErrorString(backendErrMsg.data(), backendErrMsg.size());
    const char* detail
        = backendErrMsg[0] != '\0' ? backendErrMsg.data() : backend->getErrorString(status);
    return {ErrorCode::HIPDNN_BACKEND_ERROR, std::string{prefix} + " Backend error: " + detail};
}

} // namespace detail

/**
 * @brief Enumerate all available cache backends (built-in `"file"` plus loaded cache-store plugins).
 *
 * @return Pair of (`CacheBackendInfo` vector, `Error`); vector is empty on failure.
 * @since 0.7.0
 */
inline std::pair<std::vector<CacheBackendInfo>, Error> getAvailableCacheBackends()
{
    const auto backend = detail::hipdnnBackend();
    using hipdnn_data_sdk::utilities::bufferToString;

    size_t count = 0;
    auto status = backend->getCacheBackendCountExt(&count);
    if(status != HIPDNN_STATUS_SUCCESS)
    {
        return {{},
                detail::formatCacheBackendFailure(
                    backend, status, "Failed to get cache backend count.")};
    }

    std::vector<CacheBackendInfo> infos;
    infos.reserve(count);

    for(size_t i = 0; i < count; ++i)
    {
        size_t schemesLen = 0;
        size_t pluginNameLen = 0;
        size_t pluginVersionLen = 0;
        size_t apiVersionLen = 0;
        int isBuiltIn = 0;

        status = backend->getCacheBackendInfoExt(i,
                                                 nullptr,
                                                 &schemesLen,
                                                 nullptr,
                                                 &pluginNameLen,
                                                 nullptr,
                                                 &pluginVersionLen,
                                                 nullptr,
                                                 &apiVersionLen,
                                                 &isBuiltIn);
        if(status != HIPDNN_STATUS_SUCCESS)
        {
            return {{},
                    detail::formatCacheBackendFailure(
                        backend,
                        status,
                        "Failed to query cache backend info sizes for index " + std::to_string(i)
                            + ".")};
        }

        std::vector<char> schemesBuf(std::max<size_t>(schemesLen, 1));
        std::vector<char> pluginNameBuf(std::max<size_t>(pluginNameLen, 1));
        std::vector<char> pluginVersionBuf(std::max<size_t>(pluginVersionLen, 1));
        std::vector<char> apiVersionBuf(std::max<size_t>(apiVersionLen, 1));

        status = backend->getCacheBackendInfoExt(i,
                                                 schemesBuf.data(),
                                                 &schemesLen,
                                                 pluginNameBuf.data(),
                                                 &pluginNameLen,
                                                 pluginVersionBuf.data(),
                                                 &pluginVersionLen,
                                                 apiVersionBuf.data(),
                                                 &apiVersionLen,
                                                 &isBuiltIn);
        if(status != HIPDNN_STATUS_SUCCESS)
        {
            return {
                {},
                detail::formatCacheBackendFailure(backend,
                                                  status,
                                                  "Failed to retrieve cache backend info for index "
                                                      + std::to_string(i) + ".")};
        }

        CacheBackendInfo info;
        info.schemes = detail::splitCacheSchemes(bufferToString(schemesBuf, schemesLen));
        info.pluginName = bufferToString(pluginNameBuf, pluginNameLen);
        info.pluginVersion = bufferToString(pluginVersionBuf, pluginVersionLen);
        info.apiVersion = bufferToString(apiVersionBuf, apiVersionLen);
        info.isBuiltIn = (isBuiltIn != 0);
        infos.emplace_back(std::move(info));
    }

    return {infos, {}};
}

/**
 * @brief Set the process-wide unified cache configuration.
 *
 * Must be called when no `hipdnnHandle_t` instances are active if changing the configuration;
 * setting an identical configuration succeeds even while handles exist.
 *
 * @param config Desired cache configuration (`storeUrl = ""` selects the shipped default).
 * @return `Error` indicating success or failure.
 * @since 0.7.0
 */
inline Error setCacheConfig(const CacheConfig& config)
{
    hipdnnCacheConfig_ext_t cConfig{};
    cConfig.structSize = sizeof(cConfig);
    cConfig.persistenceDisabled = config.persistenceDisabled ? 1 : 0;
    cConfig.storeUrl = config.storeUrl.empty() ? nullptr : config.storeUrl.c_str();
    cConfig.maxSizeBytes = config.maxSizeBytes;
    cConfig.maxEntries = config.maxEntries;

    const auto status = detail::hipdnnBackend()->setCacheConfigExt(&cConfig);
    HIPDNN_RETURN_ON_BACKEND_FAILURE(status, "Failed to set cache configuration");
    return {};
}

/**
 * @brief Reset programmatic cache configuration back to hipDNN's shipped defaults.
 *
 * @return `Error` indicating success or failure.
 * @since 0.7.0
 */
inline Error resetCacheConfig()
{
    return setCacheConfig(CacheConfig{});
}

/**
 * @brief Query the effective process-wide unified cache configuration.
 *
 * Reflects any active `HIPDNN_CACHE_*` / `HIPDNN_DISABLE_CACHE` environment overrides and redacts
 * credentials in URLs.
 *
 * @return Pair of (`EffectiveCacheConfig`, `Error`).
 * @since 0.7.0
 */
inline std::pair<EffectiveCacheConfig, Error> getCacheConfig()
{
    const auto backend = detail::hipdnnBackend();
    using hipdnn_data_sdk::utilities::bufferToString;

    hipdnnCacheConfig_ext_t cConfig{};
    cConfig.structSize = sizeof(cConfig);
    size_t schemeLen = 0;
    size_t urlLen = 0;
    int overriddenByEnv = 0;

    auto status = backend->getCacheConfigExt(
        &cConfig, nullptr, &schemeLen, nullptr, &urlLen, &overriddenByEnv);
    if(status != HIPDNN_STATUS_SUCCESS)
    {
        return {{},
                detail::formatCacheBackendFailure(
                    backend, status, "Failed to query cache configuration sizes.")};
    }

    std::vector<char> schemeBuf(std::max<size_t>(schemeLen, 1));
    std::vector<char> urlBuf(std::max<size_t>(urlLen, 1));

    status = backend->getCacheConfigExt(
        &cConfig, schemeBuf.data(), &schemeLen, urlBuf.data(), &urlLen, &overriddenByEnv);
    if(status != HIPDNN_STATUS_SUCCESS)
    {
        return {{},
                detail::formatCacheBackendFailure(
                    backend, status, "Failed to retrieve cache configuration.")};
    }

    EffectiveCacheConfig out;
    out.persistenceDisabled = (cConfig.persistenceDisabled != 0);
    out.activeScheme = bufferToString(schemeBuf, schemeLen);
    out.storeUrl = bufferToString(urlBuf, urlLen);
    out.maxSizeBytes = cConfig.maxSizeBytes;
    out.maxEntries = cConfig.maxEntries;
    out.overriddenByEnv = (overriddenByEnv != 0);
    return {out, {}};
}

/// @brief snake_case alias for `CacheBackendInfo`
using cache_backend_info = CacheBackendInfo;

/// @brief snake_case alias for `CacheConfig`
using cache_config = CacheConfig;

/// @brief snake_case alias for `EffectiveCacheConfig`
using effective_cache_config = EffectiveCacheConfig;

/**
 * @brief snake_case alias for `getAvailableCacheBackends()`
 */
inline auto get_available_cache_backends() // NOLINT(readability-identifier-naming)
{
    return getAvailableCacheBackends();
}

/**
 * @brief snake_case alias for `setCacheConfig()`
 */
inline Error set_cache_config(const CacheConfig& config) // NOLINT(readability-identifier-naming)
{
    return setCacheConfig(config);
}

/**
 * @brief snake_case alias for `resetCacheConfig()`
 */
inline Error reset_cache_config() // NOLINT(readability-identifier-naming)
{
    return resetCacheConfig();
}

/**
 * @brief snake_case alias for `getCacheConfig()`
 */
inline auto get_cache_config() // NOLINT(readability-identifier-naming)
{
    return getCacheConfig();
}

} // namespace hipdnn_frontend
