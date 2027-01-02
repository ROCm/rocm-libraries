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
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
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
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
struct CacheBackendInfo
{
    /// Lowercase URL schemes served by this backend (e.g., `{"file"}` or
    /// `{"postgresql", "postgres"}`).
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
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
struct CacheConfig
{
    /// True to disable persistent caching while keeping in-process L0 memoization active.
    bool persistenceDisabled = false;

    /// Store location: empty for hipDNN's shipped `file://` default, a directory path or
    /// `"file://<path>"` for an explicit file-store root, or `"<scheme>://..."` for a loaded
    /// cache-store plugin.
    std::string storeUrl;

    /// Persistent store byte limit (`0` uses hipDNN's default: 10 GiB).
    uint64_t maxSizeBytes = 0;

    /// Persistent store entry limit (`0` uses hipDNN's default: 1,000,000).
    uint64_t maxEntries = 0;
};

/**
 * @struct EffectiveCacheConfig
 * @brief Effective process-wide cache configuration returned by `getCacheConfig()`.
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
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

inline std::vector<std::string>
    unpackCacheSchemes(const char* buf, size_t bufLen, size_t expectedCount)
{
    std::vector<std::string> out;
    if(buf == nullptr || bufLen == 0 || expectedCount == 0)
    {
        return out;
    }
    out.reserve(expectedCount);
    size_t pos = 0;
    while(pos < bufLen && out.size() < expectedCount)
    {
        const auto* nul = static_cast<const char*>(std::memchr(buf + pos, '\0', bufLen - pos));
        const size_t len = nul != nullptr ? static_cast<size_t>(nul - (buf + pos)) : (bufLen - pos);
        if(len > 0)
        {
            out.emplace_back(buf + pos, len);
        }
        pos += len + 1;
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
 * @brief Enumerate all available cache backends (built-in `"file"` plus loaded cache-store
 *        plugins).
 *
 * @return Pair of (`CacheBackendInfo` vector, `Error`); vector is empty on failure.
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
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
        hipdnnCacheBackendInfo_ext_t cInfo{};
        cInfo.structSize = sizeof(cInfo);

        status = backend->getCacheBackendInfoExt(i, &cInfo);
        if(status != HIPDNN_STATUS_SUCCESS)
        {
            return {{},
                    detail::formatCacheBackendFailure(
                        backend,
                        status,
                        "Failed to query cache backend info sizes for index " + std::to_string(i)
                            + ".")};
        }

        std::vector<char> schemesBuf(std::max<size_t>(cInfo.schemesBufLen, 1));
        std::vector<char> pluginNameBuf(std::max<size_t>(cInfo.pluginNameLen, 1));
        std::vector<char> pluginVersionBuf(std::max<size_t>(cInfo.pluginVersionLen, 1));
        std::vector<char> apiVersionBuf(std::max<size_t>(cInfo.apiVersionLen, 1));

        cInfo.schemes = schemesBuf.data();
        cInfo.schemesBufLen = schemesBuf.size();
        cInfo.pluginName = pluginNameBuf.data();
        cInfo.pluginNameLen = pluginNameBuf.size();
        cInfo.pluginVersion = pluginVersionBuf.data();
        cInfo.pluginVersionLen = pluginVersionBuf.size();
        cInfo.apiVersion = apiVersionBuf.data();
        cInfo.apiVersionLen = apiVersionBuf.size();

        status = backend->getCacheBackendInfoExt(i, &cInfo);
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
        info.schemes
            = detail::unpackCacheSchemes(schemesBuf.data(), cInfo.schemesBufLen, cInfo.schemeCount);
        info.pluginName = bufferToString(pluginNameBuf, cInfo.pluginNameLen);
        info.pluginVersion = bufferToString(pluginVersionBuf, cInfo.pluginVersionLen);
        info.apiVersion = bufferToString(apiVersionBuf, cInfo.apiVersionLen);
        info.isBuiltIn = (cInfo.isBuiltIn != 0);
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
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline Error setCacheConfig(const CacheConfig& config)
{
    hipdnnCacheConfig_ext_t cConfig{};
    cConfig.structSize = sizeof(cConfig);
    if(config.persistenceDisabled || !config.storeUrl.empty() || config.maxSizeBytes > 0
       || config.maxEntries > 0)
    {
        cConfig.flags = HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED;
        cConfig.persistenceDisabled = config.persistenceDisabled ? 1 : 0;
        if(!config.storeUrl.empty())
        {
            cConfig.flags |= HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
            cConfig.storeUrl = config.storeUrl.c_str();
        }
        if(config.maxSizeBytes > 0)
        {
            cConfig.flags |= HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES;
            cConfig.maxSizeBytes = config.maxSizeBytes;
        }
        if(config.maxEntries > 0)
        {
            cConfig.flags |= HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES;
            cConfig.maxEntries = config.maxEntries;
        }
    }

    const auto status = detail::hipdnnBackend()->setCacheConfigExt(&cConfig);
    HIPDNN_RETURN_ON_BACKEND_FAILURE(status, "Failed to set cache configuration");
    return {};
}

/**
 * @brief Reset programmatic cache configuration back to hipDNN's shipped defaults.
 *
 * @return `Error` indicating success or failure.
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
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
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline std::pair<EffectiveCacheConfig, Error> getCacheConfig()
{
    const auto backend = detail::hipdnnBackend();
    using hipdnn_data_sdk::utilities::bufferToString;

    hipdnnEffectiveCacheConfig_ext_t cConfig{};
    cConfig.structSize = sizeof(cConfig);

    auto status = backend->getCacheConfigExt(&cConfig);
    if(status != HIPDNN_STATUS_SUCCESS)
    {
        return {{},
                detail::formatCacheBackendFailure(
                    backend, status, "Failed to query cache configuration sizes.")};
    }

    std::vector<char> schemeBuf(std::max<size_t>(cConfig.activeSchemeLen, 1));
    std::vector<char> urlBuf(std::max<size_t>(cConfig.effectiveStoreUrlLen, 1));
    cConfig.activeScheme = schemeBuf.data();
    cConfig.activeSchemeLen = schemeBuf.size();
    cConfig.effectiveStoreUrl = urlBuf.data();
    cConfig.effectiveStoreUrlLen = urlBuf.size();

    status = backend->getCacheConfigExt(&cConfig);
    if(status != HIPDNN_STATUS_SUCCESS)
    {
        return {{},
                detail::formatCacheBackendFailure(
                    backend, status, "Failed to retrieve cache configuration.")};
    }

    EffectiveCacheConfig out;
    out.persistenceDisabled = (cConfig.persistenceDisabled != 0);
    out.activeScheme = bufferToString(schemeBuf, cConfig.activeSchemeLen);
    out.storeUrl = bufferToString(urlBuf, cConfig.effectiveStoreUrlLen);
    out.maxSizeBytes = cConfig.maxSizeBytes;
    out.maxEntries = cConfig.maxEntries;
    out.overriddenByEnv = (cConfig.overriddenByEnv != 0);
    return {out, {}};
}

/**
 * @brief snake_case alias for `CacheBackendInfo`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
using cache_backend_info = CacheBackendInfo;

/**
 * @brief snake_case alias for `CacheConfig`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
using cache_config = CacheConfig;

/**
 * @brief snake_case alias for `EffectiveCacheConfig`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
using effective_cache_config = EffectiveCacheConfig;

/**
 * @brief snake_case alias for `getAvailableCacheBackends()`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline auto get_available_cache_backends() // NOLINT(readability-identifier-naming)
{
    return getAvailableCacheBackends();
}

/**
 * @brief snake_case alias for `setCacheConfig()`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline Error set_cache_config(const CacheConfig& config) // NOLINT(readability-identifier-naming)
{
    return setCacheConfig(config);
}

/**
 * @brief snake_case alias for `resetCacheConfig()`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline Error reset_cache_config() // NOLINT(readability-identifier-naming)
{
    return resetCacheConfig();
}

/**
 * @brief snake_case alias for `getCacheConfig()`
 *
 * Introduced in hipdnn_frontend 0.8.0.
 * @since 0.8.0
 */
inline auto get_cache_config() // NOLINT(readability-identifier-naming)
{
    return getCacheConfig();
}

} // namespace hipdnn_frontend
