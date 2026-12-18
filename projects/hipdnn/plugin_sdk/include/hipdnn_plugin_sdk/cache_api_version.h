// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

/**
 * @file cache_api_version.h
 * @brief Version constants for the cache-store plugin C ABI (RFC 0005 §4.6.4, RFC 0026 §8.3)
 *
 * The cache-store plugin API has its own versioning scheme, independent of the
 * backend library version and `hipdnn_plugin_sdk` package version. This allows
 * the cache-store plugin interface (`CachePluginApi.h`) to evolve separately from
 * the core hipDNN backend.
 *
 * Version compatibility:
 * - Major version mismatch: Plugin will be rejected at load time
 * - Minor version differences: Backward compatible (additive growth guarded by `struct_size`)
 * - Patch version differences: Always compatible
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */

/**
 * @brief Major version of the cache-store plugin C ABI
 *
 * Incremented when backward-incompatible changes are made to `CachePluginApi.h`.
 * Plugins must return an API version matching this major version from
 * `hipdnnPluginGetApiVersion()` to be loaded.
 */
// NOLINTBEGIN(modernize-macro-to-enum)
#define HIPDNN_CACHE_API_VERSION_MAJOR 1

/**
 * @brief Minor version of the cache-store plugin C ABI
 *
 * Incremented when backward-compatible features or dispatch-table fields are added.
 * Plugins with older minor versions can still be loaded.
 */
#define HIPDNN_CACHE_API_VERSION_MINOR 0

/**
 * @brief Patch version of the cache-store plugin C ABI
 *
 * Incremented for bug fixes and non-functional changes.
 * Does not affect compatibility.
 */
#define HIPDNN_CACHE_API_VERSION_PATCH 0
// NOLINTEND(modernize-macro-to-enum)

/**
 * @brief Full version string in semantic versioning format
 */
#ifndef HIPDNN_STRINGIFY_
#define HIPDNN_STRINGIFY_(x) #x
#endif
#ifndef HIPDNN_STRINGIFY
#define HIPDNN_STRINGIFY(x) HIPDNN_STRINGIFY_(x)
#endif
#define HIPDNN_CACHE_API_VERSION                                               \
    HIPDNN_STRINGIFY(HIPDNN_CACHE_API_VERSION_MAJOR)                           \
    "." HIPDNN_STRINGIFY(HIPDNN_CACHE_API_VERSION_MINOR) "." HIPDNN_STRINGIFY( \
        HIPDNN_CACHE_API_VERSION_PATCH)
