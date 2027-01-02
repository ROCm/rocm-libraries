// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file HipdnnBackendCacheConfig.h
 * @brief Process-wide unified cache configuration and backend discovery payloads (RFC 0026 §11.2).
 *
 * Every structure in this header starts with `structSize`, initialized by the caller to
 * `sizeof(T)` before invoking the backend. Calls reject `structSize < *_V1_SIZE` with
 * `HIPDNN_STATUS_BAD_PARAM`, read or write only fields within the caller's `structSize`, and on
 * output clamp `structSize` to `min(callerStructSize, sizeof(T))` so reusing the same struct
 * across a two-call size-query + fill sequence never overruns an older caller's buffer.
 *
 * Future minor revisions (such as RFC 0026 §13 step 8 L2 sources, per-namespace modes, L0/free-
 * space limits, and capability bitmasks) extend these structures additively in place—appending
 * packed NUL-delimited `(size_t count, char* buf, size_t bufLen)` string lists, scalar fields, and
 * `HIPDNN_CACHE_CONFIG_HAS_*` presence flags—without introducing `V2_ext` C entry points.
 *
 * Introduced in hipdnn_backend 0.7.0.
 * @since 0.7.0
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Presence bit indicating `hipdnnCacheConfig_ext_t::persistenceDisabled` is specified.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED (UINT64_C(1) << 0)

/** @brief Presence bit indicating `hipdnnCacheConfig_ext_t::storeUrl` is specified.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_HAS_STORE_URL (UINT64_C(1) << 1)

/** @brief Presence bit indicating `hipdnnCacheConfig_ext_t::maxSizeBytes` is specified.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES (UINT64_C(1) << 2)

/** @brief Presence bit indicating `hipdnnCacheConfig_ext_t::maxEntries` is specified.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES (UINT64_C(1) << 3)

/** @brief Bitmask of all `HIPDNN_CACHE_CONFIG_HAS_*` flags defined in revision 1.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS                                            \
    (HIPDNN_CACHE_CONFIG_HAS_PERSISTENCE_DISABLED | HIPDNN_CACHE_CONFIG_HAS_STORE_URL \
     | HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES | HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES)

/**
 * @brief Process-wide unified cache configuration input structure for
 *        `hipdnnBackendSetCacheConfig_ext()`.
 *
 * Callers must zero-initialize this structure and set
 * `structSize = sizeof(hipdnnCacheConfig_ext_t)`.
 * Passing `flags == 0` with all fields `0`/`NULL` resets programmatic cache configuration to
 * hipDNN's shipped defaults. Otherwise each field is applied if and only if its corresponding
 * `HIPDNN_CACHE_CONFIG_HAS_*` bit is set in `flags`:
 * - Any non-zero / non-`NULL` field without its `HAS_*` bit set, `reserved != 0`,
 *   `structSize < HIPDNN_CACHE_CONFIG_EXT_V1_SIZE`, `HAS_MAX_SIZE_BYTES` with `maxSizeBytes == 0`,
 *   or `HAS_MAX_ENTRIES` with `maxEntries == 0` is rejected with `HIPDNN_STATUS_BAD_PARAM`.
 * - Unknown flag bits (`(flags & ~HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS) != 0`) are rejected with
 *   `HIPDNN_STATUS_NOT_SUPPORTED` so newer callers fail cleanly against older minor backends.
 *
 * Environment variables (`HIPDNN_DISABLE_CACHE`, `HIPDNN_CACHE_STORE_URL`, `HIPDNN_CACHE_DIR`,
 * `HIPDNN_CACHE_MAX_SIZE`, `HIPDNN_CACHE_MAX_ENTRIES`, `HIPDNN_CACHE_NAMESPACES`,
 * `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`, `HIPDNN_CACHE_SHARED_L1`, `HIPDNN_CACHE_SALT`), when set,
 * take precedence over values set through `hipdnnBackendSetCacheConfig_ext()`.
 *
 * Introduced in hipdnn_backend 0.7.0.
 * @since 0.7.0
 */
typedef struct hipdnnCacheConfig_ext
{
    size_t structSize; ///< Byte size of this struct (`sizeof(hipdnnCacheConfig_ext_t)`).
    uint64_t flags; ///< Bitwise OR of `HIPDNN_CACHE_CONFIG_HAS_*` flags; `0` resets to defaults.
    int persistenceDisabled; ///< Non-zero disables persistent caching (in-process L0 stays active).
    int reserved; ///< Reserved; must be `0`.
    /**
     * @brief Persistent store location or URL when `HIPDNN_CACHE_CONFIG_HAS_STORE_URL` is set.
     *
     * - `NULL` or `""`: use hipDNN's shipped default (`file://` under `~/.cache/hipdnn` on Linux
     *   or `%USERPROFILE%\.hipdnn\cache\` on Windows, auto-relocated off shared filesystems).
     * - A directory path or `"file://<path>"`: use the built-in per-entry file store at `<path>`.
     * - `"<scheme>://..."`: use the loaded cache-store plugin registered for `<scheme>` (e.g.
     *   `"postgresql://host:5432/db"`).
     */
    const char* storeUrl;
    uint64_t maxSizeBytes; ///< Positive persistent byte limit when `HAS_MAX_SIZE_BYTES` is set.
    uint64_t maxEntries; ///< Positive persistent entry limit when `HAS_MAX_ENTRIES` is set.
} hipdnnCacheConfig_ext_t;

/** @brief Minimum valid `structSize` for revision 1 of `hipdnnCacheConfig_ext_t`.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_CONFIG_EXT_V1_SIZE \
    (offsetof(hipdnnCacheConfig_ext_t, maxEntries) + sizeof(uint64_t))

/**
 * @brief Effective process-wide unified cache configuration output structure for
 *        `hipdnnBackendGetCacheConfig_ext()`.
 *
 * Supports a two-call size-query + fill sequence reusing the same struct instance:
 * 1. Zero-initialize `config` and set `config.structSize = sizeof(config)`. Call
 *    `hipdnnBackendGetCacheConfig_ext(&config)`: scalars and `flags` (`HAS_PERSISTENCE_DISABLED |
 *    HAS_MAX_SIZE_BYTES | HAS_MAX_ENTRIES`, plus `HAS_STORE_URL` when `effectiveStoreUrl` is
 *    non-empty) are populated, `structSize` is clamped to `min(callerSize, sizeof(*config))`, and
 *    `activeSchemeLen` / `effectiveStoreUrlLen` receive the required buffer sizes including NUL
 *    terminators.
 * 2. Optionally allocate `activeScheme` (`activeSchemeLen` bytes) and/or `effectiveStoreUrl`
 *    (`effectiveStoreUrlLen` bytes) on the same struct and call `hipdnnBackendGetCacheConfig_ext()`
 *    again to copy the NUL-terminated strings.
 *
 * Introduced in hipdnn_backend 0.7.0.
 * @since 0.7.0
 */
typedef struct hipdnnEffectiveCacheConfig_ext
{
    /// Caller buffer size on input; clamped to `min(callerSize, sizeof(*this))` on output.
    size_t structSize;
    uint64_t flags; ///< `HIPDNN_CACHE_CONFIG_HAS_*` bits populated in this output snapshot.
    int persistenceDisabled; ///< Non-zero when persistent caching is disabled.
    int overriddenByEnv; ///< Non-zero when `HIPDNN_DISABLE_CACHE` / `HIPDNN_CACHE_*` apply.
    uint64_t maxSizeBytes; ///< Effective persistent cache byte limit.
    uint64_t maxEntries; ///< Effective persistent cache entry limit.
    /// Output buffer for active scheme, or `NULL` (with `activeSchemeLen == 0`) to query size.
    char* activeScheme;
    /// Buffer capacity on input; required byte length (including NUL) on output.
    size_t activeSchemeLen;
    /// Output buffer for redacted store URL, or `NULL` (with `effectiveStoreUrlLen == 0`).
    char* effectiveStoreUrl;
    /// Buffer capacity on input; required byte length (including NUL) on output.
    size_t effectiveStoreUrlLen;
} hipdnnEffectiveCacheConfig_ext_t;

/** @brief Minimum valid `structSize` for revision 1 of `hipdnnEffectiveCacheConfig_ext_t`.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_EFFECTIVE_CACHE_CONFIG_EXT_V1_SIZE \
    (offsetof(hipdnnEffectiveCacheConfig_ext_t, effectiveStoreUrlLen) + sizeof(size_t))

/**
 * @brief Metadata for an available cache backend populated by
 *        `hipdnnBackendGetCacheBackendInfo_ext()`.
 *
 * Uses the same two-call size-query + fill pattern as `hipdnnEffectiveCacheConfig_ext_t`:
 * 1. Zero-initialize `info`, set `info.structSize = sizeof(info)`, and call
 *    `hipdnnBackendGetCacheBackendInfo_ext(index, &info)` with `NULL` string buffers and `0`
 *    lengths to receive `isBuiltIn`, `schemeCount`, and the required `*Len` byte capacities.
 * 2. Allocate buffers of at least `schemesBufLen`, `pluginNameLen`, `pluginVersionLen`, and
 *    `apiVersionLen` bytes on `info` and call again to fill them.
 *
 * `schemes` receives `schemeCount` packed NUL-delimited lowercase strings (for example
 * `"file\0"` with `schemeCount == 1` and `schemesBufLen == 5`, or `"postgresql\0postgres\0"` with
 * `schemeCount == 2` and `schemesBufLen == 20`). Future revisions may append additional fields
 * (such as capability flags or packed string lists) guarded by `structSize`.
 *
 * Introduced in hipdnn_backend 0.7.0.
 * @since 0.7.0
 */
typedef struct hipdnnCacheBackendInfo_ext
{
    /// Caller buffer size on input; clamped to `min(callerSize, sizeof(*this))` on output.
    size_t structSize;
    int isBuiltIn; ///< `1` for hipDNN's built-in `"file"` store; `0` for cache-store plugins.
    int reserved; ///< Reserved; must be `0` on input.
    size_t schemeCount; ///< Number of NUL-terminated scheme strings packed into `schemes`.
    /// Packed NUL-delimited lowercase schemes, or `NULL` (with `schemesBufLen == 0`) to query.
    char* schemes;
    size_t schemesBufLen; ///< Byte capacity of `schemes` on input; required length on output.
    /// Owning component or plugin name buffer, or `NULL` (with `pluginNameLen == 0`) to query.
    char* pluginName;
    size_t pluginNameLen; ///< Byte capacity of `pluginName` on input; required length on output.
    /// Implementation version buffer, or `NULL` (with `pluginVersionLen == 0`) to query.
    char* pluginVersion;
    /// Byte capacity of `pluginVersion` on input; required length (including NUL) on output.
    size_t pluginVersionLen;
    /// Cache plugin C ABI version buffer, or `NULL` (with `apiVersionLen == 0`) to query.
    char* apiVersion;
    /// Byte capacity of `apiVersion` on input; required length (including NUL) on output.
    size_t apiVersionLen;
} hipdnnCacheBackendInfo_ext_t;

/** @brief Minimum valid `structSize` for revision 1 of `hipdnnCacheBackendInfo_ext_t`.
 *  Introduced in hipdnn_backend 0.7.0.
 *  @since 0.7.0
 */
#define HIPDNN_CACHE_BACKEND_INFO_EXT_V1_SIZE \
    (offsetof(hipdnnCacheBackendInfo_ext_t, apiVersionLen) + sizeof(size_t))

#ifdef __cplusplus
}
#endif
// NOLINTEND
