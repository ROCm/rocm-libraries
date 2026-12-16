// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file HipdnnBackendCacheConfig.h
 * @brief Process-wide unified cache configuration payload (RFC 0026 §11.2).
 * @since 0.6.0
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Process-wide unified cache configuration structure.
 *
 * Callers must initialize `structSize` to `sizeof(hipdnnCacheConfig_ext_t)` before passing this
 * structure to `hipdnnSetCacheConfig_ext()` or `hipdnnGetCacheConfig_ext()`. Future revisions may
 * append fields while keeping binary compatibility with callers compiled against earlier headers.
 *
 * Environment variables (`HIPDNN_DISABLE_CACHE`, `HIPDNN_CACHE_STORE_URL`, `HIPDNN_CACHE_DIR`,
 * `HIPDNN_CACHE_MAX_SIZE`, `HIPDNN_CACHE_MAX_ENTRIES`, `HIPDNN_CACHE_NAMESPACES`,
 * `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`, `HIPDNN_CACHE_SHARED_L1`, `HIPDNN_CACHE_SALT`), when set,
 * take precedence over values set through `hipdnnSetCacheConfig_ext()`.
 *
 * @since 0.6.0
 */
typedef struct
{
    size_t structSize; ///< Byte size of this struct (`sizeof(hipdnnCacheConfig_ext_t)`).
    int persistenceDisabled; ///< Non-zero disables persistent caching (in-process L0 stays active).
    /**
     * @brief Persistent store location or URL for `hipdnnSetCacheConfig_ext()`.
     *
     * - `NULL` or `""`: use hipDNN's shipped default (`file://` under `~/.cache/hipdnn` on Linux
     *   or `%USERPROFILE%\.hipdnn\cache\` on Windows, auto-relocated off shared filesystems).
     * - A directory path or `"file://<path>"`: use the built-in per-entry file store at `<path>`.
     * - `"<scheme>://..."`: use the loaded cache-store plugin registered for `<scheme>` (e.g.
     *   `"postgresql://host:5432/db"`).
     *
     * Set to `NULL` on output by `hipdnnGetCacheConfig_ext()`, which writes the redacted active
     * URL into its `effectiveStoreUrl` buffer instead.
     */
    const char* storeUrl;
    uint64_t maxSizeBytes; ///< Persistent cache byte limit; `0` uses hipDNN's default.
    uint64_t maxEntries; ///< Persistent cache entry limit; `0` uses hipDNN's default.
} hipdnnCacheConfig_ext_t;

#ifdef __cplusplus
}
#endif
// NOLINTEND
