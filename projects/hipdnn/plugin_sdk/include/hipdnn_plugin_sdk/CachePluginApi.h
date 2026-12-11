// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/PluginApi.h>

#include <stddef.h>
#include <stdint.h>

/**
 * @file CachePluginApi.h
 * @brief Cache-store plugin C ABI (RFC 0026 §8.3), introduced in plugin SDK 1.2.0.
 *
 * A cache-store plugin supplies a shared or networked backing store (such as PostgreSQL, Redis,
 * S3, or a framework artifact service) without rebuilding hipDNN. Plugins live in
 * `hipdnn_plugins/cache/` or `HIPDNN_CACHE_PLUGIN_DIR` (ignored under secure execution) and stay
 * loaded for the life of the process.
 *
 * Every cache-store plugin implements the base `PluginApi.h` exports with
 * `hipdnnPluginGetType()` returning `HIPDNN_PLUGIN_TYPE_CACHE`, plus
 * `hipdnnCachePluginGetSchemes()` and `hipdnnCachePluginOpen()`.
 *
 * Entries are opaque framed bytes under `(namespace, digest)`. The hipDNN core frames, hashes,
 * and verifies every entry before use, so a store never interprets keys or payloads.
 *
 * @since 1.2.0
 */

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Byte length of a cache entry address digest (SHA-256). @since 1.2.0 */
#define HIPDNN_CACHE_PLUGIN_DIGEST_BYTES 32U

/** @brief Version of `hipdnnCacheStoreTable_t` described by this header. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_TABLE_VERSION 1U

/** @brief Capability flag: `put`, `merge`, `remove`, and `prune` are permitted. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_WRITABLE (1U << 0)
/** @brief Capability flag: entries outlive the current process. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_PERSISTENT (1U << 1)
/** @brief Capability flag: safe to read while other nodes write the same store. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE (1U << 2)
/** @brief Capability flag: safe for multiple nodes to write concurrently. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE (1U << 3)
/** @brief Capability flag: `enumerate` is supported. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_ENUMERABLE (1U << 4)
/** @brief Capability flag: `merge` executes atomically wrt concurrent `merge` calls. @since 1.2.0 */
#define HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE (1U << 5)

/**
 * @brief Status returned by cache-store table operations.
 * @since 1.2.0
 */
typedef enum
{
    HIPDNN_CACHE_STORE_OK = 0, ///< Operation succeeded.
    HIPDNN_CACHE_STORE_MISS = 1, ///< `get`: no entry; `remove`: nothing to remove.
    HIPDNN_CACHE_STORE_EXISTS = 2, ///< `put` in `IF_ABSENT` mode kept an existing entry.
    HIPDNN_CACHE_STORE_READ_ONLY = 3, ///< Store refused a write because it is read-only (C6).
    HIPDNN_CACHE_STORE_UNSUPPORTED = 4, ///< Operation is not supported by this store.
    HIPDNN_CACHE_STORE_TIMEOUT = 5, ///< Operation exceeded its deadline or lock wait (C5, C9).
    HIPDNN_CACHE_STORE_FAILED = 6, ///< Any other I/O, protocol, or internal store error (C4).
} hipdnnCacheStoreStatus_t;

/**
 * @brief Write mode for `put`.
 * @since 1.2.0
 */
typedef enum
{
    HIPDNN_CACHE_STORE_PUT_REPLACE = 0, ///< Overwrite any existing entry.
    HIPDNN_CACHE_STORE_PUT_IF_ABSENT = 1, ///< Keep any existing entry and return `EXISTS`.
} hipdnnCacheStorePutMode_t;

/**
 * @brief Address of one entry in a cache store.
 * @since 1.2.0
 */
typedef struct
{
    const char* name_space; ///< UTF-8 namespace bytes (not required to be NUL-terminated).
    size_t name_space_size; ///< Byte length of `name_space`.
    uint8_t digest[HIPDNN_CACHE_PLUGIN_DIGEST_BYTES]; ///< Entry SHA-256 digest.
    uint32_t pinned; ///< Non-zero if the entry belongs to the pinned eviction class.
} hipdnnCacheStoreAddress_t;

/**
 * @brief Framed bytes returned by `get`.
 *
 * `data` stays valid until the backend passes `release_context` to `release`.
 * The backend calls `release` once for every `get` returning `HIPDNN_CACHE_STORE_OK`.
 *
 * @since 1.2.0
 */
typedef struct
{
    const void* data; ///< Pointer to the complete framed entry bytes (may be NULL if `size == 0`).
    size_t size; ///< Byte length of `data`.
    void* release_context; ///< Opaque plugin token passed back to `release`.
} hipdnnCacheStoreValue_t;

/**
 * @brief Store byte and entry usage split by eviction class.
 * @since 1.2.0
 */
typedef struct
{
    uint64_t rotating_bytes; ///< Total bytes in rotating namespaces.
    uint64_t rotating_entries; ///< Total entries in rotating namespaces.
    uint64_t pinned_bytes; ///< Total bytes in pinned namespaces.
    uint64_t pinned_entries; ///< Total entries in pinned namespaces.
} hipdnnCacheStoreUsage_t;

/**
 * @brief Target limits passed to `prune`.
 * @since 1.2.0
 */
typedef struct
{
    uint64_t max_bytes; ///< Maximum combined bytes (rotating + pinned).
    uint64_t max_entries; ///< Maximum combined entry count (rotating + pinned).
    uint64_t pinned_max_bytes; ///< Pinned byte reserve protected from eviction.
    uint64_t pinned_max_entries; ///< Pinned entry reserve protected from eviction.
} hipdnnCacheStorePruneTarget_t;

/**
 * @brief Summary returned by `prune`.
 * @since 1.2.0
 */
typedef struct
{
    uint64_t removed_entries; ///< Number of entries evicted.
    uint64_t removed_bytes; ///< Number of bytes evicted.
    hipdnnCacheStoreUsage_t remaining; ///< Post-prune usage when `remaining_known != 0`.
    uint32_t remaining_known; ///< Non-zero if `remaining` was populated.
} hipdnnCacheStorePruneResult_t;

/**
 * @brief Resolver callback passed to `merge`.
 *
 * Invoked by the plugin inside its atomic merge step with the existing entry (`has_existing != 0`)
 * or `has_existing == 0` when absent.
 *
 * @return `1` when `*out_data` / `*out_size` hold the merged bytes to write (owned by
 *         `resolve_context` and valid until `merge` returns); `0` to keep the existing entry
 *         unchanged; `-1` if resolution failed and `merge` must abort without writing.
 * @since 1.2.0
 */
typedef int (*hipdnnCacheStoreMergeResolveFn_t)(void* resolve_context,
                                                int has_existing,
                                                const void* existing_data,
                                                size_t existing_size,
                                                const void** out_data,
                                                size_t* out_size);

/**
 * @brief Streaming sink callback passed to `enumerate`.
 *
 * @return Non-zero to continue enumeration; `0` to stop early.
 * @since 1.2.0
 */
typedef int (*hipdnnCacheStoreEnumerateFn_t)(
    void* enumerate_context, const uint8_t digest[HIPDNN_CACHE_PLUGIN_DIGEST_BYTES]);

/**
 * @brief Dispatch table for one opened cache-store instance (RFC 0026 §8.3).
 *
 * On entry to `hipdnnCachePluginOpen()`, `struct_size` holds `sizeof(hipdnnCacheStoreTable_t)` as
 * known to the backend. If `struct_size` is smaller than the plugin's version-1 table, the plugin
 * returns `HIPDNN_PLUGIN_STATUS_BAD_PARAM`. Otherwise the plugin populates fields within that
 * bound and sets `struct_size` to the byte size it populated.
 *
 * A read-only L2 store needs only `get` and `release`; `put`, `remove`, `destroy`, and the
 * remaining optional callbacks may be NULL. Every populated callback must be thread-safe and must
 * not throw across the C boundary.
 *
 * @since 1.2.0
 */
typedef struct
{
    size_t struct_size; ///< Caller's table size on input; populated byte size on output.
    uint32_t version; ///< Table version (`HIPDNN_CACHE_STORE_TABLE_VERSION`).
    uint32_t reserved; ///< Reserved; must be set to 0.
    void* user_data; ///< Opaque store instance pointer passed to every callback.
    uint32_t capabilities; ///< Bitmask of `HIPDNN_CACHE_STORE_CAP_*` flags.
    uint32_t reserved_flags; ///< Reserved; must be set to 0.

    hipdnnCacheStoreStatus_t (*get)(void* user_data,
                                    const hipdnnCacheStoreAddress_t* address,
                                    hipdnnCacheStoreValue_t* out);

    void (*release)(void* user_data, void* release_context);

    hipdnnCacheStoreStatus_t (*put)(void* user_data,
                                    const hipdnnCacheStoreAddress_t* address,
                                    const void* data,
                                    size_t size,
                                    hipdnnCacheStorePutMode_t mode);

    hipdnnCacheStoreStatus_t (*remove)(void* user_data, const hipdnnCacheStoreAddress_t* address);

    void (*destroy)(void* user_data);

    hipdnnCacheStoreStatus_t (*merge)(void* user_data,
                                      const hipdnnCacheStoreAddress_t* address,
                                      hipdnnCacheStoreMergeResolveFn_t resolve,
                                      void* resolve_context);

    void (*touch)(void* user_data, const hipdnnCacheStoreAddress_t* address);

    hipdnnCacheStoreStatus_t (*enumerate)(void* user_data,
                                          const char* name_space,
                                          size_t name_space_size,
                                          hipdnnCacheStoreEnumerateFn_t sink,
                                          void* enumerate_context);

    hipdnnCacheStoreStatus_t (*usage)(void* user_data, hipdnnCacheStoreUsage_t* out);

    hipdnnCacheStoreStatus_t (*prune)(void* user_data,
                                      const hipdnnCacheStorePruneTarget_t* target,
                                      hipdnnCacheStorePruneResult_t* result);

    hipdnnCacheStoreStatus_t (*clear)(void* user_data);

    const char* (*describe)(void* user_data);
} hipdnnCacheStoreTable_t;

/**
 * @brief Reports the URL scheme or `;`-separated scheme aliases served by this plugin.
 *
 * Examples: `"postgresql;postgres"`, `"redis"`. Schemes are matched case-insensitively; if a
 * second plugin claims an already-registered scheme, the backend logs and skips that scheme.
 *
 * @param[out] schemes Pointer receiving a NUL-terminated string valid for the plugin's lifetime.
 * @return `HIPDNN_PLUGIN_STATUS_SUCCESS` on success.
 * @since 1.2.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnCachePluginGetSchemes(const char** schemes);

/**
 * @brief Opens a store instance for @p url.
 *
 * @param[in] url Full store URL (e.g., `"postgresql://host:5432/db"`). Never NULL.
 * @param[in] writable Non-zero when the caller may write, merge, remove, prune, or clear; `0`
 *                     when opened strictly as a read-only source.
 * @param[in,out] table Caller-allocated dispatch table with `struct_size` initialized by caller.
 * @return `HIPDNN_PLUGIN_STATUS_SUCCESS` on success, or an error status (details retrievable via
 *         `hipdnnPluginGetLastErrorString()`).
 * @since 1.2.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnCachePluginOpen(const char* url, int writable, hipdnnCacheStoreTable_t* table);

#ifdef __cplusplus
}
#endif
// NOLINTEND
