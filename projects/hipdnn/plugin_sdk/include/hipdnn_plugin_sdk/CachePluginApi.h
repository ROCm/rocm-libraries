// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/cache_api_version.h>

#include <stddef.h>
#include <stdint.h>

/**
 * @file CachePluginApi.h
 * @brief Cache-store plugin C ABI (RFC 0026 §8.3), introduced in hipdnn_plugin_sdk 1.3.0.
 *
 * A cache-store plugin supplies a shared or networked backing store (such as PostgreSQL, Redis,
 * S3, or a framework artifact service) without rebuilding hipDNN. Plugins live in
 * `hipdnn_plugins/cache/` or the `;`-separated directories/library paths in
 * `HIPDNN_CACHE_PLUGIN_DIR` (ignored under secure execution) and stay loaded for the life of the
 * process.
 *
 * Every cache-store plugin implements the base `PluginApi.h` exports with
 * `hipdnnPluginGetType()` returning `HIPDNN_PLUGIN_TYPE_CACHE` and `hipdnnPluginGetApiVersion()`
 * returning `HIPDNN_CACHE_API_VERSION` (rejected at load time on a major-version mismatch with
 * `HIPDNN_CACHE_API_VERSION_MAJOR`), plus `hipdnnCachePluginGetSchemes()` and
 * `hipdnnCachePluginOpen()`.
 * Entries are opaque framed bytes under `(namespace, digest)`. The hipDNN core frames, hashes,
 * and verifies every entry before use, so a store never interprets keys or payloads.
 *
 * Bidirectional `struct_size` rules across `HIPDNN_CACHE_API_VERSION_MAJOR == 1`:
 * - **Input structs** (`hipdnnCacheStoreAddress_t`, `hipdnnCacheStorePruneTarget_t`,
 *   `hipdnnCachePluginOpenOptions_t`): the caller sets `struct_size = sizeof(T)` and sets
 *   `reserved` fields to `0`. A version-1 plugin validates `caller_size >= *_V1_SIZE` and
 *   `reserved == 0`, reading no bytes past `caller_size`.
 * - **Output structs** (`hipdnnCacheStoreValue_t`, `hipdnnCacheStoreUsage_t`,
 *   `hipdnnCacheStorePruneResult_t`, `hipdnnCacheStoreTable_t`): the caller initializes
 *   `caller_size = out->struct_size = sizeof(*out)`. A version-1 plugin validates
 *   `caller_size >= *_V1_SIZE`, writes no bytes past `caller_size`, sets any `reserved` fields
 *   within the populated prefix to `0`, and clamps `out->struct_size = min(caller_size,
 *   sizeof(*out))`.
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Byte length of a cache entry address digest (SHA-256). @since 1.3.0 */
#define HIPDNN_CACHE_STORE_DIGEST_SIZE 32U

/** @brief Version of `hipdnnCacheStoreTable_t` described by this header. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_TABLE_VERSION 1U

/** @brief Capability flag: `put`, `merge`, `remove`, and `prune` are permitted. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_CAP_WRITABLE (1U << 0)
/**
 * @brief Capability flag: entries outlive the current process.
 *
 * Part of the v1.0 store contract (verified by `TestCacheStoreContract`; plugins must report
 * capabilities accurately per RFC 0026 rule C6). Has no production callers yet on
 * `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by shared L2 tiers and maintenance APIs
 * in upcoming `1.x`-compatible releases).
 * @since 1.3.0
 */
#define HIPDNN_CACHE_STORE_CAP_PERSISTENT (1U << 1)
/**
 * @brief Capability flag: safe to read while other nodes write the same store.
 *
 * Part of the v1.0 store contract (verified by `TestCacheStoreContract`; plugins must report
 * capabilities accurately per RFC 0026 rule C6). Has no production callers yet on
 * `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by shared L2 tiers in upcoming
 * `1.x`-compatible releases).
 * @since 1.3.0
 */
#define HIPDNN_CACHE_STORE_CAP_SHARED_READ_SAFE (1U << 2)
/**
 * @brief Capability flag: safe for multiple nodes to write concurrently.
 *
 * Part of the v1.0 store contract (verified by `TestCacheStoreContract`; plugins must report
 * capabilities accurately per RFC 0026 rule C6). Has no production callers yet on
 * `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by shared L2 tiers in upcoming
 * `1.x`-compatible releases).
 * @since 1.3.0
 */
#define HIPDNN_CACHE_STORE_CAP_SHARED_WRITE_SAFE (1U << 3)
/** @brief Capability flag: `enumerate` is supported. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_CAP_ENUMERABLE (1U << 4)
/**
 * @brief Capability flag: `merge` executes atomically wrt concurrent `merge` calls.
 * @since 1.3.0
 */
#define HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE (1U << 5)

/**
 * @brief Status returned by cache-store table operations.
 * @since 1.3.0
 */
typedef enum hipdnnCacheStoreStatus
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
 * @since 1.3.0
 */
typedef enum hipdnnCacheStorePutMode
{
    HIPDNN_CACHE_STORE_PUT_REPLACE = 0, ///< Overwrite any existing entry.
    HIPDNN_CACHE_STORE_PUT_IF_ABSENT = 1, ///< Keep any existing entry and return `EXISTS`.
} hipdnnCacheStorePutMode_t;

/**
 * @brief Address of one entry in a cache store (input struct: `caller_size >=
 *        HIPDNN_CACHE_STORE_ADDRESS_V1_SIZE`, `reserved == 0`).
 * @since 1.3.0
 */
typedef struct hipdnnCacheStoreAddress
{
    size_t struct_size; ///< Caller's struct size (`>= HIPDNN_CACHE_STORE_ADDRESS_V1_SIZE`).
    const char* name_space; ///< UTF-8 namespace bytes (not required to be NUL-terminated).
    size_t name_space_size; ///< Byte length of `name_space`.
    uint8_t digest[HIPDNN_CACHE_STORE_DIGEST_SIZE]; ///< Entry SHA-256 digest.
    uint32_t pinned; ///< Non-zero if the entry belongs to the pinned eviction class.
    uint32_t reserved; ///< Reserved; must be set to 0.
} hipdnnCacheStoreAddress_t;

/** @brief Byte size of the version-1 `hipdnnCacheStoreAddress_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_ADDRESS_V1_SIZE \
    (offsetof(hipdnnCacheStoreAddress_t, reserved) + sizeof(uint32_t))

/**
 * @brief Framed bytes returned by `get` (output struct: caller sets `struct_size = sizeof(*out)`;
 *        plugin checks `caller_size >= HIPDNN_CACHE_STORE_VALUE_V1_SIZE` and sets
 *        `struct_size = min(caller_size, sizeof(*out))`).
 *
 * `data` stays valid until the backend passes `release_context` to `release`.
 * The backend calls `release` once for every `get` returning `HIPDNN_CACHE_STORE_OK`.
 *
 * @since 1.3.0
 */
typedef struct hipdnnCacheStoreValue
{
    /// Caller's struct size on input; `min(caller_size, sizeof(*out))` on output.
    size_t struct_size;
    /// Pointer to the complete framed entry bytes (may be NULL if `size == 0`).
    const void* data;
    size_t size; ///< Byte length of `data`.
    void* release_context; ///< Opaque plugin token passed back to `release`.
} hipdnnCacheStoreValue_t;

/** @brief Byte size of the version-1 `hipdnnCacheStoreValue_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_VALUE_V1_SIZE \
    (offsetof(hipdnnCacheStoreValue_t, release_context) + sizeof(void*))

/**
 * @brief Store byte and entry usage split by eviction class (output struct: caller sets
 *        `struct_size = sizeof(*out)`; plugin checks `caller_size >=
 *        HIPDNN_CACHE_STORE_USAGE_V1_SIZE` and sets `struct_size = min(caller_size,
 *        sizeof(*out))`).
 * @since 1.3.0
 */
typedef struct hipdnnCacheStoreUsage
{
    /// Caller's struct size on input; `min(caller_size, sizeof(*out))` on output.
    size_t struct_size;
    uint64_t rotating_bytes; ///< Total bytes in rotating namespaces.
    uint64_t rotating_entries; ///< Total entries in rotating namespaces.
    uint64_t pinned_bytes; ///< Total bytes in pinned namespaces.
    uint64_t pinned_entries; ///< Total entries in pinned namespaces.
} hipdnnCacheStoreUsage_t;

/** @brief Byte size of the version-1 `hipdnnCacheStoreUsage_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_USAGE_V1_SIZE \
    (offsetof(hipdnnCacheStoreUsage_t, pinned_entries) + sizeof(uint64_t))

/**
 * @brief Target limits passed to `prune` (input struct: `caller_size >=
 *        HIPDNN_CACHE_STORE_PRUNE_TARGET_V1_SIZE`).
 * @since 1.3.0
 */
typedef struct hipdnnCacheStorePruneTarget
{
    size_t struct_size; ///< Caller's struct size (`>= HIPDNN_CACHE_STORE_PRUNE_TARGET_V1_SIZE`).
    uint64_t max_bytes; ///< Maximum combined bytes (rotating + pinned).
    uint64_t max_entries; ///< Maximum combined entry count (rotating + pinned).
    /// Pinned byte budget protected from eviction; excess pinned entries are evicted oldest-first.
    uint64_t pinned_max_bytes;
    /// Pinned entry budget protected from eviction; excess pinned entries are evicted oldest-first.
    uint64_t pinned_max_entries;
} hipdnnCacheStorePruneTarget_t;

/** @brief Byte size of the version-1 `hipdnnCacheStorePruneTarget_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_PRUNE_TARGET_V1_SIZE \
    (offsetof(hipdnnCacheStorePruneTarget_t, pinned_max_entries) + sizeof(uint64_t))

/**
 * @brief Summary returned by `prune` (output struct: caller sets `struct_size = sizeof(*result)`;
 *        plugin checks `caller_size >= HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE`, sets
 *        `reserved = 0`, and sets `struct_size = min(caller_size, sizeof(*result))`).
 * @since 1.3.0
 */
typedef struct hipdnnCacheStorePruneResult
{
    /// Caller's struct size on input; `min(caller_size, sizeof(*result))` on output.
    size_t struct_size;
    uint64_t removed_entries; ///< Number of entries evicted.
    uint64_t removed_bytes; ///< Number of bytes evicted.
    /// Non-zero if post-prune usage was populated into `remaining` (when `remaining != NULL`).
    uint32_t remaining_known;
    uint32_t reserved; ///< Reserved; must be set to 0.
} hipdnnCacheStorePruneResult_t;

/** @brief Byte size of the version-1 `hipdnnCacheStorePruneResult_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_STORE_PRUNE_RESULT_V1_SIZE \
    (offsetof(hipdnnCacheStorePruneResult_t, reserved) + sizeof(uint32_t))

/**
 * @brief Resolver callback passed to `merge`.
 *
 * Invoked by the plugin inside its atomic merge step with the existing entry (`has_existing != 0`)
 * or `has_existing == 0` when absent. A plugin may retry by invoking the resolver again
 * sequentially. Each returned buffer remains valid across retries until `merge` returns.
 *
 * @return `1` when `*out_data` / `*out_size` hold the merged bytes to write (owned by
 *         `resolve_context` and valid until `merge` returns); `0` to keep the existing entry
 *         unchanged; `-1` if resolution failed and `merge` must abort without writing.
 * @since 1.3.0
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
 * @since 1.3.0
 */
typedef int (*hipdnnCacheStoreEnumerateFn_t)(void* enumerate_context, const uint8_t* digest);

/**
 * @brief Dispatch table for one opened cache-store instance (RFC 0026 §8.3).
 *
 * On entry to `hipdnnCachePluginOpen()`, `caller_size = table->struct_size` holds
 * `sizeof(hipdnnCacheStoreTable_t)` as known to the backend. A version-1 plugin checks
 * `caller_size >= HIPDNN_CACHE_STORE_TABLE_V1_SIZE` (returning `HIPDNN_PLUGIN_STATUS_BAD_PARAM`
 * if smaller), writes no bytes past `caller_size`, zero-initializes unpopulated fields within
 * the populated prefix to `NULL`/`0`, populates its callbacks, sets
 * `version = HIPDNN_CACHE_STORE_TABLE_VERSION`, and clamps
 * `table->struct_size = min(caller_size, sizeof(hipdnnCacheStoreTable_t))` (at least
 * `HIPDNN_CACHE_STORE_TABLE_V1_SIZE`).
 *
 * Callback and capability invariants enforced by the backend adapter:
 * - `get` and `release` are required (`NULL` is rejected on open).
 * - A writable store (`HIPDNN_CACHE_STORE_CAP_WRITABLE`) MUST provide `put`, `remove`, `usage`
 *   and `prune` so the backend can enforce cache limits (C7). If any is `NULL`, the adapter
 *   treats the store as read-only, skips `touch`, and refuses `put`, `merge`, `remove`, `prune`
 *   and `clear` with `READ_ONLY`. A read-only store needs only `get` and `release`.
 * - `merge` is invoked only when both `merge != NULL` and `HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE`
 *   is set; `enumerate` is invoked only when both `enumerate != NULL` and
 *   `HIPDNN_CACHE_STORE_CAP_ENUMERABLE` is set.
 * - `destroy`, `touch`, `clear`, and `describe` are optional. `touch` and `clear` are invoked
 *   only on writable stores.
 * - Returning `HIPDNN_CACHE_STORE_READ_ONLY` from any callback permanently latches the store
 *   instance read-only for the rest of its lifetime (use `HIPDNN_CACHE_STORE_UNSUPPORTED` when an
 *   optional operation such as `clear` is simply not implemented).
 * - Every populated callback must be thread-safe and must not throw across the C boundary.
 *
 * @since 1.3.0
 */
typedef struct hipdnnCacheStoreTable
{
    /// Caller's table size on input; `min(caller_size, sizeof(hipdnnCacheStoreTable_t))`
    /// (`>= HIPDNN_CACHE_STORE_TABLE_V1_SIZE`) on output.
    size_t struct_size;
    uint32_t version; ///< Table version (`HIPDNN_CACHE_STORE_TABLE_VERSION`, `>= 1`).
    uint32_t reserved; ///< Reserved; must be set to 0.
    void* user_data; ///< Opaque store instance pointer passed to every callback.
    uint32_t capabilities; ///< Bitmask of `HIPDNN_CACHE_STORE_CAP_*` flags.
    uint32_t reserved_flags; ///< Reserved; must be set to 0.

    /**
     * @brief Required. Reads the framed entry at `address` into `*out` (`data` may be NULL if
     *        `size == 0`).
     */
    hipdnnCacheStoreStatus_t (*get)(void* user_data,
                                    const hipdnnCacheStoreAddress_t* address,
                                    hipdnnCacheStoreValue_t* out);

    /**
     * @brief Required. Releases `release_context` from a prior `get` that returned
     *        `HIPDNN_CACHE_STORE_OK`.
     */
    void (*release)(void* user_data, void* release_context);

    /**
     * @brief Required when `HIPDNN_CACHE_STORE_CAP_WRITABLE` is set. Stores `size` bytes from
     *        `data` (`data` may be NULL when `size == 0`).
     */
    hipdnnCacheStoreStatus_t (*put)(void* user_data,
                                    const hipdnnCacheStoreAddress_t* address,
                                    const void* data,
                                    size_t size,
                                    hipdnnCacheStorePutMode_t mode);

    /**
     * @brief Required when `HIPDNN_CACHE_STORE_CAP_WRITABLE` is set. Removes `address` if present
     *        (`OK` or `MISS`).
     */
    hipdnnCacheStoreStatus_t (*remove)(void* user_data, const hipdnnCacheStoreAddress_t* address);

    /**
     * @brief Optional. Releases `user_data` when the backend closes the store (skipped once
     *        process exit has begun).
     */
    void (*destroy)(void* user_data);

    /**
     * @brief Optional; dispatched only when `HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE` is set.
     *        Atomically reads, resolves via `resolve`, and stores.
     *
     *        Part of the v1.0 store contract (verified by `TestCacheStoreContract`; plugins must
     *        report `HIPDNN_CACHE_STORE_CAP_ATOMIC_MERGE` accurately per C6), with no production
     *        callers yet on `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by selection
     *        record merging and shared L2 tiers in upcoming `1.x`-compatible releases).
     */
    hipdnnCacheStoreStatus_t (*merge)(void* user_data,
                                      const hipdnnCacheStoreAddress_t* address,
                                      hipdnnCacheStoreMergeResolveFn_t resolve,
                                      void* resolve_context);

    /** @brief Optional. Best-effort recency update for `address` used by LRU eviction. */
    void (*touch)(void* user_data, const hipdnnCacheStoreAddress_t* address);

    /**
     * @brief Optional; dispatched only when `HIPDNN_CACHE_STORE_CAP_ENUMERABLE` is set.
     *        `name_space` has length `name_space_size` (not NUL-terminated); each `sink` call
     *        passes a non-NULL pointer to `HIPDNN_CACHE_STORE_DIGEST_SIZE` digest bytes.
     *
     *        Part of the v1.0 store contract (verified by `TestCacheStoreContract`; plugins must
     *        report `HIPDNN_CACHE_STORE_CAP_ENUMERABLE` accurately per C6), with no production
     *        callers yet on `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by maintenance
     *        and inspection APIs in upcoming `1.x`-compatible releases).
     */
    hipdnnCacheStoreStatus_t (*enumerate)(void* user_data,
                                          const char* name_space,
                                          size_t name_space_size,
                                          hipdnnCacheStoreEnumerateFn_t sink,
                                          void* enumerate_context);

    /** @brief Required for writable stores. Reports rotating and pinned byte and entry totals. */
    hipdnnCacheStoreStatus_t (*usage)(void* user_data, hipdnnCacheStoreUsage_t* out);

    /**
     * @brief Required for writable stores. Evicts entries oldest-first toward `*target` and
     *        populates `*result`.
     *        `remaining` may be NULL; when non-NULL, the caller initializes
     *        `remaining->struct_size = sizeof(*remaining)` and the plugin populates `*remaining`
     *        when setting `result->remaining_known != 0`.
     */
    hipdnnCacheStoreStatus_t (*prune)(void* user_data,
                                      const hipdnnCacheStorePruneTarget_t* target,
                                      hipdnnCacheStorePruneResult_t* result,
                                      hipdnnCacheStoreUsage_t* remaining);

    /**
     * @brief Optional. Removes every entry in the store.
     *
     *        Part of the v1.0 store contract (verified by `TestCacheStoreContract`), with no
     *        production callers yet on `hipdnn_backend` `0.7.0`'s L1-only runtime path (used by
     *        maintenance APIs in upcoming `1.x`-compatible releases).
     */
    hipdnnCacheStoreStatus_t (*clear)(void* user_data);

    /**
     * @brief Optional. Returns a NUL-terminated diagnostic label valid across concurrent calls
     *        until `destroy(user_data)`, or `NULL` / `""` to use the backend's redacted URL label.
     */
    const char* (*describe)(void* user_data);
} hipdnnCacheStoreTable_t;

/**
 * @brief Byte size of the version-1 `hipdnnCacheStoreTable_t` layout (up through `describe`).
 * @since 1.3.0
 */
#define HIPDNN_CACHE_STORE_TABLE_V1_SIZE \
    (offsetof(hipdnnCacheStoreTable_t, describe) + sizeof(const char* (*)(void*)))

/** @brief Open flag: caller may write, merge, remove, prune, or clear. @since 1.3.0 */
#define HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE (1U << 0)
/** @brief Bitmask of `HIPDNN_CACHE_PLUGIN_OPEN_FLAG_*` bits defined in v1. @since 1.3.0 */
#define HIPDNN_CACHE_PLUGIN_OPEN_V1_KNOWN_FLAGS (HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE)

/**
 * @brief Options passed to `hipdnnCachePluginOpen()`.
 *
 * Input struct: the caller sets `struct_size = sizeof(hipdnnCachePluginOpenOptions_t)` and
 * `reserved = 0`. A version-1 plugin validates `options != NULL`, `options->struct_size >=
 * HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE`, `options->url != NULL`, `options->reserved == 0`,
 * and rejects unknown flag bits (`(options->flags & ~HIPDNN_CACHE_PLUGIN_OPEN_V1_KNOWN_FLAGS) !=
 * 0`).
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */
typedef struct hipdnnCachePluginOpenOptions
{
    size_t struct_size; ///< Caller's struct size (`>= HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE`).
    const char* url; ///< Full store URL (e.g., `"postgresql://host:5432/db"`). Never NULL.
    uint32_t flags; ///< Bitmask of `HIPDNN_CACHE_PLUGIN_OPEN_FLAG_*` flags.
    uint32_t reserved; ///< Reserved; must be set to 0.
} hipdnnCachePluginOpenOptions_t;

/** @brief Byte size of the version-1 `hipdnnCachePluginOpenOptions_t` layout. @since 1.3.0 */
#define HIPDNN_CACHE_PLUGIN_OPEN_OPTIONS_V1_SIZE \
    (offsetof(hipdnnCachePluginOpenOptions_t, reserved) + sizeof(uint32_t))

/**
 * @brief Reports the URL scheme or `;`-separated scheme aliases served by this plugin.
 *
 * Examples: `"postgresql;postgres"`, `"redis"`. Schemes must match `[a-z][a-z0-9+.-]*` after
 * ASCII lowercasing and whitespace trimming; the built-in `"file"` scheme is reserved and
 * silently ignored if listed. If a second plugin claims an already-registered scheme, the backend
 * logs a warning and skips the duplicate scheme.
 *
 * @param[out] schemes Pointer receiving a NUL-terminated string valid for the plugin's lifetime.
 * @return `HIPDNN_PLUGIN_STATUS_SUCCESS` on success.
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnCachePluginGetSchemes(const char** schemes);

/**
 * @brief Opens a store instance according to @p options.
 *
 * When `HIPDNN_CACHE_PLUGIN_OPEN_FLAG_WRITABLE` is set in `options->flags`, the caller may write,
 * merge, remove, prune, or clear; when clear, the store is opened strictly as a read-only source.
 * The URL may contain credentials. Do not log it verbatim or include secrets in diagnostics.
 *
 * @param[in] options Open options with `struct_size` initialized by caller. Never NULL.
 * @param[in,out] table Caller-allocated dispatch table with `struct_size` initialized by caller.
 * @return `HIPDNN_PLUGIN_STATUS_SUCCESS` on success, or an error status (details retrievable via
 *         `hipdnnPluginGetLastErrorString()`).
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t hipdnnCachePluginOpen(
    const hipdnnCachePluginOpenOptions_t* options, hipdnnCacheStoreTable_t* table);

#ifdef __cplusplus
}
#endif
// NOLINTEND
