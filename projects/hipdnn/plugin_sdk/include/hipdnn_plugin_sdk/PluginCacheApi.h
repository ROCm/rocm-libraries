// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/PluginApi.h>

#include <stddef.h>
#include <stdint.h>

/**
 * @file PluginCacheApi.h
 * @brief The plugin cache callback set (RFC 0026 §11.3), introduced in engine API 1.8.0.
 *
 * The backend owns one cache for every plugin. A plugin that wants to use it exports
 * hipdnnPluginSetCacheCallbacks(); the backend calls that export once, after the plugin is
 * loaded, with a table of callbacks. A plugin that does not export it, or a backend that never
 * calls it, runs without the cache; neither is an error.
 *
 * Entries live under `plugins/<plugin name>/<suffix>`. The suffix `code` is a code namespace:
 * values are GPU code objects, written once per key, and kept in process memory only under
 * secure execution. For `code`, the backend adds the compiler fingerprint and the plugin
 * library's version and build ID to every key, so an entry is never served to another
 * toolchain or another build of the plugin. Every other suffix is a record namespace whose
 * entries are replaced by later writes (last writer wins).
 *
 * Cache errors are misses or dropped writes. No exception crosses the callback boundary.
 * Calls are synchronous: a stalled filesystem can delay a callback until the OS returns.
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */

// NOLINTBEGIN
#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Outcome of a cache callback.
 */
typedef enum
{
    HIPDNN_PLUGIN_CACHE_HIT = 0, ///< `get` found a value; `put` stored or kept one.
    /// `get` found a negative entry (a stable "not supported" result). Its value may be empty
    /// and must not be used as data.
    HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE = 1,
    HIPDNN_PLUGIN_CACHE_MISS = 2, ///< No entry, or the cache is off for this call.
    HIPDNN_PLUGIN_CACHE_ERROR = 3, ///< Bad arguments, such as an invalid suffix.
} hipdnnPluginCacheStatus_t;

/** @brief `put` flag: the value is a stable negative result. */
#define HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE 0x1U
/** @brief `put` flag: keep an existing entry for the key instead of replacing it. */
#define HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT 0x2U
/**
 * @brief `put` flag: replace an existing entry even in a write-once `code` namespace (for example
 *        after a cached code object failed module load and was recompiled). Mutually exclusive with
 *        `HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT`.
 */
#define HIPDNN_PLUGIN_CACHE_FLAG_REPLACE 0x4U

/**
 * @brief A value returned by `get`.
 *
 * `data` points at backend-owned bytes, the complete value of one earlier `put`. It stays
 * valid until the plugin passes `release_context` to `release`, from any thread. The plugin
 * must call `release` exactly once for every `get` that returned a hit.
 */
typedef struct
{
    const void* data;
    size_t size;
    void* release_context;
} hipdnnPluginCacheValue_t;

/**
 * @brief The callback table.
 *
 * Starts with its size and a version; members are only ever appended. A plugin reads only
 * members that lie within `struct_size` and that its `version` knows.
 *
 * Every callback is thread-safe and may be called from any thread. `scope` is
 * `process_scope` in version 1. `ns_suffix` is a NUL-terminated string of lower-case
 * letters, digits, `_`, `-` and `/`, never `..`. `schema` is the plugin's version of the key
 * and value format for that suffix.
 */
typedef struct
{
    size_t struct_size; ///< sizeof(hipdnnPluginCacheCallbacks_t) as the backend built it.
    uint32_t version; ///< 1.
    void* user_data; ///< Passed back unchanged to every callback.
    void* process_scope; ///< The scope for calls that are not made for one plan.

    hipdnnPluginCacheStatus_t (*get)(void* user_data,
                                     void* scope,
                                     const char* ns_suffix,
                                     uint32_t schema,
                                     const void* key,
                                     size_t key_size,
                                     hipdnnPluginCacheValue_t* out);

    void (*release)(void* user_data, void* release_context);

    hipdnnPluginCacheStatus_t (*put)(void* user_data,
                                     void* scope,
                                     const char* ns_suffix,
                                     uint32_t schema,
                                     const void* key,
                                     size_t key_size,
                                     const void* value,
                                     size_t value_size,
                                     uint32_t flags);
} hipdnnPluginCacheCallbacks_t;

/** @brief The version of hipdnnPluginCacheCallbacks_t this header describes. */
#define HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION 1U

/**
 * @brief Gives the plugin the backend's cache callbacks. Optional export, engine API 1.8.0.
 *
 * Called at most once per load, after hipdnnPluginSetLoggingCallback(). The table and
 * everything it points to stay valid until the plugin is unloaded; after process exit has
 * begun, every `get` is a miss and every `put` is dropped.
 *
 * @param[in] callbacks The table. Never NULL.
 * @return HIPDNN_PLUGIN_STATUS_SUCCESS, or HIPDNN_PLUGIN_STATUS_BAD_PARAM if the table is
 *         too small for version 1; the plugin then runs without the cache.
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */
HIPDNN_PLUGIN_NODISCARD HIPDNN_PLUGIN_EXPORT hipdnnPluginStatus_t
    hipdnnPluginSetCacheCallbacks(const hipdnnPluginCacheCallbacks_t* callbacks);

#ifdef __cplusplus
}
#endif
// NOLINTEND
