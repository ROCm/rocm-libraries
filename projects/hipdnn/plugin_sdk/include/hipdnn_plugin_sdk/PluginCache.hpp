// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

/**
 * @file PluginCache.hpp
 * @brief C++ access to the backend-owned cache through the plugin cache callbacks (RFC 0026
 *        §11.3), engine API 1.8.0.
 *
 * The backend hands a plugin its cache callbacks through hipdnnPluginSetCacheCallbacks(),
 * which EnginePluginImpl.inl exports. The plugin then reads and writes entries with
 * plugin_cache::get() and plugin_cache::put(). Until a table is installed, and in a plugin
 * loaded by a backend that never installs one, every get() misses and every put() is dropped.
 *
 * Usage:
 * @code
 * namespace pc = hipdnn_plugin_sdk::plugin_cache;
 * if(auto entry = pc::get("code", K_SCHEMA, key); entry && !entry->negative())
 * {
 *     loadCodeObject(entry->bytes());
 * } // the entry's bytes are released here
 * else
 * {
 *     pc::put("code", K_SCHEMA, key, compile(), HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT);
 * }
 * @endcode
 *
 * Introduced in hipdnn_plugin_sdk 1.3.0.
 * @since 1.3.0
 */

#include <hipdnn_data_sdk/Visibility.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>
#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginHelpers.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace hipdnn_plugin_sdk::plugin_cache
{

/// A non-owning view of bytes, shared with the backend's cache key and entry helpers.
using ConstBytes = hipdnn_data_sdk::utilities::cache::ConstBytes;

namespace detail
{

/// Size of a version 1 table: everything up to and including `put`.
inline constexpr size_t K_CACHE_CALLBACKS_V1_SIZE
    = offsetof(hipdnnPluginCacheCallbacks_t, put) + sizeof(hipdnnPluginCacheCallbacks_t::put);

// The copy in CacheCallbacksStore::install reads sizeof(hipdnnPluginCacheCallbacks_t) bytes,
// which validation only guarantees for version 1. A member appended to the table must change
// the copy to read no more than the caller's struct_size.
static_assert(sizeof(hipdnnPluginCacheCallbacks_t) == K_CACHE_CALLBACKS_V1_SIZE,
              "hipdnnPluginCacheCallbacks_t grew: copy only the members within struct_size");

/// The installed callback table of this shared object.
///
/// Trivially destructible and heap-free: `dlclose` under `HIPDNN_PLUGIN_UNLOAD_EAGER` leaks
/// nothing under LeakSanitizer, and C++ static teardown registers no destructor so plugin static
/// destructors running at exit never read freed callback memory. `CachedEntry` copies `release`
/// and `user_data` by value, so live entries remain independent of later installs or clears.
class HIPDNN_HIDDEN CacheCallbacksStore
{
public:
    /// Copies @p callbacks into inline static storage and makes it current.
    void install(const hipdnnPluginCacheCallbacks_t& callbacks) noexcept
    {
        const std::lock_guard<SpinLock> lock(_lock);
        _callbacks = callbacks;
    }

    /// Makes no table current.
    void clear() noexcept
    {
        const std::lock_guard<SpinLock> lock(_lock);
        _callbacks.reset();
    }

    /// Copy under the lock: no reader borrows storage that a later install can overwrite.
    /// The lock is released before calling the backend, which may re-enter the plugin.
    std::optional<hipdnnPluginCacheCallbacks_t> snapshot() const noexcept
    {
        const std::lock_guard<SpinLock> lock(_lock);
        return _callbacks;
    }

private:
    // std::mutex need not be trivially destructible. Only a fixed-size copy or reset is guarded.
    class SpinLock
    {
    public:
        void lock() noexcept
        {
            while(_busy.test_and_set(std::memory_order_acquire))
            {
            }
        }

        void unlock() noexcept
        {
            _busy.clear(std::memory_order_release);
        }

    private:
        std::atomic_flag _busy = ATOMIC_FLAG_INIT;
    };

    mutable SpinLock _lock;
    std::optional<hipdnnPluginCacheCallbacks_t> _callbacks;
};

static_assert(std::is_trivially_destructible_v<CacheCallbacksStore>,
              "CacheCallbacksStore must stay trivially destructible across plugin static teardown");

/// HIPDNN_HIDDEN gives each shared object its own store, as each plugin gets its own table.
HIPDNN_HIDDEN inline CacheCallbacksStore& cacheCallbacksStore() noexcept
{
    static CacheCallbacksStore s_store;
    return s_store;
}

/// Validates @p callbacks and installs a copy; the body of hipdnnPluginSetCacheCallbacks().
///
/// Rejects a null table, a table smaller than version 1, version 0, and a null `get`,
/// `release` or `put` with HIPDNN_PLUGIN_STATUS_BAD_PARAM and the last error set; a rejected
/// table changes nothing. Tests install a fake table through this too.
HIPDNN_HIDDEN inline hipdnnPluginStatus_t
    setCacheCallbacks(const hipdnnPluginCacheCallbacks_t* callbacks)
{
    return tryCatch([&, apiName = "hipdnnPluginSetCacheCallbacks"]() {
        throwIfNull(callbacks);
        if(callbacks->struct_size < K_CACHE_CALLBACKS_V1_SIZE)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                        "Cache callback table is too small: struct_size "
                                            + std::to_string(callbacks->struct_size)
                                            + " is below the version 1 size "
                                            + std::to_string(K_CACHE_CALLBACKS_V1_SIZE));
        }
        if(callbacks->version < 1U)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                        "Cache callback table has version 0");
        }
        if(callbacks->get == nullptr || callbacks->release == nullptr || callbacks->put == nullptr)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                        "Cache callback table has a null get, release or put");
        }

        cacheCallbacksStore().install(*callbacks);

        LOG_API_SUCCESS(apiName, "version=" << callbacks->version);
    });
}

/// Test only: uninstalls the current table, so get() misses and put() is dropped again.
HIPDNN_HIDDEN inline void clearCacheCallbacksForTesting() noexcept
{
    cacheCallbacksStore().clear();
}

/// The suffix as a NUL-terminated string, or nullopt if it holds a NUL, which the C callback
/// would read as a shorter, different suffix.
HIPDNN_HIDDEN inline std::optional<std::string> terminatedSuffix(std::string_view suffix)
{
    if(suffix.find('\0') != std::string_view::npos)
    {
        return std::nullopt;
    }
    return std::string(suffix);
}
} // namespace detail

/**
 * @brief A value read from the cache. Move-only; releases the backend's bytes exactly once,
 *        when the last owner is destroyed or assigned over.
 */
class HIPDNN_HIDDEN CachedEntry
{
public:
    CachedEntry(const CachedEntry&) = delete;
    CachedEntry& operator=(const CachedEntry&) = delete;

    /** @brief Takes over @p other's bytes; @p other no longer releases them. */
    CachedEntry(CachedEntry&& other) noexcept
        : _release(std::exchange(other._release, nullptr))
        , _userData(std::exchange(other._userData, nullptr))
        , _value(other._value)
        , _negative(other._negative)
    {
    }

    /** @brief Releases this entry's bytes, then takes over @p other's. */
    CachedEntry& operator=(CachedEntry&& other) noexcept
    {
        if(this != &other)
        {
            release();
            _release = std::exchange(other._release, nullptr);
            _userData = std::exchange(other._userData, nullptr);
            _value = other._value;
            _negative = other._negative;
        }
        return *this;
    }

    ~CachedEntry()
    {
        release();
    }

    /**
     * @brief True for a negative entry, a stable "not supported" result stored with
     *        HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE. Its bytes may be empty and are not data.
     */
    bool negative() const noexcept
    {
        return _negative;
    }

    /** @brief The value's bytes, valid while this entry lives. Empty after a move. */
    ConstBytes bytes() const noexcept
    {
        if(_release == nullptr)
        {
            return {};
        }
        return {static_cast<const uint8_t*>(_value.data), _value.size};
    }

private:
    friend HIPDNN_HIDDEN std::optional<CachedEntry>
        get(std::string_view suffix, uint32_t schema, ConstBytes key) noexcept;

    CachedEntry(const hipdnnPluginCacheCallbacks_t& callbacks,
                const hipdnnPluginCacheValue_t& value,
                bool isNegative) noexcept
        : _release(callbacks.release)
        , _userData(callbacks.user_data)
        , _value(value)
        , _negative(isNegative)
    {
    }

    void release() noexcept
    {
        if(_release != nullptr)
        {
            _release(_userData, _value.release_context);
            _release = nullptr;
            _userData = nullptr;
        }
    }

    void (*_release)(void*, void*) = nullptr;
    void* _userData = nullptr;
    hipdnnPluginCacheValue_t _value{};
    bool _negative = false;
};

/**
 * @brief True once the backend has installed its cache callbacks in this plugin.
 */
HIPDNN_HIDDEN inline bool available() noexcept
{
    return detail::cacheCallbacksStore().snapshot().has_value();
}

/**
 * @brief Reads the entry for @p key under `plugins/<plugin name>/<suffix>`.
 *
 * @param[in] suffix The namespace suffix: lower-case letters, digits, `_`, `-` and `/`, never
 *            `..`. `code` is the write-once code namespace; any other suffix is a record
 *            namespace.
 * @param[in] schema The plugin's version of the key and value format for @p suffix.
 * @param[in] key The key bytes.
 * @return The entry on a hit or a negative hit; nullopt on a miss, an error, or when no
 *         callbacks are installed. Never throws.
 */
HIPDNN_HIDDEN inline std::optional<CachedEntry>
    get(std::string_view suffix, uint32_t schema, ConstBytes key) noexcept
{
    const auto snapshot = detail::cacheCallbacksStore().snapshot();
    if(!snapshot.has_value())
    {
        return std::nullopt;
    }
    try
    {
        const auto terminated = detail::terminatedSuffix(suffix);
        if(!terminated.has_value())
        {
            return std::nullopt;
        }
        hipdnnPluginCacheValue_t value{nullptr, 0, nullptr};
        const auto status = snapshot->get(snapshot->user_data,
                                          snapshot->process_scope,
                                          terminated->c_str(),
                                          schema,
                                          key.data,
                                          key.size,
                                          &value);
        if(status == HIPDNN_PLUGIN_CACHE_HIT)
        {
            return CachedEntry(*snapshot, value, false);
        }
        if(status == HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE)
        {
            return CachedEntry(*snapshot, value, true);
        }
        return std::nullopt;
    }
    catch(...)
    {
        return std::nullopt;
    }
}

/**
 * @brief Writes @p value for @p key under `plugins/<plugin name>/<suffix>`.
 *
 * A record namespace replaces an existing entry (last writer wins) unless @p flags has
 * HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT; the `code` namespace keeps the first value written unless
 * @p flags has HIPDNN_PLUGIN_CACHE_FLAG_REPLACE.
 *
 * @param[in] suffix The namespace suffix, as for get().
 * @param[in] schema The plugin's version of the key and value format for @p suffix.
 * @param[in] key The key bytes.
 * @param[in] value The value bytes. Copied by the backend before put() returns.
 * @param[in] flags Combination of `HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE`,
 *            `HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT`, or `HIPDNN_PLUGIN_CACHE_FLAG_REPLACE`.
 * @return True if the backend stored the value or kept an existing one; false if it dropped
 *         the write or no callbacks are installed. Never throws.
 */
HIPDNN_HIDDEN inline bool put(std::string_view suffix,
                              uint32_t schema,
                              ConstBytes key,
                              ConstBytes value,
                              uint32_t flags = 0U) noexcept
{
    const auto snapshot = detail::cacheCallbacksStore().snapshot();
    if(!snapshot.has_value())
    {
        return false;
    }
    try
    {
        const auto terminated = detail::terminatedSuffix(suffix);
        if(!terminated.has_value())
        {
            return false;
        }
        const auto status = snapshot->put(snapshot->user_data,
                                          snapshot->process_scope,
                                          terminated->c_str(),
                                          schema,
                                          key.data,
                                          key.size,
                                          value.data,
                                          value.size,
                                          flags);
        return status == HIPDNN_PLUGIN_CACHE_HIT;
    }
    catch(...)
    {
        return false;
    }
}

} // namespace hipdnn_plugin_sdk::plugin_cache
