// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/// @file CacheConfig.hpp
/// @brief Process-wide cache configuration from the environment (RFC 0026 §11.2).
///
/// Configuration is resolved on every lookup, as the cache root always has been, so a change to
/// the environment takes effect at the next lookup. Resolving reads the environment only; it
/// creates nothing.
namespace hipdnn_backend::cache
{

/// How much of the cache a namespace uses (`HIPDNN_CACHE_NAMESPACES`).
enum class NamespaceMode
{
    /// No caching at all.
    OFF,
    /// Process memory (L0) only.
    MEMORY,
    /// L0 and the node-local tier (L1).
    LOCAL,
    /// Every tier. Equivalent to LOCAL until the shared tier exists (§13 step 8).
    FULL,
};

struct CacheConfig
{
    /// `HIPDNN_DISABLE_CACHE`: no persistence for any namespace. L0 still works.
    bool persistenceDisabled = false;
    /// The configured root, or empty if it cannot be resolved.
    std::filesystem::path root;
    /// True if the root came from `HIPDNN_CACHE_DIR`.
    bool explicitRoot = false;
    /// `HIPDNN_CACHE_MAX_SIZE` and `HIPDNN_CACHE_MAX_ENTRIES`, when set to a valid value.
    std::optional<uint64_t> maxBytes;
    std::optional<uint64_t> maxEntries;
    /// `HIPDNN_CACHE_NAMESPACES`, in the order given. A later pattern wins over an earlier one.
    std::vector<std::pair<std::string, NamespaceMode>> namespaceModes;
    /// `HIPDNN_DISABLE_EXACT_ENGINE_CACHE`: the same as `selection=off`, and it wins over
    /// `HIPDNN_CACHE_NAMESPACES`.
    bool selectionDisabled = false;
    /// `HIPDNN_CACHE_TRACE`: log every hit, miss and write.
    bool trace = false;
    /// `HIPDNN_CACHE_VERIFY`: recompute on every hit and compare (§12).
    bool verify = false;
    /// `HIPDNN_CACHE_SALT`: mixed into every key.
    std::string salt;
    /// `HIPDNN_CACHE_STORE_URL`: a networked or plugin-backed store, such as `postgresql://...`,
    /// used as the persistent tier in place of the per-entry file store (§8.3). Empty: file store.
    std::string storeUrl;

    /// The mode for @p nameSpace. A pattern matches a namespace component by component, and `*`
    /// matches one whole component: `plugins/*/code` matches `plugins/hip_kernel/code`.
    NamespaceMode modeFor(std::string_view nameSpace) const;
};

/// @p url with any password or secret query parameter (`password`, `passwd`, `token`,
/// `access_token`, `api_key`, `secret`, `signature`, `x-amz-signature`) replaced by "***", for
/// logs (§8.3, §11.2, §12).
std::string redactStoreUrl(const std::string& url);

/// Reads the configuration from the environment. Never throws.
CacheConfig resolveCacheConfig();

/// Process-wide programmatic cache settings applied via `hipdnnSetCacheConfig_ext()`.
struct ProgrammaticCacheConfig
{
    bool persistenceDisabled = false;
    /// Empty = shipped default; bare path or `file://<path>` = explicit file root;
    /// `<scheme>://...` = cache-store plugin URL.
    std::string storeUrl;
    std::optional<uint64_t> maxBytes;
    std::optional<uint64_t> maxEntries;

    bool operator==(const ProgrammaticCacheConfig& other) const
    {
        return persistenceDisabled == other.persistenceDisabled && storeUrl == other.storeUrl
               && maxBytes == other.maxBytes && maxEntries == other.maxEntries;
    }
};

/// Updates the programmatic cache settings. Throws `HipdnnException(HIPDNN_STATUS_NOT_SUPPORTED)`
/// when @p hasActiveHandles is true and @p next differs from the current settings.
void setProgrammaticCacheConfig(const ProgrammaticCacheConfig& next, bool hasActiveHandles);

/// True when any `HIPDNN_DISABLE_CACHE` / `HIPDNN_CACHE_*` environment variable is overriding
/// programmatic cache settings.
bool isCacheConfigOverriddenByEnv();

/// Parses a `"file://..."` store URL into a local filesystem path (handling RFC 8089
/// `"file://localhost/..."`, leading `~`/`%USERPROFILE%`, and Windows drive URIs). Returns
/// `std::nullopt` if @p text does not use the `"file://"` scheme; returns an empty path (setting
/// `*unsupportedAuthority = true` when a non-local authority is given on POSIX) if malformed.
std::optional<std::filesystem::path> parseFileStoreUrl(std::string_view text,
                                                       bool* unsupportedAuthority = nullptr);
/// Parses a size such as `512M`, `2G` or `1048576` (binary multiples K, M, G, T). Returns
/// nothing for an empty, malformed or zero value.
std::optional<uint64_t> parseCacheSize(std::string_view text);

/// Parses `HIPDNN_CACHE_NAMESPACES`: `pattern=mode` items separated by `;`. Malformed items are
/// skipped and named in @p rejected.
std::vector<std::pair<std::string, NamespaceMode>>
    parseNamespaceModes(std::string_view text, std::vector<std::string>& rejected);

/// The fixed limits of RFC 0026 §8.7, before any environment override.
struct CacheLimitDefaults
{
    static constexpr uint64_t MAX_BYTES = 2ULL << 30U;
    static constexpr uint64_t MAX_BYTES_RAM = 256ULL << 20U;
    static constexpr uint64_t MAX_ENTRIES = 100000;
    /// Percent of each cap that pinned entries may keep.
    static constexpr uint64_t PINNED_PERCENT = 25;
    /// The pinned byte reserve never exceeds this, however large the byte cap: a raised cap is
    /// for rotating entries, and pinned records are small (§8.7).
    static constexpr uint64_t PINNED_MAX_BYTES_CEILING = 128ULL << 20U;
    static constexpr uint64_t MAX_RECORD_BYTES = 1ULL << 20U;
    static constexpr uint64_t MAX_CODE_BYTES = 16ULL << 20U;
    /// Below this percent of free space on the L1 filesystem, L1 stops writing.
    static constexpr uint64_t FREE_SPACE_FLOOR_PERCENT = 10;
    /// Process-memory (L0) budget for cached values. Each entry is charged for its value, its
    /// key and a fixed overhead, so empty values cannot grow L0 without bound.
    static constexpr uint64_t L0_MAX_BYTES = 64ULL << 20U;
    /// Process-memory (L0) entry cap, whatever the entries' sizes.
    static constexpr uint64_t L0_MAX_ENTRIES = 16384;
    /// An L0 hit refreshes the entry's L1 recency at most this often, the same granularity at
    /// which FileCacheStore::touch() refreshes a modification time (§8.7).
    static constexpr std::chrono::hours L1_TOUCH_INTERVAL{1};
    /// The core re-reads L1 usage from the store after this many writes, 1 / USAGE_RESYNC_DIVISOR
    /// of the byte cap written, or this long since the last read, whichever comes first, so
    /// processes sharing a root do not each drift past the caps on their own estimate (§8.7).
    static constexpr uint64_t USAGE_RESYNC_WRITES = 1000;
    static constexpr uint64_t USAGE_RESYNC_DIVISOR = 8;
    static constexpr std::chrono::minutes USAGE_RESYNC_INTERVAL{10};
};

} // namespace hipdnn_backend::cache
