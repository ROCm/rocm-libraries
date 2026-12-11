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
    /// Every tier: L0, L1 and the shared sources (L2, §8.5).
    FULL,
};

/// Whether this process also writes new entries to a shared source (`HIPDNN_CACHE_L2_WRITER`,
/// RFC 0026 §8.6).
enum class L2WriterMode
{
    /// Only publish fills L2.
    OFF,
    /// This process is the job's one runtime writer.
    THIS_PROCESS,
    /// Every process writes; refused unless the target is shared_write_safe and atomic_merge.
    ALL,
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
    /// `HIPDNN_CACHE_STORE_URL`: a networked store, such as `postgresql://...`, used as the
    /// persistent tier in place of the per-entry file store (§8.3). Empty: the file store.
    std::string storeUrl;
    /// `HIPDNN_CACHE_L2`: shared sources read after an L1 miss, as URLs in lookup order; a bare
    /// path became `file://<path>` (§11.2). Empty under secure execution (§9.3).
    std::vector<std::string> l2Sources;
    /// False when `HIPDNN_CACHE_L2_DEFAULTS=0`: the site and shipped sources are not read.
    bool l2Defaults = true;
    /// Site sources from `<install prefix>/etc/hipdnn/cache-l2.conf` and the system-wide
    /// `/etc/hipdnn/cache-l2.conf` (`%ProgramData%\hipdnn\cache-l2.conf` on Windows when
    /// writable by administrators alone), in file order (§11.2).
    std::vector<std::string> l2SiteSources;
    /// Shipped sources explicitly set by tests; when empty and @ref resolveDefaultShipped is
    /// true, sourcesFor() resolves `<install prefix>/share/hipdnn/cache/<arch>/` lazily on
    /// lookup so CPU-only maintenance calls and pre-fork setup do not initialize HIP (§11.2).
    std::vector<std::string> l2ShippedSources;
    bool resolveDefaultShipped = false;
    L2WriterMode l2Writer = L2WriterMode::OFF;
    /// The value of `HIPDNN_CACHE_L2_WRITER` if it named no mode; the mode is then OFF.
    std::string l2WriterUnrecognized;

    /// The mode for @p nameSpace. A pattern matches a namespace component by component, and `*`
    /// matches one whole component: `plugins/*/code` matches `plugins/hip_kernel/code`.
    NamespaceMode modeFor(std::string_view nameSpace) const;
};

/// @p url with any password or secret query parameter (`password`, `passphrase`, `secret`,
/// `token`, `api_key`, `apikey`, `access_key`) replaced by "***", for logs (§8.3, §11.2, §12).
std::string redactStoreUrl(const std::string& url);

/// Reads the configuration from the environment. Never throws.
CacheConfig resolveCacheConfig();

/// Parses a size such as `512M`, `2G` or `1048576` (binary multiples K, M, G, T). Returns
/// nothing for an empty, malformed or zero value.
std::optional<uint64_t> parseCacheSize(std::string_view text);

/// Parses `HIPDNN_CACHE_NAMESPACES`: `pattern=mode` items separated by `;`. Malformed items are
/// skipped and named in @p rejected.
std::vector<std::pair<std::string, NamespaceMode>>
    parseNamespaceModes(std::string_view text, std::vector<std::string>& rejected);

/// Parses `HIPDNN_CACHE_L2_WRITER`: `off` (or empty), `this-process` or `all`, in any case.
/// Returns nothing for any other value.
std::optional<L2WriterMode> parseL2WriterMode(std::string_view text);

/// One L2 source as a URL: a bare path means `file://` (§11.2). Surrounding blanks are
/// trimmed; blank text gives an empty string.
std::string normalizeL2Source(std::string_view text);

/// Parses `HIPDNN_CACHE_L2`: sources separated by `;`, in lookup order. Empty items are skipped.
std::vector<std::string> parseL2SourceList(std::string_view text);

/// Parses `cache-l2.conf`: one source per line, in file order. Blank lines and lines whose
/// first non-blank character is `#` are skipped.
std::vector<std::string> parseL2ConfFile(std::string_view text);

/// The path of a `file://` URL, or nothing for any other scheme.
std::optional<std::filesystem::path> fileSourcePath(const std::string& url);

/// The site and shipped L2 sources of one installation (§11.2).
struct InstalledL2Sources
{
    std::vector<std::string> site;
    std::vector<std::string> shipped;
};

/// Reads `<prefix>/etc/hipdnn/cache-l2.conf` and, for each arch in @p arches, checks for
/// `<prefix>/share/hipdnn/cache/<arch>/`. Shipped entries are split by arch because ROCm
/// packages per-arch content into per-arch device packages by directory; keys hold the full
/// target ID, so reading every directory of a visible arch is safe. An arch is reduced to its
/// base name (`gfx942:sramecc+:xnack-` reads `gfx942/`); an arch that is not a plain name
/// (letters, digits, `-`, `_`) is skipped, as is a repeated one. A missing or unreadable file
/// gives no site sources. Creates nothing; never throws.
InstalledL2Sources readInstalledL2Sources(const std::filesystem::path& prefix,
                                          const std::vector<std::string>& arches);

/// Shipped L2 sources for the visible HIP devices under the loaded module's prefix, resolved
/// lazily when an L2 lookup or pre-warm needs them (§11.2).
const std::vector<std::string>& defaultShippedL2Sources();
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
    /// The bytes pinned entries may keep under a byte cap of @p maxBytes: PINNED_PERCENT of it,
    /// at most PINNED_MAX_BYTES_CEILING.
    static constexpr uint64_t pinnedByteReserve(uint64_t maxBytes)
    {
        const uint64_t share
            = maxBytes / 100 * PINNED_PERCENT + maxBytes % 100 * PINNED_PERCENT / 100;
        return share < PINNED_MAX_BYTES_CEILING ? share : PINNED_MAX_BYTES_CEILING;
    }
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
