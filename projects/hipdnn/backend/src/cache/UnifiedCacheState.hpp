// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/UnifiedCache.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

/// @file UnifiedCacheState.hpp
/// @brief What the unified cache core keeps per L1 root and per L2 source, shared by the
/// lookup path and the maintenance calls (RFC 0026 §8.5, §8.6).
namespace hipdnn_backend::cache
{

/// The L1 store for one configured root, and what the core tracks about it.
struct UnifiedCache::StoreState
{
    std::string identity;
    /// The configuration this state was built from, to re-resolve placement once (§9.2).
    CacheConfig config;
    Placement placement;
    std::unique_ptr<ICacheStore> store;
    uint64_t maxBytes = 0;
    uint64_t maxEntries = 0;

    std::mutex mutex;
    /// The root has been created for writing.
    bool prepared = false;
    /// Preparing the root failed; L1 is not used for this root in this process.
    bool unusable = false;
    /// Code may be read from and written to this root; false under secure execution (§9.3).
    bool codeAllowed = true;
    /// The root came from HIPDNN_CACHE_DIR and was not relocated, so it may be a symlink.
    bool allowSymlink = false;
    /// Usage estimate: read from the store, then advanced by each write and reduced by each
    /// prune, and read again every so many writes or so much time, since other processes write
    /// the same root (§8.7).
    bool usageKnown = false;
    uint64_t bytes = 0;
    uint64_t entries = 0;
    /// Writes and bytes since usage was last read from the store, and when it was read.
    uint64_t writesSinceScan = 0;
    uint64_t bytesSinceScan = 0;
    std::chrono::steady_clock::time_point lastScan;
    /// Writes left before pruning is attempted again after a prune that failed or timed out.
    uint64_t pruneBackoff = 0;
    /// When free space is next checked, and whether it was below the floor (§8.7).
    std::chrono::steady_clock::time_point nextSpaceCheck;
    bool belowFreeSpaceFloor = false;
};

/// One L2 source, opened on first use and kept for the life of the cache (§8.5).
struct UnifiedCache::SharedSource
{
    std::string url;
    std::mutex mutex;
    /// Opening has been tried; store and refusal no longer change.
    bool tried = false;
    std::unique_ptr<ICacheStore> store;
    /// Why the source is not used, when it is not.
    std::string refusal;
    /// Runtime writer target only: its root was created for writing, or could not be.
    bool prepared = false;
    bool unusable = false;
};

} // namespace hipdnn_backend::cache
