// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_data_sdk/utilities/Sha256.hpp>
#include <hipdnn_data_sdk/utilities/cache/CacheBytes.hpp>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// @file CacheStore.hpp
/// @brief The interface every cache tier below process memory is built on (RFC 0026 §8.3, §8.4).
///
/// A store keeps opaque framed bytes under a namespace and a digest. It never sees full keys and
/// never interprets values: the core frames and verifies every entry (§8.2). Every operation
/// reports failure through its status and never throws (contract rule C4).
namespace hipdnn_backend::cache
{

using hipdnn_data_sdk::utilities::Sha256Digest;
using hipdnn_data_sdk::utilities::cache::ConstBytes;

/// Where a store keeps one entry.
struct CacheAddress
{
    /// The namespace, for example "plugins/hip_kernel/code".
    std::string_view nameSpace;
    /// SHA-256 of the namespace, schema version and key (cacheEntryDigest()).
    Sha256Digest digest{};
    /// Pinned entries are kept within the pinned budget and evicted after rotating ones (§8.7).
    /// Whether a namespace is pinned is fixed by the namespace, so every reader and writer of an
    /// address agrees on it.
    bool pinned = false;
};

enum class StoreStatus
{
    /// The operation did what was asked.
    OK,
    /// get: no entry. remove: nothing to remove.
    MISS,
    /// put in IF_ABSENT mode: an entry already exists and was kept.
    EXISTS,
    /// The store refused a write because it is, or has become, read-only (C6).
    READ_ONLY,
    /// The operation does not apply to this store (see StoreCapabilities).
    UNSUPPORTED,
    /// The call did not finish within its time bound (C5, C9).
    TIMEOUT,
    /// Any other failure: I/O error, full disk, permission denied. Not named ERROR because
    /// <windows.h> defines ERROR as a macro.
    FAILED,
};

/// What a store can do on the medium it is on (§8.3). Accurate for that medium (C6).
struct StoreCapabilities
{
    /// put, merge, remove and prune are allowed.
    bool writable = false;
    /// Entries outlive the process.
    bool persistent = false;
    /// Safe to read while processes on other nodes write the same medium.
    bool sharedReadSafe = false;
    /// Safe for processes on different nodes to write concurrently.
    bool sharedWriteSafe = false;
    /// enumerate() is supported.
    bool enumerable = false;
    /// merge() runs as one step with respect to other merge() calls on the same address. It does
    /// not serialize put() or remove(): each namespace uses one write mode, merge for replaceable
    /// records and put otherwise, so the two never meet on one address.
    bool atomicMerge = false;
};

enum class PutMode
{
    /// Overwrite an existing entry.
    REPLACE,
    /// Keep an existing entry and report EXISTS; atomic on every store (C2).
    IF_ABSENT,
};

/// Bytes and entry counts, split by class.
struct StoreUsage
{
    uint64_t rotatingBytes = 0;
    uint64_t rotatingEntries = 0;
    uint64_t pinnedBytes = 0;
    uint64_t pinnedEntries = 0;
};

/// What prune() must bring usage under (§8.7).
struct PruneTarget
{
    /// Total bytes and entries, pinned and rotating together.
    uint64_t maxBytes = 0;
    uint64_t maxEntries = 0;
    /// The share of the totals pinned entries may keep before they are evicted too.
    uint64_t pinnedMaxBytes = 0;
    uint64_t pinnedMaxEntries = 0;
};

/// What prune() removed, and what it left.
struct PruneResult
{
    uint64_t removedEntries = 0;
    uint64_t removedBytes = 0;
    /// Usage after the prune, as counted by the prune itself; valid if remainingKnown. The core
    /// resets its usage estimate from it, so replacements counted as new entries do not drift.
    StoreUsage remaining;
    bool remainingKnown = false;
};

/// Decides what merge() stores. Receives the existing framed entry, if any, and returns the
/// framed bytes to store, or nothing to keep the existing entry unchanged.
using MergeResolver = std::function<std::optional<std::vector<uint8_t>>(
    const std::optional<std::vector<uint8_t>>&)>;

class ICacheStore
{
public:
    virtual ~ICacheStore() = default;

    /// A stable description of the store for logs, for example its root path.
    virtual std::string describe() const = 0;

    /// Why the store's most recent failed call on the calling thread failed, for the log: for
    /// example the file operation and the system error behind it. Empty when the store cannot
    /// say. Read it right after the failed call; the next call on the thread may replace it.
    virtual std::string failureDetail() const
    {
        return {};
    }

    virtual StoreCapabilities capabilities() const = 0;

    /// Reads the complete bytes of one earlier put() for @p address into @p out, or reports MISS
    /// (C1). Never creates anything (C3).
    virtual StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) = 0;

    /// Stores @p framed under @p address.
    virtual StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) = 0;

    /// Reads the existing entry, applies @p resolve and stores its result, as one step if the
    /// store has atomicMerge. Reports UNSUPPORTED otherwise; the core then calls get() and put().
    virtual StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) = 0;

    /// Removes the entry if present.
    virtual StoreStatus remove(const CacheAddress& address) = 0;

    /// Records that @p address was used, for least-recently-used eviction (§8.7). Best effort:
    /// a store may skip it, and a failure is not reported.
    virtual void touch(const CacheAddress& address) = 0;

    /// Lists the digests in @p nameSpace. Only for enumerable stores.
    virtual StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) = 0;

    /// Reports current usage.
    virtual StoreStatus usage(StoreUsage& out) = 0;

    /// Removes entries, least recently used first, until usage is within @p target. Rotating
    /// entries go first; pinned entries go only beyond their own budget, even if the total stays
    /// over the target.
    virtual StoreStatus prune(const PruneTarget& target, PruneResult& result) = 0;

    /// Removes every entry. Used by the clear call (§11.2).
    virtual StoreStatus clear() = 0;
};

} // namespace hipdnn_backend::cache
