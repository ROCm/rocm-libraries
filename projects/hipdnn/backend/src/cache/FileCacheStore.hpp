// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheStore.hpp"
#include "cache/FileOps.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>

/// @file FileCacheStore.hpp
/// @brief The default store: one file per entry under a root directory (RFC 0026 §8.8).
namespace hipdnn_backend::cache
{

struct FileStoreOptions
{
    /// The store's root. It must exist before the first write; the store creates only the
    /// directories below it.
    std::filesystem::path root;
    /// The root is on a node-local file system (§9.2). Enables merge() under a per-shard lock and
    /// the prune lock; both locks would have to cross nodes on a shared root (C5).
    bool nodeLocal = true;
    /// Refuse every write, as for an L2 source.
    bool readOnly = false;
    /// Flush rotating entries to stable storage before rename, as for a publish destination.
    /// Pinned entries and shared roots are always flushed (§8.8).
    bool syncRotating = false;
    /// Automatically relocated L1 under the shared temp directory. The core still creates the
    /// root on first write. On Linux the store keeps the validated directory open for all I/O.
    bool relocated = false;
};

/// Stores each entry in its own file:
/// `<root>/<pinned|rotating>/<namespace>/<aa>/<bb>/<64 lowercase hex digest>`, where aa and bb
/// are the first two bytes of the digest in hex.
///
/// A write creates a uniquely named temp file next to the entry with exclusive create, flushes
/// it to stable storage and then renames it over the entry (REPLACE) or hard-links it to the
/// entry's name (IF_ABSENT), so a reader sees a whole entry or none (C1, C2). A read uses read(),
/// never mmap, and creates nothing (C3). A write refused with EROFS, EACCES or EPERM turns the
/// store read-only for the rest of its life (C6). No method throws or logs (C4); the core logs,
/// and failureDetail() gives it the file operation and system error behind a failed call.
class FileCacheStore final : public ICacheStore
{
public:
    /// get() refuses larger files, and put() refuses larger entries, so no file the store wrote
    /// is unreadable.
    static constexpr uint64_t MAX_ENTRY_BYTES = uint64_t{64} << 20;
    /// Longest time merge() and prune() wait for their lock (C5).
    static constexpr std::chrono::milliseconds LOCK_WAIT{50};
    /// touch() refreshes an entry's modification time only when it is older than this.
    static constexpr std::chrono::hours TOUCH_INTERVAL{1};
    /// prune() removes temp files left behind by a crashed writer once they are older than this.
    static constexpr std::chrono::hours ABANDONED_TEMP_AGE{24};
    /// The lock file merge() takes in an entry's shard directory, on a node-local root only. It
    /// is created by the first merge into the shard, never by a read (C3).
    static constexpr std::string_view SHARD_LOCK_NAME = ".lock";
    /// The lock file prune() takes in the root, on a node-local root only.
    static constexpr std::string_view PRUNE_LOCK_NAME = ".prune.lock";

    explicit FileCacheStore(FileStoreOptions options);

    /// True for a namespace of components made of [a-z0-9_-], separated by single '/', with no
    /// leading or trailing '/'.
    static bool isValidNamespace(std::string_view nameSpace);

    /// The logical file name for @p address, or an empty path if its namespace is invalid.
    /// For diagnostics only: relocated stores must do I/O through the validated root instead.
    std::filesystem::path entryPath(const CacheAddress& address) const;

    std::string describe() const override;
    /// The file operation behind this thread's most recent failed call and its system error,
    /// for example "replaceFile failed with system error 32". Empty if that call succeeded or
    /// failed for another reason (a size limit, a lock wait that timed out).
    std::string failureDetail() const override;
    StoreCapabilities capabilities() const override;
    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override;
    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override;
    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override;
    StoreStatus remove(const CacheAddress& address) override;
    void touch(const CacheAddress& address) override;
    StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override;
    StoreStatus usage(StoreUsage& out) override;
    StoreStatus prune(const PruneTarget& target, PruneResult& result) override;
    StoreStatus clear() override;

private:
    bool writable() const noexcept;
    void markReadOnly() noexcept;

    struct RootAccess
    {
        StoreStatus status;
        const std::filesystem::path* path = nullptr; ///< Non-null only on OK.
    };
    /// MISS for a not-yet-created relocated root; FAILED if it cannot be used safely.
    RootAccess accessRoot() const;
    StoreStatus entryForIO(const CacheAddress& address, std::filesystem::path& entry) const;
    /// Creates the directories from the class directory down to @p entry's shard directory.
    StoreStatus createShardDirectories(const std::filesystem::path& entry);
    /// Writes @p bytes to @p entry through a temp file (see the class comment).
    StoreStatus writeEntry(const CacheAddress& address,
                           const std::filesystem::path& entry,
                           ConstBytes bytes,
                           PutMode mode);
    std::string tempSuffix() const;

    StoreStatus getImpl(const CacheAddress& address, std::vector<uint8_t>& out) const;
    StoreStatus putImpl(const CacheAddress& address, ConstBytes framed, PutMode mode);
    StoreStatus mergeImpl(const CacheAddress& address, const MergeResolver& resolve);
    StoreStatus enumerateImpl(std::string_view nameSpace, std::vector<Sha256Digest>& out) const;
    StoreStatus usageImpl(StoreUsage& out) const;
    StoreStatus pruneImpl(const PruneTarget& target, PruneResult& result);

    FileStoreOptions _options;
    std::string _hostName;
    std::atomic<bool> _readOnly;
#if defined(__linux__)
    // Published together, once. A missing root at construction is retried after preparation.
    mutable std::mutex _rootMutex;
    mutable file_ops::FileHandle _rootHandle;
    mutable std::filesystem::path _pinnedRoot;
#endif
};

} // namespace hipdnn_backend::cache
