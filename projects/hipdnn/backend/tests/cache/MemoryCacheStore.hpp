// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "cache/CacheStore.hpp"

#include <map>
#include <mutex>
#include <string>
#include <utility>

/// @file MemoryCacheStore.hpp
/// @brief The in-memory reference store (RFC 0026 §16.1, R16).
///
/// It meets the store contract in the simplest possible way, so the contract suite and the core
/// tests can tell a contract violation in another store from a test mistake. It is not a tier:
/// the core keeps its own process-memory tier (L0) of decoded values.
namespace hipdnn_backend::cache
{

class MemoryCacheStore final : public ICacheStore
{
public:
    explicit MemoryCacheStore(std::string name = "memory");

    std::string describe() const override;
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
    struct Entry
    {
        std::vector<uint8_t> bytes;
        bool pinned = false;
        uint64_t lastUse = 0;
    };
    using Key = std::pair<std::string, Sha256Digest>;

    static Key keyFor(const CacheAddress& address);
    void storeLocked(const CacheAddress& address, std::vector<uint8_t> bytes);

    std::string _name;
    std::mutex _mutex;
    std::map<Key, Entry> _entries;
    uint64_t _clock = 0;
};

} // namespace hipdnn_backend::cache
