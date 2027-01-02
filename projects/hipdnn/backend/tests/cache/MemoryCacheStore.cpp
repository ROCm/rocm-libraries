// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/MemoryCacheStore.hpp"

#include <algorithm>

namespace hipdnn_backend::cache
{

MemoryCacheStore::MemoryCacheStore(std::string name)
    : _name(std::move(name))
{
}

std::string MemoryCacheStore::describe() const
{
    return _name;
}

StoreCapabilities MemoryCacheStore::capabilities() const
{
    StoreCapabilities capabilities;
    capabilities.writable = true;
    capabilities.enumerable = true;
    capabilities.atomicMerge = true;
    return capabilities;
}

MemoryCacheStore::Key MemoryCacheStore::keyFor(const CacheAddress& address)
{
    return {std::string(address.nameSpace), address.digest};
}

void MemoryCacheStore::storeLocked(const CacheAddress& address, std::vector<uint8_t> bytes)
{
    auto& entry = _entries[keyFor(address)];
    entry.bytes = std::move(bytes);
    entry.pinned = address.pinned;
    entry.lastUse = ++_clock;
}

StoreStatus MemoryCacheStore::get(const CacheAddress& address, std::vector<uint8_t>& out)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _entries.find(keyFor(address));
        if(found == _entries.end())
        {
            return StoreStatus::MISS;
        }
        out = found->second.bytes;
        return StoreStatus::OK;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus MemoryCacheStore::put(const CacheAddress& address, ConstBytes framed, PutMode mode)
{
    try
    {
        std::vector<uint8_t> bytes(framed.data, framed.data + framed.size);
        const std::lock_guard<std::mutex> lock(_mutex);
        if(mode == PutMode::IF_ABSENT && _entries.count(keyFor(address)) != 0)
        {
            return StoreStatus::EXISTS;
        }
        storeLocked(address, std::move(bytes));
        return StoreStatus::OK;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus MemoryCacheStore::merge(const CacheAddress& address, const MergeResolver& resolve)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        std::optional<std::vector<uint8_t>> existing;
        const auto found = _entries.find(keyFor(address));
        if(found != _entries.end())
        {
            existing = found->second.bytes;
        }
        auto result = resolve(existing);
        if(result)
        {
            storeLocked(address, std::move(*result));
        }
        return StoreStatus::OK;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus MemoryCacheStore::remove(const CacheAddress& address)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _entries.erase(keyFor(address)) != 0 ? StoreStatus::OK : StoreStatus::MISS;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

void MemoryCacheStore::touch(const CacheAddress& address)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        const auto found = _entries.find(keyFor(address));
        if(found != _entries.end())
        {
            found->second.lastUse = ++_clock;
        }
    }
    catch(...)
    {
        // Best effort by contract.
        return;
    }
}

StoreStatus MemoryCacheStore::enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        out.clear();
        for(const auto& [key, entry] : _entries)
        {
            if(key.first == nameSpace)
            {
                out.push_back(key.second);
            }
        }
        return StoreStatus::OK;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus MemoryCacheStore::usage(StoreUsage& out)
{
    const std::lock_guard<std::mutex> lock(_mutex);
    out = {};
    for(const auto& [key, entry] : _entries)
    {
        if(entry.pinned)
        {
            out.pinnedBytes += entry.bytes.size();
            ++out.pinnedEntries;
        }
        else
        {
            out.rotatingBytes += entry.bytes.size();
            ++out.rotatingEntries;
        }
    }
    return StoreStatus::OK;
}

StoreStatus MemoryCacheStore::prune(const PruneTarget& target, PruneResult& result)
{
    try
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        result = {};

        // Least recently used first within each class.
        std::vector<std::map<Key, Entry>::iterator> rotating;
        std::vector<std::map<Key, Entry>::iterator> pinned;
        StoreUsage current;
        for(auto it = _entries.begin(); it != _entries.end(); ++it)
        {
            if(it->second.pinned)
            {
                pinned.push_back(it);
                current.pinnedBytes += it->second.bytes.size();
                ++current.pinnedEntries;
            }
            else
            {
                rotating.push_back(it);
                current.rotatingBytes += it->second.bytes.size();
                ++current.rotatingEntries;
            }
        }
        const auto byLastUse
            = [](const auto& a, const auto& b) { return a->second.lastUse < b->second.lastUse; };
        std::sort(rotating.begin(), rotating.end(), byLastUse);
        std::sort(pinned.begin(), pinned.end(), byLastUse);

        const auto evict = [&](std::map<Key, Entry>::iterator it) {
            const auto bytes = it->second.bytes.size();
            if(it->second.pinned)
            {
                current.pinnedBytes -= bytes;
                --current.pinnedEntries;
            }
            else
            {
                current.rotatingBytes -= bytes;
                --current.rotatingEntries;
            }
            result.removedBytes += bytes;
            ++result.removedEntries;
            _entries.erase(it);
        };

        size_t nextPinned = 0;
        while(nextPinned < pinned.size()
              && (current.pinnedBytes > target.pinnedMaxBytes
                  || current.pinnedEntries > target.pinnedMaxEntries))
        {
            evict(pinned[nextPinned++]);
        }
        size_t nextRotating = 0;
        const auto overTotal = [&] {
            return current.pinnedBytes + current.rotatingBytes > target.maxBytes
                   || current.pinnedEntries + current.rotatingEntries > target.maxEntries;
        };
        while(overTotal() && nextRotating < rotating.size())
        {
            evict(rotating[nextRotating++]);
        }
        // Pinned entries within their budget stay, even if the total is still over the target.
        result.remaining = current;
        result.remainingKnown = true;
        return StoreStatus::OK;
    }
    catch(...)
    {
        return StoreStatus::FAILED;
    }
}

StoreStatus MemoryCacheStore::clear()
{
    const std::lock_guard<std::mutex> lock(_mutex);
    _entries.clear();
    return StoreStatus::OK;
}

} // namespace hipdnn_backend::cache
