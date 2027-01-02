// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "BackoffCacheStore.hpp"

#include <algorithm>
#include <utility>

namespace hipdnn_backend::cache
{

BackoffCacheStore::BackoffCacheStore(std::unique_ptr<ICacheStore> inner, BackoffOptions options)
    : _inner(std::move(inner))
    , _options(std::move(options))
    , _nextBackoff(_options.firstBackoff)
{
}

std::string BackoffCacheStore::describe() const
{
    return _inner->describe();
}

StoreCapabilities BackoffCacheStore::capabilities() const
{
    return _inner->capabilities();
}

bool BackoffCacheStore::backingOff() const
{
    const std::lock_guard<std::mutex> lock(_mutex);
    return _options.now() < _skipUntil;
}

bool BackoffCacheStore::admit()
{
    const std::lock_guard<std::mutex> lock(_mutex);
    return _options.now() >= _skipUntil;
}

StoreStatus BackoffCacheStore::record(StoreStatus status)
{
    uint32_t trippedFailures = 0;
    int64_t backoffMs = 0;
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        if(status == StoreStatus::READ_ONLY || status == StoreStatus::UNSUPPORTED)
        {
            return status;
        }
        if(status != StoreStatus::TIMEOUT && status != StoreStatus::FAILED)
        {
            _failures = 0;
            _nextBackoff = _options.firstBackoff;
            return status;
        }
        const auto current = _options.now();
        if(current < _skipUntil)
        {
            return status;
        }
        if(++_failures < _options.failuresToBackOff)
        {
            return status;
        }
        _skipUntil = current + _nextBackoff;
        trippedFailures = _failures;
        backoffMs = _nextBackoff.count();
        _failures = 0;
        _nextBackoff = std::min(_nextBackoff * 2, _options.maxBackoff);
    }
    if(_options.log)
    {
        _options.log(_inner->describe() + ": " + std::to_string(trippedFailures)
                     + " calls in a row timed out or failed; skipping it for "
                     + std::to_string(backoffMs) + " ms");
    }
    return status;
}

StoreStatus BackoffCacheStore::get(const CacheAddress& address, std::vector<uint8_t>& out)
{
    return admit() ? record(_inner->get(address, out)) : StoreStatus::TIMEOUT;
}

StoreStatus BackoffCacheStore::put(const CacheAddress& address, ConstBytes framed, PutMode mode)
{
    return admit() ? record(_inner->put(address, framed, mode)) : StoreStatus::TIMEOUT;
}

StoreStatus BackoffCacheStore::merge(const CacheAddress& address, const MergeResolver& resolve)
{
    return admit() ? record(_inner->merge(address, resolve)) : StoreStatus::TIMEOUT;
}

StoreStatus BackoffCacheStore::remove(const CacheAddress& address)
{
    return admit() ? record(_inner->remove(address)) : StoreStatus::TIMEOUT;
}

void BackoffCacheStore::touch(const CacheAddress& address)
{
    if(admit())
    {
        _inner->touch(address);
    }
}

StoreStatus BackoffCacheStore::enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out)
{
    return admit() ? record(_inner->enumerate(nameSpace, out)) : StoreStatus::TIMEOUT;
}

StoreStatus BackoffCacheStore::usage(StoreUsage& out)
{
    return admit() ? record(_inner->usage(out)) : StoreStatus::TIMEOUT;
}

StoreStatus BackoffCacheStore::prune(const PruneTarget& target, PruneResult& result)
{
    // A prune that found another pruner busy reports TIMEOUT without the server being
    // unhealthy, so prune results never start a back-off.
    if(!admit())
    {
        return StoreStatus::TIMEOUT;
    }
    return _inner->prune(target, result);
}

StoreStatus BackoffCacheStore::clear()
{
    return admit() ? record(_inner->clear()) : StoreStatus::TIMEOUT;
}

} // namespace hipdnn_backend::cache
