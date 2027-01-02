// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "CacheStore.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

/// @file BackoffCacheStore.hpp
/// @brief Contract rule C9 for networked stores: after repeated timeouts or failures the store
/// is skipped for a back-off period that doubles up to a limit, so an unhealthy server does not
/// make every lookup wait for its deadline (RFC 0026 §8.4).
namespace hipdnn_backend::cache
{

struct BackoffOptions
{
    /// Consecutive TIMEOUT or FAILED results that start a back-off.
    unsigned failuresToBackOff = 3;
    std::chrono::milliseconds firstBackoff{1000};
    std::chrono::milliseconds maxBackoff{std::chrono::minutes(5)};
    /// Called once each time a back-off starts, with a message for the log.
    std::function<void(const std::string&)> log;
    /// The clock; tests replace it.
    std::function<std::chrono::steady_clock::time_point()> now = std::chrono::steady_clock::now;
};

class BackoffCacheStore final : public ICacheStore
{
public:
    BackoffCacheStore(std::unique_ptr<ICacheStore> inner, BackoffOptions options);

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

    /// True while calls are being skipped.
    bool backingOff() const;

private:
    /// False if the store is being skipped right now.
    bool admit();
    /// Records a call's outcome and returns @p status.
    StoreStatus record(StoreStatus status);

    std::unique_ptr<ICacheStore> _inner;
    BackoffOptions _options;
    mutable std::mutex _mutex;
    unsigned _failures = 0;
    std::chrono::milliseconds _nextBackoff;
    std::chrono::steady_clock::time_point _skipUntil;
};

} // namespace hipdnn_backend::cache
