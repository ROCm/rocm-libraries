// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/BackoffCacheStore.hpp"
#include "cache/MemoryCacheStore.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

/// @file TestBackoffCacheStore.cpp
/// @brief RFC 0026 contract rule C9: an unhealthy networked store is skipped with a doubling
/// back-off instead of making every lookup wait for its deadline.
namespace hipdnn_backend::cache
{
namespace
{

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

class FlakyStore final : public ICacheStore
{
public:
    explicit FlakyStore(bool& down, int& calls)
        : _down(down)
        , _calls(calls)
    {
    }

    std::string describe() const override
    {
        return "flaky store";
    }
    StoreCapabilities capabilities() const override
    {
        return _inner.capabilities();
    }
    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
    {
        ++_calls;
        return _down ? StoreStatus::TIMEOUT : _inner.get(address, out);
    }
    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
    {
        ++_calls;
        return _down ? StoreStatus::TIMEOUT : _inner.put(address, framed, mode);
    }
    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
    {
        ++_calls;
        return _down ? StoreStatus::TIMEOUT : _inner.merge(address, resolve);
    }
    StoreStatus remove(const CacheAddress& address) override
    {
        ++_calls;
        return _down ? StoreStatus::TIMEOUT : _inner.remove(address);
    }
    void touch(const CacheAddress& address) override
    {
        _inner.touch(address);
    }
    StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override
    {
        return _inner.enumerate(nameSpace, out);
    }
    StoreStatus usage(StoreUsage& out) override
    {
        return _inner.usage(out);
    }
    StoreStatus prune(const PruneTarget& target, PruneResult& result) override
    {
        ++_calls;
        return _down ? StoreStatus::TIMEOUT : _inner.prune(target, result);
    }
    StoreStatus clear() override
    {
        return _inner.clear();
    }

private:
    MemoryCacheStore _inner;
    bool& _down;
    int& _calls;
};

struct Harness
{
    bool down = false;
    int calls = 0;
    Clock::time_point now;
    std::vector<std::string> logged;
    std::unique_ptr<BackoffCacheStore> store;

    Harness()
    {
        BackoffOptions options;
        options.failuresToBackOff = 3;
        options.firstBackoff = milliseconds(1000);
        options.maxBackoff = milliseconds(4000);
        options.log = [this](const std::string& message) { logged.push_back(message); };
        options.now = [this] { return now; };
        store = std::make_unique<BackoffCacheStore>(std::make_unique<FlakyStore>(down, calls),
                                                    std::move(options));
    }

    StoreStatus get() const
    {
        std::vector<uint8_t> out;
        return store->get(CacheAddress{"selection", {}, true}, out);
    }
};

TEST(TestBackoffCacheStore, RepeatedTimeoutsSkipTheStoreUntilTheBackoffEnds)
{
    Harness harness;
    harness.down = true;
    for(int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(harness.get(), StoreStatus::TIMEOUT);
    }
    EXPECT_EQ(harness.calls, 3);
    ASSERT_EQ(harness.logged.size(), 1U);
    EXPECT_NE(harness.logged.front().find("1000 ms"), std::string::npos);

    EXPECT_EQ(harness.get(), StoreStatus::TIMEOUT);
    EXPECT_EQ(harness.calls, 3);
    EXPECT_TRUE(harness.store->backingOff());

    harness.now += milliseconds(1000);
    harness.down = false;
    EXPECT_EQ(harness.get(), StoreStatus::MISS);
    EXPECT_EQ(harness.calls, 4);
    EXPECT_FALSE(harness.store->backingOff());
}

TEST(TestBackoffCacheStore, TheBackoffDoublesUpToTheLimitAndResetsOnSuccess)
{
    Harness harness;
    harness.down = true;
    const auto failUntilBackoff = [&] {
        for(int i = 0; i < 3; ++i)
        {
            harness.get();
        }
    };
    failUntilBackoff();
    harness.now += milliseconds(1000);
    failUntilBackoff();
    harness.now += milliseconds(2000);
    failUntilBackoff();
    harness.now += milliseconds(4000);
    failUntilBackoff();
    ASSERT_EQ(harness.logged.size(), 4U);
    EXPECT_NE(harness.logged[1].find("2000 ms"), std::string::npos);
    EXPECT_NE(harness.logged[2].find("4000 ms"), std::string::npos);
    EXPECT_NE(harness.logged[3].find("4000 ms"), std::string::npos) << "capped at the limit";

    harness.now += milliseconds(4000);
    harness.down = false;
    EXPECT_EQ(harness.get(), StoreStatus::MISS);
    harness.down = true;
    failUntilBackoff();
    EXPECT_NE(harness.logged.back().find("1000 ms"), std::string::npos)
        << "a success resets the back-off";
}

TEST(TestBackoffCacheStore, FailuresSeparatedBySuccessesNeverBackOff)
{
    Harness harness;
    for(int i = 0; i < 10; ++i)
    {
        harness.down = true;
        harness.get();
        harness.get();
        harness.down = false;
        EXPECT_EQ(harness.get(), StoreStatus::MISS);
    }
    EXPECT_TRUE(harness.logged.empty());
}

TEST(TestBackoffCacheStore, ABusyPrunerDoesNotCountAsAFailure)
{
    Harness harness;
    harness.down = true;
    PruneResult result;
    for(int i = 0; i < 5; ++i)
    {
        EXPECT_EQ(harness.store->prune(PruneTarget{}, result), StoreStatus::TIMEOUT);
    }
    EXPECT_FALSE(harness.store->backingOff());
    EXPECT_TRUE(harness.logged.empty());
}

TEST(TestBackoffCacheStore, ReadOnlyAndUnsupportedStatusesDoNotResetFailureCount)
{
    class ReadOnlyWriteStore final : public ICacheStore
    {
    public:
        std::string describe() const override
        {
            return "ro-plugin";
        }
        StoreCapabilities capabilities() const override
        {
            return {};
        }
        StoreStatus get(const CacheAddress& /*address*/, std::vector<uint8_t>& /*out*/) override
        {
            ++gets;
            return StoreStatus::TIMEOUT;
        }
        StoreStatus
            put(const CacheAddress& /*address*/, ConstBytes /*framed*/, PutMode /*mode*/) override
        {
            return StoreStatus::READ_ONLY;
        }
        StoreStatus merge(const CacheAddress& /*address*/,
                          const MergeResolver& /*resolve*/) override
        {
            return StoreStatus::UNSUPPORTED;
        }
        StoreStatus remove(const CacheAddress& /*address*/) override
        {
            return StoreStatus::READ_ONLY;
        }
        void touch(const CacheAddress& /*address*/) override {}
        StoreStatus enumerate(std::string_view /*nameSpace*/,
                              std::vector<Sha256Digest>& /*out*/) override
        {
            return StoreStatus::UNSUPPORTED;
        }
        StoreStatus usage(StoreUsage& /*out*/) override
        {
            return StoreStatus::UNSUPPORTED;
        }
        StoreStatus prune(const PruneTarget& /*target*/, PruneResult& /*result*/) override
        {
            return StoreStatus::UNSUPPORTED;
        }
        StoreStatus clear() override
        {
            return StoreStatus::READ_ONLY;
        }

        int gets = 0;
    };

    auto inner = std::make_unique<ReadOnlyWriteStore>();
    auto* raw = inner.get();
    auto now = std::chrono::steady_clock::time_point{};
    std::vector<std::string> warnings;
    BackoffOptions opts;
    opts.failuresToBackOff = 3;
    opts.firstBackoff = std::chrono::milliseconds(1000);
    opts.now = [&now] { return now; };
    opts.log = [&warnings](const std::string& msg) { warnings.push_back(msg); };

    BackoffCacheStore store(std::move(inner), opts);
    const CacheAddress addr{"plugins/test/code", Sha256Digest{}, false};
    std::vector<uint8_t> out;
    const uint8_t byte = 1;
    for(int i = 0; i < 5; ++i)
    {
        EXPECT_EQ(store.get(addr, out), StoreStatus::TIMEOUT);
        (void)store.put(addr, {&byte, 1}, PutMode::IF_ABSENT);
        (void)store.merge(addr, [](const auto&) { return std::nullopt; });
    }
    EXPECT_EQ(raw->gets, 3);
    EXPECT_TRUE(store.backingOff());
    EXPECT_EQ(warnings.size(), 1U);
}

} // namespace
} // namespace hipdnn_backend::cache
