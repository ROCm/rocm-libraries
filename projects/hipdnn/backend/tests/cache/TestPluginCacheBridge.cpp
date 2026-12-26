// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "cache/CodeIdentity.hpp"
#include "cache/FileCacheStore.hpp"
#include "cache/MemoryCacheStore.hpp"
#include "cache/PluginCacheBridge.hpp"
#include "cache/UnifiedCache.hpp"

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/cache/CacheEntryFraming.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

/// @file TestPluginCacheBridge.cpp
/// @brief RFC 0026 §11.3: the plugin cache callback table, against a cache with an in-memory L1
/// so each case sees exactly what the plugin's calls stored.
namespace hipdnn_backend::cache
{
namespace
{

using hipdnn_data_sdk::utilities::Sha256Digest;

/// Forwards to a shared store, so two caches (two "processes") share one L1.
class SharedStore final : public ICacheStore
{
public:
    explicit SharedStore(std::shared_ptr<ICacheStore> inner)
        : _inner(std::move(inner))
    {
    }

    std::string describe() const override
    {
        return "shared test store";
    }
    StoreCapabilities capabilities() const override
    {
        return _inner->capabilities();
    }
    StoreStatus get(const CacheAddress& address, std::vector<uint8_t>& out) override
    {
        return _inner->get(address, out);
    }
    StoreStatus put(const CacheAddress& address, ConstBytes framed, PutMode mode) override
    {
        return _inner->put(address, framed, mode);
    }
    StoreStatus merge(const CacheAddress& address, const MergeResolver& resolve) override
    {
        return _inner->merge(address, resolve);
    }
    StoreStatus remove(const CacheAddress& address) override
    {
        return _inner->remove(address);
    }
    void touch(const CacheAddress& address) override
    {
        _inner->touch(address);
    }
    StoreStatus enumerate(std::string_view nameSpace, std::vector<Sha256Digest>& out) override
    {
        return _inner->enumerate(nameSpace, out);
    }
    StoreStatus usage(StoreUsage& out) override
    {
        return _inner->usage(out);
    }
    StoreStatus prune(const PruneTarget& target, PruneResult& result) override
    {
        return _inner->prune(target, result);
    }
    StoreStatus clear() override
    {
        return _inner->clear();
    }

private:
    std::shared_ptr<ICacheStore> _inner;
};

/// Caches with injected configuration over one in-memory L1 the test can inspect.
struct Harness
{
    CacheConfig config;
    Placement placement;
    std::shared_ptr<ICacheStore> l1 = std::make_shared<MemoryCacheStore>();

    Harness()
    {
        config.root = "/test/root";
        placement.l1Root = config.root;
        placement.summary = "test placement";
    }

    std::unique_ptr<UnifiedCache> makeCache()
    {
        return std::make_unique<UnifiedCache>(
            [this] { return config; },
            [this](const CacheConfig&) { return placement; },
            [this](const Placement&) { return std::make_unique<SharedStore>(l1); },
            [](const std::filesystem::path&, bool, bool) { return DirectoryState::DIRECTORY; });
    }

    /// Entries L1 holds in @p nameSpace.
    size_t entriesIn(const std::string& nameSpace) const
    {
        std::vector<Sha256Digest> digests;
        if(l1->enumerate(nameSpace, digests) != StoreStatus::OK)
        {
            return 0;
        }
        return digests.size();
    }
};

Sha256Digest digestOf(uint8_t fill)
{
    Sha256Digest digest{};
    digest.fill(fill);
    return digest;
}

/// The code identity a context reports, and how often it was asked for it.
struct Identity
{
    std::optional<Sha256Digest> fingerprint = digestOf(1);
    std::optional<std::string> buildId = std::string("build-id:00ff");
    std::shared_ptr<std::atomic<int>> fingerprintCalls = std::make_shared<std::atomic<int>>(0);
    std::shared_ptr<std::atomic<int>> buildIdCalls = std::make_shared<std::atomic<int>>(0);

    PluginCodeIdentitySources sources() const
    {
        PluginCodeIdentitySources sources;
        sources.compilerFingerprint
            = [fingerprint = fingerprint, calls = fingerprintCalls](const CompilerEnvironment&) {
                  ++*calls;
                  return fingerprint;
              };
        sources.libraryBuildId = [buildId = buildId, calls = buildIdCalls] {
            ++*calls;
            return buildId;
        };
        return sources;
    }
};

/// The result of one get through the table, with its value copied and released.
struct GetResult
{
    hipdnnPluginCacheStatus_t status = HIPDNN_PLUGIN_CACHE_ERROR;
    std::string value;
};

constexpr uint32_t SCHEMA = 3;

class TestPluginCacheBridge : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _cache = _harness.makeCache();
    }

    std::unique_ptr<PluginCacheContext> makeContext(const std::string& name = "Test.Plugin",
                                                    const std::string& version = "1.0.0",
                                                    const Identity& identity = Identity{})
    {
        return std::make_unique<PluginCacheContext>(
            *_cache, name, version, identity.sources(), [this] { return _shuttingDown.load(); });
    }

    static hipdnnPluginCacheStatus_t put(const PluginCacheContext& context,
                                         const char* suffix,
                                         const std::string& key,
                                         const std::string& value,
                                         uint32_t flags = 0,
                                         uint32_t schema = SCHEMA)
    {
        const auto& table = context.callbacks();
        return table.put(table.user_data,
                         table.process_scope,
                         suffix,
                         schema,
                         key.data(),
                         key.size(),
                         value.data(),
                         value.size(),
                         flags);
    }

    static GetResult get(const PluginCacheContext& context,
                         const char* suffix,
                         const std::string& key,
                         uint32_t schema = SCHEMA)
    {
        const auto& table = context.callbacks();
        hipdnnPluginCacheValue_t out{};
        GetResult result;
        result.status = table.get(
            table.user_data, table.process_scope, suffix, schema, key.data(), key.size(), &out);
        if(result.status == HIPDNN_PLUGIN_CACHE_HIT
           || result.status == HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE)
        {
            result.value.assign(static_cast<const char*>(out.data), out.size);
            table.release(table.user_data, out.release_context);
        }
        else
        {
            EXPECT_EQ(out.data, nullptr);
            EXPECT_EQ(out.release_context, nullptr);
        }
        return result;
    }

    static NamespaceSpec recordSpec(const std::string& name)
    {
        NamespaceSpec spec;
        spec.name = name;
        spec.schemaVersion = SCHEMA;
        spec.replaceable = true;
        return spec;
    }

    Harness _harness;
    std::unique_ptr<UnifiedCache> _cache;
    std::atomic<bool> _shuttingDown{false};
};

TEST_F(TestPluginCacheBridge, TableDescribesVersionOne)
{
    const auto context = makeContext();
    const auto& table = context->callbacks();
    EXPECT_EQ(table.struct_size, sizeof(hipdnnPluginCacheCallbacks_t));
    EXPECT_EQ(table.version, HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION);
    EXPECT_NE(table.user_data, nullptr);
    EXPECT_NE(table.process_scope, nullptr);
    EXPECT_NE(table.get, nullptr);
    EXPECT_NE(table.release, nullptr);
    EXPECT_NE(table.put, nullptr);
}

TEST_F(TestPluginCacheBridge, RecordRoundTrip)
{
    const auto context = makeContext();
    EXPECT_EQ(put(*context, "records", "key", "record value"), HIPDNN_PLUGIN_CACHE_HIT);
    const auto found = get(*context, "records", "key");
    EXPECT_EQ(found.status, HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(found.value, "record value");
}

TEST_F(TestPluginCacheBridge, CodeRoundTrip)
{
    const auto context = makeContext();
    EXPECT_EQ(put(*context, "code", "kernel", "code object"), HIPDNN_PLUGIN_CACHE_HIT);
    const auto found = get(*context, "code", "kernel");
    EXPECT_EQ(found.status, HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(found.value, "code object");
    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/code"), 1U);

    // Another process with the same toolchain and plugin build reads it from L1.
    auto otherProcess = _harness.makeCache();
    const PluginCacheContext reader(
        *otherProcess, "Test.Plugin", "1.0.0", Identity{}.sources(), [] { return false; });
    EXPECT_EQ(get(reader, "code", "kernel").value, "code object");
}

TEST_F(TestPluginCacheBridge, EntriesLiveUnderThePluginNamespace)
{
    const auto context = makeContext("My.Plugin");
    EXPECT_EQ(context->pluginName(), "my_plugin");
    EXPECT_EQ(context->nameSpaceFor("a/b"), "plugins/my_plugin/a/b");

    ASSERT_EQ(put(*context, "a/b", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    const auto direct = _cache->get(recordSpec("plugins/my_plugin/a/b"), std::string_view("key"));
    ASSERT_TRUE(direct.has_value());
    EXPECT_EQ(std::string(direct->bytes->begin(), direct->bytes->end()), "value");
    EXPECT_EQ(_harness.entriesIn("plugins/my_plugin/a/b"), 1U);
}

TEST_F(TestPluginCacheBridge, SanitizesPluginNames)
{
    EXPECT_EQ(sanitizePluginCacheName("Hip-Kernel.Provider 2"), "hip-kernel_provider_2");
    EXPECT_EQ(sanitizePluginCacheName("a/b:c"), "a_b_c");
    EXPECT_EQ(sanitizePluginCacheName(""), "_");
}

TEST_F(TestPluginCacheBridge, NegativeEntriesAreNegativeHits)
{
    const auto context = makeContext();
    EXPECT_EQ(put(*context, "records", "key", "", HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE),
              HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "records", "key").status, HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE);

    EXPECT_EQ(put(*context, "code", "key", "unsupported", HIPDNN_PLUGIN_CACHE_FLAG_NEGATIVE),
              HIPDNN_PLUGIN_CACHE_HIT);
    const auto code = get(*context, "code", "key");
    EXPECT_EQ(code.status, HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE);
    EXPECT_EQ(code.value, "unsupported");
}

TEST_F(TestPluginCacheBridge, AbsentKeysAndOtherSchemasMiss)
{
    const auto context = makeContext();
    EXPECT_EQ(get(*context, "records", "key").status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(get(*context, "code", "key").status, HIPDNN_PLUGIN_CACHE_MISS);

    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "records", "key", SCHEMA + 1).status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(get(*context, "other", "key").status, HIPDNN_PLUGIN_CACHE_MISS);
}

TEST_F(TestPluginCacheBridge, IfAbsentKeepsAnExistingRecordAndAPlainPutReplacesIt)
{
    for(const bool memoryOnly : {false, true})
    {
        SCOPED_TRACE(memoryOnly ? "memory only" : "with L1");
        _harness.config.persistenceDisabled = memoryOnly;
        _harness.l1 = std::make_shared<MemoryCacheStore>();
        _cache = _harness.makeCache();
        const auto context = makeContext();

        ASSERT_EQ(put(*context, "records", "key", "first"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(put(*context, "records", "key", "second", HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT),
                  HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*context, "records", "key").value, "first");

        ASSERT_EQ(put(*context, "records", "key", "third"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*context, "records", "key").value, "third");

        // IF_ABSENT on an absent key stores.
        EXPECT_EQ(put(*context, "records", "new", "value", HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT),
                  HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*context, "records", "new").value, "value");
    }
}

TEST_F(TestPluginCacheBridge, IfAbsentKeepsARecordAnotherProcessWrote)
{
    const auto context = makeContext();
    auto otherProcess = _harness.makeCache();
    const PluginCacheContext other(
        *otherProcess, "Test.Plugin", "1.0.0", Identity{}.sources(), [] { return false; });
    ASSERT_EQ(put(other, "records", "key", "theirs"), HIPDNN_PLUGIN_CACHE_HIT);

    EXPECT_EQ(put(*context, "records", "key", "mine", HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT),
              HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "records", "key").value, "theirs");
}

TEST_F(TestPluginCacheBridge, InvalidArgumentsAreErrors)
{
    const auto context = makeContext();
    for(const char* suffix : {"", "/a", "a/", "A", "a.b", "..", "../a", "a//b", "a b", "a\\b"})
    {
        SCOPED_TRACE(suffix);
        EXPECT_FALSE(isValidPluginCacheSuffix(suffix));
        EXPECT_EQ(put(*context, suffix, "key", "value"), HIPDNN_PLUGIN_CACHE_ERROR);
        EXPECT_EQ(get(*context, suffix, "key").status, HIPDNN_PLUGIN_CACHE_ERROR);
    }
    for(const char* suffix : {"code", "records", "a/b-c_d/0"})
    {
        EXPECT_TRUE(isValidPluginCacheSuffix(suffix)) << suffix;
    }

    const auto& table = context->callbacks();
    hipdnnPluginCacheValue_t out{};
    EXPECT_EQ(table.get(table.user_data, table.process_scope, nullptr, SCHEMA, "k", 1, &out),
              HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(table.get(table.user_data, table.process_scope, "records", SCHEMA, "k", 1, nullptr),
              HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(table.get(table.user_data, table.process_scope, "records", SCHEMA, nullptr, 1, &out),
              HIPDNN_PLUGIN_CACHE_ERROR);
    int otherScope = 0;
    EXPECT_EQ(table.get(table.user_data, &otherScope, "records", SCHEMA, "k", 1, &out),
              HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(
        table.put(table.user_data, table.process_scope, "records", SCHEMA, "k", 1, nullptr, 1, 0),
        HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(
        table.put(table.user_data, table.process_scope, "records", SCHEMA, "k", 1, "v", 1, 0x8U),
        HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(table.put(nullptr, table.process_scope, "records", SCHEMA, "k", 1, "v", 1, 0),
              HIPDNN_PLUGIN_CACHE_ERROR);
}

TEST_F(TestPluginCacheBridge, HitsAreZeroCopyAndReleaseDropsTheReference)
{
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    const auto held
        = _cache->get(recordSpec("plugins/test_plugin/records"), std::string_view("key"));
    ASSERT_TRUE(held.has_value());
    const auto baseline = held->bytes.use_count();

    const auto& table = context->callbacks();
    hipdnnPluginCacheValue_t out{};
    ASSERT_EQ(table.get(table.user_data, table.process_scope, "records", SCHEMA, "key", 3, &out),
              HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(out.data, static_cast<const void*>(held->bytes->data()));
    EXPECT_EQ(out.size, held->bytes->size());
    ASSERT_NE(out.release_context, nullptr);
    EXPECT_EQ(held->bytes.use_count(), baseline + 1);

    table.release(table.user_data, out.release_context);
    EXPECT_EQ(held->bytes.use_count(), baseline);

    // A null context, as the SDK wrapper may pass, is a no-op.
    table.release(table.user_data, nullptr);
}

TEST_F(TestPluginCacheBridge, AValueOutlivesItsDeadContext)
{
    auto context = makeContext();
    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    const auto& table = context->callbacks();
    hipdnnPluginCacheValue_t out{};
    ASSERT_EQ(table.get(table.user_data, table.process_scope, "records", SCHEMA, "key", 3, &out),
              HIPDNN_PLUGIN_CACHE_HIT);
    const auto release = table.release;
    context->markDead();
    _cache.reset();

    EXPECT_EQ(std::string(static_cast<const char*>(out.data), out.size), "value");
    release(nullptr, out.release_context);
}

TEST_F(TestPluginCacheBridge, CodeKeysDependOnFingerprintVersionAndBuildId)
{
    const Identity base;
    const auto writer = makeContext("Test.Plugin", "1.0.0", base);
    ASSERT_EQ(put(*writer, "code", "kernel", "code object"), HIPDNN_PLUGIN_CACHE_HIT);

    EXPECT_EQ(get(*makeContext("Test.Plugin", "1.0.0", base), "code", "kernel").status,
              HIPDNN_PLUGIN_CACHE_HIT);

    Identity otherFingerprint;
    otherFingerprint.fingerprint = digestOf(2);
    EXPECT_EQ(get(*makeContext("Test.Plugin", "1.0.0", otherFingerprint), "code", "kernel").status,
              HIPDNN_PLUGIN_CACHE_MISS);

    EXPECT_EQ(get(*makeContext("Test.Plugin", "1.0.1", base), "code", "kernel").status,
              HIPDNN_PLUGIN_CACHE_MISS);

    Identity otherBuild;
    otherBuild.buildId = std::string("build-id:0100");
    EXPECT_EQ(get(*makeContext("Test.Plugin", "1.0.0", otherBuild), "code", "kernel").status,
              HIPDNN_PLUGIN_CACHE_MISS);

    // Records carry the plugin's key as given, whatever the identity.
    ASSERT_EQ(put(*writer, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*makeContext("Test.Plugin", "2.0.0", otherBuild), "records", "key").status,
              HIPDNN_PLUGIN_CACHE_HIT);
}

TEST_F(TestPluginCacheBridge, OnlyCodeSamplesTheCompilerAndCachesTheLibraryBuildId)
{
    const Identity identity;
    const auto context = makeContext("Test.Plugin", "1.0.0", identity);
    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(identity.fingerprintCalls->load(), 0);
    EXPECT_EQ(identity.buildIdCalls->load(), 0);

    ASSERT_EQ(put(*context, "code", "kernel", "code object"), HIPDNN_PLUGIN_CACHE_HIT);
    ASSERT_EQ(get(*context, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_HIT);
    ASSERT_EQ(get(*context, "code", "other").status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(identity.fingerprintCalls->load(), 3);
    EXPECT_EQ(identity.buildIdCalls->load(), 1);
}

TEST_F(TestPluginCacheBridge, SameContextResamplesSettingsForReadsAndWritesEvenInMemoryOnlyMode)
{
    using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
    ScopedEnvironmentVariableSetter flags("HIPRTC_COMPILE_OPTIONS_APPEND");
    for(const bool memoryOnly : {false, true})
    {
        auto sources = Identity{}.sources();
        sources.compilerFingerprint
            = [this,
               memoryOnly](const CompilerEnvironment& environment) -> std::optional<Sha256Digest> {
            if(memoryOnly)
            {
                return std::nullopt;
            }
            // Exercise the real fingerprint composition without requiring host compiler DSOs.
            return compilerFingerprintOf(*_cache, CompilerInputs{}, environment.entries);
        };
        const PluginCacheContext context(
            *_cache, "Test.Plugin", "1", sources, [] { return false; });
        ASSERT_EQ(put(context, "code", "a", "normal"), HIPDNN_PLUGIN_CACHE_HIT);
        flags.setValue("-ffast-math");
        EXPECT_EQ(get(context, "code", "a").status, HIPDNN_PLUGIN_CACHE_MISS);
        ASSERT_EQ(put(context, "code", "b", "fast"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(context, "code", "b").value, "fast");
        flags.setValue("");
        EXPECT_EQ(get(context, "code", "b").status, HIPDNN_PLUGIN_CACHE_MISS);
        EXPECT_EQ(get(context, "code", "a").value, "normal");
    }
    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/code"), 2U);
}

TEST_F(TestPluginCacheBridge, UnsafeCompilerSettingsBypassEvenL0ButNotRecords)
{
    using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
    ScopedEnvironmentVariableSetter flags("HIPRTC_LINK_OPTIONS_APPEND");
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "code", "kernel", "normal"), HIPDNN_PLUGIN_CACHE_HIT);
    for(const auto* flag : {"-g", "--config=options.cfg", "-include header.h", "@args"})
    {
        flags.setValue(flag);
        EXPECT_EQ(get(*context, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS) << flag;
        EXPECT_EQ(put(*context, "code", "other", "unsafe"), HIPDNN_PLUGIN_CACHE_MISS) << flag;
        EXPECT_EQ(get(*context, "code", "other").status, HIPDNN_PLUGIN_CACHE_MISS) << flag;
        EXPECT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*context, "records", "key").value, "value");
    }
    flags.setValue("");
    EXPECT_EQ(get(*context, "code", "kernel").value, "normal");
    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/code"), 1U);
}

TEST_F(TestPluginCacheBridge, CodeRunsMemoryOnlyWhenItsIdentityIsUnknown)
{
    Identity noFingerprint;
    noFingerprint.fingerprint.reset();
    Identity noBuildId;
    noBuildId.buildId.reset();

    for(const auto& identity : {noFingerprint, noBuildId})
    {
        const auto context = makeContext("Test.Plugin", "1.0.0", identity);
        EXPECT_EQ(put(*context, "code", "kernel", "code object"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*context, "code", "kernel").value, "code object");
        // Isolated per context and never persisted to L1 (§7.1).
        const auto otherContext = makeContext("Test.Plugin", "1.0.0", identity);
        EXPECT_EQ(get(*otherContext, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS);
        EXPECT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    }

    // Placement-new at the exact same address still gets a fresh memory-only instance ID,
    // and markDead() -> markAlive() rotates it as well.
    alignas(PluginCacheContext) std::array<uint8_t, sizeof(PluginCacheContext)> storage{};
    {
        auto* firstAtAddr = new(storage.data()) PluginCacheContext(
            *_cache, "SameAddr.Plugin", "1.0.0", noBuildId.sources(), [] { return false; });
        struct DestroyGuard
        {
            PluginCacheContext* ptr;
            ~DestroyGuard()
            {
                ptr->~PluginCacheContext();
            }
        } const guard{firstAtAddr};
        EXPECT_EQ(put(*firstAtAddr, "code", "kernel", "first code"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*firstAtAddr, "code", "kernel").value, "first code");
    }
    {
        auto* secondAtAddr = new(storage.data()) PluginCacheContext(
            *_cache, "SameAddr.Plugin", "1.0.0", noBuildId.sources(), [] { return false; });
        struct DestroyGuard
        {
            PluginCacheContext* ptr;
            ~DestroyGuard()
            {
                ptr->~PluginCacheContext();
            }
        } const guard{secondAtAddr};
        EXPECT_EQ(get(*secondAtAddr, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS);

        EXPECT_EQ(put(*secondAtAddr, "code", "kernel2", "before unload"), HIPDNN_PLUGIN_CACHE_HIT);
        EXPECT_EQ(get(*secondAtAddr, "code", "kernel2").value, "before unload");
        secondAtAddr->markDead();
        secondAtAddr->markAlive();
        EXPECT_EQ(get(*secondAtAddr, "code", "kernel2").status, HIPDNN_PLUGIN_CACHE_MISS);
    }

    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/code"), 0U);
    EXPECT_EQ(_harness.entriesIn("plugins/sameaddr_plugin/code"), 0U);
    EXPECT_EQ(_cache->counters("plugins/test_plugin/code").writes, 0U);
}

TEST_F(TestPluginCacheBridge, VerificationModeRecomputesAndCountsMismatches)
{
    _harness.config.verify = true;
    _cache = _harness.makeCache();
    const auto context = makeContext();

    EXPECT_EQ(get(*context, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS);
    ASSERT_EQ(put(*context, "code", "kernel", "compiled v1"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(_cache->counters("plugins/test_plugin/code").verifyMismatches, 0U);

    // In verification mode get() misses so the plugin recompiles, and put() compares bytes.
    EXPECT_EQ(get(*context, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS);
    ASSERT_EQ(put(*context, "code", "kernel", "compiled v1"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(_cache->counters("plugins/test_plugin/code").verifyMismatches, 0U);

    EXPECT_EQ(get(*context, "code", "kernel").status, HIPDNN_PLUGIN_CACHE_MISS);
    ASSERT_EQ(put(*context, "code", "kernel", "compiled differently"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(_cache->counters("plugins/test_plugin/code").verifyMismatches, 1U);
}

TEST_F(TestPluginCacheBridge, IfAbsentPreservesReplaceableFlagInStoredFrame)
{
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "winners", "k", "first", HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT),
              HIPDNN_PLUGIN_CACHE_HIT);
    std::vector<Sha256Digest> digests;
    ASSERT_EQ(_harness.l1->enumerate("plugins/test_plugin/winners", digests), StoreStatus::OK);
    ASSERT_EQ(digests.size(), 1U);
    std::vector<uint8_t> framed;
    ASSERT_EQ(_harness.l1->get({"plugins/test_plugin/winners", digests.front(), false}, framed),
              StoreStatus::OK);
    const auto entry = hipdnn_data_sdk::utilities::cache::readFramedCacheEntry(
        framed, "plugins/test_plugin/winners", SCHEMA, std::string_view("k"));
    ASSERT_EQ(entry.check, hipdnn_data_sdk::utilities::cache::FrameCheck::OK);
    EXPECT_NE(entry.flags & hipdnn_data_sdk::utilities::cache::CACHE_ENTRY_REPLACEABLE, 0U);
}

TEST_F(TestPluginCacheBridge, ReplaceFlagOverwritesCodeEntryAndRejectsConflictingFlags)
{
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "code", "kernel", "damaged_elf", HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT),
              HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "code", "kernel").value, "damaged_elf");

    // Conflicting IF_ABSENT | REPLACE flags are rejected without modifying the entry.
    EXPECT_EQ(put(*context,
                  "code",
                  "kernel",
                  "ignored",
                  HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT | HIPDNN_PLUGIN_CACHE_FLAG_REPLACE),
              HIPDNN_PLUGIN_CACHE_ERROR);
    EXPECT_EQ(get(*context, "code", "kernel").value, "damaged_elf");

    // Explicit REPLACE repairs both L0 and L1 so this and later processes see the healed bytes.
    ASSERT_EQ(put(*context, "code", "kernel", "repaired_elf", HIPDNN_PLUGIN_CACHE_FLAG_REPLACE),
              HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "code", "kernel").value, "repaired_elf");

    auto nextProcessCache = _harness.makeCache();
    const PluginCacheContext nextProcess(
        *nextProcessCache, "Test.Plugin", "1.0.0", Identity{}.sources(), [] { return false; });
    EXPECT_EQ(get(nextProcess, "code", "kernel").value, "repaired_elf");
}

TEST_F(TestPluginCacheBridge, ADeadContextMissesAndDropsWrites)
{
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);

    context->markDead();
    EXPECT_FALSE(context->alive());
    EXPECT_EQ(get(*context, "records", "key").status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(put(*context, "records", "dropped", "value"), HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(put(*context, "code", "dropped", "value"), HIPDNN_PLUGIN_CACHE_MISS);

    const auto live = makeContext();
    EXPECT_EQ(get(*live, "records", "key").status, HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*live, "records", "dropped").status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(get(*live, "code", "dropped").status, HIPDNN_PLUGIN_CACHE_MISS);
}

TEST_F(TestPluginCacheBridge, ShutdownMissesAndDropsWrites)
{
    const auto context = makeContext();
    ASSERT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);

    _shuttingDown = true;
    EXPECT_EQ(get(*context, "records", "key").status, HIPDNN_PLUGIN_CACHE_MISS);
    EXPECT_EQ(put(*context, "records", "dropped", "value"), HIPDNN_PLUGIN_CACHE_MISS);

    _shuttingDown = false;
    EXPECT_EQ(get(*context, "records", "dropped").status, HIPDNN_PLUGIN_CACHE_MISS);
}

TEST_F(TestPluginCacheBridge, CodeStaysInMemoryUnderSecureExecution)
{
    _harness.placement.codeAllowed = false;
    _cache = _harness.makeCache();
    const auto context = makeContext();

    EXPECT_EQ(put(*context, "code", "kernel", "code object"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(get(*context, "code", "kernel").value, "code object");
    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/code"), 0U);

    // Records still persist: they are checked on read (§9.3).
    EXPECT_EQ(put(*context, "records", "key", "value"), HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(_harness.entriesIn("plugins/test_plugin/records"), 1U);
}

TEST(TestPluginCacheBridgeRegistry, AReloadOfTheSamePluginRevivesItsContext)
{
    // Plugins are loaded and unloaded repeatedly under eager unloading; contexts are never
    // freed, so a reload must reuse one instead of leaving a new one behind each time.
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter noPersistence(
        "HIPDNN_DISABLE_CACHE", "1");
    const auto never = [] { return false; };

    auto first = PluginCacheContext::create("registry_test_plugin", "1.0", "/a/lib.so", never);
    const auto* firstAddr = first.get();
    const auto staleTable = first->callbacks();
    ASSERT_EQ(staleTable.put(
                  staleTable.user_data, staleTable.process_scope, "records", 1U, "k", 1, "v", 1, 0),
              HIPDNN_PLUGIN_CACHE_HIT);
    ASSERT_EQ(staleTable.put(
                  staleTable.user_data, staleTable.process_scope, "code", 1U, "ck", 2, "cv", 2, 0),
              HIPDNN_PLUGIN_CACHE_HIT);

    first->markDead();
    first.reset();

    hipdnnPluginCacheValue_t deadOut{};
    EXPECT_EQ(staleTable.get(
                  staleTable.user_data, staleTable.process_scope, "records", 1U, "k", 1, &deadOut),
              HIPDNN_PLUGIN_CACHE_MISS);

    const auto again
        = PluginCacheContext::create("registry_test_plugin", "1.0", "/a/lib.so", never);
    EXPECT_EQ(again.get(), firstAddr);
    EXPECT_TRUE(again->alive());

    const auto& liveTable = again->callbacks();
    hipdnnPluginCacheValue_t liveOut{};
    ASSERT_EQ(liveTable.get(
                  liveTable.user_data, liveTable.process_scope, "records", 1U, "k", 1, &liveOut),
              HIPDNN_PLUGIN_CACHE_HIT);
    liveTable.release(liveTable.user_data, liveOut.release_context);

    // For an unreadable library ("/a/lib.so"), code ran memory-only before unload; markAlive()
    // rotated _instanceId so pre-unload code entries miss after reload.
    hipdnnPluginCacheValue_t codeOut{};
    EXPECT_EQ(
        liveTable.get(liveTable.user_data, liveTable.process_scope, "code", 1U, "ck", 2, &codeOut),
        HIPDNN_PLUGIN_CACHE_MISS);

    // Same isolation holds for "nolibrary" ("").
    auto noLib = PluginCacheContext::create("registry_nolib_plugin", "1.0", "", never);
    const auto* noLibAddr = noLib.get();
    const auto& noLibTable = noLib->callbacks();
    ASSERT_EQ(noLibTable.put(
                  noLibTable.user_data, noLibTable.process_scope, "code", 1U, "ck", 2, "cv", 2, 0),
              HIPDNN_PLUGIN_CACHE_HIT);
    noLib->markDead();
    noLib.reset();

    const auto noLibAgain = PluginCacheContext::create("registry_nolib_plugin", "1.0", "", never);
    EXPECT_EQ(noLibAgain.get(), noLibAddr);
    hipdnnPluginCacheValue_t noLibCodeOut{};
    EXPECT_EQ(noLibAgain->callbacks().get(noLibAgain->callbacks().user_data,
                                          noLibAgain->callbacks().process_scope,
                                          "code",
                                          1U,
                                          "ck",
                                          2,
                                          &noLibCodeOut),
              HIPDNN_PLUGIN_CACHE_MISS);

    // Another build of the plugin is another identity, so it gets its own context.
    const auto otherVersion
        = PluginCacheContext::create("registry_test_plugin", "2.0", "/a/lib.so", never);
    const auto otherLibrary
        = PluginCacheContext::create("registry_test_plugin", "1.0", "/b/lib.so", never);
    EXPECT_NE(otherVersion.get(), firstAddr);
    EXPECT_NE(otherLibrary.get(), firstAddr);
}

TEST(TestPluginCacheBridgeRegistry,
     OverlappingAndRetainedContextsDoNotClobberOrResurrectAndRetryIdentity)
{
    const auto never = [] { return false; };
    const auto ctxA = PluginCacheContext::create("overlap_plugin", "1.0", "/overlap/lib.so", never);
    const auto ctxB = PluginCacheContext::create("overlap_plugin", "1.0", "/overlap/lib.so", never);
    EXPECT_NE(ctxA.get(), ctxB.get());

    // Marking Manager #1's context dead must not clobber Manager #2's live context.
    ctxA->markDead();
    EXPECT_FALSE(ctxA->alive());
    EXPECT_TRUE(ctxB->alive());

    // While ctxA is still retained, a subsequent reload must not resurrect ctxA.
    const auto ctxC = PluginCacheContext::create("overlap_plugin", "1.0", "/overlap/lib.so", never);
    EXPECT_FALSE(ctxA->alive());
    EXPECT_TRUE(ctxC->alive());

    // Delayed compiler fingerprint availability upgrades a context from memory-only to L1.
    Harness harness;
    const auto cache = harness.makeCache();
    bool fingerprintReady = false;
    PluginCodeIdentitySources delayedIdentity;
    delayedIdentity.compilerFingerprint
        = [&fingerprintReady](const CompilerEnvironment&) -> std::optional<Sha256Digest> {
        if(!fingerprintReady)
        {
            return std::nullopt;
        }
        return digestOf(0x42);
    };
    delayedIdentity.libraryBuildId
        = []() -> std::optional<std::string> { return "build-id:delay"; };
    const auto delayed = std::make_unique<PluginCacheContext>(
        *cache, "delayed_plugin", "1.0", delayedIdentity, never);
    const auto& delayedTable = delayed->callbacks();

    EXPECT_EQ(
        delayedTable.put(
            delayedTable.user_data, delayedTable.process_scope, "code", 1U, "k1", 2, "v1", 2, 0),
        HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(harness.entriesIn("plugins/delayed_plugin/code"), 0U);

    fingerprintReady = true;
    EXPECT_EQ(
        delayedTable.put(
            delayedTable.user_data, delayedTable.process_scope, "code", 1U, "k2", 2, "v2", 2, 0),
        HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(harness.entriesIn("plugins/delayed_plugin/code"), 1U);
}

TEST(TestPluginCacheBridgeRegistry, RewrittenLibraryAtSamePathAndVersionGetsFreshContext)
{
    const auto tempFile
        = std::filesystem::temp_directory_path()
          / ("hipdnn_bridge_rebuilt_"
             + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + ".so");
    struct Cleanup
    {
        std::filesystem::path path;
        ~Cleanup()
        {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } const cleanup{tempFile};

    {
        std::ofstream out(tempFile, std::ios::binary | std::ios::trunc);
        out << "plugin_build_v1";
    }
    const auto never = [] { return false; };
    auto first = PluginCacheContext::create("rebuilt_plugin", "1.0.0", tempFile, never);
    const auto* firstAddr = first.get();
    first->markDead();
    first.reset();

    // Unchanged file on disk revives the same context once unreferenced.
    auto sameBuild = PluginCacheContext::create("rebuilt_plugin", "1.0.0", tempFile, never);
    EXPECT_EQ(sameBuild.get(), firstAddr);
    sameBuild->markDead();
    sameBuild.reset();

    // Rewriting the binary at the same path changes its FileStamp (size), producing a new context.
    {
        std::ofstream out(tempFile, std::ios::binary | std::ios::trunc);
        out << "plugin_build_v2_with_different_size";
    }
    const auto rebuilt = PluginCacheContext::create("rebuilt_plugin", "1.0.0", tempFile, never);
    EXPECT_NE(rebuilt.get(), firstAddr);
}

TEST(TestPluginCacheBridgeRegistry, ConcurrentCallbacksAndSlotRevivalNeverErrorOrRace)
{
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter noPersistence(
        "HIPDNN_DISABLE_CACHE", "1");
    const auto never = [] { return false; };
    auto initial
        = PluginCacheContext::create("concurrent_revive_plugin", "1.0", "/race/lib.so", never);
    const auto* slotAddr = initial.get();
    const auto table = initial->callbacks();
    initial->markDead();
    initial.reset();

    std::atomic<bool> stop{false};
    std::thread caller([&] {
        while(!stop.load(std::memory_order_acquire))
        {
            const auto putRecord = table.put(
                table.user_data, table.process_scope, "records", 1U, "rk", 2, "rv", 2, 0);
            EXPECT_TRUE(putRecord == HIPDNN_PLUGIN_CACHE_HIT
                        || putRecord == HIPDNN_PLUGIN_CACHE_MISS);

            hipdnnPluginCacheValue_t out{};
            const auto getRecord
                = table.get(table.user_data, table.process_scope, "records", 1U, "rk", 2, &out);
            EXPECT_TRUE(getRecord == HIPDNN_PLUGIN_CACHE_HIT
                        || getRecord == HIPDNN_PLUGIN_CACHE_MISS);
            if(getRecord == HIPDNN_PLUGIN_CACHE_HIT)
            {
                table.release(table.user_data, out.release_context);
            }

            const auto putCode
                = table.put(table.user_data, table.process_scope, "code", 1U, "ck", 2, "cv", 2, 0);
            EXPECT_TRUE(putCode == HIPDNN_PLUGIN_CACHE_HIT || putCode == HIPDNN_PLUGIN_CACHE_MISS);

            hipdnnPluginCacheValue_t codeOut{};
            const auto getCode
                = table.get(table.user_data, table.process_scope, "code", 1U, "ck", 2, &codeOut);
            EXPECT_TRUE(getCode == HIPDNN_PLUGIN_CACHE_HIT || getCode == HIPDNN_PLUGIN_CACHE_MISS);
            if(getCode == HIPDNN_PLUGIN_CACHE_HIT)
            {
                table.release(table.user_data, codeOut.release_context);
            }
        }
    });

    std::thread lifecycle([&] {
        for(int i = 0; i < 500; ++i)
        {
            auto slot = PluginCacheContext::create(
                "concurrent_revive_plugin", "1.0", "/race/lib.so", never);
            EXPECT_EQ(slot.get(), slotAddr);
            slot->markDead();
            slot.reset();
        }
        stop.store(true, std::memory_order_release);
    });

    lifecycle.join();
    caller.join();
}

TEST(TestPluginCacheBridgeRegistry, ReplacedPluginFileBetweenCreateAndFirstCodeUseStaysMemoryOnly)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("bridge_replaced_plugin");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter cacheDir(
        "HIPDNN_CACHE_DIR", (scratch.path() / "l1").string());
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter enableCache(
        "HIPDNN_DISABLE_CACHE", "");
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter clearStoreUrl(
        "HIPDNN_CACHE_STORE_URL", "");

    const auto pluginFile = scratch.path() / "mutable_plugin.so";
    {
        std::ofstream out(pluginFile, std::ios::binary | std::ios::trunc);
        out << "loaded_plugin_v1";
    }

    const auto never = [] { return false; };
    const auto created
        = PluginCacheContext::create("replaced_after_load_plugin", "1.0.0", pluginFile, never);

    // Replace the file on disk before the plugin's first "code" put/get.
    {
        std::ofstream out(pluginFile, std::ios::binary | std::ios::trunc);
        out << "replaced_plugin_v2_with_different_size";
    }

    const auto& table = created->callbacks();
    EXPECT_EQ(table.put(table.user_data, table.process_scope, "code", 1U, "kern", 4, "hsaco", 5, 0),
              HIPDNN_PLUGIN_CACHE_HIT);
    hipdnnPluginCacheValue_t out{};
    ASSERT_EQ(table.get(table.user_data, table.process_scope, "code", 1U, "kern", 4, &out),
              HIPDNN_PLUGIN_CACHE_HIT);
    table.release(table.user_data, out.release_context);

    FileStoreOptions storeOpts;
    storeOpts.root = scratch.path() / "l1";
    FileCacheStore l1Inspect(storeOpts);
    std::vector<Sha256Digest> digests;
    (void)l1Inspect.enumerate("plugins/replaced_after_load_plugin/code", digests);
    EXPECT_EQ(digests.size(), 0U);
    EXPECT_EQ(UnifiedCache::instance().counters("plugins/replaced_after_load_plugin/code").writes,
              0U);
    created->markDead();

    // Also verify against the deterministic in-memory L1 harness independent of host comgr.
    Harness harness;
    const auto cache = harness.makeCache();
    const auto harnessFile = scratch.path() / "harness_plugin.so";
    {
        std::ofstream fileOut(harnessFile, std::ios::binary | std::ios::trunc);
        fileOut << "harness_plugin_v1";
    }
    const auto loadStamp = stampOf(harnessFile);
    ASSERT_TRUE(loadStamp.has_value());
    PluginCodeIdentitySources stampedSources;
    stampedSources.compilerFingerprint = [](const CompilerEnvironment&) { return digestOf(7); };
    stampedSources.libraryBuildId = [cachePtr = cache.get(), harnessFile, loadStamp] {
        return libraryRevisionFallback(*cachePtr, harnessFile, *loadStamp);
    };
    const PluginCacheContext stampedCtx(
        *cache, "stamped_harness_plugin", "1.0.0", stampedSources, never);
    {
        std::ofstream fileOut(harnessFile, std::ios::binary | std::ios::trunc);
        fileOut << "harness_plugin_v2_replaced_bytes";
    }
    const auto& hTable = stampedCtx.callbacks();
    EXPECT_EQ(
        hTable.put(hTable.user_data, hTable.process_scope, "code", 1U, "kern", 4, "hsaco", 5, 0),
        HIPDNN_PLUGIN_CACHE_HIT);
    EXPECT_EQ(harness.entriesIn("plugins/stamped_harness_plugin/code"), 0U);
}

} // namespace
} // namespace hipdnn_backend::cache
