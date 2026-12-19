// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "compilation/CodeObjectCache.hpp"
#include "compilation/Program.hpp"
#include "kernel_includes.hpp"

#include <hipdnn_plugin_sdk/PluginCache.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hip_kernel_provider::compilation
{
namespace
{

namespace pc = hipdnn_plugin_sdk::plugin_cache;

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------------------------------------
// Key

ProgramSources sampleSources()
{
    return ProgramSources{"kernel source", {{"a.hpp", "header a"}, {"b.hpp", "header b"}}};
}

const std::vector<std::string>& sampleOptions()
{
    static const std::vector<std::string> s_options
        = {"-std=c++17", "--offload-arch=gfx942:sramecc+:xnack-", "-DA=1", "-DB=2"};
    return s_options;
}

Bytes sampleKey()
{
    return codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", sampleSources());
}

TEST(TestCodeObjectKey, StableForTheSameInputs)
{
    EXPECT_EQ(sampleKey(), sampleKey());
}

TEST(TestCodeObjectKey, StartsWithTheSchemaTag)
{
    const auto key = sampleKey();
    ASSERT_GT(key.size(), 8 + K_CODE_OBJECT_KEY_TAG.size());
    EXPECT_EQ(key[0], K_CODE_OBJECT_KEY_TAG.size());
    EXPECT_EQ(std::string(key.begin() + 8, key.begin() + 8 + K_CODE_OBJECT_KEY_TAG.size()),
              K_CODE_OBJECT_KEY_TAG);
}

TEST(TestCodeObjectKey, ChangesWithTheTarget)
{
    EXPECT_NE(
        codeObjectKey("gfx942:sramecc+:xnack+", sampleOptions(), "program.cpp", sampleSources()),
        sampleKey());
}

TEST(TestCodeObjectKey, ChangesWithAnyOption)
{
    for(size_t i = 0; i < sampleOptions().size(); ++i)
    {
        auto options = sampleOptions();
        options[i] += 'x';
        EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", options, "program.cpp", sampleSources()),
                  sampleKey())
            << "option " << i;
    }

    auto added = sampleOptions();
    added.emplace_back("-DC=3");
    EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", added, "program.cpp", sampleSources()),
              sampleKey());
}

TEST(TestCodeObjectKey, ChangesWithTheOptionOrder)
{
    auto swapped = sampleOptions();
    std::swap(swapped[2], swapped[3]);
    EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", swapped, "program.cpp", sampleSources()),
              sampleKey());
}

TEST(TestCodeObjectKey, ChangesWithTheProgramName)
{
    EXPECT_NE(
        codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "other.cpp", sampleSources()),
        sampleKey());
}

TEST(TestCodeObjectKey, ChangesWithTheSource)
{
    auto sources = sampleSources();
    sources.source = "kernel source ";
    EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", sources),
              sampleKey());
}

TEST(TestCodeObjectKey, ChangesWithAnyHeader)
{
    for(size_t i = 0; i < sampleSources().headers.size(); ++i)
    {
        auto changedText = sampleSources();
        changedText.headers[i].text = "changed";
        EXPECT_NE(
            codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", changedText),
            sampleKey())
            << "header " << i;

        auto renamed = sampleSources();
        renamed.headers[i].name = "renamed.hpp";
        EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", renamed),
                  sampleKey())
            << "header " << i;
    }

    auto added = sampleSources();
    added.headers.push_back({"c.hpp", ""});
    EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", added),
              sampleKey());

    auto removed = sampleSources();
    removed.headers.pop_back();
    EXPECT_NE(codeObjectKey("gfx942:sramecc+:xnack-", sampleOptions(), "program.cpp", removed),
              sampleKey());
}

TEST(TestOffloadTarget, IsTheValueOfTheOffloadArchOption)
{
    EXPECT_EQ(offloadTarget(sampleOptions()).value_or(""), "gfx942:sramecc+:xnack-");
    EXPECT_FALSE(offloadTarget({"-O3", "-DFLOAT=float"}).has_value());
    EXPECT_FALSE(offloadTarget({"--offload-arch"}).has_value());
}

TEST(TestEmbedsPerCompilePath, DetectsDebugAndSaveTempsOptionsOrEnvironment)
{
    using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
    const ScopedEnvironmentVariableSetter clearHiprtc("HIPRTC_COMPILE_OPTIONS_APPEND", "");
    const ScopedEnvironmentVariableSetter clearComgr("AMD_COMGR_DRIVER_OPTIONS_APPEND", "");
    const ScopedEnvironmentVariableSetter clearTemps("AMD_COMGR_SAVE_LLVM_TEMPS", "");

    EXPECT_FALSE(embedsPerCompilePath(sampleOptions()));
    EXPECT_FALSE(embedsPerCompilePath({"-g0", "--offload-arch=gfx942"}));
    EXPECT_FALSE(embedsPerCompilePath({"-fno-gpu-rdc", "--offload-arch=gfx942"}));
    EXPECT_FALSE(embedsPerCompilePath({"-fno-debug-info-for-profiling", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-g", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-gmlt", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"--gpu-debug", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-ggdb", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-gline-tables-only", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-fdebug-info-for-profiling", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"--gpu-rdc", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-fgpu-rdc", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"-save-temps=obj", "--offload-arch=gfx942"}));
    EXPECT_TRUE(embedsPerCompilePath({"--save-temps", "--offload-arch=gfx942"}));
    {
        const ScopedEnvironmentVariableSetter hiprtcDebug("HIPRTC_COMPILE_OPTIONS_APPEND",
                                                          "-O2 -g");
        EXPECT_TRUE(embedsPerCompilePath(sampleOptions()));
    }
    {
        const ScopedEnvironmentVariableSetter comgrDriver("AMD_COMGR_DRIVER_OPTIONS_APPEND",
                                                          "--save-temps");
        EXPECT_TRUE(embedsPerCompilePath(sampleOptions()));
    }
    {
        const ScopedEnvironmentVariableSetter comgrTemps("AMD_COMGR_SAVE_LLVM_TEMPS", "1");
        EXPECT_TRUE(embedsPerCompilePath(sampleOptions()));
    }
}

// The key covers exactly the headers the compile hands hiprtc, so a new embedded header is
// covered without listing it anywhere.
TEST(TestLoadProgramSources, HoldsEveryEmbeddedHeader)
{
    const auto sources = loadProgramSources("vector_add.cpp");
    EXPECT_FALSE(sources.source.empty());

    std::vector<std::string_view> includeTexts;
    std::vector<const char*> includeNames;
    hip_plugin::getKernelIncList(includeTexts, includeNames);
    ASSERT_EQ(sources.headers.size(), includeNames.size());
    for(size_t i = 0; i < includeNames.size(); ++i)
    {
        EXPECT_STREQ(sources.headers[i].name, includeNames[i]);
        EXPECT_EQ(sources.headers[i].text, includeTexts[i]);
    }
}

TEST(TestLoadProgramSources, ThrowsForAnUnknownProgram)
{
    EXPECT_THROW(loadProgramSources("no_such_program.cpp"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// ---------------------------------------------------------------------------------------------
// Cache flow, with a fake backend table and injected compile and load steps: no GPU.

/// An in-memory backend behind a callback table.
class FakeBackend
{
public:
    struct Put
    {
        std::string suffix;
        uint32_t schema;
        Bytes key;
        Bytes value;
        uint32_t flags;
    };

    FakeBackend()
    {
        _table.struct_size = sizeof(hipdnnPluginCacheCallbacks_t);
        _table.version = HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION;
        _table.user_data = this;
        _table.process_scope = this;
        _table.get = &FakeBackend::get;
        _table.release = &FakeBackend::release;
        _table.put = &FakeBackend::put;
    }

    void install() const
    {
        ASSERT_EQ(pc::detail::setCacheCallbacks(&_table), HIPDNN_PLUGIN_STATUS_SUCCESS);
    }

    void store(const Bytes& key, Bytes value, bool negative = false)
    {
        _entries[key] = Entry{std::move(value), negative};
    }

    std::vector<Put> puts;
    int gets = 0;
    int releases = 0;

private:
    struct Entry
    {
        Bytes value;
        bool negative;
    };

    static hipdnnPluginCacheStatus_t get(void* userData,
                                         void* /*scope*/,
                                         const char* suffix,
                                         uint32_t schema,
                                         const void* key,
                                         size_t keySize,
                                         hipdnnPluginCacheValue_t* out)
    {
        auto& self = *static_cast<FakeBackend*>(userData);
        ++self.gets;
        if(std::string(suffix) != K_CODE_OBJECT_SUFFIX || schema != K_CODE_OBJECT_SCHEMA)
        {
            return HIPDNN_PLUGIN_CACHE_MISS;
        }
        const auto* first = static_cast<const uint8_t*>(key);
        const auto it = self._entries.find(Bytes(first, first + keySize));
        if(it == self._entries.end())
        {
            return HIPDNN_PLUGIN_CACHE_MISS;
        }
        out->data = it->second.value.data();
        out->size = it->second.value.size();
        out->release_context = &self;
        return it->second.negative ? HIPDNN_PLUGIN_CACHE_HIT_NEGATIVE : HIPDNN_PLUGIN_CACHE_HIT;
    }

    static void release(void* userData, void* /*releaseContext*/)
    {
        ++static_cast<FakeBackend*>(userData)->releases;
    }

    static hipdnnPluginCacheStatus_t put(void* userData,
                                         void* /*scope*/,
                                         const char* suffix,
                                         uint32_t schema,
                                         const void* key,
                                         size_t keySize,
                                         const void* value,
                                         size_t valueSize,
                                         uint32_t flags)
    {
        auto& self = *static_cast<FakeBackend*>(userData);
        const auto* keyFirst = static_cast<const uint8_t*>(key);
        const auto* valueFirst = static_cast<const uint8_t*>(value);
        const Bytes keyBytes(keyFirst, keyFirst + keySize);
        Bytes valueBytes(valueFirst, valueFirst + valueSize);
        self.puts.push_back({suffix, schema, keyBytes, valueBytes, flags});
        if((flags & HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT) == 0U
           || self._entries.find(keyBytes) == self._entries.end())
        {
            self._entries[keyBytes] = Entry{std::move(valueBytes), false};
        }
        return HIPDNN_PLUGIN_CACHE_HIT;
    }

    hipdnnPluginCacheCallbacks_t _table{};
    std::map<Bytes, Entry> _entries;
};

/// Stands in for Program: holds the code object it was "loaded" from.
struct FakeProgram
{
    std::vector<char> code;

    const std::vector<char>& binary() const noexcept
    {
        return code;
    }
};

struct Counts
{
    uint64_t hits;
    uint64_t misses;
    uint64_t compiles;
    uint64_t loadFailures;
};

Counts counts()
{
    const auto& counters = codeObjectCacheCounters();
    return {counters.hits.load(),
            counters.misses.load(),
            counters.compiles.load(),
            counters.loadFailures.load()};
}

const Bytes K_KEY = {1, 2, 3, 4};
const std::vector<char> K_COMPILED = {'c', 'o', 'm', 'p'};
const std::vector<char> K_CACHED = {'c', 'a', 'c', 'h', 'e', 'd'};

Bytes asBytes(const std::vector<char>& chars)
{
    return {chars.begin(), chars.end()};
}

class TestCodeObjectCache : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _before = counts();
    }

    void TearDown() override
    {
        pc::detail::clearCacheCallbacksForTesting();
    }

    /// Runs the cache flow for K_KEY, recording every compile and load.
    std::shared_ptr<FakeProgram> run(std::optional<Bytes> key = K_KEY)
    {
        return loadThroughCodeObjectCache<FakeProgram>(
            "program.cpp",
            [&] {
                ++keyCalls;
                return key;
            },
            [&] {
                ++compileCalls;
                if(compileFails)
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "compile failed");
                }
                return K_COMPILED;
            },
            [&](std::vector<char> code) {
                loaded.push_back(code);
                if(code == rejectedCode)
                {
                    throw hipdnn_plugin_sdk::HipdnnPluginException(
                        HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR, "module load failed");
                }
                if(deviceBindFails)
                {
                    throw DeviceBindException(HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                                              "cannot make device current");
                }
                return std::make_shared<FakeProgram>(FakeProgram{std::move(code)});
            });
    }

    Counts delta() const
    {
        const auto now = counts();
        return {now.hits - _before.hits,
                now.misses - _before.misses,
                now.compiles - _before.compiles,
                now.loadFailures - _before.loadFailures};
    }

public:
    FakeBackend backend;
    int keyCalls = 0;
    int compileCalls = 0;
    bool compileFails = false;
    bool deviceBindFails = false;
    std::vector<char> rejectedCode;
    std::vector<std::vector<char>> loaded;

private:
    Counts _before{};
};

TEST_F(TestCodeObjectCache, WithoutATableCompilesAsBefore)
{
    const auto program = run();

    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(keyCalls, 0);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(backend.gets, 0);
    EXPECT_TRUE(backend.puts.empty());
    const auto d = delta();
    EXPECT_EQ(d.hits + d.misses + d.compiles + d.loadFailures, 0U);
}

TEST_F(TestCodeObjectCache, WithoutAKeyCompilesWithoutTheCache)
{
    backend.install();

    const auto program = run(std::nullopt);

    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(keyCalls, 1);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(backend.gets, 0);
    EXPECT_TRUE(backend.puts.empty());
    EXPECT_EQ(delta().misses, 0U);
}

TEST_F(TestCodeObjectCache, MissCompilesAndPutsTheCodeObjectIfAbsent)
{
    backend.install();

    const auto program = run();

    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(compileCalls, 1);
    ASSERT_EQ(backend.puts.size(), 1U);
    const auto& put = backend.puts.front();
    EXPECT_EQ(put.suffix, "code");
    EXPECT_EQ(put.schema, K_CODE_OBJECT_SCHEMA);
    EXPECT_EQ(put.key, K_KEY);
    EXPECT_EQ(put.value, asBytes(K_COMPILED));
    EXPECT_EQ(put.flags, HIPDNN_PLUGIN_CACHE_FLAG_IF_ABSENT);
    const auto d = delta();
    EXPECT_EQ(d.misses, 1U);
    EXPECT_EQ(d.compiles, 1U);
    EXPECT_EQ(d.hits, 0U);
}

TEST_F(TestCodeObjectCache, HitLoadsTheCachedCodeObjectWithoutCompiling)
{
    backend.install();
    backend.store(K_KEY, asBytes(K_CACHED));

    const auto program = run();

    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->code, K_CACHED);
    EXPECT_EQ(compileCalls, 0);
    EXPECT_EQ(loaded, std::vector<std::vector<char>>{K_CACHED});
    EXPECT_TRUE(backend.puts.empty());
    EXPECT_EQ(backend.releases, 1);
    const auto d = delta();
    EXPECT_EQ(d.hits, 1U);
    EXPECT_EQ(d.misses, 0U);
    EXPECT_EQ(d.compiles, 0U);
}

TEST_F(TestCodeObjectCache, SecondLoadHitsWhatTheFirstPut)
{
    backend.install();

    run();
    const auto program = run();

    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(backend.puts.size(), 1U);
    const auto d = delta();
    EXPECT_EQ(d.misses, 1U);
    EXPECT_EQ(d.hits, 1U);
}

TEST_F(TestCodeObjectCache, NegativeEntryCompiles)
{
    backend.install();
    backend.store(K_KEY, {}, /*negative=*/true);

    const auto program = run();

    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(backend.releases, 1);
    EXPECT_EQ(backend.puts.size(), 1U);
    EXPECT_EQ(delta().misses, 1U);
}

TEST_F(TestCodeObjectCache, CachedCodeObjectThatFailsToLoadFallsBackToCompiling)
{
    backend.install();
    backend.store(K_KEY, asBytes(K_CACHED));
    rejectedCode = K_CACHED;

    const auto program = run();

    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->code, K_COMPILED);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(loaded, (std::vector<std::vector<char>>{K_CACHED, K_COMPILED}));
    ASSERT_EQ(backend.puts.size(), 1U);
    EXPECT_EQ(backend.puts.front().flags, HIPDNN_PLUGIN_CACHE_FLAG_REPLACE);
    const auto d = delta();
    EXPECT_EQ(d.hits, 1U);
    EXPECT_EQ(d.loadFailures, 1U);
    EXPECT_EQ(d.compiles, 1U);

    // Subsequent loads hit the repaired code object without failing or recompiling again.
    const auto second = run();
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->code, K_COMPILED);
    EXPECT_EQ(compileCalls, 1);
    EXPECT_EQ(delta().hits, 2U);
    EXPECT_EQ(delta().loadFailures, 1U);
}

TEST_F(TestCodeObjectCache, DeviceBindFailurePropagatesWithoutRecompilingOrBlamingCache)
{
    backend.install();
    backend.store(K_KEY, asBytes(K_CACHED));
    deviceBindFails = true;

    EXPECT_THROW(run(), hipdnn_plugin_sdk::HipdnnPluginException);

    EXPECT_EQ(compileCalls, 0);
    EXPECT_TRUE(backend.puts.empty());
    const auto d = delta();
    EXPECT_EQ(d.hits, 1U);
    EXPECT_EQ(d.loadFailures, 0U);
    EXPECT_EQ(d.compiles, 0U);
}

TEST_F(TestCodeObjectCache, CompileFailureIsNotPut)
{
    backend.install();
    compileFails = true;

    EXPECT_THROW(run(), hipdnn_plugin_sdk::HipdnnPluginException);

    EXPECT_EQ(compileCalls, 1);
    EXPECT_TRUE(loaded.empty());
    EXPECT_TRUE(backend.puts.empty());
}

TEST_F(TestCodeObjectCache, LoadFailureAfterCompileIsNotPut)
{
    backend.install();
    rejectedCode = K_COMPILED;

    EXPECT_THROW(run(), hipdnn_plugin_sdk::HipdnnPluginException);

    EXPECT_TRUE(backend.puts.empty());
}

TEST_F(TestCodeObjectCache, UnknownProgramThrowsAndStoresNothing)
{
    backend.install();

    EXPECT_THROW(loadProgram("no_such_program.cpp", {"--offload-arch=gfx942"}),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    EXPECT_EQ(backend.gets, 0);
    EXPECT_TRUE(backend.puts.empty());
}

TEST_F(TestCodeObjectCache, LoadProgramBypassesCacheOnDebugFlagsOrMissingOffloadArch)
{
    backend.install();
    backend.store(K_KEY, asBytes(K_CACHED));

    EXPECT_THROW(loadProgram("vector_add.cpp",
                             {"-g", "--offload-arch=gfx942", "--definitely-invalid-hiprtc-flag"}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_EQ(backend.gets, 0);
    EXPECT_TRUE(backend.puts.empty());

    EXPECT_THROW(loadProgram("vector_add.cpp", {"-O3", "--definitely-invalid-hiprtc-flag"}),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_EQ(backend.gets, 0);
    EXPECT_TRUE(backend.puts.empty());
}

// Instantiated with `Standard` so hip_kernel_provider_tests_quick_suite stays host-only.
class TestGpuCodeObjectCache : public TestCodeObjectCache, public ::testing::WithParamInterface<int>
{
};

// The production path end to end: a real compile is stored, and a second load of the same
// program is served from the cache and runs.
TEST_P(TestGpuCodeObjectCache, RealProgramRoundTripsThroughTheCache)
{
    SKIP_IF_NO_DEVICES();

    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
    const std::vector<std::string> options
        = {"-O3", "-DFLOAT=float", std::string("--offload-arch=") + props.gcnArchName};
    backend.install();

    const auto compiled = loadProgram("vector_add.cpp", options);
    ASSERT_EQ(backend.puts.size(), 1U);
    EXPECT_EQ(backend.puts.front().value, asBytes(compiled->binary()));
    EXPECT_EQ(
        backend.puts.front().key,
        codeObjectKey(
            props.gcnArchName, options, "vector_add.cpp", loadProgramSources("vector_add.cpp")));

    const auto cached = loadProgram("vector_add.cpp", options);
    EXPECT_EQ(cached->binary(), compiled->binary());
    EXPECT_NE(cached->getKernel("vector_add"), nullptr);
    EXPECT_EQ(backend.puts.size(), 1U);
    const auto d = delta();
    EXPECT_EQ(d.misses, 1U);
    EXPECT_EQ(d.hits, 1U);
    EXPECT_EQ(d.compiles, 1U);
}

TEST_P(TestGpuCodeObjectCache, CorruptCachedCodeObjectRepairsWithoutLeavingStickyHipError)
{
    SKIP_IF_NO_DEVICES();

    hipDeviceProp_t props{};
    ASSERT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
    const std::vector<std::string> options
        = {"-O3", "-DFLOAT=float", std::string("--offload-arch=") + props.gcnArchName};
    const Bytes key = codeObjectKey(
        props.gcnArchName, options, "vector_add.cpp", loadProgramSources("vector_add.cpp"));

    backend.install();
    // >= 64 non-ELF bytes so hipModuleLoadData enters the ELF header check and sets HIP's
    // sticky per-thread last-error state before throwing.
    backend.store(key, Bytes(256, 0xAB));

    (void)hipGetLastError();
    (void)hipExtGetLastError();

    const auto repaired = loadProgram("vector_add.cpp", options);
    ASSERT_NE(repaired, nullptr);
    EXPECT_EQ(hipGetLastError(), hipSuccess);
    EXPECT_EQ(hipExtGetLastError(), hipSuccess);
    EXPECT_NE(repaired->getKernel("vector_add"), nullptr);
    ASSERT_EQ(backend.puts.size(), 1U);
    EXPECT_EQ(backend.puts.front().flags, HIPDNN_PLUGIN_CACHE_FLAG_REPLACE);
    const auto d = delta();
    EXPECT_EQ(d.hits, 1U);
    EXPECT_EQ(d.loadFailures, 1U);
    EXPECT_EQ(d.compiles, 1U);
}

INSTANTIATE_TEST_SUITE_P(Standard, TestGpuCodeObjectCache, ::testing::Values(0));
} // namespace
} // namespace hip_kernel_provider::compilation
