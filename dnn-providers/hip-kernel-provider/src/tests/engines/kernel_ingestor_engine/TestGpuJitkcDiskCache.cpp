// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/ScopedTestCacheDir.hpp>
#include <jitkc/jitkc.h>
#include <nlohmann/json.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlanTestSpec.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcDiskCache.cpp
 * @brief The persistent JIT cache (JitkcKernelCode.hpp): a compile is stored under hipDNN's
 *        cache root and a later process (the in-process caches dropped) loads it without
 *        compiling; a corrupt or stale entry is detected, removed and recompiled; the key
 *        changes with the knobs, the kernel source and the target; the cache can be
 *        switched off; and each JIT code object is loaded once per process. Each case uses a cache directory of its own.
 *
 * The compiles run in jitkc-worker: without JITKC_WORKER_PATH the cases skip when the compile
 * is unavailable.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_test_sdk::utilities::ScopedTestCacheDir;

/// The cache entries (keys) in @p directory: names of `<key>.json` files.
std::set<std::string> entries(const std::filesystem::path& directory)
{
    std::set<std::string> keys;
    std::error_code error;
    for(const auto& file : std::filesystem::directory_iterator(directory, error))
    {
        if(file.path().extension() == ".json")
        {
            keys.insert(file.path().stem().string());
        }
    }
    return keys;
}

class TestGpuJitkcDiskCache : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _kernel = jitkc_conv_plan_test::naiveForwardKernel("f32");
        if(!_kernel.has_value())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        _fixture.emplace(buildGraph(specFor(ConvShape{}, jitkc_conv::ConvDirection::FORWARD)),
                         currentDeviceProperties());
        resetJitkcJitCachesForTesting();
    }

    void TearDown() override
    {
        resetJitkcJitCachesForTesting();
    }

    /// Loads @p kernel as a plan build would; false (and the test skipped) when JIT is not
    /// available here.
    bool load(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
    {
        try
        {
            static_cast<void>(loadJitkcKernel(_fixture->context(), kernel, nullptr));
            return true;
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                return false;
            }
            ADD_FAILURE() << "loadJitkcKernel: " << e.what();
            return false;
        }
    }

    ScopedTestCacheDir _cacheDir{"jitkc-disk-cache", ScopedTestCacheDir::Scope::TEST};
    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> _kernel;
    std::optional<GraphFixture> _fixture;
};

TEST_F(TestGpuJitkcDiskCache, ALaterProcessLoadsTheStoredEntryWithoutCompiling)
{
    const auto before = jitkcJitCountersForTesting();
    if(!load(*_kernel))
    {
        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
    }
    const auto directory = jitkcDiskCacheDirectory();
    ASSERT_FALSE(directory.empty());
    const auto stored = entries(directory);
    ASSERT_EQ(stored.size(), 1u);
    const std::string key = *stored.begin();
    EXPECT_TRUE(std::filesystem::is_regular_file(directory / (key + ".co")));
    const auto afterFirst = jitkcJitCountersForTesting();
    EXPECT_EQ(afterFirst.compiles - before.compiles, 1);

    // A new process: nothing in memory, the entry on disk.
    resetJitkcJitCachesForTesting();
    ASSERT_TRUE(load(*_kernel));
    const auto afterSecond = jitkcJitCountersForTesting();
    EXPECT_EQ(afterSecond.compiles, afterFirst.compiles);
    EXPECT_EQ(afterSecond.diskHits - afterFirst.diskHits, 1);
    EXPECT_EQ(entries(directory), stored);
}

TEST_F(TestGpuJitkcDiskCache, EachCodeObjectIsLoadedOncePerProcess)
{
    // Plan builds come and go; the module stays loaded, so a later plan neither loads it
    // again nor pays for an unload when the earlier plan is destroyed.
    if(!load(*_kernel))
    {
        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
    }
    EXPECT_EQ(jitkcJitModuleCountForTesting(), 1u);
    ASSERT_TRUE(load(*_kernel));
    ASSERT_TRUE(load(*_kernel));
    EXPECT_EQ(jitkcJitModuleCountForTesting(), 1u);

    resetJitkcJitCachesForTesting();
    EXPECT_EQ(jitkcJitModuleCountForTesting(), 0u);
}

TEST_F(TestGpuJitkcDiskCache, ACorruptOrStaleEntryIsRejectedAndRecompiled)
{
    if(!load(*_kernel))
    {
        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
    }
    const auto directory = jitkcDiskCacheDirectory();
    const auto stored = entries(directory);
    ASSERT_EQ(stored.size(), 1u);
    const std::string key = *stored.begin();

    // A truncated code object (a torn or damaged file).
    std::filesystem::resize_file(directory / (key + ".co"), 64);
    auto counters = jitkcJitCountersForTesting();
    resetJitkcJitCachesForTesting();
    ASSERT_TRUE(load(*_kernel));
    auto now = jitkcJitCountersForTesting();
    EXPECT_EQ(now.diskRejected - counters.diskRejected, 1);
    EXPECT_EQ(now.compiles - counters.compiles, 1);

    // A record naming another key (stale or misplaced).
    const auto recordPath = directory / (key + ".json");
    std::ifstream in(recordPath);
    auto record = nlohmann::json::parse(in);
    in.close();
    record["key"] = std::string(key.size(), '0');
    std::ofstream(recordPath) << record.dump();
    counters = now;
    resetJitkcJitCachesForTesting();
    ASSERT_TRUE(load(*_kernel));
    now = jitkcJitCountersForTesting();
    EXPECT_EQ(now.diskRejected - counters.diskRejected, 1);
    EXPECT_EQ(now.compiles - counters.compiles, 1);

    // The rewritten entry is whole again: the next process hits it.
    counters = now;
    resetJitkcJitCachesForTesting();
    ASSERT_TRUE(load(*_kernel));
    now = jitkcJitCountersForTesting();
    EXPECT_EQ(now.compiles, counters.compiles);
    EXPECT_EQ(now.diskHits - counters.diskHits, 1);
}

TEST_F(TestGpuJitkcDiskCache, TheKeyCoversTheKnobsTheSourceAndTheTarget)
{
    if(!load(*_kernel))
    {
        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
    }
    const auto directory = jitkcDiskCacheDirectory();

    // Another knob vector: another entry.
    auto f16 = *_kernel;
    f16.metadata["dtype"] = std::string("f16");
    f16.name = "conv_naive_fwd.dtype=f16";
    ASSERT_TRUE(load(f16));
    EXPECT_EQ(entries(directory).size(), 2u);

    // The same descriptor with one more statement in its kernel: another entry.
    const auto copy = std::filesystem::path(_cacheDir.path()) / "edited";
    std::filesystem::create_directories(copy);
    for(const char* file : {"conv_naive_fwd.jitkcd.json", "conv_naive_fwd.jitkc"})
    {
        std::filesystem::copy_file(_kernel->originDirectory / file, copy / file);
    }
    std::ofstream(copy / "conv_naive_fwd.jitkc", std::ios::app) << "  local unused_edit = 0\n";
    auto edited = *_kernel;
    edited.originDirectory = copy;
    edited.treeRoot = copy;
    ASSERT_TRUE(load(edited));
    EXPECT_EQ(entries(directory).size(), 3u);

    // Another target, through jitkc's own key: different keys for one knob vector.
    jitkcContextOptions_t options{};
    options.structSize = sizeof(jitkcContextOptions_t);
    jitkcContext_t* context = nullptr;
    ASSERT_EQ(jitkcContextCreate(&options, &context), JITKC_STATUS_SUCCESS);
    const std::unique_ptr<jitkcContext_t, void (*)(jitkcContext_t*)> ownedContext(
        context, jitkcContextDestroy);
    jitkcKernel_t* descriptor = nullptr;
    jitkcDiag_t* diag = nullptr;
    const auto descriptorPath = (_kernel->originDirectory / "conv_naive_fwd.jitkcd.json").string();
    ASSERT_EQ(jitkcKernelLoadFile(context, descriptorPath.c_str(), &descriptor, &diag),
              JITKC_STATUS_SUCCESS);
    jitkcDiagDestroy(diag);
    const std::unique_ptr<jitkcKernel_t, void (*)(jitkcKernel_t*)> ownedDescriptor(
        descriptor, jitkcKernelDestroy);
    jitkcKnobs_t* knobs = nullptr;
    ASSERT_EQ(jitkcKnobsCreate(descriptor, &knobs), JITKC_STATUS_SUCCESS);
    const std::unique_ptr<jitkcKnobs_t, void (*)(jitkcKnobs_t*)> ownedKnobs(knobs,
                                                                            jitkcKnobsDestroy);
    const jitkcCompileOptions_t compileOptions{sizeof(jitkcCompileOptions_t), 0, nullptr, 0};
    std::set<std::string> keys;
    for(const char* target : {"gfx942", "gfx950", "gfx1151"})
    {
        std::array<char, JITKC_KEY_BYTES> key{};
        diag = nullptr;
        ASSERT_EQ(
            jitkcCompileKey(
                context, descriptor, knobs, target, &compileOptions, key.data(), key.size(), &diag),
            JITKC_STATUS_SUCCESS)
            << target;
        jitkcDiagDestroy(diag);
        keys.insert(key.data());
    }
    EXPECT_EQ(keys.size(), 3u);
}

TEST_F(TestGpuJitkcDiskCache, TheSwitchTurnsItOff)
{
    hipdnn_data_sdk::utilities::setEnv(JITKC_DISK_CACHE_DISABLE_ENV, "1");
    EXPECT_TRUE(jitkcDiskCacheDirectory().empty());
    const auto before = jitkcJitCountersForTesting();
    const bool loaded = load(*_kernel);
    hipdnn_data_sdk::utilities::unsetEnv(JITKC_DISK_CACHE_DISABLE_ENV);
    if(!loaded)
    {
        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
    }
    EXPECT_EQ(jitkcJitCountersForTesting().compiles - before.compiles, 1);
    EXPECT_FALSE(jitkcDiskCacheDirectory().empty());
    EXPECT_TRUE(entries(jitkcDiskCacheDirectory()).empty());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
