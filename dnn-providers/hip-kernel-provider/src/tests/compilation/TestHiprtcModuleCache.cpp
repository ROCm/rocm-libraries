// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "compilation/CodeObjectCache.hpp"
#include "compilation/HiprtcModuleCache.hpp"
#include <hipdnn_plugin_sdk/PluginCache.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <array>
#include <gtest/gtest.h>

namespace hip_kernel_provider::compilation
{
namespace
{

// Each test creates its own HiprtcModuleCache instance, so tests are fully
// isolated from each other without shared static state.
//
// Negative tests verify the cache's error-path behavior and bookkeeping
// (size/contains), which work without a GPU.
TEST(TestHiprtcModuleCache, EmptyOnConstruction)
{
    const HiprtcModuleCache cache;
    EXPECT_EQ(cache.size(), 0u);
}

TEST(TestHiprtcModuleCache, MakeKeyFormatsCorrectly)
{
    const auto key = HiprtcModuleCache::makeKey("/path/to/module.cpp", {"-O3"});
    EXPECT_EQ(key, "/path/to/module.cpp::-O3");
}

TEST(TestHiprtcModuleCache, NullReturnedForInvalidPath)
{
    HiprtcModuleCache cache;
    const auto result = cache.getOrLoad("/path/to/nonexistant.cpp", {"-03"});
    EXPECT_EQ(result, nullptr);
}

TEST(TestHiprtcModuleCache, InvalidPathNotCached)
{
    HiprtcModuleCache cache;

    // First call with invalid path returns nullptr
    const auto first = cache.getOrLoad("/path/to/nonexistant.cpp", {"-03"});
    EXPECT_EQ(first, nullptr);

    // Second call with same invalid path should also return nullptr (not a cached nullptr)
    const auto second = cache.getOrLoad("/path/to/nonexistant.cpp", {"-03"});
    EXPECT_EQ(second, nullptr);

    // Failed loads must not be cached
    EXPECT_EQ(cache.size(), 0u);
    EXPECT_FALSE(cache.contains("/path/to/nonexistant.cpp", {"-03"}));
}

TEST(TestHiprtcModuleCache, DifferentInvalidPathsReturnNull)
{
    HiprtcModuleCache cache;

    const auto a = cache.getOrLoad("/path/to/nonexistant/a.cpp", {"-00"});
    const auto b = cache.getOrLoad("/path/to/nonexistant/b.cpp", {"-03"});
    EXPECT_EQ(a, nullptr);
    EXPECT_EQ(b, nullptr);

    // Neither failed load should be cached
    EXPECT_EQ(cache.size(), 0u);
}

TEST(TestHiprtcModuleCache, ContainsReturnsFalseForUnknownKey)
{
    const HiprtcModuleCache cache;
    EXPECT_FALSE(cache.contains("/path/to/nonexistant.cpp", {"-03"}));
}

TEST(TestHiprtcModuleCache, RoutesLoadThroughPluginCodeObjectCacheCallbacks)
{
    struct ScopedFakeCallbacks
    {
        int gets = 0;
        ~ScopedFakeCallbacks()
        {
            hipdnn_plugin_sdk::plugin_cache::detail::clearCacheCallbacksForTesting();
        }
    } state;

    hipdnnPluginCacheCallbacks_t table{};
    table.struct_size = sizeof(table);
    table.version = HIPDNN_PLUGIN_CACHE_CALLBACKS_VERSION;
    table.user_data = &state;
    table.process_scope = &state;
    table.get = [](void* userData,
                   void* /*scope*/,
                   const char* /*suffix*/,
                   uint32_t /*schema*/,
                   const void* /*key*/,
                   size_t /*keySize*/,
                   hipdnnPluginCacheValue_t* out) -> hipdnnPluginCacheStatus_t {
        ++static_cast<ScopedFakeCallbacks*>(userData)->gets;
        static constexpr std::array<uint8_t, 4> K_TINY = {0, 1, 2, 3};
        out->data = K_TINY.data();
        out->size = K_TINY.size();
        out->release_context = nullptr;
        return HIPDNN_PLUGIN_CACHE_HIT;
    };
    table.release = [](void* /*userData*/, void* /*ctx*/) {};
    table.put
        = [](void* /*userData*/,
             void* /*scope*/,
             const char* /*suffix*/,
             uint32_t /*schema*/,
             const void* /*key*/,
             size_t /*keySize*/,
             const void* /*value*/,
             size_t /*valueSize*/,
             uint32_t /*flags*/) -> hipdnnPluginCacheStatus_t { return HIPDNN_PLUGIN_CACHE_HIT; };
    ASSERT_EQ(hipdnn_plugin_sdk::plugin_cache::detail::setCacheCallbacks(&table),
              HIPDNN_PLUGIN_STATUS_SUCCESS);

    HiprtcModuleCache cache;
    EXPECT_EQ(cache.getOrLoad("vector_add.cpp",
                              {"--offload-arch=gfx942", "--definitely-invalid-hiprtc-flag"}),
              nullptr);
    EXPECT_EQ(state.gets, 1);
}

// Positive cache-hit tests (module loads successfully and is returned from
// cache) require a GPU and a real HIP .cpp file.
TEST(TestHiprtcModuleCache, ValidEntries)
{
    SKIP_IF_NO_DEVICES();

    HiprtcModuleCache cache;
    auto result = cache.getOrLoad("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(result, nullptr);

    EXPECT_TRUE(cache.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}));
    EXPECT_EQ(cache.size(), 1u);

    result = cache.getOrLoad("vector_add.cpp", {"-DFLOAT=float"});
    EXPECT_NE(result, nullptr);

    EXPECT_TRUE(cache.contains("vector_add.cpp", {"-DFLOAT=float"}));
    EXPECT_EQ(cache.size(), 2u);
}

TEST(TestHiprtcModuleCache, SeparateInstancesAreIsolated)
{
    SKIP_IF_NO_DEVICES();

    HiprtcModuleCache cacheA;
    HiprtcModuleCache cacheB;

    // Operations on one cache should not affect the other
    auto result = cacheA.getOrLoad("vector_add.cpp", {"-O3", "-DFLOAT=float"});
    EXPECT_NE(result, nullptr);

    EXPECT_EQ(cacheA.size(), 1u);
    EXPECT_EQ(cacheB.size(), 0u);

    result = cacheB.getOrLoad("vector_add.cpp", {"-DFLOAT=half"});
    EXPECT_NE(result, nullptr);
    EXPECT_EQ(cacheA.size(), 1u);
    EXPECT_EQ(cacheB.size(), 1u);

    EXPECT_TRUE(cacheA.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}));
    EXPECT_FALSE(cacheB.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}));
    EXPECT_FALSE(cacheA.contains("vector_add.cpp", {"-DFLOAT=half"}));
    EXPECT_TRUE(cacheB.contains("vector_add.cpp", {"-DFLOAT=half"}));
}

} // namespace
} // namespace hip_kernel_provider::compilation
