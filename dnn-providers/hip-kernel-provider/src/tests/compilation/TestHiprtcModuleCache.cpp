// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "compilation/CodeObjectCache.hpp"
#include "compilation/HiprtcModuleCache.hpp"
#include <hipdnn_plugin_sdk/PluginCache.hpp>
#include <hipdnn_plugin_sdk/PluginCacheApi.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <array>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <string>
#include <vector>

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

TEST(TestHiprtcModuleCache, BinaryAndModuleFollowCompilerEnvironmentOrBypassTogether)
{
    using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
    const std::vector<std::string> options{"-O3", "--offload-arch=gfx942"};
    for(const auto* name : {"HIPRTC_COMPILE_OPTIONS_APPEND",
                            "HIPRTC_LINK_OPTIONS_APPEND",
                            "AMD_COMGR_DRIVER_OPTIONS_APPEND"})
    {
        SCOPED_TRACE(name);
        ScopedEnvironmentVariableSetter flags(name);
        const auto binary = HiprtcBinaryCache::makeKey("module.cpp", options);
        const auto module = HiprtcModuleCache::makeKey("module.cpp", options, 2);
        ASSERT_TRUE(binary);
        ASSERT_TRUE(module);
        flags.setValue("-ffast-math");
        const auto fastBinary = HiprtcBinaryCache::makeKey("module.cpp", options);
        const auto fastModule = HiprtcModuleCache::makeKey("module.cpp", options, 2);
        ASSERT_TRUE(fastBinary);
        ASSERT_TRUE(fastModule);
        EXPECT_NE(binary, fastBinary);
        EXPECT_NE(module, fastModule);
        for(const auto* option : {"-g", "--config=flags.cfg", "-include h.h", "@args.rsp"})
        {
            flags.setValue(option);
            EXPECT_FALSE(HiprtcBinaryCache::makeKey("module.cpp", options));
            EXPECT_FALSE(HiprtcModuleCache::makeKey("module.cpp", options, 2));
        }
        flags.setValue("");
        EXPECT_EQ(HiprtcModuleCache::makeKey("module.cpp", options, 2), module);
    }
    EXPECT_FALSE(HiprtcBinaryCache::makeKey("module.cpp", {"--config", "flags.cfg"}));
    EXPECT_FALSE(HiprtcModuleCache::makeKey("module.cpp", {"-include", "header.h"}, 2));
}

// Every device has its own HIP context, so a module loaded on one ordinal must not be
// handed to a dispatch on another of the same architecture.
TEST(TestHiprtcModuleCache, MakeKeyDistinguishesTwoOrdinalsOfTheSameArch)
{
    const std::vector<std::string> options{"-O3", "--offload-arch=gfx942:sramecc+:xnack-"};
    EXPECT_NE(HiprtcModuleCache::makeKey("module.cpp", options, 0),
              HiprtcModuleCache::makeKey("module.cpp", options, 1));
}

// The binary is compiled for an architecture, not a device, so it is keyed without one.
TEST(TestHiprtcBinaryCache, DelimitersInDefinesCannotAliasSeparateOptions)
{
    const auto joined = HiprtcBinaryCache::makeKey("module.cpp", {"-DA=1::-O3"});
    const auto separate = HiprtcBinaryCache::makeKey("module.cpp", {"-DA=1", "-O3"});
    ASSERT_TRUE(joined);
    ASSERT_TRUE(separate);
    EXPECT_NE(joined, separate);
}

TEST(TestHiprtcBinaryCache, FailedCompilationIsNotCached)
{
    HiprtcBinaryCache cache;
    EXPECT_EQ(cache.getOrLoad("/path/to/nonexistant.cpp", {"-O3"}), nullptr);
    EXPECT_EQ(cache.size(), 0u);
}

TEST(TestHiprtcModuleCache, NullReturnedForInvalidPath)
{
    HiprtcModuleCache cache;
    const auto result = cache.getOrLoad("/path/to/nonexistant.cpp", {"-O3"}, 0);
    EXPECT_EQ(result, nullptr);
}

TEST(TestHiprtcModuleCache, InvalidPathNotCached)
{
    HiprtcModuleCache cache;

    // First call with invalid path returns nullptr
    const auto first = cache.getOrLoad("/path/to/nonexistant.cpp", {"-O3"}, 0);
    EXPECT_EQ(first, nullptr);

    // Second call with same invalid path should also return nullptr (not a cached nullptr)
    const auto second = cache.getOrLoad("/path/to/nonexistant.cpp", {"-O3"}, 0);
    EXPECT_EQ(second, nullptr);

    // Failed loads must not be cached
    EXPECT_EQ(cache.size(), 0u);
    EXPECT_FALSE(cache.contains("/path/to/nonexistant.cpp", {"-O3"}, 0));
}

TEST(TestHiprtcModuleCache, DifferentInvalidPathsReturnNull)
{
    HiprtcModuleCache cache;

    const auto a = cache.getOrLoad("/path/to/nonexistant/a.cpp", {"-O0"}, 0);
    const auto b = cache.getOrLoad("/path/to/nonexistant/b.cpp", {"-O3"}, 0);
    EXPECT_EQ(a, nullptr);
    EXPECT_EQ(b, nullptr);

    // Neither failed load should be cached
    EXPECT_EQ(cache.size(), 0u);
}

TEST(TestHiprtcModuleCache, ContainsReturnsFalseForUnknownKey)
{
    const HiprtcModuleCache cache;
    EXPECT_FALSE(cache.contains("/path/to/nonexistant.cpp", {"-O3"}, 0));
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

    const std::vector<std::string> options{"--offload-arch=gfx942", "-DFLOAT=badType"};
    HiprtcModuleCache cache;
    EXPECT_EQ(cache.getOrLoad("vector_add.cpp", options, 0), nullptr);
    EXPECT_EQ(state.gets, 1);
    EXPECT_FALSE(HiprtcModuleCache::binaryCache().contains("vector_add.cpp", options));

    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter debug(
        "HIPRTC_LINK_OPTIONS_APPEND", "-g");
    EXPECT_EQ(cache.getOrLoad("vector_add.cpp", options, 0), nullptr);
    EXPECT_EQ(state.gets, 1) << "unsafe link flags must not reach the backend";
}

TEST(TestHiprtcModuleCache, CallbackModeDoesNotPopulateStandaloneBinaryCache)
{
    SKIP_IF_NO_DEVICES();

    struct ScopedFakeCallbacks
    {
        int gets = 0;
        int puts = 0;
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
                   hipdnnPluginCacheValue_t* /*out*/) -> hipdnnPluginCacheStatus_t {
        ++static_cast<ScopedFakeCallbacks*>(userData)->gets;
        return HIPDNN_PLUGIN_CACHE_MISS;
    };
    table.release = [](void* /*userData*/, void* /*ctx*/) {};
    table.put = [](void* userData,
                   void* /*scope*/,
                   const char* /*suffix*/,
                   uint32_t /*schema*/,
                   const void* /*key*/,
                   size_t /*keySize*/,
                   const void* /*value*/,
                   size_t /*valueSize*/,
                   uint32_t /*flags*/) -> hipdnnPluginCacheStatus_t {
        ++static_cast<ScopedFakeCallbacks*>(userData)->puts;
        return HIPDNN_PLUGIN_CACHE_HIT;
    };
    ASSERT_EQ(hipdnn_plugin_sdk::plugin_cache::detail::setCacheCallbacks(&table),
              HIPDNN_PLUGIN_STATUS_SUCCESS);

    hipDeviceProp_t properties{};
    ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, 0));
    const std::vector<std::string> options{"-O3",
                                           "-DFLOAT=float",
                                           "-DHKP_CALLBACK_MODE_ONLY=1",
                                           "--offload-arch=" + std::string(properties.gcnArchName)};
    ASSERT_FALSE(HiprtcModuleCache::binaryCache().contains("vector_add.cpp", options));

    HiprtcModuleCache cache;
    const auto program = cache.getOrLoad("vector_add.cpp", options, 0);
    ASSERT_NE(program, nullptr);
    EXPECT_TRUE(cache.contains("vector_add.cpp", options, 0));
    EXPECT_EQ(state.gets, 1);
    EXPECT_EQ(state.puts, 1);
    EXPECT_FALSE(HiprtcModuleCache::binaryCache().contains("vector_add.cpp", options));
}

// Positive cache-hit tests (module loads successfully and is returned from
// cache) require a GPU and a real HIP .cpp file.
TEST(TestHiprtcModuleCache, ValidEntries)
{
    SKIP_IF_NO_DEVICES();

    HiprtcModuleCache cache;
    auto result = cache.getOrLoad("vector_add.cpp", {"-O3", "-DFLOAT=float"}, 0);
    EXPECT_NE(result, nullptr);

    EXPECT_TRUE(cache.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}, 0));
    EXPECT_EQ(cache.size(), 1u);

    result = cache.getOrLoad("vector_add.cpp", {"-DFLOAT=float"}, 0);
    EXPECT_NE(result, nullptr);

    EXPECT_TRUE(cache.contains("vector_add.cpp", {"-DFLOAT=float"}, 0));
    EXPECT_EQ(cache.size(), 2u);
}

// Which device a load is requested on: the first device or the last one.
struct LoadDeviceCase
{
    const char* name;
    bool lastDevice;
};

class TestGpuHiprtcModuleCacheDevice : public ::testing::TestWithParam<LoadDeviceCase>
{
};

class TestGpuHiprtcEnvironment : public ::testing::TestWithParam<int>
{
};

TEST_P(TestGpuHiprtcEnvironment, EnvironmentChangeMissesResidentModulesAndBinaries)
{
    SKIP_IF_NO_DEVICES();
    using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
    ScopedEnvironmentVariableSetter flags("HIPRTC_COMPILE_OPTIONS_APPEND");
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, 0));
    const std::vector<std::string> options{"-DFLOAT=float",
                                           "-DHKP_ENVIRONMENT_TEST=1",
                                           "--offload-arch=" + std::string(properties.gcnArchName)};
    HiprtcModuleCache cache;
    const auto normal = cache.getOrLoad("vector_add.cpp", options, 0);
    ASSERT_NE(normal, nullptr);
    const auto& binaries = HiprtcModuleCache::binaryCache();
    ASSERT_TRUE(binaries.contains("vector_add.cpp", options));
    flags.setValue("-ffast-math");
    EXPECT_FALSE(cache.contains("vector_add.cpp", options, 0));
    EXPECT_FALSE(binaries.contains("vector_add.cpp", options));
    const auto fast = cache.getOrLoad("vector_add.cpp", options, 0);
    ASSERT_NE(fast, nullptr);
    EXPECT_NE(normal, fast);
    flags.setValue("-g");
    const auto debug = cache.getOrLoad("vector_add.cpp", options, 0);
    ASSERT_NE(debug, nullptr);
    EXPECT_FALSE(cache.contains("vector_add.cpp", options, 0));
    EXPECT_FALSE(binaries.contains("vector_add.cpp", options));
    EXPECT_EQ(cache.size(), 2U);
    flags.setValue("");
    EXPECT_EQ(cache.getOrLoad("vector_add.cpp", options, 0), normal);
}

INSTANTIATE_TEST_SUITE_P(Standard, TestGpuHiprtcEnvironment, ::testing::Values(0));

TEST_P(TestGpuHiprtcModuleCacheDevice, LoadsOnTheRequestedDevice)
{
    SKIP_IF_NO_DEVICES();

    int deviceCount = 0;
    ASSERT_EQ(hipSuccess, hipGetDeviceCount(&deviceCount));
    if(GetParam().lastDevice && deviceCount < 2)
    {
        GTEST_SKIP() << "the last device is the first one; needs a second device";
    }
    const int ordinal = GetParam().lastDevice ? deviceCount - 1 : 0;

    // The binary cache is keyed on the options, so they name the target's architecture,
    // as KernelCompileOptions does in production: without it HIPRTC would compile for the
    // current device, which a host with mixed architectures cannot load on the target.
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipSuccess, hipGetDeviceProperties(&properties, ordinal));
    const std::vector<std::string> options{
        "-O3", "-DFLOAT=float", "--offload-arch=" + std::string(properties.gcnArchName)};

    int callerDevice = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&callerDevice));

    HiprtcModuleCache cache;
    const auto program = cache.getOrLoad("vector_add.cpp", options, ordinal);
    ASSERT_NE(program, nullptr);
    EXPECT_EQ(program->deviceOrdinal(), ordinal);
    EXPECT_EQ(cache.size(), 1u);
    EXPECT_TRUE(cache.contains("vector_add.cpp", options, ordinal));

    int afterLoad = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&afterLoad));
    EXPECT_EQ(afterLoad, callerDevice) << "the load's device switch leaked into the caller";
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuHiprtcModuleCacheDevice,
                         ::testing::Values(LoadDeviceCase{"FirstDevice", false},
                                           LoadDeviceCase{"LastDevice", true}),
                         [](const ::testing::TestParamInfo<LoadDeviceCase>& info) {
                             return std::string(info.param.name);
                         });

TEST(TestHiprtcModuleCache, SeparateInstancesAreIsolated)
{
    SKIP_IF_NO_DEVICES();

    HiprtcModuleCache cacheA;
    HiprtcModuleCache cacheB;

    // Operations on one cache should not affect the other
    auto result = cacheA.getOrLoad("vector_add.cpp", {"-O3", "-DFLOAT=float"}, 0);
    EXPECT_NE(result, nullptr);

    EXPECT_EQ(cacheA.size(), 1u);
    EXPECT_EQ(cacheB.size(), 0u);

    result = cacheB.getOrLoad("vector_add.cpp", {"-DFLOAT=half"}, 0);
    EXPECT_NE(result, nullptr);
    EXPECT_EQ(cacheA.size(), 1u);
    EXPECT_EQ(cacheB.size(), 1u);

    EXPECT_TRUE(cacheA.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}, 0));
    EXPECT_FALSE(cacheB.contains("vector_add.cpp", {"-O3", "-DFLOAT=float"}, 0));
    EXPECT_FALSE(cacheA.contains("vector_add.cpp", {"-DFLOAT=half"}, 0));
    EXPECT_TRUE(cacheB.contains("vector_add.cpp", {"-DFLOAT=half"}, 0));
}

} // namespace
} // namespace hip_kernel_provider::compilation
