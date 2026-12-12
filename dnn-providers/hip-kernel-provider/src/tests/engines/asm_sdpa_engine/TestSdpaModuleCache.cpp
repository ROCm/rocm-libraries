// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/asm_sdpa_engine/plans/SdpaModuleCache.hpp"
#include "tests/engines/asm_sdpa_engine/SdpaTestArchive.hpp"

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <string>

namespace asm_sdpa_engine
{
namespace
{

// Each test creates its own SdpaModuleCache instance, so tests are fully
// isolated from each other — no shared static state.
//
// Positive cache-hit tests (module loads successfully and is returned from
// cache) require a GPU and a real .kpack archive.  These tests verify the
// cache's error-path behavior and bookkeeping (size/contains) which work
// without a GPU.
//
// With kpack loading, invalid arch/tocKey combinations throw
// HipdnnPluginException rather than returning nullptr (kpack_open fails
// for a non-existent archive path).

TEST(TestSdpaModuleCache, EmptyOnConstruction)
{
    const SdpaModuleCache cache;
    EXPECT_EQ(cache.size(), 0u);
}

TEST(TestSdpaModuleCache, MakeKeyFormatsCorrectly)
{
    const auto key = SdpaModuleCache::makeKey(
        "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co", "gfx942", 0, "myFunc");
    EXPECT_EQ(key, "gfx942/fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co@0::myFunc");
}

TEST(TestSdpaModuleCache, MakeKeyIncludesArchAndTocKey)
{
    const auto key
        = SdpaModuleCache::makeKey("fmha_v3_bwd/bwd_hd128_odo_bf16.co", "gfx950", 3, "kernel_func");
    EXPECT_EQ(key, "gfx950/fmha_v3_bwd/bwd_hd128_odo_bf16.co@3::kernel_func");
}

// Every device has its own HIP context, so a module loaded on one ordinal must not be
// handed to a dispatch on another of the same architecture.
TEST(TestSdpaModuleCache, MakeKeyDistinguishesTwoOrdinalsOfTheSameArch)
{
    const std::string tocKey = "fmha_v3_fwd/MI300/fwd_hd128_bf16_rtne.co";
    EXPECT_NE(SdpaModuleCache::makeKey(tocKey, "gfx942", 0, "myFunc"),
              SdpaModuleCache::makeKey(tocKey, "gfx942", 1, "myFunc"));
}

TEST(TestSdpaModuleCache, LoadThrowsForInvalidArch)
{
    SdpaModuleCache cache;
    // Invalid arch causes kpack_open to fail (no .kpack file for this arch)
    EXPECT_THROW(cache.getOrLoad("some/tocKey.co", "gfx_bogus_999", 0, "fakeFunction"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestSdpaModuleCache, ContainsReturnsFalseForUnknownKey)
{
    const SdpaModuleCache cache;
    EXPECT_FALSE(cache.contains("does/not/exist.co", "gfx942", 0, "noFunc"));
}

TEST(TestSdpaModuleCache, SeparateInstancesAreIsolated)
{
    SdpaModuleCache cacheA;
    const SdpaModuleCache cacheB;

    // Operations on one cache should not affect the other
    EXPECT_THROW(cacheA.getOrLoad("invalid.co", "gfx_bogus", 0, "func"),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_EQ(cacheA.size(), 0u);
    EXPECT_EQ(cacheB.size(), 0u);
}

// The ODO kernel, which both supported architectures ship under one toc key.
constexpr const char* K_ODO_TOC_KEY = "fmha_v3_bwd/bwd_hd128_odo_bf16.co";
constexpr const char* K_ODO_SYMBOL = "_ZN5aiter23fmha_bwd_hd128_odo_bf16E";

// Device 0's feature-stripped architecture when its SDPA archive is available, else empty.
std::string supportedArchOfDeviceZero()
{
    hipDeviceProp_t properties{};
    if(hipGetDeviceProperties(&properties, 0) != hipSuccess)
    {
        return {};
    }
    const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(properties.gcnArchName));
    return (arch == "gfx942" || arch == "gfx950") && sdpaArchiveAvailable(arch) ? arch
                                                                                : std::string{};
}

// Whether a load also goes to a second device of device 0's architecture.
struct ModuleCacheDeviceCase
{
    const char* name;
    bool secondDevice;
};

class TestGpuSdpaModuleCacheDevice : public ::testing::TestWithParam<ModuleCacheDeviceCase>
{
};

// A module is loaded on the ordinal it is requested for and cached under it, without
// moving the caller's device; a second ordinal of the same architecture loads its own.
TEST_P(TestGpuSdpaModuleCacheDevice, LoadsOnTheRequestedOrdinal)
{
    SKIP_IF_NO_DEVICES();
    const std::string arch = supportedArchOfDeviceZero();
    if(arch.empty())
    {
        GTEST_SKIP() << "device 0 is not an architecture the SDPA archives cover, or its "
                        "archive is not under "
                     << sdpaKpackDir();
    }

    int peer = -1;
    if(GetParam().secondDevice)
    {
        int devices = 0;
        ASSERT_EQ(hipSuccess, hipGetDeviceCount(&devices));
        for(int ordinal = 1; ordinal < devices && peer < 0; ++ordinal)
        {
            hipDeviceProp_t properties{};
            if(hipGetDeviceProperties(&properties, ordinal) == hipSuccess
               && hipdnn_plugin_sdk::stripArchFeatures(properties.gcnArchName) == arch)
            {
                peer = ordinal;
            }
        }
        if(peer < 0)
        {
            GTEST_SKIP() << "needs a second device of architecture " << arch;
        }
    }

    const ScopedSdpaTestArchive archive;
    int before = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&before));

    SdpaModuleCache cache;
    const auto first = cache.getOrLoad(K_ODO_TOC_KEY, arch, 0, K_ODO_SYMBOL);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->deviceOrdinal(), 0);
    EXPECT_NE(first->function(), nullptr);

    if(peer >= 0)
    {
        const auto second = cache.getOrLoad(K_ODO_TOC_KEY, arch, peer, K_ODO_SYMBOL);
        ASSERT_NE(second, nullptr);
        // Not the first device's module handed to the second: each lives in its own
        // device's context.
        EXPECT_NE(first, second);
        EXPECT_EQ(second->deviceOrdinal(), peer);
    }
    EXPECT_EQ(cache.size(), peer >= 0 ? 2u : 1u);

    int after = -1;
    ASSERT_EQ(hipSuccess, hipGetDevice(&after));
    EXPECT_EQ(before, after);
}

INSTANTIATE_TEST_SUITE_P(Standard,
                         TestGpuSdpaModuleCacheDevice,
                         ::testing::Values(ModuleCacheDeviceCase{"OneDevice", false},
                                           ModuleCacheDeviceCase{"SecondDevice", true}),
                         [](const ::testing::TestParamInfo<ModuleCacheDeviceCase>& info) {
                             return std::string(info.param.name);
                         });

} // namespace
} // namespace asm_sdpa_engine
