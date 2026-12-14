// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Cache.hpp>
#include <hipdnn_frontend/Handle.hpp>
#include <hipdnn_frontend/PluginPaths.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

std::filesystem::path executableDirectory()
{
#if defined(_WIN32)
    std::array<wchar_t, 4096> buffer{};
    const auto len
        = ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    return len > 0 ? std::filesystem::path(buffer.data()).parent_path()
                   : std::filesystem::current_path();
#else
    std::error_code ec;
    const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    return ec ? std::filesystem::current_path() : exe.parent_path();
#endif
}

std::filesystem::path cacheFixturePluginDir()
{
    const auto root = executableDirectory().parent_path();
#if defined(_WIN32)
    return root / "bin" / "test_plugins" / "cache_store_fixture";
#else
    return root / "lib" / "test_plugins" / "cache_store_fixture";
#endif
}

class IntegrationCacheControlApi : public ::testing::Test
{
protected:
    void SetUp() override
    {
        resetState();
    }

    void TearDown() override
    {
        resetState();
        if(!_tempDir.empty())
        {
            std::error_code ignored;
            std::filesystem::remove_all(_tempDir, ignored);
        }
    }

    static void resetState()
    {
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
        (void)hipdnn_frontend::resetCacheConfig();
    }

    std::filesystem::path makeTempDir()
    {
        std::random_device rd;
        _tempDir = std::filesystem::temp_directory_path()
                   / ("hipdnn_cache_api_test_" + std::to_string(rd()) + "_" + std::to_string(rd()));
        std::filesystem::create_directories(_tempDir);
        return _tempDir;
    }

    std::filesystem::path _tempDir;
};

TEST_F(IntegrationCacheControlApi, BuiltInFileBackendIsDefaultAndAlwaysListedFirst)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");

    // Suppress external cache-store plugins so only built-in "file" is present.
    ASSERT_TRUE(
        hipdnn_frontend::setCachePluginPaths(std::vector<std::filesystem::path>{},
                                             hipdnn_frontend::PluginLoadingMode::MODE_ABSOLUTE)
            .is_good());

    std::vector<std::filesystem::path> loadedPaths;
    ASSERT_TRUE(hipdnn_frontend::getLoadedCachePluginPaths(loadedPaths).is_good());
    EXPECT_TRUE(loadedPaths.empty());

    const auto [backends, backendsErr] = hipdnn_frontend::getAvailableCacheBackends();
    ASSERT_TRUE(backendsErr.is_good()) << backendsErr.get_message();
    ASSERT_EQ(backends.size(), 1U);
    EXPECT_TRUE(backends[0].isBuiltIn);
    EXPECT_EQ(backends[0].schemes, std::vector<std::string>({"file"}));
    EXPECT_EQ(backends[0].pluginName, "hipdnn_backend");

    const auto customDir = makeTempDir();
    const ScopedEnvironmentVariableSetter clearCacheDir("HIPDNN_CACHE_DIR", "");

    hipdnn_frontend::CacheConfig cfg;
    cfg.storeUrl = customDir.u8string();
    cfg.maxSizeBytes = 64ULL << 20U;
    cfg.maxEntries = 2048;
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(cfg).is_good());

    const auto [effective, getErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(getErr.is_good()) << getErr.get_message();
    EXPECT_FALSE(effective.persistenceDisabled);
    EXPECT_EQ(effective.activeScheme, "file");
    EXPECT_NE(effective.storeUrl.find("file://"), std::string::npos);
    EXPECT_EQ(effective.maxSizeBytes, 64ULL << 20U);
    EXPECT_EQ(effective.maxEntries, 2048U);
    EXPECT_FALSE(effective.overriddenByEnv);
}

TEST_F(IntegrationCacheControlApi, CustomStorePluginCanBeDiscoveredAndSelectedProgrammatically)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearPluginDir("HIPDNN_CACHE_PLUGIN_DIR", "");
    const ScopedEnvironmentVariableSetter clearCacheDir("HIPDNN_CACHE_DIR", "");

    const std::vector<std::filesystem::path> pluginDirs = {cacheFixturePluginDir()};
    ASSERT_TRUE(hipdnn_frontend::setCachePluginPaths(
                    pluginDirs, hipdnn_frontend::PluginLoadingMode::MODE_ABSOLUTE)
                    .is_good());

    std::vector<std::filesystem::path> loadedPaths;
    ASSERT_TRUE(hipdnn_frontend::getLoadedCachePluginPaths(loadedPaths).is_good());
    EXPECT_EQ(loadedPaths.size(), 2U);

    const auto [backends, backendsErr] = hipdnn_frontend::getAvailableCacheBackends();
    ASSERT_TRUE(backendsErr.is_good()) << backendsErr.get_message();
    ASSERT_EQ(backends.size(), 3U);
    EXPECT_TRUE(backends[0].isBuiltIn);

    bool foundAlias = false;
    for(const auto& backend : backends)
    {
        if(std::find(backend.schemes.begin(), backend.schemes.end(), "testmem-alias")
           != backend.schemes.end())
        {
            foundAlias = true;
            EXPECT_FALSE(backend.isBuiltIn);
            EXPECT_EQ(backend.pluginName, "test_cache_store_plugin");
            EXPECT_EQ(backend.apiVersion, "1.2.0");
        }
    }
    EXPECT_TRUE(foundAlias);

    // Selecting an unregistered scheme fails with NOT_SUPPORTED.
    hipdnn_frontend::CacheConfig unknownCfg;
    unknownCfg.storeUrl = "nosuchscheme://bucket";
    EXPECT_TRUE(hipdnn_frontend::setCacheConfig(unknownCfg).is_bad());

    // Selecting the loaded plugin's scheme succeeds and redacts credentials on readback.
    hipdnn_frontend::CacheConfig pluginCfg;
    pluginCfg.storeUrl = "testmem-alias://alice:topsecret@fixture-host/jit-bucket";
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(pluginCfg).is_good());

    const auto [effective, getErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(getErr.is_good()) << getErr.get_message();
    EXPECT_EQ(effective.activeScheme, "testmem-alias");
    EXPECT_EQ(effective.storeUrl.find("topsecret"), std::string::npos) << effective.storeUrl;
    EXPECT_NE(effective.storeUrl.find("alice:***@"), std::string::npos) << effective.storeUrl;
}

TEST_F(IntegrationCacheControlApi, EnvironmentVariablesOverrideProgrammaticConfig)
{
    const auto programmaticDir = makeTempDir() / "prog";
    const auto envDir = _tempDir / "env";
    std::filesystem::create_directories(programmaticDir);
    std::filesystem::create_directories(envDir);

    hipdnn_frontend::CacheConfig cfg;
    cfg.storeUrl = programmaticDir.u8string();
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(cfg).is_good());

    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter setEnvDir("HIPDNN_CACHE_DIR", envDir.u8string());

    const auto [effective, err] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    EXPECT_TRUE(effective.overriddenByEnv);
    EXPECT_EQ(effective.activeScheme, "file");
    EXPECT_NE(effective.storeUrl.find(envDir.filename().u8string()), std::string::npos)
        << effective.storeUrl;
}

TEST_F(IntegrationCacheControlApi, ActiveHandleBlocksMutatingPluginPathsOrCacheConfigUntilDestroyed)
{
    SKIP_IF_NO_DEVICES();

    const auto dirA = makeTempDir() / "a";
    const auto dirB = _tempDir / "b";
    std::filesystem::create_directories(dirA);
    std::filesystem::create_directories(dirB);

    hipdnn_frontend::CacheConfig cfgA;
    cfgA.storeUrl = dirA.u8string();
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(cfgA).is_good());

    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(rawHandle, nullptr);

    // Re-applying the exact same config or plugin paths while a handle is alive is a valid no-op.
    EXPECT_TRUE(hipdnn_frontend::setCacheConfig(cfgA).is_good());
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
              HIPDNN_STATUS_SUCCESS);

    // Changing either while a handle exists is rejected with HIPDNN_STATUS_NOT_SUPPORTED.
    hipdnn_frontend::CacheConfig cfgB;
    cfgB.storeUrl = dirB.u8string();
    hipdnnCacheConfig_ext_t cCfgB{};
    cCfgB.structSize = sizeof(cCfgB);
    cCfgB.storeUrl = cfgB.storeUrl.c_str();
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&cCfgB), HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_NOT_SUPPORTED);

    // Once the handle is destroyed, swapping backends succeeds.
    ASSERT_EQ(hipdnnDestroy(rawHandle), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&cCfgB), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
}

} // namespace
