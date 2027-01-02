// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Cache.hpp>
#include <hipdnn_frontend/Handle.hpp>
#include <hipdnn_frontend/PluginPaths.hpp>
#include <hipdnn_plugin_sdk/cache_api_version.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#if defined(__linux__)
#include <cerrno>
#include <sys/statfs.h>
#endif

namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

std::filesystem::path cacheFixturePluginDir()
{
    const auto root = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory().parent_path();
#if defined(_WIN32)
    return root / "bin" / "test_plugins" / "cache_store_fixture";
#else
    std::error_code ec;
    auto libPath = root / "lib" / "test_plugins" / "cache_store_fixture";
    if(std::filesystem::is_directory(libPath, ec) && !ec)
    {
        return libPath;
    }
    auto lib64Path = root / "lib64" / "test_plugins" / "cache_store_fixture";
    if(std::filesystem::is_directory(lib64Path, ec) && !ec)
    {
        return lib64Path;
    }
    return libPath;
#endif
}

#if defined(__linux__)
bool isNodeLocalFilesystem(const std::filesystem::path& dir)
{
    std::error_code ec;
    if(!std::filesystem::is_directory(dir, ec) || ec)
    {
        return false;
    }
    struct statfs info
    {
    };
    int rc = -1;
    do
    {
        rc = ::statfs(dir.c_str(), &info);
    } while(rc != 0 && errno == EINTR);
    if(rc != 0)
    {
        return false;
    }
    switch(static_cast<uint32_t>(info.f_type))
    {
    case 0xEF53U: // ext2, ext3, ext4
    case 0x58465342U: // XFS
    case 0x9123683EU: // Btrfs
    case 0xF2F52010U: // F2FS
    case 0x2FC12FC1U: // ZFS
    case 0xCA451A4EU: // bcachefs
    case 0x794C7630U: // overlayfs
    case 0x01021994U: // tmpfs
    case 0x858458F6U: // ramfs
        return true;
    default:
        return false;
    }
}
#endif

std::filesystem::path selectScratchBase()
{
    auto defaultTmp = std::filesystem::temp_directory_path();
#if defined(__linux__)
    if(isNodeLocalFilesystem(defaultTmp))
    {
        return defaultTmp;
    }
    for(const char* candidate : {"/tmp", "/dev/shm"})
    {
        const std::filesystem::path candidatePath(candidate);
        if(isNodeLocalFilesystem(candidatePath))
        {
            return candidatePath;
        }
    }
#endif
    return defaultTmp;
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
        (void)hipdnn_frontend::setCachePluginPaths(
            std::vector<std::filesystem::path>{},
            hipdnn_frontend::PluginLoadingMode::MODE_ABSOLUTE);
        (void)hipdnn_frontend::setCachePluginPaths(
            std::vector<std::filesystem::path>{},
            hipdnn_frontend::PluginLoadingMode::MODE_ADDITIVE);
        (void)hipdnn_frontend::setEnginePluginPaths(
            std::vector<std::filesystem::path>{},
            hipdnn_frontend::PluginLoadingMode::MODE_ABSOLUTE);
        (void)hipdnn_frontend::setEnginePluginPaths(
            std::vector<std::filesystem::path>{},
            hipdnn_frontend::PluginLoadingMode::MODE_ADDITIVE);
        (void)hipdnn_frontend::resetCacheConfig();
    }

    std::filesystem::path makeTempDir()
    {
        std::random_device rd;
        const auto suffix
            = "hipdnn_cache_api_test_" + std::to_string(rd()) + "_" + std::to_string(rd());
        std::error_code ec;
        _tempDir = selectScratchBase() / suffix;
        std::filesystem::create_directories(_tempDir, ec);
        if(ec)
        {
            _tempDir = std::filesystem::temp_directory_path() / suffix;
            std::filesystem::create_directories(_tempDir);
        }
        return _tempDir;
    }

    std::filesystem::path _tempDir;
};

TEST_F(IntegrationCacheControlApi, BuiltInFileBackendIsDefaultAndAlwaysListedFirst)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearMaxSize("HIPDNN_CACHE_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter clearMaxEntries("HIPDNN_CACHE_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearNamespaces("HIPDNN_CACHE_NAMESPACES", "");
    const ScopedEnvironmentVariableSetter clearExact("HIPDNN_DISABLE_EXACT_ENGINE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearSharedL1("HIPDNN_CACHE_SHARED_L1", "");
    const ScopedEnvironmentVariableSetter clearSalt("HIPDNN_CACHE_SALT", "");
    const ScopedEnvironmentVariableSetter clearL0Size("HIPDNN_CACHE_L0_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter clearL0Entries("HIPDNN_CACHE_L0_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearPinnedSize("HIPDNN_CACHE_MAX_PINNED_SIZE", "");
    const ScopedEnvironmentVariableSetter clearPinnedEntries("HIPDNN_CACHE_MAX_PINNED_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearRecordSize("HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter clearCodeSize("HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter clearFreeFloor("HIPDNN_CACHE_MIN_FREE_PERCENT", "");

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
    EXPECT_FALSE(backends[0].pluginVersion.empty());
    EXPECT_EQ(backends[0].apiVersion, HIPDNN_CACHE_API_VERSION);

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
            EXPECT_EQ(backend.pluginVersion, "1.0.0");
            EXPECT_EQ(backend.apiVersion, HIPDNN_CACHE_API_VERSION);
        }
    }
    EXPECT_TRUE(foundAlias);

    // Selecting an unregistered scheme fails with NOT_SUPPORTED.
    hipdnn_frontend::CacheConfig unknownCfg;
    unknownCfg.storeUrl = "nosuchscheme://bucket";
    EXPECT_TRUE(hipdnn_frontend::setCacheConfig(unknownCfg).is_bad());

    // Selecting the loaded plugin's scheme succeeds and redacts credentials on readback.
    hipdnn_frontend::CacheConfig pluginCfg;
    pluginCfg.storeUrl = "testmem-alias://alice:topsecret@fixture-host/jit-bucket"
                         "?pass%77ord=querysecret&mode=read";
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(pluginCfg).is_good());

    const auto [effective, getErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(getErr.is_good()) << getErr.get_message();
    EXPECT_EQ(effective.activeScheme, "testmem-alias");
    EXPECT_EQ(effective.storeUrl.find("topsecret"), std::string::npos) << effective.storeUrl;
    EXPECT_EQ(effective.storeUrl.find("querysecret"), std::string::npos);
    EXPECT_NE(effective.storeUrl.find("mode=read"), std::string::npos);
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
    const ScopedEnvironmentVariableSetter allowSharedL1("HIPDNN_CACHE_SHARED_L1", "1");
    const ScopedEnvironmentVariableSetter setEnvDir("HIPDNN_CACHE_DIR", envDir.u8string());

    const auto [effective, err] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    EXPECT_TRUE(effective.overriddenByEnv);
    EXPECT_EQ(effective.activeScheme, "file");
    EXPECT_NE(effective.storeUrl.find(envDir.filename().u8string()), std::string::npos)
        << effective.storeUrl;
}

TEST_F(IntegrationCacheControlApi, TildeExpansionTrimmedStoreUrlAndDisabledUnloadedScheme)
{
    const auto fakeHome = makeTempDir() / "home";
    const auto paddedEnvDir = _tempDir / "padded_env";
    std::filesystem::create_directories(fakeHome);
    std::filesystem::create_directories(paddedEnvDir);

#if defined(_WIN32)
    const ScopedEnvironmentVariableSetter setHome("USERPROFILE", fakeHome.u8string());
#else
    const ScopedEnvironmentVariableSetter setHome("HOME", fakeHome.u8string());
#endif
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearCacheDir("HIPDNN_CACHE_DIR", "");
    const ScopedEnvironmentVariableSetter clearMaxSize("HIPDNN_CACHE_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter clearMaxEntries("HIPDNN_CACHE_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearNamespaces("HIPDNN_CACHE_NAMESPACES", "");
    const ScopedEnvironmentVariableSetter clearExact("HIPDNN_DISABLE_EXACT_ENGINE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearSharedL1("HIPDNN_CACHE_SHARED_L1", "");
    const ScopedEnvironmentVariableSetter clearSalt("HIPDNN_CACHE_SALT", "");
    const ScopedEnvironmentVariableSetter clearL0Size("HIPDNN_CACHE_L0_MAX_SIZE", "");
    const ScopedEnvironmentVariableSetter clearL0Entries("HIPDNN_CACHE_L0_MAX_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearPinnedSize("HIPDNN_CACHE_MAX_PINNED_SIZE", "");
    const ScopedEnvironmentVariableSetter clearPinnedEntries("HIPDNN_CACHE_MAX_PINNED_ENTRIES", "");
    const ScopedEnvironmentVariableSetter clearRecordSize("HIPDNN_CACHE_MAX_RECORD_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter clearCodeSize("HIPDNN_CACHE_MAX_CODE_ENTRY_SIZE", "");
    const ScopedEnvironmentVariableSetter clearFreeFloor("HIPDNN_CACHE_MIN_FREE_PERCENT", "");

    // Disabling persistence succeeds even when storeUrl still names an unloaded plugin scheme.
    hipdnn_frontend::CacheConfig disabledCfg;
    disabledCfg.persistenceDisabled = true;
    disabledCfg.storeUrl = "nosuchscheme://bucket";
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(disabledCfg).is_good());
    const auto [disabledEff, disabledErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(disabledErr.is_good()) << disabledErr.get_message();
    EXPECT_TRUE(disabledEff.persistenceDisabled);
    EXPECT_TRUE(disabledEff.activeScheme.empty());
    EXPECT_FALSE(disabledEff.overriddenByEnv);

    // Programmatic persistenceDisabled = true with empty storeUrl disables persistence cleanly,
    // and resetCacheConfig() restores built-in file persistence.
    hipdnn_frontend::CacheConfig pureDisableCfg;
    pureDisableCfg.persistenceDisabled = true;
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(pureDisableCfg).is_good());
    const auto [pureDisEff, pureDisErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(pureDisErr.is_good()) << pureDisErr.get_message();
    EXPECT_TRUE(pureDisEff.persistenceDisabled);
    EXPECT_TRUE(pureDisEff.activeScheme.empty());
    EXPECT_TRUE(pureDisEff.storeUrl.empty());
    EXPECT_FALSE(pureDisEff.overriddenByEnv);
    // HIPDNN_CACHE_DIR and HIPDNN_CACHE_STORE_URL (incl. RFC 8089 file://localhost/)
    // override programmatic persistenceDisabled = true unless HIPDNN_DISABLE_CACHE=1 is set.
    {
        const ScopedEnvironmentVariableSetter envDir("HIPDNN_CACHE_DIR", paddedEnvDir.u8string());
        const auto [envWinsEff, envWinsErr] = hipdnn_frontend::getCacheConfig();
        ASSERT_TRUE(envWinsErr.is_good()) << envWinsErr.get_message();
        EXPECT_FALSE(envWinsEff.persistenceDisabled);
        EXPECT_TRUE(envWinsEff.overriddenByEnv);
        EXPECT_EQ(envWinsEff.activeScheme, "file");
        EXPECT_NE(envWinsEff.storeUrl.find("padded_env"), std::string::npos) << envWinsEff.storeUrl;
    }
    {
        const auto paddedStr = paddedEnvDir.u8string();
        const auto localhostUrl = std::string("file://localhost")
                                  + (!paddedStr.empty() && paddedStr.front() == '/' ? "" : "/")
                                  + paddedStr;
        const ScopedEnvironmentVariableSetter envLocalhost("HIPDNN_CACHE_STORE_URL", localhostUrl);
        const auto [lhEff, lhErr] = hipdnn_frontend::getCacheConfig();
        ASSERT_TRUE(lhErr.is_good()) << lhErr.get_message();
        EXPECT_FALSE(lhEff.persistenceDisabled);
        EXPECT_TRUE(lhEff.overriddenByEnv);
        EXPECT_EQ(lhEff.activeScheme, "file");
        EXPECT_NE(lhEff.storeUrl.find("padded_env"), std::string::npos) << lhEff.storeUrl;
    }
    ASSERT_TRUE(hipdnn_frontend::resetCacheConfig().is_good());
    const auto [resetEff, resetErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(resetErr.is_good()) << resetErr.get_message();
    EXPECT_FALSE(resetEff.persistenceDisabled);
    EXPECT_EQ(resetEff.activeScheme, "file");

    // Leading '~' in programmatic storeUrl expands against HOME/USERPROFILE.
    hipdnn_frontend::CacheConfig tildeCfg;
    tildeCfg.storeUrl = "~/expanded_cache";
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(tildeCfg).is_good());
    const auto [tildeEff, tildeErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(tildeErr.is_good()) << tildeErr.get_message();
    EXPECT_EQ(tildeEff.activeScheme, "file");
    EXPECT_EQ(tildeEff.storeUrl.find("file://~"), std::string::npos) << tildeEff.storeUrl;
    EXPECT_NE(tildeEff.storeUrl.find("expanded_cache"), std::string::npos) << tildeEff.storeUrl;

    // Whitespace-padded HIPDNN_CACHE_STORE_URL is trimmed rather than dropping persistence.
    const ScopedEnvironmentVariableSetter setPaddedUrl(
        "HIPDNN_CACHE_STORE_URL", "  file://" + paddedEnvDir.u8string() + "  ");
    const auto [paddedEff, paddedErr] = hipdnn_frontend::getCacheConfig();
    ASSERT_TRUE(paddedErr.is_good()) << paddedErr.get_message();
    EXPECT_TRUE(paddedEff.overriddenByEnv);
    EXPECT_EQ(paddedEff.activeScheme, "file");
    EXPECT_NE(paddedEff.storeUrl.find("padded_env"), std::string::npos) << paddedEff.storeUrl;
}

TEST_F(IntegrationCacheControlApi, ActiveHandleBlocksMutatingPluginPathsOrCacheConfigUntilDestroyed)
{
    // Isolate engine plugins so handle creation stays host-only on GPU-less hosts
    // (main.cpp already configures the CPU-only test heuristic plugin).
    ASSERT_TRUE(
        hipdnn_frontend::setEnginePluginPaths(std::vector<std::filesystem::path>{},
                                              hipdnn_frontend::PluginLoadingMode::MODE_ABSOLUTE)
            .is_good());

    const auto dirA = makeTempDir() / "a";
    const auto dirB = _tempDir / "b";
    std::filesystem::create_directories(dirA);
    std::filesystem::create_directories(dirB);

    hipdnn_frontend::CacheConfig cfgA;
    cfgA.storeUrl = dirA.u8string();
    ASSERT_TRUE(hipdnn_frontend::setCacheConfig(cfgA).is_good());

    const auto backend = hipdnn_frontend::detail::hipdnnBackend();
    auto [handle, handleErr] = hipdnn_frontend::createHipdnnHandle();
    ASSERT_TRUE(handleErr.is_good()) << handleErr.get_message();
    ASSERT_NE(handle, nullptr);

    // Re-applying the exact same config or plugin paths while a handle is alive is a valid no-op.
    EXPECT_TRUE(hipdnn_frontend::setCacheConfig(cfgA).is_good());
    EXPECT_EQ(backend->setCachePluginPathsExt(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
              HIPDNN_STATUS_SUCCESS);

    // Changing either while a handle exists is rejected with HIPDNN_STATUS_NOT_SUPPORTED.
    hipdnn_frontend::CacheConfig cfgB;
    cfgB.storeUrl = dirB.u8string();
    hipdnnCacheConfig_ext_t cCfgB{};
    cCfgB.structSize = sizeof(cCfgB);
    cCfgB.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    cCfgB.storeUrl = cfgB.storeUrl.c_str();
    EXPECT_EQ(backend->setCacheConfigExt(&cCfgB), HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(backend->setCachePluginPathsExt(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_NOT_SUPPORTED);

    // Once the handle is destroyed, swapping backends succeeds.
    handle.reset();
    EXPECT_EQ(backend->setCacheConfigExt(&cCfgB), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(backend->setCachePluginPathsExt(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
}

} // namespace
