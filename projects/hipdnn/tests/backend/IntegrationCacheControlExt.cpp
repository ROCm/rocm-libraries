// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <HipdnnBackendCacheConfig.h>
#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/cache_api_version.h>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <array>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace
{

using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

class IntegrationCacheControlExt : public ::testing::Test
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
        hipdnnCacheConfig_ext_t def{};
        def.structSize = sizeof(def);
        (void)hipdnnSetCacheConfig_ext(&def);
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
    }

    std::filesystem::path makeTempDir()
    {
        std::random_device rd;
        _tempDir = std::filesystem::temp_directory_path()
                   / ("hipdnn_cache_c_api_" + std::to_string(rd()) + "_" + std::to_string(rd()));
        std::filesystem::create_directories(_tempDir);
        return _tempDir;
    }

    std::filesystem::path _tempDir;
};

TEST_F(IntegrationCacheControlExt, ValidatesPluginPathAndBackendInfoArguments)
{
    const char* validPath = "/tmp";
    const std::array<const char*, 2> withNull = {validPath, nullptr};
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(1, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(
                  withNull.size(), withNull.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(
        hipdnnSetCachePluginPaths_ext(0, nullptr, static_cast<hipdnnPluginLoadingMode_ext_t>(999)),
        HIPDNN_STATUS_BAD_PARAM);

    size_t count = 0;
    size_t maxLen = 0;
    EXPECT_EQ(hipdnnGetLoadedCachePluginPaths_ext(nullptr, nullptr, &maxLen),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnGetLoadedCachePluginPaths_ext(&count, nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    const auto root = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory().parent_path();
#if defined(_WIN32)
    const auto fixtureDir = root / "bin" / "test_plugins" / "cache_store_fixture";
#else
    std::error_code fixtureEc;
    const auto libFixture = root / "lib" / "test_plugins" / "cache_store_fixture";
    const auto lib64Fixture = root / "lib64" / "test_plugins" / "cache_store_fixture";
    const auto fixtureDir = (std::filesystem::is_directory(libFixture, fixtureEc) && !fixtureEc)
                                ? libFixture
                                : lib64Fixture;
#endif
    const auto fixtureStr = fixtureDir.u8string();
    const char* fixturePtr = fixtureStr.c_str();
    ASSERT_EQ(hipdnnSetCachePluginPaths_ext(1, &fixturePtr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnGetLoadedCachePluginPaths_ext(&count, nullptr, &maxLen), HIPDNN_STATUS_SUCCESS);
    ASSERT_GE(count, 1U);
    ASSERT_GT(maxLen, 1U);

    // Undersized count or string buffer and null element pointers are rejected.
    size_t tooFew = count - 1;
    std::vector<char> buf(maxLen, '\0');
    std::vector<char*> ptrs(count, buf.data());
    EXPECT_EQ(hipdnnGetLoadedCachePluginPaths_ext(&tooFew, ptrs.data(), &maxLen),
              HIPDNN_STATUS_BAD_PARAM);
    size_t tooShort = 1;
    size_t fullCount = count;
    EXPECT_EQ(hipdnnGetLoadedCachePluginPaths_ext(&fullCount, ptrs.data(), &tooShort),
              HIPDNN_STATUS_BAD_PARAM);
    ptrs[0] = nullptr;
    EXPECT_EQ(hipdnnGetLoadedCachePluginPaths_ext(&fullCount, ptrs.data(), &maxLen),
              HIPDNN_STATUS_BAD_PARAM);

    EXPECT_EQ(hipdnnGetCacheBackendCount_ext(nullptr), HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    size_t numBackends = 0;
    ASSERT_EQ(hipdnnGetCacheBackendCount_ext(&numBackends), HIPDNN_STATUS_SUCCESS);
    ASSERT_GE(numBackends, 2U);

    size_t sLen = 0;
    size_t nLen = 0;
    size_t pvLen = 0;
    size_t avLen = 0;
    // Out-of-range backendIndex -> BAD_PARAM.
    EXPECT_EQ(
        hipdnnGetCacheBackendInfo_ext(
            numBackends, nullptr, &sLen, nullptr, &nLen, nullptr, &pvLen, nullptr, &avLen, nullptr),
        HIPDNN_STATUS_BAD_PARAM);
    // Null required length pointer -> BAD_PARAM_NULL_POINTER.
    EXPECT_EQ(hipdnnGetCacheBackendInfo_ext(
                  0, nullptr, nullptr, nullptr, &nLen, nullptr, &pvLen, nullptr, &avLen, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    // Optional isBuiltIn == nullptr succeeds on both query and fill.
    ASSERT_EQ(hipdnnGetCacheBackendInfo_ext(
                  0, nullptr, &sLen, nullptr, &nLen, nullptr, &pvLen, nullptr, &avLen, nullptr),
              HIPDNN_STATUS_SUCCESS);
    std::vector<char> schemes(sLen);
    std::vector<char> name(nLen);
    std::vector<char> pver(pvLen);
    std::vector<char> aver(avLen);
    size_t shortSLen = 1;
    EXPECT_EQ(hipdnnGetCacheBackendInfo_ext(0,
                                            schemes.data(),
                                            &shortSLen,
                                            name.data(),
                                            &nLen,
                                            pver.data(),
                                            &pvLen,
                                            aver.data(),
                                            &avLen,
                                            nullptr),
              HIPDNN_STATUS_BAD_PARAM);
    ASSERT_EQ(hipdnnGetCacheBackendInfo_ext(0,
                                            schemes.data(),
                                            &sLen,
                                            name.data(),
                                            &nLen,
                                            pver.data(),
                                            &pvLen,
                                            aver.data(),
                                            &avLen,
                                            nullptr),
              HIPDNN_STATUS_SUCCESS);
    EXPECT_STREQ(schemes.data(), "file");
    EXPECT_STREQ(aver.data(), HIPDNN_CACHE_API_VERSION);
}

TEST_F(IntegrationCacheControlExt, ValidatesCacheConfigArgumentsAndCpuActiveHandleGuard)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearDir("HIPDNN_CACHE_DIR", "");

    EXPECT_EQ(hipdnnSetCacheConfig_ext(nullptr), HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    hipdnnCacheConfig_ext_t undersized{};
    undersized.structSize = sizeof(undersized) - 1;
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&undersized), HIPDNN_STATUS_BAD_PARAM);
    EXPECT_EQ(hipdnnGetCacheConfig_ext(&undersized, nullptr, nullptr, nullptr, nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t badScheme{};
    badScheme.structSize = sizeof(badScheme);
    badScheme.storeUrl = "123bad://bucket";
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&badScheme), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t emptyFileUrl{};
    emptyFileUrl.structSize = sizeof(emptyFileUrl);
    emptyFileUrl.storeUrl = "file://   ";
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&emptyFileUrl), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t unknownScheme{};
    unknownScheme.structSize = sizeof(unknownScheme);
    unknownScheme.storeUrl = "unloadedscheme://bucket";
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&unknownScheme), HIPDNN_STATUS_NOT_SUPPORTED);

    std::array<char, 4> buf{};
    EXPECT_EQ(hipdnnGetCacheConfig_ext(nullptr, buf.data(), nullptr, nullptr, nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnGetCacheConfig_ext(nullptr, nullptr, nullptr, buf.data(), nullptr, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    const auto dirA = makeTempDir() / "a";
    const auto dirB = _tempDir / "b";
    std::filesystem::create_directories(dirA);
    std::filesystem::create_directories(dirB);
    const auto dirAStr = dirA.u8string();
    const auto dirBStr = dirB.u8string();

    hipdnnCacheConfig_ext_t cfgA{};
    cfgA.structSize = sizeof(cfgA);
    cfgA.storeUrl = dirAStr.c_str();
    ASSERT_EQ(hipdnnSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);

    size_t schemeCap = 1;
    size_t urlCap = 1;
    EXPECT_EQ(
        hipdnnGetCacheConfig_ext(nullptr, buf.data(), &schemeCap, buf.data(), &urlCap, nullptr),
        HIPDNN_STATUS_BAD_PARAM);

    // Isolate engine plugins so hipdnnCreate succeeds on GPU-less hosts too.
    ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(handle, nullptr);

    // Identical settings succeed as a no-op while a handle is active; changes return NOT_SUPPORTED.
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
              HIPDNN_STATUS_SUCCESS);

    hipdnnCacheConfig_ext_t cfgB{};
    cfgB.structSize = sizeof(cfgB);
    cfgB.storeUrl = dirBStr.c_str();
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&cfgB), HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_NOT_SUPPORTED);

    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnSetCacheConfig_ext(&cfgB), HIPDNN_STATUS_SUCCESS);
}

} // namespace
