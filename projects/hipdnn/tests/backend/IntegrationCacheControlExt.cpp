// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <HipdnnBackendCacheConfig.h>
#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/cache_api_version.h>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{

using hipdnn_test_sdk::utilities::IsolatedLogRecorder;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;
using ScopedHandle
    = std::unique_ptr<std::remove_pointer_t<hipdnnHandle_t>, decltype(&hipdnnDestroy)>;

constexpr uint8_t K_SENTINEL_BYTE = 0xA5U;

template <typename T>
struct SimulatedV2Buffer
{
    T v1{};
    std::array<uint8_t, 32> trailing{};
};

static_assert(sizeof(SimulatedV2Buffer<hipdnnCacheConfig_ext_t>)
              == sizeof(hipdnnCacheConfig_ext_t) + 32);
static_assert(sizeof(SimulatedV2Buffer<hipdnnEffectiveCacheConfig_ext_t>)
              == sizeof(hipdnnEffectiveCacheConfig_ext_t) + 32);
static_assert(sizeof(SimulatedV2Buffer<hipdnnCacheBackendInfo_ext_t>)
              == sizeof(hipdnnCacheBackendInfo_ext_t) + 32);

bool trailingBytesUntouched(const std::array<uint8_t, 32>& trailing)
{
    return std::all_of(
        trailing.begin(), trailing.end(), [](uint8_t b) { return b == K_SENTINEL_BYTE; });
}

std::filesystem::path cacheFixturePluginDir()
{
    const auto root = hipdnn_data_sdk::utilities::getCurrentExecutableDirectory().parent_path();
#if defined(_WIN32)
    return root / "bin" / "test_plugins" / "cache_store_fixture";
#else
    std::error_code fixtureEc;
    const auto libFixture = root / "lib" / "test_plugins" / "cache_store_fixture";
    const auto lib64Fixture = root / "lib64" / "test_plugins" / "cache_store_fixture";
    return (std::filesystem::is_directory(libFixture, fixtureEc) && !fixtureEc) ? libFixture
                                                                                : lib64Fixture;
#endif
}

struct ScopedUserLogCallback
{
    hipdnnSeverity_t savedLevel;
    hipdnnUserLogCallback_t callback;
    void* token;
    ~ScopedUserLogCallback()
    {
        (void)hipdnnSetUserLogCallback_ext(
            callback, HIPDNN_SEV_OFF, HIPDNN_LOG_CALLBACK_SYNC, token);
        (void)hipdnnBackendSetGlobalLogLevel_ext(savedLevel);
    }
};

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
        (void)hipdnnBackendSetCacheConfig_ext(&def);
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
        (void)hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
        (void)hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE);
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

    const auto fixtureDir = cacheFixturePluginDir();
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

    EXPECT_EQ(hipdnnBackendGetCacheBackendCount_ext(nullptr), HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    size_t numBackends = 0;
    ASSERT_EQ(hipdnnBackendGetCacheBackendCount_ext(&numBackends), HIPDNN_STATUS_SUCCESS);
    ASSERT_GE(numBackends, 2U);

    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, nullptr),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    hipdnnCacheBackendInfo_ext_t undersizedInfo{};
    undersizedInfo.structSize = HIPDNN_CACHE_BACKEND_INFO_EXT_V1_SIZE - 1;
    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &undersizedInfo), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheBackendInfo_ext_t nonZeroReserved{};
    nonZeroReserved.structSize = sizeof(nonZeroReserved);
    nonZeroReserved.reserved = 1;
    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &nonZeroReserved), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheBackendInfo_ext_t outOfRange{};
    outOfRange.structSize = sizeof(outOfRange);
    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(numBackends, &outOfRange),
              HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheBackendInfo_ext_t nullBufNonZeroLen{};
    nullBufNonZeroLen.structSize = sizeof(nullBufNonZeroLen);
    nullBufNonZeroLen.schemesBufLen = 8;
    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &nullBufNonZeroLen),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    // Two-call query + fill reusing the exact same struct instance, plus insufficient-size check.
    hipdnnCacheBackendInfo_ext_t info{};
    info.structSize = sizeof(info);
    ASSERT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &info), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(info.structSize, sizeof(info));
    EXPECT_EQ(info.isBuiltIn, 1);
    EXPECT_EQ(info.schemeCount, 1U);
    ASSERT_EQ(info.schemesBufLen, 5U);

    std::vector<char> schemes(info.schemesBufLen);
    std::vector<char> name(info.pluginNameLen);
    std::vector<char> pver(info.pluginVersionLen);
    std::vector<char> aver(info.apiVersionLen);
    info.schemes = schemes.data();
    info.schemesBufLen = 1;
    info.pluginName = name.data();
    info.pluginVersion = pver.data();
    info.apiVersion = aver.data();
    EXPECT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &info),
              HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
    EXPECT_EQ(info.schemesBufLen, schemes.size());

    ASSERT_EQ(hipdnnBackendGetCacheBackendInfo_ext(0, &info), HIPDNN_STATUS_SUCCESS);
    EXPECT_STREQ(schemes.data(), "file");
    EXPECT_STREQ(aver.data(), HIPDNN_CACHE_API_VERSION);

    // Simulated v2 caller: larger structSize clamps to sizeof(T) and leaves trailing bytes intact.
    SimulatedV2Buffer<hipdnnCacheBackendInfo_ext_t> v2Info{};
    v2Info.trailing.fill(K_SENTINEL_BYTE);
    v2Info.v1.structSize = sizeof(v2Info);
    ASSERT_EQ(hipdnnBackendGetCacheBackendInfo_ext(1, &v2Info.v1), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(v2Info.v1.structSize, sizeof(hipdnnCacheBackendInfo_ext_t));
    EXPECT_EQ(v2Info.v1.isBuiltIn, 0);
    EXPECT_GE(v2Info.v1.schemeCount, 1U);
    EXPECT_TRUE(trailingBytesUntouched(v2Info.trailing));

    std::vector<char> pluginSchemes(v2Info.v1.schemesBufLen);
    std::vector<char> pluginName(v2Info.v1.pluginNameLen);
    std::vector<char> pluginVer(v2Info.v1.pluginVersionLen);
    std::vector<char> pluginApiVer(v2Info.v1.apiVersionLen);
    v2Info.v1.schemes = pluginSchemes.data();
    v2Info.v1.pluginName = pluginName.data();
    v2Info.v1.pluginVersion = pluginVer.data();
    v2Info.v1.apiVersion = pluginApiVer.data();
    ASSERT_EQ(hipdnnBackendGetCacheBackendInfo_ext(1, &v2Info.v1), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(trailingBytesUntouched(v2Info.trailing));
}

TEST_F(IntegrationCacheControlExt, ValidatesCacheConfigArgumentsAndCpuActiveHandleGuard)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearDir("HIPDNN_CACHE_DIR", "");
    const ScopedEnvironmentVariableSetter allowSharedL1("HIPDNN_CACHE_SHARED_L1", "1");

    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(nullptr), HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);
    EXPECT_EQ(hipdnnBackendGetCacheConfig_ext(nullptr), HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    hipdnnCacheConfig_ext_t undersizedSet{};
    undersizedSet.structSize = HIPDNN_CACHE_CONFIG_EXT_V1_SIZE - 1;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&undersizedSet), HIPDNN_STATUS_BAD_PARAM);

    hipdnnEffectiveCacheConfig_ext_t undersizedGet{};
    undersizedGet.structSize = HIPDNN_EFFECTIVE_CACHE_CONFIG_EXT_V1_SIZE - 1;
    EXPECT_EQ(hipdnnBackendGetCacheConfig_ext(&undersizedGet), HIPDNN_STATUS_BAD_PARAM);

    // Presence flag and reserved field validation.
    hipdnnCacheConfig_ext_t missingDisableFlag{};
    missingDisableFlag.structSize = sizeof(missingDisableFlag);
    missingDisableFlag.persistenceDisabled = 1;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&missingDisableFlag), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t missingUrlFlag{};
    missingUrlFlag.structSize = sizeof(missingUrlFlag);
    missingUrlFlag.storeUrl = "/tmp";
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&missingUrlFlag), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t missingSizeFlag{};
    missingSizeFlag.structSize = sizeof(missingSizeFlag);
    missingSizeFlag.maxSizeBytes = 1024;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&missingSizeFlag), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t missingEntriesFlag{};
    missingEntriesFlag.structSize = sizeof(missingEntriesFlag);
    missingEntriesFlag.maxEntries = 16;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&missingEntriesFlag), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t zeroMaxSize{};
    zeroMaxSize.structSize = sizeof(zeroMaxSize);
    zeroMaxSize.flags = HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES;
    zeroMaxSize.maxSizeBytes = 0;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&zeroMaxSize), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t zeroMaxEntries{};
    zeroMaxEntries.structSize = sizeof(zeroMaxEntries);
    zeroMaxEntries.flags = HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES;
    zeroMaxEntries.maxEntries = 0;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&zeroMaxEntries), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t unknownFlag{};
    unknownFlag.structSize = sizeof(unknownFlag);
    unknownFlag.flags = (UINT64_C(1) << 63);
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&unknownFlag), HIPDNN_STATUS_NOT_SUPPORTED);

    hipdnnCacheConfig_ext_t nonZeroReserved{};
    nonZeroReserved.structSize = sizeof(nonZeroReserved);
    nonZeroReserved.reserved = 1;
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&nonZeroReserved), HIPDNN_STATUS_BAD_PARAM);

    SimulatedV2Buffer<hipdnnCacheConfig_ext_t> v2Set{};
    v2Set.trailing.fill(K_SENTINEL_BYTE);
    v2Set.v1.structSize = sizeof(v2Set);
    ASSERT_EQ(hipdnnBackendSetCacheConfig_ext(&v2Set.v1), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(trailingBytesUntouched(v2Set.trailing));

    hipdnnCacheConfig_ext_t badScheme{};
    badScheme.structSize = sizeof(badScheme);
    badScheme.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    badScheme.storeUrl = "123bad://bucket";
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&badScheme), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t emptyFileUrl{};
    emptyFileUrl.structSize = sizeof(emptyFileUrl);
    emptyFileUrl.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    emptyFileUrl.storeUrl = "file://   ";
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&emptyFileUrl), HIPDNN_STATUS_BAD_PARAM);

    hipdnnCacheConfig_ext_t unknownScheme{};
    unknownScheme.structSize = sizeof(unknownScheme);
    unknownScheme.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    unknownScheme.storeUrl = "unloadedscheme://bucket";
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&unknownScheme), HIPDNN_STATUS_NOT_SUPPORTED);

    hipdnnEffectiveCacheConfig_ext_t nullSchemeNonZeroLen{};
    nullSchemeNonZeroLen.structSize = sizeof(nullSchemeNonZeroLen);
    nullSchemeNonZeroLen.activeSchemeLen = 4;
    EXPECT_EQ(hipdnnBackendGetCacheConfig_ext(&nullSchemeNonZeroLen),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    hipdnnEffectiveCacheConfig_ext_t nullUrlNonZeroLen{};
    nullUrlNonZeroLen.structSize = sizeof(nullUrlNonZeroLen);
    nullUrlNonZeroLen.effectiveStoreUrlLen = 4;
    EXPECT_EQ(hipdnnBackendGetCacheConfig_ext(&nullUrlNonZeroLen),
              HIPDNN_STATUS_BAD_PARAM_NULL_POINTER);

    const auto dirA = makeTempDir() / "a";
    const auto dirB = _tempDir / "b";
    std::filesystem::create_directories(dirA);
    std::filesystem::create_directories(dirB);
    const auto dirAStr = dirA.u8string();
    const auto dirBStr = dirB.u8string();

    hipdnnCacheConfig_ext_t cfgA{};
    cfgA.structSize = sizeof(cfgA);
    cfgA.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL | HIPDNN_CACHE_CONFIG_HAS_MAX_SIZE_BYTES
                 | HIPDNN_CACHE_CONFIG_HAS_MAX_ENTRIES;
    cfgA.storeUrl = dirAStr.c_str();
    cfgA.maxSizeBytes = 32ULL << 20U;
    cfgA.maxEntries = 512;
    ASSERT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);

    std::array<char, 4> shortBuf{};
    hipdnnEffectiveCacheConfig_ext_t tooSmallGet{};
    tooSmallGet.structSize = sizeof(tooSmallGet);
    tooSmallGet.activeScheme = shortBuf.data();
    tooSmallGet.activeSchemeLen = 1;
    tooSmallGet.effectiveStoreUrl = shortBuf.data();
    tooSmallGet.effectiveStoreUrlLen = 1;
    EXPECT_EQ(hipdnnBackendGetCacheConfig_ext(&tooSmallGet),
              HIPDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT);
    EXPECT_GT(tooSmallGet.activeSchemeLen, 1U);
    EXPECT_GT(tooSmallGet.effectiveStoreUrlLen, 1U);

    // Two-call query + fill reusing the exact same simulated v2 struct instance.
    SimulatedV2Buffer<hipdnnEffectiveCacheConfig_ext_t> v2Get{};
    v2Get.trailing.fill(K_SENTINEL_BYTE);
    v2Get.v1.structSize = sizeof(v2Get);
    ASSERT_EQ(hipdnnBackendGetCacheConfig_ext(&v2Get.v1), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(v2Get.v1.structSize, sizeof(hipdnnEffectiveCacheConfig_ext_t));
    EXPECT_EQ(v2Get.v1.flags, HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS);
    EXPECT_EQ(v2Get.v1.persistenceDisabled, 0);
    EXPECT_EQ(v2Get.v1.overriddenByEnv, 1);
    EXPECT_EQ(v2Get.v1.maxSizeBytes, cfgA.maxSizeBytes);
    EXPECT_EQ(v2Get.v1.maxEntries, cfgA.maxEntries);
    EXPECT_TRUE(trailingBytesUntouched(v2Get.trailing));

    std::vector<char> schemeOut(v2Get.v1.activeSchemeLen);
    std::vector<char> urlOut(v2Get.v1.effectiveStoreUrlLen);
    v2Get.v1.activeScheme = schemeOut.data();
    v2Get.v1.effectiveStoreUrl = urlOut.data();
    ASSERT_EQ(hipdnnBackendGetCacheConfig_ext(&v2Get.v1), HIPDNN_STATUS_SUCCESS);
    EXPECT_STREQ(schemeOut.data(), "file");
    EXPECT_NE(std::string(urlOut.data()).find("file://"), std::string::npos);
    EXPECT_TRUE(trailingBytesUntouched(v2Get.trailing));

    // Isolate engine and heuristic plugins so hipdnnCreate succeeds on GPU-less hosts too.
    ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
    hipdnnHandle_t rawHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&rawHandle), HIPDNN_STATUS_SUCCESS);
    ScopedHandle scopedHandle(rawHandle, &hipdnnDestroy);
    ASSERT_NE(scopedHandle, nullptr);

    // Identical settings succeed as a no-op while a handle is active; changes return NOT_SUPPORTED.
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
              HIPDNN_STATUS_SUCCESS);

    hipdnnCacheConfig_ext_t cfgB{};
    cfgB.structSize = sizeof(cfgB);
    cfgB.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    cfgB.storeUrl = dirBStr.c_str();
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgB), HIPDNN_STATUS_NOT_SUPPORTED);
    EXPECT_EQ(hipdnnSetCachePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_NOT_SUPPORTED);

    scopedHandle.reset();
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgB), HIPDNN_STATUS_SUCCESS);
}

TEST_F(IntegrationCacheControlExt, DuplicateSchemeWarningCanReenterBackendCount)
{
    // A fresh path set triggers discovery regardless of which tests populated the singleton.
    const auto fixture = cacheFixturePluginDir().u8string();
    const auto empty = makeTempDir().u8string();
    const std::array<const char*, 2> paths = {fixture.c_str(), empty.c_str()};
    ASSERT_EQ(
        hipdnnSetCachePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);

    struct CallbackState
    {
        size_t warnings = 0;
        size_t count = 0;
        hipdnnStatus_t status = HIPDNN_STATUS_INTERNAL_ERROR;
    } state;
    const hipdnnUserLogCallback_t callback =
        [](void* token, hipdnnSeverity_t level, const char* msg) {
            if(level == HIPDNN_SEV_WARN && std::strstr(msg, "skipping duplicate scheme") != nullptr)
            {
                auto& nested = *static_cast<CallbackState*>(token);
                if(++nested.warnings == 1)
                {
                    nested.status = hipdnnBackendGetCacheBackendCount_ext(&nested.count);
                }
            }
        };
    hipdnnSeverity_t originalLevel = HIPDNN_SEV_OFF;
    ASSERT_EQ(hipdnnBackendGetGlobalLogLevel_ext(&originalLevel), HIPDNN_STATUS_SUCCESS);
    const ScopedUserLogCallback cleanup{originalLevel, callback, &state};
    ASSERT_EQ(
        hipdnnSetUserLogCallback_ext(callback, HIPDNN_SEV_WARN, HIPDNN_LOG_CALLBACK_SYNC, &state),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_WARN), HIPDNN_STATUS_SUCCESS);

    size_t count = 0;
    auto worker = std::async(std::launch::async, hipdnnBackendGetCacheBackendCount_ext, &count);
    if(worker.wait_for(std::chrono::seconds(10)) == std::future_status::timeout)
    {
        // A deadlocked callback cannot be joined, even by the future's destructor.
        std::fprintf(stderr, "FAILED: synchronous cache discovery callback did not return\n");
        std::fflush(nullptr);
        std::_Exit(EXIT_FAILURE);
    }
    ASSERT_EQ(worker.get(), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(count, 3U); // Built-in file store plus both fixture plugins.
    EXPECT_EQ(state.warnings, 1U);
    EXPECT_EQ(state.status, HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(state.count, count);
}

TEST_F(IntegrationCacheControlExt, GetCacheConfigDoesNotQueryStoreUsage)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearDir("HIPDNN_CACHE_DIR", "");

    hipdnnSeverity_t originalLevel = HIPDNN_SEV_OFF;
    ASSERT_EQ(hipdnnBackendGetGlobalLogLevel_ext(&originalLevel), HIPDNN_STATUS_SUCCESS);

    const ScopedUserLogCallback logCleanup{
        originalLevel, IsolatedLogRecorder::getIsolatedUserRecordingCallback(), this};

    ASSERT_EQ(hipdnnSetUserLogCallback_ext(IsolatedLogRecorder::getIsolatedUserRecordingCallback(),
                                           HIPDNN_SEV_INFO,
                                           HIPDNN_LOG_CALLBACK_SYNC,
                                           this),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnBackendSetGlobalLogLevel_ext(HIPDNN_SEV_INFO), HIPDNN_STATUS_SUCCESS);
    const auto recorder = IsolatedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const auto fixtureDir = cacheFixturePluginDir();
    const auto fixtureStr = fixtureDir.u8string();
    const char* fixturePtr = fixtureStr.c_str();
    ASSERT_EQ(hipdnnSetCachePluginPaths_ext(1, &fixturePtr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);

    hipdnnCacheConfig_ext_t cfg{};
    cfg.structSize = sizeof(cfg);
    cfg.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    cfg.storeUrl = "testmem://config-query-no-usage";
    ASSERT_EQ(hipdnnBackendSetCacheConfig_ext(&cfg), HIPDNN_STATUS_SUCCESS);

    hipdnnEffectiveCacheConfig_ext_t effective{};
    effective.structSize = sizeof(effective);
    ASSERT_EQ(hipdnnBackendGetCacheConfig_ext(&effective), HIPDNN_STATUS_SUCCESS);

    std::vector<char> schemeBuf(effective.activeSchemeLen);
    std::vector<char> urlBuf(effective.effectiveStoreUrlLen);
    effective.activeScheme = schemeBuf.data();
    effective.effectiveStoreUrl = urlBuf.data();
    ASSERT_EQ(hipdnnBackendGetCacheConfig_ext(&effective), HIPDNN_STATUS_SUCCESS);
    EXPECT_STREQ(schemeBuf.data(), "testmem");

    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO, "opening fixture cache store: testmem://config-query-no-usage"))
        << recorder.getRecordedLogsAsString();
    EXPECT_FALSE(recorder.hasLogContaining("querying fixture cache store usage"))
        << recorder.getRecordedLogsAsString();
}

TEST_F(IntegrationCacheControlExt, ConcurrentHandleLifecycleAndSetCacheConfigSerializeCleanly)
{
    const ScopedEnvironmentVariableSetter clearDisable("HIPDNN_DISABLE_CACHE", "");
    const ScopedEnvironmentVariableSetter clearStoreUrl("HIPDNN_CACHE_STORE_URL", "");
    const ScopedEnvironmentVariableSetter clearDir("HIPDNN_CACHE_DIR", "");
    const ScopedEnvironmentVariableSetter allowSharedL1("HIPDNN_CACHE_SHARED_L1", "1");

    ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
              HIPDNN_STATUS_SUCCESS);

    const auto dirA = makeTempDir() / "race_a";
    const auto dirB = _tempDir / "race_b";
    std::filesystem::create_directories(dirA);
    std::filesystem::create_directories(dirB);
    const auto dirAStr = dirA.u8string();
    const auto dirBStr = dirB.u8string();

    hipdnnCacheConfig_ext_t cfgA{};
    cfgA.structSize = sizeof(cfgA);
    cfgA.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    cfgA.storeUrl = dirAStr.c_str();

    hipdnnCacheConfig_ext_t cfgB{};
    cfgB.structSize = sizeof(cfgB);
    cfgB.flags = HIPDNN_CACHE_CONFIG_HAS_STORE_URL;
    cfgB.storeUrl = dirBStr.c_str();

    ASSERT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);

    constexpr size_t K_HANDLE_THREADS = 4;
    constexpr size_t K_ITERATIONS = 48;

    std::atomic<bool> start{false};
    std::atomic<bool> handlesDone{false};
    std::atomic<size_t> handleFailures{0};
    std::atomic<size_t> configUnexpectedStatuses{0};

    std::vector<std::thread> workers;
    workers.reserve(K_HANDLE_THREADS);
    for(size_t t = 0; t < K_HANDLE_THREADS; ++t)
    {
        workers.emplace_back([&]() {
            while(!start.load(std::memory_order_acquire))
            {
                std::this_thread::yield();
            }
            for(size_t i = 0; i < K_ITERATIONS; ++i)
            {
                hipdnnHandle_t raw = nullptr;
                if(hipdnnCreate(&raw) != HIPDNN_STATUS_SUCCESS || raw == nullptr)
                {
                    handleFailures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                ScopedHandle guarded(raw, &hipdnnDestroy);
                guarded.reset();
            }
        });
    }

    std::thread configMutator([&]() {
        while(!start.load(std::memory_order_acquire))
        {
            std::this_thread::yield();
        }
        size_t step = 0;
        while(!handlesDone.load(std::memory_order_acquire))
        {
            const auto* target = (step++ % 2 == 0) ? &cfgB : &cfgA;
            const auto status = hipdnnBackendSetCacheConfig_ext(target);
            if(status != HIPDNN_STATUS_SUCCESS && status != HIPDNN_STATUS_NOT_SUPPORTED)
            {
                configUnexpectedStatuses.fetch_add(1, std::memory_order_relaxed);
            }
            std::this_thread::yield();
        }
    });

    start.store(true, std::memory_order_release);
    for(auto& worker : workers)
    {
        worker.join();
    }
    handlesDone.store(true, std::memory_order_release);
    configMutator.join();

    EXPECT_EQ(handleFailures.load(), 0U);
    EXPECT_EQ(configUnexpectedStatuses.load(), 0U);
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgA), HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnBackendSetCacheConfig_ext(&cfgB), HIPDNN_STATUS_SUCCESS);
}

} // namespace
