// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/StringUtil.hpp>
#include <hipdnn_frontend/Cache.hpp>
#include <hipdnn_frontend/PluginPaths.hpp>

#include "fake_backend/MockHipdnnBackend.hpp"

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::detail;
using namespace ::testing;

namespace
{

void writeBuffer(char* dst, size_t* dstLen, const std::string& text)
{
    *dstLen = text.size() + 1;
    if(dst != nullptr)
    {
        hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(dst, text.c_str(), *dstLen);
    }
}

void writePackedSchemes(char* dst,
                        size_t* dstLen,
                        size_t* schemeCount,
                        const std::vector<std::string>& schemes)
{
    std::string packed;
    for(const auto& s : schemes)
    {
        packed.append(s);
        packed.push_back('\0');
    }
    if(packed.empty())
    {
        packed.push_back('\0');
    }
    *schemeCount = schemes.size();
    *dstLen = packed.size();
    if(dst != nullptr)
    {
        std::copy_n(packed.data(), packed.size(), dst);
    }
}

class TestCacheApi : public ::testing::Test
{
protected:
    std::shared_ptr<Mock_hipdnn_backend> _mockBackend;

    void SetUp() override
    {
        _mockBackend = std::make_shared<Mock_hipdnn_backend>();
        IHipdnnBackend::setInstance(_mockBackend);

        ON_CALL(*_mockBackend, getErrorString(_)).WillByDefault(Return("mock status error"));
        ON_CALL(*_mockBackend, getLastErrorString(_, _))
            .WillByDefault([](char* errorString, size_t size) {
                hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
                    errorString, "mock last error", size);
            });
    }

    void TearDown() override
    {
        IHipdnnBackend::resetInstance();
        _mockBackend.reset();
    }
};

TEST_F(TestCacheApi, SetAndGetCachePluginPathsForwardToBackend)
{
    const std::vector<std::filesystem::path> inputPaths = {"/opt/plugins/cache"};
    EXPECT_CALL(*_mockBackend, setCachePluginPathsExt(1, NotNull(), HIPDNN_PLUGIN_LOADING_ADDITIVE))
        .WillOnce(Return(HIPDNN_STATUS_SUCCESS));
    EXPECT_TRUE(setCachePluginPaths(inputPaths, PluginLoadingMode::MODE_ADDITIVE).is_good());

    const std::string loadedPath = "/opt/plugins/cache/libcustom_redis_cache.so";
    EXPECT_CALL(*_mockBackend, getLoadedCachePluginPathsExt(NotNull(), nullptr, NotNull()))
        .WillOnce([&](size_t* count, char**, size_t* maxLen) {
            *count = 1;
            *maxLen = loadedPath.size() + 1;
            return HIPDNN_STATUS_SUCCESS;
        });
    EXPECT_CALL(*_mockBackend, getLoadedCachePluginPathsExt(NotNull(), NotNull(), NotNull()))
        .WillOnce([&](size_t* count, char** paths, const size_t* maxLen) {
            EXPECT_EQ(*count, 1U);
            hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
                paths[0], loadedPath.c_str(), *maxLen);
            return HIPDNN_STATUS_SUCCESS;
        });

    std::vector<std::filesystem::path> loaded;
    ASSERT_TRUE(getLoadedCachePluginPaths(loaded).is_good());
    ASSERT_EQ(loaded.size(), 1U);
    EXPECT_EQ(loaded[0], std::filesystem::path(loadedPath));
}

TEST_F(TestCacheApi, GetAvailableCacheBackendsSplitsSchemesAndPopulatesMetadata)
{
    EXPECT_CALL(*_mockBackend, getCacheBackendCountExt(NotNull())).WillOnce([](size_t* count) {
        *count = 2;
        return HIPDNN_STATUS_SUCCESS;
    });

    EXPECT_CALL(*_mockBackend, getCacheBackendInfoExt(0, NotNull()))
        .Times(2)
        .WillRepeatedly([](size_t, hipdnnCacheBackendInfo_ext_t* info) {
            EXPECT_EQ(info->structSize, sizeof(hipdnnCacheBackendInfo_ext_t));
            writePackedSchemes(info->schemes, &info->schemesBufLen, &info->schemeCount, {"file"});
            writeBuffer(info->pluginName, &info->pluginNameLen, "hipdnn_backend");
            writeBuffer(info->pluginVersion, &info->pluginVersionLen, "0.7.0");
            writeBuffer(info->apiVersion, &info->apiVersionLen, "1.0.0");
            info->isBuiltIn = 1;
            return HIPDNN_STATUS_SUCCESS;
        });

    EXPECT_CALL(*_mockBackend, getCacheBackendInfoExt(1, NotNull()))
        .Times(2)
        .WillRepeatedly([](size_t, hipdnnCacheBackendInfo_ext_t* info) {
            EXPECT_EQ(info->structSize, sizeof(hipdnnCacheBackendInfo_ext_t));
            writePackedSchemes(
                info->schemes, &info->schemesBufLen, &info->schemeCount, {"redis", "rediss"});
            writeBuffer(info->pluginName, &info->pluginNameLen, "custom_redis_cache");
            writeBuffer(info->pluginVersion, &info->pluginVersionLen, "1.0.0");
            writeBuffer(info->apiVersion, &info->apiVersionLen, "1.0.0");
            info->isBuiltIn = 0;
            return HIPDNN_STATUS_SUCCESS;
        });

    const auto [backends, err] = getAvailableCacheBackends();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    ASSERT_EQ(backends.size(), 2U);

    EXPECT_TRUE(backends[0].isBuiltIn);
    EXPECT_EQ(backends[0].schemes, std::vector<std::string>({"file"}));
    EXPECT_EQ(backends[0].pluginName, "hipdnn_backend");
    EXPECT_EQ(backends[0].pluginVersion, "0.7.0");
    EXPECT_EQ(backends[0].apiVersion, "1.0.0");

    EXPECT_FALSE(backends[1].isBuiltIn);
    EXPECT_EQ(backends[1].schemes, std::vector<std::string>({"redis", "rediss"}));
    EXPECT_EQ(backends[1].pluginName, "custom_redis_cache");
    EXPECT_EQ(backends[1].pluginVersion, "1.0.0");
    EXPECT_EQ(backends[1].apiVersion, "1.0.0");
}

TEST_F(TestCacheApi, SetAndGetCacheConfigRoundTripThroughBackend)
{
    CacheConfig desired;
    desired.persistenceDisabled = false;
    desired.storeUrl = "redis://localhost:6379/0";
    desired.maxSizeBytes = 512ULL << 20U;
    desired.maxEntries = 4096;

    EXPECT_CALL(*_mockBackend, setCacheConfigExt(NotNull()))
        .WillOnce([&](const hipdnnCacheConfig_ext_t* cfg) {
            EXPECT_EQ(cfg->structSize, sizeof(hipdnnCacheConfig_ext_t));
            EXPECT_EQ(cfg->flags, HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS);
            EXPECT_EQ(cfg->persistenceDisabled, 0);
            EXPECT_EQ(cfg->reserved, 0);
            EXPECT_STREQ(cfg->storeUrl, desired.storeUrl.c_str());
            EXPECT_EQ(cfg->maxSizeBytes, desired.maxSizeBytes);
            EXPECT_EQ(cfg->maxEntries, desired.maxEntries);
            return HIPDNN_STATUS_SUCCESS;
        });
    EXPECT_TRUE(setCacheConfig(desired).is_good());

    EXPECT_CALL(*_mockBackend, getCacheConfigExt(NotNull()))
        .Times(2)
        .WillRepeatedly([&](hipdnnEffectiveCacheConfig_ext_t* cfg) {
            EXPECT_EQ(cfg->structSize, sizeof(hipdnnEffectiveCacheConfig_ext_t));
            cfg->flags = HIPDNN_CACHE_CONFIG_V1_KNOWN_FLAGS;
            cfg->persistenceDisabled = 0;
            cfg->overriddenByEnv = 1;
            cfg->maxSizeBytes = desired.maxSizeBytes;
            cfg->maxEntries = desired.maxEntries;
            writeBuffer(cfg->activeScheme, &cfg->activeSchemeLen, "redis");
            writeBuffer(cfg->effectiveStoreUrl,
                        &cfg->effectiveStoreUrlLen,
                        "redis://user:***@localhost:6379/0");
            return HIPDNN_STATUS_SUCCESS;
        });

    const auto [effective, err] = getCacheConfig();
    ASSERT_TRUE(err.is_good()) << err.get_message();
    EXPECT_FALSE(effective.persistenceDisabled);
    EXPECT_EQ(effective.activeScheme, "redis");
    EXPECT_EQ(effective.storeUrl, "redis://user:***@localhost:6379/0");
    EXPECT_EQ(effective.maxSizeBytes, desired.maxSizeBytes);
    EXPECT_EQ(effective.maxEntries, desired.maxEntries);
    EXPECT_TRUE(effective.overriddenByEnv);
}

TEST_F(TestCacheApi, ResetSnakeCaseAliasesAndBackendFailurePathsPropagateLastError)
{
    EXPECT_CALL(*_mockBackend, setCacheConfigExt(NotNull()))
        .WillOnce([](const hipdnnCacheConfig_ext_t* cfg) {
            EXPECT_EQ(cfg->structSize, sizeof(hipdnnCacheConfig_ext_t));
            EXPECT_EQ(cfg->flags, 0U);
            EXPECT_EQ(cfg->persistenceDisabled, 0);
            EXPECT_EQ(cfg->reserved, 0);
            EXPECT_EQ(cfg->storeUrl, nullptr);
            EXPECT_EQ(cfg->maxSizeBytes, 0U);
            EXPECT_EQ(cfg->maxEntries, 0U);
            return HIPDNN_STATUS_SUCCESS;
        });
    EXPECT_TRUE(reset_cache_config().is_good());

    EXPECT_CALL(*_mockBackend, getCacheBackendCountExt(NotNull()))
        .WillOnce(testing::Return(HIPDNN_STATUS_INTERNAL_ERROR));
    EXPECT_CALL(*_mockBackend, getLastErrorString(NotNull(), _))
        .WillOnce([](char* buf, size_t maxLen) {
            hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
                buf, "backend count detail", maxLen);
        });
    const auto [failedBackends, backendsErr] = get_available_cache_backends();
    EXPECT_TRUE(backendsErr.is_bad());
    EXPECT_TRUE(failedBackends.empty());
    EXPECT_NE(backendsErr.get_message().find("backend count detail"), std::string::npos)
        << backendsErr.get_message();

    EXPECT_CALL(*_mockBackend, getCacheConfigExt(NotNull()))
        .WillOnce(testing::Return(HIPDNN_STATUS_BAD_PARAM));
    EXPECT_CALL(*_mockBackend, getLastErrorString(NotNull(), _))
        .WillOnce([](char* buf, size_t maxLen) {
            hipdnn_data_sdk::utilities::copyMaxSizeWithNullTerminator(
                buf, "cache config detail", maxLen);
        });
    const auto [failedCfg, cfgErr] = get_cache_config();
    (void)failedCfg;
    EXPECT_TRUE(cfgErr.is_bad());
    EXPECT_NE(cfgErr.get_message().find("cache config detail"), std::string::npos)
        << cfgErr.get_message();
}

} // namespace
