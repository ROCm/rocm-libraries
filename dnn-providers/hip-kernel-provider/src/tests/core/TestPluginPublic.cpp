// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "version.h"
#include <hipdnn_data_sdk/logging/LogLevel.hpp>
#include <hipdnn_plugin_sdk/EnginePluginApi.h>
#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/PluginCache.hpp>

TEST(TestPluginPublic, HipdnnPluginSetLogLevelSuccess)
{
    const auto status = hipdnnPluginSetLogLevel(HIPDNN_SEV_INFO);
    ASSERT_EQ(status, HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_INFO));
}

TEST(TestPluginPublic, HipdnnPluginSetLogLevelFiltersLowerSeverity)
{
    const auto status = hipdnnPluginSetLogLevel(HIPDNN_SEV_WARN);
    ASSERT_EQ(status, HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_TRUE(hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_WARN));
    EXPECT_FALSE(hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_INFO));
}

TEST(TestPluginPublic, HipdnnPluginGetVersionSuccess)
{
    const char* version;
    const auto status = hipdnnPluginGetVersion(&version);

    ASSERT_EQ(status, hipdnnPluginStatus_t::HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_STREQ(version, HIP_KERNEL_PROVIDER_VERSION_STRING);
}

TEST(TestPluginPublic, HipdnnPluginGetVersionNullPtr)
{
    const auto status = hipdnnPluginGetVersion(nullptr);
    EXPECT_EQ(status, hipdnnPluginStatus_t::HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

TEST(TestPluginPublic, HipdnnPluginGetApiVersionSuccess)
{
    const char* version;
    const auto status = hipdnnPluginGetApiVersion(&version);

    ASSERT_EQ(status, hipdnnPluginStatus_t::HIPDNN_PLUGIN_STATUS_SUCCESS);
    // The SDK's newest engine plugin API, 1.8.0 for the cache callbacks; the provider's schema
    // guard keeps every engine that has not opted in at the 1.2.0 it declared before
    // (TestContainer.PinsEveryEnginesDeclaredGraphSchema).
    EXPECT_STREQ(version, "1.8.0");
}

TEST(TestPluginPublic, HipdnnPluginGetApiVersionNullPtr)
{
    const auto status = hipdnnPluginGetApiVersion(nullptr);
    EXPECT_EQ(status, hipdnnPluginStatus_t::HIPDNN_PLUGIN_STATUS_BAD_PARAM);
}

// The provider exports the 1.8.0 cache callback entry point; a rejected table installs nothing.
TEST(TestPluginPublic, HipdnnPluginSetCacheCallbacksRejectsNull)
{
    EXPECT_EQ(hipdnnPluginSetCacheCallbacks(nullptr), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    EXPECT_FALSE(hipdnn_plugin_sdk::plugin_cache::available());
}
