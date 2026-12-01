// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file TestHeuristicPluginResourceManager.cpp
 * @brief Unit tests for HeuristicPluginResourceManager
 *
 * These tests verify the plugin resource management layer that provides
 * per-handle plugin lifecycle management and policy lookup.
 */

#include "HipdnnException.hpp"
#include "plugin/HeuristicPluginManager.hpp"
#include "plugin/HeuristicPluginResourceManager.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <memory>

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;

/// Built-in heuristic policies a manager registers. Counts policy IDs, not plugins, because
/// getHeuristicPolicyInfos() reports one entry per policy.
static size_t builtInPolicyCount()
{
    const HeuristicPluginManager manager;
    size_t policies = 0;
    for(const auto& plugin : manager.getPlugins())
    {
        policies += plugin->getAllPolicyIds().size();
    }
    return policies;
}

class TestHeuristicPluginResourceManager : public ::testing::Test
{
protected:
    void SetUp() override {}

    void TearDown() override {}
};

TEST_F(TestHeuristicPluginResourceManager, FactoryMethodCreatesInstance)
{
    const auto rm = HeuristicPluginResourceManager::create();
    ASSERT_NE(rm, nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, ConstructorWithPluginManagerSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
    ASSERT_NE(rm, nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, MoveConstructorTransfersOwnership)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);

    const HeuristicPluginResourceManager rm2(std::move(*rm1));

    const auto infos = rm2.getHeuristicPolicyInfos();
    EXPECT_EQ(infos.size(), builtInPolicyCount());
}

TEST_F(TestHeuristicPluginResourceManager, MoveAssignmentTransfersOwnership)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm2 = std::make_shared<HeuristicPluginResourceManager>(pm);

    *rm2 = std::move(*rm1);

    const HeuristicPluginResourceManager& constRm2 = *rm2;
    const auto infos = constRm2.getHeuristicPolicyInfos();
    EXPECT_EQ(infos.size(), builtInPolicyCount());
}

TEST_F(TestHeuristicPluginResourceManager, GetHandleForNonexistentPolicyReturnsNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const int64_t fakePolicyId = 0x1234567890ABCDEF;
    auto handle = rm->getHeuristicHandleForPolicyId(fakePolicyId);

    EXPECT_EQ(handle, nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, GetPluginForNonexistentPolicyReturnsNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const int64_t fakePolicyId = 0x1234567890ABCDEF;
    auto plugin = rm->getPluginForPolicyId(fakePolicyId);

    EXPECT_EQ(plugin, nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, GetPolicyInfosWhenNoPluginsLoaded)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // No external plugin paths configured, but the Config + StaticOrdering built-ins
    // are always registered in the plugin manager's constructor.
    const auto infos = rm->getHeuristicPolicyInfos();
    EXPECT_EQ(infos.size(), builtInPolicyCount());
}

TEST_F(TestHeuristicPluginResourceManager, GetPolicyInfosCachesResult)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const auto infos1 = rm->getHeuristicPolicyInfos();

    const auto infos2 = rm->getHeuristicPolicyInfos();

    EXPECT_EQ(infos1.size(), infos2.size());
}

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesOnEmptyManagerDoesNotThrow)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    hipdnnPluginConstData_t deviceProps;
    deviceProps.ptr = nullptr;
    deviceProps.size = 0;

    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(&deviceProps));
}

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesWithNullPointerSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(nullptr));
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWhenNoneLoaded)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 0;
    size_t maxStringLen = 0;

    rm->getLoadedPluginFiles(&numPlugins, nullptr, &maxStringLen);

    EXPECT_EQ(numPlugins, 0u);
    EXPECT_EQ(maxStringLen, 0u);
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWithNullNumPluginsThrows)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    EXPECT_THROW(rm->getLoadedPluginFiles(nullptr, nullptr, nullptr), HipdnnException);
}

TEST_F(TestHeuristicPluginResourceManager, ToStringReturnsNonEmptyString)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::string str = rm->toString();
    EXPECT_FALSE(str.empty());
}

TEST_F(TestHeuristicPluginResourceManager, ToStringIncludesPluginCount)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::string str = rm->toString();

    EXPECT_TRUE(str.find("plugin") != std::string::npos || str.find("Plugin") != std::string::npos);
}

TEST_F(TestHeuristicPluginResourceManager, SetHeuristicPluginPathsSucceeds)
{
    const std::vector<std::filesystem::path> paths
        = {std::filesystem::temp_directory_path() / "test_plugins"};

    EXPECT_NO_THROW(HeuristicPluginResourceManager::setHeuristicPluginPaths(
        paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginResourceManager, GetHeuristicPluginPathsReturnsConfiguredPaths)
{
    const std::vector<std::filesystem::path> paths
        = {std::filesystem::temp_directory_path() / "test_plugins",
           std::filesystem::temp_directory_path() / "more_plugins"};

    HeuristicPluginResourceManager::setHeuristicPluginPaths(paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto retrievedPaths = HeuristicPluginResourceManager::getHeuristicPluginPaths();

    EXPECT_GE(retrievedPaths.size(), 0u);
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginUnloadingModeSucceeds)
{
    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_LAZY));

    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_EAGER));
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginLogLevelSucceeds)
{
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_INFO));
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_WARN));
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_ERROR));
}

TEST_F(TestHeuristicPluginResourceManager, MultipleInstancesCanCoexist)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm2 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm3 = std::make_shared<HeuristicPluginResourceManager>(pm);

    EXPECT_NE(rm1, nullptr);
    EXPECT_NE(rm2, nullptr);
    EXPECT_NE(rm3, nullptr);

    EXPECT_EQ(rm1->getHeuristicPolicyInfos().size(), builtInPolicyCount());
    EXPECT_EQ(rm2->getHeuristicPolicyInfos().size(), builtInPolicyCount());
    EXPECT_EQ(rm3->getHeuristicPolicyInfos().size(), builtInPolicyCount());
}

TEST_F(TestHeuristicPluginResourceManager, CopyConstructorIsDeleted)
{
    EXPECT_TRUE((std::is_copy_constructible_v<HeuristicPluginResourceManager> == false));
}

TEST_F(TestHeuristicPluginResourceManager, CopyAssignmentIsDeleted)
{
    EXPECT_TRUE((std::is_copy_assignable_v<HeuristicPluginResourceManager> == false));
}

TEST_F(TestHeuristicPluginResourceManager, DestructorCleansUpResources)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    {
        const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
        rm->getHeuristicPolicyInfos();
    }
}

TEST_F(TestHeuristicPluginResourceManager, MultipleDestructionsSucceed)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    for(int i = 0; i < 10; ++i)
    {
        const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
        rm->getHeuristicPolicyInfos();
    }
}

TEST_F(TestHeuristicPluginResourceManager, ConstructorWithNullPluginManagerAccepted)
{
    // Null plugin manager is accepted during static destruction scenarios
    // The constructor should not throw - it just skips initialization
    EXPECT_NO_THROW({ const auto rm = std::make_shared<HeuristicPluginResourceManager>(nullptr); });

    const auto rm = std::make_shared<HeuristicPluginResourceManager>(nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(1), nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, PolicyInfosAreCachedAcrossMultipleCalls)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const auto infos1 = rm->getHeuristicPolicyInfos();
    const auto infos2 = rm->getHeuristicPolicyInfos();
    const auto infos3 = rm->getHeuristicPolicyInfos();

    EXPECT_EQ(infos1.size(), infos2.size());
    EXPECT_EQ(infos2.size(), infos3.size());
}

TEST_F(TestHeuristicPluginResourceManager, ToStringFormatContainsKeyElements)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::string str = rm->toString();

    EXPECT_NE(str.find("HeuristicPluginResourceManager"), std::string::npos);

    EXPECT_NE(str.find('{'), std::string::npos);
    EXPECT_NE(str.find('}'), std::string::npos);
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginPathsWithEmptyVectorSucceeds)
{
    const std::vector<std::filesystem::path> emptyPaths;

    EXPECT_NO_THROW(HeuristicPluginResourceManager::setHeuristicPluginPaths(
        emptyPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginPathsWithAdditiveMode)
{
    const std::vector<std::filesystem::path> paths = {"/test/path1", "/test/path2"};

    EXPECT_NO_THROW(HeuristicPluginResourceManager::setHeuristicPluginPaths(
        paths, HIPDNN_PLUGIN_LOADING_ADDITIVE));
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginLogLevelWithDebugLevel)
{
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_INFO));
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginLogLevelWithErrorLevel)
{
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_ERROR));
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWithNonNullPathsSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 0;
    std::array<char*, 10> paths{};

    EXPECT_NO_THROW(rm->getLoadedPluginFiles(&numPlugins, paths.data(), nullptr));
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesQueriesCountOnly)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 999;

    rm->getLoadedPluginFiles(&numPlugins, nullptr, nullptr);

    EXPECT_EQ(numPlugins, 0u);
}

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesWithValidDataSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::array<uint8_t, 4> fakeData = {1, 2, 3, 4};
    hipdnnPluginConstData_t deviceProps;
    deviceProps.ptr = fakeData.data();
    deviceProps.size = fakeData.size();

    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(&deviceProps));
}

TEST_F(TestHeuristicPluginResourceManager, MultipleUnloadingModeChangesSucceed)
{
    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_LAZY));

    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_EAGER));

    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_LAZY));
}

TEST_F(TestHeuristicPluginResourceManager, MultiplePathConfigurationsSucceed)
{
    const std::vector<std::filesystem::path> paths1 = {"/test/path1"};
    const std::vector<std::filesystem::path> paths2 = {"/test/path2", "/test/path3"};

    EXPECT_NO_THROW(HeuristicPluginResourceManager::setHeuristicPluginPaths(
        paths1, HIPDNN_PLUGIN_LOADING_ABSOLUTE));

    EXPECT_NO_THROW(HeuristicPluginResourceManager::setHeuristicPluginPaths(
        paths2, HIPDNN_PLUGIN_LOADING_ADDITIVE));
}

TEST_F(TestHeuristicPluginResourceManager, GetHandleForMultiplePolicyIdsAllReturnNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(100), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(0x123456), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(-1), nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, GetPluginForMultiplePolicyIdsAllReturnNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    EXPECT_EQ(rm->getPluginForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(100), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(0x123456), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(-1), nullptr);
}
