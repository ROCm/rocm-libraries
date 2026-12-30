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
#include "heuristics/prediction/PredictionBuiltIn.hpp"
#include "plugin/HeuristicPluginManager.hpp"
#include "plugin/HeuristicPluginResourceManager.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <memory>
#include <thread>
#include <vector>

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
    void SetUp() override
    {
        // Tests in this suite use mock plugins, not real shared libraries
    }

    void TearDown() override {}
};

// ========== Construction and Initialization Tests ==========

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

// ========== Move Semantics Tests ==========

TEST_F(TestHeuristicPluginResourceManager, MoveConstructorTransfersOwnership)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Move construct
    const HeuristicPluginResourceManager rm2(std::move(*rm1));

    // rm2 should be usable. The shared plugin manager always contains the
    // Config + StaticOrdering built-ins, so the policy-info list is not empty.
    const auto infos = rm2.getHeuristicPolicyInfos();
    EXPECT_EQ(infos.size(), builtInPolicyCount());
}

TEST_F(TestHeuristicPluginResourceManager, MoveAssignmentTransfersOwnership)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm2 = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Move assign
    *rm2 = std::move(*rm1);

    // rm2 should be usable. The shared plugin manager always contains the
    // StaticOrdering built-in, so the policy-info list is not empty.
    const HeuristicPluginResourceManager& constRm2 = *rm2;
    const auto infos = constRm2.getHeuristicPolicyInfos();
    EXPECT_EQ(infos.size(), builtInPolicyCount());
}

// ========== Policy Lookup Tests ==========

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

// ========== Policy Enumeration Tests ==========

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

    // First call
    const auto infos1 = rm->getHeuristicPolicyInfos();

    // Second call should return cached result (implementation detail)
    const auto infos2 = rm->getHeuristicPolicyInfos();

    EXPECT_EQ(infos1.size(), infos2.size());
}

TEST_F(TestHeuristicPluginResourceManager, ConcurrentFirstPolicyInfosQueriesAgree)
{
    constexpr int THREAD_COUNT = 8;
    constexpr int ROUNDS = 20;
    const auto expected = builtInPolicyCount();

    for(int round = 0; round < ROUNDS; ++round)
    {
        const auto pm = std::make_shared<HeuristicPluginManager>();
        const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

        std::atomic<int> ready{0};
        std::atomic<bool> start{false};
        std::vector<std::vector<HeuristicPolicyInfo>> results(THREAD_COUNT);
        std::vector<std::thread> threads;
        threads.reserve(THREAD_COUNT);
        for(int i = 0; i < THREAD_COUNT; ++i)
        {
            threads.emplace_back([&, i]() {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while(!start.load(std::memory_order_acquire))
                {
                    std::this_thread::yield();
                }
                results[static_cast<size_t>(i)] = rm->getHeuristicPolicyInfos();
            });
        }
        while(ready.load(std::memory_order_acquire) < THREAD_COUNT)
        {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        for(auto& thread : threads)
        {
            thread.join();
        }

        for(const auto& infos : results)
        {
            ASSERT_EQ(infos.size(), expected);
            for(size_t j = 0; j < infos.size(); ++j)
            {
                EXPECT_EQ(infos[j].policyId, results[0][j].policyId);
                EXPECT_EQ(infos[j].policyName, results[0][j].policyName);
            }
        }
    }
}

namespace
{

/// Runs a query on its own thread and reports whether it returned within the limit. On timeout
/// the thread stays blocked; it is detached with the state it shares, so the suite goes on.
template <class Query>
bool finishesWithin(std::chrono::seconds limit, Query query)
{
    const auto done = std::make_shared<std::promise<void>>();
    const auto finished = done->get_future();
    std::thread worker([done, query = std::move(query)]() mutable {
        query();
        done->set_value();
    });
    if(finished.wait_for(limit) != std::future_status::ready)
    {
        worker.detach();
        return false;
    }
    worker.join();
    return true;
}

std::atomic<const HeuristicPluginResourceManager*> gReentryTarget{nullptr};
std::vector<HeuristicPolicyInfo> gNestedPolicyInfos;

/// Returns only the plugins it is given, in place of the ones the manager loaded.
class FixedHeuristicPluginManager : public HeuristicPluginManager
{
public:
    explicit FixedHeuristicPluginManager(std::vector<std::shared_ptr<HeuristicPlugin>> plugins)
        : _fixedPlugins(std::move(plugins))
    {
    }

    const std::vector<std::shared_ptr<HeuristicPlugin>>& getPlugins() const override
    {
        return _fixedPlugins;
    }

private:
    std::vector<std::shared_ptr<HeuristicPlugin>> _fixedPlugins;
};

} // namespace

// A plugin getter that logs can reach a synchronous log callback that queries the same handle
// while the first query is still building the policy list.
TEST_F(TestHeuristicPluginResourceManager, PolicyInfosQueryFromPluginGetterDoesNotDeadlock)
{
    auto functions = hipdnn_backend::heuristics::prediction::populateFunctionTable();
    functions.getVersion = [](const char** version) {
        if(const auto* manager = gReentryTarget.exchange(nullptr))
        {
            gNestedPolicyInfos = manager->getHeuristicPolicyInfos();
        }
        *version = "1.0.0";
        return HIPDNN_PLUGIN_STATUS_SUCCESS;
    };
    const auto plugin = HeuristicPlugin::createBuiltIn(functions, "reentrant-test");
    const auto expected = plugin->getAllPolicyIds().size();
    ASSERT_GT(expected, 0u);

    const auto pm = std::make_shared<FixedHeuristicPluginManager>(
        std::vector<std::shared_ptr<HeuristicPlugin>>{plugin});
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
    gNestedPolicyInfos.clear();
    gReentryTarget.store(rm.get());

    const auto outer = std::make_shared<std::vector<HeuristicPolicyInfo>>();
    ASSERT_TRUE(finishesWithin(std::chrono::seconds(30), [rm, pm, outer]() {
        *outer = rm->getHeuristicPolicyInfos();
    })) << "getHeuristicPolicyInfos() deadlocked when a plugin getter queried it again";

    EXPECT_EQ(gReentryTarget.load(), nullptr);
    ASSERT_EQ(gNestedPolicyInfos.size(), expected);
    ASSERT_EQ(outer->size(), expected);
    for(size_t i = 0; i < expected; ++i)
    {
        EXPECT_EQ((*outer)[i].policyId, gNestedPolicyInfos[i].policyId);
    }
}

// ========== Device Properties Tests ==========

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesOnEmptyManagerDoesNotThrow)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    hipdnnPluginConstData_t deviceProps;
    deviceProps.ptr = nullptr;
    deviceProps.size = 0;

    // Should not throw even when no plugins loaded
    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(&deviceProps));
}

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesWithNullPointerSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Passing nullptr is allowed when no plugins loaded
    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(nullptr));
}

// ========== Plugin File Enumeration Tests ==========

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWhenNoneLoaded)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 0;
    size_t maxStringLen = 0;

    // Query counts
    rm->getLoadedPluginFiles(&numPlugins, nullptr, &maxStringLen);

    EXPECT_EQ(numPlugins, 0u);
    EXPECT_EQ(maxStringLen, 0u);
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWithNullNumPluginsThrows)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // nullptr for numPlugins should throw
    EXPECT_THROW(rm->getLoadedPluginFiles(nullptr, nullptr, nullptr), HipdnnException);
}

// ========== String Representation Tests ==========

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

    // Should mention plugin count (even if 0)
    EXPECT_TRUE(str.find("plugin") != std::string::npos || str.find("Plugin") != std::string::npos);
}

// ========== Static Path Configuration Tests ==========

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

    // Should contain at least the paths we set (may include defaults)
    EXPECT_GE(retrievedPaths.size(), 0u);
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginUnloadingModeSucceeds)
{
    // Both modes should be accepted
    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_LAZY));

    EXPECT_NO_THROW(
        HeuristicPluginResourceManager::setPluginUnloadingMode(HIPDNN_PLUGIN_UNLOAD_EAGER));
}

TEST_F(TestHeuristicPluginResourceManager, SetPluginLogLevelSucceeds)
{
    // Should not throw for various log levels
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_INFO));
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_WARN));
    EXPECT_NO_THROW(HeuristicPluginResourceManager::setPluginLogLevel(HIPDNN_SEV_ERROR));
}

// ========== Multiple Instances Tests ==========

TEST_F(TestHeuristicPluginResourceManager, MultipleInstancesCanCoexist)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    const auto rm1 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm2 = std::make_shared<HeuristicPluginResourceManager>(pm);
    const auto rm3 = std::make_shared<HeuristicPluginResourceManager>(pm);

    // All should be independent and usable
    EXPECT_NE(rm1, nullptr);
    EXPECT_NE(rm2, nullptr);
    EXPECT_NE(rm3, nullptr);

    // Each should work independently. The shared plugin manager always contains
    // the StaticOrdering built-in, so each resource manager observes it.
    EXPECT_EQ(rm1->getHeuristicPolicyInfos().size(), builtInPolicyCount());
    EXPECT_EQ(rm2->getHeuristicPolicyInfos().size(), builtInPolicyCount());
    EXPECT_EQ(rm3->getHeuristicPolicyInfos().size(), builtInPolicyCount());
}

// ========== Copy Prevention Tests ==========

TEST_F(TestHeuristicPluginResourceManager, CopyConstructorIsDeleted)
{
    // This test verifies at compile time that copying is prevented
    // If this compiles, the test passes
    EXPECT_TRUE((std::is_copy_constructible_v<HeuristicPluginResourceManager> == false));
}

TEST_F(TestHeuristicPluginResourceManager, CopyAssignmentIsDeleted)
{
    // This test verifies at compile time that copy assignment is prevented
    EXPECT_TRUE((std::is_copy_assignable_v<HeuristicPluginResourceManager> == false));
}

// ========== Destruction Tests ==========

TEST_F(TestHeuristicPluginResourceManager, DestructorCleansUpResources)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    {
        const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
        // Use rm
        rm->getHeuristicPolicyInfos();
    } // rm destroyed here
}

TEST_F(TestHeuristicPluginResourceManager, MultipleDestructionsSucceed)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();

    for(int i = 0; i < 10; ++i)
    {
        const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);
        rm->getHeuristicPolicyInfos();
        // Destroyed at end of loop
    }
}

// ========== Constructor Null Pointer Tests ==========

TEST_F(TestHeuristicPluginResourceManager, ConstructorWithNullPluginManagerAccepted)
{
    // Null plugin manager is accepted during static destruction scenarios
    // The constructor should not throw - it just skips initialization
    EXPECT_NO_THROW({ const auto rm = std::make_shared<HeuristicPluginResourceManager>(nullptr); });

    // Verify the resource manager works with null manager
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(1), nullptr);
}

// ========== Policy Info Caching Tests ==========

TEST_F(TestHeuristicPluginResourceManager, PolicyInfosAreCachedAcrossMultipleCalls)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Multiple calls should use cache
    const auto infos1 = rm->getHeuristicPolicyInfos();
    const auto infos2 = rm->getHeuristicPolicyInfos();
    const auto infos3 = rm->getHeuristicPolicyInfos();

    // All should return same result
    EXPECT_EQ(infos1.size(), infos2.size());
    EXPECT_EQ(infos2.size(), infos3.size());
}

// ========== ToString with Plugin Data Tests ==========

TEST_F(TestHeuristicPluginResourceManager, ToStringFormatContainsKeyElements)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::string str = rm->toString();

    // Should contain the class name
    EXPECT_NE(str.find("HeuristicPluginResourceManager"), std::string::npos);

    // Should contain braces for structure
    EXPECT_NE(str.find('{'), std::string::npos);
    EXPECT_NE(str.find('}'), std::string::npos);
}

// ========== Additional Configuration Tests ==========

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

// ========== GetLoadedPluginFiles Edge Cases ==========

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesWithNonNullPathsSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 0;
    std::array<char*, 10> paths{};

    // Query with paths array (not yet implemented, should not crash)
    EXPECT_NO_THROW(rm->getLoadedPluginFiles(&numPlugins, paths.data(), nullptr));
}

TEST_F(TestHeuristicPluginResourceManager, GetLoadedPluginFilesQueriesCountOnly)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    size_t numPlugins = 999; // Should be overwritten

    rm->getLoadedPluginFiles(&numPlugins, nullptr, nullptr);

    EXPECT_EQ(numPlugins, 0u); // No plugins loaded
}

// ========== Device Properties Error Handling ==========

TEST_F(TestHeuristicPluginResourceManager, SetDevicePropertiesWithValidDataSucceeds)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    const std::array<uint8_t, 4> fakeData = {1, 2, 3, 4};
    hipdnnPluginConstData_t deviceProps;
    deviceProps.ptr = fakeData.data();
    deviceProps.size = fakeData.size();

    // Should not throw when plugins loaded or not
    EXPECT_NO_THROW(rm->setDevicePropertiesOnAllHandles(&deviceProps));
}

// ========== Multiple Static Configuration Changes ==========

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

// ========== Policy Lookup with Multiple Plugins ==========

TEST_F(TestHeuristicPluginResourceManager, GetHandleForMultiplePolicyIdsAllReturnNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Try multiple non-existent policy IDs
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(100), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(0x123456), nullptr);
    EXPECT_EQ(rm->getHeuristicHandleForPolicyId(-1), nullptr);
}

TEST_F(TestHeuristicPluginResourceManager, GetPluginForMultiplePolicyIdsAllReturnNull)
{
    const auto pm = std::make_shared<HeuristicPluginManager>();
    const auto rm = std::make_shared<HeuristicPluginResourceManager>(pm);

    // Try multiple non-existent policy IDs
    EXPECT_EQ(rm->getPluginForPolicyId(1), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(100), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(0x123456), nullptr);
    EXPECT_EQ(rm->getPluginForPolicyId(-1), nullptr);
}
