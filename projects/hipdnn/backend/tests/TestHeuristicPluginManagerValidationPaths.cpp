// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file TestHeuristicPluginManagerValidationPaths.cpp
 * @brief Tests for HeuristicPluginManager validation code paths
 *
 * These tests load actual test plugins to exercise validateBeforeAdding() and
 * actionAfterAdding() to improve coverage of HeuristicPluginManager.hpp
 */

#include "BuiltInHeuristicPolicies.hpp"
#include "HipdnnException.hpp"
#include "PlatformUtils.hpp"
#include "TestPluginConstants.hpp"
#include "plugin/HeuristicPluginManager.hpp"

#include <algorithm>
#include <filesystem>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/heuristic_api_version.h>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <set>
#include <vector>

// Test plugin name constants (defined here because CMake ordering prevents proper macro propagation)
namespace
{
constexpr const char* BAD_API_VERSION_PLUGIN = "test_bad_api_version_heuristic_plugin";
constexpr const char* EMPTY_NAME_PLUGIN = "test_empty_name_heuristic_plugin";
constexpr const char* DUPLICATE_POLICY_ID_A_PLUGIN = "test_duplicate_policy_id_a_plugin";
constexpr const char* DUPLICATE_POLICY_ID_B_PLUGIN = "test_duplicate_policy_id_b_plugin";
} // namespace

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;
using hipdnn_backend::test_utilities::builtInPolicyIds;
using hipdnn_backend::test_utilities::registeredPolicyIds;
using namespace hipdnn_backend::plugin_constants;

class TestHeuristicPluginManagerValidationPaths : public ::testing::Test
{
protected:
    static void SetUpTestSuite()
    {
        const auto pluginPath = getHeuristicPluginPath("").parent_path();
        if(!std::filesystem::exists(pluginPath))
        {
            GTEST_SKIP() << "Test plugins not found at: " << pluginPath
                         << "\nMake sure test_plugins are built before running tests";
        }
    }

    void SetUp() override
    {
        _testPluginPath = getHeuristicPluginPath("").parent_path();

        _manager = std::make_unique<HeuristicPluginManager>();
    }

    std::unique_ptr<HeuristicPluginManager> _manager;
    std::filesystem::path _testPluginPath;
};

TEST_F(TestHeuristicPluginManagerValidationPaths, GoodPluginPassesApiVersionValidation)
{
    EXPECT_NO_THROW(_manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE));

    const auto& plugins = _manager->getPlugins();

    EXPECT_GT(plugins.size(), 0);

    for(const auto& plugin : plugins)
    {
        const auto version = hipdnn_data_sdk::utilities::Version{plugin->apiVersion()};
        EXPECT_EQ(version.major, HIPDNN_HEURISTIC_API_VERSION_MAJOR)
            << "validateBeforeAdding should have checked API version for plugin: "
            << plugin->name();
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ActionAfterAddingStoresPolicyIds)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const auto& plugins = _manager->getPlugins();

    std::set<int64_t> policyIds;
    size_t totalPolicyCount = 0;
    for(const auto& plugin : plugins)
    {
        for(const int64_t id : plugin->getAllPolicyIds())
        {
            ++totalPolicyCount;

            EXPECT_EQ(policyIds.count(id), 0) << "Policy ID " << id
                                              << " appears multiple times (actionAfterAdding "
                                                 "tracking failed)";

            policyIds.insert(id);
        }
    }

    EXPECT_GT(policyIds.size(), 0) << "Should have loaded at least one plugin policy";
    EXPECT_EQ(policyIds.size(), totalPolicyCount) << "All policy IDs should be unique";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, PolicyIdTrackingAcrossMultiplePlugins)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();

    std::set<int64_t> policyIds;
    size_t totalPolicyCount = 0;
    for(const auto& plugin : plugins)
    {
        for(const int64_t id : plugin->getAllPolicyIds())
        {
            ++totalPolicyCount;

            EXPECT_EQ(policyIds.count(id), 0)
                << "Policy ID " << id << " appears multiple times (validateBeforeAdding failed)";

            policyIds.insert(id);
        }
    }

    EXPECT_EQ(policyIds.size(), totalPolicyCount);
}

TEST_F(TestHeuristicPluginManagerValidationPaths, AllLoadedPluginsHaveNonEmptyNames)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();

    for(const auto& plugin : plugins)
    {
        EXPECT_FALSE(plugin->name().empty())
            << "validateBeforeAdding should reject plugins with empty policy names";
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, PolicyNameIsProvided)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();
    EXPECT_GT(plugins.size(), 0);

    for(const auto& plugin : plugins)
    {
        const std::string pluginName(plugin->name());
        EXPECT_FALSE(pluginName.empty()) << "Plugin has empty name";

        for(const int64_t policyId : plugin->getAllPolicyIds())
        {
            const std::string policyName(plugin->getPolicyName(policyId));
            EXPECT_FALSE(policyName.empty()) << "Policy ID " << policyId << " has empty name";
        }
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ValidPluginPassesAllValidation)
{
    EXPECT_NO_THROW(_manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE));

    const auto& plugins = _manager->getPlugins();

    for(const auto& plugin : plugins)
    {
        const auto version = hipdnn_data_sdk::utilities::Version{plugin->apiVersion()};
        EXPECT_EQ(version.major, HIPDNN_HEURISTIC_API_VERSION_MAJOR);

        EXPECT_FALSE(plugin->name().empty());

        for(const int64_t policyId : plugin->getAllPolicyIds())
        {
            EXPECT_NE(policyId, 0);
        }
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ActionAfterAddingExecutesForEachPlugin)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();

    // For each policy across all plugins, actionAfterAdding should have inserted the
    // policy ID into _policyIds set. Verified indirectly by ensuring no duplicates exist.
    std::set<int64_t> observedIds;
    for(const auto& plugin : plugins)
    {
        for(const int64_t id : plugin->getAllPolicyIds())
        {
            EXPECT_EQ(observedIds.count(id), 0)
                << "Duplicate policy ID detected - actionAfterAdding may have failed";
            observedIds.insert(id);
        }
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ValidationRunsOnEachLoadCycle)
{
    HeuristicPluginManager manager1; // NOLINT(misc-const-correctness)
    manager1.loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const size_t count1 = manager1.getPlugins().size();

    HeuristicPluginManager manager2; // NOLINT(misc-const-correctness)
    manager2.loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const size_t count2 = manager2.getPlugins().size();

    EXPECT_EQ(count1, count2) << "Both managers should validate and load same plugins";
    EXPECT_GT(count1, 0) << "Should have loaded at least one plugin";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, AbsoluteReloadResetsPolicyIdTracking)
{
    // Regression: ABSOLUTE-mode reload must clear the derived-class policy-id
    // index, not just _plugins. Otherwise reloading a plugin whose policy id
    // matches one from the previous load triggers a false "already exists"
    // failure in validateBeforeAdding.
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const size_t firstCount = _manager->getPlugins().size();
    ASSERT_GT(firstCount, 0u) << "Test precondition: at least one plugin must load";

    EXPECT_NO_THROW(_manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
    EXPECT_EQ(_manager->getPlugins().size(), firstCount);
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ConstructorSetsUpValidationInfrastructure)
{
    // Assert against the freshly-constructed local manager (not the fixture's),
    // otherwise the test is just re-checking SetUp's invariant.
    const HeuristicPluginManager manager;

    // A freshly-constructed manager holds exactly the built-in policies; nothing else yet.
    EXPECT_EQ(registeredPolicyIds(manager), builtInPolicyIds());
}

TEST_F(TestHeuristicPluginManagerValidationPaths, DestructorUnloadsLoadedPluginLibraries)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    ASSERT_FALSE(_manager->getPlugins().empty())
        << "Test precondition: at least one plugin must load to exercise the unload path";

    // Destruction triggers SharedLibrary teardown for each loaded plugin
    // (dlclose / FreeLibrary). ASAN catches any leak in plugin-side static teardown.
    EXPECT_NO_THROW(_manager.reset());
    EXPECT_EQ(_manager, nullptr);
}

TEST_F(TestHeuristicPluginManagerValidationPaths, ValidationIntegratesWithBaseClass)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();

    for(const auto& plugin : plugins)
    {
        EXPECT_FALSE(plugin->name().empty());

        const auto version = hipdnn_data_sdk::utilities::Version{plugin->apiVersion()};
        EXPECT_EQ(version.major, HIPDNN_HEURISTIC_API_VERSION_MAJOR);

        for(const int64_t policyId : plugin->getAllPolicyIds())
        {
            EXPECT_NE(policyId, 0);
        }
    }
}

TEST_F(TestHeuristicPluginManagerValidationPaths, NoOptionalHeuristicPluginPassesValidation)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();
    ASSERT_FALSE(plugins.empty()) << "Expected at least one plugin to load from "
                                  << _testPluginPath;

    bool foundNoOptional = false;
    for(const auto& plugin : plugins)
    {
        const std::string name(plugin->name());
        if(name.find("NoOptional") != std::string::npos)
        {
            foundNoOptional = true;
            EXPECT_FALSE(name.empty());
            for(const int64_t policyId : plugin->getAllPolicyIds())
            {
                EXPECT_NE(policyId, 0);
            }
        }
    }
    EXPECT_TRUE(foundNoOptional) << "test_no_optional_heuristic_plugin should be loaded";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, GoodHeuristicPluginPassesValidation)
{
    _manager->loadPlugins({_testPluginPath}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto& plugins = _manager->getPlugins();
    ASSERT_FALSE(plugins.empty()) << "Expected at least one plugin to load from "
                                  << _testPluginPath;

    // Match the exact good-plugin name. A loose substring match would pass even if
    // the good plugin failed to load.
    constexpr const char* K_GOOD_PLUGIN_NAME = "TestGoodHeuristicPlugin";

    bool foundGood = false;
    for(const auto& plugin : plugins)
    {
        const std::string name(plugin->name());
        if(name == K_GOOD_PLUGIN_NAME)
        {
            foundGood = true;
            const auto version = hipdnn_data_sdk::utilities::Version{plugin->apiVersion()};
            EXPECT_EQ(version.major, HIPDNN_HEURISTIC_API_VERSION_MAJOR);

            EXPECT_FALSE(name.empty());

            for(const int64_t policyId : plugin->getAllPolicyIds())
            {
                EXPECT_NE(policyId, 0);
            }
        }
    }
    EXPECT_TRUE(foundGood) << "test_good_heuristic_plugin should be loaded";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, BadApiVersionPluginRejected)
{
    // ABSOLUTE mode accepts a single plugin file path, so we can load just the bad
    // plugin directly from the build tree instead of copying it to a temp dir.
    const auto badPlugin
        = _testPluginPath / hipdnn_data_sdk::utilities::getLibraryName(BAD_API_VERSION_PLUGIN);

    // Without this precondition, loadPlugins silently no-ops on a missing file
    // and the empty-plugins assertion below would pass vacuously.
    ASSERT_TRUE(std::filesystem::exists(badPlugin))
        << "Test precondition: bad-API-version plugin missing at " << badPlugin;

    _manager->loadPlugins({badPlugin}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Only the built-ins remain.
    EXPECT_EQ(registeredPolicyIds(*_manager), builtInPolicyIds())
        << "Bad API version plugin should be rejected";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, EmptyNamePluginRejected)
{
    const auto emptyNamePlugin
        = _testPluginPath / hipdnn_data_sdk::utilities::getLibraryName(EMPTY_NAME_PLUGIN);

    ASSERT_TRUE(std::filesystem::exists(emptyNamePlugin))
        << "Test precondition: empty-name plugin missing at " << emptyNamePlugin;

    _manager->loadPlugins({emptyNamePlugin}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Only the built-ins remain.
    EXPECT_EQ(registeredPolicyIds(*_manager), builtInPolicyIds())
        << "Empty policy name plugin should be rejected";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, DuplicatePolicyIdPluginsRejected)
{
    const auto pluginA = _testPluginPath
                         / hipdnn_data_sdk::utilities::getLibraryName(DUPLICATE_POLICY_ID_A_PLUGIN);
    const auto pluginB = _testPluginPath
                         / hipdnn_data_sdk::utilities::getLibraryName(DUPLICATE_POLICY_ID_B_PLUGIN);

    if(!std::filesystem::exists(pluginA) || !std::filesystem::exists(pluginB))
    {
        GTEST_SKIP() << "test_duplicate_policy_id plugins not found";
    }

    const size_t builtInCount = _manager->getPlugins().size();
    _manager->loadPlugins({pluginA, pluginB}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Only the first of the duplicate pair (pluginA) joins the built-ins; the second
    // (pluginB) is rejected for duplicate policy ID.
    const auto& plugins = _manager->getPlugins();
    ASSERT_EQ(plugins.size(), builtInCount + 1u)
        << "Built-ins + first duplicate plugin should be present";

    // The survivor must be pluginA (first offered). Probe pluginA on its own to
    // capture its policy IDs, then verify those IDs appear in the loaded set —
    // without this, the size check would still pass if pluginA was rejected for
    // an unrelated reason and pluginB loaded.
    HeuristicPluginManager probeA;
    probeA.loadPlugins({pluginA}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    ASSERT_EQ(probeA.getPlugins().size(), builtInCount + 1u)
        << "pluginA should load successfully alongside the built-ins to be a valid baseline";

    // Find the non-built-in plugin in the probe to get pluginA's policy IDs.
    const auto builtIns = builtInPolicyIds();
    std::vector<int64_t> pluginAPolicyIds;
    for(const auto& plugin : probeA.getPlugins())
    {
        const auto ids = plugin->getAllPolicyIds();
        if(std::none_of(
               ids.begin(), ids.end(), [&](int64_t id) { return builtIns.count(id) != 0U; }))
        {
            pluginAPolicyIds = ids;
            break;
        }
    }
    ASSERT_FALSE(pluginAPolicyIds.empty()) << "Probe failed to identify pluginA";

    bool foundPluginA = false;
    for(const auto& plugin : plugins)
    {
        if(plugin->getAllPolicyIds() == pluginAPolicyIds)
        {
            foundPluginA = true;
            break;
        }
    }
    EXPECT_TRUE(foundPluginA) << "Survivor should be pluginA (the first offered), not pluginB";
}

// Expose loadPluginFromFile() so we can directly observe its bool return.
// The bug it guards against: success was set to true at the top of the
// tryCatch lambda, so a throwing validateBeforeAdding() (e.g. bad API
// version) left success == true and the caller's failedCount silently
// stayed at zero.
class LoadPluginFromFileProbe : public HeuristicPluginManager
{
public:
    using HeuristicPluginManager::loadPluginFromFile;
};

TEST_F(TestHeuristicPluginManagerValidationPaths, LoadPluginFromFileReturnsFalseOnValidationFailure)
{
    const auto badPlugin
        = _testPluginPath / hipdnn_data_sdk::utilities::getLibraryName(BAD_API_VERSION_PLUGIN);
    ASSERT_TRUE(std::filesystem::exists(badPlugin))
        << "Test precondition: bad-API-version plugin missing at " << badPlugin;

    LoadPluginFromFileProbe probe;
    const size_t pluginCountBefore = probe.getPlugins().size();

    EXPECT_FALSE(probe.loadPluginFromFile(badPlugin))
        << "loadPluginFromFile must report failure when validateBeforeAdding throws";
    EXPECT_EQ(probe.getPlugins().size(), pluginCountBefore)
        << "Rejected plugin must not be appended to _plugins";
}

TEST_F(TestHeuristicPluginManagerValidationPaths, LoadPluginFromFileReturnsTrueOnSuccess)
{
    const auto goodPlugin = getHeuristicPluginPath("test_good_heuristic_plugin");
    ASSERT_TRUE(std::filesystem::exists(goodPlugin))
        << "Test precondition: good plugin missing at " << goodPlugin;

    LoadPluginFromFileProbe probe;
    const size_t pluginCountBefore = probe.getPlugins().size();

    EXPECT_TRUE(probe.loadPluginFromFile(goodPlugin));
    EXPECT_EQ(probe.getPlugins().size(), pluginCountBefore + 1u);

    // A second load of the same file is an idempotent no-op (already in
    // _loadedPluginFiles); it must also return true so failedCount is
    // not inflated by retries.
    EXPECT_TRUE(probe.loadPluginFromFile(goodPlugin))
        << "Idempotent reload of an already-loaded plugin must not count as failure";
    EXPECT_EQ(probe.getPlugins().size(), pluginCountBefore + 1u);
}

TEST_F(TestHeuristicPluginManagerValidationPaths, EmptyDirectorySkipsValidation)
{
    // ScopedDirectory creates the dir and remove_all's it on destruction, so
    // the temp dir is cleaned up even if an assertion below aborts.
    const auto uniqueName = std::string("hipdnn_empty_heur_test_")
                            + std::to_string(::testing::UnitTest::GetInstance()->random_seed());
    const hipdnn_test_sdk::utilities::ScopedDirectory emptyDir(
        std::filesystem::temp_directory_path() / uniqueName);

    _manager->loadPlugins({emptyDir.path()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Only the built-ins remain; the empty directory contributed nothing.
    EXPECT_EQ(registeredPolicyIds(*_manager), builtInPolicyIds());
}
