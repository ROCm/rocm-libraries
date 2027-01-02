// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file TestHeuristicPluginManager.cpp
 * @brief Unit tests for HeuristicPluginManager validation logic
 *
 * These tests verify the plugin discovery and validation layer including:
 * - API version compatibility validation
 * - Policy ID uniqueness validation
 * - Policy ID ↔ policy name consistency validation
 */

#include "BuiltInHeuristicPolicies.hpp"
#include "HipdnnException.hpp"
#include "plugin/HeuristicPlugin.hpp"
#include "plugin/HeuristicPluginManager.hpp"

#include <hipdnn_data_sdk/utilities/PolicyNames.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>

#include <filesystem>
#include <gtest/gtest.h>

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;
using hipdnn_backend::test_utilities::builtInPolicyIds;
using hipdnn_backend::test_utilities::registeredPolicyIds;

class TestHeuristicPluginManager : public ::testing::Test
{
protected:
    void SetUp() override {}

    void TearDown() override {}

    static std::pair<std::string, int64_t> makeValidPolicyPair(const std::string& baseName)
    {
        const int64_t policyId = hipdnn_data_sdk::utilities::policyNameToId(baseName);
        return {baseName, policyId};
    }
};

TEST_F(TestHeuristicPluginManager, ConstructorSucceeds)
{
    EXPECT_NO_THROW(const HeuristicPluginManager manager);
}

TEST_F(TestHeuristicPluginManager, LoadPluginsFromEmptyDirectorySucceeds)
{
    HeuristicPluginManager manager;

    const auto uniqueName = std::string("hipdnn_test_empty_")
                            + std::to_string(::testing::UnitTest::GetInstance()->random_seed());
    const hipdnn_test_sdk::utilities::ScopedDirectory emptyDir(
        std::filesystem::temp_directory_path() / uniqueName);

    EXPECT_NO_THROW(manager.loadPlugins({emptyDir.path()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginManager, LoadPluginsFromNonexistentDirectorySucceeds)
{
    HeuristicPluginManager manager;

    const std::filesystem::path nonexistentDir
        = std::filesystem::temp_directory_path() / "nonexistent_path_to_plugins";

    EXPECT_NO_THROW(manager.loadPlugins({nonexistentDir}, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginManager, LoadPluginsWithMultiplePathsSucceeds)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> paths
        = {std::filesystem::temp_directory_path() / "path1",
           std::filesystem::temp_directory_path() / "path2",
           std::filesystem::temp_directory_path() / "path3"};

    EXPECT_NO_THROW(manager.loadPlugins(paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

// Note: Actual validation happens inside validateBeforeAdding() which is protected.
// It is exercised end-to-end in TestHeuristicPluginManagerValidationPaths.cpp using
// real test plugins.

TEST_F(TestHeuristicPluginManager, MultipleLoadCyclesSucceed)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> paths
        = {std::filesystem::temp_directory_path() / "test_plugins"};

    for(int i = 0; i < 5; ++i)
    {
        EXPECT_NO_THROW(manager.loadPlugins(paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
    }
}

TEST_F(TestHeuristicPluginManager, LoadingDifferentPathsSucceeds)
{
    HeuristicPluginManager manager;

    EXPECT_NO_THROW(manager.loadPlugins({std::filesystem::temp_directory_path() / "path1"},
                                        HIPDNN_PLUGIN_LOADING_ABSOLUTE));

    EXPECT_NO_THROW(manager.loadPlugins({std::filesystem::temp_directory_path() / "path2"},
                                        HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginManager, MultipleInstancesAreIndependent)
{
    HeuristicPluginManager manager1;
    HeuristicPluginManager manager2;

    manager1.loadPlugins({std::filesystem::temp_directory_path() / "path1"},
                         HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    manager2.loadPlugins({std::filesystem::temp_directory_path() / "path2"},
                         HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Only the always-registered built-ins remain; no external plugin loaded from a
    // non-existent path.
    EXPECT_EQ(registeredPolicyIds(manager1), builtInPolicyIds());
    EXPECT_EQ(registeredPolicyIds(manager2), builtInPolicyIds());
}

TEST_F(TestHeuristicPluginManager, LoadPluginsWithEmptyPathListSucceeds)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> emptyPaths;

    EXPECT_NO_THROW(manager.loadPlugins(emptyPaths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginManager, LoadPluginsWithSamePathTwiceSucceeds)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> paths = {std::filesystem::temp_directory_path() / "test"};

    manager.loadPlugins(paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    EXPECT_NO_THROW(manager.loadPlugins(paths, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
}

TEST_F(TestHeuristicPluginManager, LoadPluginsWithAbsoluteModeResets)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> paths1
        = {std::filesystem::temp_directory_path() / "path1"};
    const std::set<std::filesystem::path> paths2
        = {std::filesystem::temp_directory_path() / "path2"};

    manager.loadPlugins(paths1, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const size_t count1 = manager.getPlugins().size();

    manager.loadPlugins(paths2, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    const size_t count2 = manager.getPlugins().size();

    EXPECT_EQ(count1, count2);
}

TEST_F(TestHeuristicPluginManager, LoadPluginsWithAdditiveModeAdds)
{
    HeuristicPluginManager manager;

    const std::set<std::filesystem::path> paths1
        = {std::filesystem::temp_directory_path() / "path1"};
    const std::set<std::filesystem::path> paths2
        = {std::filesystem::temp_directory_path() / "path2"};

    // Exercise the additive code path. With non-existent paths the plugin count
    // stays at 0, but the additive branch in PluginManagerBase::loadPlugins is
    // executed and any leak/crash inside it would be caught under ASAN.
    EXPECT_NO_THROW(manager.loadPlugins(paths1, HIPDNN_PLUGIN_LOADING_ABSOLUTE));
    EXPECT_NO_THROW(manager.loadPlugins(paths2, HIPDNN_PLUGIN_LOADING_ADDITIVE));
}

// Destructor coverage with real loaded plugins lives in
// TestHeuristicPluginManagerValidationPaths.cpp::DestructorUnloadsLoadedPluginLibraries,
// where _testPluginPath provides actual shared libraries to exercise the unload path.

TEST_F(TestHeuristicPluginManager, PolicyNameToIdIsConsistent)
{
    const std::string name1 = "Vendor::PolicyA";
    const int64_t id1a = hipdnn_data_sdk::utilities::policyNameToId(name1);
    const int64_t id1b = hipdnn_data_sdk::utilities::policyNameToId(name1);

    EXPECT_EQ(id1a, id1b);
}

TEST_F(TestHeuristicPluginManager, DifferentNamesProduceDifferentIds)
{
    const std::string name1 = "Vendor::PolicyA";
    const std::string name2 = "SelectionHeuristic::StaticOrdering";

    const int64_t id1 = hipdnn_data_sdk::utilities::policyNameToId(name1);
    const int64_t id2 = hipdnn_data_sdk::utilities::policyNameToId(name2);

    EXPECT_NE(id1, id2);
}

TEST_F(TestHeuristicPluginManager, PolicyIdIsNonZero)
{
    const std::string name = "Vendor::PolicyA";
    const int64_t id = hipdnn_data_sdk::utilities::policyNameToId(name);

    EXPECT_NE(id, 0);
}

TEST_F(TestHeuristicPluginManager, EmptyPolicyNameProducesZeroId)
{
    const std::string emptyName;
    const int64_t id = hipdnn_data_sdk::utilities::policyNameToId(emptyName);

    EXPECT_EQ(id, 0);
}

TEST_F(TestHeuristicPluginManager, GetPluginsAfterEmptyLoadReturnsEmpty)
{
    HeuristicPluginManager manager;

    const auto uniqueName = std::string("hipdnn_empty_load_test_")
                            + std::to_string(::testing::UnitTest::GetInstance()->random_seed());
    const hipdnn_test_sdk::utilities::ScopedDirectory emptyDir(
        std::filesystem::temp_directory_path() / uniqueName);

    manager.loadPlugins({emptyDir.path()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    // Only the always-registered built-ins remain; the empty dir contributed nothing.
    EXPECT_EQ(registeredPolicyIds(manager), builtInPolicyIds());
}
