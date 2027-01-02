// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
#include "hipdnn_backend.h"
#include <array>
#include <memory>
#include <ostream>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <test_plugins/TestPluginConstants.hpp>

using hipdnn_test_sdk::utilities::isLibraryLoaded;

class IntegrationSetPluginUnloadingModeExt : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Set up test plugin paths
        const std::array<const char*, 1> paths
            = {hipdnn_tests::plugin_constants::testGoodPluginPath().c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        // Reset to default mode after each test
        hipdnnSetPluginUnloadMode_ext(HIPDNN_DEFAULT_PLUGIN_UNLOADING_MODE);
    }

    static const std::string& getPluginPath()
    {
        return hipdnn_tests::plugin_constants::testGoodPluginPath();
    }
};

TEST_F(IntegrationSetPluginUnloadingModeExt, InvalidModeReturnsBadParam)
{
    const hipdnnStatus_t status
        = hipdnnSetPluginUnloadMode_ext(static_cast<hipdnnPluginUnloadingMode_ext_t>(-1));
    EXPECT_EQ(status, HIPDNN_STATUS_BAD_PARAM);
}

TEST_F(IntegrationSetPluginUnloadingModeExt, LazyModeKeepsPluginLoaded)
{
    // Set lazy mode
    hipdnnStatus_t status = hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Create first handle - this loads plugins
    hipdnnHandle_t handle1 = nullptr;
    status = hipdnnCreate(&handle1);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(handle1, nullptr);

    // Plugin should now be loaded
    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    // Destroy first handle
    EXPECT_EQ(hipdnnDestroy(handle1), HIPDNN_STATUS_SUCCESS);

    // In lazy mode, plugin should still be loaded after handle destruction
    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    // Create second handle - should still be using the same loaded plugin
    hipdnnHandle_t handle2 = nullptr;
    status = hipdnnCreate(&handle2);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(handle2, nullptr);

    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    EXPECT_EQ(hipdnnDestroy(handle2), HIPDNN_STATUS_SUCCESS);
}

TEST_F(IntegrationSetPluginUnloadingModeExt, EagerModeUnloadsPlugin)
{
    // Set eager mode
    hipdnnStatus_t status = hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Plugin should not be loaded yet (no handle created)
    EXPECT_FALSE(isLibraryLoaded(getPluginPath()));

    // Create first handle - this loads plugins
    hipdnnHandle_t handle1 = nullptr;
    status = hipdnnCreate(&handle1);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(handle1, nullptr);

    // Plugin should now be loaded
    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    // Destroy first handle - plugins unload in eager mode
    EXPECT_EQ(hipdnnDestroy(handle1), HIPDNN_STATUS_SUCCESS);

    // In eager mode, plugin should be unloaded after handle destruction
    EXPECT_FALSE(isLibraryLoaded(getPluginPath()));

    // Create second handle - should reload plugins
    hipdnnHandle_t handle2 = nullptr;
    status = hipdnnCreate(&handle2);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    ASSERT_NE(handle2, nullptr);

    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    EXPECT_EQ(hipdnnDestroy(handle2), HIPDNN_STATUS_SUCCESS);
}

TEST_F(IntegrationSetPluginUnloadingModeExt, SwitchingToEagerModeUnloadsPlugins)
{
    // Start with lazy mode
    hipdnnStatus_t status = hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Create and destroy handle in lazy mode - plugin stays loaded
    hipdnnHandle_t handle1 = nullptr;
    status = hipdnnCreate(&handle1);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnDestroy(handle1), HIPDNN_STATUS_SUCCESS);

    // Plugin should still be loaded (lazy mode)
    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    // Switch to eager mode - should unload plugins
    status = hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Plugin should now be unloaded (no handles exist, eager mode clears persistentPmPtr)
    EXPECT_FALSE(isLibraryLoaded(getPluginPath()));
}

TEST_F(IntegrationSetPluginUnloadingModeExt, SetPluginPathsUnloadsPluginsInLazyMode)
{
    // Start with lazy mode
    hipdnnStatus_t status = hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Create and destroy handle - plugin stays loaded in lazy mode
    hipdnnHandle_t handle1 = nullptr;
    status = hipdnnCreate(&handle1);
    ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
    EXPECT_EQ(hipdnnDestroy(handle1), HIPDNN_STATUS_SUCCESS);

    // Plugin should still be loaded (lazy mode)
    EXPECT_TRUE(isLibraryLoaded(getPluginPath()));

    // Set plugin paths again - should clear persistentPmPtr and unload plugins
    const std::array<const char*, 1> paths
        = {hipdnn_tests::plugin_constants::testExecuteFailsPluginPath().c_str()};
    status = hipdnnSetEnginePluginPaths_ext(
        paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE);
    EXPECT_EQ(status, HIPDNN_STATUS_SUCCESS);

    // Plugin should now be unloaded (setPluginPaths clears persistentPmPtr)
    EXPECT_FALSE(isLibraryLoaded(getPluginPath()));
}

namespace
{
struct PluginDomain
{
    const char* name;
    hipdnnStatus_t (*setPaths)(size_t, const char* const*, hipdnnPluginLoadingMode_ext_t);
    const std::string& (*library)();
};

const PluginDomain ENGINE_DOMAIN{
    "Engine", &hipdnnSetEnginePluginPaths_ext, &hipdnn_tests::plugin_constants::testGoodPluginPath};
const PluginDomain HEURISTIC_DOMAIN{"Heuristic",
                                    &hipdnnSetHeuristicPluginPaths_ext,
                                    &hipdnn_tests::plugin_constants::testGoodHeuristicPluginPath};

std::ostream& operator<<(std::ostream& os, const PluginDomain& domain)
{
    return os << domain.name;
}

hipdnnStatus_t setOnePath(const PluginDomain& domain, const char* path)
{
    const std::array<const char*, 1> paths = {path};
    return domain.setPaths(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE);
}

struct HandleDeleter
{
    void operator()(hipdnnHandle_t handle) const
    {
        hipdnnDestroy(handle);
    }
};
using ScopedHandle = std::unique_ptr<std::remove_pointer_t<hipdnnHandle_t>, HandleDeleter>;
} // namespace

// A path change that is rejected because a handle holds the plugins changes nothing, so it
// must not end lazy retention either.
class IntegrationRejectedPluginPathsUnloadingMode : public ::testing::TestWithParam<PluginDomain>
{
protected:
    void SetUp() override
    {
        // Heuristic handles also load engine plugins, so the engine path is always set first.
        ASSERT_EQ(setOnePath(ENGINE_DOMAIN, ENGINE_DOMAIN.library().c_str()),
                  HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(setOnePath(GetParam(), GetParam().library().c_str()), HIPDNN_STATUS_SUCCESS);
        // Switching through eager mode drops plugins that earlier tests left loaded.
        ASSERT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER), HIPDNN_STATUS_SUCCESS);
        ASSERT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY), HIPDNN_STATUS_SUCCESS);
        ASSERT_FALSE(loaded());
    }

    void TearDown() override
    {
        // Eager mode first, so that no plugin stays loaded for the tests that follow.
        EXPECT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER), HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_DEFAULT_PLUGIN_UNLOADING_MODE),
                  HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        EXPECT_EQ(hipdnnSetHeuristicPluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
                  HIPDNN_STATUS_SUCCESS);
    }

    static bool loaded()
    {
        return isLibraryLoaded(GetParam().library());
    }

    static void createHandle(ScopedHandle& handle)
    {
        hipdnnHandle_t raw = nullptr;
        ASSERT_EQ(hipdnnCreate(&raw), HIPDNN_STATUS_SUCCESS);
        handle.reset(raw);
    }

    static hipdnnStatus_t destroyHandle(ScopedHandle& handle)
    {
        return hipdnnDestroy(handle.release());
    }

    // With a handle alive: a call with other paths is rejected and leaves the configured paths
    // as they were, which the matching call that follows confirms.
    static void rejectedCall()
    {
        ASSERT_TRUE(loaded());
        ASSERT_EQ(setOnePath(GetParam(), "./fake/path"), HIPDNN_STATUS_NOT_SUPPORTED);
        ASSERT_TRUE(loaded());
        ASSERT_EQ(setOnePath(GetParam(), GetParam().library().c_str()), HIPDNN_STATUS_SUCCESS);
        ASSERT_TRUE(loaded());
    }
};

TEST_P(IntegrationRejectedPluginPathsUnloadingMode, MatchingCallKeepsPluginLoaded)
{
    ScopedHandle handle;
    ASSERT_NO_FATAL_FAILURE(createHandle(handle));
    ASSERT_TRUE(loaded());
    ASSERT_EQ(setOnePath(GetParam(), GetParam().library().c_str()), HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(destroyHandle(handle), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded());
}

TEST_P(IntegrationRejectedPluginPathsUnloadingMode, RejectedCallKeepsPluginLoaded)
{
    ScopedHandle handle;
    ASSERT_NO_FATAL_FAILURE(createHandle(handle));
    ASSERT_NO_FATAL_FAILURE(rejectedCall());
    ASSERT_EQ(destroyHandle(handle), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded());
}

TEST_P(IntegrationRejectedPluginPathsUnloadingMode, RejectedCallThenSecondHandleKeepsPluginLoaded)
{
    ScopedHandle first;
    ScopedHandle second;
    ASSERT_NO_FATAL_FAILURE(createHandle(first));
    ASSERT_NO_FATAL_FAILURE(rejectedCall());
    ASSERT_NO_FATAL_FAILURE(createHandle(second));
    ASSERT_EQ(destroyHandle(first), HIPDNN_STATUS_SUCCESS);
    ASSERT_TRUE(loaded());
    ASSERT_EQ(destroyHandle(second), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(loaded());
}

TEST_P(IntegrationRejectedPluginPathsUnloadingMode, RejectedCallInEagerModeStillUnloads)
{
    ASSERT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER), HIPDNN_STATUS_SUCCESS);
    ScopedHandle handle;
    ASSERT_NO_FATAL_FAILURE(createHandle(handle));
    ASSERT_NO_FATAL_FAILURE(rejectedCall());
    ASSERT_EQ(destroyHandle(handle), HIPDNN_STATUS_SUCCESS);
    EXPECT_FALSE(loaded());
}

INSTANTIATE_TEST_SUITE_P(,
                         IntegrationRejectedPluginPathsUnloadingMode,
                         ::testing::Values(ENGINE_DOMAIN, HEURISTIC_DOMAIN),
                         [](const ::testing::TestParamInfo<PluginDomain>& paramInfo) {
                             return std::string(paramInfo.param.name);
                         });
