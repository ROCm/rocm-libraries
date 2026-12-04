// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Under HIPDNN_PLUGIN_UNLOAD_EAGER the MIOpen plugin unloads with the last handle that uses it.
// The plugin exports only its hipdnn* entry points; an exported C++ standard library
// instantiation lets libMIOpen and its dependencies bind into the plugin, which then stays
// mapped after the last handle is destroyed.

#include <array>
#include <filesystem>
#include <string>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_backend.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using hipdnn_test_sdk::utilities::isLibraryLoaded;

namespace
{

class IntegrationGpuPluginEagerUnload : public ::testing::Test
{
protected:
    void TearDown() override
    {
        EXPECT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_DEFAULT_PLUGIN_UNLOADING_MODE),
                  HIPDNN_STATUS_SUCCESS);
    }

    static constexpr const char* CHILD_ENV = "HIPDNN_TEST_MIOPEN_PLUGIN_EAGER_UNLOAD_CHILD";

    // File name of the plugin as it appears in /proc/self/maps.
    static constexpr const char* PLUGIN_FILE_NAME = "libmiopen_plugin.so";

    static bool isChild()
    {
        return !hipdnn_data_sdk::utilities::getEnv(CHILD_ENV).empty();
    }
};

} // anonymous namespace

// The test re-runs itself in a child process. Once the plugin unmaps, the EAGER unload also
// unloads libMIOpen and its dependencies; in a child, a crash or a stuck unload on that path
// fails this test alone instead of every later suite in the process.
// Port of the exploratory test Issue_A2_03_eager_unload_keeps_miopen_plugin_mapped.
TEST_F(IntegrationGpuPluginEagerUnload, UnmapsPluginAfterLastHandleDestroyed)
{
    // The export list and the /proc/self/maps unmap check are Linux-only.
    SKIP_IF_WINDOWS();
    SKIP_IF_NO_DEVICES();

    if(!isChild())
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter child(CHILD_ENV, "1");
        const int exitCode = hipdnn_test_sdk::utilities::runCurrentTestInChild();
        EXPECT_EQ(exitCode, 0) << "the child did not exit cleanly: a failed assertion in the "
                                  "child (its output above names it), a crash, or, when "
                                  "negative, the signal that killed it";
        return;
    }

    ASSERT_EQ(hipInit(0), hipSuccess);

    const auto pluginPath = std::filesystem::weakly_canonical(
        hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
    const std::string pluginPathStr = pluginPath.string();
    const std::array<const char*, 1> paths = {pluginPathStr.c_str()};

    ASSERT_EQ(
        hipdnnSetEnginePluginPaths_ext(paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
        HIPDNN_STATUS_SUCCESS);
    ASSERT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER), HIPDNN_STATUS_SUCCESS);

    ASSERT_FALSE(isLibraryLoaded(PLUGIN_FILE_NAME))
        << "plugin loaded before the first handle was created";

    hipdnnHandle_t handle = nullptr;
    ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(isLibraryLoaded(PLUGIN_FILE_NAME))
        << "plugin not loaded after hipdnnCreate; the unload check below would pass vacuously";
    ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

    EXPECT_FALSE(isLibraryLoaded(PLUGIN_FILE_NAME))
        << "plugin still loaded after the last handle was destroyed";

    // A new handle loads the plugin again.
    hipdnnHandle_t reloadHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&reloadHandle), HIPDNN_STATUS_SUCCESS);
    EXPECT_TRUE(isLibraryLoaded(PLUGIN_FILE_NAME)) << "plugin not loaded again after hipdnnCreate";
    ASSERT_EQ(hipdnnDestroy(reloadHandle), HIPDNN_STATUS_SUCCESS);
}
