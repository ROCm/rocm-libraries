// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Under HIPDNN_PLUGIN_UNLOAD_EAGER the MIOpen plugin unloads with the last handle that uses it.
// The plugin exports only its hipdnn* entry points; an exported C++ standard library
// instantiation lets libMIOpen and its dependencies bind into the plugin, which then stays
// mapped after the last handle is destroyed.

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_backend.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/SdkFrontendTypeConversions.hpp>
#include <hipdnn_test_sdk/utilities/Seeds.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

using namespace hipdnn_frontend;
using namespace hipdnn_frontend::graph;
using hipdnn_test_sdk::utilities::isLibraryLoaded;

namespace
{

constexpr int NUM_CYCLES = 2;

// Builds, finalizes and executes a convolution forward graph on `handle`, and checks that
// MIOPEN_ENGINE ranks first for it. The graph, its plans, the device tensors and the workspace
// are all released before this returns, so nothing the plugin owns outlives the call.
void executeConvFprop(hipdnnHandle_t handle)
{
    Graph graph;
    graph.set_name("ConvFpropPluginEagerUnload");
    graph.set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);

    const std::vector<int64_t> xDims = {2, 3, 8, 8};
    const std::vector<int64_t> wDims = {4, 3, 3, 3};
    const auto x = std::make_shared<TensorAttributes>(makeTensorAttributes(
        "x", DataType::FLOAT, xDims, hipdnn_data_sdk::utilities::generateStrides(xDims)));
    const auto w = std::make_shared<TensorAttributes>(makeTensorAttributes(
        "w", DataType::FLOAT, wDims, hipdnn_data_sdk::utilities::generateStrides(wDims)));

    ConvFpropAttributes convAttrs;
    convAttrs.set_padding({1, 1}).set_stride({1, 1}).set_dilation({1, 1});
    const auto y = graph.conv_fprop(x, w, convAttrs);
    y->set_output(true).set_data_type(DataType::FLOAT);

    auto result = graph.validate();
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    result = graph.build_operation_graph(handle);
    ASSERT_TRUE(result.is_good()) << result.err_msg;

    std::vector<int64_t> rankedEngineIds;
    result = graph.get_ranked_engine_ids(rankedEngineIds);
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    ASSERT_FALSE(rankedEngineIds.empty());
    ASSERT_EQ(rankedEngineIds.front(),
              hipdnn_data_sdk::utilities::engineNameOrIdToId("MIOPEN_ENGINE"))
        << "MIOPEN_ENGINE does not rank first for the convolution forward graph";

    result = graph.create_execution_plans();
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    result = graph.check_support();
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    result = graph.build_plans();
    ASSERT_TRUE(result.is_good()) << result.err_msg;

    hipdnn_test_sdk::utilities::GraphTensorBundle bundle;
    for(const auto& tensorAttr : {x, w, y})
    {
        bundle.addTensor(*tensorAttr,
                         hipdnn_test_sdk::utilities::createTensorFromAttribute(*tensorAttr));
    }
    const unsigned int seed = hipdnn_test_sdk::utilities::getGlobalTestSeed();
    bundle.randomizeTensor(x->get_uid(), -1.0f, 1.0f, seed);
    bundle.randomizeTensor(w->get_uid(), -1.0f, 1.0f, seed);

    int64_t workspaceSize = 0;
    result = graph.get_workspace_size(workspaceSize);
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    const hipdnn_data_sdk::utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

    auto variantPack = bundle.toDeviceVariantPack();
    result = graph.execute(handle, variantPack, workspace.get());
    ASSERT_TRUE(result.is_good()) << result.err_msg;
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
}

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

// The test re-runs itself in a child process, so a crash or a stuck unload on the plugin's
// dlclose path fails this test alone instead of every later suite in the process. The EAGER
// unload unmaps the plugin, while libMIOpen stays loaded: MIOpen opens its per-architecture
// MIOpenCKGroupedConv library with RTLD_NODELETE, and that library links libMIOpen.
// Each cycle executes a convolution through MIOPEN_ENGINE before the handle is destroyed, so the
// unmap is checked after libMIOpen, comgr and the HIP runtime ran real work, and the second
// cycle checks that the plugin reloads and unmaps again after that.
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

    for(int cycle = 0; cycle < NUM_CYCLES; ++cycle)
    {
        SCOPED_TRACE("cycle " + std::to_string(cycle));

        ASSERT_FALSE(isLibraryLoaded(PLUGIN_FILE_NAME))
            << "plugin loaded before hipdnnCreate in cycle " << cycle;

        hipdnnHandle_t handle = nullptr;
        ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
        EXPECT_TRUE(isLibraryLoaded(PLUGIN_FILE_NAME))
            << "plugin not loaded after hipdnnCreate in cycle " << cycle
            << "; the unload check below would pass vacuously";

        executeConvFprop(handle);
        if(HasFatalFailure())
        {
            EXPECT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
            return;
        }

        ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);

        EXPECT_FALSE(isLibraryLoaded(PLUGIN_FILE_NAME))
            << "plugin still loaded after the last handle was destroyed (cycle " << cycle << ")";
    }
}
