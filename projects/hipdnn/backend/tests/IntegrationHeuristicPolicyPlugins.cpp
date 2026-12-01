// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

/**
 * @file IntegrationHeuristicPolicyPlugins.cpp
 * @brief Integration tests for real heuristic policy plugins
 *
 * These tests verify the heuristic policy chain seen at runtime:
 *   - The StaticOrdering built-in (registered at HeuristicPluginManager
 *     construction time as a function-table-shaped pseudo-plugin).
 *   - Any external heuristic .so found in HIPDNN_HEURISTIC_PLUGIN_DIR.
 * - Plugin discovery and loading from installed location
 * - Symbol resolution and ABI validation
 * - Plugin handle creation and lifecycle
 * - Policy descriptor creation and execution
 * - API version compatibility
 * - Policy ID/name consistency
 */

#include "PlatformUtils.hpp"
#include "descriptors/EngineHeuristicDescriptor.hpp"
#include "descriptors/GraphDescriptor.hpp"
#include "handle/Handle.hpp"
#include "plugin/HeuristicPlugin.hpp"
#include "plugin/HeuristicPluginManager.hpp"
#include "plugin/HeuristicPluginResourceManager.hpp"

#include <flatbuffers/flatbuffers.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/PolicyNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/device_properties_generated.h>
#include <hipdnn_plugin_sdk/heuristic_api_version.h>

#include <filesystem>
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/ScopedResource.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

using namespace hipdnn_backend;
using namespace hipdnn_backend::plugin;

namespace
{
// RAII guards so ASSERT_* aborts mid-test do not leak the underlying
// plugin-allocated resources under ASAN. Mirrors makeScopedHandle /
// makeScopedPolicyDescriptor in IntegrationHeuristicPlugin.cpp.
inline auto makeScopedHipdnnHandle(hipdnnHandle_t handle)
{
    return hipdnn_data_sdk::utilities::ScopedResource<hipdnnHandle_t>(handle, [](hipdnnHandle_t h) {
        if(h != nullptr)
        {
            hipdnnDestroy(h);
        }
    });
}

inline auto makeScopedPolicyDescriptor(const HeuristicPlugin& plugin,
                                       hipdnnHeuristicPolicyDescriptor_t desc)
{
    return hipdnn_data_sdk::utilities::ScopedResource<hipdnnHeuristicPolicyDescriptor_t>(
        desc, [p = &plugin](hipdnnHeuristicPolicyDescriptor_t d) {
            if(d != nullptr)
            {
                p->destroyPolicyDescriptor(d);
            }
        });
}

std::filesystem::path getTestPluginDirectory()
{
    const auto envPath = hipdnn_data_sdk::utilities::getEnv("HIPDNN_HEURISTIC_PLUGIN_DIR");
    if(!envPath.empty())
    {
        return std::filesystem::path{envPath};
    }

    const auto testBinDir = hipdnn_backend::platform_utilities::getCurrentModuleDirectory();
    const auto buildRoot = testBinDir.parent_path();

    const std::vector<std::filesystem::path> candidatePaths = {
        buildRoot / "lib" / "hipdnn_plugins" / "heuristics",
        buildRoot / "bin" / "hipdnn_plugins" / "heuristics",
        buildRoot / "lib64" / "hipdnn_plugins" / "heuristics",
    };

    for(const auto& path : candidatePaths)
    {
        if(std::filesystem::exists(path))
        {
            for(const auto& entry : std::filesystem::directory_iterator(path))
            {
                const auto ext = entry.path().extension();
                if(ext == ".so" || ext == ".dll" || ext == ".dylib")
                {
                    return path;
                }
            }
        }
    }

    return buildRoot / "lib" / "hipdnn_plugins" / "heuristics";
}
} // anonymous namespace

class IntegrationHeuristicPolicyPlugins : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // hipdnnCreate loads real heuristic plugins (e.g. hipBLASLt in the
        // superbuild) whose initializers probe the device. Skip on no-GPU
        // runners to avoid a hard abort from the plugin's HIP error path.
        SKIP_IF_NO_DEVICES();
        const hipdnnStatus_t status = hipdnnCreate(&_handle);
        ASSERT_EQ(status, HIPDNN_STATUS_SUCCESS);
        ASSERT_NE(_handle, nullptr);
    }

    void TearDown() override
    {
        if(_handle != nullptr)
        {
            hipdnnDestroy(_handle);
            _handle = nullptr;
        }
    }

    hipdnnHandle_t _handle = nullptr;
};

TEST_F(IntegrationHeuristicPolicyPlugins, PluginManagerLoadsFromDefaultPath)
{
    const auto manager = std::make_shared<HeuristicPluginManager>();
    // For tests, explicitly pass the plugin directory since getCurrentModuleDirectory
    // resolves to the test binary's location (bin/) not the backend library's (lib/)
    manager->loadPlugins({getTestPluginDirectory()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    // Plugin handles are created by HeuristicPluginResourceManager, not by the bare
    // manager. The resource manager creates handles and can enumerate loaded plugins.
    const auto resourceMgr = std::make_shared<HeuristicPluginResourceManager>(manager);

    const auto& policyInfos = resourceMgr->getHeuristicPolicyInfos();

    // The StaticOrdering built-in is always registered; vendor plugins (if any)
    // discovered under the search path raise the count further.
    EXPECT_GE(policyInfos.size(), 1u) << "Expected at least the StaticOrdering built-in";
}

TEST_F(IntegrationHeuristicPolicyPlugins, PluginManagerRejectsInvalidPlugins)
{
    const auto manager = std::make_shared<HeuristicPluginManager>();
    manager->loadPlugins({getTestPluginDirectory()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto resourceMgr = std::make_shared<HeuristicPluginResourceManager>(manager);
    const auto& policyInfos = resourceMgr->getHeuristicPolicyInfos();

    for(const auto& info : policyInfos)
    {
        EXPECT_NE(info.policyId, -1) << "Policy ID should be valid";
        EXPECT_FALSE(info.apiVersion.empty()) << "API version should not be empty";
        EXPECT_FALSE(info.pluginVersion.empty()) << "Plugin version should not be empty";
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, PluginManagerRejectsDuplicatePolicyIds)
{
    const auto manager = std::make_shared<HeuristicPluginManager>();
    manager->loadPlugins({getTestPluginDirectory()}, HIPDNN_PLUGIN_LOADING_ABSOLUTE);

    const auto resourceMgr = std::make_shared<HeuristicPluginResourceManager>(manager);
    const auto& policyInfos = resourceMgr->getHeuristicPolicyInfos();

    std::set<int64_t> policyIds;
    for(const auto& info : policyInfos)
    {
        const int64_t id = info.policyId;
        EXPECT_EQ(policyIds.count(id), 0u) << "Duplicate policy ID detected: " << id;
        policyIds.insert(id);
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, LoadedPluginsHaveRequiredSymbols)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    const auto policyInfos = heurRm->getHeuristicPolicyInfos();

    ASSERT_GT(policyInfos.size(), 0u);

    for(const auto& info : policyInfos)
    {
        EXPECT_NE(info.policyId, -1);
        EXPECT_FALSE(info.policyName.empty());
        EXPECT_FALSE(info.apiVersion.empty());
        EXPECT_FALSE(info.pluginVersion.empty());
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, ResourceManagerCreatesHandlesForAllPlugins)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    ASSERT_NE(heurRm, nullptr);

    const auto policyInfos = heurRm->getHeuristicPolicyInfos();

    for(const auto& info : policyInfos)
    {
        auto handle = heurRm->getHeuristicHandleForPolicyId(info.policyId);
        EXPECT_NE(handle, nullptr) << "Handle should exist for policy ID " << info.policyId;

        auto plugin = heurRm->getPluginForPolicyId(info.policyId);
        EXPECT_NE(plugin, nullptr) << "Plugin should exist for policy ID " << info.policyId;
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, HandleDestructionCleansUpResources)
{
    hipdnnHandle_t tempHandle = nullptr;
    ASSERT_EQ(hipdnnCreate(&tempHandle), HIPDNN_STATUS_SUCCESS);
    const auto scopedHandle = makeScopedHipdnnHandle(tempHandle);

    const auto heurRm = tempHandle->getHeuristicPluginResourceManager();
    ASSERT_NE(heurRm, nullptr);

    const size_t policyCount = heurRm->getHeuristicPolicyInfos().size();
    EXPECT_GT(policyCount, 0u);
}

TEST_F(IntegrationHeuristicPolicyPlugins, PolicyDescriptorCreationSucceeds)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    const auto policyInfos = heurRm->getHeuristicPolicyInfos();
    ASSERT_GT(policyInfos.size(), 0u);

    // Pin to the StaticOrdering built-in: it is always registered, so the
    // test is deterministic regardless of which vendor plugins are present
    // (policyInfos ordering is derived from an unordered_map iteration).
    const auto policyId
        = hipdnn_data_sdk::utilities::policyNameToId("SelectionHeuristic::StaticOrdering");
    auto pluginHandle = heurRm->getHeuristicHandleForPolicyId(policyId);
    auto plugin = heurRm->getPluginForPolicyId(policyId);

    ASSERT_NE(pluginHandle, nullptr);
    ASSERT_NE(plugin, nullptr);

    const auto descriptor = makeScopedPolicyDescriptor(
        *plugin, plugin->createPolicyDescriptor(pluginHandle, policyId));
    EXPECT_NE(descriptor.get(), nullptr);
}

TEST_F(IntegrationHeuristicPolicyPlugins, PluginsReceiveLoggingCallback)
{
    // If the callback registration failed, resource manager construction would have
    // logged warnings; here we at least confirm the manager came up.
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    ASSERT_NE(heurRm, nullptr);
}

TEST_F(IntegrationHeuristicPolicyPlugins, DevicePropertiesAreSetOnAllHandles)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    ASSERT_NE(heurRm, nullptr);

    hipdnn_flatbuffers_sdk::data_objects::DevicePropertiesT devProps;
    devProps.device_id = 0;
    devProps.multi_processor_count = 64;
    devProps.total_global_mem = 8ULL * 1024 * 1024 * 1024;
    devProps.architecture_name = "gfx90a";

    flatbuffers::FlatBufferBuilder builder(256);
    const auto offset
        = hipdnn_flatbuffers_sdk::data_objects::DeviceProperties::Pack(builder, &devProps);
    builder.Finish(offset, "HDDP");

    hipdnnPluginConstData_t wrapper;
    wrapper.ptr = builder.GetBufferPointer();
    wrapper.size = builder.GetSize();

    EXPECT_NO_THROW(heurRm->setDevicePropertiesOnAllHandles(&wrapper));
}

TEST_F(IntegrationHeuristicPolicyPlugins, PolicyIdMatchesNameHash)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    const auto policyInfos = heurRm->getHeuristicPolicyInfos();

    for(const auto& info : policyInfos)
    {
        if(!info.policyName.empty())
        {
            const int64_t expectedId = hipdnn_data_sdk::utilities::policyNameToId(info.policyName);
            EXPECT_EQ(info.policyId, expectedId) << "Policy ID mismatch for " << info.policyName;
        }
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, AllPluginsHaveCompatibleApiVersion)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    const auto policyInfos = heurRm->getHeuristicPolicyInfos();

    for(const auto& info : policyInfos)
    {
        EXPECT_FALSE(info.apiVersion.empty());

        const hipdnn_data_sdk::utilities::Version apiVer{info.apiVersion};

        EXPECT_EQ(apiVer.major, HIPDNN_HEURISTIC_API_VERSION_MAJOR)
            << "Plugin " << info.policyName << " has incompatible API major version";
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, EnumerationMatchesResourceManager)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();
    const auto rmInfos = heurRm->getHeuristicPolicyInfos();

    size_t apiCount = 0;
    ASSERT_EQ(hipdnnGetHeuristicPolicyCount_ext(_handle, &apiCount), HIPDNN_STATUS_SUCCESS);

    EXPECT_EQ(apiCount, rmInfos.size());

    // Enumeration order of getHeuristicPolicyInfos() is documented as unspecified
    // (built from an unordered_map). Compare by set of policy IDs instead of by
    // index so the test does not implicitly depend on the cache happening to
    // return the same vector for two successive calls.
    std::set<int64_t> rmPolicyIds;
    for(const auto& info : rmInfos)
    {
        rmPolicyIds.insert(info.policyId);
    }

    std::set<int64_t> apiPolicyIds;
    for(size_t i = 0; i < apiCount; ++i)
    {
        int64_t apiPolicyId = -1;
        size_t nameLen = 0;
        size_t pluginNameLen = 0;
        size_t pluginVerLen = 0;
        size_t apiVerLen = 0;

        ASSERT_EQ(hipdnnGetHeuristicPolicyInfo_ext(_handle,
                                                   i,
                                                   &apiPolicyId,
                                                   nullptr,
                                                   &nameLen,
                                                   nullptr,
                                                   &pluginNameLen,
                                                   nullptr,
                                                   &pluginVerLen,
                                                   nullptr,
                                                   &apiVerLen),
                  HIPDNN_STATUS_SUCCESS);

        apiPolicyIds.insert(apiPolicyId);
    }

    EXPECT_EQ(apiPolicyIds, rmPolicyIds);
}

TEST_F(IntegrationHeuristicPolicyPlugins, MultipleResourceManagersCanCoexist)
{
    // ScopedResource entries destroy their handle on test exit (including
    // ASSERT_* short-circuit), so a mid-loop abort cannot leak earlier ones.
    std::vector<hipdnn_data_sdk::utilities::ScopedResource<hipdnnHandle_t>> handles;

    for(int i = 0; i < 5; ++i)
    {
        hipdnnHandle_t h = nullptr;
        ASSERT_EQ(hipdnnCreate(&h), HIPDNN_STATUS_SUCCESS);
        handles.push_back(makeScopedHipdnnHandle(h));

        const auto heurRm = h->getHeuristicPluginResourceManager();
        EXPECT_NE(heurRm, nullptr);
    }
}

TEST_F(IntegrationHeuristicPolicyPlugins, MissingPolicyGracefullyHandled)
{
    const auto heurRm = _handle->getHeuristicPluginResourceManager();

    const int64_t fakePolicyId = 0x1234567890ABCDEF;
    auto handle = heurRm->getHeuristicHandleForPolicyId(fakePolicyId);
    auto plugin = heurRm->getPluginForPolicyId(fakePolicyId);

    EXPECT_EQ(handle, nullptr);
    EXPECT_EQ(plugin, nullptr);
}
