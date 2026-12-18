// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <hipdnn_test_sdk/utilities/ProcessUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "IngestorIntegrationSupport.hpp"
#include "ScopedPluginLogCapture.hpp"

/**
 * @file IntegrationGpuLazyEngineReload.cpp
 * @brief The lazy runtime across plugin reloads under HIPDNN_PLUGIN_UNLOAD_EAGER (RFC 0028
 *        § 4.4), through the public backend API as IntegrationPluginUnloadCycles drives the
 *        backend's own test plugins: every load advertises the same engines and completes them
 *        again, and an engine that declined in one load is retried and logs its decline once
 *        in the next.
 *
 * The lazy state lives in objects the provider library owns, so a reload starts from nothing
 * only when the library is really unmapped. A platform that keeps the provider mapped after its
 * last handle (the library is not unloaded by the loader) cannot show a reload; the cases skip
 * there and say so, as they do on a host with no device. HKP_REQUIRE_RELOAD, which the
 * hip-kernel-provider-lazy-reload CTest entry sets, turns the stays-mapped skips into failures,
 * so every case of that entry that passes on a device saw a reload. A run with no device still
 * skips, and that entry reports it as Skipped.
 *
 * The decline case needs the LazyDecline fixture root (two UEDs that pass the UED stage and
 * decline when they complete) on the descriptor path; only the hip-kernel-provider-lazy-reload
 * CTest entry puts it there. Every other run skips that case.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{
namespace
{

using hipdnn_frontend::DataType;
using hipdnn_frontend::PointwiseMode;
using hipdnn_frontend::graph::Graph;
using hipdnn_frontend::graph::PointwiseAttributes;
using hipdnn_frontend::graph::TensorAttributes;

/// The integration set's pointwise engine. Its UED carries no `operations`, so the first
/// graph query of a load completes it.
constexpr const char* POINTWISE_ENGINE = "hipkernel:Pointwise";

constexpr std::array<const char*, 2> DECLINING_ENGINES{"hipkerneltest:LazyDeclineMissingKmd",
                                                       "hipkerneltest:LazyDeclineNoPack"};

constexpr std::size_t LOADS = 2;

struct AdvertisedEngine
{
    int64_t id = 0;
    std::string name;

    bool operator==(const AdvertisedEngine& other) const
    {
        return id == other.id && name == other.name;
    }
};

std::ostream& operator<<(std::ostream& stream, const AdvertisedEngine& engine)
{
    return stream << engine.name << " (" << engine.id << ")";
}

/// Every engine @p handle's plugins advertise, in the backend's order (by name).
std::vector<AdvertisedEngine> advertisedEngines(hipdnnHandle_t handle)
{
    size_t count = 0;
    EXPECT_EQ(hipdnnGetEngineCount_ext(handle, &count), HIPDNN_STATUS_SUCCESS);
    std::vector<AdvertisedEngine> engines;
    engines.reserve(count);
    for(size_t index = 0; index < count; ++index)
    {
        int64_t engineId = 0;
        size_t nameLength = 0;
        size_t pluginLength = 0;
        size_t versionLength = 0;
        size_t typeLength = 0;
        EXPECT_EQ(hipdnnGetEngineInfo_ext(handle,
                                          index,
                                          &engineId,
                                          nullptr,
                                          &nameLength,
                                          nullptr,
                                          &pluginLength,
                                          nullptr,
                                          &versionLength,
                                          nullptr,
                                          &typeLength),
                  HIPDNN_STATUS_SUCCESS);
        std::string name(nameLength, '\0');
        std::string plugin(pluginLength, '\0');
        std::string version(versionLength, '\0');
        std::string type(typeLength, '\0');
        EXPECT_EQ(hipdnnGetEngineInfo_ext(handle,
                                          index,
                                          &engineId,
                                          name.data(),
                                          &nameLength,
                                          plugin.data(),
                                          &pluginLength,
                                          version.data(),
                                          &versionLength,
                                          type.data(),
                                          &typeLength),
                  HIPDNN_STATUS_SUCCESS);
        name.resize(std::strlen(name.c_str()));
        engines.push_back(AdvertisedEngine{engineId, std::move(name)});
    }
    return engines;
}

bool advertises(const std::vector<AdvertisedEngine>& engines, const std::string& name)
{
    return std::any_of(engines.begin(), engines.end(), [&name](const AdvertisedEngine& engine) {
        return engine.name == name;
    });
}

/// A FLOAT add of two scalars: one pointwise node, which the integration set's pointwise
/// engine serves.
std::shared_ptr<Graph> buildPointwiseAddGraph()
{
    auto graph = std::make_shared<Graph>();
    graph->set_name("lazy_reload_pointwise")
        .set_io_data_type(DataType::FLOAT)
        .set_intermediate_data_type(DataType::FLOAT)
        .set_compute_data_type(DataType::FLOAT);
    const auto scalar = [](int64_t uid, const char* name) {
        auto tensor = std::make_shared<TensorAttributes>();
        tensor->set_uid(uid)
            .set_name(name)
            .set_dim({1, 1, 1, 1})
            .set_stride({1, 1, 1, 1})
            .set_data_type(DataType::FLOAT);
        return tensor;
    };
    PointwiseAttributes attributes;
    attributes.set_name("add").set_mode(PointwiseMode::ADD);
    const auto output = graph->pointwise(scalar(1, "A"), scalar(2, "B"), attributes);
    output->set_uid(3).set_name("C").set_output(true).set_data_type(DataType::FLOAT);
    return graph;
}

/// Captured log lines holding @p text.
size_t countLogsContaining(const ScopedPluginLogCapture& capture, const std::string& text)
{
    const auto logs = capture.recorder().getRecordedLogs();
    return static_cast<size_t>(std::count_if(logs.begin(), logs.end(), [&text](const auto& log) {
        return log.message.find(text) != std::string::npos;
    }));
}

std::string completionLine(const std::string& name)
{
    return "ingestor: engine '" + name + "' completed (";
}

std::string declineLine(const std::string& name)
{
    return "'" + name + "' declined at completion";
}

constexpr const char* STAYS_MAPPED = "the provider stays mapped with no handle under "
                                     "HIPDNN_PLUGIN_UNLOAD_EAGER, so a reload keeps its lazy state";

constexpr const char* STAYED_MAPPED = "the provider stayed mapped after its last handle under "
                                      "HIPDNN_PLUGIN_UNLOAD_EAGER, so no reload follows";

/// True when HKP_REQUIRE_RELOAD is set: a provider that stays mapped fails instead of skipping.
/// A run with no device still skips.
bool reloadRequired()
{
    return !hipdnn_data_sdk::utilities::getEnv("HKP_REQUIRE_RELOAD").empty();
}

class IntegrationGpuLazyEngineReload : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();

        const auto pluginPath = std::filesystem::weakly_canonical(
            hipdnn_data_sdk::utilities::getCurrentExecutableDirectory() / PLUGIN_PATH);
        const std::string pluginPathText = pluginPath.string();
        const std::array<const char*, 1> paths = {pluginPathText.c_str()};
        ASSERT_EQ(hipdnnSetEnginePluginPaths_ext(
                      paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                  HIPDNN_STATUS_SUCCESS);
        _pluginPaths = true;
        // With no live handle, switching to eager unloading unloads the plugins at once.
        ASSERT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER), HIPDNN_STATUS_SUCCESS);
        _unloadMode = true;
        if(hipdnn_test_sdk::utilities::isLibraryLoaded(detail::loadedProviderPluginPath()))
        {
            if(reloadRequired())
            {
                FAIL() << "HKP_REQUIRE_RELOAD is set, but " << STAYS_MAPPED;
            }
            GTEST_SKIP() << STAYS_MAPPED;
        }
    }

    void TearDown() override
    {
        if(_unloadMode)
        {
            EXPECT_EQ(hipdnnSetPluginUnloadMode_ext(HIPDNN_DEFAULT_PLUGIN_UNLOADING_MODE),
                      HIPDNN_STATUS_SUCCESS);
        }
        if(_pluginPaths)
        {
            // The first call empties the path set this fixture replaced and the second returns
            // to the default additive discovery, so later tests in the process start from the
            // default configuration.
            EXPECT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ABSOLUTE),
                      HIPDNN_STATUS_SUCCESS);
            EXPECT_EQ(hipdnnSetEnginePluginPaths_ext(0, nullptr, HIPDNN_PLUGIN_LOADING_ADDITIVE),
                      HIPDNN_STATUS_SUCCESS);
        }
    }

    /// One load: a handle, the engines it advertises, one graph query that completes every
    /// untagged engine, then the handle's release, which unloads the provider. @p unloaded
    /// is false when the provider stayed mapped after its last handle.
    static void runOneLoad(std::vector<AdvertisedEngine>& advertised, bool& unloaded)
    {
        hipdnnHandle_t handle = nullptr;
        ASSERT_EQ(hipdnnCreate(&handle), HIPDNN_STATUS_SUCCESS);
        advertised = advertisedEngines(handle);
        {
            const auto graph = buildPointwiseAddGraph();
            const auto built = graph->build_operation_graph(handle);
            EXPECT_EQ(built.code, hipdnn_frontend::ErrorCode::OK) << built.err_msg;
            // Which engines rank the graph is not asserted here, only what the query
            // completed.
            std::vector<int64_t> ranked;
            static_cast<void>(graph->get_ranked_engine_ids(ranked));
        }
        ASSERT_EQ(hipdnnDestroy(handle), HIPDNN_STATUS_SUCCESS);
        unloaded = !hipdnn_test_sdk::utilities::isLibraryLoaded(detail::loadedProviderPluginPath());
    }

private:
    bool _unloadMode = false;
    bool _pluginPaths = false;
};

// RFC 0028 § 4.4: every load advertises the same engines, from the UED stage alone, and its
// first graph query completes the untagged pointwise engine again: one completion line per
// load, so no completed state survives the unload.
TEST_F(IntegrationGpuLazyEngineReload, EveryLoadAdvertisesTheSameEnginesAndCompletesThemAgain)
{
    const ScopedPluginLogCapture capture(this);
    std::vector<std::vector<AdvertisedEngine>> loads;
    for(size_t load = 0; load < LOADS; ++load)
    {
        SCOPED_TRACE("load " + std::to_string(load + 1));
        std::vector<AdvertisedEngine> advertised;
        bool unloaded = false;
        ASSERT_NO_FATAL_FAILURE(runOneLoad(advertised, unloaded));
        ASSERT_TRUE(advertises(advertised, POINTWISE_ENGINE))
            << "the provider advertises no '" << POINTWISE_ENGINE << "'";
        EXPECT_EQ(countLogsContaining(capture, completionLine(POINTWISE_ENGINE)), load + 1)
            << capture.recorder().getRecordedLogsAsString();
        loads.push_back(std::move(advertised));
        if(!unloaded)
        {
            if(reloadRequired())
            {
                FAIL() << "HKP_REQUIRE_RELOAD is set, but " << STAYED_MAPPED;
            }
            GTEST_SKIP() << STAYED_MAPPED;
        }
    }
    EXPECT_EQ(loads.front(), loads.back());
}

// RFC 0028 § 4.4: an engine that declined in one load is retried in the next and logs its
// decline once per load; it stays advertised in every load.
TEST_F(IntegrationGpuLazyEngineReload, ADeclinedEngineIsRetriedOnceInEveryLoad)
{
    const ScopedPluginLogCapture capture(this);
    for(size_t load = 0; load < LOADS; ++load)
    {
        SCOPED_TRACE("load " + std::to_string(load + 1));
        std::vector<AdvertisedEngine> advertised;
        bool unloaded = false;
        ASSERT_NO_FATAL_FAILURE(runOneLoad(advertised, unloaded));
        if(load == 0 && !advertises(advertised, DECLINING_ENGINES.front()))
        {
            if(!hipdnn_data_sdk::utilities::getEnv("HKP_REQUIRE_LAZY_DECLINE_ROOT").empty())
            {
                FAIL() << "HKP_REQUIRE_LAZY_DECLINE_ROOT is set, but the provider advertises "
                          "no LazyDecline fixture engine";
            }
            GTEST_SKIP() << "the LazyDecline fixture root is on the descriptor path only under "
                            "the hip-kernel-provider-lazy-reload CTest entry";
        }
        for(const char* name : DECLINING_ENGINES)
        {
            EXPECT_TRUE(advertises(advertised, name)) << "'" << name << "' is not advertised";
            EXPECT_EQ(countLogsContaining(capture, declineLine(name)), load + 1)
                << capture.recorder().getRecordedLogsAsString();
            EXPECT_EQ(countLogsContaining(capture, completionLine(name)), 0u)
                << capture.recorder().getRecordedLogsAsString();
        }
        if(!unloaded)
        {
            if(reloadRequired())
            {
                FAIL() << "HKP_REQUIRE_RELOAD is set, but " << STAYED_MAPPED;
            }
            GTEST_SKIP() << STAYED_MAPPED;
        }
    }
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine::integration
