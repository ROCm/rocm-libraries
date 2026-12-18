// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/VersionUtils.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_prediction_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/EnginePluginApi.h>
#include <hipdnn_plugin_sdk/PluginApi.h>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/OperationFamily.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "LazyEngineTestSupport.hpp"
#include "TestDescriptorRoot.hpp"
#include "core/ApplicabilityManager.hpp"
#include "core/ApplicabilityPool.hpp"
#include "core/Container.hpp"
#include "core/Context.hpp"
#include "core/GraphSchema.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"
#include "engines/kernel_ingestor_engine/LazyIngestorEngine.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/PointwiseTestGraphs.hpp"

#ifdef HIPDNN_ENGINE_HIP_FLASH2
#include "engines/hip_flash2_engine/HipFlash2Engine.hpp"
#include "engines/hip_flash2_engine/HipFlash2FwdPlanBuilder_v2.hpp"
#endif
#ifdef HIPDNN_ENGINE_ASM_SDPA
#include "engines/asm_sdpa_engine/AsmSdpaEngine.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaBwdPlanBuilder.hpp"
#include "engines/asm_sdpa_engine/plans/SdpaFwdPlanBuilder.hpp"
#endif

/**
 * @file TestLazyIngestorEngine.cpp
 * @brief The lazy runtime wiring of RFC 0028: the proxy engine (LazyIngestorEngine.hpp), the
 *        ApplicabilityManager's operation gate on the three applicability paths and its
 *        once-per-call graph mask, by-id completion, the completion log line, construction
 *        declines, eager parity of a completed engine's revisions and predictions, the
 *        device-resolver seam and the in-process differential against an eagerly built
 *        manager.
 *
 * Completion is memoized for the plugin-library load, so every case that observes it starts
 * from a fresh runtime and reads the runtime's catalog through completionState(), which
 * completes nothing. TestLazyIngestorEngine's cases exercise the engines of the unit root and
 * fakes, so they start over through resetLazyRuntimeForTesting(), which reads only the UEDs;
 * the eager reference state they never read is not rebuilt per case.
 *
 * The TestLazyDecline* cases need the decline fixture root on the descriptor path from the
 * start of the process (LazyEngineTestSupport.hpp); every other run skips them. TestLazyDecline
 * observes the lazy runtime alone, so it also starts over through resetLazyRuntimeForTesting().
 *
 * TestLazyShippedIngestorEngine holds the cases that load or complete engines across every
 * descriptor root the binary searches, the shipped tree included where the binary adds it:
 * every set the eager loader keeps, or every engine a Container query considers. They compare
 * against the eager reference, so each starts from rediscoverSharedStatesForTesting(), which
 * re-validates every descriptor root. HIP_KERNEL_PROVIDER_test_categories.yaml runs it from
 * the standard tier up.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using hip_kernel_provider::core::ApplicabilityManager;
using hip_kernel_provider::core::ApplicabilityPool;
using hip_kernel_provider::core::Container;
using hip_kernel_provider::core::WorkerBudget;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::ingestor::CompletionState;
using hipdnn_plugin_sdk::ingestor::OperationsMatch;
using hipdnn_plugin_sdk::ingestor::UedRecord;
using hipdnn_test_sdk::utilities::LogRecording;
using hipdnn_test_sdk::utilities::MockEngineConfig;
using hipdnn_test_sdk::utilities::SharedLogRecorder;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
namespace test_graphs = hipdnn_test_sdk::utilities;
namespace packs = hip_kernel_provider::kernel_ingestor_engine::testing;

using namespace hip_kernel_provider::testing;

using Engine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;
using EngineConfig = ::testing::NiceMock<MockEngineConfig>;

constexpr const char* POINTWISE_ENGINE = "hipkernel:Pointwise";
constexpr const char* COMPANION_ENGINE = "hipkernel:BatchnormInferencePointwise";

/// The UED record the current lazy runtime holds for @p name, or null.
std::optional<UedRecord> findRecord(const std::string& name)
{
    const auto runtime = lazyRuntime();
    for(const auto& record : runtime->catalog().records())
    {
        if(record.name == name)
        {
            return record;
        }
    }
    return std::nullopt;
}

/// Where @p engineId's completion stands in the current runtime. Completes nothing.
CompletionState stateOf(int64_t engineId)
{
    return lazyRuntime()->catalog().completionState(engineId);
}

/// @p record with its `operations` and `operations_match` replaced, so the gate can be pinned
/// on engines of the unit root, which carries no tag.
UedRecord retagged(UedRecord record, std::vector<std::string> operations, OperationsMatch match)
{
    record.operations = std::move(operations);
    record.operationsMatch = match;
    return record;
}

/// The operation mask the gate of @p record holds.
hipdnn_plugin_sdk::ingestor::OperationMask maskOf(const UedRecord& record)
{
    hipdnn_plugin_sdk::ingestor::EngineDescriptor engine{};
    engine.name = record.name;
    engine.operations = record.operations;
    return hipdnn_plugin_sdk::ingestor::engineOperationMask(engine);
}

/// A config naming @p engineId, invalid so no engine reads a knob or a ranking metric from it.
void stubAsConfigOf(EngineConfig& config, int64_t engineId)
{
    ON_CALL(config, isValid()).WillByDefault(::testing::Return(false));
    ON_CALL(config, engineId()).WillByDefault(::testing::Return(engineId));
}

/// A graph that carries only its nodes' `NodeAttributes` tags, each over an empty attributes
/// table. A raw tag may lie above `NodeAttributes::MAX`, as one serialized by a newer build
/// does. Engines asked about it throw from their graph views; the gate reads only the tags.
/// Counts nodeCount() calls: graphOperationMask() makes exactly one per mask it computes, and
/// neither the schema floor (which reads getGraph()) nor the fake engines below make any.
class NodeTagGraph : public IGraph
{
public:
    explicit NodeTagGraph(const std::vector<uint8_t>& tags)
    {
        flatbuffers::FlatBufferBuilder builder;
        std::vector<flatbuffers::Offset<data_objects::Node>> nodes;
        for(const auto tag : tags)
        {
            const auto type = static_cast<NodeAttributes>(tag);
            flatbuffers::Offset<void> attributes;
            if(type != NodeAttributes::NONE)
            {
                const auto start = builder.StartTable();
                attributes = flatbuffers::Offset<void>(builder.EndTable(start));
            }
            nodes.push_back(data_objects::CreateNode(
                builder, 0, data_objects::DataType::FLOAT, type, attributes));
        }
        const auto nodeVector = builder.CreateVector(nodes);
        data_objects::GraphBuilder graph(builder);
        graph.add_nodes(nodeVector);
        builder.Finish(graph.Finish());
        _buffer = builder.Release();
        _graph = flatbuffers::GetRoot<data_objects::Graph>(_buffer.data());
    }

    const data_objects::Graph& getGraph() const override
    {
        return *_graph;
    }

    bool isValid() const override
    {
        return true;
    }

    uint32_t nodeCount() const override
    {
        ++_nodeCountCalls;
        return _graph->nodes() == nullptr ? 0 : _graph->nodes()->size();
    }

    std::size_t nodeCountCalls() const
    {
        return _nodeCountCalls;
    }

    bool hasOnlySupportedAttributes(std::set<NodeAttributes> /*supported*/) const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const data_objects::Node& getNode(uint32_t index) const override
    {
        return *_graph->nodes()->Get(index);
    }

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper&
        getNodeWrapper(uint32_t /*index*/) const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const std::vector<std::unique_ptr<hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper>>&
        nodeWrappers() const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

    const std::unordered_map<int64_t, const data_objects::TensorAttributes*>&
        getTensorMap() const override
    {
        throw std::logic_error("NodeTagGraph carries node tags only");
    }

private:
    flatbuffers::DetachedBuffer _buffer;
    const data_objects::Graph* _graph = nullptr;
    mutable std::size_t _nodeCountCalls = 0;
};

/// A device resolver that reports one scripted device and counts how often it is consulted.
class ScriptedDeviceResolver final : public hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>
{
public:
    ScriptedDeviceResolver(hipdnn_plugin_sdk::ingestor::DeviceId device, std::string arch)
        : _device(device)
    {
        _properties.gcnArchName = std::move(arch);
        _properties.warpSize = 64;
        _properties.multiProcessorCount = 304;
        _properties.totalGlobalMem = std::size_t{192} << 30;
        _properties.memoryBusWidth = 8192;
        _properties.memoryClockRate = 1300000;
        _properties.sharedMemPerBlock = 65536;
    }

    hipdnn_plugin_sdk::ingestor::DeviceId deviceId(const Handle& /*handle*/) const override
    {
        _deviceIdCalls.fetch_add(1, std::memory_order_relaxed);
        return _device;
    }

    const hipdnn_plugin_sdk::ingestor::DeviceProperties&
        deviceProperties(hipdnn_plugin_sdk::ingestor::DeviceId /*deviceId*/) const override
    {
        _propertyCalls.fetch_add(1, std::memory_order_relaxed);
        return _properties;
    }

    std::size_t deviceIdCalls() const
    {
        return _deviceIdCalls.load(std::memory_order_relaxed);
    }

    std::size_t propertyCalls() const
    {
        return _propertyCalls.load(std::memory_order_relaxed);
    }

private:
    hipdnn_plugin_sdk::ingestor::DeviceId _device;
    hipdnn_plugin_sdk::ingestor::DeviceProperties _properties;
    mutable std::atomic<std::size_t> _deviceIdCalls{0};
    mutable std::atomic<std::size_t> _propertyCalls{0};
};

/// The engine a Container built before the lazy runtime existed served for @p engineId: a
/// hand-written engine built as Container's engine table builds it, or the eager ingestor
/// engine over discoverDescriptorSets() and discoveredSharedState(). Null for an id neither
/// knows.
std::unique_ptr<Engine> eagerEngine(int64_t engineId)
{
#ifdef HIPDNN_ENGINE_HIP_FLASH2
    if(engineId == hipdnn_data_sdk::utilities::HIP_FLASH2_ENGINE_ID)
    {
        auto engine = std::make_unique<hip_flash2_engine::HipFlash2Engine>();
        engine->addPlanBuilder(std::make_unique<hip_flash2_engine::HipFlash2FwdPlanBuilder>());
        return engine;
    }
#endif
#ifdef HIPDNN_ENGINE_ASM_SDPA
    if(engineId == hipdnn_data_sdk::utilities::ASM_SDPA_ENGINE_ID)
    {
        auto engine = std::make_unique<asm_sdpa_engine::AsmSdpaEngine>();
        engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaFwdPlanBuilder>());
        engine->addPlanBuilder(std::make_unique<asm_sdpa_engine::SdpaBwdPlanBuilder>());
        return engine;
    }
#endif
    for(const auto& set : discoverDescriptorSets())
    {
        if(hipdnn_data_sdk::utilities::engineNameToId(set.engine.name) == engineId)
        {
            return hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                withComputedBehaviorNotes(set),
                discoveredSharedState(set.engine.id),
                deviceResolver());
        }
    }
    return nullptr;
}

/**
 * @brief RFC 0028 § 4.1: the manager a Container built before the lazy runtime: every
 * advertised engine built eagerly and added in the advertised order, with the schema @p lazy
 * registered it under, and no operation gate.
 *
 * Same keys in the same insertion order as the lazy Container's manager, so the two iterate
 * alike whatever the standard library's `unordered_map` does, and their getAllEngineIds() and
 * getApplicableEngineIds() are comparable, order included. An advertised id with no eager
 * engine (an engine whose completion declines) fails the calling test.
 */
std::unique_ptr<ApplicabilityManager> buildEagerReferenceManager(ApplicabilityPool& pool,
                                                                 const ApplicabilityManager& lazy)
{
    auto manager = std::make_unique<ApplicabilityManager>(pool);
    for(const auto engineId : advertisedEngineIds())
    {
        const char* name = nullptr;
        EXPECT_EQ(Container::getEngineName(engineId, &name), HIPDNN_PLUGIN_STATUS_SUCCESS);
        const std::string label = name == nullptr ? std::string() : std::string(name);
        auto engine = eagerEngine(engineId);
        if(engine == nullptr)
        {
            ADD_FAILURE() << "no eager engine for the advertised engine '" << label << "'";
            continue;
        }
        manager->addEngine(std::move(engine), label, lazy.maxGraphSchema(engineId));
    }
    return manager;
}

/// The graphs the differential and the gate's census query: one per operation family the
/// shipped engines claim, a fused graph, and one family no ingestor engine claims.
std::vector<std::pair<std::string, flatbuffers::FlatBufferBuilder>> corpusGraphs()
{
    std::vector<std::pair<std::string, flatbuffers::FlatBufferBuilder>> graphs;
    graphs.emplace_back("matmul", test_graphs::createValidMatmulGraph());
    graphs.emplace_back("pointwise", packs::buildPointwiseGraph());
    graphs.emplace_back("convolution", test_graphs::createValidConvFwdGraph());
    graphs.emplace_back("convolution + pointwise", test_graphs::createValidConvFwdBiasActivGraph());
    graphs.emplace_back("sdpa", test_graphs::createValidSdpaFwdGraph());
    graphs.emplace_back("rmsnorm", test_graphs::createValidRMSNormGraph());
    return graphs;
}

/// The three ApplicabilityManager configurations (RFC 0028 § 4.1). Proxies are always staged, so
/// the staged walk needs two of them, and the other two hold one proxy each. A lone proxy takes
/// the base class's loop when the gate admits it; a proxy the gate holds back guards the call,
/// which then takes the sequential loop.
enum class Path
{
    STAGED,
    GUARDED_SEQUENTIAL,
    BASE,
};

std::string describe(Path path)
{
    if(path == Path::STAGED)
    {
        return "the staged walk";
    }
    if(path == Path::GUARDED_SEQUENTIAL)
    {
        return "the guarded sequential loop";
    }
    return "a lone proxy (the base class's loop)";
}

constexpr std::array<Path, 3> PATHS{Path::STAGED, Path::GUARDED_SEQUENTIAL, Path::BASE};

/// FakeEngine on the staged interface, deciding in its first stage.
class StagedFakeEngine final : public FakeEngine,
                               public hipdnn_plugin_sdk::ingestor::IStagedApplicability<Handle>
{
public:
    using FakeEngine::FakeEngine;

    hipdnn_plugin_sdk::ingestor::StagedApplicability beginApplicability(
        Handle& /*handle*/,
        const IGraph& /*graph*/,
        hipdnn_plugin_sdk::ingestor::ApplicabilityScope& /*scope*/) const override
    {
        hipdnn_plugin_sdk::ingestor::StagedApplicability decided;
        decided.decided = true;
        decided.verdict = true;
        return decided;
    }

    bool finishApplicability(
        hipdnn_plugin_sdk::ingestor::PendingApplicability&& /*pending*/) const override
    {
        return true;
    }
};

std::unique_ptr<Engine> fakeEngine(int64_t engineId, bool staged)
{
    if(staged)
    {
        return std::make_unique<StagedFakeEngine>(engineId);
    }
    return std::make_unique<FakeEngine>(engineId);
}

/// The ids the proxies of @p records admit for @p graph on @p path, in bare managers each
/// proxy is registered in as the Container registers it (addLazyIngestorEngine(), gated). On
/// the two single-proxy paths each record gets a manager of its own and the result is the
/// union, as a set.
std::set<int64_t> admittedOn(Path path,
                             const std::vector<UedRecord>& records,
                             const IGraph& graph,
                             Handle& handle)
{
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    std::set<int64_t> ids;
    const auto query = [&](ApplicabilityManager& manager) {
        for(const auto id : manager.getApplicableEngineIds(handle, graph))
        {
            ids.insert(id);
        }
    };

    if(path == Path::STAGED)
    {
        ApplicabilityManager manager{pool};
        for(const auto& record : records)
        {
            addLazyIngestorEngine(manager, record, lazyRuntime());
        }
        EXPECT_GE(manager.stagedEngineCount(), 2u) << "the staged walk needs two staged engines";
        query(manager);
        return ids;
    }

    for(const auto& record : records)
    {
        ApplicabilityManager manager{pool};
        if(path == Path::GUARDED_SEQUENTIAL)
        {
            addBelowTheFloorEngine(manager);
        }
        addLazyIngestorEngine(manager, record, lazyRuntime());
        EXPECT_EQ(manager.stagedEngineCount(), 1u);
        query(manager);
    }
    ids.erase(BELOW_THE_FLOOR_ID);
    return ids;
}

/// The engines of the unit root the gate cases retag. Fails the calling test when this build
/// staged no unit root.
std::pair<UedRecord, UedRecord> unitRecords()
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    const auto companion = findRecord(COMPANION_ENGINE);
    EXPECT_TRUE(pointwise.has_value()) << "no UED record for '" << POINTWISE_ENGINE << "'";
    EXPECT_TRUE(companion.has_value()) << "no UED record for '" << COMPANION_ENGINE << "'";
    return {pointwise.value_or(UedRecord{}), companion.value_or(UedRecord{})};
}

/// What an engine answered a description-only ENGINE prediction, or the message it threw.
struct PredictionAnswer
{
    std::string thrown;
    data_objects::PredictionStatus status = data_objects::PredictionStatus::UNAVAILABLE;
    std::string reason;
    std::string bindingJson;

    bool operator==(const PredictionAnswer& other) const
    {
        return thrown == other.thrown && status == other.status && reason == other.reason
               && bindingJson == other.bindingJson;
    }
};

std::ostream& operator<<(std::ostream& stream, const PredictionAnswer& answer)
{
    return stream << "{thrown '" << answer.thrown << "', status "
                  << data_objects::EnumNamePredictionStatus(answer.status) << ", reason '"
                  << answer.reason << "', binding " << answer.bindingJson << "}";
}

PredictionAnswer predictionOf(const std::function<data_objects::EnginePredictionT()>& predict)
{
    PredictionAnswer answer;
    try
    {
        const auto prediction = predict();
        answer.status = prediction.status;
        answer.reason = prediction.reason;
        answer.bindingJson = prediction.binding_json;
    }
    catch(const std::exception& error)
    {
        answer.thrown = error.what();
    }
    return answer;
}

class TestLazyIngestorEngine : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // A fresh lazy runtime: no engine completed, no index, no decline.
        resetLazyRuntimeForTesting();
    }

    Handle _handle;
};

/// The cases that load or complete engines across every descriptor root, the shipped tree
/// included; standard tier.
class TestLazyShippedIngestorEngine : public TestLazyIngestorEngine
{
protected:
    void SetUp() override
    {
        // A fresh runtime and fresh eager reference states, so the parity cases compare a
        // lazy completion with states validation built in this case.
        rediscoverSharedStatesForTesting();
    }
};

// RFC 0028 § 7.1 device-resolver seam: an engine built while a resolver is substituted
// resolves its device through it.
TEST_F(TestLazyIngestorEngine, AnEngineBuiltUnderASubstitutedResolverSeesItsDevice)
{
    const auto record = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(record.has_value());

    const ScriptedDeviceResolver resolver(0, "gfx942:sramecc+:xnack-");
    {
        const ScopedDeviceResolver substituted(resolver);
        EXPECT_EQ(&deviceResolver(), &resolver);

        const auto engine = makeLazyIngestorEngine(*record, lazyRuntime());
        const auto graph = packs::buildPointwiseGraph();
        // Only which resolver the engine consulted is asserted here.
        static_cast<void>(exceptionMessageOf(
            [&] { static_cast<void>(engine->isApplicable(_handle, wrap(graph))); }));
        EXPECT_GT(resolver.deviceIdCalls(), 0u) << "the engine never asked for its device";
        EXPECT_GT(resolver.propertyCalls(), 0u) << "the engine never read its device's arch";
    }
    EXPECT_NE(&deviceResolver(), &resolver) << "the seam did not restore the provider's resolver";
}

// RFC 0028 § 4.1: the lazy Container's manager holds the keys of the eager construction in
// the same order and admits the same ids, in the same order, for every corpus graph. Device
// facts come from a scripted resolver, one arch at a time, so engines are asked on a host
// without a GPU.
TEST_F(TestLazyShippedIngestorEngine,
       TheContainersManagerMatchesAnEagerlyBuiltReferenceInIdsAndOrder)
{
    for(const char* arch : {"gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"})
    {
        SCOPED_TRACE(arch);
        rediscoverSharedStatesForTesting();
        const ScriptedDeviceResolver resolver(0, arch);
        const ScopedDeviceResolver substituted(resolver);
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};

        Container container;
        auto& lazy = container.getEngineManager();
        const auto reference = buildEagerReferenceManager(pool, lazy);

        EXPECT_EQ(reference->getAllEngineIds(), lazy.getAllEngineIds());
        for(const auto& [label, graph] : corpusGraphs())
        {
            SCOPED_TRACE(label);
            EXPECT_EQ(lazy.getApplicableEngineIds(_handle, wrap(graph)),
                      reference->getApplicableEngineIds(_handle, wrap(graph)));
        }
    }
}

// RFC 0028 § 4.4: hand-written engines first, then one engine per UED record in record order,
// under the record's name. The eager loader's engines are the records it keeps, in the same
// order; a record it does not keep is one whose completion declines.
TEST_F(TestLazyShippedIngestorEngine, AdvertisesHandWrittenEnginesThenEveryUedRecordInRecordOrder)
{
    const auto runtime = lazyRuntime();
    const auto& records = runtime->catalog().records();
    ASSERT_FALSE(records.empty());

    std::vector<int64_t> expected;
#ifdef HIPDNN_ENGINE_HIP_FLASH2
    expected.push_back(hipdnn_data_sdk::utilities::HIP_FLASH2_ENGINE_ID);
#endif
#ifdef HIPDNN_ENGINE_ASM_SDPA
    expected.push_back(hipdnn_data_sdk::utilities::ASM_SDPA_ENGINE_ID);
#endif
    for(const auto& record : records)
    {
        expected.push_back(record.engineId);
        const char* name = nullptr;
        ASSERT_EQ(Container::getEngineName(record.engineId, &name), HIPDNN_PLUGIN_STATUS_SUCCESS);
        EXPECT_EQ(std::string(name), record.name);
    }
    EXPECT_EQ(advertisedEngineIds(), expected);

    std::vector<int64_t> eager;
    for(const auto& set : discoverDescriptorSets())
    {
        eager.push_back(hipdnn_data_sdk::utilities::engineNameToId(set.engine.name));
    }
    auto next = records.begin();
    for(const auto engineId : eager)
    {
        next = std::find_if(next, records.end(), [engineId](const auto& record) {
            return record.engineId == engineId;
        });
        ASSERT_NE(next, records.end()) << "the eager loader keeps engine " << engineId
                                       << " out of record order, or no UED record advertises it";
    }
    for(const auto& record : records)
    {
        if(std::find(eager.begin(), eager.end(), record.engineId) == eager.end())
        {
            EXPECT_EQ(runtime->complete(record.engineId, CompletionTrigger::BY_ID), nullptr)
                << "'" << record.name << "' completed although the eager loader drops it";
        }
    }
}

// RFC 0028 § 3.1: constructing a Container completes nothing and reads no non-UED descriptor;
// every record sits in the manager as a proxy.
TEST_F(TestLazyIngestorEngine, AContainerHoldsAnUncompletedProxyForEveryRecord)
{
    Container container;
    const auto engineIds = container.getEngineManager().getAllEngineIds();
    const auto runtime = lazyRuntime();
    for(const auto& record : runtime->catalog().records())
    {
        EXPECT_NE(std::find(engineIds.begin(), engineIds.end(), record.engineId), engineIds.end())
            << "no engine for UED record '" << record.name << "'";
        EXPECT_EQ(stateOf(record.engineId), CompletionState::NOT_STARTED) << record.name;
    }
    EXPECT_FALSE(runtime->catalog().indexBuilt())
        << "constructing a Container read descriptors beyond the UEDs";
}

// RFC 0028 § 7.1: an engine whose tag does not consider the graph is never completed by it, on
// any of the three paths; retagged to consider it, it completes on each. The admitted ids agree
// across the paths.
TEST_F(TestLazyIngestorEngine, TheGateKeepsAGraphOutsideAnEnginesTagFromCompletingItOnEveryPath)
{
    const auto [pointwise, companion] = unitRecords();
    ASSERT_FALSE(HasFailure());
    const auto graph = packs::buildPointwiseGraph();
    const auto outsideCompanion = retagged(companion, {"matmul"}, OperationsMatch::ANY);

    std::vector<std::set<int64_t>> admitted;
    for(const auto path : PATHS)
    {
        SCOPED_TRACE(describe(path));

        resetLazyRuntimeForTesting();
        const auto skipped = admittedOn(
            path,
            {retagged(pointwise, {"convolution"}, OperationsMatch::ANY), outsideCompanion},
            wrap(graph),
            _handle);
        EXPECT_TRUE(skipped.empty());
        EXPECT_EQ(stateOf(pointwise.engineId), CompletionState::NOT_STARTED);
        EXPECT_EQ(stateOf(companion.engineId), CompletionState::NOT_STARTED);

        resetLazyRuntimeForTesting();
        admitted.push_back(
            admittedOn(path,
                       {retagged(pointwise, {"pointwise"}, OperationsMatch::ANY), outsideCompanion},
                       wrap(graph),
                       _handle));
        EXPECT_EQ(stateOf(pointwise.engineId), CompletionState::COMPLETED);
        EXPECT_EQ(stateOf(companion.engineId), CompletionState::NOT_STARTED);
    }
    EXPECT_EQ(admitted[1], admitted[0]) << describe(Path::GUARDED_SEQUENTIAL);
    EXPECT_EQ(admitted[2], admitted[0]) << describe(Path::BASE);
}

// RFC 0028 § 2.1: an `"only"` engine is not completed by a fused graph holding a family outside
// its tag, and is completed by a graph of its family alone, on every path.
TEST_F(TestLazyIngestorEngine, AnOnlyEngineSkipsAFusedGraphAndCompletesOnASinglePointwiseGraph)
{
    const auto [pointwise, companion] = unitRecords();
    ASSERT_FALSE(HasFailure());
    const auto only = retagged(pointwise, {"pointwise"}, OperationsMatch::ONLY);
    const auto outsideCompanion = retagged(companion, {"matmul"}, OperationsMatch::ANY);
    const auto fused = test_graphs::createValidConvFwdBiasActivGraph();
    const auto single = packs::buildPointwiseGraph();

    for(const auto path : PATHS)
    {
        SCOPED_TRACE(describe(path));

        resetLazyRuntimeForTesting();
        EXPECT_TRUE(admittedOn(path, {only, outsideCompanion}, wrap(fused), _handle).empty());
        EXPECT_EQ(stateOf(only.engineId), CompletionState::NOT_STARTED)
            << R"(a convolution + pointwise graph completed an "only" pointwise engine)";

        static_cast<void>(admittedOn(path, {only, outsideCompanion}, wrap(single), _handle));
        EXPECT_EQ(stateOf(only.engineId), CompletionState::COMPLETED)
            << R"(a pointwise graph did not complete an "only" pointwise engine)";
        EXPECT_EQ(stateOf(companion.engineId), CompletionState::NOT_STARTED);
    }
}

// RFC 0028 § 4.1: a node whose arm is NONE, or newer than this build, makes the graph
// considered by every tagged engine in both modes, so the engine's own matcher decides.
TEST_F(TestLazyIngestorEngine, AGraphWithAnUnknownNodeArmPassesTheGateInBothModes)
{
    const auto [pointwise, companion] = unitRecords();
    ASSERT_FALSE(HasFailure());
    const auto anyEngine = retagged(pointwise, {"convolution"}, OperationsMatch::ANY);
    const auto onlyEngine = retagged(companion, {"convolution"}, OperationsMatch::ONLY);
    const auto newerArm = static_cast<uint8_t>(static_cast<std::size_t>(NodeAttributes::MAX) + 1);

    for(const auto& tags :
        {std::vector<uint8_t>{static_cast<uint8_t>(NodeAttributes::PointwiseAttributes), newerArm},
         std::vector<uint8_t>{static_cast<uint8_t>(NodeAttributes::NONE)}})
    {
        for(const auto path : PATHS)
        {
            SCOPED_TRACE(describe(path) + (tags.size() == 2 ? ", newer arm" : ", NONE"));
            resetLazyRuntimeForTesting();
            const NodeTagGraph graph(tags);
            static_cast<void>(admittedOn(path, {anyEngine, onlyEngine}, graph, _handle));
            EXPECT_NE(stateOf(anyEngine.engineId), CompletionState::NOT_STARTED)
                << R"(an "any" engine skipped a graph holding an arm this build cannot classify)";
            EXPECT_NE(stateOf(onlyEngine.engineId), CompletionState::NOT_STARTED)
                << R"(an "only" engine skipped a graph holding an arm this build cannot classify)";
        }
    }
}

// A record whose `operations` names no opcode (only a hand-built record can) logs one
// ERROR when its gate is computed and gets the untagged gate, so every graph reaches it.
TEST_F(TestLazyIngestorEngine, AnUnusableTagLogsOneErrorAndLeavesTheEngineConsideredForEveryGraph)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value());
    const auto bogus = retagged(*pointwise, {"bogus"}, OperationsMatch::ONLY);
    const auto unusable = "'" + bogus.name + "' has no usable operation mask";

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const auto gate = operationGateOf(bogus);
    EXPECT_TRUE(gate.mask.all());
    EXPECT_EQ(gate.match, OperationsMatch::ANY);
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR, unusable), 1u)
        << recorder.getRecordedLogsAsString();

    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    addLazyIngestorEngine(manager, bogus, lazyRuntime());
    const auto graph = test_graphs::createValidMatmulGraph();
    static_cast<void>(manager.getApplicableEngineIds(_handle, wrap(graph)));
    EXPECT_EQ(stateOf(bogus.engineId), CompletionState::COMPLETED)
        << "an engine with an unusable tag skipped a graph";
    // One more ERROR, for the registration above; none from the query.
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR, unusable), 2u)
        << recorder.getRecordedLogsAsString();
}

// A bypass registration, the proxy added straight to the manager without a gate as the
// differential registers its reference, lets a graph the gate would hold back reach the
// engine and complete it; the gated registration of addLazyIngestorEngine() does not.
TEST_F(TestLazyIngestorEngine, ABypassRegistrationLetsAGraphOutsideTheTagCompleteTheEngine)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value());
    const auto outside = retagged(*pointwise, {"convolution"}, OperationsMatch::ANY);
    const auto graph = packs::buildPointwiseGraph();

    for(const bool bypass : {false, true})
    {
        SCOPED_TRACE(bypass ? "bypass" : "gated");
        resetLazyRuntimeForTesting();
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        if(bypass)
        {
            manager.addEngine(
                makeLazyIngestorEngine(outside, lazyRuntime()), outside.name, outside.sdkVersion);
        }
        else
        {
            addLazyIngestorEngine(manager, outside, lazyRuntime());
        }
        static_cast<void>(manager.getApplicableEngineIds(_handle, wrap(graph)));
        EXPECT_EQ(stateOf(outside.engineId),
                  bypass ? CompletionState::COMPLETED : CompletionState::NOT_STARTED);
    }
}

// RFC 0028 § 7.1: the graph's mask is computed once per getApplicableEngineIds call, on every
// path and whatever the number of gated engines, and not at all with no gated engine. The
// seam is NodeTagGraph::nodeCountCalls(); the engines are fakes that never read the graph.
TEST_F(TestLazyIngestorEngine, TheGraphMaskIsComputedOncePerQueryOnEveryPath)
{
    using Gate = ApplicabilityManager::OperationGate;
    const auto gateFor = [](const char* opcode, OperationsMatch match) {
        Gate gate;
        gate.mask = maskOf(retagged(UedRecord{}, {opcode}, match));
        gate.match = match;
        return gate;
    };
    const auto pointwiseAny = gateFor("pointwise", OperationsMatch::ANY);
    const auto pointwiseOnly = gateFor("pointwise", OperationsMatch::ONLY);
    const auto convolutionAny = gateFor("convolution", OperationsMatch::ANY);
    const std::vector<uint8_t> tags{static_cast<uint8_t>(NodeAttributes::PointwiseAttributes)};

    for(const auto path : PATHS)
    {
        SCOPED_TRACE(describe(path));
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        const bool staged = path == Path::STAGED;
        const auto add = [&](int64_t id, const Gate& gate) {
            manager.addEngine(fakeEngine(id, staged),
                              "fake",
                              hip_kernel_provider::core::providerBaselineGraphSchema(),
                              gate);
        };
        add(0x10, pointwiseAny);
        add(0x11, pointwiseOnly);
        // The base class's loop serves a call only when no guard holds an engine back, so its
        // configuration holds no engine the gate skips.
        if(path != Path::BASE)
        {
            add(0x12, convolutionAny);
        }
        if(path == Path::GUARDED_SEQUENTIAL)
        {
            addBelowTheFloorEngine(manager);
        }
        EXPECT_EQ(manager.stagedEngineCount(), staged ? 3u : 0u);

        const NodeTagGraph graph(tags);
        auto ids = manager.getApplicableEngineIds(_handle, graph);
        std::sort(ids.begin(), ids.end());
        EXPECT_EQ(ids, (std::vector<int64_t>{0x10, 0x11}));
        EXPECT_EQ(graph.nodeCountCalls(), 1u);

        static_cast<void>(manager.getApplicableEngineIds(_handle, graph));
        EXPECT_EQ(graph.nodeCountCalls(), 2u) << "a second call reused or skipped the mask";
    }

    // No gated engine: no mask.
    WorkerBudget budget{8};
    ApplicabilityPool pool{budget};
    ApplicabilityManager manager{pool};
    manager.addEngine(fakeEngine(0x20, true), "fake");
    manager.addEngine(fakeEngine(0x21, true), "fake");
    const NodeTagGraph graph(tags);
    EXPECT_EQ(manager.getApplicableEngineIds(_handle, graph).size(), 2u);
    EXPECT_EQ(graph.nodeCountCalls(), 0u);
}

// RFC 0028 § 7.1 over the build's own records, through the Container: a query completes
// exactly the engines whose tags consider its graph. Untagged engines complete on the first
// query of any graph; an engine tagged for no family in the graph stays untouched.
TEST_F(TestLazyShippedIngestorEngine, AQueryCompletesExactlyTheEnginesWhoseTagsConsiderItsGraph)
{
    for(const auto& [label, graph] : corpusGraphs())
    {
        SCOPED_TRACE(label);
        rediscoverSharedStatesForTesting();
        {
            Container container;
            static_cast<void>(
                container.getEngineManager().getApplicableEngineIds(_handle, wrap(graph)));
        }
        const auto graphMask = hipdnn_plugin_sdk::ingestor::graphOperationMask(wrap(graph));
        const auto runtime = lazyRuntime();
        for(const auto& record : runtime->catalog().records())
        {
            const bool isConsidered = hipdnn_plugin_sdk::ingestor::considered(
                maskOf(record), record.operationsMatch, graphMask);
            if(isConsidered)
            {
                EXPECT_NE(stateOf(record.engineId), CompletionState::NOT_STARTED)
                    << "'" << record.name << "' is considered for the graph but never completed";
            }
            else
            {
                EXPECT_EQ(stateOf(record.engineId), CompletionState::NOT_STARTED)
                    << "'" << record.name << "' completed for a graph its tag does not consider";
            }
        }
    }
}

// RFC 0028 § 4.3: each of the five by-id calls completes the engine with no operation filter,
// where a graph query of the same graph does not.
TEST_F(TestLazyIngestorEngine, EachByIdCallCompletesAnEngineTheGateSkips)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value());
    const auto outside = retagged(*pointwise, {"convolution"}, OperationsMatch::ANY);
    const auto graph = test_graphs::createValidMatmulGraph();

    using ByIdCall = std::function<void(ApplicabilityManager&, Handle&, const IGraph&)>;
    const std::vector<std::pair<std::string, ByIdCall>> calls{
        {"getEngineDetails",
         [&outside](ApplicabilityManager& manager, Handle& handle, const IGraph& opGraph) {
             hipdnnPluginConstData_t details{};
             manager.getEngineDetails(handle, opGraph, outside.engineId, details);
         }},
        {"enumerateCandidates",
         [&outside](ApplicabilityManager& manager, Handle& handle, const IGraph& opGraph) {
             EngineConfig config;
             stubAsConfigOf(config, outside.engineId);
             hipdnnPluginConstData_t details{};
             manager.enumerateCandidates(handle, opGraph, config, 0, 1, details);
         }},
        {"getPrediction",
         [&outside](ApplicabilityManager& manager, Handle& handle, const IGraph& opGraph) {
             EngineConfig config;
             stubAsConfigOf(config, outside.engineId);
             static_cast<void>(manager.getPrediction(
                 handle, opGraph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, false));
         }},
        {"getMaxWorkspaceSize",
         [&outside](ApplicabilityManager& manager, Handle& handle, const IGraph& opGraph) {
             EngineConfig config;
             stubAsConfigOf(config, outside.engineId);
             static_cast<void>(manager.getMaxWorkspaceSize(handle, opGraph, config));
         }},
        {"initializeExecutionContext",
         [&outside](ApplicabilityManager& manager, Handle& handle, const IGraph& opGraph) {
             EngineConfig config;
             stubAsConfigOf(config, outside.engineId);
             Context context;
             manager.initializeExecutionContext(handle, opGraph, config, context);
         }},
    };

    for(const auto& [name, call] : calls)
    {
        SCOPED_TRACE(name);
        resetLazyRuntimeForTesting();
        WorkerBudget budget{8};
        ApplicabilityPool pool{budget};
        ApplicabilityManager manager{pool};
        addLazyIngestorEngine(manager, outside, lazyRuntime());

        EXPECT_TRUE(manager.getApplicableEngineIds(_handle, wrap(graph)).empty());
        EXPECT_EQ(stateOf(outside.engineId), CompletionState::NOT_STARTED);
        // What the completed engine answers for a matmul graph is not asserted here.
        const auto& byIdCall = call;
        static_cast<void>(exceptionMessageOf([&] { byIdCall(manager, _handle, wrap(graph)); }));
        EXPECT_EQ(stateOf(outside.engineId), CompletionState::COMPLETED);
    }
}

// RFC 0028 § 4.4: a reset whose fresh runtime advertises other engines than the current one
// throws std::logic_error and replaces nothing: the current runtime stays, with what it
// completed. A UED with no KMD in a root appended to HIPDNN_DESCRIPTOR_PATH gives the fresh
// runtime one more record.
TEST_F(TestLazyIngestorEngine, AResetThatFindsOtherEnginesThrowsAndKeepsTheRuntime)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value()) << "no UED record for '" << POINTWISE_ENGINE << "'";
    const auto before = lazyRuntime();
    ASSERT_NE(before->complete(pointwise->engineId, CompletionTrigger::BY_ID), nullptr);

    const auto addedRoot = hipdnn_test_sdk::utilities::claimScratchDirectory("lazyreset");
    std::ofstream(addedRoot.path() / "reset_probe.ued.json", std::ios::binary) << R"({
  "version": "1.0",
  "id": "4c1d8e72-5a39-4f06-b8e3-7d2a91c6f054",
  "name": "hipkerneltest:LazyResetProbe",
  "metadata": "9e3b7f15-2c84-4d6a-a1f9-6b5c08e4d372"
}
)";
#ifdef _WIN32
    constexpr char PATH_SEPARATOR = ';';
#else
    constexpr char PATH_SEPARATOR = ':';
#endif
    std::string searchPath = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DESCRIPTOR_PATH");
    if(!searchPath.empty())
    {
        searchPath += PATH_SEPARATOR;
    }
    searchPath += addedRoot.path().string();
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter descriptorPath(
            "HIPDNN_DESCRIPTOR_PATH", searchPath);
        EXPECT_THROW(resetLazyRuntimeForTesting(), std::logic_error);
    }
    EXPECT_EQ(lazyRuntime().get(), before.get()) << "a failed reset replaced the runtime";
    EXPECT_EQ(stateOf(pointwise->engineId), CompletionState::COMPLETED)
        << "a failed reset lost what the runtime completed";

    // With the environment restored, the next reset replaces the runtime.
    EXPECT_NO_THROW(resetLazyRuntimeForTesting());
    EXPECT_NE(lazyRuntime().get(), before.get());
    EXPECT_EQ(stateOf(pointwise->engineId), CompletionState::NOT_STARTED);
}

// RFC 0028 § 4.4: each completion logs one INFO line naming the engine, the trigger, and its
// file and kernel counts, once its first engine object is built, however many Containers and
// queries reach it.
TEST_F(TestLazyShippedIngestorEngine, LogsOneCompletionLineNamingTheTriggerAndTheCounts)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value());
    const std::regex counts(
        R"(completed \((graph|by-id)\): [1-9][0-9]* file\(s\), [1-9][0-9]* kernel\(s\))");
    const auto prefix = "ingestor: engine '" + pointwise->name + "' completed (";

    {
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const auto graph = packs::buildPointwiseGraph();
        {
            Container first;
            Container second;
            auto& firstManager = first.getEngineManager();
            auto& secondManager = second.getEngineManager();
            static_cast<void>(firstManager.getApplicableEngineIds(_handle, wrap(graph)));
            static_cast<void>(secondManager.getApplicableEngineIds(_handle, wrap(graph)));
            static_cast<void>(firstManager.getApplicableEngineIds(_handle, wrap(graph)));
        }
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO, prefix), 1u)
            << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO, prefix + "graph): "), 1u)
            << recorder.getRecordedLogsAsString();
        bool matched = false;
        for(const auto& log : LogRecording::instance(LogRecording::Id::SHARED).getRecordedLogs())
        {
            matched = matched
                      || (log.message.find(prefix) != std::string::npos
                          && std::regex_search(log.message, counts));
        }
        EXPECT_TRUE(matched) << recorder.getRecordedLogsAsString();
    }

    rediscoverSharedStatesForTesting();
    {
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        Container container;
        const auto graph = test_graphs::createValidMatmulGraph();
        // Only the completion is asserted.
        static_cast<void>(exceptionMessageOf([&] {
            hipdnnPluginConstData_t details{};
            container.getEngineManager().getEngineDetails(
                _handle, wrap(graph), pointwise->engineId, details);
        }));
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO, prefix + "by-id): "), 1u)
            << recorder.getRecordedLogsAsString();
    }
}

// RFC 0028 § 4.2: an engine whose first engine-object build fails, before any engine object
// was built for it, is declined for the rest of the load with one ERROR naming the cause, logs
// no completion line, answers no by-id call and is never applicable, in every Container. The
// seam is setEngineBuilderForTesting(). A builder that throws a standard exception and one
// that throws a value of any other type each decline with one ERROR; the second names its
// cause as an exception of unknown type.
TEST_F(TestLazyShippedIngestorEngine, AConstructionFailureDeclinesWithOneErrorAndNoCompletionLine)
{
    struct ThrownKind
    {
        const char* label;
        LazyRuntime::EngineBuilder builder;
        std::string cause;
    };
    const std::vector<ThrownKind> kinds{
        {"std::exception",
         [](const LazyRuntime::Ready& /*ready*/) -> std::unique_ptr<Engine> {
             throw std::runtime_error("scripted construction failure");
         },
         "scripted construction failure"},
        {"non-standard exception",
         [](const LazyRuntime::Ready& /*ready*/) -> std::unique_ptr<Engine> { throw 42; },
         "an exception of unknown type"},
    };

    const auto graph = packs::buildPointwiseGraph();
    for(const auto& kind : kinds)
    {
        SCOPED_TRACE(kind.label);
        // The decline latches per engine and per runtime, so each kind starts from a fresh one.
        rediscoverSharedStatesForTesting();
        const auto pointwise = findRecord(POINTWISE_ENGINE);
        ASSERT_TRUE(pointwise.has_value());
        const auto engineId = pointwise->engineId;
        const auto runtime = lazyRuntime();
        runtime->setEngineBuilderForTesting(kind.builder);

        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
        const std::string notFound = "Engine with ID " + std::to_string(engineId) + " not found.";
        for(int containerIndex = 0; containerIndex < 2; ++containerIndex)
        {
            SCOPED_TRACE(containerIndex == 0 ? "first Container" : "second Container");
            Container container;
            auto& manager = container.getEngineManager();
            const auto applicable = manager.getApplicableEngineIds(_handle, wrap(graph));
            EXPECT_EQ(std::find(applicable.begin(), applicable.end(), engineId), applicable.end());
            try
            {
                hipdnnPluginConstData_t details{};
                manager.getEngineDetails(_handle, wrap(graph), engineId, details);
                ADD_FAILURE() << "an engine that failed to construct answered";
            }
            catch(const HipdnnPluginException& error)
            {
                EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
                EXPECT_EQ(error.getMessage(), notFound);
            }
        }
        runtime->setEngineBuilderForTesting(nullptr);

        // The catalog completed it; only the engine object failed.
        EXPECT_EQ(stateOf(engineId), CompletionState::COMPLETED);
        EXPECT_TRUE(runtime->constructionDeclined(engineId));
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR,
                                      "'" + pointwise->name
                                          + "' declined at completion: its engine failed to "
                                            "construct: "
                                          + kind.cause),
                  1u)
            << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO, "'" + pointwise->name + "' completed ("), 0u)
            << recorder.getRecordedLogsAsString();
    }
}

// RFC 0028 § 4.2 declines an engine whose first engine object fails to build. Once one was
// built, a later build failure fails only that build with one WARN: the engine is not declined
// and the next build succeeds.
TEST_F(TestLazyShippedIngestorEngine, ABuildFailureAfterASuccessfulBuildDeclinesOnlyThatBuild)
{
    const auto pointwise = findRecord(POINTWISE_ENGINE);
    ASSERT_TRUE(pointwise.has_value());
    const auto engineId = pointwise->engineId;
    const auto runtime = lazyRuntime();
    int builds = 0;
    runtime->setEngineBuilderForTesting(
        [&builds](const LazyRuntime::Ready& ready) -> std::unique_ptr<Engine> {
            if(++builds == 2)
            {
                throw std::runtime_error("scripted transient failure");
            }
            return hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                ready.engine, ready.completed->set, ready.state, deviceResolver());
        });

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    EXPECT_NE(runtime->buildEngine(engineId, CompletionTrigger::BY_ID), nullptr);
    EXPECT_EQ(runtime->buildEngine(engineId, CompletionTrigger::BY_ID), nullptr);
    EXPECT_FALSE(runtime->constructionDeclined(engineId));
    EXPECT_NE(runtime->buildEngine(engineId, CompletionTrigger::BY_ID), nullptr);
    runtime->setEngineBuilderForTesting(nullptr);

    EXPECT_EQ(builds, 3);
    EXPECT_FALSE(runtime->constructionDeclined(engineId));
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_WARN,
                                  "'" + pointwise->name
                                      + "' failed to build an engine object: scripted "
                                        "transient failure"),
              1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR, "'" + pointwise->name + "' declined"), 0u)
        << recorder.getRecordedLogsAsString();
}

// RFC 0028 § 7.1 completion parity: a completed engine carries the selector and codegen
// revisions of the eager engine for the same set, so every L1 model trained against the eager
// build binds. Both are digests over the packs, so building the engine object from a set
// without them fails here. The UED it reports, computed behavior notes included, is the eager
// engine's.
TEST_F(TestLazyShippedIngestorEngine, ACompletedEngineCarriesTheEagerSelectorAndCodegenRevisions)
{
    const auto runtime = lazyRuntime();
    std::size_t compared = 0;
    for(const auto& set : discoverDescriptorSets())
    {
        SCOPED_TRACE(set.engine.name);
        const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);
        const auto ready = runtime->complete(engineId, CompletionTrigger::BY_ID);
        ASSERT_NE(ready, nullptr) << "an engine the eager loader keeps did not complete";
        const auto eager = withComputedBehaviorNotes(set);
        const auto& completed = ready->completed->set;
        EXPECT_EQ(ready->engine.behaviorNotes, eager.engine.behaviorNotes);
        EXPECT_TRUE(ready->engine == eager.engine);
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::engineSelectorRevision(completed),
                  hipdnn_plugin_sdk::ingestor::engineSelectorRevision(eager));
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::engineCodegenRevision(completed),
                  hipdnn_plugin_sdk::ingestor::engineCodegenRevision(eager));
        EXPECT_EQ(hipdnn_plugin_sdk::ingestor::engineBindingProvenance(completed),
                  hipdnn_plugin_sdk::ingestor::engineBindingProvenance(eager));
        ++compared;
    }
    EXPECT_GT(compared, 0u);
}

// RFC 0028 § 7.1 completion parity: through the proxy, every engine the eager loader keeps
// answers a description-only ENGINE prediction (status, reason, binding) exactly as the eager
// engine for the same set does, under a scripted device of each arch.
TEST_F(TestLazyShippedIngestorEngine, EveryProxyDescribesItsEnginePredictionAsTheEagerEngineDoes)
{
    const auto graph = packs::buildPointwiseGraph();
    for(const char* arch : {"gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"})
    {
        SCOPED_TRACE(arch);
        rediscoverSharedStatesForTesting();
        const ScriptedDeviceResolver resolver(0, arch);
        const ScopedDeviceResolver substituted(resolver);
        Container container;
        auto& manager = container.getEngineManager();
        for(const auto& set : discoverDescriptorSets())
        {
            SCOPED_TRACE(set.engine.name);
            const auto engineId = hipdnn_data_sdk::utilities::engineNameToId(set.engine.name);
            EngineConfig config;
            stubAsConfigOf(config, engineId);
            const auto lazy = predictionOf([&] {
                return manager.getPrediction(
                    _handle, wrap(graph), config, HIPDNN_ENGINE_PREDICTION_ENGINE, false);
            });
            const auto eagerEngineObject = eagerEngine(engineId);
            ASSERT_NE(eagerEngineObject, nullptr);
            const auto eager = predictionOf([&] {
                return eagerEngineObject->getPrediction(
                    _handle, wrap(graph), config, HIPDNN_ENGINE_PREDICTION_ENGINE, false);
            });
            EXPECT_EQ(lazy, eager);
        }
    }
}

class TestLazyDecline : public ::testing::TestWithParam<const char*>
{
protected:
    void SetUp() override
    {
        requireLazyDeclineRoot();
        if(IsSkipped() || HasFatalFailure())
        {
            return;
        }
        resetLazyRuntimeForTesting();
    }

    // Device facts come from a scripted resolver, so no case queries the HIP runtime. Both are
    // declared before anything that builds an engine, so they outlive every engine holding the
    // resolver.
    ArchDeviceResolver _resolver{"gfx942"};
    ScopedDeviceResolver _substitutedResolver{_resolver};
    Handle _handle;
};

class TestLazyDeclineRediscovery : public ::testing::Test
{
protected:
    void SetUp() override
    {
        requireLazyDeclineRoot();
    }
};

/// Every by-id call on @p engineId answers INVALID_VALUE "Engine with ID n not found.".
void expectEveryByIdCallNotFound(ApplicabilityManager& manager, Handle& handle, int64_t engineId)
{
    const auto graph = packs::buildPointwiseGraph();
    const std::string notFound = "Engine with ID " + std::to_string(engineId) + " not found.";
    const auto expectNotFound = [&notFound](const char* call, const std::function<void()>& body) {
        SCOPED_TRACE(call);
        try
        {
            body();
            ADD_FAILURE() << "a declined engine answered";
        }
        catch(const HipdnnPluginException& error)
        {
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_INVALID_VALUE) << error.getMessage();
            EXPECT_EQ(error.getMessage(), notFound);
        }
    };
    EngineConfig config;
    stubAsConfigOf(config, engineId);

    expectNotFound("getEngineDetails", [&] {
        hipdnnPluginConstData_t details{};
        manager.getEngineDetails(handle, wrap(graph), engineId, details);
    });
    expectNotFound("enumerateCandidates", [&] {
        hipdnnPluginConstData_t details{};
        manager.enumerateCandidates(handle, wrap(graph), config, 0, 1, details);
    });
    expectNotFound("getPrediction", [&] {
        static_cast<void>(manager.getPrediction(
            handle, wrap(graph), config, HIPDNN_ENGINE_PREDICTION_ENGINE, false));
    });
    expectNotFound("getMaxWorkspaceSize", [&] {
        static_cast<void>(manager.getMaxWorkspaceSize(handle, wrap(graph), config));
    });
    expectNotFound("initializeExecutionContext", [&] {
        Context context;
        manager.initializeExecutionContext(handle, wrap(graph), config, context);
    });
}

TEST_P(TestLazyDecline, AnEngineThatDeclinesAtCompletionStaysAdvertisedAndAnswersNoRequest)
{
    const std::string name = GetParam();
    const auto record = findRecord(name);
    ASSERT_TRUE(record.has_value()) << "the UED stage did not advertise '" << name << "'";
    const auto engineId = record->engineId;

    const auto advertised = advertisedEngineIds();
    EXPECT_NE(std::find(advertised.begin(), advertised.end(), engineId), advertised.end());
    const char* advertisedName = nullptr;
    ASSERT_EQ(Container::getEngineName(engineId, &advertisedName), HIPDNN_PLUGIN_STATUS_SUCCESS);
    EXPECT_EQ(std::string(advertisedName), name);

    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    {
        Container container;
        auto& manager = container.getEngineManager();
        const auto engineIds = manager.getAllEngineIds();
        EXPECT_NE(std::find(engineIds.begin(), engineIds.end(), engineId), engineIds.end());
        EXPECT_EQ(stateOf(engineId), CompletionState::NOT_STARTED);

        // getPrediction validates its kind before any engine is asked, so the engine is not
        // completed by a request that fails that check.
        EngineConfig config;
        stubAsConfigOf(config, engineId);
        const auto graph = packs::buildPointwiseGraph();
        try
        {
            static_cast<void>(manager.getPrediction(_handle,
                                                    wrap(graph),
                                                    config,
                                                    static_cast<hipdnnEnginePredictionKind_t>(99),
                                                    false));
            ADD_FAILURE() << "an unknown prediction kind was accepted";
        }
        catch(const HipdnnPluginException& error)
        {
            EXPECT_EQ(error.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM) << error.getMessage();
        }
        EXPECT_EQ(stateOf(engineId), CompletionState::NOT_STARTED);

        // Untagged, so the graph query reaches it, completes it, and it declines.
        const auto applicable = manager.getApplicableEngineIds(_handle, wrap(graph));
        EXPECT_EQ(std::find(applicable.begin(), applicable.end(), engineId), applicable.end());
        EXPECT_EQ(stateOf(engineId), CompletionState::DECLINED);

        expectEveryByIdCallNotFound(manager, _handle, engineId);
    }
    {
        // A second Container of the same load does not retry the completion.
        Container container;
        expectEveryByIdCallNotFound(container.getEngineManager(), _handle, engineId);
    }

    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_ERROR, "'" + name + "' declined at completion"), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogsContaining(HIPDNN_SEV_INFO, "'" + name + "' completed ("), 0u)
        << recorder.getRecordedLogsAsString();
}

/// The message the plugin API recorded for the calling thread's last failed call.
std::string lastPluginError()
{
    const char* message = nullptr;
    hipdnnPluginGetLastErrorString(&message);
    return message == nullptr ? std::string() : std::string(message);
}

// RFC 0028 § 4.2, through the plugin C API the backend calls. getPrediction names the engine,
// so it completes it; the engine declines and the call fails with INVALID_VALUE
// "Engine with ID n not found.", which EnginePluginResourceManager::getEnginePrediction reports
// as a prediction of status INVALID with that message in its reason. NOT_APPLICABLE or SUCCESS
// would reach the backend as an answer that is not INVALID. The applicable ids leave the engine
// out, which is what fails a pinned EngineDescriptor::finalize() with BAD_PARAM, and creating
// an execution context for it fails with the same INVALID_VALUE and returns no context.
TEST_P(TestLazyDecline, ThePluginApiAnswersADeclinedEngineNotFoundAndNeverOffersIt)
{
    const std::string name = GetParam();
    const auto record = findRecord(name);
    ASSERT_TRUE(record.has_value()) << "the UED stage did not advertise '" << name << "'";
    const auto engineId = record->engineId;
    const std::string notFound = "Engine with ID " + std::to_string(engineId) + " not found.";

    Handle handle;
    handle.container = std::make_shared<Container>();
    const auto graphBuilder = packs::buildPointwiseGraph();
    const hipdnnPluginConstData_t graph{graphBuilder.GetBufferPointer(), graphBuilder.GetSize()};
    flatbuffers::FlatBufferBuilder configBuilder;
    configBuilder.Finish(data_objects::CreateEngineConfig(configBuilder, engineId));
    const hipdnnPluginConstData_t config{configBuilder.GetBufferPointer(), configBuilder.GetSize()};
    ASSERT_EQ(stateOf(engineId), CompletionState::NOT_STARTED);

    for(const auto kind : {HIPDNN_ENGINE_PREDICTION_ENGINE, HIPDNN_ENGINE_PREDICTION_CONFIGURATION})
    {
        SCOPED_TRACE(kind);
        for(const int32_t evaluate : {0, 1})
        {
            SCOPED_TRACE(evaluate);
            hipdnnPluginConstData_t prediction{};
            EXPECT_EQ(hipdnnEnginePluginGetPrediction(
                          &handle, &config, &graph, kind, evaluate, &prediction),
                      HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
            EXPECT_EQ(lastPluginError(), notFound);
            EXPECT_EQ(prediction.ptr, nullptr);
            if(prediction.ptr != nullptr)
            {
                static_cast<void>(hipdnnEnginePluginDestroyEngineDetails(&handle, &prediction));
            }
            EXPECT_EQ(stateOf(engineId), CompletionState::DECLINED);
        }
    }

    std::vector<int64_t> applicable(handle.container->getEngineManager().getAllEngineIds().size());
    uint32_t applicableCount = 0;
    ASSERT_EQ(hipdnnEnginePluginGetApplicableEngineIds(&handle,
                                                       &graph,
                                                       applicable.data(),
                                                       static_cast<uint32_t>(applicable.size()),
                                                       &applicableCount),
              HIPDNN_PLUGIN_STATUS_SUCCESS)
        << lastPluginError();
    ASSERT_LE(applicableCount, applicable.size());
    applicable.resize(applicableCount);
    EXPECT_EQ(std::find(applicable.begin(), applicable.end(), engineId), applicable.end());

    hipdnnEnginePluginExecutionContext_t context = nullptr;
    EXPECT_EQ(hipdnnEnginePluginCreateExecutionContext(&handle, &config, &graph, &context),
              HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    EXPECT_EQ(lastPluginError(), notFound);
    EXPECT_EQ(context, nullptr);
    if(context != nullptr)
    {
        static_cast<void>(hipdnnEnginePluginDestroyExecutionContext(&handle, context));
    }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, TestLazyDecline, ::testing::ValuesIn(LAZY_DECLINE_ENGINES));

/// Removes the file at its path when it goes out of scope.
class ScopedFile
{
public:
    ScopedFile(std::filesystem::path path, const std::string& content)
        : _path(std::move(path))
    {
        std::ofstream(_path, std::ios::binary) << content;
    }

    ~ScopedFile()
    {
        std::error_code ignored;
        std::filesystem::remove(_path, ignored);
    }

    ScopedFile(const ScopedFile&) = delete;
    ScopedFile& operator=(const ScopedFile&) = delete;
    ScopedFile(ScopedFile&&) = delete;
    ScopedFile& operator=(ScopedFile&&) = delete;

private:
    std::filesystem::path _path;
};

// RFC 0028 § 4.4: a rediscovery whose fresh runtime advertises other engines than the current
// one throws std::logic_error and replaces nothing. A UED with no KMD added to the fixture root
// between the two scans gives the fresh runtime one more record, and the eager scan, which drops
// it, nothing new.
TEST_F(TestLazyDeclineRediscovery, AnEngineAddedBetweenScansFailsRediscoveryAndKeepsTheRuntime)
{
    rediscoverSharedStatesForTesting();
    const auto before = lazyRuntime();
    {
        const ScopedFile added(lazyDeclineRoot() / "rediscovery_probe.ued.json",
                               R"({
  "version": "1.0",
  "id": "0b7e5c21-94d3-4a6f-8c12-5e3f9a7d6b40",
  "name": "hipkerneltest:LazyDeclineRediscoveryProbe",
  "metadata": "6d2a8f43-1b7c-4e95-a0d6-3c9e71f5b28a"
}
)");
        EXPECT_THROW(rediscoverSharedStatesForTesting(), std::logic_error);
        EXPECT_EQ(lazyRuntime().get(), before.get()) << "a failed rediscovery replaced the runtime";
    }
    EXPECT_NO_THROW(rediscoverSharedStatesForTesting());
    EXPECT_NE(lazyRuntime().get(), before.get());
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
