// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_data_sdk/utilities/ScopedResource.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_config_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledLaunch.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlanBuilder.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/interfaces/IPlan.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include "flatbuffer_utilities/ContentCarryingTestGraph.hpp"

/**
 * @file KernelIngestorTestFixtures.hpp
 * @brief Shared, `inline` fixtures for the ingestor's SDK-level tests.
 */
namespace hipdnn_plugin_sdk::ingestor::testing
{

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::GraphId;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::makeGraphId;
constexpr const char* BLOCK_SIZE = "block_size";
constexpr const char* DTYPE = "dtype";
constexpr const char* GRAPH_MATCH_SYMBOL = "hipdnn.kernel_ingestor.test.graph_match";
constexpr const char* KERNEL_MATCH_SYMBOL = "hipdnn.kernel_ingestor.test.kernel_match";
constexpr const char* SCORE_SYMBOL = "hipdnn.kernel_ingestor.test.score";

class TestGraph : public hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph
{
public:
    explicit TestGraph(std::optional<GraphId> graphId = std::nullopt,
                       std::optional<hipdnn_data_sdk::utilities::Version> schemaFloor
                       = std::nullopt)
    {
        flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Graph> graph;
        hipdnn_flatbuffers_sdk::data_objects::EngineApiVersion version{};
        if(schemaFloor.has_value())
        {
            version = hipdnn_plugin_sdk::toEngineApiVersion(*schemaFloor);
        }
        const auto* versionPtr = schemaFloor.has_value() ? &version : nullptr;

        if(graphId.has_value())
        {
            const auto uuid = hipdnn_flatbuffers_sdk::utilities::toFlatbufferUuid(*graphId);
            const auto name = _builder.CreateString("test_graph");
            hipdnn_flatbuffers_sdk::data_objects::GraphBuilder graphBuilder(_builder);
            graphBuilder.add_name(name);
            graphBuilder.add_id(&uuid);
            graphBuilder.add_min_required_engine_api_version(versionPtr);
            graph = graphBuilder.Finish();
        }
        else
        {
            const auto name = _builder.CreateString("test_graph");
            hipdnn_flatbuffers_sdk::data_objects::GraphBuilder graphBuilder(_builder);
            graphBuilder.add_name(name);
            graphBuilder.add_min_required_engine_api_version(versionPtr);
            graph = graphBuilder.Finish();
        }
        _builder.Finish(graph);
    }

    const hipdnn_flatbuffers_sdk::data_objects::Graph& getGraph() const override
    {
        return *flatbuffers::GetRoot<hipdnn_flatbuffers_sdk::data_objects::Graph>(
            _builder.GetBufferPointer());
    }

    bool isValid() const override
    {
        return true;
    }

    hipdnn_flatbuffers_sdk::flatbuffer_utilities::SerializedBlobView bytes() const override
    {
        return {_builder.GetBufferPointer(), _builder.GetSize()};
    }

    uint32_t nodeCount() const override
    {
        return 0;
    }

    bool hasOnlySupportedAttributes(
        std::set<hipdnn_flatbuffers_sdk::data_objects::NodeAttributes> /*supported*/) const override
    {
        return true;
    }

    const hipdnn_flatbuffers_sdk::data_objects::Node& getNode(uint32_t /*index*/) const override
    {
        throw std::logic_error("TestGraph carries no nodes");
    }

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper&
        getNodeWrapper(uint32_t /*index*/) const override
    {
        throw std::logic_error("TestGraph carries no nodes");
    }

    const std::vector<std::unique_ptr<hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper>>&
        nodeWrappers() const override
    {
        throw std::logic_error("TestGraph carries no nodes");
    }

    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        getTensorMap() const override
    {
        return _tensors;
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
    std::unordered_map<int64_t, const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>
        _tensors;
};

/// A TestGraph that supplies no `bytes()`, so it has no content key and its catalog is
/// never memoized.
class BytelessTestGraph : public TestGraph
{
public:
    using TestGraph::TestGraph;

    hipdnn_flatbuffers_sdk::flatbuffer_utilities::SerializedBlobView bytes() const override
    {
        return {};
    }
};

/// A content-carrying graph that counts its bytes() reads. Building a catalog key reads
/// the graph's bytes, so a test can compare reads against one key build.
class CountingBytesGraph final
    : public hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::ContentCarryingTestGraph
{
public:
    explicit CountingBytesGraph(std::shared_ptr<std::atomic_uint> bytesCalls)
        : _bytesCalls(std::move(bytesCalls))
    {
    }

    hipdnn_flatbuffers_sdk::flatbuffer_utilities::SerializedBlobView bytes() const override
    {
        ++*_bytesCalls;
        return ContentCarryingTestGraph::bytes();
    }

private:
    std::shared_ptr<std::atomic_uint> _bytesCalls;
};

/// A serialized single-node matmul C[m, n] = A[m, k] x B[k, n], so `graph.flops` = 2mnk;
/// TestGraph has no node and so no work. @p graphId, when given, makes the catalog cacheable.
class MatmulTestGraph
{
public:
    MatmulTestGraph(int64_t m, int64_t n, int64_t k, std::optional<GraphId> graphId = std::nullopt)
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        GraphT graph;
        graph.name = "matmul";
        if(graphId.has_value())
        {
            graph.id = std::make_unique<Uuid>(
                hipdnn_flatbuffers_sdk::utilities::toFlatbufferUuid(*graphId));
        }
        const auto addTensor = [&graph](int64_t uid, int64_t rows, int64_t columns) {
            auto tensor = std::make_unique<TensorAttributesT>();
            tensor->uid = uid;
            tensor->dims = {rows, columns};
            tensor->strides = {columns, 1};
            tensor->data_type = DataType::HALF;
            graph.tensors.push_back(std::move(tensor));
        };
        addTensor(1, m, k);
        addTensor(2, k, n);
        addTensor(3, m, n);
        MatmulAttributesT matmul;
        matmul.a_tensor_uid = 1;
        matmul.b_tensor_uid = 2;
        matmul.c_tensor_uid = 3;
        auto node = std::make_unique<NodeT>();
        node->compute_data_type = DataType::FLOAT;
        node->attributes.Set(matmul);
        graph.nodes.push_back(std::move(node));
        _buffer.Finish(Graph::Pack(_buffer, &graph));
        _graph = std::make_unique<hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper>(
            _buffer.GetBufferPointer(), _buffer.GetSize());
    }

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph() const
    {
        return *_graph;
    }

private:
    flatbuffers::FlatBufferBuilder _buffer;
    std::unique_ptr<hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper> _graph;
};

/// A graph that supplies no serialized bytes and no id: nothing can key its catalog.
class TestGraphWithoutBytes : public TestGraph
{
public:
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::SerializedBlobView bytes() const override
    {
        return {nullptr, 0};
    }
};

inline DeviceProperties testDeviceProperties()
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx000";
    properties.warpSize = 64;
    // Non-zero memory facts, so corpus rows carry meaningful `device.*` columns.
    properties.multiProcessorCount = 304;
    properties.totalGlobalMem = 192ULL * 1024 * 1024 * 1024;
    properties.memoryBusWidth = 8192;
    properties.memoryClockRate = 2600000;
    properties.sharedMemPerBlock = size_t{64} * 1024;
    return properties;
}

inline std::optional<BoundTokens> acceptAnyGraph(const MatchContext& /*context*/)
{
    return BoundTokens{};
}

inline bool acceptFloatKernels(const MatchContext& /*context*/,
                               const BoundTokens& /*bound*/,
                               const KernelDefinition& kernel)
{
    return kernel.getStringMetadata(DTYPE) == "FLOAT";
}

inline double scoreByBlockSize(const MatchContext& /*context*/,
                               const BoundTokens& /*bound*/,
                               const KernelDefinition& kernel)
{
    return static_cast<double>(kernel.getIntMetadata(BLOCK_SIZE));
}

class ScopedTestSymbols
{
public:
    ScopedTestSymbols()
    {
        GraphMatchRegistry::registerSymbol(GRAPH_MATCH_SYMBOL, &acceptAnyGraph);
        KernelMatcherRegistry::registerSymbol(KERNEL_MATCH_SYMBOL, &acceptFloatKernels);
        ScoreRegistry::registerSymbol(SCORE_SYMBOL, &scoreByBlockSize);
    }

    ~ScopedTestSymbols()
    {
        GraphMatchRegistry::unregisterSymbol(GRAPH_MATCH_SYMBOL);
        KernelMatcherRegistry::unregisterSymbol(KERNEL_MATCH_SYMBOL);
        ScoreRegistry::unregisterSymbol(SCORE_SYMBOL);
    }

    ScopedTestSymbols(const ScopedTestSymbols&) = delete;
    ScopedTestSymbols& operator=(const ScopedTestSymbols&) = delete;
};

/// Answers nothing; stands behind the UDD for tests that never dispatch (dispatch
/// symbols resolve at manager construction, so one is always needed).
template <typename THandle>
class NoopDispatchHandler : public IKernelDispatchHandler<THandle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& /*kernel*/) const override
    {
        return 0;
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        return nullptr;
    }

    void launch(const THandle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }
};

/// Ensures @p symbol resolves so a fixture-built manager constructs; global, idempotent.
/// Never overwrites: a test that installed its own handler under this symbol, via
/// ScopedDispatchRegistration, keeps it.
template <typename THandle>
inline void ensureNoopDispatchRegistered(const std::string& symbol = "test.dispatch")
{
    static const NoopDispatchHandler<THandle> s_handler;
    if(DispatchRegistry<THandle>::tryResolve(symbol) == nullptr)
    {
        DispatchRegistry<THandle>::registerSymbol(symbol, &s_handler);
    }
}

/// The minimal handle the state-manager and plan-builder tests pass around. It carries
/// a stream because GenericPlanBuilder requires one of any ingestor handle, and an
/// equality operator so per-handle device resolution can be asserted. Implicitly
/// convertible from int so tests can keep identifying handles by a bare literal.
struct TestHandle
{
    // NOLINTNEXTLINE(google-explicit-constructor)
    TestHandle(int handleId = 0)
        : id(handleId)
    {
    }

    int id = 0;

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    hipStream_t getStream() const
    {
        return nullptr;
    }

    friend bool operator==(const TestHandle& lhs, const TestHandle& rhs)
    {
        return lhs.id == rhs.id;
    }
};

class TestDeviceResolver : public IDeviceResolver<TestHandle>
{
public:
    DeviceId deviceId(const TestHandle& /*handle*/) const override
    {
        return 0;
    }

    const DeviceProperties& deviceProperties(DeviceId /*deviceId*/) const override
    {
        return _properties;
    }

private:
    DeviceProperties _properties = testDeviceProperties();
};

inline DescriptorId testId(uint8_t seed)
{
    DescriptorId id{};
    id.fill(seed);
    return id;
}

inline const DescriptorId ENGINE_ID = testId(0xE0);
inline const DescriptorId SCHEMA_ID = testId(0xE1);
inline const DescriptorId HEURISTIC_ID = testId(0xE2);
inline const DescriptorId GRAPH_MATCHER_ID = testId(0xE3);
inline const DescriptorId KERNEL_MATCHER_ID = testId(0xE4);
inline const DescriptorId DISPATCH_ID = testId(0xE5);
inline const DescriptorId PACK_ID = testId(0xE6);

inline KernelDescriptor makeTestKernel(const DescriptorId& id,
                                       const std::string& name,
                                       int64_t blockSize,
                                       const std::string& dtype)
{
    KernelDescriptor kernel;
    kernel.id = id;
    kernel.name = name;
    kernel.source.sourceFile = "Test.cpp";
    kernel.source.entryPoint = "TestKernel";
    kernel.metadata = {{BLOCK_SIZE, MetadataValue{blockSize}}, {DTYPE, MetadataValue{dtype}}};
    return kernel;
}

inline std::unique_ptr<KernelIngestorStateManager<TestHandle>>
    makeTestStateManager(size_t cacheCapacity
                         = KernelIngestorStateManager<TestHandle>::DEFAULT_CATALOG_CACHE_CAPACITY)
{
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.name = "test schema";
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};

    std::vector<MatchDescriptor> matchers{
        {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, KERNEL_MATCH_SYMBOL}};
    ensureNoopDispatchRegistered<TestHandle>("hipdnn.kernel_ingestor.test.dispatch");
    std::vector<DispatchDescriptor> dispatches{
        {DISPATCH_ID, "test dispatch", "hipdnn.kernel_ingestor.test.dispatch"}};

    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "test pack";
    pack.matcherIds = {KERNEL_MATCHER_ID};
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeTestKernel(testId(0x65), "kernel_256_float", 256, "FLOAT"),
                    makeTestKernel(testId(0x66), "kernel_64_half", 64, "HALF")};

    return std::make_unique<KernelIngestorStateManager<TestHandle>>(
        std::move(schema),
        std::move(matchers),
        std::move(dispatches),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        GRAPH_MATCH_SYMBOL,
        "engine 'test fixture'",
        cacheCapacity);
}

struct MatcherCounters
{
    int graphMatchCalls = 0;
    int graphCalls = 0;
    int kernelCalls = 0;

    void reset()
    {
        graphMatchCalls = 0;
        graphCalls = 0;
        kernelCalls = 0;
    }
};

inline MatcherCounters& counters()
{
    static MatcherCounters s_counters;
    return s_counters;
}

constexpr int64_t BOUND_TOKEN_VALUE = 4242;

inline std::optional<BoundTokens> acceptGraph(const MatchContext& /*context*/)
{
    ++counters().graphMatchCalls;
    BoundTokens bound;
    bound["test.bound_token"] = BOUND_TOKEN_VALUE;
    return bound;
}

inline std::optional<BoundTokens> rejectGraph(const MatchContext& /*context*/)
{
    ++counters().graphMatchCalls;
    return std::nullopt;
}

/// Graph-scoped criteria. These read the tokens the engine's graph match produced and
/// count separately from it, so a test can tell which stage ran.
inline bool acceptCriterion(const MatchContext& /*context*/, const BoundTokens& /*bound*/)
{
    ++counters().graphCalls;
    return true;
}

inline bool rejectCriterion(const MatchContext& /*context*/, const BoundTokens& /*bound*/)
{
    ++counters().graphCalls;
    return false;
}

inline bool countingFloatKernels(const MatchContext& context,
                                 const BoundTokens& bound,
                                 const KernelDefinition& kernel)
{
    ++counters().kernelCalls;
    return acceptFloatKernels(context, bound, kernel);
}

constexpr const char* CONSTANT_SCORE_SYMBOL = "hipdnn.kernel_ingestor.test.constant_score";

inline double scoreConstant(const MatchContext& /*context*/,
                            const BoundTokens& /*bound*/,
                            const KernelDefinition& /*kernel*/)
{
    return 1.0;
}

/// RAII: must outlive the heuristic naming this scorer, which resolves at construction.
class ScopedConstantScore
{
public:
    ScopedConstantScore()
    {
        ScoreRegistry::registerSymbol(CONSTANT_SCORE_SYMBOL, &scoreConstant);
    }

    ~ScopedConstantScore()
    {
        ScoreRegistry::unregisterSymbol(CONSTANT_SCORE_SYMBOL);
    }

    ScopedConstantScore(const ScopedConstantScore&) = delete;
    ScopedConstantScore& operator=(const ScopedConstantScore&) = delete;
};

constexpr const char* NAN_SCORE_SYMBOL = "hipdnn.kernel_ingestor.test.nan_score";

/// Scores the largest block size NaN and everything else by block size, modeling one
/// pack poisoning the whole ranking: a comparator that mishandles NaN misorders the
/// finite kernels too, not just the NaN-scored one.
inline double scoreNanForLargestBlock(const MatchContext& /*context*/,
                                      const BoundTokens& /*bound*/,
                                      const KernelDefinition& kernel)
{
    return kernel.getIntMetadata(BLOCK_SIZE) == 4096
               ? std::numeric_limits<double>::quiet_NaN()
               : static_cast<double>(kernel.getIntMetadata(BLOCK_SIZE));
}

/// RAII: must outlive the heuristic naming this scorer, which resolves at construction.
class ScopedNanScore
{
public:
    ScopedNanScore()
    {
        ScoreRegistry::registerSymbol(NAN_SCORE_SYMBOL, &scoreNanForLargestBlock);
    }

    ~ScopedNanScore()
    {
        ScoreRegistry::unregisterSymbol(NAN_SCORE_SYMBOL);
    }

    ScopedNanScore(const ScopedNanScore&) = delete;
    ScopedNanScore& operator=(const ScopedNanScore&) = delete;
};

/// RAII: registers only the block-size scorer, for hand-wired matchers.
class ScopedBlockSizeScore
{
public:
    ScopedBlockSizeScore()
    {
        ScoreRegistry::registerSymbol(SCORE_SYMBOL, &scoreByBlockSize);
    }

    ~ScopedBlockSizeScore()
    {
        ScoreRegistry::unregisterSymbol(SCORE_SYMBOL);
    }

    ScopedBlockSizeScore(const ScopedBlockSizeScore&) = delete;
    ScopedBlockSizeScore& operator=(const ScopedBlockSizeScore&) = delete;
};

/// Registers one graph criterion for the returned object's lifetime. Unregisters even
/// when the test body throws, which a trailing unregisterSymbol() call does not. @p
/// symbol must outlive the guard; every call site passes a string literal.
inline hipdnn_data_sdk::utilities::ScopedResource<const char*>
    scopedGraphMatcher(const char* symbol, GraphCriterionFn matcher)
{
    GraphCriterionRegistry::registerSymbol(symbol, matcher);
    return {symbol,
            [](const char* registered) { GraphCriterionRegistry::unregisterSymbol(registered); }};
}

inline MetadataSchema makeSchema()
{
    return {SCHEMA_ID,
            "test schema",
            {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
             {DTYPE, MetadataType::STRING, std::nullopt}}};
}

inline KernelDescriptor makeKernel(const DescriptorId& id,
                                   const std::string& name,
                                   int64_t blockSize,
                                   const std::string& dtype,
                                   int64_t priority = 0)
{
    auto kernel = makeTestKernel(id, name, blockSize, dtype);
    kernel.priority = priority;
    return kernel;
}

inline KernelDescriptorPack makePack(const std::vector<DescriptorId>& matcherIds,
                                     const std::vector<std::string>& arch = {})
{
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "test pack";
    pack.matcherIds = matcherIds;
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.arch = arch;
    pack.kernels = {makeKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeKernel(testId(0x65), "kernel_256_float", 256, "FLOAT"),
                    makeKernel(testId(0x66), "kernel_64_half", 64, "HALF")};
    return pack;
}

/// The graph-scoped criterion here resolves through GraphCriterionRegistry, so a test
/// using it registers one with scopedGraphMatcher("test.graph_criterion", ...).
inline std::vector<MatchDescriptor> makeTestMatchers()
{
    return {{GRAPH_MATCHER_ID, "graph scoped", MatchScope::GRAPH, "test.graph_criterion"},
            {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}};
}

template <typename THandle = TestHandle>
inline std::vector<DispatchDescriptor> makeTestDispatches()
{
    ensureNoopDispatchRegistered<THandle>();
    return {{DISPATCH_ID, "test dispatch", "test.dispatch"}};
}

/// Stands in for the provider's handler under DECLARATIVE_LAUNCH_SYMBOL: workspaceBytes and
/// prepare evaluate the kernel's compiled launch, as the provider's do, so a kernel the
/// catalog admitted with a launch that fails would fail its plan build. Launches nothing.
template <typename THandle>
class DeclarativeTestDispatchHandler : public NoopDispatchHandler<THandle>
{
public:
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        return launchOf(kernel).workspaceBytes(context, bound, kernel);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        static_cast<void>(launchOf(kernel).resolve(context, bound, kernel));
        return std::make_unique<PreparedDispatch>();
    }

private:
    static const CompiledLaunch& launchOf(const KernelDefinition& kernel)
    {
        if(kernel.launch == nullptr)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                        "kernel '" + kernel.name + "' carries no launch");
        }
        return *kernel.launch;
    }
};

/// A declarative UDD compiled from @p launch, as the loader builds one, with the test
/// handler registered under the reserved symbol it names. Registration is global and
/// idempotent, as ensureNoopDispatchRegistered's is.
template <typename THandle>
inline DispatchDescriptor makeDeclarativeDispatch(const nlohmann::json& launch,
                                                  const DescriptorId& id = DISPATCH_ID)
{
    static const DeclarativeTestDispatchHandler<THandle> s_handler;
    const std::string symbol(DECLARATIVE_LAUNCH_SYMBOL);
    if(DispatchRegistry<THandle>::tryResolve(symbol) == nullptr)
    {
        DispatchRegistry<THandle>::registerSymbol(symbol, &s_handler);
    }
    DispatchDescriptor dispatch{id, "declarative dispatch", symbol};
    dispatch.launch = compileLaunch(launch, dispatch.name, "test declarative dispatch");
    dispatch.launchJson = dispatch.launch->source();
    return dispatch;
}

/// One launch whose only argument is the workspace (`global_buffer`, 8 bytes: the
/// signature makeKpackSource() packages) and whose workspace is @p workspaceBytes.
inline nlohmann::json workspaceOnlyLaunch(const nlohmann::json& workspaceBytes = 0)
{
    return {{"grid", {{"x", 1}, {"y", 1}, {"z", 1}}},
            {"block", {{"x", 64}, {"y", 1}, {"z", 1}}},
            {"workspace_bytes", workspaceBytes},
            {"args_signature", {{{"name", "ws"}, {"kind", "workspace"}}}}};
}

inline KernelSource makeEmbeddedSource(const std::string& sourceFile = "Test.cpp",
                                       const std::string& entryPoint = "TestKernel")
{
    KernelSource source;
    source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    source.sourceFile = sourceFile;
    source.entryPoint = entryPoint;
    return source;
}

/// Defaults spell the shape the descriptor packager emits.
inline KernelSource
    makeKpackSource(const std::string& library = "kpack/hip_kernel_provider_gfx942.kpack",
                    const std::string& tocKey = "test-toc-key",
                    const std::string& symbol = "TestKernel",
                    const std::string& sha256 = std::string(64, 'a'),
                    const std::vector<KernelArgument>& signature = {{"global_buffer", 8, 0, ""}})
{
    KernelSource source;
    source.kind = KernelSourceKind::KPACK;
    source.library = library;
    source.tocKey = tocKey;
    source.symbol = symbol;
    source.sha256 = sha256;
    source.signature = signature;
    return source;
}

inline KernelDefinition makeDefinition(const DescriptorId& id,
                                       int64_t blockSize,
                                       int64_t priority = 0,
                                       const std::vector<std::string>& arch = {})
{
    KernelDefinition definition;
    definition.kernelId = id;
    definition.packId = PACK_ID;
    definition.dispatchId = DISPATCH_ID;
    definition.source = makeEmbeddedSource();
    definition.metadata = {{BLOCK_SIZE, MetadataValue{blockSize}}};
    definition.priority = priority;
    definition.arch = arch;
    return definition;
}

/// @p originDirectory is what `source.library` resolves against; a test that only reads
/// the coordinates can leave it empty.
inline KernelDefinition makeKpackDefinition(const DescriptorId& id,
                                            int64_t blockSize,
                                            const std::filesystem::path& originDirectory = {},
                                            const KernelSource& source = makeKpackSource(),
                                            int64_t priority = 0,
                                            const std::vector<std::string>& arch = {})
{
    KernelDefinition definition = makeDefinition(id, blockSize, priority, arch);
    definition.source = source;
    definition.originDirectory = originDirectory;
    definition.name = "kpack kernel";
    return definition;
}

/// RAII: registers the engine's graph match and one kernel matcher under
/// caller-supplied names; construct before any state manager naming them, since symbols
/// resolve eagerly. Graph criteria are registered separately with scopedGraphMatcher().
class ScopedSymbols
{
public:
    ScopedSymbols(std::string graphSymbol,
                  GraphMatchFn graphFn,
                  std::string kernelSymbol,
                  KernelMatcherFn kernelFn)
        : _graphSymbol(std::move(graphSymbol))
        , _kernelSymbol(std::move(kernelSymbol))
    {
        GraphMatchRegistry::registerSymbol(_graphSymbol, graphFn);
        KernelMatcherRegistry::registerSymbol(_kernelSymbol, kernelFn);
        ScoreRegistry::registerSymbol(SCORE_SYMBOL, &scoreByBlockSize);
        counters().reset();
    }

    ~ScopedSymbols()
    {
        GraphMatchRegistry::unregisterSymbol(_graphSymbol);
        KernelMatcherRegistry::unregisterSymbol(_kernelSymbol);
        ScoreRegistry::unregisterSymbol(SCORE_SYMBOL);
    }

    ScopedSymbols(const ScopedSymbols&) = delete;
    ScopedSymbols& operator=(const ScopedSymbols&) = delete;

private:
    std::string _graphSymbol;
    std::string _kernelSymbol;
};

using StateManager = KernelIngestorStateManager<TestHandle>;

/// The default engine: a graph match plus one kernel-scoped criterion, and no
/// graph-scoped criterion. Tests that exercise graph criteria register their own with
/// scopedGraphMatcher() and list GRAPH_MATCHER_ID in their pack.
inline std::unique_ptr<StateManager>
    makeStateManager(const std::string& scoreSymbol = SCORE_SYMBOL,
                     size_t cacheCapacity = StateManager::DEFAULT_CATALOG_CACHE_CAPACITY)
{
    std::vector<MatchDescriptor> matchers{
        {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}};
    ensureNoopDispatchRegistered<TestHandle>();
    std::vector<DispatchDescriptor> dispatches{{DISPATCH_ID, "test dispatch", "test.dispatch"}};

    return std::make_unique<StateManager>(
        makeSchema(),
        std::move(matchers),
        std::move(dispatches),
        std::vector<KernelDescriptorPack>{makePack({KERNEL_MATCHER_ID})},
        std::make_shared<NativeKernelHeuristic>(scoreSymbol),
        "test.graph",
        "engine 'test fixture'",
        cacheCapacity);
}

/// The same engine as makeStateManager(), but carrying @p engine so its on-disk
/// winner-cache shard resolves. makeStateManager() leaves the identity empty, which
/// disables the disk cache, so every test that does not opt in stays in-memory only.
/// @param winnerCacheCapacity Lets a test reach the eviction bound without recording the
///        thousands of rankings the production default holds.
/// @param pack The engine's one pack; the fixture's kernel-scoped pack by default.
inline std::unique_ptr<StateManager>
    makeIdentifiedStateManager(EngineIdentity engine,
                               size_t winnerCacheCapacity
                               = StateManager::DEFAULT_WINNER_CACHE_CAPACITY,
                               KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID}))
{
    std::vector<MatchDescriptor> matchers{
        {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}};
    ensureNoopDispatchRegistered<TestHandle>();
    std::vector<DispatchDescriptor> dispatches{{DISPATCH_ID, "test dispatch", "test.dispatch"}};

    return std::make_unique<StateManager>(makeSchema(),
                                          std::move(matchers),
                                          std::move(dispatches),
                                          std::vector<KernelDescriptorPack>{std::move(pack)},
                                          std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                          "test.graph",
                                          "engine 'test fixture'",
                                          StateManager::DEFAULT_CATALOG_CACHE_CAPACITY,
                                          std::move(engine),
                                          winnerCacheCapacity);
}

/// An engine identified by name alone: no revision, no UHD, no model hash. Pairs with
/// `winnerCacheShardPath({engineName}, ...)`.
inline std::unique_ptr<StateManager> makeNamedStateManager(const std::string& engineName)
{
    return makeIdentifiedStateManager(EngineIdentity{engineName});
}

/// As above, with @p pack in place of the fixture's pack.
inline std::unique_ptr<StateManager> makeNamedStateManager(const std::string& engineName,
                                                           KernelDescriptorPack pack)
{
    return makeIdentifiedStateManager(
        EngineIdentity{engineName}, StateManager::DEFAULT_WINNER_CACHE_CAPACITY, std::move(pack));
}

/// Installs @p handler under @p symbol for the object's lifetime, replacing
/// makeTestDispatches()'s no-op and restoring it after.
template <typename THandle>
class ScopedDispatchRegistration
{
public:
    ScopedDispatchRegistration(std::string symbol, const IKernelDispatchHandler<THandle>& handler)
        : _symbol(std::move(symbol))
        , _previous(DispatchRegistry<THandle>::replaceSymbol(_symbol, &handler))
    {
    }

    ~ScopedDispatchRegistration()
    {
        if(_previous != nullptr)
        {
            static_cast<void>(DispatchRegistry<THandle>::replaceSymbol(_symbol, _previous));
        }
        else
        {
            DispatchRegistry<THandle>::unregisterSymbol(_symbol);
        }
    }

    ScopedDispatchRegistration(const ScopedDispatchRegistration&) = delete;
    ScopedDispatchRegistration& operator=(const ScopedDispatchRegistration&) = delete;

private:
    std::string _symbol;
    const IKernelDispatchHandler<THandle>* _previous = nullptr;
};

/// Models a real provider handle: every shipped handle exposes getStream(), and
/// GenericPlanBuilder static_asserts it, since benchmarking times candidates on that
/// stream.
struct StubHandle
{
    void storeEngineDetailsDetachedBuffer(const void* /*ptr*/,
                                          std::unique_ptr<flatbuffers::DetachedBuffer> buffer)
    {
        _buffers.push_back(std::move(buffer));
    }

    // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
    hipStream_t getStream() const
    {
        return nullptr;
    }

private:
    std::vector<std::unique_ptr<flatbuffers::DetachedBuffer>> _buffers;
};

struct StubSettings
{
    IngestorSettings ingestorSettings;
};

struct StubContext
{
    void setExecutionSettings(const StubSettings& settings)
    {
        _settings = settings;
    }

    const StubSettings& executionSettings() const
    {
        return _settings;
    }

    void setPlan(std::unique_ptr<hipdnn_plugin_sdk::IPlan<StubHandle>> plan)
    {
        _plan = std::move(plan);
    }

    bool hasPlan() const
    {
        return _plan != nullptr;
    }

    const hipdnn_plugin_sdk::IPlan<StubHandle>& plan() const
    {
        return *_plan;
    }

private:
    StubSettings _settings;
    std::unique_ptr<hipdnn_plugin_sdk::IPlan<StubHandle>> _plan;
};

class StubDeviceResolver : public IDeviceResolver<StubHandle>
{
public:
    DeviceId deviceId(const StubHandle& /*handle*/) const override
    {
        return 0;
    }

    const DeviceProperties& deviceProperties(DeviceId /*deviceId*/) const override
    {
        return _properties;
    }

private:
    DeviceProperties _properties = testDeviceProperties();
};

class StubWorkspaceHandler : public IKernelDispatchHandler<StubHandle>
{
public:
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        return static_cast<size_t>(kernel.getIntMetadata(BLOCK_SIZE));
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& /*bound*/,
                                              const KernelDefinition& /*kernel*/) const override
    {
        return std::make_unique<PreparedDispatch>();
    }

    void launch(const StubHandle& /*handle*/,
                const PreparedDispatch& /*prepared*/,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* /*workspace*/) const override
    {
    }
};

inline std::vector<DispatchDescriptor> makeStubDispatches()
{
    // Checked per call, not once: a ScopedDispatchRegistration that ran before the first
    // call here restores a null previous entry by unregistering, so a one-shot static
    // would leave every later caller with an unresolvable symbol.
    ensureNoopDispatchRegistered<StubHandle>("hipdnn.kernel_ingestor.test.dispatch");
    return {{DISPATCH_ID, "test dispatch", "hipdnn.kernel_ingestor.test.dispatch"}};
}

inline std::unique_ptr<KernelIngestorStateManager<StubHandle>> makeStubStateManager()
{
    MetadataSchema schema;
    schema.id = SCHEMA_ID;
    schema.name = "test schema";
    schema.fields = {{BLOCK_SIZE, MetadataType::INT, MetadataValue{int64_t{64}}},
                     {DTYPE, MetadataType::STRING, std::nullopt}};

    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "test pack";
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeTestKernel(testId(0x64), "kernel_64_float", 64, "FLOAT")};

    return std::make_unique<KernelIngestorStateManager<StubHandle>>(
        std::move(schema),
        std::vector<MatchDescriptor>{},
        makeStubDispatches(),
        std::vector<KernelDescriptorPack>{std::move(pack)},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        GRAPH_MATCH_SYMBOL);
}

inline EngineDescriptor
    makeEngineWithKnobs(std::vector<std::string> knobs,
                        std::optional<hipdnn_data_sdk::utilities::Version> sdkVersion
                        = std::nullopt)
{
    EngineDescriptor engine;
    engine.id = ENGINE_ID;
    engine.name = "test:engine";
    engine.heuristicId = HEURISTIC_ID;
    engine.metadataSchemaId = SCHEMA_ID;
    engine.knobs = std::move(knobs);
    if(sdkVersion.has_value())
    {
        engine.sdkVersion = *sdkVersion;
    }
    return engine;
}

inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper makeFloatKnobEngineConfig(
    flatbuffers::FlatBufferBuilder& builder, const std::string& knobName, double value)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::vector<flatbuffers::Offset<KnobSetting>> knobSettings;
    knobSettings.push_back(CreateKnobSettingDirect(builder,
                                                   knobName.c_str(),
                                                   KnobValue::FloatValue,
                                                   CreateFloatValue(builder, value).Union()));
    const auto knobsVector = builder.CreateVector(knobSettings);
    builder.Finish(CreateEngineConfig(builder, ENGINE_ID.front(), knobsVector));

    return hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper(
        builder.GetBufferPointer(), builder.GetSize());
}

inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper makeStringKnobEngineConfig(
    flatbuffers::FlatBufferBuilder& builder, const std::string& knobName, const std::string& value)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::vector<flatbuffers::Offset<KnobSetting>> knobSettings;
    knobSettings.push_back(
        CreateKnobSettingDirect(builder,
                                knobName.c_str(),
                                KnobValue::StringValue,
                                CreateStringValueDirect(builder, value.c_str()).Union()));
    const auto knobsVector = builder.CreateVector(knobSettings);
    builder.Finish(CreateEngineConfig(builder, ENGINE_ID.front(), knobsVector));

    return hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper(
        builder.GetBufferPointer(), builder.GetSize());
}

/// Ceiling on every wait in the concurrency tests: bounds a hang to a named assertion
/// instead of a killed binary with no diagnosis. Named MAX_WAIT because winerror.h makes
/// WAIT_TIMEOUT a macro.
constexpr auto MAX_WAIT = std::chrono::seconds(30);

class Gate
{
public:
    bool wait()
    {
        std::unique_lock<std::mutex> lock(_mutex);
        return _cv.wait_for(lock, MAX_WAIT, [this] { return _open; });
    }

    void open()
    {
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            _open = true;
        }
        _cv.notify_all();
    }

private:
    std::mutex _mutex;
    std::condition_variable _cv;
    bool _open = false;
};

/// Runs @p body(i) on @p threadCount threads released together, then joins them all.
template <typename Body>
void runConcurrently(int threadCount, Body body)
{
    Gate start;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(threadCount));

    for(int i = 0; i < threadCount; ++i)
    {
        threads.emplace_back([&start, &body, i]() {
            EXPECT_TRUE(start.wait()) << "thread " << i << " timed out waiting to start";
            body(i);
        });
    }

    start.open();
    for(auto& thread : threads)
    {
        thread.join();
    }
}

/// Builds an engine config setting each of @p settings, an integer knob each. Knob ids are free
/// text, so `<slot>.<field>` and the `global.` knobs can be set alike.
inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper
    makeIntKnobsEngineConfig(flatbuffers::FlatBufferBuilder& builder,
                             const std::vector<std::pair<std::string, int64_t>>& settings)
{
    using namespace hipdnn_flatbuffers_sdk::data_objects;

    std::vector<flatbuffers::Offset<KnobSetting>> knobSettings;
    knobSettings.reserve(settings.size());
    for(const auto& [name, value] : settings)
    {
        knobSettings.push_back(CreateKnobSettingDirect(
            builder, name.c_str(), KnobValue::IntValue, CreateIntValue(builder, value).Union()));
    }
    const auto knobsVector = builder.CreateVector(knobSettings);
    builder.Finish(CreateEngineConfig(builder, ENGINE_ID.front(), knobsVector));

    return hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper(
        builder.GetBufferPointer(), builder.GetSize());
}

inline hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper makeIntKnobEngineConfig(
    flatbuffers::FlatBufferBuilder& builder, const std::string& knobName, int64_t value)
{
    return makeIntKnobsEngineConfig(builder, {{knobName, value}});
}

/// A short value no other live ScopedCacheDir shares, in this process or any other: a
/// steady-clock reading in microseconds, bounded to 8 digits, separates concurrent processes,
/// the counter separates two guards within one process. Not getpid(): <unistd.h> does not
/// exist on Windows. Kept short because the cache shard path nests deeply under this
/// directory and must stay within the Windows MAX_PATH limit.
inline std::string uniqueSuffix()
{
    static std::atomic<uint64_t> s_counter{0};
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    return std::to_string(static_cast<uint64_t>(micros) % 100000000U) + "_"
           + std::to_string(s_counter.fetch_add(1));
}

/// Points HIPDNN_CACHE_DIR at a directory of this test's own for the guard's lifetime and
/// restores the caller's value after.
///
/// Also neutralizes HIPDNN_DISABLE_CACHE for the same window. An ambient truthy value in
/// the runner's environment makes cacheRoot() return empty before it reads
/// HIPDNN_CACHE_DIR at all, which silently turns every disk test into a test of the
/// in-memory fallback.
class ScopedCacheDir
{
public:
    explicit ScopedCacheDir(const std::string& name)
        : _path(std::filesystem::temp_directory_path()
                / ("hit_" + uniqueSuffix() + "_" + name.substr(0, MAX_NAME_CHARS)))
        , _cacheDirEnv(CACHE_DIR_ENV, _path.string())
        , _cacheDisableEnv(DISABLE_CACHE_ENV)
    {
        std::filesystem::remove_all(_path);
        std::filesystem::create_directories(_path);
    }

    ScopedCacheDir(const ScopedCacheDir&) = delete;
    ScopedCacheDir& operator=(const ScopedCacheDir&) = delete;
    ScopedCacheDir(ScopedCacheDir&&) = delete;
    ScopedCacheDir& operator=(ScopedCacheDir&&) = delete;

    ~ScopedCacheDir()
    {
        std::error_code ignored;
        std::filesystem::remove_all(_path, ignored);
    }

    const std::filesystem::path& path() const
    {
        return _path;
    }

private:
    static constexpr const char* CACHE_DIR_ENV = "HIPDNN_CACHE_DIR";
    static constexpr const char* DISABLE_CACHE_ENV = "HIPDNN_DISABLE_CACHE";
    static constexpr size_t MAX_NAME_CHARS = 12;

    std::filesystem::path _path;
    hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter _cacheDirEnv;
    hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter _cacheDisableEnv;
};

/// A kernel with id testId(@p seed), @p name as its name and entry point, and @p metadata.
inline KernelDescriptor
    makeSlotKernel(uint8_t seed, const std::string& name, MetadataValues metadata)
{
    KernelDescriptor kernel;
    kernel.id = testId(seed);
    kernel.name = name;
    kernel.source.sourceFile = "Test.cpp";
    kernel.source.entryPoint = name;
    kernel.metadata = std::move(metadata);
    return kernel;
}

/// A pack of @p kernels serving slot @p slot of ENGINE_ID, with id testId(@p packSeed).
inline KernelDescriptorPack makeSlotPack(uint8_t packSeed,
                                         const std::string& slot,
                                         std::vector<KernelDescriptor> kernels,
                                         const std::vector<std::string>& arch = {})
{
    KernelDescriptorPack pack;
    pack.id = testId(packSeed);
    pack.name = slot + " pack";
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.arch = arch;
    pack.slot = slot;
    pack.kernels = std::move(kernels);
    return pack;
}

/// @p kernel with one kpack entry per name in @p launches, each of its own symbol, in place of
/// `source`.
inline KernelDescriptor withLaunches(KernelDescriptor kernel, const std::set<std::string>& launches)
{
    kernel.source = KernelSource{};
    for(const auto& launch : launches)
    {
        auto symbol = kernel.name;
        symbol += '/';
        symbol += launch;
        kernel.sources.emplace(launch,
                               makeKpackSource("kpack/test.kpack", symbol, launch + "_kernel"));
    }
    return kernel;
}

/// A ranking of the kernels testId(@p seeds), best first, from pack @p packId and dispatch
/// @p dispatchId. Times ascend from 1.0, so the first entry measures 1.0 ms.
inline WinnerRecord makeRanking(const DescriptorId& packId,
                                const DescriptorId& dispatchId,
                                const std::vector<uint8_t>& seeds)
{
    WinnerRecord record;
    record.reserve(seeds.size());
    double time = 1.0;
    for(const auto seed : seeds)
    {
        record.push_back(RankedEntry{testId(seed), packId, dispatchId, time});
        time += 1.0;
    }
    return record;
}

/// A synthetic three-slot engine (prep, dkdv, dq; RFC 0021) for plan, workspace and enumeration
/// tests. Its native graph match publishes the shared-workspace tokens, and each slot's handler
/// records what it was launched with. Nested so that its names stay out of other fixtures' scopes.
namespace slotted
{

constexpr const char* GRAPH_MATCH = "hipdnn.kernel_ingestor.test.slotted_engine.graph_match";
constexpr const char* SHARED_TOKEN = "ws.bytes";
constexpr const char* DELTA_OFFSET_TOKEN = "ws.delta.offset";
constexpr const char* LSE_OFFSET_TOKEN = "ws.lse.offset";
constexpr const char* SEQLEN_TOKEN = "seqlen";
constexpr const char* BLOCK_M = "block_m";
constexpr const char* SCRATCH = "scratch";
constexpr int64_t DELTA_OFFSET = 0;
constexpr int64_t LSE_OFFSET = 512;

/// What the graph match publishes. Global because a graph match is a plain function pointer;
/// SlottedEngineFixture resets it on construction.
struct GraphMatchConfig
{
    int64_t sharedBytes = 1000;
    bool declines = false;
};

inline GraphMatchConfig& graphMatchConfig()
{
    static GraphMatchConfig s_config;
    return s_config;
}

inline std::optional<BoundTokens> slottedGraphMatch(const MatchContext& /*context*/)
{
    const auto& config = graphMatchConfig();
    if(config.declines)
    {
        return std::nullopt;
    }
    return BoundTokens{
        {SHARED_TOKEN, config.sharedBytes},
        {SCRATCH_OFFSET_TOKEN,
         static_cast<int64_t>(alignSharedWorkspace(static_cast<size_t>(config.sharedBytes)))},
        {DELTA_OFFSET_TOKEN, DELTA_OFFSET},
        {LSE_OFFSET_TOKEN, LSE_OFFSET},
        {SEQLEN_TOKEN, int64_t{128}}};
}

struct SlotLaunch
{
    std::string slot;
    DescriptorId kernel{};
    /// The workspace pointer the handler was handed: the plan's unshifted base.
    const void* workspace = nullptr;
    /// What the handler read from the graph match's tokens in prepare().
    int64_t scratchOffset = 0;
    int64_t deltaOffset = 0;
};

/// What the handlers did, and which kernels fail to prepare.
struct SlotLog
{
    std::vector<SlotLaunch> launches;
    std::set<DescriptorId> failingPrepare;
    /// Kernels whose prepare throws a HipdnnPluginException of the given status.
    std::map<DescriptorId, hipdnnPluginStatus_t> failingPrepareWithStatus;
    std::set<DescriptorId> failingLaunch;

    std::vector<std::string> slotOrder() const
    {
        std::vector<std::string> order;
        order.reserve(launches.size());
        for(const auto& launch : launches)
        {
            order.push_back(launch.slot);
        }
        return order;
    }
};

class RecordingSlotHandler : public IKernelDispatchHandler<StubHandle>
{
    struct Prepared : PreparedDispatch
    {
        DescriptorId kernel{};
        int64_t scratchOffset = 0;
        int64_t deltaOffset = 0;
    };

public:
    /// @param launches What the handler launches per kernel; empty for a single-launch kernel.
    RecordingSlotHandler(std::string slot, SlotLog& log, std::set<std::string> launches = {})
        : _slot(std::move(slot))
        , _log(&log)
        , _launches(std::move(launches))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launches;
    }

    /// Scratch only, as RFC 0021 §6 requires of a slotted kernel. A negative scratch models
    /// a handler that refuses the kernel's workspace with BAD_PARAM.
    size_t workspaceBytes(const MatchContext& /*context*/,
                          const BoundTokens& /*bound*/,
                          const KernelDefinition& kernel) const override
    {
        const auto scratch = kernel.getIntMetadata(SCRATCH);
        if(scratch < 0)
        {
            throw HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                        "kernel '" + kernel.name + "' refuses its workspace");
        }
        return static_cast<size_t>(scratch);
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& /*context*/,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        if(_log->failingPrepare.count(kernel.kernelId) != 0)
        {
            throw std::runtime_error("synthetic prepare failure");
        }
        if(const auto failing = _log->failingPrepareWithStatus.find(kernel.kernelId);
           failing != _log->failingPrepareWithStatus.end())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(failing->second,
                                                           "synthetic prepare status failure");
        }
        auto prepared = std::make_unique<Prepared>();
        prepared->kernel = kernel.kernelId;
        prepared->scratchOffset = tryGetBoundInt(bound, SCRATCH_OFFSET_TOKEN).value_or(-1);
        prepared->deltaOffset = tryGetBoundInt(bound, DELTA_OFFSET_TOKEN).value_or(-1);
        return prepared;
    }

    void launch(const StubHandle& /*handle*/,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* /*deviceBuffers*/,
                uint32_t /*numDeviceBuffers*/,
                void* workspace) const override
    {
        const auto& state = static_cast<const Prepared&>(prepared);
        if(_log->failingLaunch.count(state.kernel) != 0)
        {
            throw std::runtime_error("synthetic launch failure");
        }
        _log->launches.push_back(
            {_slot, state.kernel, workspace, state.scratchOffset, state.deltaOffset});
    }

private:
    std::string _slot;
    SlotLog* _log;
    std::set<std::string> _launches;
};

struct SlotKernel
{
    uint8_t seed;
    const char* name;
    int64_t blockM;
    int64_t scratch;
};

/// prep {2 kernels}, dkdv {3}, dq {2}: twelve combinations. Kernel ids sort as seeds do.
inline std::vector<std::vector<SlotKernel>> defaultSlotKernels()
{
    return {{{0x11, "prep_a", 64, 0}, {0x12, "prep_b", 128, 256}},
            {{0x21, "dkdv_a", 64, 4096}, {0x22, "dkdv_b", 128, 16384}, {0x23, "dkdv_c", 256, 8192}},
            {{0x31, "dq_a", 64, 2048}, {0x32, "dq_b", 128, 12288}}};
}

inline const std::vector<std::string>& slotNames()
{
    static const std::vector<std::string> s_names{"prep", "dkdv", "dq"};
    return s_names;
}

/// The engine, its handlers, and the symbols they register, for one test.
class SlottedEngineFixture
{
public:
    using Engine = GenericEngine<StubHandle, StubSettings, StubContext>;

    /// @param timer Replaces the benchmark's HIP-event timer, so benchmarking runs without a device.
    /// @param launchesBySlot The launch names of each slot named here: its handler declares them
    ///        and each of its kernels carries one kpack entry per name instead of `source`.
    /// @param identity The state manager's engine identity; a named one gives the engine an
    ///        on-disk winner cache under HIPDNN_CACHE_DIR, an empty one keeps records in memory.
    explicit SlottedEngineFixture(const std::vector<std::vector<SlotKernel>>& kernelsBySlot
                                  = defaultSlotKernels(),
                                  BenchmarkPlan<StubHandle>::Timer timer = {},
                                  const std::map<size_t, std::set<std::string>>& launchesBySlot
                                  = {},
                                  EngineIdentity identity = {})
    {
        graphMatchConfig() = GraphMatchConfig{};
        GraphMatchRegistry::registerSymbol(GRAPH_MATCH, &slottedGraphMatch);

        EngineDescriptor engine = makeEngineWithKnobs({});
        engine.name = "test:slotted";
        engine.graphMatchNativeSymbol = GRAPH_MATCH;
        engine.sharedWorkspaceToken = SHARED_TOKEN;

        std::vector<KernelSlotInput> inputs;
        std::vector<DispatchDescriptor> dispatches;
        const auto& names = slotNames();
        inputs.reserve(names.size());
        dispatches.reserve(names.size());
        _handlers.reserve(names.size());
        _symbols.reserve(names.size());
        engine.slots.reserve(names.size());
        for(size_t slot = 0; slot < names.size(); ++slot)
        {
            const auto base = static_cast<uint8_t>(0x10 * (slot + 1));
            const auto dispatchId = testId(static_cast<uint8_t>(0xD0 + slot));
            _symbols.push_back("hipdnn.kernel_ingestor.test.slotted_engine.dispatch."
                               + names[slot]);
            const auto launches = launchesBySlot.find(slot);
            const std::set<std::string> slotLaunches
                = launches == launchesBySlot.end() ? std::set<std::string>{} : launches->second;
            _handlers.push_back(
                std::make_unique<RecordingSlotHandler>(names[slot], _log, slotLaunches));
            DispatchRegistry<StubHandle>::registerSymbol(_symbols.back(), _handlers.back().get());
            dispatches.push_back({dispatchId, names[slot] + " dispatch", _symbols.back()});

            std::vector<KernelDescriptor> kernels;
            for(const auto& spec : kernelsBySlot[slot])
            {
                MetadataValues metadata{{BLOCK_M, MetadataValue{spec.blockM}},
                                        {SCRATCH, MetadataValue{spec.scratch}}};
                kernels.push_back(
                    slotLaunches.empty()
                        ? makeSlotKernel(spec.seed, spec.name, std::move(metadata))
                        : withLaunches(makeSlotKernel(spec.seed, spec.name, std::move(metadata)),
                                       slotLaunches));
            }
            auto pack = makeSlotPack(base, names[slot], std::move(kernels));
            pack.dispatchId = dispatchId;

            MetadataSchema schema{testId(static_cast<uint8_t>(0xA0 + slot)),
                                  names[slot] + " kmd",
                                  {{BLOCK_M, MetadataType::INT, std::nullopt},
                                   {SCRATCH, MetadataType::INT, std::nullopt}}};
            inputs.push_back({names[slot],
                              std::move(schema),
                              {std::move(pack)},
                              std::make_shared<UnrankedKernelHeuristic>()});

            SlotDescriptor described;
            described.name = names[slot];
            described.metadataSchemaId = testId(static_cast<uint8_t>(0xA0 + slot));
            described.knobs = {BLOCK_M};
            engine.slots.push_back(std::move(described));
        }

        auto manager = std::make_unique<KernelIngestorStateManager<StubHandle>>(
            std::move(inputs),
            std::vector<MatchDescriptor>{},
            std::move(dispatches),
            GRAPH_MATCH,
            SHARED_TOKEN,
            "engine 'slotted fixture'",
            KernelIngestorStateManager<StubHandle>::DEFAULT_CATALOG_CACHE_CAPACITY,
            std::move(identity));
        _descriptor = engine;
        _manager = manager.get();
        _engine = std::make_unique<Engine>(
            std::move(engine),
            std::move(manager),
            _resolver,
            std::map<std::string, std::map<std::string, HeuristicDescriptor>>{},
            std::map<std::string, std::set<std::string>>{},
            std::string{},
            nlohmann::json::object(),
            std::move(timer));
    }

    ~SlottedEngineFixture()
    {
        _engine.reset();
        for(const auto& symbol : _symbols)
        {
            DispatchRegistry<StubHandle>::unregisterSymbol(symbol);
        }
        GraphMatchRegistry::unregisterSymbol(GRAPH_MATCH);
    }

    SlottedEngineFixture(const SlottedEngineFixture&) = delete;
    SlottedEngineFixture& operator=(const SlottedEngineFixture&) = delete;
    SlottedEngineFixture(SlottedEngineFixture&&) = delete;
    SlottedEngineFixture& operator=(SlottedEngineFixture&&) = delete;

    Engine& engine()
    {
        return *_engine;
    }

    SlotLog& log()
    {
        return _log;
    }

    /// The engine's state manager, which owns its winner records.
    const KernelIngestorStateManager<StubHandle>& manager() const
    {
        return *_manager;
    }

    /// The execution settings the engine's plan builder reads from @p config, without building a
    /// plan: what initializeExecutionSettings alone accepts or rejects.
    StubSettings
        settingsFor(const TestGraph& graph,
                    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& config)
    {
        const GenericPlanBuilder<StubHandle, StubSettings, StubContext> builder(
            _descriptor, *_manager, _resolver);
        StubSettings settings;
        builder.initializeExecutionSettings(StubHandle{}, graph, config, settings);
        return settings;
    }

    StubContext planFor(const TestGraph& graph,
                        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& config)
    {
        StubContext context;
        const StubHandle handle;
        _engine->initializeExecutionContext(handle, graph, config, context);
        return context;
    }

private:
    SlotLog _log;
    StubDeviceResolver _resolver;
    std::vector<std::string> _symbols;
    std::vector<std::unique_ptr<RecordingSlotHandler>> _handlers;
    const KernelIngestorStateManager<StubHandle>* _manager = nullptr;
    std::unique_ptr<Engine> _engine;
    EngineDescriptor _descriptor;
};

} // namespace slotted
} // namespace hipdnn_plugin_sdk::ingestor::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
