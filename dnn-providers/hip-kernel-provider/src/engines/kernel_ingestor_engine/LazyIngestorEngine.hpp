// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

#include <hipdnn_flatbuffers_sdk/data_objects/engine_prediction_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/EngineConfigWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/OperationFamily.hpp>
#include <hipdnn_plugin_sdk/ingestor/StagedApplicability.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>

#include "core/ApplicabilityManager.hpp"
#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file LazyIngestorEngine.hpp
 * @brief The proxy engine of RFC 0028 § 4.4: the engine-manager entry of an advertised
 * descriptor-backed engine, built from its UED record, that completes the engine on first use.
 *
 * The Container inserts one proxy per UED record at construction, so the engine manager's
 * registry, order and staged/sequential choice are fixed before any engine completes. A proxy
 * is always staged. It neither stores nor evaluates the engine's operation mask: the
 * ApplicabilityManager's operation gate (RFC 0028 § 4.1) runs before the proxy is asked, so a
 * graph query that reaches the proxy, or any by-id call, completes the engine through the
 * runtime and forwards to the engine object built over the completed state. A declined engine
 * stays advertised, is never applicable, and answers every by-id call as an engine the manager
 * does not hold (RFC 0028 § 4.2).
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// The proxy engine of one advertised UED record. See the file comment.
class LazyIngestorEngine final : public hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>,
                                 public hipdnn_plugin_sdk::ingestor::IStagedApplicability<Handle>
{
public:
    using Engine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;
    using IGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
    using IEngineConfig = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig;

    /// @param engineId The id the engine's UED record advertises.
    /// @param runtime The runtime the engine completes in; held for the proxy's lifetime.
    LazyIngestorEngine(int64_t engineId, std::shared_ptr<LazyRuntime> runtime)
        : _engineId(engineId)
        , _runtime(std::move(runtime))
    {
    }

    int64_t id() const override
    {
        return _engineId;
    }

    bool isApplicable(Handle& handle, const IGraph& opGraph) const override
    {
        const auto* engine = ensure(CompletionTrigger::GRAPH);
        return engine != nullptr && engine->isApplicable(handle, opGraph);
    }

    hipdnn_plugin_sdk::ingestor::StagedApplicability
        beginApplicability(Handle& handle,
                           const IGraph& opGraph,
                           hipdnn_plugin_sdk::ingestor::ApplicabilityScope& scope) const override
    {
        hipdnn_plugin_sdk::ingestor::StagedApplicability declined;
        declined.decided = true;
        const auto* engine = ensure(CompletionTrigger::GRAPH);
        if(engine == nullptr)
        {
            return declined;
        }
        if(_staged == nullptr)
        {
            declined.verdict = engine->isApplicable(handle, opGraph);
            return declined;
        }
        return _staged->beginApplicability(handle, opGraph, scope);
    }

    bool finishApplicability(
        hipdnn_plugin_sdk::ingestor::PendingApplicability&& pending) const override
    {
        // A pending exists only when beginApplicability forwarded to a staged engine object, so
        // _staged was set before it was returned.
        return _staged->finishApplicability(std::move(pending));
    }

    void getDetails(Handle& handle,
                    const IGraph& opGraph,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        completedEngine().getDetails(handle, opGraph, detailsOut);
    }

    void enumerateCandidates(Handle& handle,
                             const IGraph& opGraph,
                             const IEngineConfig& engineConfig,
                             uint64_t offset,
                             uint64_t limit,
                             hipdnnPluginConstData_t& detailsOut) const override
    {
        completedEngine().enumerateCandidates(
            handle, opGraph, engineConfig, offset, limit, detailsOut);
    }

    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT
        getPrediction(Handle& handle,
                      const IGraph& opGraph,
                      const IEngineConfig& config,
                      hipdnnEnginePredictionKind_t kind,
                      bool evaluate) const override
    {
        return completedEngine().getPrediction(handle, opGraph, config, kind, evaluate);
    }

    size_t getMaxWorkspaceSize(const Handle& handle,
                               const IGraph& opGraph,
                               const IEngineConfig& engineConfig) const override
    {
        return completedEngine().getMaxWorkspaceSize(handle, opGraph, engineConfig);
    }

    void initializeExecutionContext(const Handle& handle,
                                    const IGraph& opGraph,
                                    const IEngineConfig& engineConfig,
                                    Context& executionContext) const override
    {
        completedEngine().initializeExecutionContext(
            handle, opGraph, engineConfig, executionContext);
    }

private:
    /// The engine object over the completed state, built once for this proxy on the first call
    /// that asks for it; null when the engine declined. Never throws.
    const Engine* ensure(CompletionTrigger trigger) const
    {
        std::call_once(_built, [this, trigger] {
            _engine = _runtime->buildEngine(_engineId, trigger);
            _staged = dynamic_cast<hipdnn_plugin_sdk::ingestor::IStagedApplicability<Handle>*>(
                _engine.get());
        });
        return _engine.get();
    }

    /// ensure() for the by-id calls, which no operation gate precedes. A declined engine
    /// answers as one the engine manager does not hold.
    const Engine& completedEngine() const
    {
        const auto* engine = ensure(CompletionTrigger::BY_ID);
        if(engine == nullptr)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                "Engine with ID " + std::to_string(_engineId) + " not found.");
        }
        return *engine;
    }

    int64_t _engineId;
    std::shared_ptr<LazyRuntime> _runtime;

    mutable std::once_flag _built;
    /// Written once, under _built.
    mutable std::unique_ptr<Engine> _engine;
    mutable hipdnn_plugin_sdk::ingestor::IStagedApplicability<Handle>* _staged = nullptr;
};

/// The proxy engine of @p record, completing in @p runtime.
inline std::unique_ptr<hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>>
    makeLazyIngestorEngine(const hipdnn_plugin_sdk::ingestor::UedRecord& record,
                           std::shared_ptr<LazyRuntime> runtime)
{
    return std::make_unique<LazyIngestorEngine>(record.engineId, std::move(runtime));
}

/// The operation gate of @p record: the arms its `operations` names and its
/// `operations_match`. Computed at registration, never on a query. A failure (only a
/// hand-built record can name an unknown opcode) logs one ERROR and gives the untagged gate,
/// so the engine is considered for every graph and its own matcher decides.
inline core::ApplicabilityManager::OperationGate
    operationGateOf(const hipdnn_plugin_sdk::ingestor::UedRecord& record)
{
    core::ApplicabilityManager::OperationGate gate;
    gate.match = record.operationsMatch;
    try
    {
        hipdnn_plugin_sdk::ingestor::EngineDescriptor engine{};
        engine.name = record.name;
        engine.operations = record.operations;
        gate.mask = hipdnn_plugin_sdk::ingestor::engineOperationMask(engine);
    }
    catch(const std::exception& error)
    {
        HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '"
                                << record.name
                                << "' has no usable operation mask and is considered for "
                                   "every graph: "
                                << error.what());
        gate = core::ApplicabilityManager::OperationGate{};
    }
    return gate;
}

/// Registers @p record's proxy, completing in @p runtime, in @p manager as the Container
/// does: under the record's name and `sdk_version`, always with the record's operation gate
/// (operationGateOf()).
inline void addLazyIngestorEngine(core::ApplicabilityManager& manager,
                                  const hipdnn_plugin_sdk::ingestor::UedRecord& record,
                                  std::shared_ptr<LazyRuntime> runtime)
{
    manager.addEngine(makeLazyIngestorEngine(record, std::move(runtime)),
                      record.name,
                      record.sdkVersion,
                      operationGateOf(record));
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
