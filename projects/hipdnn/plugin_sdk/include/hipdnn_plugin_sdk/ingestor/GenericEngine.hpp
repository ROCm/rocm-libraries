// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <flatbuffers/flatbuffers.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/engine_details_generated.h>
#include <hipdnn_plugin_sdk/EnginePluginTypeTraits.hpp>
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/KnobFactory.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/heuristics/RankingMetric.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/EnginePredictor.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericPlanBuilder.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/StagedApplicability.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>

namespace hipdnn_plugin_sdk::ingestor
{

/// Names a directory into which makeEngine() writes each engine's selector, for comparing
/// the selector an L1 model was trained against with the one a build serves.
constexpr const char* SELECTOR_DUMP_DIR_ENV = "HIPDNN_UHD_SELECTOR_DUMP_DIR";

/// The first of @p knobs that @p fields does not declare, or nullptr. RFC 0017
/// §4 treats an undeclared knob as a load error, since the field supplies its type,
/// default, and legal values. Shared with the descriptor loader so a bad engine is
/// rejected while reading it, before its id is ever advertised.
inline const std::string* findUndeclaredKnob(const std::vector<std::string>& knobs,
                                             const std::vector<MetadataField>& fields)
{
    for(const auto& knob : knobs)
    {
        const auto declared
            = std::any_of(fields.begin(), fields.end(), [&knob](const MetadataField& field) {
                  return field.name == knob;
              });
        if(!declared)
        {
            return &knob;
        }
    }
    return nullptr;
}

namespace detail
{

/// Whether to log the warning @p key names: true only the first time this process sees it, so
/// a condition every Container of an engine meets is logged once rather than once per handle.
inline bool warnOnceInProcess(const std::string& key)
{
    static std::mutex s_mutex;
    static std::set<std::string> s_seen;
    const std::lock_guard<std::mutex> lock(s_mutex);
    return s_seen.insert(key).second;
}

} // namespace detail

/// The first knob @p engine exposes that @p fields does not declare, or nullptr.
/// The descriptor form of the vector overload above, which it forwards to.
inline const std::string* findUndeclaredKnob(const EngineDescriptor& engine,
                                             const std::vector<MetadataField>& fields)
{
    return findUndeclaredKnob(engine.knobs, fields);
}

/// One hipDNN engine, defined entirely by a UED and the packs naming it. The
/// engine's id is its UED name hashed into hipDNN's engine-id space.
template <typename THandle, typename TSettings, typename TContext>
class GenericEngine : public IEngine<THandle, TSettings, TContext>,
                      public IStagedApplicability<THandle>
{
public:
    using IGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
    using IEngineConfig = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig;

    /// @param provenance The engine's own `trained_against`: pass engineBindingProvenance(set).
    ///        Its `codegen_revision` is compared with each L1 model's recorded one, logging a
    ///        warning when they differ, and is published in the binding's `trained_against`, so
    ///        a model trained from those bindings records it. Without the key, or with a null
    ///        provenance, the engine never warns and publishes none.
    /// @throws std::invalid_argument if a knob names no field in the metadata schema, or, for a
    ///         slotted engine, in its slot's schema.
    GenericEngine(
        EngineDescriptor engine,
        std::unique_ptr<KernelIngestorStateManager<THandle>> stateManager,
        const IDeviceResolver<THandle>& deviceResolver,
        const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& predictions = {},
        const std::map<std::string, std::set<std::string>>& unavailablePredictionArches = {},
        std::string selectorRevision = {},
        nlohmann::json provenance = nlohmann::json::object(),
        typename BenchmarkPlan<THandle>::Timer timer = {})
        : _engine(std::move(engine))
        , _stateManager(std::move(stateManager))
        , _id(hipdnn_data_sdk::utilities::engineNameToId(_engine.name))
        , _planBuilder(_engine, *_stateManager, deviceResolver, std::move(timer))
        , _selectorRevision(selectorRevision.empty() ? "generic-untuned-v1/" + toString(_engine.id)
                                                           + "/" + _engine.revision.str()
                                                     : std::move(selectorRevision))
        , _provenance(std::move(provenance))
    {
        const auto check = [](const std::string& label,
                              const std::vector<std::string>& knobs,
                              const std::vector<MetadataField>& fields) {
            if(const auto* undeclared = findUndeclaredKnob(knobs, fields))
            {
                throw std::invalid_argument(label + " exposes knob '" + *undeclared
                                            + "', which its metadata schema does not declare");
            }
        };
        const auto engineLabel = "engine '" + _engine.name + "'";
        if(!_stateManager->isSlotted())
        {
            check(engineLabel, _engine.knobs, _stateManager->metadataSchema().fields);
        }
        else
        {
            // RFC 0021 §8: each slot's knobs name fields of that slot's own KMD.
            for(const auto& slot : _engine.slots)
            {
                const auto index = _stateManager->slotIndex(slot.name);
                if(!index.has_value())
                {
                    throw std::invalid_argument(engineLabel + " declares slot '" + slot.name
                                                + "', which its state manager does not hold");
                }
                check(engineLabel + " slot '" + slot.name + "'",
                      slot.knobs,
                      _stateManager->slotSchema(*index).fields);
            }
        }
        // RFC 0019 §3.1: the UED role map is this engine's L1 binding, keyed by each UHD's metric.
        // §4.1 selector_revision is re-checked here because this engine's selector also covers
        // its rankers, packs, kernels and native symbols; an L1 model measured against another
        // selector changes which engine is chosen. §8.1 codegen_revision is only warned about:
        // it moves when a compiler rebuilds the same kernels.
        // A null provenance (what `{}` constructs) is the same as an empty object.
        const auto codegenRevision = _provenance.is_object()
                                         ? _provenance.value("codegen_revision", std::string{})
                                         : std::string{};
        for(const auto& [metric, byArch] : predictions)
        {
            for(const auto& [arch, descriptor] : byArch)
            {
                if(descriptor.trainedAgainstSelectorRevision.empty())
                {
                    // Nothing to match against: a contract failure, not a wrong build.
                    refuseModel(metric,
                                arch,
                                descriptor,
                                hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::INVALID,
                                "model records no trained_against.selector_revision, so it "
                                "cannot be matched to a provider build");
                }
                else if(descriptor.trainedAgainstSelectorRevision != _selectorRevision)
                {
                    refuseModel(metric,
                                arch,
                                descriptor,
                                hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::UNAVAILABLE,
                                "model was trained against "
                                    + descriptor.trainedAgainstSelectorRevision
                                    + ", engine reports " + _selectorRevision);
                }
                else
                {
                    const auto& trainedCodegen = descriptor.trainedAgainstCodegenRevision;
                    // Either side recording none leaves nothing to compare.
                    if(!trainedCodegen.empty() && !codegenRevision.empty()
                       && trainedCodegen != codegenRevision
                       && detail::warnOnceInProcess(std::string(_engine.name)
                                                        .append("|")
                                                        .append(metric)
                                                        .append("|")
                                                        .append(arch)
                                                        .append("|")
                                                        .append(trainedCodegen)
                                                        .append("|")
                                                        .append(codegenRevision)))
                    {
                        HIPDNN_PLUGIN_LOG_WARN(
                            "ingestor: engine '"
                            << _engine.name << "' binds its " << metric << " model for " << arch
                            << ", which was measured on other code objects (trained against "
                            << trainedCodegen << ", engine reports " << codegenRevision
                            << "); its estimates may be stale until it is retrained");
                    }
                    _binding.bind(metric, arch, UhdKernelHeuristic::configFrom(descriptor));
                }
            }
        }
        // RFC 0019 §11.2: a refused, explicitly named model reports distrust ("do not pick
        // me"), unlike an engine with no model at all.
        for(const auto& [metric, arches] : unavailablePredictionArches)
        {
            for(const auto& arch : arches)
            {
                _binding.markUnusable(
                    metric,
                    arch,
                    hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::INVALID,
                    "The selected engine-prediction UHD is missing or incompatible");
            }
        }
    }

    /// Not relocatable: _planBuilder holds references into _engine and *_stateManager.
    GenericEngine(const GenericEngine&) = delete;
    GenericEngine& operator=(const GenericEngine&) = delete;
    GenericEngine(GenericEngine&&) = delete;
    GenericEngine& operator=(GenericEngine&&) = delete;

    const EngineDescriptor& descriptor() const
    {
        return _engine;
    }

    int64_t id() const override
    {
        return _id;
    }

    bool isApplicable(THandle& handle, const IGraph& opGraph) const override
    {
        return _planBuilder.isApplicable(handle, opGraph);
    }

    StagedApplicability beginApplicability(THandle& handle,
                                           const IGraph& opGraph,
                                           ApplicabilityScope& scope) const override
    {
        return _planBuilder.beginApplicability(handle, opGraph, scope);
    }

    bool finishApplicability(PendingApplicability&& pending) const override
    {
        return _planBuilder.finishApplicability(std::move(pending));
    }

    void getDetails(THandle& handle,
                    const IGraph& opGraph,
                    hipdnnPluginConstData_t& detailsOut) const override
    {
        flatbuffers::FlatBufferBuilder builder;

        std::vector<flatbuffers::Offset<hipdnn_flatbuffers_sdk::data_objects::Knob>> knobOffsets;
        // Advertised out-of-band: staying out of _engine.knobs keeps findUndeclaredKnob
        // from seeing it and readKnobFilter from filtering on it. Unconditional, since
        // the class-level static_assert already requires THandle to supply a stream.
        knobOffsets.push_back(KnobFactory::createIntKnob(
            builder, BENCHMARKING_KNOB_NAME, "Enable benchmarking", 0, 0, 1, 1, {}));
        for(const auto& knob : _planBuilder.getCustomKnobs(handle, opGraph))
        {
            knobOffsets.push_back(hipdnn_flatbuffers_sdk::data_objects::Knob::Pack(builder, &knob));
        }

        const auto knobs = builder.CreateVector(knobOffsets);
        const auto behaviorNotes = builder.CreateVector(_engine.behaviorNotes);
        const auto name = builder.CreateString(_engine.name);
        // Only an authored claim is written; an absent field tells the backend the
        // engine's numerical behavior is unknown.
        flatbuffers::Offset<flatbuffers::Vector<int32_t>> numericalNotes;
        if(_engine.numericalNotes.has_value())
        {
            numericalNotes = builder.CreateVector(*_engine.numericalNotes);
        }
        const auto engineDetails = hipdnn_flatbuffers_sdk::data_objects::CreateEngineDetails(
            builder, _id, knobs, behaviorNotes, name, 0, numericalNotes);
        builder.Finish(engineDetails);

        // Detached buffer outlives this call; the handle takes ownership.
        auto detachedBuffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
        detailsOut.ptr = detachedBuffer->data();
        detailsOut.size = detachedBuffer->size();
        handle.storeEngineDetailsDetachedBuffer(detailsOut.ptr, std::move(detachedBuffer));
    }

    void enumerateCandidates(THandle& handle,
                             const IGraph& opGraph,
                             const IEngineConfig& engineConfig,
                             uint64_t offset,
                             uint64_t limit,
                             hipdnnPluginConstData_t& detailsOut) const override
    {
        hipdnn_flatbuffers_sdk::data_objects::EngineDetailsT details;
        details.engine_id = _id;
        details.candidate_page
            = std::make_unique<hipdnn_flatbuffers_sdk::data_objects::EngineCandidatePageT>(
                _planBuilder.enumerateCandidates(handle, opGraph, engineConfig, offset, limit));
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(
            hipdnn_flatbuffers_sdk::data_objects::EngineDetails::Pack(builder, &details));
        auto buffer = std::make_unique<flatbuffers::DetachedBuffer>(builder.Release());
        detailsOut = {buffer->data(), buffer->size()};
        handle.storeEngineDetailsDetachedBuffer(detailsOut.ptr, std::move(buffer));
    }

    /// @brief L1 uses only graph bindings; L2 returns the calibrated ranker's exact candidate.
    /// Answers are in @p config's metric (RFC 0019 §11.4), named on every response. An
    /// unregistered metric throws BAD_PARAM rather than reporting UNAVAILABLE.
    /// @throws HipdnnPluginException INVALID_VALUE, from a configuration evaluation, when the
    ///         request or a descriptor is malformed: an unknown or duplicate constraint, a
    ///         benchmarking request no exact prediction can honour, or a descriptor plan build
    ///         would reject too.
    hipdnn_flatbuffers_sdk::data_objects::EnginePredictionT
        getPrediction(THandle& handle,
                      const IGraph& graph,
                      const IEngineConfig& config,
                      hipdnnEnginePredictionKind_t kind,
                      bool evaluate) const override
    {
        using namespace hipdnn_flatbuffers_sdk::data_objects;
        const std::string metric(heuristics::rankingMetric(config).name);
        if(evaluate && kind == HIPDNN_ENGINE_PREDICTION_CONFIGURATION)
        {
            EnginePredictionT result;
            result.engine_id = _id;
            result.kind = PredictionKind::CONFIGURATION;
            result.status = PredictionStatus::UNAVAILABLE;
            result.metric = metric;
            try
            {
                _planBuilder.predictConfiguration(handle, graph, config, result);
            }
            catch(const HipdnnPluginException& error)
            {
                // A malformed request or descriptor is a fault, not a missing estimate, so it
                // is not reported as UNAVAILABLE.
                if(error.getStatus() == HIPDNN_PLUGIN_STATUS_INVALID_VALUE)
                {
                    throw;
                }
                result.status = PredictionStatus::UNAVAILABLE;
                result.reason = error.what();
            }
            catch(const std::exception& error)
            {
                result.status = PredictionStatus::UNAVAILABLE;
                result.reason = error.what();
            }
            return result;
        }
        std::string arch;
        const auto features = _planBuilder.predictionFeatures(handle, graph, config, arch);
        auto result = _binding.predict(_id,
                                       _engine.name,
                                       _selectorRevision,
                                       metric,
                                       arch,
                                       features,
                                       evaluate && kind == HIPDNN_ENGINE_PREDICTION_ENGINE);
        if(result.status != hipdnn_flatbuffers_sdk::data_objects::PredictionStatus::AVAILABLE)
        {
            reportRefusal(metric, arch);
        }
        if(!result.binding_json.empty())
        {
            auto binding = nlohmann::json::parse(result.binding_json);
            // The loaded descriptor set, which a staleness check compares trained_against to.
            for(const auto& dependency : _provenance.items())
            {
                binding["trained_against"][dependency.key()] = dependency.value();
            }
            result.binding_json = binding.dump();
        }
        if(kind == HIPDNN_ENGINE_PREDICTION_CONFIGURATION)
        {
            result.kind = PredictionKind::CONFIGURATION;
            result.status = PredictionStatus::UNAVAILABLE;
            // Names the L2 ranker's model, not the L1 binding's, so capabilities can list it.
            // Read off the bindings: describing ranks nothing.
            result.uhd_id = _stateManager->calibratedModelId(metric, arch);
            result.reason = "Exact configuration prediction was not evaluated";
            if(!result.binding_json.empty())
            {
                auto binding = nlohmann::json::parse(result.binding_json);
                binding["role"] = "sort_kernel_catalog";
                if(result.uhd_id.empty())
                {
                    binding.erase("uhd_id");
                }
                else
                {
                    binding["uhd_id"] = result.uhd_id;
                }
                result.binding_json = binding.dump();
            }
        }
        return result;
    }

    size_t getMaxWorkspaceSize(const THandle& handle,
                               const IGraph& opGraph,
                               const IEngineConfig& engineConfig) const override
    {
        TSettings executionSettings;
        _planBuilder.initializeExecutionSettings(handle, opGraph, engineConfig, executionSettings);
        return _planBuilder.getMaxWorkspaceSize(handle, opGraph, executionSettings);
    }

    void initializeExecutionContext(const THandle& handle,
                                    const IGraph& opGraph,
                                    const IEngineConfig& engineConfig,
                                    TContext& executionContext) const override
    {
        TSettings executionSettings;
        _planBuilder.initializeExecutionSettings(handle, opGraph, engineConfig, executionSettings);
        executionContext.setExecutionSettings(executionSettings);
        _planBuilder.buildPlan(handle, opGraph, engineConfig, executionContext);
    }

private:
    /// Marks @p model unusable for (@p metric, @p arch) and keeps why, for reportRefusal().
    void refuseModel(const std::string& metric,
                     const std::string& arch,
                     const HeuristicDescriptor& model,
                     hipdnn_flatbuffers_sdk::data_objects::PredictionStatus status,
                     const std::string& reason)
    {
        _refusals[{metric, arch}] = "model=" + toString(model.id) + " disabled: " + reason;
        _binding.markUnusable(metric, arch, status, reason);
    }

    /// Logs why the model serving (@p metric, device @p arch) was refused, once per process,
    /// when a request on that architecture meets it: selection then ranks this engine in static
    /// order without saying so. Not at construction, where every other architecture's model in
    /// the set (each trained against its own architecture's selector) would be reported too.
    /// @param arch The device `gcnArchName`. The refusal reported is the one the binding
    ///             applied, so a refused `default` behind a bound architecture model is not.
    void reportRefusal(const std::string& metric, const std::string& arch) const
    {
        const auto matched = _binding.refusedArch(metric, arch);
        if(!matched)
        {
            return;
        }
        const auto refusal = _refusals.find({metric, *matched});
        if(refusal == _refusals.end())
        {
            return;
        }
        static std::mutex s_mutex;
        static std::set<std::string> s_logged;
        {
            const std::lock_guard<std::mutex> lock(s_mutex);
            if(!s_logged.insert(_engine.name + '\n' + metric + '\n' + *matched).second)
            {
                return;
            }
        }
        HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '"
                                << _engine.name << "' metric='" << metric << "' arch='" << *matched
                                << "' engine-prediction " << refusal->second
                                << "; the engine is ranked without an estimate. Set "
                                << SELECTOR_DUMP_DIR_ENV
                                << " to write this build's selector and compare it with the "
                                   "training build's.");
    }

    EngineDescriptor _engine;
    std::unique_ptr<KernelIngestorStateManager<THandle>> _stateManager;
    int64_t _id;
    GenericPlanBuilder<THandle, TSettings, TContext> _planBuilder;
    uhd::EngineModelBinding _binding;
    std::string _selectorRevision;
    nlohmann::json _provenance;
    /// (metric, arch) -> why its model was refused at construction.
    std::map<std::pair<std::string, std::string>, std::string> _refusals;
};

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
