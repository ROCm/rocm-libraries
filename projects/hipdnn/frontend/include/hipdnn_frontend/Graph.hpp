// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file Graph.hpp
 * @brief Main Graph class for building and executing deep learning operations
 *
 * This header defines the Graph class — hipDNN's top-level API for describing,
 * compiling, and running DNN operations on AMD GPUs. It is included
 * automatically via `#include <hipdnn_frontend.hpp>`.
 *
 * @section graph_overview Overview
 *
 * The Graph class provides a fluent API for:
 * - Creating tensor descriptors (shape + dtype, no data yet)
 * - Adding operations (convolution forward/dgrad/wgrad, batchnorm
 *   forward/backward/inference, layernorm, rmsnorm, pointwise, matmul,
 *   scaled dot-product attention, block-scale quantize/dequantize)
 * - Building (compiling) an execution plan for the GPU
 * - Executing the plan with real device pointers
 *
 * @section graph_workflow Typical Workflow
 *
 * @code{.cpp}
 * using namespace hipdnn_frontend;
 * using namespace hipdnn_frontend::graph;
 *
 * // 1. Create and configure the graph
 * Graph graph;
 * graph.set_io_data_type(DataType::HALF)
 *      .set_compute_data_type(DataType::FLOAT)
 *      .set_name("my_conv_graph");
 *
 * // 2. Create input tensors
 * auto x = Graph::tensor(TensorAttributes()
 *              .set_dim({N, C, H, W})
 *              .set_stride({C*H*W, H*W, W, 1})
 *              .set_uid(0));
 * auto w = Graph::tensor(TensorAttributes()
 *              .set_dim({K, C, R, S})
 *              .set_uid(1));
 *
 * // 3. Add operations
 * auto y = graph.conv_fprop(x, w, ConvFpropAttributes()
 *              .set_padding({1, 1})
 *              .set_stride({1, 1}));
 * y->set_output(true).set_uid(2);
 *
 * // 4. Build and execute
 * hipdnnHandle_t handle;
 * hipdnnCreate(&handle);
 * graph.build(handle);
 *
 * int64_t workspaceSize;
 * graph.get_workspace_size(workspaceSize);
 * void* workspace;
 * hipMalloc(&workspace, workspaceSize);
 *
 * std::unordered_map<int64_t, void*> variantPack = {
 *     {0, d_input}, {1, d_weights}, {2, d_output}
 * };
 * graph.execute(handle, variantPack, workspace);
 * @endcode
 */

#pragma once

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/RankingMetrics.hpp>
#include <hipdnn_frontend/Logging.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/BatchnormAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributesVarianceExt.hpp>
#include <hipdnn_frontend/attributes/BlockScaleDequantizeAttributes.hpp>
#include <hipdnn_frontend/attributes/BlockScaleQuantizeAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionDgradAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/CustomOpAttributes.hpp>
#include <hipdnn_frontend/attributes/GraphAttributes.hpp>
#include <hipdnn_frontend/attributes/LayernormAttributes.hpp>
#include <hipdnn_frontend/attributes/LayernormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/MatmulAttributes.hpp>
#include <hipdnn_frontend/attributes/MoeGroupedMatmulAttributes.hpp>
#include <hipdnn_frontend/attributes/MoeGroupedMatmulBwdAttributes.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_frontend/attributes/RMSNormAttributes.hpp>
#include <hipdnn_frontend/attributes/RMSNormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/ReductionAttributes.hpp>
#include <hipdnn_frontend/autotune/ColdConfirm.hpp>
#ifdef HIPDNN_ENABLE_SDPA
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/attributes/SdpaBackwardAttributes.hpp>
#endif
#include <hipdnn_frontend/detail/BackendWrapper.hpp>
#include <hipdnn_frontend/detail/ConvolutionFpropUnpacker.hpp>
#include <hipdnn_frontend/detail/CreateBackendDescriptor.hpp>
#include <hipdnn_frontend/detail/GraphDetail.hpp>
#include <hipdnn_frontend/detail/GraphExecution.hpp>
#include <hipdnn_frontend/detail/GraphMatchKey.hpp>
#include <hipdnn_frontend/detail/GraphOverrideValidation.hpp>
#include <hipdnn_frontend/detail/GraphPacker.hpp>
#include <hipdnn_frontend/detail/GraphTensorIds.hpp>
#include <hipdnn_frontend/detail/GraphUnpacker.hpp>
#include <hipdnn_frontend/detail/KnobPacker.hpp>
#include <hipdnn_frontend/detail/KnobUnpacker.hpp>
#include <hipdnn_frontend/detail/OperationUnpacker.hpp>
#include <hipdnn_frontend/detail/ScopedHipdnnBackendDescriptor.hpp>
#include <hipdnn_frontend/detail/VariantPackHelpers.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_frontend/node/BatchnormBackwardNode.hpp>
#include <hipdnn_frontend/node/BatchnormInferenceNode.hpp>
#include <hipdnn_frontend/node/BatchnormInferenceNodeVarianceExt.hpp>
#include <hipdnn_frontend/node/BatchnormNode.hpp>
#include <hipdnn_frontend/node/BlockScaleDequantizeNode.hpp>
#include <hipdnn_frontend/node/BlockScaleQuantizeNode.hpp>
#include <hipdnn_frontend/node/ConvolutionDgradNode.hpp>
#include <hipdnn_frontend/node/ConvolutionFpropNode.hpp>
#include <hipdnn_frontend/node/ConvolutionWgradNode.hpp>
#include <hipdnn_frontend/node/CustomOpNode.hpp>
#include <hipdnn_frontend/node/LayerNormNode.hpp>
#include <hipdnn_frontend/node/LayernormBackwardNode.hpp>
#include <hipdnn_frontend/node/MatmulNode.hpp>
#include <hipdnn_frontend/node/MoeGroupedMatmulBwdNode.hpp>
#include <hipdnn_frontend/node/MoeGroupedMatmulNode.hpp>
#include <hipdnn_frontend/node/Node.hpp>
#include <hipdnn_frontend/node/PointwiseNode.hpp>
#include <hipdnn_frontend/node/RMSNormBackwardNode.hpp>
#include <hipdnn_frontend/node/RMSNormNode.hpp>
#include <hipdnn_frontend/node/ReductionNode.hpp>
#include <hipdnn_frontend/node/ResampleBwdNode.hpp>
#include <hipdnn_frontend/node/ResampleFwdNode.hpp>
#ifdef HIPDNN_ENABLE_SDPA
#include <hipdnn_frontend/node/SdpaBwdNode.hpp>
#include <hipdnn_frontend/node/SdpaFwdNode.hpp>
#endif
#include <hipdnn_frontend/node/detail/TopologicalSortingUtils.hpp>

#include <hipdnn_data_sdk/utilities/TimingStatistics.hpp>

#include <hipdnn_frontend/autotune/AutotuneBenchmark.hpp>
#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>
#include <hipdnn_frontend/autotune/CartesianProduct.hpp>
#include <hipdnn_frontend/autotune/EngineSweepValidation.hpp>
#include <hipdnn_frontend/autotune/KnobConstants.hpp>
#include <hipdnn_frontend/autotune/PlanSpec.hpp>
#include <hipdnn_frontend/autotune/TimedRunLoop.hpp>

#ifndef HIPDNN_FRONTEND_SKIP_JSON_LIB
#include <hipdnn_frontend/autotune/AutotuneFileWriter.hpp>
#include <nlohmann/json.hpp>
#endif

namespace hipdnn_frontend::graph
{

#ifdef HIPDNN_ENABLE_SDPA
/// Runtime shape/stride override for one tensor in the map execute overload.
struct OverrideEntry
{
    /// Runtime shape values.
    std::vector<int64_t> shape;
    /// Runtime strides.
    std::vector<int64_t> stride;
};
#endif // HIPDNN_ENABLE_SDPA

/**
 * @class Graph
 * @brief The main class for building and executing hipDNN computational graphs
 *
 * You describe **what** operations to run (convolution, batchnorm,
 * pointwise, matmul, layernorm, rmsnorm) and the library figures out
 * **how** to execute them efficiently on AMD GPUs.
 *
 * **Typical workflow:**
 * | Step | What you do | hipDNN call |
 * |------|-------------|-------------|
 * | 1. Describe tensor shapes | Define dims, strides, dtype | `Graph::tensor(attrs)` |
 * | 2. Add operations | Wire inputs to outputs | `graph.conv_fprop(x, w, ...)` |
 * | 3. Compile for GPU | Select engine, build plan | `graph.build(handle)` |
 * | 4. Execute | Pass device pointers | `graph.execute(handle, ptrs, ws)` |
 *
 * The Graph uses a **fluent API** — setter methods return `*this` so
 * you can chain calls:
 * @code{.cpp}
 * graph.set_io_data_type(DataType::HALF)
 *      .set_compute_data_type(DataType::FLOAT)
 *      .set_name("my_graph");
 * @endcode
 *
 * Set the graph data types (set_io_data_type(), set_intermediate_data_type(),
 * set_compute_data_type()) before adding operations: each operation copies the
 * graph data types when it is added, so a type set afterwards does not reach
 * operations added before it, as in cuDNN.
 *
 * Tensors that no operation produces are graph inputs and must be non-virtual
 * (the default for Graph::tensor()). Operation outputs are virtual until marked
 * with set_output(true); mark every tensor you read back after execution.
 * validate() checks neither rule.
 *
 * @see hipdnn_frontend::graph::TensorAttributes, hipdnn_frontend::graph::ConvFpropAttributes,
 *      hipdnn_frontend::graph::BatchnormAttributes, hipdnn_frontend::graph::PointwiseAttributes
 */
class Graph : public INode
{
private:
    // Shared with copies only once finalized; see the copy constructor.
    std::shared_ptr<detail::ScopedHipdnnBackendDescriptor> _graphDesc;
    bool _graphDescFinalized = false;

protected:
    // A compiled execution plan containing both the engine config and execution
    // plan descriptors, along with metadata identifying which engine and knob
    // settings produced it. The single-plan lifecycle populates a vector of size 1
    // at index 0; autotuning populates multiple entries and sets the active index
    // to the winner.
    //
    // A copy of the graph shares the engine config, which is finalized when created, and
    // the execution plan once it is finalized. An unfinalized execution plan is finalized
    // in place, so a copy gets a new one.
    struct CompiledPlan
    {
        std::shared_ptr<detail::ScopedHipdnnBackendDescriptor> engineConfigDesc;
        std::shared_ptr<detail::ScopedHipdnnBackendDescriptor> executionPlanDesc;
        int64_t engineId = -1;
        std::vector<KnobSetting> knobSettings;
        int64_t workspaceSize = -1; ///< Cached workspace size; -1 = not yet queried
        bool barred = false; ///< A filter removed the plan; never set on the finalized active plan
        bool deserialized
            = false; ///< Installed by deserialization: no engine config, never filtered
        bool executionPlanFinalized = false; ///< executionPlanDesc is finalized
    };

    // All compiled plans. create_execution_plans() retains all engine configs
    // from the heuristic query (one entry per engine config);
    // create_execution_plan_ext() clears and emplaces one entry. Autotuning
    // populates multiple entries and selects a winner via _activePlanIndex.
    std::vector<CompiledPlan> _compiledPlans;

    // Index of the active plan in _compiledPlans. Must be < _compiledPlans.size()
    // whenever _compiledPlans is non-empty. Reset to 0 when the vector is cleared.
    size_t _activePlanIndex = 0;

    // Plan specs collected by add_engine_*() methods for autotuning.
    // Each PlanSpec captures (engineId, knobSettings, workspaceSize) and is deduplicated
    // by (engineId, knobSettings) via PlanSpec::operator==.
    std::vector<autotune::detail::PlanSpec> _planSpecs;

    // Engine filters. They persist until the caller changes them: no create or build call
    // resets them. evaluatePlanFilters() applies them to a plan.
    int64_t _maxWorkspaceAllowed = -1; // Engine-config workspace limit; -1 = no limit.
    // Set by deselect_workspace_greater_than().
    // Last-write-wins semantics.
    std::unordered_set<int64_t> _barredEngineIds; // Engine ID exclusion set.
    // Set by deselect_engines().
    // Each call replaces it; an empty call clears it.

    // Note filters, one list per family and direction. An engine passes when it reports
    // every selected note and none of the deselected ones, in each family.
    // Set by select_*_notes() / deselect_*_notes(). Accumulate across calls.
    std::vector<NumericalNote> _selectedNumericalNotes;
    std::vector<NumericalNote> _deselectedNumericalNotes;
    std::vector<BehaviorNote> _selectedBehaviorNotes;
    std::vector<BehaviorNote> _deselectedBehaviorNotes;

    // Which note filter an engine fails, if any.
    enum class NoteVerdict
    {
        PASS,
        FAIL_NUMERICAL,
        FAIL_BEHAVIOR
    };

    // Note verdict per engine ID, so each engine's notes are read once per filter state.
    // Cleared by every note-filter call, by create_execution_plans() and
    // create_execution_plan_ext(), and whenever the operation graph is rebuilt. A failed
    // read is not cached.
    std::unordered_map<int64_t, NoteVerdict> _noteVerdicts;

    // The outcome of evaluatePlanFilters() for one plan.
    struct PlanFilterVerdict
    {
        // Why the plan is held out; empty when it passes every filter.
        std::string skipReason;
        // True when a filter removed the plan, so it is marked barred. False with a reason
        // when the plan has no usable descriptors.
        bool filtered = false;
    };

    void resetActivePlanState()
    {
        _activePlanIndex = 0;
        _executionPlanFinalized = false;
        _selectedEngineId.reset();
    }

    void resetCompiledPlanState()
    {
        _compiledPlans.clear();
        resetActivePlanState();
    }

    void setActivePlanState(size_t activePlanIndex, detail::ActivePlanFinalization finalization)
    {
        _activePlanIndex = activePlanIndex;

        if(_compiledPlans.empty() || _activePlanIndex >= _compiledPlans.size())
        {
            resetActivePlanState();
            return;
        }

        _executionPlanFinalized = (finalization == detail::ActivePlanFinalization::FINALIZED);
        if(_executionPlanFinalized)
        {
            _compiledPlans[_activePlanIndex].executionPlanFinalized = true;
        }
        _selectedEngineId = _compiledPlans[_activePlanIndex].engineId;
    }

    void replaceCompiledPlans(std::vector<CompiledPlan>&& plans,
                              size_t activePlanIndex,
                              detail::ActivePlanFinalization finalization)
    {
        _compiledPlans = std::move(plans);
        setActivePlanState(activePlanIndex, finalization);
    }

    void replaceWithSingleCompiledPlan(CompiledPlan plan,
                                       detail::ActivePlanFinalization finalization)
    {
        std::vector<CompiledPlan> plans;
        plans.reserve(1);
        plans.push_back(std::move(plan));
        replaceCompiledPlans(std::move(plans), 0, finalization);
    }

    // Wrap a deserialized execution-plan descriptor as the single active compiled
    // plan, recovering its engine id and installing it finalized.
    void installDeserializedExecutionPlan(hipdnnBackendDescriptor_t executionPlan)
    {
        CompiledPlan plan;
        plan.deserialized = true;
        plan.executionPlanDesc
            = std::make_shared<detail::ScopedHipdnnBackendDescriptor>(executionPlan);
        plan.executionPlanFinalized = true;

        // A deserialized compiled plan is finalized by construction. Saving it again returns the
        // plan bytes the backend kept at load; the plan is not serialized again.
        auto engineId = detail::getNullableAttrScalar<int64_t>(
            plan.executionPlanDesc->get(),
            HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_GLOBAL_INDEX_EXT,
            HIPDNN_TYPE_INT64,
            "execution plan engine global index");
        if(engineId.has_value())
        {
            plan.engineId = *engineId;
        }

        replaceWithSingleCompiledPlan(std::move(plan), detail::ActivePlanFinalization::FINALIZED);
    }

    // Get the active plan's engine config descriptor, or nullptr if no active plan exists
    // or the active plan is barred.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    detail::ScopedHipdnnBackendDescriptor* activeEngineConfigPtr()
    {
        if(_compiledPlans.empty() || _activePlanIndex >= _compiledPlans.size())
        {
            return nullptr;
        }
        if(_compiledPlans[_activePlanIndex].barred)
        {
            return nullptr;
        }
        return _compiledPlans[_activePlanIndex].engineConfigDesc.get();
    }

    // Get the active plan's execution plan descriptor, or nullptr if no active plan exists
    // or the active plan is barred.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    detail::ScopedHipdnnBackendDescriptor* activeExecutionPlanPtr()
    {
        if(_compiledPlans.empty() || _activePlanIndex >= _compiledPlans.size())
        {
            return nullptr;
        }
        if(_compiledPlans[_activePlanIndex].barred)
        {
            return nullptr;
        }
        return _compiledPlans[_activePlanIndex].executionPlanDesc.get();
    }

    // Get the active plan's execution plan descriptor, or nullptr if no active plan exists
    // or the active plan is barred.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    const detail::ScopedHipdnnBackendDescriptor* activeExecutionPlanPtr() const
    {
        if(_compiledPlans.empty() || _activePlanIndex >= _compiledPlans.size())
        {
            return nullptr;
        }
        if(_compiledPlans[_activePlanIndex].barred)
        {
            return nullptr;
        }
        return _compiledPlans[_activePlanIndex].executionPlanDesc.get();
    }

    // Compile a single plan from an engine ID and knob settings.
    // This is the core compilation logic extracted for reuse by both
    // create_execution_plan_ext() (single-plan path) and autotune()
    // (multi-plan path). Does not modify _compiledPlans or _activePlanIndex.
    // The compiled plan is written to plan (moved on success). Returns
    // ErrorCode::OK on success.
    Error compilePlanFromSpec(int64_t engineId,
                              const std::vector<KnobSetting>& knobSettings,
                              CompiledPlan& plan)
    {
        // Create engine descriptor and engine config descriptor
        detail::ScopedHipdnnBackendDescriptor engineDesc;
        HIPDNN_CHECK_ERROR(hipdnn_frontend::detail::createEngineDescriptorForGraph(
            engineDesc, _graphDesc->get(), engineId));

        auto engineConfigDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_ENGINECFG_DESCRIPTOR);

        HIPDNN_RETURN_ON_BACKEND_FAILURE(detail::hipdnnBackend()->backendSetAttribute(
                                             engineConfigDesc->get(),
                                             HIPDNN_ATTR_ENGINECFG_ENGINE,
                                             HIPDNN_TYPE_BACKEND_DESCRIPTOR,
                                             1,
                                             static_cast<const void*>(&engineDesc.get())),
                                         "Failed to set engine on the engine config descriptor.");
        HIPDNN_CHECK_ERROR(applyRankingMetric(engineConfigDesc->get()));

        // Validate and apply knob settings
        std::unordered_map<KnobType_t, Knob> existingKnobs;
        HIPDNN_CHECK_ERROR(knobLookupFromEngineDescriptor(engineDesc.get(), existingKnobs));

        std::vector<KnobSetting> validatedSettings;
        HIPDNN_CHECK_ERROR(
            validateAndFilterKnobSettings(knobSettings, existingKnobs, validatedSettings));

        if(!validatedSettings.empty())
        {
            HIPDNN_CHECK_ERROR(detail::applyKnobSettingsViaDescriptors(engineConfigDesc->get(),
                                                                       validatedSettings));
        }

        // Finalize engine config
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(engineConfigDesc->get()),
            "Failed to finalize engine config descriptor");

        // Create execution plan descriptor
        auto executionPlanDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);

        if(!executionPlanDesc->valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Failed to create backend execution descriptor."};
        }

        plan.engineConfigDesc = std::move(engineConfigDesc);
        plan.executionPlanDesc = std::move(executionPlanDesc);
        plan.engineId = engineId;
        plan.knobSettings = validatedSettings;

        return {ErrorCode::OK, ""};
    }

    // Workspace of an engine's priming plan: exhaustive autotune compiles it with the
    // benchmarking knob on.
    int64_t queryBenchmarkingWorkspaceSize(int64_t engineId) const
    {
        return detail::queryEngineWorkspaceSize(
            _graphDesc->get(),
            engineId,
            {KnobSetting(autotune::detail::BENCHMARKING_KNOB_NAME, int64_t{1})});
    }

    // Pre-compile workspace estimate for an engine. For an engine that exposes the
    // benchmarking knob it is the larger of the default and the priming configuration.
    int64_t estimateEngineWorkspaceSize(int64_t engineId, bool supportsExhaustive) const
    {
        const auto workspaceSize = detail::queryEngineWorkspaceSize(_graphDesc->get(), engineId);
        return supportsExhaustive
                   ? std::max(workspaceSize, queryBenchmarkingWorkspaceSize(engineId))
                   : workspaceSize;
    }

    // Run the mechanical execution-plan finalize sequence on a compiled plan:
    // set the engine config attribute, finalize the execution plan descriptor,
    // then query and cache its workspace size. On failure the workspace size is
    // not updated; on success plan.workspaceSize holds the queried value. The
    // plan's engine config and execution plan descriptors must already be valid.
    // Returns {ErrorCode::OK, ""} on success, or a populated backend Error
    // identifying the step that failed.
    static Error finalizePlanDescriptor(CompiledPlan& plan)
    {
        const auto setStatus = detail::hipdnnBackend()->backendSetAttribute(
            plan.executionPlanDesc->get(),
            HIPDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
            HIPDNN_TYPE_BACKEND_DESCRIPTOR,
            1,
            static_cast<const void*>(&plan.engineConfigDesc->get()));
        if(setStatus != HIPDNN_STATUS_SUCCESS)
        {
            std::array<char, 1024> backendErrMsg{};
            detail::hipdnnBackend()->getLastErrorString(backendErrMsg.data(), backendErrMsg.size());
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    std::string("Failed to set the engine config on execution plan.")
                        + " Backend error: " + backendErrMsg.data()};
        }

        const auto finStatus
            = detail::hipdnnBackend()->backendFinalize(plan.executionPlanDesc->get());
        if(finStatus != HIPDNN_STATUS_SUCCESS)
        {
            std::array<char, 1024> backendErrMsg{};
            detail::hipdnnBackend()->getLastErrorString(backendErrMsg.data(), backendErrMsg.size());
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    std::string("Failed to finalize execution plan descriptor")
                        + " Backend error: " + backendErrMsg.data()};
        }
        plan.executionPlanFinalized = true;

        int64_t wsSize = 0;
        const auto wsStatus = detail::hipdnnBackend()->backendGetAttribute(
            plan.executionPlanDesc->get(),
            HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
            HIPDNN_TYPE_INT64,
            1,
            nullptr,
            &wsSize);
        if(wsStatus != HIPDNN_STATUS_SUCCESS)
        {
            std::array<char, 1024> backendErrMsg{};
            detail::hipdnnBackend()->getLastErrorString(backendErrMsg.data(), backendErrMsg.size());
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    std::string("Failed to query execution plan workspace size")
                        + " Backend error: " + backendErrMsg.data()};
        }
        plan.workspaceSize = wsSize;

        return {ErrorCode::OK, ""};
    }

    // ── Engine filters ───────────────────────────────────────────────────
    // evaluatePlanFilters() is the one place that decides whether a filter removes a plan.
    // check_support(), build_plans(), build_plan_at_index() and autotune() all call it, so
    // they agree. Skip reasons are one vocabulary for logs and failure messages.

    // The finalized active plan stays active and executable, so a filter never marks it.
    bool isFinalizedActivePlan(size_t index) const
    {
        return _executionPlanFinalized && index == _activePlanIndex;
    }

    bool noteFilterSet() const
    {
        return !_selectedNumericalNotes.empty() || !_deselectedNumericalNotes.empty()
               || !_selectedBehaviorNotes.empty() || !_deselectedBehaviorNotes.empty();
    }

    // A filter is set when the caller configured one, or an earlier evaluation barred a plan.
    bool filterSet() const
    {
        return !_barredEngineIds.empty() || noteFilterSet() || _maxWorkspaceAllowed >= 0
               || std::any_of(_compiledPlans.begin(),
                              _compiledPlans.end(),
                              [](const CompiledPlan& plan) { return plan.barred; });
    }

    template <typename Note>
    Graph& appendNoteFilter(std::vector<Note>& filter,
                            const std::vector<Note>& notes,
                            const char* method)
    {
        if(notes.empty())
        {
            return *this;
        }
        filter.insert(filter.end(), notes.begin(), notes.end());
        _noteVerdicts.clear();
        HIPDNN_FE_LOG_INFO(method << "(): stored note filter (" << filter.size() << " note(s))");
        return *this;
    }

    // Whether the engine reports every selected note and none of the deselected ones. Reads
    // the engine's notes only when the family has a filter.
    template <typename Note>
    Error engineReportsNotes(int64_t engineId,
                             const std::vector<Note>& selected,
                             const std::vector<Note>& deselected,
                             Error (Graph::*getNotes)(int64_t, std::vector<Note>&) const,
                             bool& passes) const
    {
        passes = true;
        if(selected.empty() && deselected.empty())
        {
            return {ErrorCode::OK, ""};
        }

        std::vector<Note> reported;
        HIPDNN_CHECK_ERROR((this->*getNotes)(engineId, reported));

        const auto reports = [&reported](Note note) {
            return std::find(reported.begin(), reported.end(), note) != reported.end();
        };
        passes = std::all_of(selected.begin(), selected.end(), reports)
                 && std::none_of(deselected.begin(), deselected.end(), reports);
        return {ErrorCode::OK, ""};
    }

    // The note verdict for an engine, read once per filter state. A failed read returns the
    // getter's error and caches nothing.
    Error noteVerdictForEngine(int64_t engineId, NoteVerdict& verdict)
    {
        if(const auto cached = _noteVerdicts.find(engineId); cached != _noteVerdicts.end())
        {
            verdict = cached->second;
            return {ErrorCode::OK, ""};
        }

        bool passes = true;
        HIPDNN_CHECK_ERROR(engineReportsNotes(engineId,
                                              _selectedNumericalNotes,
                                              _deselectedNumericalNotes,
                                              &Graph::get_numerical_notes_for_engine,
                                              passes));
        verdict = passes ? NoteVerdict::PASS : NoteVerdict::FAIL_NUMERICAL;

        if(passes)
        {
            HIPDNN_CHECK_ERROR(engineReportsNotes(engineId,
                                                  _selectedBehaviorNotes,
                                                  _deselectedBehaviorNotes,
                                                  &Graph::get_behavior_notes_for_engine,
                                                  passes));
            verdict = passes ? NoteVerdict::PASS : NoteVerdict::FAIL_BEHAVIOR;
        }

        _noteVerdicts.emplace(engineId, verdict);
        return {ErrorCode::OK, ""};
    }

    // The plan's engine-config workspace: an upper bound on the workspace of any plan
    // finalized from the config (the plugin contract, IEngine::getMaxWorkspaceSize).
    static Error readEngineConfigWorkspace(const CompiledPlan& plan, int64_t& workspace)
    {
        workspace = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetAttribute(plan.engineConfigDesc->get(),
                                                         HIPDNN_ATTR_ENGINECFG_WORKSPACE_SIZE,
                                                         HIPDNN_TYPE_INT64,
                                                         1,
                                                         nullptr,
                                                         &workspace),
            "Failed to query the engine config workspace size.");
        return {ErrorCode::OK, ""};
    }

    // Warn when a built plan's workspace exceeds the workspace its engine config reported,
    // which breaks the plugin contract (IEngine::getMaxWorkspaceSize). Runs only when WARN
    // logging is enabled, because reading a heuristic config's workspace queries the plugin.
    // Never fails: a deserialized plan has no engine config, and a failed read skips the
    // comparison. Callers log the rejection instead for a plan over the limit.
    static void warnIfWorkspaceExceedsEngineConfig(const CompiledPlan& plan)
    {
        if(!hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_WARN) || plan.deserialized
           || !plan.engineConfigDesc || !plan.engineConfigDesc->valid())
        {
            return;
        }

        int64_t configWorkspace = 0;
        if(readEngineConfigWorkspace(plan, configWorkspace).is_bad()
           || plan.workspaceSize <= configWorkspace)
        {
            return;
        }

        HIPDNN_FE_LOG_WARN("Engine "
                           << engineNameFor(nullptr, plan.engineId) << " (id " << plan.engineId
                           << ") built a plan with workspace " << plan.workspaceSize
                           << ", larger than its engine config workspace " << configWorkspace);
    }

    // Skip reason for a finalized plan whose workspace exceeds the limit although its engine
    // config reported less.
    std::string finalizedWorkspaceReason(const CompiledPlan& plan) const
    {
        int64_t configWorkspace = 0;
        const bool configKnown = readEngineConfigWorkspace(plan, configWorkspace).is_good();
        return "finalized workspace " + std::to_string(plan.workspaceSize) + " exceeds limit "
               + std::to_string(_maxWorkspaceAllowed) + " (engine config reported "
               + (configKnown ? std::to_string(configWorkspace) : std::string("unknown")) + ")";
    }

    // Decide whether a filter removes the plan. Filters are checked in the order
    // deselect_engines(), note filters, engine-config workspace, then the mark an earlier
    // evaluation left. Notes are read only when a note filter is set, and the engine-config
    // workspace only when a limit is set; a failed workspace read filters the plan, a failed
    // note read returns its error. A deserialized plan is never filtered.
    Error evaluatePlanFilters(const CompiledPlan& plan, PlanFilterVerdict& verdict)
    {
        verdict = PlanFilterVerdict{};
        if(plan.deserialized)
        {
            return {ErrorCode::OK, ""};
        }

        if(!plan.engineConfigDesc || !plan.engineConfigDesc->valid() || !plan.executionPlanDesc
           || !plan.executionPlanDesc->valid())
        {
            verdict.skipReason = "missing or invalid descriptor";
            return {ErrorCode::OK, ""};
        }

        const auto filtered = [&verdict](std::string reason) {
            verdict.skipReason = std::move(reason);
            verdict.filtered = true;
            return Error{ErrorCode::OK, ""};
        };

        if(_barredEngineIds.count(plan.engineId) > 0)
        {
            return filtered("deselect_engines");
        }

        if(noteFilterSet())
        {
            NoteVerdict noteVerdict = NoteVerdict::PASS;
            HIPDNN_CHECK_ERROR(noteVerdictForEngine(plan.engineId, noteVerdict));
            if(noteVerdict == NoteVerdict::FAIL_NUMERICAL)
            {
                return filtered("numerical note filter");
            }
            if(noteVerdict == NoteVerdict::FAIL_BEHAVIOR)
            {
                return filtered("behavior note filter");
            }
        }

        if(_maxWorkspaceAllowed >= 0)
        {
            int64_t configWorkspace = 0;
            const Error readError = readEngineConfigWorkspace(plan, configWorkspace);
            if(readError.is_bad())
            {
                return filtered("workspace unknown: " + readError.get_message());
            }
            if(configWorkspace > _maxWorkspaceAllowed)
            {
                return filtered("workspace " + std::to_string(configWorkspace) + " exceeds limit "
                                + std::to_string(_maxWorkspaceAllowed));
            }
        }

        if(plan.barred)
        {
            return filtered("barred by an earlier evaluation");
        }

        return {ErrorCode::OK, ""};
    }

    // Finalize the plan, then compare its finalized workspace with the limit. The engine
    // config bounds the finalized workspace by contract, so the comparison is a safety net;
    // a plan over the limit is marked barred, a warning names both sizes, and `rejection`
    // holds the skip reason. Returns the finalize error. Only for a plan finalized by this
    // call: the finalized active plan is never marked.
    Error finalizePlanWithinLimit(size_t index, std::string& rejection)
    {
        rejection.clear();
        auto& plan = _compiledPlans[index];
        HIPDNN_CHECK_ERROR(finalizePlanDescriptor(plan));

        if(_maxWorkspaceAllowed >= 0 && plan.workspaceSize > _maxWorkspaceAllowed)
        {
            plan.barred = true;
            rejection = finalizedWorkspaceReason(plan);
            HIPDNN_FE_LOG_WARN("Plan index " << index << " (engine " << plan.engineId
                                             << ") rejected: " << rejection);
        }
        else
        {
            warnIfWorkspaceExceedsEngineConfig(plan);
        }
        return {ErrorCode::OK, ""};
    }

    static void logPlanSkipped(size_t index, const CompiledPlan& plan, const std::string& reason)
    {
        HIPDNN_FE_LOG_INFO("plan index " << index << " (engine " << plan.engineId
                                         << ") skipped: " << reason);
    }

    // Append "engine <id>: <what>" to a failure message, joined by "; ".
    static void appendFailure(std::string& failures, int64_t engineId, const std::string& what)
    {
        if(!failures.empty())
        {
            failures += "; ";
        }
        failures += "engine " + std::to_string(engineId) + ": " + what;
    }

    /// The execution plan is finalized only after build_plans()/build(); a plan
    /// descriptor that has merely been created is valid but not yet finalized and
    /// carries no execution context. serialize() gates the combined graph+plan
    /// container on this so an unfinalized plan is never embedded.
    bool _executionPlanFinalized = false;

    /// Engine id backing the current execution plan: captured at plan build, or
    /// recovered from the plan on deserialize. Queried at serialize time for
    /// execution-plan-serialization support. Reset when the plan is dropped.
    std::optional<int64_t> _selectedEngineId;

private:
    std::optional<int64_t> _preferredEngineId;

    bool _isOverrideShapeEnabled = false;

    // Create and finalize an engine descriptor for engineId on the built
    // operation graph. Returns ErrorCode::INVALID_VALUE if the graph has not
    // been built.
    Error
        createEngineDescriptorForKnobQuery(int64_t engineId,
                                           detail::ScopedHipdnnBackendDescriptor& engineDesc) const
    {
        if(!hasValidGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot get knobs "
                    "for engine."};
        }

        return hipdnn_frontend::detail::createEngineDescriptorForGraph(
            engineDesc, _graphDesc->get(), engineId);
    }

    // Insert the knobs exposed by a finalized engine descriptor into knobs,
    // keyed by knob type. Entries already present for a knob type are kept.
    static Error knobLookupFromEngineDescriptor(hipdnnBackendDescriptor_t engineDesc,
                                                std::unordered_map<KnobType_t, Knob>& knobs)
    {
        std::vector<Knob> knobVector;
        HIPDNN_CHECK_ERROR(detail::unpackKnobsFromDescriptors(engineDesc, knobVector));

        // NOLINTNEXTLINE(misc-const-correctness) knob is moved from; const would copy
        for(auto& knob : knobVector)
        {
            knobs.try_emplace(knob.knobId(), std::move(knob));
        }

        return {ErrorCode::OK, ""};
    }

    /// Metric requested through set_ranking_metric(); empty when none was, which leaves
    /// HIPDNN_HEUR_RANKING_METRIC and the backend default to decide.
    std::string _rankingMetric;

    // Explicit-engine configs must carry the metric too; heuristic results already do.
    Error applyRankingMetric(hipdnnBackendDescriptor_t engineConfigDesc) const
    {
        if(_rankingMetric.empty())
        {
            return {};
        }
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendSetAttribute(
                engineConfigDesc,
                HIPDNN_ATTR_ENGINECFG_RANKING_METRIC_EXT,
                HIPDNN_TYPE_CHAR,
                static_cast<int64_t>(_rankingMetric.size()),
                _rankingMetric.c_str()),
            "Failed to set ranking metric on the engine config descriptor.");
        return {};
    }

    // Get the active plan's engine config descriptor. Throws if no active plan exists.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    detail::ScopedHipdnnBackendDescriptor& activeEngineConfig()
    {
        auto* ptr = activeEngineConfigPtr();
        if(ptr == nullptr)
        {
            throw Error(ErrorCode::INVALID_VALUE, "No active engine config");
        }
        return *ptr;
    }

    // Get the active plan's execution plan descriptor. Throws if no active plan exists.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    detail::ScopedHipdnnBackendDescriptor& activeExecutionPlan()
    {
        auto* ptr = activeExecutionPlanPtr();
        if(ptr == nullptr)
        {
            throw Error(ErrorCode::INVALID_VALUE, "No active execution plan");
        }
        return *ptr;
    }

    // Get the active plan's execution plan descriptor (const). Throws if no active plan exists.
    // Returns a borrowed pointer; invalidated by any operation that resets _compiledPlans
    // or rebuilds the plan's descriptors. Dereference synchronously; do not retain.
    const detail::ScopedHipdnnBackendDescriptor& activeExecutionPlan() const
    {
        const auto* ptr = activeExecutionPlanPtr();
        if(ptr == nullptr)
        {
            throw Error(ErrorCode::INVALID_VALUE, "No active execution plan");
        }
        return *ptr;
    }

    // Add a plan spec to _planSpecs if no duplicate exists (linear scan dedup).
    void addPlanSpecIfUnique(const autotune::detail::PlanSpec& spec)
    {
        const auto it = std::find(_planSpecs.begin(), _planSpecs.end(), spec);
        if(it == _planSpecs.end())
        {
            _planSpecs.push_back(spec);
        }
        else
        {
            HIPDNN_FE_LOG_INFO("Duplicate plan spec for engine " << spec.engineId << " with "
                                                                 << spec.knobSettings.size()
                                                                 << " knob(s), skipping");
        }
    }

    /// Apply validated knob settings to the engine config descriptor via
    /// the descriptor-based C API path.
    Error applyKnobSettingsToEngineConfig(const std::vector<KnobSetting>& validatedSettings)
    {
        if(validatedSettings.empty())
        {
            return {ErrorCode::OK, ""};
        }

        return detail::applyKnobSettingsViaDescriptors(activeEngineConfig().get(),
                                                       validatedSettings);
    }

    /// Assemble the serialized binary representation of the graph.
    ///
    /// A serializable built plan is emitted alongside the graph in one container
    /// blob; otherwise the bare graph blob is emitted, byte-identical to a graph
    /// that never had a plan built.
    Error assembleSerializedBlob(std::vector<uint8_t>& data) const
    {
        if(!hasValidGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no backend descriptor. "
                    "Call build_operation_graph() first, or use the non-const "
                    "serialize() overload for auto-lowering."};
        }

        // serialize() embeds only the single selected/active plan that landed.
        // Autotuning may compile many plans, but exactly one is active.
        const detail::ScopedHipdnnBackendDescriptor* activePlanDesc = activeExecutionPlanPtr();
        const bool planFinalized
            = activePlanDesc != nullptr && activePlanDesc->valid() && _executionPlanFinalized;
        const bool planSerializable = planFinalized && _selectedEngineId.has_value()
                                      && engineSupportsPlanSerialization(*_selectedEngineId);
        if(planSerializable)
        {
            size_t blobByteSize = 0;
            HIPDNN_RETURN_ON_BACKEND_FAILURE(
                detail::hipdnnBackend()->backendGetSerializedBinaryGraphAndPlanExt(
                    _graphDesc->get(), activePlanDesc->get(), 0, &blobByteSize, nullptr),
                "Failed to query serialized graph and plan size");

            if(blobByteSize == 0)
            {
                return {ErrorCode::HIPDNN_BACKEND_ERROR,
                        "Backend returned zero-length binary graph and plan"};
            }

            data.resize(blobByteSize);
            HIPDNN_RETURN_ON_BACKEND_FAILURE(
                detail::hipdnnBackend()->backendGetSerializedBinaryGraphAndPlanExt(
                    _graphDesc->get(),
                    activePlanDesc->get(),
                    blobByteSize,
                    &blobByteSize,
                    data.data()),
                "Failed to serialize graph and plan");

            return {};
        }

        if(planFinalized)
        {
            // Plan exists but its engine cannot serialize it; fall through to the
            // byte-identical legacy bare-graph blob so legacy consumers keep working.
            HIPDNN_FE_LOG_WARN(
                "Execution plan was not captured during serialization: the engine "
                "does not support execution plan serialization; serializing the graph only.");
        }
        else if(activePlanDesc != nullptr && activePlanDesc->valid())
        {
            // Plan descriptor was created but never finalized, so it carries no
            // execution context to embed; serialize the graph only.
            HIPDNN_FE_LOG_INFO("Execution plan has not been finalized; call build_plans() (or "
                               "build()) before serialize() to embed it. Serializing the graph "
                               "only.");
        }

        size_t graphByteSize = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedBinaryGraphExt(
                _graphDesc->get(), 0, &graphByteSize, nullptr),
            "Failed to query serialized graph size");

        if(graphByteSize == 0)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Backend returned zero-length binary graph"};
        }

        data.resize(graphByteSize);
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedBinaryGraphExt(
                _graphDesc->get(), graphByteSize, &graphByteSize, data.data()),
            "Failed to serialize graph");

        return {};
    }

    Error validateAndFilterKnobSettings(const std::vector<KnobSetting>& settings,
                                        const std::unordered_map<KnobType_t, Knob>& existingKnobs,
                                        std::vector<KnobSetting>& validatedSettings)
    {
        validatedSettings.clear();
        validatedSettings.reserve(settings.size());

        for(const auto& setting : settings)
        {
            const auto knobIt = existingKnobs.find(setting.knobId());
            if(knobIt == existingKnobs.end())
            {
                HIPDNN_FE_LOG_WARN("Ignoring knob " << setting.knobId()
                                                    << " when creating execution plan for graph "
                                                    << graph_attributes.get_name()
                                                    << ".  Engine doesn't support chosen knob.");
                continue;
            }

            const auto& knob = knobIt->second;

            if(knob.isDeprecated())
            {
                HIPDNN_FE_LOG_WARN("Knob " << knob.knobId() << " has been marked as deprecated.");
            }

            HIPDNN_CHECK_ERROR(knob.validate(setting));

            validatedSettings.emplace_back(setting);
        }

        return {ErrorCode::OK, ""};
    }

    // Validate knob settings strictly: return an error for the first unknown
    // or out-of-range knob. Used by add_engine_*() for early validation.
    Error validateKnobSettingsStrict(const std::vector<KnobSetting>& settings,
                                     int64_t engineId) const
    {
        if(settings.empty())
        {
            return {ErrorCode::OK, ""};
        }

        std::unordered_map<KnobType_t, Knob> knobLookup;
        HIPDNN_CHECK_ERROR(get_knob_lookup_for_engine(engineId, knobLookup));

        for(const auto& setting : settings)
        {
            // Skip the benchmarking knob - it is managed by autotune()
            if(setting.knobId() == autotune::detail::BENCHMARKING_KNOB_NAME)
            {
                continue;
            }

            const auto knobIt = knobLookup.find(setting.knobId());
            if(knobIt == knobLookup.end())
            {
                return {ErrorCode::INVALID_VALUE,
                        "Knob '" + setting.knobId() + "' is not available for engine "
                            + std::to_string(engineId)};
            }

            const auto valErr = knobIt->second.validate(setting);
            if(valErr.is_bad())
            {
                return {ErrorCode::INVALID_VALUE,
                        "Knob '" + setting.knobId() + "' has invalid value for engine "
                            + std::to_string(engineId) + ": " + valErr.get_message()};
            }
        }

        return {ErrorCode::OK, ""};
    }

    // Shared preconditions for the add_engine_*() family: the plan-spec path is
    // mutually exclusive with the compiled-plan path, and the operation graph
    // must already be built. callerName is the method name (e.g. "add_engine()")
    // used to build the mutual-exclusion message.
    Error checkAddEnginePreConditions(const char* callerName) const
    {
        if(!_compiledPlans.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    std::string("Cannot call ") + callerName
                        + " after create_execution_plans()/build(). "
                          "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built. Call build_operation_graph() first."};
        }

        return {ErrorCode::OK, ""};
    }

    /// Set the graph descriptor and its finalization state atomically
    void setGraphDesc(std::shared_ptr<detail::ScopedHipdnnBackendDescriptor> desc, bool finalized)
    {
        _noteVerdicts.clear();
        _graphDesc = std::move(desc);
        _graphDescFinalized = finalized;
    }

    /// Clear the graph descriptor and finalization state
    void resetGraphDesc()
    {
        _noteVerdicts.clear();
        _graphDesc.reset();
        _graphDescFinalized = false;
    }

    /// Finalize an existing unfinalized descriptor by adding a handle and finalizing
    Error finalizeGraphDescWithHandle(hipdnnHandle_t handle)
    {
        auto status
            = detail::hipdnnBackend()->backendSetAttribute(_graphDesc->get(),
                                                           HIPDNN_ATTR_OPERATIONGRAPH_HANDLE,
                                                           HIPDNN_TYPE_HANDLE,
                                                           1,
                                                           static_cast<const void*>(&handle));
        HIPDNN_RETURN_ON_BACKEND_FAILURE(status, "Failed to set handle on graph descriptor");

        status = detail::hipdnnBackend()->backendFinalize(_graphDesc->get());
        HIPDNN_RETURN_ON_BACKEND_FAILURE(status, "Failed to finalize graph descriptor");

        _graphDescFinalized = true;
        return {};
    }

    Error ensureLowered()
    {
        if(!hasValidGraphDesc())
        {
            HIPDNN_FE_LOG_INFO("Graph not lowered — auto-lowering for serialization");
            HIPDNN_CHECK_ERROR(lower_to_backend());
        }
        return {};
    }

    /// Check if we have a valid graph descriptor (may or may not be finalized)
    bool hasValidGraphDesc() const
    {
        return _graphDesc && _graphDesc->valid();
    }

    /// Check if we have a usable (valid + finalized) graph descriptor
    bool hasReadyGraphDesc() const
    {
        return hasValidGraphDesc() && _graphDescFinalized;
    }

    /// Resolve an engine ID to the display name to report for it.
    ///
    /// The name comes from the plugin manager, which records it once when the
    /// engine is admitted, so this reads a cached index rather than building a
    /// descriptor. The manager is shared by every handle, which is why the
    /// answer does not depend on which one is passed.
    ///
    /// A null handle, an ID no loaded engine carries, or a backend too old to
    /// export the entry point all fall back to the static registry, and to the
    /// hexadecimal ID for an engine the registry does not carry either. A name
    /// is never worth failing a build over.
    static std::string engineNameFor(hipdnnHandle_t handle, int64_t engineId)
    {
        if(handle != nullptr)
        {
            size_t engineNameLen = 0;
            if(detail::hipdnnBackend()->getEngineNameByIdExt(
                   handle, engineId, nullptr, &engineNameLen)
                   == HIPDNN_STATUS_SUCCESS
               && engineNameLen > 0)
            {
                std::vector<char> engineName(engineNameLen);
                if(detail::hipdnnBackend()->getEngineNameByIdExt(
                       handle, engineId, engineName.data(), &engineNameLen)
                   == HIPDNN_STATUS_SUCCESS)
                {
                    return {engineName.data()};
                }
            }
        }

        return hipdnn_data_sdk::utilities::engineNameOrHex(engineId);
    }

    void assignUnsetTensorUids()
    {
        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);
        auto usedIds = detail::getUsedIds(allTensors);
        detail::populateHipdnnTensorIds(allTensors, usedIds);
    }

    // Lower the frontend graph into a backend descriptor without a handle.
    // The descriptor is serializable but cannot be used for engine selection
    // or execution. Clears any existing descriptor and compiled plans before re-lowering.
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error lower_to_backend()
    {
        HIPDNN_FE_LOG_INFO("Lowering graph to backend descriptor " << graph_attributes.get_name());
        return lowerGraphToDescriptors();
    }

    /// Shared lowering logic for lower_to_backend() and
    /// build_operation_graph_via_descriptors(). Assigns UIDs, validates,
    /// creates backend operation descriptors, and assembles the graph
    /// descriptor. When @p handle has a value the descriptor is finalized
    /// with a backend handle (ready for engine selection / execution);
    /// otherwise it is left unfinalized (serializable only).
    Error lowerGraphToDescriptors(std::optional<hipdnnHandle_t> handle = std::nullopt)
    {
        assignUnsetTensorUids();

        // Validate before resetting _graphDesc so the existing descriptor
        // is preserved if validation fails.
        HIPDNN_CHECK_ERROR(validate());

        if(_graphDesc)
        {
            HIPDNN_FE_LOG_INFO("Purging existing graph descriptor before re-lowering");
        }
        resetGraphDesc();
        resetCompiledPlanState();

        std::unordered_map<int64_t, detail::ScopedHipdnnBackendDescriptor> tensorDescs;
        std::vector<detail::ScopedHipdnnBackendDescriptor> operations;

        for(const auto& node : _sub_nodes)
        {
            HIPDNN_CHECK_ERROR(node->create_operation(tensorDescs, operations));
        }

        if(operations.empty())
        {
            return {ErrorCode::INVALID_VALUE, "No operations created for graph"};
        }

        // Data types are optional: NOT_SET values produce nullopt from
        // toHipdnnDataType() and are skipped by assembleGraphDescriptor().
        // This is intentional -- graphs can have unset graph-level data types
        // as long as individual tensors have their types set.

        std::unique_ptr<detail::ScopedHipdnnBackendDescriptor> desc;
        if(handle.has_value())
        {
            HIPDNN_CHECK_ERROR(detail::assembleGraphDescriptor(
                operations,
                handle.value(),
                toHipdnnDataType(graph_attributes.get_compute_data_type()),
                toHipdnnDataType(graph_attributes.get_intermediate_data_type()),
                toHipdnnDataType(graph_attributes.get_io_data_type()),
                _preferredEngineId,
                _isOverrideShapeEnabled,
                graph_attributes.get_name(),
                desc));
            setGraphDesc(std::move(desc), true);
        }
        else
        {
            HIPDNN_CHECK_ERROR(detail::assembleGraphDescriptor(
                operations,
                toHipdnnDataType(graph_attributes.get_compute_data_type()),
                toHipdnnDataType(graph_attributes.get_intermediate_data_type()),
                toHipdnnDataType(graph_attributes.get_io_data_type()),
                _preferredEngineId,
                _isOverrideShapeEnabled,
                graph_attributes.get_name(),
                desc));
            setGraphDesc(std::move(desc), false);
        }

        return {ErrorCode::OK, ""};
    }

    static std::shared_ptr<TensorAttributes> outputTensor(const std::string& name)
    {
        auto tensor = std::make_shared<TensorAttributes>();
        tensor->set_name(name).set_is_virtual(true);
        return tensor;
    }

    // Names an input tensor after its node when the tensor has no name yet. A null tensor is
    // skipped so that the node's pre_validate_node() reports it as a missing input.
    static void nameInputIfUnset(const std::shared_ptr<TensorAttributes>& tensor,
                                 const std::string& nodeName,
                                 std::string_view suffix)
    {
        if(tensor && tensor->get_name().empty())
        {
            tensor->set_name(std::string(nodeName).append(suffix));
        }
    }

    /// Whether the engine advertises the SUPPORTS_EXECUTION_PLAN_SERIALIZATION
    /// behavior note. A query error or a missing note returns false, so probing
    /// the capability never fails a plan build.
    bool engineSupportsPlanSerialization(int64_t engineId) const
    {
        std::vector<BehaviorNote> notes;
        const Error err = get_behavior_notes_for_engine(engineId, notes);
        if(err.is_bad())
        {
            return false;
        }

        return std::find(
                   notes.begin(), notes.end(), BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION)
               != notes.end();
    }

    Error initializeEngineConfig(const std::vector<HeuristicMode>& modes)
    {
        // The backend's SelectionHeuristic::Config built-in honors
        // HIPDNN_HEUR_CONFIG_PATH inside the policy loop, so the
        // heuristic-ranked list already reflects env/config-file overrides.
        // The explicit Graph.preferred_engine_id setter is honored here as a
        // post-hoc reorder: if the user pinned an engine and it appears in
        // the ranked list, prefer it over index 0; otherwise log and fall
        // back to the heuristic's choice.
        std::vector<std::unique_ptr<detail::ScopedHipdnnBackendDescriptor>> engineConfigs;
        std::vector<int64_t> engineIds;
        HIPDNN_CHECK_ERROR(hipdnn_frontend::detail::getEngineConfigsForModes(
            engineConfigs, engineIds, _graphDesc->get(), modes, _rankingMetric));

        size_t selectedIndex = 0;
        if(_preferredEngineId.has_value())
        {
            const int64_t preferredId = _preferredEngineId.value();
            const auto it = std::find(engineIds.begin(), engineIds.end(), preferredId);
            if(it != engineIds.end())
            {
                selectedIndex = static_cast<size_t>(std::distance(engineIds.begin(), it));
                HIPDNN_FE_LOG_INFO("Preferred engine id "
                                   << preferredId << " found, using it for execution plan.");
            }
            else
            {
                HIPDNN_FE_LOG_INFO("Preferred engine id "
                                   << preferredId
                                   << " not found, using top engine config instead.");
            }
        }

        const int64_t selectedEngineId = engineIds[selectedIndex];
        HIPDNN_FE_LOG_INFO("Selected engine id " << selectedEngineId << " for execution plan.");

        std::vector<CompiledPlan> plans;
        plans.reserve(engineConfigs.size());
        for(size_t i = 0; i < engineConfigs.size(); ++i)
        {
            CompiledPlan plan;
            plan.engineConfigDesc = std::move(engineConfigs[i]);
            plan.engineId = engineIds[i];
            plans.push_back(std::move(plan));
        }

        replaceCompiledPlans(
            std::move(plans), selectedIndex, detail::ActivePlanFinalization::UNFINALIZED);

        return {ErrorCode::OK, ""};
    }

    detail::GraphStructure buildAdjacencyList(
        const std::unordered_map<std::shared_ptr<TensorAttributes>, size_t>& tensorToOriginNode)
        const
    {
        const size_t nodeCount = _sub_nodes.size();
        detail::GraphStructure structure;
        structure.adjacencyList.resize(nodeCount);

        for(size_t inputNodeIndex = 0; inputNodeIndex < nodeCount; ++inputNodeIndex)
        {
            const auto inputs = _sub_nodes[inputNodeIndex]->getNodeInputTensorAttributes();
            for(const auto& input : inputs)
            {
                const auto it = tensorToOriginNode.find(input);
                if(it != tensorToOriginNode.end())
                {
                    const size_t outputNodeIndex = it->second;
                    structure.adjacencyList[outputNodeIndex].push_back(inputNodeIndex);
                }
            }
        }

        return structure;
    }

    std::unordered_map<std::shared_ptr<TensorAttributes>, size_t> buildTensorToOriginNodeMap() const
    {
        std::unordered_map<std::shared_ptr<TensorAttributes>, size_t> tensorToOriginNode;
        const size_t nodeCount = _sub_nodes.size();

        for(size_t i = 0; i < nodeCount; ++i)
        {
            const auto outputs = _sub_nodes[i]->getNodeOutputTensorAttributes();
            for(const auto& output : outputs)
            {
                tensorToOriginNode[output] = i;
            }
        }

        return tensorToOriginNode;
    }

    void reorderNodesTopologically(const std::vector<size_t>& topologicalOrder)
    {
        std::vector<std::shared_ptr<INode>> reorderedNodes;
        reorderedNodes.reserve(topologicalOrder.size());

        for(const auto idx : topologicalOrder)
        {
            reorderedNodes.push_back(_sub_nodes[idx]);
        }

        _sub_nodes = std::move(reorderedNodes);
    }

    std::pair<std::unordered_set<std::shared_ptr<TensorAttributes>>,
              std::unordered_set<std::shared_ptr<TensorAttributes>>>
        getGraphInputTensorAttributesAndRemainder() const
    {
        std::unordered_set<std::shared_ptr<TensorAttributes>> allNodeOutputs;
        std::unordered_set<std::shared_ptr<TensorAttributes>> graphInputs;

        const auto collectNodeOutputs = [&](const INode& node) {
            auto nodeOutputs = node.getNodeOutputTensorAttributes();
            allNodeOutputs.insert(nodeOutputs.begin(), nodeOutputs.end());
        };
        const auto collectGraphInputs = [&](const INode& node) {
            auto nodeInputs = node.getNodeInputTensorAttributes();
            std::copy_if(nodeInputs.begin(),
                         nodeInputs.end(),
                         std::inserter(graphInputs, graphInputs.end()),
                         [&](const auto& nodePtr) { return allNodeOutputs.count(nodePtr) == 0; });
        };

        visit(collectNodeOutputs);
        visit(collectGraphInputs);

        return {graphInputs, allNodeOutputs};
    }

    // Core autotune implementation shared by all public autotune() overloads.
    // maxWorkspaceSize is the maximum allowed workspace in bytes. Pass -1 for
    // no limit (compiled-plan overload behavior). When >= 0, plans whose compiled
    // workspace exceeds this limit are skipped before benchmarking.
    // NOLINTNEXTLINE(readability-function-size)
    Error autotuneImpl(hipdnnHandle_t handle,
                       const std::unordered_map<int64_t, void*>& variantPack,
                       void* workspace,
                       int64_t maxWorkspaceSize,
                       const AutotuneConfig& config,
                       [[maybe_unused]] const AutotuneStorageConfig& storageConfig,
                       std::vector<AutotuneResult>* results)
    {
        // --- Config validation ---
        if(config.warmupIterations < 0)
        {
            return {ErrorCode::INVALID_VALUE, "warmupIterations must be >= 0"};
        }
        if(config.strategy == AutotuneStrategy::FIXED_AVERAGE)
        {
            if(config.timedIterations < 1)
            {
                return {ErrorCode::INVALID_VALUE, "timedIterations must be >= 1"};
            }
        }
        if(config.strategy == AutotuneStrategy::RUN_UNTIL_STABLE)
        {
            if(config.maxIterations < 1)
            {
                return {ErrorCode::INVALID_VALUE, "maxIterations must be >= 1"};
            }
            if(config.windowSize < 2)
            {
                return {ErrorCode::INVALID_VALUE, "windowSize must be >= 2"};
            }
            if(config.stabilityThreshold <= 0.0f || config.stabilityThreshold >= 1.0f)
            {
                return {ErrorCode::INVALID_VALUE,
                        "stabilityThreshold must be in the range (0.0, 1.0)"};
            }
            if(config.maxIterations < config.windowSize)
            {
                return {ErrorCode::INVALID_VALUE,
                        "maxIterations must be >= windowSize for RUN_UNTIL_STABLE"};
            }
        }

        // --- Parameter validation ---
        if(handle == nullptr)
        {
            return {ErrorCode::INVALID_VALUE, "handle must not be null"};
        }
        if(variantPack.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "variantPack must contain at least one tensor pointer"};
        }

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built. Call build_operation_graph() first."};
        }

        // --- Validate variantPack contains all required tensor UIDs ---
        {
            detail::OrderedTensorSet allTensors;
            gatherHipdnnTensorsSubtree(allTensors);

            std::vector<int64_t> missingUids;
            for(const auto& tensor : allTensors)
            {
                // A scalar carrying a baked value - compile-time constant or
                // runtime-with-default - reaches the provider through the
                // op-graph flatbuffer, not the variantPack (RFC 0016 §2.2), so
                // demanding an entry for it rejects packs execute() accepts.
                // A runtime user-supplied scalar carries no value and *is*
                // variant-pack delivered as a host pointer, so it stays
                // required; get_is_pass_by_value() covers both and is too
                // coarse to discriminate here.
                if(tensor && tensor->has_uid() && !tensor->get_is_virtual()
                   && !tensor->get_has_compile_time_constant()
                   && !tensor->get_pass_by_value().has_value())
                {
                    if(variantPack.find(tensor->get_uid()) == variantPack.end())
                    {
                        missingUids.push_back(tensor->get_uid());
                    }
                }
            }
            if(!missingUids.empty())
            {
                std::sort(missingUids.begin(), missingUids.end());
                std::string msg = "variantPack is missing required non-virtual tensor UIDs: ";
                for(size_t i = 0; i < missingUids.size(); ++i)
                {
                    if(i > 0)
                    {
                        msg += ", ";
                    }
                    msg += std::to_string(missingUids[i]);
                }
                return {ErrorCode::INVALID_VALUE, std::move(msg)};
            }
        }

        if(!_planSpecs.empty() && !_compiledPlans.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Internal error: both plan specs and compiled plans are present. "
                    "This should not happen if entry function guards are working correctly."};
        }

        const bool useCompiledPlans = _planSpecs.empty() && !_compiledPlans.empty();
        if(_planSpecs.empty() && !useCompiledPlans)
        {
            return {ErrorCode::INVALID_VALUE,
                    "No autotuning candidates. "
                    "Call add_engine_*() or build_plans(BuildPlanPolicy::ALL) first."};
        }

        if(useCompiledPlans && config.mode == TuneMode::EXHAUSTIVE)
        {
            return {ErrorCode::INVALID_VALUE,
                    "EXHAUSTIVE mode is not supported with pre-compiled plans. "
                    "Pre-compiled plans are already fully built; exhaustive priming "
                    "requires compilation from plan specs. Use TuneMode::STANDARD to "
                    "skip exhaustive priming."};
        }

        // Shared types for tracking benchmarking progress
        struct PlanBenchmarkInfo
        {
            size_t planIndex; // index into _compiledPlans: the plan to execute
            int64_t engineId;
            std::vector<KnobSetting> knobSettings;
            int64_t estimatedWorkspaceSize;
            int64_t compiledWorkspaceSize;
            bool supportsExhaustive;
            bool ranExhaustive;
            std::string exhaustiveNotRunReason;
        };
        std::vector<PlanBenchmarkInfo> planBenchmarkDetails;

        // Non-benchmarkable plans (workspace-skipped, finalize-failed, or
        // deselect-barred) are recorded as nonBenchmarkedResults.
        std::vector<AutotuneResult> nonBenchmarkedResults;

        {
            const size_t candidateCount
                = useCompiledPlans ? _compiledPlans.size() : _planSpecs.size();
            HIPDNN_FE_LOG_INFO("autotune: starting -- "
                               << candidateCount
                               << " candidates, mode=" << tuneModeToString(config.mode)
                               << ", strategy=" << strategyToString(config.strategy));
        }

        // The variant pack and workspace pointer are constant across the whole
        // run, so a single finalized descriptor serves priming, warmup, and
        // every timed iteration. Building it here keeps its construction out of
        // the timed benchmark window. It must outlive the benchmark loop below.
        detail::ScopedHipdnnBackendDescriptor variantPackDesc(
            HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if(!variantPackDesc.valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Failed to create variant pack descriptor."};
        }
        HIPDNN_CHECK_ERROR(
            detail::populateBaseVariantPackDescriptor(variantPackDesc, variantPack, workspace));
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(variantPackDesc.get()),
            "Failed to finalize variant pack descriptor");

        // One profiling context for the whole comparison: every candidate in every pass
        // (including a stalled-timeout restart's unstalled rerun) resets and reuses this
        // same descriptor via executeWithPlanTimed(), instead of allocating a fresh one
        // per timed iteration.
        const detail::ScopedHipdnnBackendDescriptor profilingDesc(
            HIPDNN_BACKEND_PROFILING_CONTROL_EXT);
        if(!profilingDesc.valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Failed to create profiling control descriptor."};
        }

        const std::unordered_set<int64_t> selectedEngineIdFilterSet(config.engineIdFilter.begin(),
                                                                    config.engineIdFilter.end());

        if(!useCompiledPlans) // Plan-spec path
        {
            std::vector<autotune::detail::PlanSpec> filteredSpecs;

            // Per-spec EXHAUSTIVE priming outcome, indexed by position in filteredSpecs.
            struct PrimingOutcome
            {
                bool ranExhaustive = false;
                std::string exhaustiveNotRunReason;
            };
            std::vector<PrimingOutcome> primingOutcomes;

            size_t filteredCount = 0;
            size_t workspaceSkippedCount = 0;
            size_t barredCount = 0;
            size_t failedCompileCount = 0;
            size_t failedFinalizeCount = 0;

            // --- Filter the plan specs ---
            filteredSpecs.reserve(_planSpecs.size());
            // Compiled during filter evaluation, aligned with filteredSpecs; an entry without
            // an engine config was not compiled yet.
            std::vector<CompiledPlan> evaluatedSpecPlans;
            evaluatedSpecPlans.reserve(_planSpecs.size());

            for(const auto& spec : _planSpecs)
            {
                if(!selectedEngineIdFilterSet.empty()
                   && selectedEngineIdFilterSet.find(spec.engineId)
                          == selectedEngineIdFilterSet.end())
                {
                    nonBenchmarkedResults.push_back(autotune::detail::makeFilteredResult(
                        spec.engineId,
                        spec.knobSettings,
                        spec.workspaceSize,
                        int64_t{-1},
                        config,
                        spec.supportsExhaustive,
                        /*ranExhaustive=*/false,
                        /*exhaustiveNotRunReason=*/std::string{},
                        engineNameFor(handle, spec.engineId)));
                    ++filteredCount;
                    continue;
                }
                if(_barredEngineIds.count(spec.engineId) > 0)
                {
                    nonBenchmarkedResults.push_back(
                        autotune::detail::makeBarredResult(spec.engineId,
                                                           spec.knobSettings,
                                                           spec.workspaceSize,
                                                           int64_t{-1},
                                                           config,
                                                           "deselect_engines",
                                                           spec.supportsExhaustive,
                                                           /*ranExhaustive=*/false,
                                                           /*exhaustiveNotRunReason=*/std::string{},
                                                           engineNameFor(handle, spec.engineId)));
                    ++barredCount;
                    continue;
                }

                // The note and workspace filters read the spec's engine config, so a spec they
                // apply to is compiled before any priming. The compiled plan is kept for the
                // real compile below. A spec that fails to compile passes here and reports its
                // failure there.
                CompiledPlan evaluatedPlan;
                if((noteFilterSet() || _maxWorkspaceAllowed >= 0)
                   && compilePlanFromSpec(spec.engineId, spec.knobSettings, evaluatedPlan)
                          .is_good())
                {
                    PlanFilterVerdict verdict;
                    HIPDNN_CHECK_ERROR(evaluatePlanFilters(evaluatedPlan, verdict));
                    if(verdict.filtered)
                    {
                        nonBenchmarkedResults.push_back(autotune::detail::makeBarredResult(
                            spec.engineId,
                            spec.knobSettings,
                            spec.workspaceSize,
                            int64_t{-1},
                            config,
                            verdict.skipReason,
                            spec.supportsExhaustive,
                            /*ranExhaustive=*/false,
                            /*exhaustiveNotRunReason=*/std::string{},
                            engineNameFor(handle, spec.engineId)));
                        ++barredCount;
                        continue;
                    }
                }
                filteredSpecs.push_back(spec);
                evaluatedSpecPlans.push_back(std::move(evaluatedPlan));
            }

            if(filteredSpecs.empty())
            {
                if(results != nullptr)
                {
                    *results = nonBenchmarkedResults;
                }
                return {ErrorCode::INVALID_VALUE,
                        "No execution plans were benchmarkable: " + std::to_string(barredCount)
                            + " deselected, " + std::to_string(filteredCount)
                            + " excluded by engineIdFilter."};
            }

            primingOutcomes.resize(filteredSpecs.size());

            // --- EXHAUSTIVE priming phase: compile and execute ---
            if(config.mode == TuneMode::EXHAUSTIVE)
            {
                HIPDNN_FE_LOG_INFO("autotune: EXHAUSTIVE priming - " << filteredSpecs.size()
                                                                     << " engines");

                size_t primingSupportedCount = 0;
                for(size_t specIdx = 0; specIdx < filteredSpecs.size(); ++specIdx)
                {
                    const auto& spec = filteredSpecs[specIdx];
                    if(!spec.supportsExhaustive)
                    {
                        HIPDNN_FE_LOG_INFO("autotune: engine "
                                           << spec.engineId
                                           << " does not support exhaustive priming");
                        continue;
                    }
                    ++primingSupportedCount;

                    // Build priming plan with global.benchmarking=1
                    auto primingKnobs = spec.knobSettings;
                    primingKnobs.emplace_back(autotune::detail::BENCHMARKING_KNOB_NAME, int64_t{1});

                    CompiledPlan primingPlan;
                    const auto compileErr
                        = compilePlanFromSpec(spec.engineId, primingKnobs, primingPlan);
                    if(compileErr.is_bad())
                    {
                        if(config.primingFailurePolicy
                           == PrimingFailurePolicy::ABORT_ON_PRIMING_FAILURE)
                        {
                            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                                    "EXHAUSTIVE priming compile failed for engine "
                                        + std::to_string(spec.engineId) + ": "
                                        + compileErr.get_message()};
                        }
                        HIPDNN_FE_LOG_WARN("autotune: EXHAUSTIVE priming compile failed for engine "
                                           << spec.engineId << ": " << compileErr.get_message()
                                           << " (continuing without priming)");
                        primingOutcomes[specIdx].exhaustiveNotRunReason
                            = "Priming compile failed: " + compileErr.get_message();
                        continue;
                    }

                    // Finalize the priming plan (sets engine config, finalizes,
                    // and queries the compiled workspace into primingPlan.workspaceSize).
                    const auto finErr = finalizePlanDescriptor(primingPlan);
                    if(finErr.is_bad())
                    {
                        if(config.primingFailurePolicy
                           == PrimingFailurePolicy::ABORT_ON_PRIMING_FAILURE)
                        {
                            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                                    "EXHAUSTIVE priming finalize failed for engine "
                                        + std::to_string(spec.engineId) + ": "
                                        + finErr.get_message()};
                        }
                        HIPDNN_FE_LOG_WARN(
                            "autotune: EXHAUSTIVE priming finalize failed for engine "
                            << spec.engineId << ": " << finErr.get_message()
                            << " (continuing without priming)");
                        primingOutcomes[specIdx].exhaustiveNotRunReason
                            = "Priming finalize failed: " + finErr.get_message();
                        continue;
                    }

                    warnIfWorkspaceExceedsEngineConfig(primingPlan);

                    // Do not deselect priming plans by workspace size here  as the real plan's
                    // compiled workspace size may be smaller after the priming plan run than
                    // it would be if priming was not run, but still guard that the priming
                    // plan's compiled workspace size fits the provided workspace size.
                    const bool primingWorkspaceNullMismatch
                        = (workspace == nullptr && primingPlan.workspaceSize > 0);
                    const bool primingWorkspaceOverBudget
                        = (maxWorkspaceSize >= 0 && primingPlan.workspaceSize > maxWorkspaceSize);
                    if(primingWorkspaceNullMismatch || primingWorkspaceOverBudget)
                    {
                        // Warn only when the pre-compile estimate fit but the compiled
                        // workspace did not.
                        const bool estimateFit = (workspace == nullptr)
                                                     ? (spec.workspaceSize <= 0)
                                                     : (spec.workspaceSize <= maxWorkspaceSize);
                        const std::string reason
                            = "Priming execution skipped: compiled plan workspace size "
                              + std::to_string(primingPlan.workspaceSize)
                              + (workspace == nullptr ? " exceeds provided workspace (null pointer)"
                                                      : " exceeds provided workspace size "
                                                            + std::to_string(maxWorkspaceSize));
                        if(estimateFit)
                        {
                            HIPDNN_FE_LOG_WARN("autotune: EXHAUSTIVE "
                                               << reason << " for engine " << spec.engineId
                                               << " (continuing without priming)");
                        }
                        primingOutcomes[specIdx].exhaustiveNotRunReason = reason;
                        continue;
                    }

                    // Execute priming plan once
                    const auto execErr = detail::executeWithPlan(
                        handle, *primingPlan.executionPlanDesc, variantPackDesc);
                    if(execErr.is_bad())
                    {
                        if(config.primingFailurePolicy
                           == PrimingFailurePolicy::ABORT_ON_PRIMING_FAILURE)
                        {
                            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                                    "EXHAUSTIVE priming execution failed for engine "
                                        + std::to_string(spec.engineId) + ": "
                                        + execErr.get_message()};
                        }
                        HIPDNN_FE_LOG_WARN(
                            "autotune: EXHAUSTIVE priming execution failed for engine "
                            << spec.engineId << ": " << execErr.get_message()
                            << " (continuing without priming)");
                        primingOutcomes[specIdx].exhaustiveNotRunReason
                            = "Priming execution failed: " + execErr.get_message();
                        continue;
                    }

                    // Priming succeeded for this spec
                    primingOutcomes[specIdx].ranExhaustive = true;
                }

                const auto primingSucceededCount = std::count_if(
                    primingOutcomes.begin(),
                    primingOutcomes.end(),
                    [](const PrimingOutcome& outcome) { return outcome.ranExhaustive; });
                const auto primingFailedCount
                    = std::count_if(primingOutcomes.begin(),
                                    primingOutcomes.end(),
                                    [](const PrimingOutcome& outcome) {
                                        return !outcome.exhaustiveNotRunReason.empty();
                                    });
                HIPDNN_FE_LOG_INFO("autotune: priming complete - "
                                   << primingSupportedCount << "/" << filteredSpecs.size()
                                   << " specs support priming, " << primingSucceededCount
                                   << " succeeded, " << primingFailedCount << " failed");
            }

            // --- Priming complete, compile real plans from the plan-specs ---
            std::vector<CompiledPlan> compiledPlans;

            for(size_t specIdx = 0; specIdx < filteredSpecs.size(); ++specIdx)
            {
                const auto& spec = filteredSpecs[specIdx];
                CompiledPlan plan = std::move(evaluatedSpecPlans[specIdx]);
                const auto compileErr
                    = plan.engineConfigDesc != nullptr
                          ? Error{ErrorCode::OK, ""}
                          : compilePlanFromSpec(spec.engineId, spec.knobSettings, plan);
                if(compileErr.is_bad())
                {
                    HIPDNN_FE_LOG_WARN("autotune: failed to compile plan for engine "
                                       << spec.engineId << ": " << compileErr.get_message());
                    nonBenchmarkedResults.push_back(autotune::detail::makeCompileFailedResult(
                        spec.engineId,
                        spec.knobSettings,
                        spec.workspaceSize,
                        config,
                        "Plan failed compile: " + compileErr.get_message(),
                        spec.supportsExhaustive,
                        primingOutcomes[specIdx].ranExhaustive,
                        primingOutcomes[specIdx].exhaustiveNotRunReason,
                        engineNameFor(handle, spec.engineId)));
                    ++failedCompileCount;
                    continue;
                }

                // Finalize the plan (sets engine config, finalizes, and queries
                // the compiled workspace into plan.workspaceSize).
                const auto finErr = finalizePlanDescriptor(plan);
                if(finErr.is_bad())
                {
                    HIPDNN_FE_LOG_WARN("autotune: failed to finalize plan for engine "
                                       << spec.engineId << ": " << finErr.get_message());
                    nonBenchmarkedResults.push_back(autotune::detail::makeFinalizeFailedResult(
                        spec.engineId,
                        spec.knobSettings,
                        config,
                        "Plan failed finalize: " + finErr.get_message(),
                        spec.supportsExhaustive,
                        primingOutcomes[specIdx].ranExhaustive,
                        primingOutcomes[specIdx].exhaustiveNotRunReason,
                        engineNameFor(handle, spec.engineId)));
                    ++failedFinalizeCount;
                    continue;
                }

                // --- Safety net: the finalized plan must fit the deselect limit ---
                if(_maxWorkspaceAllowed >= 0 && plan.workspaceSize > _maxWorkspaceAllowed)
                {
                    const auto reason = finalizedWorkspaceReason(plan);
                    HIPDNN_FE_LOG_WARN("autotune: plan (engine " << spec.engineId
                                                                 << ") barred: " << reason);
                    nonBenchmarkedResults.push_back(autotune::detail::makeBarredResult(
                        spec.engineId,
                        spec.knobSettings,
                        spec.workspaceSize,
                        plan.workspaceSize,
                        config,
                        reason,
                        spec.supportsExhaustive,
                        primingOutcomes[specIdx].ranExhaustive,
                        primingOutcomes[specIdx].exhaustiveNotRunReason,
                        engineNameFor(handle, spec.engineId)));
                    ++barredCount;
                    continue;
                }

                warnIfWorkspaceExceedsEngineConfig(plan);

                // --- Recheck workspace size guard using real compiled plan workspace size ---
                if(maxWorkspaceSize >= 0 && plan.workspaceSize > maxWorkspaceSize)
                {
                    if(spec.workspaceSize <= maxWorkspaceSize)
                    {
                        HIPDNN_FE_LOG_WARN("autotune: engine "
                                           << spec.engineId << " compiled workspace "
                                           << plan.workspaceSize << " exceeds limit "
                                           << maxWorkspaceSize << " (estimate was "
                                           << spec.workspaceSize << ")");
                    }

                    nonBenchmarkedResults.push_back(autotune::detail::makeSkippedResult(
                        spec.engineId,
                        spec.knobSettings,
                        spec.workspaceSize,
                        plan.workspaceSize,
                        config,
                        maxWorkspaceSize,
                        spec.supportsExhaustive,
                        primingOutcomes[specIdx].ranExhaustive,
                        primingOutcomes[specIdx].exhaustiveNotRunReason,
                        engineNameFor(handle, spec.engineId)));
                    ++workspaceSkippedCount;
                    continue;
                }

                const size_t idx = compiledPlans.size();

                auto& priming = primingOutcomes[specIdx];
                planBenchmarkDetails.push_back({idx,
                                                spec.engineId,
                                                spec.knobSettings,
                                                spec.workspaceSize,
                                                plan.workspaceSize,
                                                spec.supportsExhaustive,
                                                priming.ranExhaustive,
                                                std::move(priming.exhaustiveNotRunReason)});
                compiledPlans.push_back(std::move(plan));
            }

            {
                const size_t benchmarkable = planBenchmarkDetails.size();
                const size_t total = filteredSpecs.size();
                HIPDNN_FE_LOG_INFO("autotune: " << benchmarkable << "/" << total
                                                << " plans benchmarkable after priming ("
                                                << barredCount << " barred, "
                                                << workspaceSkippedCount
                                                << " over workspace limit, " << failedCompileCount
                                                << " failed to compile, " << failedFinalizeCount
                                                << " failed to finalize, " << filteredCount
                                                << " excluded by engineIdFilter)");
            }

            if(compiledPlans.empty())
            {
                if(!nonBenchmarkedResults.empty())
                {
                    if(results != nullptr)
                    {
                        *results = nonBenchmarkedResults;
                    }

                    return {ErrorCode::INVALID_VALUE,
                            "No execution plans were benchmarkable: " + std::to_string(barredCount)
                                + " deselected, " + std::to_string(workspaceSkippedCount)
                                + " over the workspace limit, "
                                + std::to_string(failedFinalizeCount) + " failed to finalize, "
                                + std::to_string(failedCompileCount) + " failed to compile, "
                                + std::to_string(filteredCount) + " excluded by engineIdFilter."};
                }
                return {ErrorCode::HIPDNN_BACKEND_ERROR,
                        "No plans could be compiled from the provided plan specs."};
            }

            replaceCompiledPlans(
                std::move(compiledPlans), 0, detail::ActivePlanFinalization::UNFINALIZED);
        }
        else // Compiled-plan path
        {
            // Pre-compiled plans are never compiled-from-spec, so there is no
            // failedCompileCount on this path.
            size_t filteredCount = 0;
            size_t workspaceSkippedCount = 0;
            size_t barredCount = 0;
            size_t failedFinalizeCount = 0;

            // Safety: ensure workspace sizes are cached for all compiled plans
            for(auto& plan : _compiledPlans)
            {
                if(plan.workspaceSize == -1 && plan.executionPlanDesc
                   && plan.executionPlanDesc->valid())
                {
                    int64_t wsSize = 0;
                    detail::hipdnnBackend()->backendGetAttribute(
                        plan.executionPlanDesc->get(),
                        HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                        HIPDNN_TYPE_INT64,
                        1,
                        nullptr,
                        &wsSize);
                    plan.workspaceSize = wsSize;
                }
            }

            // Filter the compiled plans and build the benchmark detail entries
            for(size_t i = 0; i < _compiledPlans.size(); ++i)
            {
                auto& plan = _compiledPlans[i];

                std::vector<Knob> engineKnobs;
                const Error knobErr = get_knobs_for_engine(plan.engineId, engineKnobs);
                if(!knobErr.is_good())
                {
                    HIPDNN_FE_LOG_WARN("autotune: could not query knobs for engine "
                                       << plan.engineId << " to determine exhaustive support: "
                                       << knobErr.get_message());
                }
                const bool supportsExhaustive
                    = knobErr.is_good() && autotune::detail::knobsSupportExhaustive(engineKnobs);

                if(!plan.executionPlanDesc || !plan.executionPlanDesc->valid())
                {
                    nonBenchmarkedResults.push_back(autotune::detail::makeFinalizeFailedResult(
                        plan.engineId,
                        plan.knobSettings,
                        config,
                        "Plan failed to finalize during build_plans.",
                        supportsExhaustive,
                        /*ranExhaustive=*/false,
                        /*exhaustiveNotRunReason=*/std::string{},
                        engineNameFor(handle, plan.engineId)));
                    ++failedFinalizeCount;
                    continue;
                }

                // Filters apply to plans built earlier, so one set after build_plans(ALL) takes
                // effect. The finalized active plan is reported barred but never marked: it
                // stays active and executable.
                PlanFilterVerdict verdict;
                HIPDNN_CHECK_ERROR(evaluatePlanFilters(plan, verdict));
                if(verdict.filtered)
                {
                    if(!isFinalizedActivePlan(i))
                    {
                        plan.barred = true;
                    }
                    nonBenchmarkedResults.push_back(
                        autotune::detail::makeBarredResult(plan.engineId,
                                                           plan.knobSettings,
                                                           plan.workspaceSize,
                                                           plan.workspaceSize,
                                                           config,
                                                           verdict.skipReason,
                                                           supportsExhaustive,
                                                           /*ranExhaustive=*/false,
                                                           /*exhaustiveNotRunReason=*/std::string{},
                                                           engineNameFor(handle, plan.engineId)));
                    ++barredCount;
                    continue;
                }

                if(!selectedEngineIdFilterSet.empty()
                   && selectedEngineIdFilterSet.find(plan.engineId)
                          == selectedEngineIdFilterSet.end())
                {
                    nonBenchmarkedResults.push_back(autotune::detail::makeFilteredResult(
                        plan.engineId,
                        plan.knobSettings,
                        plan.workspaceSize,
                        plan.workspaceSize,
                        config,
                        supportsExhaustive,
                        /*ranExhaustive=*/false,
                        /*exhaustiveNotRunReason=*/std::string{},
                        engineNameFor(handle, plan.engineId)));
                    ++filteredCount;
                    continue;
                }

                if(maxWorkspaceSize >= 0 && plan.workspaceSize > maxWorkspaceSize)
                {
                    nonBenchmarkedResults.push_back(autotune::detail::makeSkippedResult(
                        plan.engineId,
                        plan.knobSettings,
                        plan.workspaceSize,
                        plan.workspaceSize,
                        config,
                        maxWorkspaceSize,
                        supportsExhaustive,
                        /*ranExhaustive=*/false,
                        /*exhaustiveNotRunReason=*/std::string{},
                        engineNameFor(handle, plan.engineId)));
                    ++workspaceSkippedCount;
                    continue;
                }

                planBenchmarkDetails.push_back({i,
                                                plan.engineId,
                                                plan.knobSettings,
                                                plan.workspaceSize,
                                                plan.workspaceSize,
                                                supportsExhaustive,
                                                /*ranExhaustive=*/false,
                                                /*exhaustiveNotRunReason=*/std::string{}});
            }

            {
                const size_t benchmarkable = planBenchmarkDetails.size();
                const size_t total = _compiledPlans.size();
                HIPDNN_FE_LOG_INFO("autotune: " << benchmarkable << "/" << total
                                                << " plans benchmarkable (" << barredCount
                                                << " barred, " << workspaceSkippedCount
                                                << " over workspace limit, " << failedFinalizeCount
                                                << " failed to finalize, " << filteredCount
                                                << " excluded by engineIdFilter)");
            }

            if(planBenchmarkDetails.empty())
            {
                if(results != nullptr)
                {
                    *results = nonBenchmarkedResults;
                }

                return {ErrorCode::INVALID_VALUE,
                        "No execution plans were benchmarkable: " + std::to_string(barredCount)
                            + " deselected, " + std::to_string(workspaceSkippedCount)
                            + " over the workspace limit, " + std::to_string(failedFinalizeCount)
                            + " failed to finalize, " + std::to_string(filteredCount)
                            + " excluded by engineIdFilter."};
            }
        }

        // --- Workspace null check (after plan map is built) ---
        if(workspace == nullptr)
        {
            const bool anyNeedsWorkspace = std::any_of(
                planBenchmarkDetails.begin(), planBenchmarkDetails.end(), [this](const auto& info) {
                    return _compiledPlans[info.planIndex].workspaceSize > 0;
                });
            if(anyNeedsWorkspace)
            {
                return {ErrorCode::INVALID_VALUE,
                        "workspace pointer is null but at least one candidate plan "
                        "requires workspace memory"};
            }
        }

        // --- Benchmark each plan ---
        std::vector<AutotuneResult> allResults;
        allResults.reserve(planBenchmarkDetails.size() + nonBenchmarkedResults.size());

        size_t benchmarkCount = 0;
        const size_t benchmarkTotal = planBenchmarkDetails.size();

        // One sweep must compare like with like. A stall-gate watchdog timeout, or a
        // valid UNSTALLED result during a stalled pass, means the stall could not hold
        // for this candidate: device-only timing is no longer comparable against
        // whatever ran before it in this pass. The candidate/sweep loops break
        // immediately on that signal -- costing at most one stalled attempt -- discard
        // every score measured so far, and rerun every candidate unstalled. The unstalled
        // pass never arms, so it cannot itself trigger another restart, and this runs at
        // most twice.
        bool sweepStalled = true;
        for(;;)
        {
            allResults.clear();
            benchmarkCount = 0;
            bool restartUnstalledRequested = false;

            for(const auto& info : planBenchmarkDetails)
            {
                ++benchmarkCount;

                auto& plan = _compiledPlans[info.planIndex];

                // Identity resolved at map-build time (same for both paths).
                AutotuneResult result
                    = autotune::detail::makeBenchmarkResult(info.engineId,
                                                            info.knobSettings,
                                                            info.estimatedWorkspaceSize,
                                                            info.compiledWorkspaceSize,
                                                            config,
                                                            engineNameFor(handle, info.engineId));

                {
                    const char* iterLabel = "max";
                    int iterCount = config.maxIterations;
                    if(config.strategy == AutotuneStrategy::FIXED_AVERAGE)
                    {
                        iterLabel = "timed";
                        iterCount = config.timedIterations;
                    }
                    HIPDNN_FE_LOG_INFO("autotune: ["
                                       << benchmarkCount << "/" << benchmarkTotal
                                       << "] benchmarking engine " << result.engineName
                                       << " (warmup=" << config.warmupIterations << ", "
                                       << iterLabel << " iterations=" << iterCount << ")");
                }

                result.supportsExhaustive = info.supportsExhaustive;
                result.ranExhaustive = info.ranExhaustive;
                result.exhaustiveNotRunReason = info.exhaustiveNotRunReason;

                // --- Warmup iterations ---
                // A candidate that failed or restarted the previous measurement always
                // leaves the profiling context reset (drained, gate released) before
                // returning, so this raw-stream warmup can never block on a stall left
                // over from it.
                bool warmupFailed = false;
                for(int w = 0; w < config.warmupIterations; ++w)
                {
                    const auto execErr
                        = detail::executeWithPlan(handle, *plan.executionPlanDesc, variantPackDesc);
                    if(execErr.is_bad())
                    {
                        warmupFailed = true;
                        result.errorMessage = "Warmup failed: " + execErr.get_message();
                        break;
                    }
                }
                if(warmupFailed)
                {
                    allResults.push_back(std::move(result));
                    continue;
                }

                // --- Device sync before timed iterations ---
                const auto syncErr = autotune::detail::syncDevice();
                if(syncErr.is_bad())
                {
                    HIPDNN_FE_LOG_ERROR(
                        "autotune: engine "
                        << result.engineName << ": device synchronization before timing failed - "
                        << syncErr.get_message() << "; skipping plan to avoid unreliable timing");
                    if(!result.errorMessage.empty())
                    {
                        result.errorMessage += "; ";
                    }
                    result.errorMessage += "Device synchronization before timed benchmark failed "
                                           "(timing unreliable): "
                                           + syncErr.get_message();
                    allResults.push_back(std::move(result));
                    continue;
                }

                // --- Timed iterations ---
                std::vector<float> timings;
                bool benchmarkFailed = false;
                bool restartUnstalled = false;
                int discardedNegativeSamples = 0;
                auto candidateQuality = ::hipdnn_frontend::TimingQuality::INVALID;

                // One lambda for both strategies: it just runs the reusable profiling
                // sequence against this comparison's shared context; the loop helpers
                // classify the result (record / restart-unstalled / malformed).
                const auto timeOnce = [&](::hipdnn_frontend::ExecutionTiming& timing) -> Error {
                    return ::hipdnn_frontend::detail::executeWithPlanTimed(handle,
                                                                           *plan.executionPlanDesc,
                                                                           variantPackDesc,
                                                                           profilingDesc,
                                                                           timing,
                                                                           sweepStalled);
                };

                if(config.strategy == AutotuneStrategy::FIXED_AVERAGE)
                {
                    const auto onIteration = [&](int t, float elapsed) {
                        HIPDNN_FE_LOG_INFO("autotune: engine "
                                           << result.engineName << ": iter " << (t + 1) << "/"
                                           << config.timedIterations << ", time=" << elapsed
                                           << "ms");
                    };
                    auto outcome = autotune::detail::runFixedAverage(
                        config.timedIterations, sweepStalled, timeOnce, onIteration);
                    timings = std::move(outcome.timings);
                    benchmarkFailed = outcome.benchmarkFailed;
                    restartUnstalled = outcome.restartUnstalled;
                    discardedNegativeSamples = outcome.discardedNegativeSamples;
                    candidateQuality = outcome.finalQuality;
                    if(benchmarkFailed)
                    {
                        result.errorMessage = outcome.errorMessage;
                    }
                    result.iterationsRun = static_cast<int>(timings.size());
                    result.converged = outcome.converged;
                }
                else // RUN_UNTIL_STABLE
                {
                    const auto onIteration = [&](int t, float elapsed, float cov, bool covValid) {
                        const std::string covStr = covValid ? std::to_string(cov) : "N/A";
                        HIPDNN_FE_LOG_INFO("autotune: engine "
                                           << result.engineName << ": iter " << (t + 1) << "/"
                                           << config.maxIterations << ", time=" << elapsed
                                           << "ms, CoV=" << covStr
                                           << " (threshold=" << config.stabilityThreshold << ")");
                    };
                    auto outcome = autotune::detail::runUntilStable(config.maxIterations,
                                                                    config.windowSize,
                                                                    config.stabilityThreshold,
                                                                    sweepStalled,
                                                                    timeOnce,
                                                                    onIteration);
                    timings = std::move(outcome.timings);
                    benchmarkFailed = outcome.benchmarkFailed;
                    restartUnstalled = outcome.restartUnstalled;
                    discardedNegativeSamples = outcome.discardedNegativeSamples;
                    candidateQuality = outcome.finalQuality;
                    if(benchmarkFailed)
                    {
                        result.errorMessage = outcome.errorMessage;
                    }
                    result.iterationsRun = static_cast<int>(timings.size());
                    result.converged = outcome.converged;
                }

                if(restartUnstalled)
                {
                    HIPDNN_FE_LOG_WARN(
                        "autotune: engine "
                        << result.engineName
                        << ": stall watchdog fired, stalling was declined, or stalled "
                           "timing kept reading negative mid-sweep; discarding this pass and "
                           "re-measuring every candidate unstalled.");
                    restartUnstalledRequested = true;
                    break;
                }

                if(benchmarkFailed)
                {
                    HIPDNN_FE_LOG_WARN("autotune: engine " << result.engineName
                                                           << ": benchmark failed - "
                                                           << result.errorMessage);
                    allResults.push_back(std::move(result));
                    continue;
                }

                if(discardedNegativeSamples > 0)
                {
                    HIPDNN_FE_LOG_WARN("autotune: engine "
                                       << result.engineName << ": discarded "
                                       << discardedNegativeSamples
                                       << " negative elapsed reading(s) from the HIP event "
                                          "timer and re-measured them "
                                          "(ROCm/rocm-systems#12925).");
                }

                // --- Compute statistics ---
                result.succeeded = true;
                result.timingQuality = candidateQuality;
                result.compiledPlanIndex = static_cast<int>(info.planIndex);
                result.minTimeMs = *std::min_element(timings.begin(), timings.end());
                result.avgTimeMs = hipdnn_data_sdk::utilities::detail::mean(timings);
                result.robustTimeMs = hipdnn_data_sdk::utilities::detail::robustMean(timings);
                if(timings.size() > 1)
                {
                    result.stddevMs = hipdnn_data_sdk::utilities::detail::stddev(timings);
                }

                // --- Log per-engine result ---
                if(config.strategy == AutotuneStrategy::FIXED_AVERAGE)
                {
                    HIPDNN_FE_LOG_INFO("autotune: engine "
                                       << result.engineName << ": robust=" << result.robustTimeMs
                                       << "ms min=" << result.minTimeMs << "ms avg="
                                       << result.avgTimeMs << "ms stddev=" << result.stddevMs
                                       << "ms iters=" << result.iterationsRun);
                }
                else // RUN_UNTIL_STABLE
                {
                    HIPDNN_FE_LOG_INFO("autotune: engine "
                                       << result.engineName << ": robust=" << result.robustTimeMs
                                       << "ms min=" << result.minTimeMs << "ms avg="
                                       << result.avgTimeMs << "ms iters=" << result.iterationsRun
                                       << " converged=" << (result.converged ? "true" : "false"));
                }

                allResults.push_back(std::move(result));
            }

            if(!restartUnstalledRequested)
            {
                break;
            }
            sweepStalled = false;
        }

        // Append workspace-skipped results
        for(auto& r : nonBenchmarkedResults)
        {
            allResults.push_back(std::move(r));
        }

        // --- Optional cold confirmation ---
        // The plan active before ranking is the heuristic's first choice.
        size_t winnerPlanIndex = _activePlanIndex;
        AutotuneConfig rankConfig = config;
        if(config.coldConfirmTopK > 0)
        {
            const detail::ScopedHipdnnBackendDescriptor coldProfilingDesc(
                HIPDNN_BACKEND_PROFILING_CONTROL_EXT);
            const auto scrubBytes = static_cast<int64_t>(config.coldConfirmScrubBytes);
            const bool scrubOk = coldProfilingDesc.valid()
                                 && detail::hipdnnBackend()->backendSetAttribute(
                                        coldProfilingDesc.get(),
                                        HIPDNN_ATTR_PROFILING_SCRUB_BYTES_EXT,
                                        HIPDNN_TYPE_INT64,
                                        1,
                                        &scrubBytes)
                                        == HIPDNN_STATUS_SUCCESS;
            if(!scrubOk)
            {
                HIPDNN_FE_LOG_WARN("autotune: cold confirmation unavailable (could not set up "
                                   "the scrub profiling context); ranking on warm timings");
            }
            else
            {
                const auto coldTime = [&](const AutotuneResult& r) -> std::optional<float> {
                    auto& plan = _compiledPlans[static_cast<size_t>(r.compiledPlanIndex)];
                    // Queued behind the stall gate, the scrub write and the plan run back to
                    // back once released, so the span holds device time only; if the gate
                    // cannot hold, the repetitions are re-measured without it.
                    const auto measure = [&](bool stalled) {
                        const auto timeOnce
                            = [&](::hipdnn_frontend::ExecutionTiming& timing) -> Error {
                            return ::hipdnn_frontend::detail::executeWithPlanTimed(
                                handle,
                                *plan.executionPlanDesc,
                                variantPackDesc,
                                coldProfilingDesc,
                                timing,
                                stalled);
                        };
                        return autotune::detail::runFixedAverage(
                            std::max(1, config.coldConfirmReps), stalled, timeOnce, [](int, float) {
                            });
                    };
                    auto outcome = measure(config.coldConfirmDeviceOnly);
                    if(outcome.restartUnstalled)
                    {
                        outcome = measure(false);
                    }
                    if(outcome.benchmarkFailed || outcome.timings.empty())
                    {
                        return std::nullopt;
                    }
                    return autotune::detail::medianOf(outcome.timings);
                };
                const size_t heuristicPlan = _activePlanIndex;
                const auto isHeuristic = [&](const AutotuneResult& r) {
                    if(config.coldConfirmHeuristicKnobs)
                    {
                        autotune::detail::PlanSpec a;
                        a.engineId = r.engineId;
                        a.knobSettings = r.knobSettings;
                        autotune::detail::PlanSpec b;
                        b.engineId = r.engineId;
                        b.knobSettings = *config.coldConfirmHeuristicKnobs;
                        return a == b;
                    }
                    return r.compiledPlanIndex >= 0
                           && static_cast<size_t>(r.compiledPlanIndex) == heuristicPlan;
                };
                if(autotune::detail::heuristicWithinCap(
                       allResults, config.coldConfirmCapPercent, isHeuristic))
                {
                    HIPDNN_FE_LOG_INFO("autotune: heuristic choice within "
                                       << config.coldConfirmCapPercent
                                       << "% of the fastest warm candidate; keeping it");
                    rankConfig = autotune::detail::coldConfirmedRankingConfig(
                        config, /*confirmedCount=*/0, isHeuristic);
                }
                else
                {
                    const size_t confirmed = autotune::detail::applyColdConfirm(
                        allResults, config, isHeuristic, coldTime);
                    HIPDNN_FE_LOG_INFO("autotune: cold confirmation timed " << confirmed
                                                                            << " candidate(s)");
                    rankConfig = autotune::detail::coldConfirmedRankingConfig(config, confirmed);
                }
            }
        }

        // --- Ranking and winner selection ---
        auto rankErr
            = autotune::detail::rankAndSelectWinner(allResults, rankConfig, winnerPlanIndex);
        if(rankErr.is_bad())
        {
            return rankErr;
        }
        setActivePlanState(winnerPlanIndex, detail::ActivePlanFinalization::FINALIZED);

        // --- Run the winner last ---
        // The timed sweep leaves the last timed plan's output in the caller's buffers.
        // Executing the winner after the sweep (and after any stalled restart) makes those
        // buffers hold the winner's output on success. The sync makes that output complete
        // on return, as the event-synchronized timed runs were, and reports a device fault
        // in this run as the error of this call.
        auto winnerExecErr = detail::executeWithPlan(
            handle, *_compiledPlans[winnerPlanIndex].executionPlanDesc, variantPackDesc);
        if(winnerExecErr.is_bad())
        {
            return winnerExecErr;
        }
        auto winnerSyncErr = autotune::detail::syncDevice();
        if(winnerSyncErr.is_bad())
        {
            return winnerSyncErr;
        }

        // --- Persist results ---
#ifndef HIPDNN_FRONTEND_SKIP_JSON_LIB
        if(!storageConfig.filePath.empty())
        {
            const auto matchKey = detail::getAutotuneConfigMatchKey(_sub_nodes);
            if(matchKey.has_value())
            {
                std::vector<std::vector<int64_t>> tensorDims;
                std::vector<std::vector<int64_t>> tensorStrides;
                std::vector<std::string> tensorIds;
                tensorDims.reserve(matchKey->tensors.size());
                tensorStrides.reserve(matchKey->tensors.size());
                tensorIds.reserve(matchKey->tensors.size());
                for(const auto& tensor : matchKey->tensors)
                {
                    tensorDims.push_back(tensor->get_dim());
                    tensorStrides.push_back(tensor->get_stride());
                    tensorIds.emplace_back(tensor.tensorId);
                }

                const auto writeErr = autotune::detail::writeAutotuneResults(
                    storageConfig.filePath,
                    matchKey->opName,
                    allResults,
                    storageConfig.deleteAllExistingFileContent,
                    tensorDims,
                    tensorStrides,
                    matchKey->criteria,
                    tensorIds);
                if(writeErr.is_bad())
                {
                    HIPDNN_FE_LOG_WARN("autotune: failed to write results to "
                                       << storageConfig.filePath << ": " << writeErr.get_message());
                }
            }
            else
            {
                HIPDNN_FE_LOG_WARN("autotune: no supported config match key for graph "
                                   << graph_attributes.get_name() << "; skipping config write");
            }
        }
#endif

        // --- Output results ---
        if(results != nullptr)
        {
            *results = std::move(allResults);
        }

        return {ErrorCode::OK, ""};
    }

public:
    /**
     * @brief Construct an empty Graph
     */
    Graph()
        : INode(GraphAttributes{})
    {
        HIPDNN_FE_LOG_INFO("Creating new Graph instance");
    }

    /**
     * @brief Copy a graph the way a cuDNN frontend graph is copied
     *
     * The copy shares the nodes and tensors, the built operation graph and the finalized
     * execution plans with @p other. It owns its plan list, active plan, engine filters and
     * graph settings, so recreating plans, changing filters or building through one graph
     * leaves the other alone. Nodes added to one graph after the copy are not in the other.
     *
     * Descriptors that are not finalized yet are finalized in place later, so they are never
     * shared: an operation graph lowered without a handle stays with @p other and the copy
     * lowers its own when it next needs one, and each unfinalized execution plan gets a new
     * descriptor.
     */
    Graph(const Graph& other)
        : INode(other.graph_attributes)
    {
        // Copies every data member; a member added to Graph must be added here too.
        _sub_nodes = other._sub_nodes;

        if(other._graphDescFinalized)
        {
            _graphDesc = other._graphDesc;
            _graphDescFinalized = true;
        }

        _compiledPlans = other._compiledPlans;
        for(auto& plan : _compiledPlans)
        {
            if(plan.executionPlanDesc && !plan.executionPlanFinalized)
            {
                plan.executionPlanDesc = std::make_shared<detail::ScopedHipdnnBackendDescriptor>(
                    HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
            }
        }
        _activePlanIndex = other._activePlanIndex;
        _executionPlanFinalized = other._executionPlanFinalized;
        _selectedEngineId = other._selectedEngineId;
        _planSpecs = other._planSpecs;

        _maxWorkspaceAllowed = other._maxWorkspaceAllowed;
        _barredEngineIds = other._barredEngineIds;
        _selectedNumericalNotes = other._selectedNumericalNotes;
        _deselectedNumericalNotes = other._deselectedNumericalNotes;
        _selectedBehaviorNotes = other._selectedBehaviorNotes;
        _deselectedBehaviorNotes = other._deselectedBehaviorNotes;
        // Verdicts belong to the operation graph, so they carry over only with it.
        if(_graphDescFinalized)
        {
            _noteVerdicts = other._noteVerdicts;
        }

        _preferredEngineId = other._preferredEngineId;
        _isOverrideShapeEnabled = other._isOverrideShapeEnabled;
        _rankingMetric = other._rankingMetric;
    }

    /// @brief Replace this graph with a copy of @p other; see the copy constructor.
    Graph& operator=(const Graph& other)
    {
        if(this != &other)
        {
            *this = Graph(other);
        }
        return *this;
    }

    Graph(Graph&&) = default;
    Graph& operator=(Graph&&) = default;

    /**
     * @brief Validate the graph structure and tensor configurations
     *
     * Validates that:
     * - No duplicate tensor UIDs exist among all graph tensors, including the
     *   ragged-offset tensors and batchnorm peer statistics
     * - Graph is a valid DAG (no cycles)
     * - Graph is a single connected component
     * - All tensor attributes are set (dims, type, strides)
     * - Every ragged-offset tensor has valid attributes of its own. A ragged-offset
     *   tensor does not take the graph's data types: set its data type (INT32 or
     *   INT64) explicitly
     * - All operation nodes have valid configurations
     *
     * Not checked here, as in cuDNN: a tensor that no node produces is a graph
     * input and must be non-virtual, because its data comes from the variant pack;
     * a tensor read back after execution must be marked with set_output(true).
     * A graph whose inputs are virtual, or whose results are all virtual,
     * passes validate().
     *
     * @return Error with ErrorCode::INVALID_VALUE or ErrorCode::ATTRIBUTE_NOT_SET
     *         on failure. Call get_message() for the specific failure reason.
     */
    Error validate()
    {
        HIPDNN_FE_LOG_INFO("Validating graph " << graph_attributes.get_name());

        const auto inputTensors = getGraphInputTensorAttributesAndRemainder().first;

        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);

        HIPDNN_CHECK_ERROR(detail::checkNoDuplicateTensorIdsImpl(allTensors));

        HIPDNN_CHECK_ERROR(topologicallySortGraph());

        for(const auto& tensor : inputTensors)
        {
            tensor->fill_from_context(graph_attributes);
            HIPDNN_CHECK_ERROR(tensor->validate());
        }

        // A ragged-offset tensor is not a node operand, so no node validates it.
        for(const auto& tensor : allTensors)
        {
            if(tensor && tensor->has_ragged_offset())
            {
                HIPDNN_CHECK_ERROR(tensor->get_ragged_offset()->validate());
            }
        }

        HIPDNN_CHECK_ERROR(validateSubtree());

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Verify that no two tensors in the graph share the same UID
     * @return ErrorCode::OK if all UIDs are unique, or ErrorCode::INVALID_VALUE
     *         if duplicates exist. Call get_message() for the duplicate UIDs.
     */
    Error checkNoDuplicateTensorIds()
    {
        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);

        return detail::checkNoDuplicateTensorIdsImpl(allTensors);
    }

    /**
     * @brief Check that all tensors in the graph have UIDs assigned
     * @return ErrorCode::OK if all tensors have UIDs, or
     *         ErrorCode::ATTRIBUTE_NOT_SET if any are missing. Call
     *         get_message() for the affected tensors.
     */
    Error checkTensorUidsSet() const
    {
        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);

        return detail::checkTensorUidsSetImpl(allTensors);
    }

    /**
     * @brief Get all tensors in the graph indexed by UID
     *
     * Tensors without UIDs are skipped.
     *
     * @return Map from tensor UID to tensor attributes
     */
    std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>> getTensorsByUid() const
    {
        std::unordered_map<int64_t, std::shared_ptr<TensorAttributes>> result;

        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);

        for(const auto& tensor : allTensors)
        {
            if(tensor && tensor->has_uid())
            {
                result[tensor->get_uid()] = tensor;
            }
        }

        return result;
    }

    /**
     * @brief Get all tensors in the graph indexed by name
     *
     * Tensors without names are skipped.
     *
     * @return Map from tensor name to tensor attributes
     */
    std::unordered_map<std::string, std::shared_ptr<TensorAttributes>> getTensorsByName() const
    {
        std::unordered_map<std::string, std::shared_ptr<TensorAttributes>> result;

        detail::OrderedTensorSet allTensors;
        gatherHipdnnTensorsSubtree(allTensors);

        for(const auto& tensor : allTensors)
        {
            if(tensor && !tensor->get_name().empty())
            {
                result[tensor->get_name()] = tensor;
            }
        }

        return result;
    }

    /**
     * @brief Topologically sort the graph nodes
     *
     * Reorders internal nodes so that every node appears after its
     * dependencies.
     *
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE if the
     *         graph contains a cycle or multiple disconnected components. Call
     *         get_message() for the specific failure reason.
     */
    Error topologicallySortGraph()
    {
        const size_t nodeCount = _sub_nodes.size();

        if(nodeCount == 0)
        {
            return {ErrorCode::OK, ""};
        }

        const auto tensorToOriginNode = buildTensorToOriginNodeMap();
        const auto graphStructure = buildAdjacencyList(tensorToOriginNode);

        const auto sortResult
            = detail::performTopologicalSortWithComponentDetection(graphStructure);

        if(sortResult.hasCycle)
        {
            return {ErrorCode::INVALID_VALUE, "Graph contains a cycle, cannot be sorted."};
        }

        if(sortResult.componentCount > 1)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph contains multiple disconnected components, please split the graph into "
                    "individual graphs"};
        }

        reorderNodesTopologically(sortResult.order);

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Build the operation graph descriptor
     *
     * Creates the backend operation graph descriptor from the frontend graph
     * representation. Typically called internally by build().
     *
     * @param handle The hipDNN handle
     * @return ErrorCode::OK on success, or ErrorCode::HIPDNN_BACKEND_ERROR /
     *         ErrorCode::INVALID_VALUE on failure. Call get_message() for the
     *         specific failure reason.
     */
    Error build_operation_graph(hipdnnHandle_t handle) // NOLINT(readability-identifier-naming)
    {
        return build_operation_graph_via_descriptors(handle);
    }

protected:
    /// Get knobs for a specific engine, always using the descriptor-based
    /// C-API path. Exposed as protected so tests can exercise this path
    /// directly without relying on the public `getKnobs()` method.
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_knobs_for_engine_via_descriptors(int64_t engineId, std::vector<Knob>& knobs) const
    {
        if(!hasValidGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot get knobs "
                    "for engine."};
        }

        detail::ScopedHipdnnBackendDescriptor engineDesc;

        HIPDNN_CHECK_ERROR(hipdnn_frontend::detail::createEngineDescriptorForGraph(
            engineDesc, _graphDesc->get(), engineId));

        return detail::unpackKnobsFromDescriptors(engineDesc.get(), knobs);
    }

    // Returns the raw backend graph descriptor, or nullptr if the graph has not been built.
    // NOLINTNEXTLINE(readability-identifier-naming)
    hipdnnBackendDescriptor_t get_raw_graph_descriptor() const
    {
        return hasValidGraphDesc() ? _graphDesc->get() : nullptr;
    }

    /// Builds the operation graph with a handle for engine selection and
    /// execution. Clears any existing descriptor and re-lowers from the
    /// frontend nodes.
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error build_operation_graph_via_descriptors(hipdnnHandle_t handle)
    {
        HIPDNN_FE_LOG_INFO("Building operation graph via descriptors "
                           << graph_attributes.get_name());
        return lowerGraphToDescriptors(handle);
    }

    /// Reconstruct the Graph from a finalized backend OperationGraph descriptor.
    ///
    /// Extracts operations and graph-level data types from a backend descriptor
    /// and rebuilds the frontend Graph representation. Tensors are shared across
    /// operations via UID-based lookup.
    ///
    /// @param graphDesc A finalized backend OperationGraph descriptor
    /// @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE /
    ///         ErrorCode::HIPDNN_BACKEND_ERROR on failure. Call get_message()
    ///         for the specific failure reason.
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error fromBackendDescriptor(hipdnnBackendDescriptor_t graphDesc)
    {
        std::vector<std::shared_ptr<graph::INode>> tempNodes;
        graph::GraphAttributes tempAttrs;
        std::optional<int64_t> tempEngineId;
        bool tempOverrideShapeEnabled = false;

        HIPDNN_CHECK_ERROR(detail::unpackGraphDescriptor(
            graphDesc, tempNodes, tempAttrs, tempEngineId, tempOverrideShapeEnabled));

        _sub_nodes = std::move(tempNodes);
        graph_attributes = std::move(tempAttrs);
        _preferredEngineId = tempEngineId;
        _isOverrideShapeEnabled = tempOverrideShapeEnabled;

        // The frontend state has been fully replaced from the backend descriptor.
        // Any cached backend descriptors are stale and must be cleared. The caller
        // must call build_operation_graph() to rebuild them.
        resetGraphDesc();
        resetCompiledPlanState();
        return {};
    }

public:
    /**
     * @brief Get available configuration knobs for a specific engine
     *
     * @param engineId The engine ID to query
     * @param knobs Output vector of available Knob objects
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE
     *         if the graph has not been built. Call get_message() for the
     *         specific failure reason.
     *
     * @see hipdnn_frontend::Knob, hipdnn_frontend::KnobSetting
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_knobs_for_engine(int64_t engineId, std::vector<Knob>& knobs) const
    {
        detail::ScopedHipdnnBackendDescriptor engineDesc;
        HIPDNN_CHECK_ERROR(createEngineDescriptorForKnobQuery(engineId, engineDesc));

        return detail::unpackKnobsFromDescriptors(engineDesc.get(), knobs);
    }

    /**
     * @brief Get knobs for a specific engine, indexed by knob type
     *
     * Clears @p knobs, creates and finalizes an engine descriptor for
     * @p engineId, and fills @p knobs with that engine's knobs keyed by
     * KnobType_t for direct lookup.
     *
     * @param engineId The engine ID to query
     * @param knobs Output map populated with available knobs, keyed by type
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE
     *         if the graph has not been built. Call get_message() for the
     *         specific failure reason.
     *
     * @see get_knobs_for_engine(), hipdnn_frontend::Knob
     */
    // NOLINTNEXTLINE(readability-identifier-naming, readability-convert-member-functions-to-static)
    Error get_knob_lookup_for_engine(int64_t engineId,
                                     std::unordered_map<KnobType_t, Knob>& knobs) const
    {
        knobs.clear();

        detail::ScopedHipdnnBackendDescriptor engineDesc;
        HIPDNN_CHECK_ERROR(createEngineDescriptorForKnobQuery(engineId, engineDesc));

        return knobLookupFromEngineDescriptor(engineDesc.get(), knobs);
    }

    /**
     * @brief Get a ranked list of engine IDs based on heuristics
     *
     * @param rankedEngineIds Output vector of engine IDs, ranked by expected performance
     * @param modes Heuristic modes to use for ranking
     * @return ErrorCode::OK on success; ErrorCode::INVALID_VALUE if the graph
     *         has not been built; ErrorCode::GRAPH_NOT_SUPPORTED if no engine
     *         has an applicable solution for this graph on the current device;
     *         ErrorCode::HIPDNN_BACKEND_ERROR on other backend failure.
     *         Call get_message() for the specific failure reason.
     */
    // NOLINTNEXTLINE(readability-identifier-naming, readability-convert-member-functions-to-static)
    Error get_ranked_engine_ids(std::vector<int64_t>& rankedEngineIds,
                                const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot get "
                    "ranked engine ids."};
        }

        std::vector<std::unique_ptr<detail::ScopedHipdnnBackendDescriptor>> engineConfigs;
        HIPDNN_CHECK_ERROR(detail::getEngineConfigsForModes(
            engineConfigs, rankedEngineIds, _graphDesc->get(), modes, _rankingMetric));

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Get behavior notes for an engine applicable to this graph.
     *
     * @param engineId Backend global engine ID to query
     * @param notes Output behavior notes; cleared on entry
     * @return ErrorCode::OK on success; ErrorCode::INVALID_VALUE if the graph
     *         has not been built; ErrorCode::HIPDNN_BACKEND_ERROR on other failure
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_behavior_notes_for_engine(int64_t engineId, std::vector<BehaviorNote>& notes) const
    {
        notes.clear();

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot get "
                    "behavior notes for engine."};
        }

        detail::ScopedHipdnnBackendDescriptor engineDesc;
        HIPDNN_CHECK_ERROR(hipdnn_frontend::detail::createEngineDescriptorForGraph(
            engineDesc, _graphDesc->get(), engineId));

        int64_t noteCount = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetAttribute(engineDesc.get(),
                                                         HIPDNN_ATTR_ENGINE_BEHAVIOR_NOTE,
                                                         HIPDNN_TYPE_BEHAVIOR_NOTE,
                                                         0,
                                                         &noteCount,
                                                         nullptr),
            "Failed to get behavior note count from engine descriptor.");

        if(noteCount < 0)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Backend returned a negative behavior note count: "
                        + std::to_string(noteCount)};
        }

        if(noteCount == 0)
        {
            return {ErrorCode::OK, ""};
        }

        const auto expectedNoteCount = noteCount;
        std::vector<hipdnnBackendBehaviorNote_t> backendNotes(static_cast<size_t>(noteCount));
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetAttribute(engineDesc.get(),
                                                         HIPDNN_ATTR_ENGINE_BEHAVIOR_NOTE,
                                                         HIPDNN_TYPE_BEHAVIOR_NOTE,
                                                         noteCount,
                                                         &noteCount,
                                                         backendNotes.data()),
            "Failed to get behavior notes from engine descriptor.");

        if(noteCount != expectedNoteCount)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Backend returned a behavior note count of " + std::to_string(noteCount)
                        + " after reporting " + std::to_string(expectedNoteCount) + "."};
        }

        notes.reserve(backendNotes.size());
        for(const auto note : backendNotes)
        {
            // A note this frontend does not recognize is dropped rather than
            // surfaced: a newer backend may define notes past this frontend's
            // range, and reporting them would require inventing a meaning.
            if(const auto mapped = fromHipdnnBehaviorNote(note); mapped.has_value())
            {
                notes.push_back(*mapped);
            }
            else
            {
                HIPDNN_FE_LOG_INFO(
                    "Skipping behavior note unknown to this frontend: " << static_cast<int>(note));
            }
        }

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Get numerical notes for an engine applicable to this graph.
     *
     * @param engineId Backend global engine ID to query
     * @param notes Output numerical notes; cleared on entry. A backend that
     *        answers NOT_SUPPORTED yields {NONDETERMINISTIC}.
     * @return ErrorCode::OK on success; ErrorCode::INVALID_VALUE if the graph
     *         has not been built; ErrorCode::HIPDNN_BACKEND_ERROR on other failure
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_numerical_notes_for_engine(int64_t engineId, std::vector<NumericalNote>& notes) const
    {
        notes.clear();

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot get "
                    "numerical notes for engine."};
        }

        detail::ScopedHipdnnBackendDescriptor engineDesc;
        HIPDNN_CHECK_ERROR(hipdnn_frontend::detail::createEngineDescriptorForGraph(
            engineDesc, _graphDesc->get(), engineId));

        // A backend that predates numerical notes answers NOT_SUPPORTED. Its
        // engines are treated as nondeterministic, the conservative default; the
        // backend error it recorded is drained so it does not outlive the query.
        const auto reportNondeterministic = [&notes]() {
            std::array<char, 1024> drained{};
            detail::hipdnnBackend()->getLastErrorString(drained.data(), drained.size());
            notes = {NumericalNote::NONDETERMINISTIC};
            return Error{ErrorCode::OK, ""};
        };

        int64_t noteCount = 0;
        const auto countStatus
            = detail::hipdnnBackend()->backendGetAttribute(engineDesc.get(),
                                                           HIPDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                                                           HIPDNN_TYPE_NUMERICAL_NOTE,
                                                           0,
                                                           &noteCount,
                                                           nullptr);
        if(countStatus == HIPDNN_STATUS_NOT_SUPPORTED)
        {
            return reportNondeterministic();
        }
        HIPDNN_RETURN_ON_BACKEND_FAILURE(countStatus,
                                         "Failed to get numerical note count from engine "
                                         "descriptor.");

        if(noteCount < 0)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Backend returned a negative numerical note count: "
                        + std::to_string(noteCount)};
        }

        if(noteCount == 0)
        {
            return {ErrorCode::OK, ""};
        }

        const auto expectedNoteCount = noteCount;
        std::vector<hipdnnBackendNumericalNote_t> backendNotes(static_cast<size_t>(noteCount));
        const auto readStatus
            = detail::hipdnnBackend()->backendGetAttribute(engineDesc.get(),
                                                           HIPDNN_ATTR_ENGINE_NUMERICAL_NOTE,
                                                           HIPDNN_TYPE_NUMERICAL_NOTE,
                                                           noteCount,
                                                           &noteCount,
                                                           backendNotes.data());
        if(readStatus == HIPDNN_STATUS_NOT_SUPPORTED)
        {
            return reportNondeterministic();
        }
        HIPDNN_RETURN_ON_BACKEND_FAILURE(readStatus,
                                         "Failed to get numerical notes from engine descriptor.");

        if(noteCount != expectedNoteCount)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Backend returned a numerical note count of " + std::to_string(noteCount)
                        + " after reporting " + std::to_string(expectedNoteCount) + "."};
        }

        notes.reserve(backendNotes.size());
        for(const auto note : backendNotes)
        {
            // A note this frontend does not recognize is dropped rather than
            // surfaced: a newer backend may define notes past this frontend's
            // range, and reporting them would require inventing a meaning.
            if(const auto mapped = fromHipdnnNumericalNote(note); mapped.has_value())
            {
                notes.push_back(*mapped);
            }
            else
            {
                HIPDNN_FE_LOG_INFO(
                    "Skipping numerical note unknown to this frontend: " << static_cast<int>(note));
            }
        }

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Create execution plans using heuristics
     *
     * Queries the backend for available engines and selects based on the
     * specified heuristic modes. The engine filters (deselect_engines(), the note filters,
     * deselect_workspace_greater_than()) are not reset: filters set before this call apply to
     * the plans it creates, and the creation drops the note verdicts read so far.
     *
     * @param modes Heuristic modes to use for engine selection
     * @return ErrorCode::OK on success; ErrorCode::INVALID_VALUE if the graph
     *         has not been built; ErrorCode::GRAPH_NOT_SUPPORTED if no engine
     *         has an applicable solution for this graph on the current device;
     *         ErrorCode::HIPDNN_BACKEND_ERROR on other backend failure. Call
     *         get_message() for the specific failure reason.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error create_execution_plans(const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        HIPDNN_FE_LOG_INFO("Creating execution plans for graph " << graph_attributes.get_name());

        if(!_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cannot call create_execution_plans() after add_engine_*(). "
                    "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        _noteVerdicts.clear();

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot create "
                    "execution plan."};
        }

        HIPDNN_CHECK_ERROR(initializeEngineConfig(modes));

        // Allocate an unfinalized execution plan descriptor for each engine
        // config. build_plans() will finalize the active plan (default) or all
        // plans (BuildPlanPolicy::ALL).
        setActivePlanState(_activePlanIndex, detail::ActivePlanFinalization::UNFINALIZED);
        for(auto& plan : _compiledPlans)
        {
            plan.executionPlanDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
                HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);

            if(!plan.executionPlanDesc->valid())
            {
                return {ErrorCode::HIPDNN_BACKEND_ERROR,
                        "Failed to create backend execution descriptor."};
            }
        }

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Create an execution plan with specific engine and knob settings
     *
     * Creates an execution plan for a specific engine, configured via knob
     * settings. Settings for knobs that the engine does not support are skipped and
     * a warning is logged. A setting for a deprecated knob is still validated and
     * applied; a warning is logged.
     * The engine filters persist and apply to the plan this call creates: when a filter
     * removes the named engine, check_support() and build_plans() fail with
     * ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED.
     *
     * @param engineId The engine ID to use
     * @param settings Knob settings to apply to the engine
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE
     *         if the graph has not been built. Call get_message() for the
     *         specific failure reason.
     *
     * @see hipdnn_frontend::Knob, hipdnn_frontend::KnobSetting, get_knobs_for_engine()
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error create_execution_plan_ext(int64_t engineId, const std::vector<KnobSetting>& settings)
    {
        HIPDNN_FE_LOG_INFO("Creating execution plans for graph " << graph_attributes.get_name());

        if(!_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cannot call create_execution_plan_ext() after add_engine_*(). "
                    "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        _noteVerdicts.clear();

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built, build the operation graph first. Cannot create "
                    "execution plan."};
        }

        CompiledPlan plan;
        HIPDNN_CHECK_ERROR(compilePlanFromSpec(engineId, settings, plan));

        replaceWithSingleCompiledPlan(std::move(plan), detail::ActivePlanFinalization::UNFINALIZED);

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Verify that the execution plan is valid and supported
     *
     * With no engine filter set, checks that the execution plan has been created. With a
     * filter set (deselect_engines(), a note filter, deselect_workspace_greater_than(), or a
     * plan an earlier build marked barred), answers "is this supported with these filters?":
     * OK when at least one created plan is not filtered, in ranked order. It finalizes and
     * marks nothing, and a plan whose engine-config workspace cannot be read while a limit is
     * set counts as filtered. Notes are read only when a note filter is set. A deserialized
     * plan is never filtered: it counts as passing.
     *
     * @return ErrorCode::OK if supported; ErrorCode::HIPDNN_BACKEND_ERROR if the execution
     *         plan has not been created; ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED
     *         when every created plan is filtered, with a message listing each skip reason; or
     *         the error of a failed note read.
     */
    Error check_support() // NOLINT(readability-identifier-naming)
    {
        HIPDNN_FE_LOG_INFO("Checking execution plan support for graph "
                           << graph_attributes.get_name());

        if(_compiledPlans.empty() || !filterSet())
        {
            const auto* execPlan = activeExecutionPlanPtr();
            if(execPlan == nullptr || !execPlan->valid())
            {
                return {ErrorCode::HIPDNN_BACKEND_ERROR,
                        "Execution plan descriptor is not created or invalid."};
            }

            return {ErrorCode::OK, ""};
        }

        std::string skips;
        for(size_t i = 0; i < _compiledPlans.size(); ++i)
        {
            const auto& plan = _compiledPlans[i];
            PlanFilterVerdict verdict;
            HIPDNN_CHECK_ERROR(evaluatePlanFilters(plan, verdict));
            if(verdict.skipReason.empty())
            {
                return {ErrorCode::OK, ""};
            }
            logPlanSkipped(i, plan, verdict.skipReason);
            appendFailure(skips, plan.engineId, verdict.skipReason);
        }

        return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                "No execution plan passes the engine filters: " + skips};
    }

    /**
     * @brief Check if the graph is supported by any available engine plugin
     * @param handle The hipDNN handle
     * @param modes Heuristic modes for engine ranking
     * @return Error with OK if supported; GRAPH_NOT_SUPPORTED if no engine
     *         has an applicable solution for this graph on the current device;
     *         HIPDNN_BACKEND_ERROR on other backend failure
     *
     * Performs a lightweight check to determine if any engine plugin can
     * handle this graph. If the graph has not yet been validated and built,
     * those steps are performed automatically. The graph's internal state
     * (operation graph descriptor) is preserved for subsequent operations.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error is_supported_ext(hipdnnHandle_t handle,
                           const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        HIPDNN_FE_LOG_INFO("Checking engine support for graph " << graph_attributes.get_name());

        if(!hasValidGraphDesc())
        {
            HIPDNN_CHECK_ERROR(build_operation_graph(handle));
        }
        else if(!hasReadyGraphDesc())
        {
            HIPDNN_CHECK_ERROR(finalizeGraphDescWithHandle(handle));
        }

        // Applicability does not depend on the mode, so one query answers for every mode.
        if(modes.empty())
        {
            return {ErrorCode::INVALID_VALUE, "No heuristic mode was requested."};
        }
        detail::ScopedHipdnnBackendDescriptor engineHeuristicDesc;
        HIPDNN_CHECK_ERROR(
            hipdnn_frontend::detail::createEngineHeuristicDescriptorForGraph(engineHeuristicDesc,
                                                                             _graphDesc->get(),
                                                                             modes.front(),
                                                                             /*findFirst=*/true,
                                                                             _rankingMetric));

        HIPDNN_CHECK_ERROR(detail::hasEngineConfigs(engineHeuristicDesc.get()));

        return {ErrorCode::OK, ""};
    }

    // ── Binary serialization (always available) ─────────────────────────

    /** @brief Serialize a graph to a binary byte vector, auto-lowering if needed.
     *
     * If the graph has not been lowered to a backend descriptor, it will be
     * auto-lowered before serialization.
     *
     * When the graph holds a finalized execution plan whose engine supports plan
     * serialization, the plan is saved with the graph in one graph-and-plan container.
     * Otherwise only the graph is saved. A plan loaded from bytes is saved as the plan
     * bytes it was loaded from, unchanged; see serialize_compiled_plan().
     *
     * @param[out] data The serialized binary data.
     * @return Error indicating success or failure.
     */
    Error serialize(std::vector<uint8_t>& data)
    {
        HIPDNN_CHECK_ERROR(ensureLowered());
        return std::as_const(*this).serialize(data);
    }

    /** @brief Serialize a previously built graph to a binary byte vector.
     *
     * Requires a valid backend descriptor (call build_operation_graph() first).
     * Embeds the execution plan as the non-const serialize() overload does.
     *
     * @param[out] data The serialized binary data.
     * @return Error indicating success or failure.
     */
    Error serialize(std::vector<uint8_t>& data) const
    {
        return assembleSerializedBlob(data);
    }

    /** @brief Serialize the graph to a binary byte vector, auto-lowering if needed.
     *
     * Embeds the execution plan as serialize() does.
     *
     * @return A pair of the serialized data and an Error.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::pair<std::vector<uint8_t>, Error> to_binary()
    {
        std::vector<uint8_t> data;
        auto err = serialize(data);
        return {std::move(data), std::move(err)};
    }

    /** @brief Serialize a previously built graph to a binary byte vector.
     *
     * Embeds the execution plan as serialize() does.
     *
     * @return A pair of the serialized data and an Error.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::pair<std::vector<uint8_t>, Error> to_binary() const
    {
        std::vector<uint8_t> data;
        auto err = serialize(data);
        return {std::move(data), std::move(err)};
    }

    /** @brief Deserialize a graph from a binary byte vector, finalizing with the given handle.
     *
     * Convenience wrapper around deserialize() for API symmetry with to_binary().
     *
     * @param handle The hipDNN handle for finalization.
     * @param data The binary data to deserialize.
     * @return Error indicating success or failure.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error from_binary(hipdnnHandle_t handle, const std::vector<uint8_t>& data)
    {
        return deserialize(handle, data);
    }

    /** @brief Deserialize a graph from a binary byte vector (structure only).
     *
     * Convenience wrapper around deserialize() for API symmetry with to_binary().
     * The backend descriptor is not finalized. Call build_operation_graph()
     * afterwards to finalize for execution.
     *
     * Any embedded execution plan is dropped (with a warning), as deserializing
     * it needs a handle. Use from_binary(handle, data) to restore it. Loading the
     * graph alone is also how to replace a plan saved by an older provider: build
     * a new plan from the graph and save that.
     *
     * @param data The binary data to deserialize.
     * @return Error indicating success or failure.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error from_binary(const std::vector<uint8_t>& data)
    {
        return deserialize(data);
    }

    /** @brief Deserialize a graph from a binary byte vector with handle.
     *
     * Unpacks the serialized graph, reconstructs frontend nodes and attributes,
     * and finalizes the backend descriptor with the given handle. An embedded
     * execution plan is restored too, and keeps a copy of its plan bytes, which
     * include any GPU code object, for as long as the plan lives.
     *
     * An embedded execution plan is restored bound to the device of @p handle's
     * stream, and executes only on handles whose stream is on that device.
     *
     * @param handle The hipDNN handle for finalization.
     * @param data The binary data to deserialize.
     * @return Error indicating success or failure.
     */
    Error deserialize(hipdnnHandle_t handle, const std::vector<uint8_t>& data)
    {
        std::vector<std::shared_ptr<graph::INode>> tempNodes;
        graph::GraphAttributes tempAttrs;
        std::optional<int64_t> tempEngineId;
        bool tempOverrideShapeEnabled = false;

        auto [graphDesc, err] = detail::deserializeAndUnpackGraph(
            handle, data, tempNodes, tempAttrs, tempEngineId, tempOverrideShapeEnabled);
        if(err.is_bad())
        {
            return err;
        }

        _sub_nodes = std::move(tempNodes);
        graph_attributes = std::move(tempAttrs);
        _preferredEngineId = tempEngineId;
        _isOverrideShapeEnabled = tempOverrideShapeEnabled;
        setGraphDesc(std::move(graphDesc), handle != nullptr);
        resetCompiledPlanState();

        int flags = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedBinaryContentsExt(
                data.data(), data.size(), &flags),
            "Failed to query serialized blob contents");

        if((flags & HIPDNN_SERIALIZED_CONTENT_EXECUTION_PLAN) != 0)
        {
            if(handle != nullptr)
            {
                hipdnnBackendDescriptor_t plan = nullptr;
                HIPDNN_RETURN_ON_BACKEND_FAILURE(
                    detail::hipdnnBackend()->backendCreateAndDeserializeExecutionPlanExt(
                        handle, &plan, data.data(), data.size()),
                    "Failed to deserialize embedded execution plan");

                installDeserializedExecutionPlan(plan);
            }
            else
            {
                HIPDNN_FE_LOG_WARN(
                    "Deserialized blob contains an execution plan, but no handle was "
                    "provided; the embedded plan was dropped. Use the handle overload "
                    "to restore the plan.");
            }
        }
        return {};
    }

    /** @brief Deserialize a graph from a binary byte vector (structure only).
     *
     * The backend descriptor is not finalized. Call build_operation_graph()
     * afterwards to finalize for execution.
     *
     * Any embedded execution plan is dropped (with a warning), as deserializing
     * it needs a handle. Use deserialize(handle, data) to restore it. Loading the
     * graph alone is also how to replace a plan saved by an older provider: build
     * a new plan from the graph and save that.
     *
     * @param data The binary data to deserialize.
     * @return Error indicating success or failure.
     */
    Error deserialize(const std::vector<uint8_t>& data)
    {
        return deserialize(nullptr, data);
    }

    /** @brief Serialize the compiled backend execution plan to a byte vector.
     *
     * Requires build_plans() or build() to have finalized the execution plan, or a plan loaded
     * from bytes with deserialize(handle, data) or from_compiled_plan_binary().
     *
     * A loaded plan is not rebuilt when it is saved. It returns the exact plan bytes it was
     * loaded from, which still hold the original kernel and the provider and format versions.
     * Upgrading the provider does not change what a re-save writes. To pick up a newer kernel,
     * build a new plan from the graph and save that; for a saved graph, from_binary(data)
     * loads the graph alone. A plan loaded from a graph-and-plan container returns only its
     * plan part, not the container.
     *
     * The returned data is intended for from_compiled_plan_binary().
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error serialize_compiled_plan(std::vector<uint8_t>& data) const
    {
        const auto* execPlan = activeExecutionPlanPtr();
        if(execPlan == nullptr || !execPlan->valid() || !_executionPlanFinalized)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no finalized compiled execution plan. Call build() or "
                    "build_plans(), or load one with from_compiled_plan_binary()."};
        }

        size_t planByteSize = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedExecutionPlanExt(
                execPlan->get(), 0, &planByteSize, nullptr),
            "Failed to query serialized compiled plan size");

        if(planByteSize == 0)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Backend returned zero-length compiled plan"};
        }

        data.resize(planByteSize);
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedExecutionPlanExt(
                execPlan->get(), planByteSize, &planByteSize, data.data()),
            "Failed to serialize compiled plan");
        data.resize(planByteSize);

        return {};
    }

    /** @brief Serialize the compiled backend execution plan to a byte vector.
     *
     * Same rules as serialize_compiled_plan(): a loaded plan returns the plan bytes it was
     * loaded from, unchanged.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::pair<std::vector<uint8_t>, Error> to_compiled_plan_binary() const
    {
        std::vector<uint8_t> data;
        auto err = serialize_compiled_plan(data);
        return {std::move(data), std::move(err)};
    }

    /** @brief Deserialize a compiled backend execution plan for execution.
     *
     * This restores enough backend state to execute the compiled plan, but it
     * does not restore frontend graph details such as tensor attributes,
     * declared shapes, or declared strides. UID-based override execution is
     * allowed on this lightweight plan-only object; graph-aware override
     * validation is skipped, so callers must supply overrides that are
     * consistent with the deserialized plan.
     *
     * The restored plan keeps a copy of its plan bytes, which include any GPU
     * code object, for as long as it lives. A later save returns those bytes.
     *
     * The plan is bound to the device of @p handle's stream and executes only on
     * handles whose stream is on that device. To run it on another device,
     * deserialize the same bytes with a handle on that device.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error deserialize_compiled_plan(hipdnnHandle_t handle, const std::vector<uint8_t>& data)
    {
        hipdnnBackendDescriptor_t executionPlan = nullptr;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendCreateAndDeserializeExecutionPlanExt(
                handle, &executionPlan, data.data(), data.size()),
            "Failed to deserialize compiled plan");

        installDeserializedExecutionPlan(executionPlan);
        resetGraphDesc();
        _sub_nodes.clear();
        _isOverrideShapeEnabled = detail::getNullableAttrScalar<bool>(
                                      activeExecutionPlanPtr()->get(),
                                      HIPDNN_ATTR_EXECUTION_PLAN_IS_OVERRIDE_SHAPE_ENABLED_EXT,
                                      HIPDNN_TYPE_BOOLEAN,
                                      "execution plan override shape enabled flag")
                                      .value_or(false);

        return {};
    }

    /** @brief Deserialize a compiled backend execution plan for execution.
     *
     * This restores enough backend state to execute the compiled plan, but it
     * does not restore frontend graph details such as tensor attributes,
     * declared shapes, or declared strides. UID-based override execution is
     * allowed on this lightweight plan-only object; graph-aware override
     * validation is skipped, so callers must supply overrides that are
     * consistent with the deserialized plan.
     *
     * The restored plan keeps a copy of its plan bytes, which include any GPU
     * code object, for as long as it lives. A later save returns those bytes.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error from_compiled_plan_binary(hipdnnHandle_t handle, const std::vector<uint8_t>& data)
    {
        return deserialize_compiled_plan(handle, data);
    }

    // ── JSON string serialization (always available) ────────────────────

    /** @brief Serialize a previously built graph to a JSON string.
     *
     * Requires a valid backend descriptor (call build_operation_graph() first).
     *
     * @param[out] jsonData The serialized JSON string.
     * @return Error indicating success or failure.
     */
    Error serialize(std::string& jsonData) const
    {
        if(!hasValidGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no backend descriptor. "
                    "Call build_operation_graph() first, or use the non-const "
                    "serialize() overload for auto-lowering."};
        }

        size_t graphByteSize = 0;
        HIPDNN_RETURN_ON_BACKEND_FAILURE(detail::hipdnnBackend()->backendGetSerializedJsonGraphExt(
                                             _graphDesc->get(), 0, &graphByteSize, nullptr),
                                         "Failed to query JSON graph size");

        if(graphByteSize == 0)
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Backend returned zero-length JSON graph"};
        }

        // The backend C API reports graphByteSize including the null terminator
        // (standard C convention). We resize to the full size so the backend can
        // write into the buffer, then shrink by one to exclude the terminator
        // from the std::string's logical content.
        jsonData.resize(graphByteSize);
        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetSerializedJsonGraphExt(
                _graphDesc->get(), graphByteSize, &graphByteSize, jsonData.data()),
            "Failed to serialize graph to JSON");
        jsonData.resize(graphByteSize - 1);

        return {};
    }

    /** @brief Serialize a graph to a JSON string, auto-lowering if needed.
     *
     * If the graph has not been lowered to a backend descriptor, it will be
     * auto-lowered before serialization.
     *
     * @param[out] jsonData The serialized JSON string.
     * @return Error indicating success or failure.
     */
    Error serialize(std::string& jsonData)
    {
        HIPDNN_CHECK_ERROR(ensureLowered());
        return std::as_const(*this).serialize(jsonData);
    }

    /** @brief Serialize the graph to a JSON string, auto-lowering if needed.
     *
     * @return A pair of the serialized JSON string and an Error.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::pair<std::string, Error> to_json()
    {
        std::string jsonData;
        auto err = serialize(jsonData);
        return {std::move(jsonData), std::move(err)};
    }

    /** @brief Serialize a previously built graph to a JSON string.
     *
     * @return A pair of the serialized JSON string and an Error.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::pair<std::string, Error> to_json() const
    {
        std::string jsonData;
        auto err = serialize(jsonData);
        return {std::move(jsonData), std::move(err)};
    }

    /** @brief Deserialize a graph from a JSON string, finalizing with the given handle.
     *
     * Convenience wrapper around deserialize() for API symmetry with to_json().
     *
     * @param handle The hipDNN handle for finalization.
     * @param json The JSON string to deserialize.
     * @return Error indicating success or failure.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error from_json(hipdnnHandle_t handle, const std::string& json)
    {
        return deserialize(handle, json);
    }

    /** @brief Deserialize a graph from a JSON string (structure only).
     *
     * Convenience wrapper around deserialize() for API symmetry with to_json().
     * The backend descriptor is not finalized. Call build_operation_graph()
     * afterwards to finalize for execution.
     *
     * @param json The JSON string to deserialize.
     * @return Error indicating success or failure.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error from_json(const std::string& json)
    {
        return deserialize(json);
    }

    /** @brief Deserialize a graph from a JSON string with handle.
     *
     * Unpacks the serialized graph, reconstructs frontend nodes and attributes,
     * and finalizes the backend descriptor with the given handle.
     *
     * @param handle The hipDNN handle for finalization.
     * @param jsonData The JSON string to deserialize.
     * @return Error indicating success or failure.
     */
    Error deserialize(hipdnnHandle_t handle, const std::string& jsonData)
    {
        std::vector<std::shared_ptr<graph::INode>> tempNodes;
        graph::GraphAttributes tempAttrs;
        std::optional<int64_t> tempEngineId;
        bool tempOverrideShapeEnabled = false;

        auto [graphDesc, err] = detail::deserializeAndUnpackJsonGraph(
            handle, jsonData, tempNodes, tempAttrs, tempEngineId, tempOverrideShapeEnabled);
        if(err.is_bad())
        {
            return err;
        }

        _sub_nodes = std::move(tempNodes);
        graph_attributes = std::move(tempAttrs);
        _preferredEngineId = tempEngineId;
        _isOverrideShapeEnabled = tempOverrideShapeEnabled;
        setGraphDesc(std::move(graphDesc), handle != nullptr);
        resetCompiledPlanState();
        return {};
    }

    /** @brief Deserialize a graph from a JSON string (structure only).
     *
     * The backend descriptor is not finalized. Call build_operation_graph()
     * afterwards to finalize for execution.
     *
     * @param jsonData The JSON string to deserialize.
     * @return Error indicating success or failure.
     */
    Error deserialize(const std::string& jsonData)
    {
        return deserialize(nullptr, jsonData);
    }

    // ── nlohmann::json serialization (requires JSON library) ────────────

#ifndef HIPDNN_FRONTEND_SKIP_JSON_LIB
    /// Serialize a previously built graph to a nlohmann::json object.
    Error serialize(nlohmann::json& j) const
    {
        std::string jsonData;
        HIPDNN_CHECK_ERROR(serialize(jsonData));
        try
        {
            j = nlohmann::json::parse(jsonData);
        }
        catch(const nlohmann::json::exception& e)
        {
            return {ErrorCode::INVALID_VALUE,
                    std::string("Failed to parse serialized JSON: ") + e.what()};
        }
        return {};
    }

    /// Serialize a graph to a nlohmann::json object, auto-lowering if needed.
    Error serialize(nlohmann::json& j)
    {
        HIPDNN_CHECK_ERROR(ensureLowered());
        return std::as_const(*this).serialize(j);
    }

    /// Deserialize a graph from a nlohmann::json object with handle (finalizes).
    Error deserialize(hipdnnHandle_t handle, const nlohmann::json& j)
    {
        try
        {
            return deserialize(handle, j.dump());
        }
        catch(const nlohmann::json::exception& e)
        {
            return {ErrorCode::INVALID_VALUE,
                    std::string("Failed to dump JSON for deserialization: ") + e.what()};
        }
    }

    /// Deserialize a graph from a nlohmann::json object (structure only).
    /// The backend descriptor is not finalized. Call build_operation_graph()
    /// afterwards to finalize for execution.
    Error deserialize(const nlohmann::json& j)
    {
        try
        {
            return deserialize(nullptr, j.dump());
        }
        catch(const nlohmann::json::exception& e)
        {
            return {ErrorCode::INVALID_VALUE,
                    std::string("Failed to dump JSON for deserialization: ") + e.what()};
        }
    }
#endif // HIPDNN_FRONTEND_SKIP_JSON_LIB

    /**
     * @brief Finalize execution plans
     *
     * Called internally by build() after create_execution_plans().
     *
     * @param policy Controls which plans are compiled. Every engine filter applies:
     *   deselect_engines(), the note filters, and deselect_workspace_greater_than() (against
     *   the engine-config workspace). A plan a filter removes is marked barred and is never
     *   finalized. A plan whose engine-config workspace cannot be read while a limit is set
     *   counts as filtered. Notes are read only when a note filter is set. A deserialized plan
     *   is never filtered: ALL skips it.
     *   - HEURISTICS_CHOICE: compile the active plan. The active plan is the
     *     preferred engine's plan when set_preferred_engine_id_ext() names an engine
     *     among the ranked candidates, otherwise the top-ranked plan. If a filter
     *     removes it, or it fails to finalize for any reason (engine config rejected,
     *     backend finalize or execution-context creation failure, workspace query
     *     failure), the other plans are tried in ranked order starting at the top of the
     *     list; the first one that passes the filters and finalizes becomes active, so a
     *     filter can replace the preferred engine. A finalize failure is logged as a
     *     warning and each plan a filter removes as an info line. A plan that finalizes
     *     with a workspace over the limit, though its engine config reported less, breaks
     *     the plugin contract: it is barred with a warning and the walk moves on. If no
     *     plan is built, ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED is returned with a
     *     message listing every skipped or failed engine and its reason, and the active
     *     plan is unchanged. This applies to a single-plan graph too. A repeated call after a
     *     plan is finalized, or for a deserialized plan, returns ErrorCode::OK, evaluates no
     *     filter, walks no plan, and leaves the active plan unchanged.
     *   - ALL: evaluate every plan's filters, with every note read, before finalizing any
     *     plan, then compile the plans that pass, setting _activePlanIndex to the first
     *     that compiles successfully. A plan built earlier stays active and is never
     *     finalized again: a filter that removes it is logged as skipped, never marks it,
     *     and does not fail the call, and a repeated call builds only the other plans.
     *
     * @return ErrorCode::OK on success, including when a plan built earlier is still active;
     *         ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED when no plan is built under
     *         HEURISTICS_CHOICE, or under ALL with an engine filter set and no active plan;
     *         ErrorCode::HIPDNN_BACKEND_ERROR when no plan finalizes under ALL with no filter
     *         set and no active plan; the error of a failed note read;
     *         ErrorCode::INVALID_VALUE / ErrorCode::HIPDNN_BACKEND_ERROR on other failures.
     *         Call get_message() for the specific failure reason.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error build_plans(BuildPlanPolicy policy = BuildPlanPolicy::HEURISTICS_CHOICE)
    {
        HIPDNN_FE_LOG_INFO("Building plans for graph "
                           << graph_attributes.get_name()
                           << " with policy: " << static_cast<int>(policy));

        if(_compiledPlans.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "No execution plans to build. Call create_execution_plans() first."};
        }

        if(policy == BuildPlanPolicy::ALL)
        {
            const bool filterWasSet = filterSet();
            const bool activeFinalized = _executionPlanFinalized;
            std::string failures;
            std::vector<size_t> candidates;
            std::vector<size_t> toBar;
            candidates.reserve(_compiledPlans.size());

            // Evaluate every plan's filters, with all note reads, before finalizing any plan,
            // so a failed read leaves no plan half-built.
            for(size_t i = 0; i < _compiledPlans.size(); ++i)
            {
                const auto& plan = _compiledPlans[i];
                // A deserialized plan was finalized at load and has no engine config: it is
                // never filtered and never rebuilt.
                if(plan.deserialized)
                {
                    continue;
                }
                PlanFilterVerdict verdict;
                HIPDNN_CHECK_ERROR(evaluatePlanFilters(plan, verdict));
                if(verdict.skipReason.empty())
                {
                    candidates.push_back(i);
                    continue;
                }

                logPlanSkipped(i, plan, verdict.skipReason);
                appendFailure(failures, plan.engineId, verdict.skipReason);
                if(!verdict.filtered)
                {
                    continue;
                }
                // The finalized active plan stays active and executable: skipped, not marked.
                if(isFinalizedActivePlan(i))
                {
                    continue;
                }
                toBar.push_back(i);
            }

            for(const size_t i : toBar)
            {
                _compiledPlans[i].barred = true;
            }

            bool anySucceeded = false;
            size_t firstSuccessIndex = 0;

            for(const size_t i : candidates)
            {
                const auto& plan = _compiledPlans[i];

                // The active plan, and any plan an earlier ALL or build_plan_at_index()
                // finalized, is already built: finalizing it again fails in the backend.
                if(plan.executionPlanFinalized)
                {
                    continue;
                }

                // Set the engine config, finalize the plan, and cache its workspace size,
                // then apply the safety net. On failure log and skip to the next plan.
                std::string rejection;
                const auto finalizeErr = finalizePlanWithinLimit(i, rejection);
                if(finalizeErr.is_bad())
                {
                    HIPDNN_FE_LOG_WARN("Failed to finalize plan index "
                                       << i << " (engine " << plan.engineId
                                       << "): " << finalizeErr.get_message() << "; skipping");
                    appendFailure(failures, plan.engineId, finalizeErr.get_message());
                    continue;
                }

                if(!rejection.empty())
                {
                    appendFailure(failures, plan.engineId, rejection);
                    continue;
                }

                if(!anySucceeded)
                {
                    firstSuccessIndex = i;
                    anySucceeded = true;
                }
            }

            // A plan built earlier stays active, so the call succeeds with it even when a new
            // filter removes it and no other plan builds.
            if(!anySucceeded && !activeFinalized)
            {
                if(filterWasSet)
                {
                    return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                            "Failed to finalize any execution plan (policy=ALL): " + failures};
                }
                return {ErrorCode::HIPDNN_BACKEND_ERROR,
                        "Failed to finalize any execution plan (policy=ALL)."};
            }

            if(anySucceeded && !activeFinalized)
            {
                setActivePlanState(firstSuccessIndex, detail::ActivePlanFinalization::FINALIZED);
            }
            return {ErrorCode::OK, ""};
        }

        // HEURISTICS_CHOICE path: compile the active plan. If a filter removes it or it fails
        // to finalize, the other plans are tried in ranked order from the top of the list and
        // the first one that passes the filters and finalizes becomes active.
        //
        // A repeated call after a plan was finalized, or for a deserialized plan, succeeds
        // and leaves the active plan unchanged. No filter is evaluated and no plan is walked.
        if(_executionPlanFinalized)
        {
            return {ErrorCode::OK, ""};
        }

        const auto& activePlan = _compiledPlans[_activePlanIndex];
        if(!activePlan.engineConfigDesc || !activePlan.executionPlanDesc)
        {
            return {ErrorCode::INVALID_VALUE, "No active execution plan / engine config"};
        }

        // Failures and skips in attempt order, the active plan first.
        std::string failures;

        // Try one plan: a filter removes it (marked barred, skipped), it fails to finalize, or
        // the safety net rejects it, in which case `built` stays false; otherwise it is
        // finalized and within the limit. The returned error is a failed note read.
        const auto tryPlan = [this, &failures](size_t i, bool& built) -> Error {
            built = false;
            auto& plan = _compiledPlans[i];

            PlanFilterVerdict verdict;
            HIPDNN_CHECK_ERROR(evaluatePlanFilters(plan, verdict));
            if(!verdict.skipReason.empty())
            {
                if(verdict.filtered)
                {
                    plan.barred = true;
                }
                logPlanSkipped(i, plan, verdict.skipReason);
                appendFailure(failures, plan.engineId, verdict.skipReason);
                return {ErrorCode::OK, ""};
            }

            // Set the engine config, finalize the plan, and cache its workspace size.
            std::string rejection;
            const auto finalizeErr = finalizePlanWithinLimit(i, rejection);
            if(finalizeErr.is_bad())
            {
                if(i == _activePlanIndex)
                {
                    HIPDNN_FE_LOG_WARN("Failed to finalize active plan (engine "
                                       << plan.engineId << "): " << finalizeErr.get_message()
                                       << "; trying the other ranked plans");
                }
                else
                {
                    HIPDNN_FE_LOG_WARN("Failed to finalize plan index "
                                       << i << " (engine " << plan.engineId
                                       << "): " << finalizeErr.get_message() << "; skipping");
                }
                appendFailure(failures, plan.engineId, finalizeErr.get_message());
                return {ErrorCode::OK, ""};
            }

            if(!rejection.empty())
            {
                appendFailure(failures, plan.engineId, rejection);
                return {ErrorCode::OK, ""};
            }

            built = true;
            return {ErrorCode::OK, ""};
        };

        bool built = false;
        HIPDNN_CHECK_ERROR(tryPlan(_activePlanIndex, built));
        if(built)
        {
            setActivePlanState(_activePlanIndex, detail::ActivePlanFinalization::FINALIZED);
            return {ErrorCode::OK, ""};
        }

        for(size_t i = 0; i < _compiledPlans.size(); ++i)
        {
            if(i == _activePlanIndex)
            {
                continue;
            }

            HIPDNN_CHECK_ERROR(tryPlan(i, built));
            if(built)
            {
                HIPDNN_FE_LOG_INFO("Falling back to plan index "
                                   << i << " (engine " << _compiledPlans[i].engineId << ")");
                setActivePlanState(i, detail::ActivePlanFinalization::FINALIZED);
                return {ErrorCode::OK, ""};
            }
        }

        return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                "Failed to finalize any execution plan (policy=HEURISTICS_CHOICE): " + failures};
    }

    /**
     * @brief Build the complete graph and create execution plans
     *
     * This is the main method to prepare a graph for execution. It performs:
     * 1. Graph validation
     * 2. Operation graph building
     * 3. Execution plan creation
     * 4. Execution plan support verification
     * 5. Plan finalization
     *
     * @note This method does not allow setting engine knobs. If you need
     * to configure knobs, use get_ranked_engine_ids(), get_knobs_for_engine(),
     * and create_execution_plan_ext() instead.
     *
     * @note The engine filters (deselect_engines(), the note filters,
     * deselect_workspace_greater_than()) persist across this call: filters set before it apply
     * to the plans it creates and builds.
     *
     * @code{.cpp}
     * hipdnnHandle_t handle;
     * hipdnnCreate(&handle);
     * Error err = graph.build(handle);
     * if(err.is_bad()) { handleError(); }
     * @endcode
     *
     * @param handle The hipDNN handle
     * @param modes Heuristic modes for engine selection
     * @param policy Build plan policy: HEURISTICS_CHOICE compiles the active plan
     *        (the preferred engine's plan when it is among the ranked candidates,
     *        otherwise the top-ranked plan) and, if that plan fails to finalize for
     *        any reason, tries the other ranked plans in order. See build_plans()
     *        for the details. ALL compiles every engine config
     * @param do_multithreaded_builds Reserved for future use
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE /
     *         ErrorCode::ATTRIBUTE_NOT_SET / ErrorCode::HIPDNN_BACKEND_ERROR /
     *         ErrorCode::GRAPH_NOT_SUPPORTED (when no engine has an applicable
     *         solution on the current device) /
     *         ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED (under HEURISTICS_CHOICE when no
     *         plan is built, or under ALL with a filter set and no active plan) or
     *         ErrorCode::HIPDNN_BACKEND_ERROR (under ALL with no filter set and no active
     *         plan) on failure. Call get_message() for the specific failure reason.
     */
    // NOLINTBEGIN(readability-identifier-naming)
    Error build(hipdnnHandle_t handle,
                const std::vector<HeuristicMode>& modes = {HeuristicMode::A},
                BuildPlanPolicy policy = BuildPlanPolicy::HEURISTICS_CHOICE,
                [[maybe_unused]] bool do_multithreaded_builds = false)
    // NOLINTEND(readability-identifier-naming)
    {
        if(!_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cannot call build() after add_engine_*(). "
                    "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        const auto graphName
            = graph_attributes.get_name().empty() ? "unnamed" : graph_attributes.get_name();
        HIPDNN_FE_LOG_INFO("BUILD with handle for graph '"
                           << graphName << "', policy: " << static_cast<int>(policy)
                           << ", modes count: " << modes.size());

        HIPDNN_CHECK_ERROR(build_operation_graph(handle));

        HIPDNN_CHECK_ERROR(create_execution_plans(modes));

        HIPDNN_CHECK_ERROR(check_support());
        HIPDNN_CHECK_ERROR(build_plans(policy));

        HIPDNN_FE_LOG_INFO("BUILD ALL OK for graph " << graphName);
        return {ErrorCode::OK, ""};
    }

    // --- Autotune: Engine Discovery ---

    /**
     * @brief Query available engine configurations for this graph
     *
     * Queries the backend for all engines applicable to this graph and returns
     * rich metadata about each engine, including available knobs, workspace
     * requirements, and whether the engine supports exhaustive cache priming.
     *
     * The returned list may include engines not supported on the current
     * hardware. Hardware applicability is checked at compile time inside
     * autotune(), where engines that fail to compile are skipped with a
     * warning (see section 6.2.4 in the Autotune RFC).
     *
     * Requires build_operation_graph() to have been called first.
     *
     * @param handle Handle the engine-name query goes through. A null handle skips
     *               the query, leaving EngineConfigInfo::engineName resolved from the
     *               built-in registry alone.
     * @param[out] configs Output vector of EngineConfigInfo structs
     * @param modes Heuristic modes for engine ranking
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE
     *         if the graph has not been built.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_engine_configs(hipdnnHandle_t handle,
                             std::vector<EngineConfigInfo>& configs,
                             const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        configs.clear();

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built. Call build_operation_graph() first."};
        }

        std::vector<std::unique_ptr<detail::ScopedHipdnnBackendDescriptor>> engineConfigDescs;
        std::vector<int64_t> engineIds;
        HIPDNN_CHECK_ERROR(detail::getEngineConfigsForModes(
            engineConfigDescs, engineIds, _graphDesc->get(), modes, _rankingMetric));

        configs.reserve(engineIds.size());
        for(size_t i = 0; i < engineIds.size(); ++i)
        {
            EngineConfigInfo info;
            info.engineId = engineIds[i];

            // Resolve engine name with hex fallback for unknown engines
            info.engineName = engineNameFor(handle, engineIds[i]);

            // Get knobs for this engine (failure is non-fatal; info.knobs stays empty)
            const auto knobErr = get_knobs_for_engine(engineIds[i], info.knobs);
            if(knobErr.is_bad())
            {
                HIPDNN_FE_LOG_WARN("Failed to get knobs for engine " << engineIds[i]);
            }

            // Check for benchmarking knob (supportsExhaustive)
            info.supportsExhaustive = autotune::detail::knobsSupportExhaustive(info.knobs);

            // Query workspace size from finalized engine config descriptor
            int64_t wsSize = 0;
            const auto wsStatus
                = detail::hipdnnBackend()->backendGetAttribute(engineConfigDescs[i]->get(),
                                                               HIPDNN_ATTR_ENGINECFG_WORKSPACE_SIZE,
                                                               HIPDNN_TYPE_INT64,
                                                               1,
                                                               nullptr,
                                                               &wsSize);
            if(wsStatus == HIPDNN_STATUS_SUCCESS)
            {
                info.estimatedWorkspaceSize = wsSize;
            }
            if(info.supportsExhaustive)
            {
                info.estimatedWorkspaceSize = std::max(
                    info.estimatedWorkspaceSize, queryBenchmarkingWorkspaceSize(engineIds[i]));
            }

            configs.push_back(std::move(info));
        }

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Query available engine configurations without a handle
     *
     * The legacy form of get_engine_configs(). Identical except that
     * EngineConfigInfo::engineName comes from the built-in registry, with a
     * hexadecimal fallback, and so misses plugin-supplied names. Pass a handle to
     * the overload above to reach those.
     *
     * @param[out] configs Output vector of EngineConfigInfo structs
     * @param modes Heuristic modes for engine ranking
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE
     *         if the graph has not been built.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_engine_configs(std::vector<EngineConfigInfo>& configs,
                             const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        return get_engine_configs(nullptr, configs, modes);
    }

    // --- Autotune: Plan Spec Collection ---

    /**
     * @brief Add multiple engine configs as plan specs for autotuning
     *
     * Takes a vector of EngineConfigInfo (from get_engine_configs()) and
     * creates a plan spec for each engine using its default knob settings.
     * Duplicates are silently skipped.
     *
     * @param configs Engine configurations to add (must not be empty)
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if configs is empty
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_engine_configs(const std::vector<EngineConfigInfo>& configs)
    {
        HIPDNN_CHECK_ERROR(checkAddEnginePreConditions("add_engine_configs()"));

        if(configs.empty())
        {
            return {ErrorCode::INVALID_VALUE, "Input list is empty"};
        }

        for(const auto& config : configs)
        {
            autotune::detail::PlanSpec spec;
            spec.engineId = config.engineId;
            spec.workspaceSize = config.estimatedWorkspaceSize;
            spec.supportsExhaustive = config.supportsExhaustive;
            // Default knob settings (empty - engine uses its defaults)

            addPlanSpecIfUnique(spec);
        }
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Add a single engine with specific knob settings as a plan spec
     *
     * Validates that the engine exists for this graph. The global.benchmarking
     * knob is stripped if present (it is managed exclusively by autotune()).
     *
     * @param engineId The engine to add
     * @param knobSettings Knob settings to apply
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if the
     *         engine is not valid for this graph
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_engine(int64_t engineId, const std::vector<KnobSetting>& knobSettings = {})
    {
        HIPDNN_CHECK_ERROR(checkAddEnginePreConditions("add_engine()"));

        // Validate engine exists for this graph by querying knobs
        std::vector<Knob> knobs;
        const auto engineErr = get_knobs_for_engine(engineId, knobs);
        if(engineErr.is_bad())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Engine ID " + std::to_string(engineId)
                        + " is not valid for this graph: " + engineErr.get_message()};
        }

        autotune::detail::PlanSpec spec;
        spec.engineId = engineId;
        spec.supportsExhaustive = autotune::detail::knobsSupportExhaustive(knobs);

        // Strip global.benchmarking knob, copy remaining settings
        spec.knobSettings = autotune::detail::stripBenchmarkingKnob(knobSettings, "add_engine()");

        // Validate knob settings against engine's available knobs
        HIPDNN_CHECK_ERROR(validateKnobSettingsStrict(spec.knobSettings, engineId));

        // Query workspace size
        spec.workspaceSize = estimateEngineWorkspaceSize(engineId, spec.supportsExhaustive);

        addPlanSpecIfUnique(spec);
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Add multiple engines with default knob settings
     *
     * Convenience method that loops over the provided engine IDs and calls
     * add_engine(id) for each one. Stops on the first error and returns it.
     *
     * @param engineIds Engine IDs to add (each uses default knob settings)
     * @return ErrorCode::OK on success, or the first error encountered
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_engines(const std::vector<int64_t>& engineIds)
    {
        if(!_compiledPlans.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cannot call add_engines() after create_execution_plans()/build(). "
                    "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        if(engineIds.empty())
        {
            return {ErrorCode::INVALID_VALUE, "add_engines() requires at least one engine ID."};
        }

        if(!hasReadyGraphDesc())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has not been built. Call build_operation_graph() first."};
        }

        for(const auto& id : engineIds)
        {
            auto err = add_engine(id);
            if(err.is_bad())
            {
                return err;
            }
        }
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Add multiple engine variants with explicit knob settings
     *
     * Each EngineVariant becomes one plan spec. Engines that are not valid
     * for this graph are silently skipped (batch operation semantics).
     *
     * @param variants Engine variants to add (must not be empty)
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if variants is empty
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_engine_variants(const std::vector<EngineVariant>& variants)
    {
        HIPDNN_CHECK_ERROR(checkAddEnginePreConditions("add_engine_variants()"));

        if(variants.empty())
        {
            return {ErrorCode::INVALID_VALUE, "Input list is empty"};
        }

        for(const auto& variant : variants)
        {
            // Skip engines that don't work for this graph (batch semantics)
            std::vector<Knob> knobs;
            const auto err = get_knobs_for_engine(variant.engineId, knobs);
            if(err.is_bad())
            {
                HIPDNN_FE_LOG_WARN("Skipping engine " << variant.engineId
                                                      << " in add_engine_variants(): not valid "
                                                         "for this graph");
                continue;
            }

            autotune::detail::PlanSpec spec;
            spec.engineId = variant.engineId;
            spec.supportsExhaustive = autotune::detail::knobsSupportExhaustive(knobs);

            // Convert map-based knob settings to vector, stripping benchmarking knob
            std::vector<KnobSetting> variantSettings;
            variantSettings.reserve(variant.knobSettings.size());
            for(const auto& [knobId, value] : variant.knobSettings)
            {
                variantSettings.emplace_back(knobId, value);
            }
            spec.knobSettings
                = autotune::detail::stripBenchmarkingKnob(variantSettings, "add_engine_variants()");

            // Validate knob settings - return hard error for invalid knobs
            const auto knobErr = validateKnobSettingsStrict(spec.knobSettings, variant.engineId);
            if(knobErr.is_bad())
            {
                return {ErrorCode::INVALID_VALUE,
                        "Engine " + std::to_string(variant.engineId)
                            + " in add_engine_variants(): " + knobErr.get_message()};
            }

            spec.workspaceSize
                = estimateEngineWorkspaceSize(variant.engineId, spec.supportsExhaustive);
            addPlanSpecIfUnique(spec);
        }
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Add plan specs from a Cartesian product sweep of knob values
     *
     * Expands each sweep spec into individual plan specs via Cartesian product
     * of the knob axes, merging with fixed settings. Engine must be valid
     * for this graph.
     *
     * @param specs Sweep specifications (one per engine to sweep)
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if the
     *         input is empty or a Cartesian product exceeds safety limits
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_engine_sweep(const std::vector<EngineSweepSpec>& specs)
    {
        HIPDNN_CHECK_ERROR(checkAddEnginePreConditions("add_engine_sweep()"));

        if(specs.empty())
        {
            return {ErrorCode::INVALID_VALUE, "Input list is empty"};
        }

        for(const auto& sweepSpec : specs)
        {
            // Validate engine
            std::vector<Knob> knobs;
            const auto validateErr = get_knobs_for_engine(sweepSpec.engineId, knobs);
            if(validateErr.is_bad())
            {
                HIPDNN_FE_LOG_WARN("Skipping engine " << sweepSpec.engineId
                                                      << " in add_engine_sweep(): not valid "
                                                         "for this graph");
                continue;
            }

            // Validate sweep axes and fixed settings against engine's available knobs
            std::unordered_map<KnobType_t, Knob> knobLookup;
            HIPDNN_CHECK_ERROR(get_knob_lookup_for_engine(sweepSpec.engineId, knobLookup));
            HIPDNN_CHECK_ERROR(autotune::detail::validateSweepSpec(sweepSpec, knobLookup));

            // Strip benchmarking knob axis before Cartesian product to avoid
            // inflating combinations that would be deduplicated later.
            std::vector<KnobSweepAxis> filteredAxes;
            filteredAxes.reserve(sweepSpec.axes.size());
            for(const auto& axis : sweepSpec.axes)
            {
                if(axis.knobId == autotune::detail::BENCHMARKING_KNOB_NAME)
                {
                    continue; // Already logged during validation above
                }
                if(axis.values.empty())
                {
                    // empty-values axis: knob takes engine default (warned in validateSweepSpec)
                    continue;
                }
                filteredAxes.push_back(axis);
            }

            // Strip benchmarking knob from fixed settings to avoid duplicate
            // warnings in the per-combination loop below.
            std::vector<KnobSetting> filteredFixedSettings;
            filteredFixedSettings.reserve(sweepSpec.fixedSettings.size());
            for(const auto& [knobId, value] : sweepSpec.fixedSettings)
            {
                if(knobId == autotune::detail::BENCHMARKING_KNOB_NAME)
                {
                    continue; // Already logged during validation above
                }
                filteredFixedSettings.emplace_back(knobId, value);
            }

            // Compute Cartesian product from filtered axes (benchmarking axis excluded)
            std::vector<std::vector<KnobSetting>> combinations;
            HIPDNN_CHECK_ERROR(
                autotune::detail::computeCartesianProduct(filteredAxes, combinations));

            const bool engineSupportsExhaustive = autotune::detail::knobsSupportExhaustive(knobs);

            // Query workspace once per engine (shared across all knob combinations)
            const int64_t engineWsSize
                = estimateEngineWorkspaceSize(sweepSpec.engineId, engineSupportsExhaustive);

            // For each combination, merge with fixed settings and add as a plan spec
            for(auto& combo : combinations)
            {
                autotune::detail::PlanSpec spec;
                spec.engineId = sweepSpec.engineId;
                spec.workspaceSize = engineWsSize;
                spec.supportsExhaustive = engineSupportsExhaustive;

                // Seed with pre-filtered fixed settings (swept settings appended below)
                spec.knobSettings = filteredFixedSettings;

                // Add swept settings from pre-filtered axes
                for(auto& setting : combo)
                {
                    spec.knobSettings.push_back(std::move(setting));
                }

                addPlanSpecIfUnique(spec);
            }
        }

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Add all available engines with default knob settings
     *
     * Convenience method that calls get_engine_configs() followed by
     * add_engine_configs(). Equivalent to discovering all engines and
     * adding them all for autotuning.
     *
     * @param modes Heuristic modes for engine ranking
     * @return ErrorCode::OK on success
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error add_all_engines(const std::vector<HeuristicMode>& modes = {HeuristicMode::A})
    {
        if(!_compiledPlans.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Cannot call add_all_engines() after create_execution_plans()/build(). "
                    "The plan-spec path and compiled-plan path are mutually exclusive."};
        }

        std::vector<EngineConfigInfo> configs;
        HIPDNN_CHECK_ERROR(get_engine_configs(nullptr, configs, modes));
        return add_engine_configs(configs);
    }

    // --- Autotune: Workspace Query ---

    /**
     * @brief Get the estimated maximum workspace size across all collected plan specs
     *
     * Iterates the plan specs added by add_engine_*() calls and returns
     * the maximum workspace requirement. For an engine that exposes the
     * benchmarking knob, the requirement covers its EXHAUSTIVE priming
     * configuration. Use this to allocate workspace before calling autotune().
     *
     * @param[out] maxSize Maximum workspace size in bytes
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if no plan specs
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_estimated_max_workspace_size(int64_t& maxSize) const
    {
        maxSize = 0;
        if(_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "No plan specs have been added. Call add_engine_*() or "
                    "add_engine_sweep() before querying workspace size."};
        }
        for(const auto& spec : _planSpecs)
        {
            maxSize = std::max(maxSize, spec.workspaceSize);
        }
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Autotune the graph to find the fastest engine configuration
     *
     * Benchmarks execution plans from one of two sources:
     * - Plan specs from add_engine_*() calls (plan-spec path)
     * - Pre-compiled plans from build_plans(BuildPlanPolicy::ALL) (compiled-plan path)
     *
     * The data source is auto-detected. If neither path has candidates,
     * an error is returned.
     *
     * Ranks plans by performance and sets the winner as the active plan.
     * Optionally persists results to a JSON config file.
     *
     * The winner executes last, after every timed pass, and this call waits for that run to
     * finish. On success the caller's output buffers therefore hold the winner's output,
     * unless the graph writes one of its own inputs: every run then reads what the previous
     * one wrote. A failure of that final run, including a device fault, is returned as the
     * error of this call; the winner then stays the active plan, no results are persisted,
     * and @c results is not filled.
     *
     * Requires build_operation_graph() and at least one add_engine_*() call
     * or a prior build_plans(BuildPlanPolicy::ALL) call.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory
     * @param config Autotuning configuration (mode, strategy, iterations, etc.)
     * @param storageConfig File output parameters (empty filePath = no file output)
     * @param[out] results Per-engine benchmarking results (optional)
     * @return ErrorCode::OK on success
     *
     * @code{.cpp}
     * // Workflow 2: Compiled-plan path (cuDNN drop-in)
     * graph.build_operation_graph(handle);
     * graph.create_execution_plans({hipdnn::HeurMode::A});
     * graph.build_plans(BuildPlanPolicy::ALL);
     * AutotuneConfig config;
     * std::vector<AutotuneResult> results;
     * graph.autotune(handle, variantPack, workspace, config, {}, &results);
     * @endcode
     */
    Error autotune(hipdnnHandle_t handle,
                   const std::unordered_map<int64_t, void*>& variantPack,
                   void* workspace,
                   const AutotuneConfig& config = {},
                   const AutotuneStorageConfig& storageConfig = {},
                   std::vector<AutotuneResult>* results = nullptr)
    {
        if(!_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "This autotune() overload is for the compiled-plan path only. "
                    "Plan specs exist on this graph (added via add_engine_*()). "
                    "Use the autotune() overload that accepts a workspaceSize parameter."};
        }
        return autotuneImpl(handle, variantPack, workspace, -1, config, storageConfig, results);
    }

    /**
     * @brief Autotune overload using tensor handle-based variant pack
     *
     * Convenience overload that converts the tensor-to-pointer map to
     * a UID-based variant pack before calling the primary autotune().
     */
    Error autotune(hipdnnHandle_t handle,
                   const std::unordered_map<std::shared_ptr<TensorAttributes>, void*>& tensorLookup,
                   void* workspace,
                   const AutotuneConfig& config = {},
                   const AutotuneStorageConfig& storageConfig = {},
                   std::vector<AutotuneResult>* results = nullptr)
    {
        if(!_planSpecs.empty())
        {
            return {ErrorCode::INVALID_VALUE,
                    "This autotune() overload is for the compiled-plan path only. "
                    "Plan specs exist on this graph (added via add_engine_*()). "
                    "Use the autotune() overload that accepts a workspaceSize parameter."};
        }
        std::unordered_map<int64_t, void*> variantPack;
        HIPDNN_CHECK_ERROR(detail::tensorLookupToVariantPack(tensorLookup, variantPack));
        return autotune(handle, variantPack, workspace, config, storageConfig, results);
    }

    // --- Autotune: General overloads (workspace-limited) ---
    // These overloads accept an explicit workspaceSize parameter that acts
    // as a runtime ceiling on plan benchmarking. Plans whose compiled
    // workspace exceeds this limit are skipped and reported as failed in
    // the results vector. This is distinct from deselect_workspace_greater_than(),
    // which stores a persistent threshold judged by check_support(), build_plans(),
    // build_plan_at_index() and autotune().
    //
    // General overloads intentionally omit the tensor-lookup convenience
    // overloads present in compiled-plan and cuDNN-compatibility overloads:
    // users who manage workspace limits are typically in the UID-based API
    // path. The tensor-lookup overload below exists solely because cuDNN
    // provides it.

    /**
     * @brief Autotune with a workspace size limit (UID-based variant pack)
     *
     * Filters plans whose compiled workspace exceeds @c workspaceSize
     * before benchmarking. Filtered plans appear in @c results (if requested)
     * with succeeded=false and an explanatory errorMessage.
     *
     * As with the overload above, the winner executes last and this call waits for it, so on
     * success the caller's output buffers hold the winner's output unless the graph writes
     * one of its own inputs; a failure of that final run is returned.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory
     * @param workspaceSize Maximum allowed workspace size in bytes
     * @param config Autotuning configuration
     * @param storageConfig File output parameters
     * @param[out] results Per-engine benchmarking results (optional)
     * @return ErrorCode::OK on success
     *
     * @code{.cpp}
     * // Workflow 1: Plan-spec path (add_engine_*() -> autotune)
     * graph.build_operation_graph(handle);
     * graph.add_all_engines();
     * int64_t maxWs;
     * graph.get_estimated_max_workspace_size(maxWs);
     * void* workspace;
     * hipMalloc(&workspace, maxWs);
     *
     * AutotuneConfig config;
     * config.mode = TuneMode::EXHAUSTIVE;
     * std::vector<AutotuneResult> results;
     * graph.autotune(handle, variantPack, workspace, maxWs, config, {}, &results);
     * @endcode
     */
    Error autotune(hipdnnHandle_t handle,
                   const std::unordered_map<int64_t, void*>& variantPack,
                   void* workspace,
                   int64_t workspaceSize,
                   const AutotuneConfig& config = {},
                   const AutotuneStorageConfig& storageConfig = {},
                   std::vector<AutotuneResult>* results = nullptr)
    {
        if(workspaceSize < 0)
        {
            return {ErrorCode::INVALID_VALUE,
                    "workspaceSize must be >= 0 for the workspace-limited autotune overload. "
                    "Use the overload without workspaceSize for unlimited workspace."};
        }
        return autotuneImpl(
            handle, variantPack, workspace, workspaceSize, config, storageConfig, results);
    }

    /**
     * @brief Autotune with a workspace size limit (tensor-attribute variant pack)
     *
     * Convenience overload that converts the tensor-to-pointer map to
     * a UID-based variant pack before calling the workspace-limited autotune.
     */
    Error autotune(hipdnnHandle_t handle,
                   const std::unordered_map<std::shared_ptr<TensorAttributes>, void*>& tensorLookup,
                   void* workspace,
                   int64_t workspaceSize,
                   const AutotuneConfig& config = {},
                   const AutotuneStorageConfig& storageConfig = {},
                   std::vector<AutotuneResult>* results = nullptr)
    {
        if(workspaceSize < 0)
        {
            return {ErrorCode::INVALID_VALUE,
                    "workspaceSize must be >= 0 for the workspace-limited autotune overload. "
                    "Use the overload without workspaceSize for unlimited workspace."};
        }
        std::unordered_map<int64_t, void*> variantPack;
        HIPDNN_CHECK_ERROR(detail::tensorLookupToVariantPack(tensorLookup, variantPack));
        return autotune(
            handle, variantPack, workspace, workspaceSize, config, storageConfig, results);
    }

    // --- Autotune: exhaustive-sweep entry point ---

    /**
     * @brief Benchmarks every candidate engine for this graph and caches the measured
     *        ranking.
     *
     * Compiles and times every plan spec added via add_engine_configs(),
     * add_all_engines(), or add_engine(), ranks the engines by measured speed, and writes
     * that order to the exact-match autotune cache. Takes no sweep/variant argument:
     * populate candidates before calling.
     *
     * Run this once per graph: every later run of the same graph on the same device
     * inherits the measured order. The record is keyed on the graph and device only --
     * not on knobs, filters, or the workspace budget -- and every later run of that graph
     * consults it however that run is configured. A record is sound only if the sweep
     * that produced it measured every engine a later run could see.
     *
     * @par Requirements for a ranking to be persisted
     * @parblock
     * **One candidate per engine, no knob variants.** Populate candidates with
     * add_engine_configs(), add_all_engines(), or add_engine() with no knob settings.
     * A record stores engine ids, so several plan specs for one engine (from
     * add_engine_sweep(), add_engine_variants(), or repeated add_engine() calls with
     * different knobs) collapse to one id: the engine's best-ranked variant wins. The
     * order stays well-formed, but the knob settings that produced the winning time are
     * not recorded, so a later run ranks that engine first and then runs it with default
     * knobs. To tune knobs, use autotune(), which keeps the winning settings on the
     * active plan.
     *
     * **No filtering, and a workspace large enough for every candidate.** Leave
     * @c config.engineIdFilter empty, apply no deselect_engines(), select_numeric_notes(),
     * deselect_numeric_notes(), select_behavior_notes(), deselect_behavior_notes() or
     * deselect_workspace_greater_than() filter, and pass a @c workspaceSize at least as
     * large as get_autotune_workspace_size() reports. Each of these can hold an applicable
     * engine out of the timing loop while leaving it a live candidate for a later
     * unrestricted run -- an engine the ranking never measured. Rather than persist an
     * unusable record, this call declines the write and reports
     * AutotuneCacheWriteOutcome::NOT_ATTEMPTED_PARTIAL_SWEEP. The sweep still runs and
     * @p results is still populated; only the cache write is skipped.
     * @endparblock
     *
     * Two @c config fields are locked, because they are what makes this an exhaustive
     * sweep that populates the cache rather than an ordinary tune: @c mode
     * (TuneMode::EXHAUSTIVE) and @c primingFailurePolicy
     * (PrimingFailurePolicy::BENCHMARK_UNPRIMED). Without the latter, one engine failing
     * to prime would abandon the sweep and persist nothing, so a single broken plugin
     * would deny a ranking for every graph on the machine. Caller-supplied values for
     * both are ignored.
     *
     * Every other @c config field is honoured, including @c strategy, @c timedIterations,
     * @c warmupIterations, @c engineIdFilter, and @c rankingFn. A default-constructed
     * @c config performs a complete sweep. Note that @c engineIdFilter is honoured but
     * suppresses the cache write, per the requirements above.
     *
     * An engine that failed to prime is still benchmarked, but without its internal caches
     * warmed, so it can rank below a slower engine that primed successfully. Per-result
     * @c ranExhaustive reports which engines were primed.
     *
     * More iterations improve the odds that the genuinely fastest engine ranks first.
     * Engines whose true times differ by a wide margin separate reliably at any count;
     * engines within a few percent of each other need substantially more iterations,
     * because each measurement carries run-to-run jitter of a similar size. Which field
     * controls this depends on @c config.strategy: @c timedIterations is the exact count
     * per candidate under AutotuneStrategy::FIXED_AVERAGE, and is unused under the default
     * AutotuneStrategy::RUN_UNTIL_STABLE, which runs until the trailing-window variation
     * falls below @c stabilityThreshold or @c maxIterations is reached.
     *
     * Engines that were measured and failed, and engines that could not be compiled or
     * finalized, are ranked after the successful ones. Both recur on every run of this
     * graph, so recording them keeps a permanently broken engine from making later
     * lookups reject the entry. A cache-write failure is logged and does not fail this
     * call.
     *
     * The winner executes last and this call waits for it, so on success the caller's output
     * buffers hold the winner's output unless the graph writes one of its own inputs. A
     * failure of that final run is returned, and nothing is cached.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory
     * @param workspaceSize Maximum allowed workspace size in bytes
     * @param config Autotuning configuration; see above for the fields this call sets, for
     *        @c timedIterations, and for @c rankingFn, which it defaults but does not
     *        override
     * @param storageConfig File output parameters (empty filePath = no file output)
     * @param[out] results Per-engine benchmarking results (optional)
     * @param[out] cacheWriteOutcome This run's exact-match cache write outcome (optional)
     * @return ErrorCode::OK on success
     */
    Error autotuneExhaustiveSweep(hipdnnHandle_t handle,
                                  const std::unordered_map<int64_t, void*>& variantPack,
                                  void* workspace,
                                  int64_t workspaceSize,
                                  AutotuneConfig config = {},
                                  const AutotuneStorageConfig& storageConfig = {},
                                  std::vector<AutotuneResult>* results = nullptr,
                                  AutotuneCacheWriteOutcome* cacheWriteOutcome = nullptr)
    {
        if(workspaceSize < 0)
        {
            return {ErrorCode::INVALID_VALUE,
                    "workspaceSize must be >= 0 for autotuneExhaustiveSweep()."};
        }
        // mode and primingFailurePolicy are locked, rankingFn is defaulted, and every other
        // field is left as the caller set it. See sweepConfigFrom().
        config = autotune::detail::sweepConfigFrom(std::move(config));

        std::vector<AutotuneResult> localResults;
        std::vector<AutotuneResult>& resultsOut = results != nullptr ? *results : localResults;

        HIPDNN_CHECK_ERROR(autotuneImpl(
            handle, variantPack, workspace, workspaceSize, config, storageConfig, &resultsOut));

        // What to persist, and whether persisting it is sound. sweepRecordPlanFrom()
        // documents the rules.
        const auto recordPlan = autotune::detail::sweepRecordPlanFrom(resultsOut);
        const std::vector<int64_t>& order = recordPlan.order;

        const auto succeededCount = static_cast<size_t>(
            std::count_if(resultsOut.begin(), resultsOut.end(), [](const AutotuneResult& r) {
                return r.succeeded;
            }));

        AutotuneCacheWriteOutcome outcome
            = AutotuneCacheWriteOutcome::NOT_ATTEMPTED_NO_SUCCESSFUL_ENGINE;

        if(!recordPlan.persistable)
        {
            outcome = AutotuneCacheWriteOutcome::NOT_ATTEMPTED_PARTIAL_SWEEP;
            HIPDNN_FE_LOG_INFO(
                "autotuneExhaustiveSweep: at least one applicable engine was excluded by a "
                "caller filter or the workspace budget, so this sweep does not cover the "
                "engine set a later lookup will see; declining to persist a ranking. Re-run "
                "without engineIdFilter/deselect filters and with a workspace large enough "
                "for every candidate to populate the cache.");
        }
        // Gated on a real winner, not on `order` being non-empty: a sweep in which every engine
        // was measured and failed produces a non-empty order of nothing but failures, and
        // caching that would serve a ranking with no usable entry in it.
        else if(succeededCount > 0)
        {
            if(hasValidGraphDesc())
            {
                hipdnnAutotuneCacheWriteOutcome_ext_t backendOutcome
                    = HIPDNN_AUTOTUNE_CACHE_WRITE_WRITTEN;
                const auto status = detail::hipdnnBackend()->writeEngineRankingResultsExt(
                    handle, _graphDesc->get(), order.data(), order.size(), &backendOutcome);
                if(status != HIPDNN_STATUS_SUCCESS)
                {
                    HIPDNN_FE_LOG_WARN(
                        "autotuneExhaustiveSweep: failed to write engine ranking to the "
                        "exact-match cache (backend status "
                        << static_cast<int>(status) << ")");
                    outcome = AutotuneCacheWriteOutcome::DECLINED_UNKEYABLE;
                }
                else if(backendOutcome == HIPDNN_AUTOTUNE_CACHE_WRITE_WRITTEN)
                {
                    outcome = AutotuneCacheWriteOutcome::WRITTEN;
                }
                else if(backendOutcome == HIPDNN_AUTOTUNE_CACHE_WRITE_DECLINED_DISABLED)
                {
                    outcome = AutotuneCacheWriteOutcome::DECLINED_DISABLED;
                }
                else if(backendOutcome == HIPDNN_AUTOTUNE_CACHE_WRITE_UNCHANGED)
                {
                    outcome = AutotuneCacheWriteOutcome::UNCHANGED;
                }
                else
                {
                    // Covers the UNKEYABLE_OR_UNFINALIZED and NO_ENGINES backend values,
                    // plus any future value this frontend predates.
                    outcome = AutotuneCacheWriteOutcome::DECLINED_UNKEYABLE;
                }
            }
            else
            {
                outcome = AutotuneCacheWriteOutcome::DECLINED_UNKEYABLE;
            }
        }

        if(cacheWriteOutcome != nullptr)
        {
            *cacheWriteOutcome = outcome;
        }

        return {ErrorCode::OK, ""};
    }

    // --- Autotune: cuDNN-compatibility overloads ---

    /**
     * @brief cuDNN-compatible autotune overload (UID-based variant pack)
     *
     * Forwards to the primary (compiled-plan) autotune with default configs.
     * The @c user_impl parameter is accepted for cuDNN API compatibility
     * but is ignored. The variant pack is accepted as a non-const reference
     * to match the cuDNN signature; it is forwarded as const.
     *
     * This overload is intended for the compiled-plan path (callers used
     * create_execution_plans() + build_plans() before calling).
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory
     * @param user_impl Ignored (cuDNN compatibility)
     * @return ErrorCode::OK on success
     */
    Error autotune(hipdnnHandle_t handle,
                   std::unordered_map<int64_t, void*>& variantPack,
                   void* workspace,
                   [[maybe_unused]] void* userImpl = nullptr)
    {
        const auto& constPack = variantPack;
        return autotune(handle, constPack, workspace);
    }

    /**
     * @brief cuDNN-compatible autotune overload (tensor-attribute variant pack)
     *
     * Forwards to the compiled-plan tensor-attribute autotune with default configs.
     * The @c user_impl parameter is accepted for cuDNN API compatibility
     * but is ignored. The tensor lookup is accepted as a non-const reference
     * to match the cuDNN signature; it is forwarded as const.
     *
     * @param handle The hipDNN handle
     * @param tensorLookup Map from tensor attributes to device memory pointers
     * @param workspace Pointer to workspace memory
     * @param user_impl Ignored (cuDNN compatibility)
     * @return ErrorCode::OK on success
     */
    Error autotune(hipdnnHandle_t handle,
                   std::unordered_map<std::shared_ptr<TensorAttributes>, void*>& tensorLookup,
                   void* workspace,
                   [[maybe_unused]] void* userImpl = nullptr)
    {
        const auto& constLookup = tensorLookup;
        return autotune(handle, constLookup, workspace);
    }

    // NOLINTBEGIN(readability-identifier-naming)

    /**
     * @brief Get the number of compiled execution plans
     *
     * Returns the total number of entries in the compiled plan vector.
     * Call after create_execution_plans() + build_plans(ALL) to determine
     * how many candidate plans are available for autotuning or manual
     * iteration.
     *
     * @return Number of compiled plans (may include entries that failed compilation)
     */
    int64_t get_execution_plan_count() const
    {
        return static_cast<int64_t>(_compiledPlans.size());
    }

    /**
     * @brief Execute the graph using the plan at a specific index
     *
     * Runs a single execution using the plan at plan_index. Returns an error
     * (rather than aborting) when the plan is invalid or uncompiled, allowing
     * the caller to skip it and continue iterating  -  matching the cuDNN
     * sample autotune-loop pattern.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory (can be nullptr if size is 0)
     * @param plan_index Zero-based index into the compiled plan vector
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if the index
     *         is out of bounds or the plan at that index has no valid execution
     *         plan descriptor, or ErrorCode::HIPDNN_BACKEND_ERROR on backend
     *         failure.
     */
    Error execute_plan_at_index(hipdnnHandle_t handle,
                                const std::unordered_map<int64_t, void*>& variantPack,
                                void* workspace,
                                int64_t plan_index) const
    {
        if(plan_index < 0 || static_cast<size_t>(plan_index) >= _compiledPlans.size())
        {
            return {ErrorCode::INVALID_VALUE,
                    "plan_index " + std::to_string(plan_index) + " is out of bounds (have "
                        + std::to_string(_compiledPlans.size()) + " plans)."};
        }

        const auto& plan = _compiledPlans[static_cast<size_t>(plan_index)];

        if(plan.barred)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Plan at index " + std::to_string(plan_index)
                        + " is barred and cannot be executed."};
        }

        if(!plan.executionPlanDesc || !plan.executionPlanDesc->valid())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Plan at index " + std::to_string(plan_index)
                        + " has no valid execution plan descriptor."};
        }

        const auto variantPackDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if(!variantPackDesc || !variantPackDesc->valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Failed to create variant pack descriptor."};
        }

        HIPDNN_CHECK_ERROR(
            detail::populateBaseVariantPackDescriptor(*variantPackDesc, variantPack, workspace));

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(variantPackDesc->get()),
            "Failed to finalize variant pack descriptor");

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendExecute(
                handle, plan.executionPlanDesc->get(), variantPackDesc->get()),
            "Execute failed for plan at index " + std::to_string(plan_index) + ".");

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Get the cached workspace size for a plan at a specific index
     *
     * Returns the workspace size cached during build_plans(ALL). Does not
     * query the backend -- the value is purely from the cache.
     *
     * @param plan_index Zero-based index into the compiled plan vector
     * @return Workspace size in bytes, or -1 if plan_index is out of bounds
     *         or the plan was not successfully compiled
     */
    int64_t get_workspace_size_plan_at_index(int64_t plan_index) const
    {
        if(plan_index < 0 || static_cast<size_t>(plan_index) >= _compiledPlans.size())
        {
            return -1;
        }
        return _compiledPlans[static_cast<size_t>(plan_index)].workspaceSize;
    }

    /**
     * @brief Get the cached workspace size for a plan at a specific index (error-returning overload)
     *
     * Same as the int64_t-returning overload, but returns an Error for invalid
     * indices instead of -1. This overload follows the same pattern as
     * get_plan_name_at_index() and allows callers to distinguish between
     * "workspace size is 0" and "index is invalid."
     *
     * @param plan_index Zero-based index into the compiled plan vector
     * @param[out] size Output parameter for the workspace size in bytes
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if plan_index
     *         is out of bounds
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_workspace_size_plan_at_index(int64_t plan_index, int64_t& size) const
    {
        if(plan_index < 0 || static_cast<size_t>(plan_index) >= _compiledPlans.size())
        {
            return {ErrorCode::INVALID_VALUE,
                    "plan_index " + std::to_string(plan_index) + " is out of bounds (have "
                        + std::to_string(_compiledPlans.size()) + " plans)."};
        }
        size = _compiledPlans[static_cast<size_t>(plan_index)].workspaceSize;
        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Get the name of a plan at a specific index
     *
     * Constructs a human-readable name from the plan's engine ID.
     *
     * @param handle Handle to resolve the name through
     * @param plan_index Zero-based index into the compiled plan vector
     * @param[out] name Output parameter for the plan name (resolved backend engine
     *             name, or hex fallback such as "0x0000000000001A2B" for unknown
     *             engines)
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if plan_index
     *         is out of bounds
     */
    Error get_plan_name_at_index(hipdnnHandle_t handle, int64_t plan_index, std::string& name) const
    {
        if(plan_index < 0 || static_cast<size_t>(plan_index) >= _compiledPlans.size())
        {
            return {ErrorCode::INVALID_VALUE,
                    "plan_index " + std::to_string(plan_index) + " is out of bounds (have "
                        + std::to_string(_compiledPlans.size()) + " plans)."};
        }

        const auto& plan = _compiledPlans[static_cast<size_t>(plan_index)];

        name = engineNameFor(handle, plan.engineId);

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Get the name of a plan at a specific index, without a handle
     *
     * The legacy form of get_plan_name_at_index(), resolving from the built-in
     * registry alone. A plugin-supplied engine gets the hexadecimal rendering of its
     * ID; pass a handle to the overload above for the name it declares.
     *
     * @param plan_index Zero-based index into the compiled plan vector
     * @param[out] name Output parameter for the plan name
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if plan_index
     *         is out of bounds
     */
    Error get_plan_name_at_index(int64_t plan_index, std::string& name) const
    {
        return get_plan_name_at_index(nullptr, plan_index, name);
    }

    /**
     * @brief Build (activate) the plan at a specific index
     *
     * Sets the active plan index so that subsequent execute() calls use
     * the selected plan. If the plan's execution plan descriptor has not
     * yet been finalized, compiles it (backendSetAttribute + backendFinalize).
     *
     * Every engine filter applies to the indexed plan; notes are read for its engine only.
     * A plan a filter removes is marked barred and not built. The finalized active plan is
     * reported as skipped but not marked: it stays active and executable. A plan that
     * finalizes with a workspace over the deselect_workspace_greater_than() limit, though
     * its engine config reported less, breaks the plugin contract and is barred too. A
     * deserialized plan has no engine config, so it returns ErrorCode::INVALID_VALUE.
     *
     * @param index Zero-based index into the compiled plan vector
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if index is
     *         out of bounds or the plan lacks valid descriptors,
     *         ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED if an engine filter removes the
     *         plan or the safety net rejects it, the error of a failed note read,
     *         ErrorCode::HIPDNN_BACKEND_ERROR on finalization failure
     */
    Error build_plan_at_index(int64_t index)
    {
        if(index < 0 || static_cast<size_t>(index) >= _compiledPlans.size())
        {
            return {ErrorCode::INVALID_VALUE,
                    "index " + std::to_string(index) + " is out of bounds (have "
                        + std::to_string(_compiledPlans.size()) + " plans)."};
        }

        const auto planIndex = static_cast<size_t>(index);
        auto& plan = _compiledPlans[planIndex];

        if(!plan.engineConfigDesc || !plan.engineConfigDesc->valid() || !plan.executionPlanDesc
           || !plan.executionPlanDesc->valid())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Plan at index " + std::to_string(index)
                        + " has missing or invalid descriptors."};
        }

        PlanFilterVerdict verdict;
        HIPDNN_CHECK_ERROR(evaluatePlanFilters(plan, verdict));
        if(verdict.filtered)
        {
            // The finalized active plan stays active and executable: skipped, not marked.
            if(!isFinalizedActivePlan(planIndex))
            {
                plan.barred = true;
            }
            logPlanSkipped(planIndex, plan, verdict.skipReason);
            return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                    "Plan at index " + std::to_string(index)
                        + " is filtered: " + verdict.skipReason};
        }

        // Finalize the plan unless it already is, using the same pattern as build_plans(ALL).
        if(!plan.executionPlanFinalized)
        {
            std::string rejection;
            HIPDNN_CHECK_ERROR(finalizePlanWithinLimit(planIndex, rejection));
            if(!rejection.empty())
            {
                return {ErrorCode::GRAPH_EXECUTION_PLAN_CREATION_FAILED,
                        "Plan at index " + std::to_string(index) + " is filtered: " + rejection};
            }
        }

        setActivePlanState(planIndex, detail::ActivePlanFinalization::FINALIZED);

        return {ErrorCode::OK, ""};
    }

    /// @name Autotune: Filtering
    /// @{

    /**
     * @brief Store a workspace threshold for deferred plan barring
     *
     * Stores the workspace limit. A plan whose engine-config workspace exceeds the limit,
     * or cannot be read while the limit is set, is filtered: @c check_support(),
     * @c build_plans(), @c build_plan_at_index() and @c autotune() skip it. The engine
     * config bounds the workspace of any plan finalized from it, so the limit is checked
     * before a plan is finalized; a finalized plan over the limit despite its config is
     * rejected too. Uses last-write-wins semantics: a subsequent call replaces the previous
     * threshold. A negative value means no limit. The limit persists until the caller
     * changes it; creating plans does not reset it, and it applies to plans created later.
     * A plan an earlier evaluation barred stays barred when a filter is relaxed or cleared,
     * until the plans are recreated (create_execution_plans(), create_execution_plan_ext(),
     * rebuilding the operation graph, deserialization or plan-spec autotune()).
     *
     * @param workspace Maximum allowed workspace size in bytes
     * @return Reference to @c *this for method chaining
     */
    Graph& deselect_workspace_greater_than(int64_t workspace)
    {
        _maxWorkspaceAllowed = workspace;
        HIPDNN_FE_LOG_INFO("deselect_workspace_greater_than(" << workspace
                                                              << "): threshold stored");
        return *this;
    }

    /**
     * @brief Store engine names for deferred plan barring
     *
     * Resolves each name to an engine ID and stores it in the barred engine ID
     * set. Plans whose engine matches are filtered: @c check_support(),
     * @c build_plans(), @c build_plan_at_index() and @c autotune() skip them. Replaces the
     * barred engine ID set, which the ID overload shares: the last call of either kind
     * wins, and an empty list clears it. It persists until changed or the @c Graph is
     * destroyed: creating plans does not reset it, and it applies to plans created later.
     * A plan an earlier evaluation marked barred stays barred until the plans are recreated.
     *
     * Resolution goes through @c engineNameOrIdToId, so a registered name, a
     * name a plugin declared, and the hexadecimal ID an unnamed engine displays
     * under all reach the engine they name. A name that resolves to no available
     * engine bars nothing.
     *
     * @param engine_names Engine names to deselect (e.g. {"MIOPEN_ENGINE"})
     * @return Reference to @c *this for method chaining
     */
    Graph& deselect_engines(const std::vector<std::string>& engine_names)
    {
        if(engine_names.empty() && !_barredEngineIds.empty())
        {
            HIPDNN_FE_LOG_INFO("deselect_engines(): cleared engine filter");
        }
        _barredEngineIds.clear();
        for(const auto& name : engine_names)
        {
            const int64_t engineId = hipdnn_data_sdk::utilities::engineNameOrIdToId(name);
            // Hexadecimal to match how hipdnn_list_engines and the name fallback
            // spell an ID, so a resolved ID can be grepped against either.
            HIPDNN_FE_LOG_INFO("deselect_engines(): '"
                               << name << "' -> engine ID "
                               << hipdnn_data_sdk::utilities::formatEngineIdHex(engineId));
            _barredEngineIds.insert(engineId);
        }
        if(!engine_names.empty())
        {
            HIPDNN_FE_LOG_INFO("deselect_engines(): stored engine filter ("
                               << _barredEngineIds.size() << " engine(s))");
        }
        return *this;
    }

    /**
     * @brief Store engine IDs for deferred plan barring
     *
     * Replaces the barred engine ID set with the given IDs, which share it with the name
     * overload above: the last call of either kind wins, and an empty argument clears it.
     * Plans matching barred engine IDs are filtered like those named by the overload above.
     *
     * @param engine_ids Engine IDs to deselect
     * @return Reference to @c *this for method chaining
     */
    Graph& deselect_engines(const std::vector<int64_t>& engine_ids)
    {
        if(engine_ids.empty() && !_barredEngineIds.empty())
        {
            HIPDNN_FE_LOG_INFO("deselect_engines(): cleared engine filter");
        }
        _barredEngineIds.clear();
        for(const int64_t id : engine_ids)
        {
            _barredEngineIds.insert(id);
        }
        if(!engine_ids.empty())
        {
            HIPDNN_FE_LOG_INFO("deselect_engines(): stored engine filter ("
                               << _barredEngineIds.size() << " engine(s))");
        }
        return *this;
    }

    /**
     * @brief Keep only engines that report every one of the given numerical notes
     *
     * Appends to the selected numerical notes; an empty argument is a no-op. An engine
     * passes the numerical filters when it reports every selected note and none of the
     * deselected ones; it must pass the behavior filters too. Plans of failing engines are
     * filtered: @c check_support(), @c build_plans(), @c build_plan_at_index() and
     * @c autotune() skip them. An engine's notes are read only when a note filter is
     * set, and only for the engines a call evaluates; a failed read returns its error from
     * the evaluating call. The filter persists until the @c Graph is destroyed: creating
     * plans does not reset it, it applies to plans created later, and it cannot be removed.
     *
     * @param notes Numerical notes an engine must report
     * @return Reference to @c *this for method chaining
     */
    Graph& select_numeric_notes(const std::vector<NumericalNote>& notes)
    {
        return appendNoteFilter(_selectedNumericalNotes, notes, "select_numeric_notes");
    }

    /**
     * @brief Drop engines that report any of the given numerical notes
     *
     * Appends to the deselected numerical notes. See @c select_numeric_notes() for the match
     * rule, reads and lifetime.
     *
     * @param notes Numerical notes an engine must not report
     * @return Reference to @c *this for method chaining
     */
    Graph& deselect_numeric_notes(const std::vector<NumericalNote>& notes)
    {
        return appendNoteFilter(_deselectedNumericalNotes, notes, "deselect_numeric_notes");
    }

    /**
     * @brief Keep only engines that report every one of the given behavior notes
     *
     * Appends to the selected behavior notes. See @c select_numeric_notes() for the match
     * rule, reads and lifetime. The behavior note members are hipDNN's own.
     *
     * @param notes Behavior notes an engine must report
     * @return Reference to @c *this for method chaining
     */
    Graph& select_behavior_notes(const std::vector<BehaviorNote>& notes)
    {
        return appendNoteFilter(_selectedBehaviorNotes, notes, "select_behavior_notes");
    }

    /**
     * @brief Drop engines that report any of the given behavior notes
     *
     * Appends to the deselected behavior notes. See @c select_numeric_notes() for the match
     * rule, reads and lifetime.
     *
     * @param notes Behavior notes an engine must not report
     * @return Reference to @c *this for method chaining
     */
    Graph& deselect_behavior_notes(const std::vector<BehaviorNote>& notes)
    {
        return appendNoteFilter(_deselectedBehaviorNotes, notes, "deselect_behavior_notes");
    }

    /// @}

    /**
     * @brief Get the maximum workspace size across all compiled plans
     *
     * Returns the largest workspace size from all successfully compiled
     * entries in the compiled plan vector. Useful for allocating a single
     * workspace buffer large enough for any candidate plan during autotuning.
     *
     * @return Maximum workspace size in bytes, or 0 if no plans have been
     *         successfully compiled
     */
    int64_t get_autotune_workspace_size() const
    {
        int64_t maxSize = 0;
        for(const auto& plan : _compiledPlans)
        {
            if(plan.barred)
            {
                continue;
            }
            maxSize = std::max(maxSize, plan.workspaceSize);
        }
        return maxSize;
    }

    /**
     * @brief Get the name of the currently active plan
     *
     * Convenience wrapper that calls get_plan_name_at_index() with the
     * current active plan index.
     *
     * @param handle Handle to resolve the name through
     * @param[out] name Output parameter for the plan name
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE if no
     *         active plan exists
     */
    Error get_plan_name(hipdnnHandle_t handle, std::string& name) const
    {
        return get_plan_name_at_index(handle, static_cast<int64_t>(_activePlanIndex), name);
    }

    /**
     * @brief Get the name of the currently active plan, without a handle
     *
     * The legacy form of get_plan_name(), resolving the name as the handle-free
     * get_plan_name_at_index() does.
     *
     * @param[out] name Output parameter for the plan name
     * @return ErrorCode::OK on success, or ErrorCode::INVALID_VALUE if no
     *         active plan exists
     */
    Error get_plan_name(std::string& name) const
    {
        return get_plan_name(nullptr, name);
    }

    // NOLINTEND(readability-identifier-naming)

    /**
     * @brief Get the workspace memory size required for execution
     *
     * Call this after build() to determine how much workspace memory to allocate.
     *
     * @param workspaceSize Output parameter for the workspace size in bytes
     * @return ErrorCode::OK on success, or ErrorCode::HIPDNN_BACKEND_ERROR
     *         on failure. Call get_message() for the specific failure reason.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error get_workspace_size(int64_t& workspaceSize) const
    {
        const auto* execPlanPtr = activeExecutionPlanPtr();
        if(execPlanPtr == nullptr)
        {
            return {ErrorCode::INVALID_VALUE, "No active execution plan / engine config"};
        }

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendGetAttribute(execPlanPtr->get(),
                                                         HIPDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                                         HIPDNN_TYPE_INT64,
                                                         1,
                                                         nullptr,
                                                         &workspaceSize),
            "Failed to get workspace size from the execution plan descriptor.");

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Execute the graph with tensor pointers mapped by tensor handles
     *
     * @param handle The hipDNN handle
     * @param tensorLookup Map from std::shared_ptr<TensorAttributes> (tensor handles) to device
     * memory pointers
     * @param workspace Pointer to workspace memory (can be nullptr if size is 0)
     * @return ErrorCode::OK on success, ErrorCode::INVALID_VALUE if a tensor
     *         in the lookup is null or missing a UID, or
     *         ErrorCode::HIPDNN_BACKEND_ERROR on backend failure. Call
     *         get_message() for the specific failure reason.
     *
     * @code{.cpp}
     * std::unordered_map<std::shared_ptr<TensorAttributes>, void*> tensorLookup = {
     *     {inputTensor, d_input},
     *     {outputTensor, d_output}
     * };
     * graph.execute(handle, tensorLookup, workspace);
     * @endcode
     */
    Error execute(hipdnnHandle_t handle,
                  std::unordered_map<std::shared_ptr<TensorAttributes>, void*>& tensorLookup,
                  void* workspace) const
    {
        std::unordered_map<int64_t, void*> variantPack;
        HIPDNN_CHECK_ERROR(detail::tensorLookupToVariantPack(tensorLookup, variantPack));

        return execute(handle, variantPack, workspace);
    }

    /**
     * @brief Execute the graph with tensor pointers mapped by UID
     *
     * The handle's stream must be on the device the plan was built or
     * deserialized for; a handle on another device fails with
     * HIPDNN_BACKEND_ERROR. To run on another device, serialize the plan and
     * deserialize it with a handle on that device.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory (can be nullptr if size is 0)
     * @return ErrorCode::OK on success, or ErrorCode::HIPDNN_BACKEND_ERROR
     *         on failure. Call get_message() for the specific failure reason.
     *
     * @code{.cpp}
     * std::unordered_map<int64_t, void*> variantPack = {
     *     {0, d_input},   // UID 0 -> input tensor
     *     {1, d_weights}, // UID 1 -> weights
     *     {2, d_output}   // UID 2 -> output tensor
     * };
     * graph.execute(handle, variantPack, workspace);
     * @endcode
     */
    Error execute(hipdnnHandle_t handle,
                  std::unordered_map<int64_t, void*>& variantPack,
                  void* workspace) const
    {
        HIPDNN_FE_LOG_INFO("Executing graph " << graph_attributes.get_name());

        if(!_compiledPlans.empty() && _activePlanIndex < _compiledPlans.size()
           && _compiledPlans[_activePlanIndex].barred)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Active plan is barred and cannot be executed. "
                    "Select a different plan with build_plan_at_index()."};
        }

        const auto* execPlan = activeExecutionPlanPtr();
        if(execPlan == nullptr || !execPlan->valid())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no compiled execution plan. Call build() or "
                    "from_compiled_plan_binary() first."};
        }

        const auto variantPackDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if(!variantPackDesc || !variantPackDesc->valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Failed to create variant pack descriptor."};
        }

        HIPDNN_CHECK_ERROR(
            detail::populateBaseVariantPackDescriptor(*variantPackDesc, variantPack, workspace));

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(variantPackDesc->get()),
            "Failed to finalize variant pack descriptor");

        HIPDNN_RETURN_ON_BACKEND_FAILURE(detail::hipdnnBackend()->backendExecute(
                                             handle, execPlan->get(), variantPackDesc->get()),
                                         "Execute failed.");

        return {ErrorCode::OK, ""};
    }

    /**
     * @brief Execute the graph with tensor pointers mapped by tensor handles, while
     *        measuring gap-free device execution time
     *
     * Tensor-attribute-keyed counterpart of execute_timed_ext(handle, variantPack,
     * workspace, timing); see that overload for the timing contract.
     *
     * @param handle The hipDNN handle
     * @param tensorLookup Map from std::shared_ptr<TensorAttributes> (tensor handles) to
     * device memory pointers
     * @param workspace Pointer to workspace memory (can be nullptr if size is 0)
     * @param[out] timing The device-time measurement and its quality
     * @return ErrorCode::OK on success (whatever the timing quality), ErrorCode::INVALID_VALUE
     *         if a tensor in the lookup is null or missing a UID, or
     *         ErrorCode::HIPDNN_BACKEND_ERROR on backend failure. Call get_message() for the
     *         specific failure reason.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error execute_timed_ext(
        hipdnnHandle_t handle,
        const std::unordered_map<std::shared_ptr<TensorAttributes>, void*>& tensorLookup,
        void* workspace,
        ExecutionTiming& timing) const
    {
        timing.elapsedMs.reset();
        timing.quality = TimingQuality::INVALID;
        timing.timedOut = false;

        std::unordered_map<int64_t, void*> variantPack;
        HIPDNN_CHECK_ERROR(detail::tensorLookupToVariantPack(tensorLookup, variantPack));

        return execute_timed_ext(handle, variantPack, workspace, timing);
    }

    /**
     * @brief Execute the graph with tensor pointers mapped by UID, while measuring
     *        gap-free device execution time
     *
     * Introduced in hipdnn_frontend 0.4.0.
     *
     * Executes the active plan exactly once -- no warmup, no replay -- bracketed by the
     * backend's stall-gate profiling sequence (arm -> start -> execute -> stop -> release
     * -> finalize), and reports the elapsed device time plus how it was obtained. This
     * call blocks until the measurement completes.
     *
     * `timing` is reset to an empty elapsedMs / TimingQuality::INVALID / timedOut=false
     * before any validation, and is only published once every step below has succeeded;
     * a bad Error always leaves it at that reset state. Otherwise:
     * - TimingQuality::DEVICE_ONLY: the stream was stalled, so elapsedMs excludes host
     *   submission overhead.
     * - TimingQuality::UNSTALLED: stalling was not used (unsupported device, or declined
     *   for this one measurement). The measurement was taken without the stall gate, so
     *   it may or may not include host submission overhead, and must not be ranked
     *   against a DEVICE_ONLY measurement.
     * - TimingQuality::INVALID with timedOut=true and an OK Error: the stall watchdog
     *   fired -- execution completed, but the measurement did not, so elapsedMs is empty.
     *   This call does not retry unstalled; a caller who needs a comparable-cost
     *   measurement despite a timeout should invoke this method again. autotune() applies
     *   its own unstalled-restart policy internally; that policy is not shared with this
     *   public entry point.
     * - TimingQuality::INVALID with timedOut=false and an OK Error: the backend reported a
     *   finite negative elapsed time. This is a bad reading, not a failure -- execution
     *   still ran exactly once, and this call does not retry or replay it. A non-finite
     *   (NaN/Inf) reading is instead reported as a bad Error.
     *
     * @param handle The hipDNN handle
     * @param variantPack Map from tensor UID to device memory pointers
     * @param workspace Pointer to workspace memory (can be nullptr if size is 0)
     * @param[out] timing The device-time measurement and its quality
     * @return ErrorCode::OK on success (whatever the timing quality), or an error from the
     *         same active-plan validation and backend-execution paths as execute(). Call
     *         get_message() for the specific failure reason.
     *
     * @code{.cpp}
     * ExecutionTiming timing;
     * graph.execute_timed_ext(handle, variantPack, workspace, timing);
     * if(timing.quality == TimingQuality::DEVICE_ONLY) {
     *     std::cout << "device time: " << *timing.elapsedMs << " ms\n";
     * }
     * @endcode
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error execute_timed_ext(hipdnnHandle_t handle,
                            const std::unordered_map<int64_t, void*>& variantPack,
                            void* workspace,
                            ExecutionTiming& timing) const
    {
        timing.elapsedMs.reset();
        timing.quality = TimingQuality::INVALID;
        timing.timedOut = false;

        HIPDNN_FE_LOG_INFO("Executing graph " << graph_attributes.get_name() << " with timing");

        if(!_compiledPlans.empty() && _activePlanIndex < _compiledPlans.size()
           && _compiledPlans[_activePlanIndex].barred)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Active plan is barred and cannot be executed. "
                    "Select a different plan with build_plan_at_index()."};
        }

        const auto* execPlan = activeExecutionPlanPtr();
        if(execPlan == nullptr || !execPlan->valid())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no compiled execution plan. Call build() or "
                    "from_compiled_plan_binary() first."};
        }

        const auto variantPackDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if(!variantPackDesc || !variantPackDesc->valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Failed to create variant pack descriptor."};
        }

        HIPDNN_CHECK_ERROR(
            detail::populateBaseVariantPackDescriptor(*variantPackDesc, variantPack, workspace));

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(variantPackDesc->get()),
            "Failed to finalize variant pack descriptor");

        // One-shot local profiling context: this call measures exactly once and never
        // reuses it, unlike the comparison-scoped autotune descriptor.
        const detail::ScopedHipdnnBackendDescriptor profilingDesc(
            HIPDNN_BACKEND_PROFILING_CONTROL_EXT);
        if(!profilingDesc.valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "Failed to create profiling control descriptor."};
        }

        return detail::executeWithPlanTimed(
            handle, *execPlan, *variantPackDesc, profilingDesc, timing);
    }

#ifdef HIPDNN_ENABLE_SDPA
    /**
     * @brief Execute with per-tensor runtime shape/stride overrides.
     *
     * Both graph-backed and plan-only (compiled-plan-deserialized) objects require
     * the plan to have been built with `set_override_shape_enabled(true)`; otherwise
     * the call fails fast with `INVALID_VALUE`. Plan-only objects additionally receive
     * structural validation only (no graph-aware shape checks).
     * Empty override arrays dispatch through the non-override path.
     */
    Error execute(hipdnnHandle_t handle,
                  std::unordered_map<int64_t, void*>& variantPack,
                  void* workspace,
                  const std::vector<int64_t>& overrideUids,
                  const std::vector<std::vector<int64_t>>& overrideShapes,
                  const std::vector<std::vector<int64_t>>& overrideStrides) const
    {
        if(!_compiledPlans.empty() && _activePlanIndex < _compiledPlans.size()
           && _compiledPlans[_activePlanIndex].barred)
        {
            return {ErrorCode::INVALID_VALUE,
                    "Active plan is barred and cannot be executed. "
                    "Select a different plan with build_plan_at_index()."};
        }

        const auto* execPlanOverride = activeExecutionPlanPtr();
        if(execPlanOverride == nullptr || !execPlanOverride->valid())
        {
            return {ErrorCode::INVALID_VALUE,
                    "Graph has no compiled execution plan. Call build() or "
                    "from_compiled_plan_binary() first."};
        }

        if(overrideUids.empty() && overrideShapes.empty() && overrideStrides.empty())
        {
            HIPDNN_FE_LOG_INFO("Override execute called on graph "
                               << graph_attributes.get_name()
                               << " with empty override vectors; falling through to "
                                  "non-override entry.");
            return execute(handle, variantPack, workspace);
        }

        const bool planOnly = _sub_nodes.empty();
        if(planOnly)
        {
            if(!_isOverrideShapeEnabled)
            {
                HIPDNN_FE_LOG_INFO("Override execute called on plan-only graph "
                                   << graph_attributes.get_name()
                                   << " deserialized from a plan that was not built with "
                                      "set_override_shape_enabled(true).");
                return {ErrorCode::INVALID_VALUE,
                        "Graph::execute override overload called on a compiled plan that was "
                        "not built with set_override_shape_enabled(true). The override flag "
                        "must be set at build time before per-execute overrides are "
                        "supplied."};
            }

            HIPDNN_CHECK_ERROR(detail::validatePlanOnlyOverrideArguments(
                overrideUids, overrideShapes, overrideStrides));
        }
        else
        {
            if(!_isOverrideShapeEnabled)
            {
                HIPDNN_FE_LOG_INFO("Override execute called on graph "
                                   << graph_attributes.get_name()
                                   << " without set_override_shape_enabled(true).");
                return {ErrorCode::INVALID_VALUE,
                        "Graph::execute override overload called on a graph that did "
                        "not call set_override_shape_enabled(true). The override flag "
                        "must be set at build time before per-execute overrides are "
                        "supplied."};
            }

            HIPDNN_CHECK_ERROR(detail::validateGraphBackedOverrideArguments(
                getTensorsByUid(), overrideUids, overrideShapes, overrideStrides));
        }

        for(const auto uid : overrideUids)
        {
            if(variantPack.find(uid) == variantPack.end())
            {
                return {ErrorCode::INVALID_VALUE,
                        "Override UID " + std::to_string(uid)
                            + " is not present in the variant pack."};
            }
        }

        HIPDNN_FE_LOG_INFO("Executing graph " << graph_attributes.get_name() << " with "
                                              << overrideUids.size() << " override entries.");

        const auto variantPackDesc = std::make_unique<detail::ScopedHipdnnBackendDescriptor>(
            HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        if(!variantPackDesc || !variantPackDesc->valid())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR, "Failed to create variant pack descriptor."};
        }

        HIPDNN_CHECK_ERROR(
            detail::populateBaseVariantPackDescriptor(*variantPackDesc, variantPack, workspace));

        HIPDNN_CHECK_ERROR(detail::populateOverrideVariantPackDescriptor(
            *variantPackDesc, overrideUids, overrideShapes, overrideStrides));

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendFinalize(variantPackDesc->get()),
            "Failed to finalize variant pack descriptor");

        HIPDNN_RETURN_ON_BACKEND_FAILURE(
            detail::hipdnnBackend()->backendExecute(
                handle, execPlanOverride->get(), variantPackDesc->get()),
            "Execute failed.");

        return {ErrorCode::OK, ""};
    }

    /// Execute with map-keyed runtime shape/stride overrides.
    Error execute(hipdnnHandle_t handle,
                  std::unordered_map<int64_t, void*>& variantPack,
                  void* workspace,
                  const std::unordered_map<int64_t, OverrideEntry>& overrides) const
    {
        std::vector<int64_t> overrideUids;
        std::vector<std::vector<int64_t>> overrideShapes;
        std::vector<std::vector<int64_t>> overrideStrides;
        overrideUids.reserve(overrides.size());
        overrideShapes.reserve(overrides.size());
        overrideStrides.reserve(overrides.size());
        for(const auto& [uid, entry] : overrides)
        {
            overrideUids.push_back(uid);
            overrideShapes.push_back(entry.shape);
            overrideStrides.push_back(entry.stride);
        }

        return execute(
            handle, variantPack, workspace, overrideUids, overrideShapes, overrideStrides);
    }
#endif // HIPDNN_ENABLE_SDPA

    /// @brief Get the graph name
    const std::string& get_name() const // NOLINT(readability-identifier-naming)
    {
        return graph_attributes.get_name();
    }

    /// @brief Get the compute data type (precision used inside operations, e.g. accumulation)
    DataType get_compute_data_type() const // NOLINT(readability-identifier-naming)
    {
        return graph_attributes.get_compute_data_type();
    }
    /// @brief Get the intermediate data type (precision of virtual tensors between fused ops)
    DataType get_intermediate_data_type() const // NOLINT(readability-identifier-naming)
    {
        return graph_attributes.get_intermediate_data_type();
    }
    /// @brief Get the I/O data type (precision of graph input and output tensors)
    DataType get_io_data_type() const // NOLINT(readability-identifier-naming)
    {
        return graph_attributes.get_io_data_type();
    }

    /// @brief Get the preferred engine ID, if set
    // NOLINTBEGIN(readability-identifier-naming)
    std::optional<int64_t> get_preferred_engine_id_ext() const
    // NOLINTEND(readability-identifier-naming)
    {
        return _preferredEngineId;
    }

    /// @brief Get the engine ID actually backing the current execution plan.
    ///
    /// Returns the engine cached when the plan's engine config was selected
    /// (_selectedEngineId): the engine that will execute, regardless of how it
    /// was chosen (heuristic, soft preferred-engine with fallback, hard
    /// create_execution_plan_ext, or a deserialized compiled plan). Unlike
    /// get_preferred_engine_id_ext (which returns the *request*), this returns
    /// what was *selected*, so callers can detect a silent fallback.
    ///
    /// Fails if no execution plan has been created (create_execution_plans /
    /// create_execution_plan_ext).
    // NOLINTBEGIN(readability-identifier-naming)
    Error get_execution_plan_engine_id(int64_t& engineId) const
    // NOLINTEND(readability-identifier-naming)
    {
        if(!_selectedEngineId.has_value())
        {
            return {ErrorCode::HIPDNN_BACKEND_ERROR,
                    "No execution plan available; build a plan before querying its engine."};
        }
        engineId = *_selectedEngineId;
        return {ErrorCode::OK, ""};
    }

    /// @brief Set the graph name
    Graph& set_name(const std::string& name) // NOLINT(readability-identifier-naming)
    {
        graph_attributes.set_name(name);
        return *this;
    }
    /**
     * @brief Set the compute data type (precision for internal math)
     *
     * Controls the accumulation precision inside operations — the dtype
     * used for arithmetic during execution. For mixed-precision training
     * you might store tensors in fp16 (`io_data_type = HALF`) but
     * accumulate in fp32 (`compute_data_type = FLOAT`) for numerical
     * stability.
     *
     * Set it before adding operations: an operation copies the graph data
     * types when it is added and does not see later changes.
     */
    Graph& set_compute_data_type(DataType computeType) // NOLINT(readability-identifier-naming)
    {
        graph_attributes.set_compute_data_type(computeType);
        return *this;
    }
    /**
     * @brief Set the intermediate data type for virtual tensors between fused ops
     *
     * When the backend fuses multiple operations, intermediate results
     * are stored in this precision. Usually matches compute_data_type.
     *
     * Set it before adding operations: an operation copies the graph data
     * types when it is added and does not see later changes.
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Graph& set_intermediate_data_type(DataType intermediateType)
    {
        graph_attributes.set_intermediate_data_type(intermediateType);
        return *this;
    }
    /**
     * @brief Set the I/O data type — the default precision for graph inputs/outputs
     *
     * This is the dtype of the tensors you feed in and read out.
     * Individual tensors can override this by calling
     * TensorAttributes::set_data_type().
     *
     * Set it before adding operations: an operation copies the graph data
     * types when it is added and does not see later changes.
     */
    Graph& set_io_data_type(DataType ioType) // NOLINT(readability-identifier-naming)
    {
        graph_attributes.set_io_data_type(ioType);
        return *this;
    }

    /** @brief Batch normalization forward pass for training
     *
     * Normalizes the input across the batch dimension and computes statistics.
     *
     * Formula:
     * @code
     * mean[c]    = (1/m) * sum(x[n,c,h,w])        where m = N*H*W
     * var[c]     = (1/m) * sum((x[n,c,h,w] - mean[c])^2)
     * invVar[c]  = 1 / sqrt(var[c] + epsilon)
     * y[n,c,h,w] = scale[c] * (x[n,c,h,w] - mean[c]) * invVar[c] + bias[c]
     * @endcode
     *
     * When previous running statistics are provided:
     * @code
     * nextRunningMean = (1 - momentum) * prevRunningMean + momentum * mean
     * nextRunningVar  = (1 - momentum) * prevRunningVar  + momentum * var
     * @endcode
     *
     * @param x Input tensor with batch, channel, and spatial dimensions
     * @param scale Per-channel scale (gamma)
     * @param bias Per-channel bias (beta)
     * @param attributes Configuration including epsilon; optionally
     *        prev_running_mean, prev_running_variance, and momentum for
     *        exponential moving average of running statistics
     * @return Array of 5 output tensors:
     *         - [0] y: Normalized output (same shape as x)
     *         - [1] mean: Per-channel batch mean
     *         - [2] invVariance: Per-channel batch inverse variance
     *         - [3] nextRunningMean: Updated running mean (nullptr if not tracking)
     *         - [4] nextRunningVariance: Updated running variance (nullptr if not tracking)
     *
     * @see hipdnn_frontend::graph::BatchnormAttributes
     */
    std::array<std::shared_ptr<TensorAttributes>, 5>
        batchnorm(std::shared_ptr<TensorAttributes> x,
                  std::shared_ptr<TensorAttributes> scale,
                  std::shared_ptr<TensorAttributes> bias,
                  BatchnormAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Batchnorm_" + std::to_string(_sub_nodes.size()));
        }

        const auto y = outputTensor(attributes.get_name() + "::Y");
        const auto meanOut = outputTensor(attributes.get_name() + "::MEAN");
        const auto invVarianceOut = outputTensor(attributes.get_name() + "::INV_VARIANCE");

        const auto prevRunningMean = attributes.get_prev_running_mean();
        const auto prevRunningVariance = attributes.get_prev_running_variance();
        const auto momentum = attributes.get_momentum();

        std::shared_ptr<TensorAttributes> nextRunningMean;
        std::shared_ptr<TensorAttributes> nextRunningVariance;
        if(prevRunningMean && prevRunningVariance && momentum)
        {
            nextRunningMean = outputTensor(attributes.get_name() + "::NEXT_RUNNING_MEAN");
            nextRunningVariance = outputTensor(attributes.get_name() + "::NEXT_RUNNING_VARIANCE");
        }

        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_bias(std::move(bias));
        attributes.set_y(y);
        attributes.set_mean(meanOut);
        attributes.set_inv_variance(invVarianceOut);
        attributes.set_next_running_mean(nextRunningMean);
        attributes.set_next_running_variance(nextRunningVariance);

        _sub_nodes.emplace_back(
            std::make_shared<BatchnormNode>(std::move(attributes), graph_attributes));

        return {y, meanOut, invVarianceOut, nextRunningMean, nextRunningVariance};
    }

    /** @brief Batch normalization backward pass
     *
     * Computes gradients with respect to input, scale, and bias.
     *
     * Formula (using per-channel indexing for illustration):
     * @code
     * x_hat[c]  = (x[c] - mean[c]) * invVariance[c]
     * dbias[c]  = sum(dy[c])                           // sum over batch and spatial dims
     * dscale[c] = sum(dy[c] * x_hat[c])                // sum over batch and spatial dims
     * dx[c]     = scale[c] * invVariance[c] * (dy[c] - (dbias[c] + x_hat[c] * dscale[c]) / m)
     * @endcode
     * where m = number of elements per channel (batch size * spatial dims).
     *
     * @param dy Upstream gradient (loss gradient w.r.t. output, same shape as x)
     * @param x Original input from forward pass
     * @param scale Per-channel scale (gamma)
     * @param attributes Configuration; optionally set saved mean and inverse
     *        variance from the forward pass via set_saved_mean_and_inv_variance()
     * @return Array of 3 output tensors:
     *         - [0] dx: Gradient w.r.t. input (same shape as x)
     *         - [1] dscale: Per-channel gradient w.r.t. scale
     *         - [2] dbias: Per-channel gradient w.r.t. bias
     *
     * @see hipdnn_frontend::graph::BatchnormBackwardAttributes
     */
    std::array<std::shared_ptr<TensorAttributes>, 3>
        batchnorm_backward(std::shared_ptr<TensorAttributes> dy, // NOLINT
                           std::shared_ptr<TensorAttributes> x,
                           std::shared_ptr<TensorAttributes> scale,
                           BatchnormBackwardAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("BatchnormBackward_" + std::to_string(_sub_nodes.size()));
        }

        const auto dx = outputTensor(attributes.get_name() + "::DX");
        const auto dscale = outputTensor(attributes.get_name() + "::DSCALE");
        const auto dbias = outputTensor(attributes.get_name() + "::DBIAS");

        attributes.set_x(std::move(x));
        attributes.set_dy(std::move(dy));
        attributes.set_scale(std::move(scale));
        attributes.set_dx(dx);
        attributes.set_dscale(dscale);
        attributes.set_dbias(dbias);

        _sub_nodes.emplace_back(
            std::make_shared<BatchnormBackwardNode>(std::move(attributes), graph_attributes));

        return {dx, dscale, dbias};
    }

    /** @brief Batch normalization inference
     *
     * Applies pre-computed normalization statistics for inference.
     *
     * Formula:
     * @code
     * y[n,c,h,w] = scale[c] * (x[n,c,h,w] - mean[c]) * invVariance[c] + bias[c]
     * @endcode
     *
     * @param x Input tensor with batch, channel, and spatial dimensions
     * @param mean Pre-computed per-channel mean
     * @param invVariance Pre-computed per-channel inverse variance (1/sqrt(var+epsilon))
     * @param scale Per-channel scale (gamma)
     * @param bias Per-channel bias (beta)
     * @param attributes Additional configuration
     * @return y: Normalized output tensor (same shape as x)
     *
     * @see hipdnn_frontend::graph::BatchnormInferenceAttributes
     */
    std::shared_ptr<TensorAttributes>
        batchnorm_inference(std::shared_ptr<TensorAttributes> x, // NOLINT
                            std::shared_ptr<TensorAttributes> mean,
                            std::shared_ptr<TensorAttributes> invVariance,
                            std::shared_ptr<TensorAttributes> scale,
                            std::shared_ptr<TensorAttributes> bias,
                            BatchnormInferenceAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("BatchnormInference_" + std::to_string(_sub_nodes.size()));
        }

        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_x(std::move(x));
        attributes.set_mean(std::move(mean));
        attributes.set_inv_variance(std::move(invVariance));
        attributes.set_scale(std::move(scale));
        attributes.set_bias(std::move(bias));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<BatchnormInferenceNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Batch normalization inference with variance and epsilon tensors
     *
     * Variant that accepts variance (instead of inverse variance) and epsilon
     * as separate input tensors, computing inverse variance internally.
     *
     * Formula:
     * @code
     * y[n,c,h,w] = scale[c] * (x[n,c,h,w] - mean[c]) / sqrt(variance[c] + epsilon) + bias[c]
     * @endcode
     *
     * @param x Input tensor with batch, channel, and spatial dimensions
     * @param mean Pre-computed per-channel mean
     * @param variance Pre-computed per-channel variance
     * @param scale Per-channel scale (gamma)
     * @param bias Per-channel bias (beta)
     * @param epsilon Epsilon tensor for numerical stability (pass-by-value scalar)
     * @param attributes Additional configuration
     * @return y: Normalized output tensor (same shape as x)
     *
     * @see hipdnn_frontend::graph::BatchnormInferenceAttributesVarianceExt
     */
    std::shared_ptr<TensorAttributes>
        batchnorm_inference_variance_ext(std::shared_ptr<TensorAttributes> x, // NOLINT
                                         std::shared_ptr<TensorAttributes> mean,
                                         std::shared_ptr<TensorAttributes> variance,
                                         std::shared_ptr<TensorAttributes> scale,
                                         std::shared_ptr<TensorAttributes> bias,
                                         std::shared_ptr<TensorAttributes> epsilon,
                                         BatchnormInferenceAttributesVarianceExt attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("BatchnormInferenceVarianceExt_"
                                + std::to_string(_sub_nodes.size()));
        }

        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_x(std::move(x));
        attributes.set_mean(std::move(mean));
        attributes.set_variance(std::move(variance));
        attributes.set_scale(std::move(scale));
        attributes.set_bias(std::move(bias));
        attributes.set_epsilon(std::move(epsilon));
        attributes.set_y(y);

        _sub_nodes.emplace_back(std::make_shared<BatchnormInferenceNodeVarianceExt>(
            std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Layer normalization forward pass
     *
     * Normalizes the input across the last k feature dimensions, where k
     * is inferred from the scale tensor shape. By default, all dimensions
     * except the first (batch) dimension are normalized.
     *
     * Common configurations:
     * - **Transformer**: x=[B, S, D], scale=[D] → normalizes over D (k=1)
     * - **Vision**: x=[N, C, H, W], scale=[1, C, H, W] → normalizes over C, H, W (k=3)
     *
     * Formula:
     * @code
     * mean    = (1/m) * sum(x) over normalized dims, where m = product of normalized dims
     * var     = (1/m) * sum((x - mean)^2) over normalized dims
     * xhat    = (x - mean) / sqrt(var + epsilon)
     * y       = scale * xhat + bias
     * @endcode
     *
     * In training phase, mean and inverse variance are also returned as outputs.
     *
     * @param x Input tensor [N, D1, D2, ..., Dk]
     * @param scale Per-feature scale (gamma) tensor, matching the normalized
     *        dimensions. Can be full-rank with batch dims set to 1
     *        (e.g. [1, C, H, W]) or reduced-rank with batch dims omitted
     *        (e.g. [C, H, W])
     * @param bias Per-feature bias (beta) tensor (same shape as scale)
     * @param attributes Configuration including epsilon and forward phase
     * @return Array of 3 output tensors:
     *         - [0] y: Normalized output (same shape as x)
     *         - [1] mean: Computed mean (nullptr in inference mode)
     *         - [2] invVariance: Computed inverse variance (nullptr in inference mode)
     *
     * @see hipdnn_frontend::graph::LayernormAttributes
     */
    std::array<std::shared_ptr<TensorAttributes>, 3>
        layernorm(std::shared_ptr<TensorAttributes> x,
                  std::shared_ptr<TensorAttributes> scale,
                  std::shared_ptr<TensorAttributes> bias,
                  LayernormAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Layernorm_" + std::to_string(_sub_nodes.size()));
        }

        nameInputIfUnset(x, attributes.get_name(), "::X");
        nameInputIfUnset(scale, attributes.get_name(), "::SCALE");
        nameInputIfUnset(bias, attributes.get_name(), "::BIAS");
        nameInputIfUnset(attributes.get_epsilon(), attributes.get_name(), "::EPSILON");

        const auto y = outputTensor(attributes.get_name() + "::Y");

        std::shared_ptr<TensorAttributes> mean = nullptr;
        std::shared_ptr<TensorAttributes> invVariance = nullptr;

        if(attributes.get_forward_phase() != NormFwdPhase::INFERENCE)
        {
            mean = outputTensor(attributes.get_name() + "::MEAN");
            invVariance = outputTensor(attributes.get_name() + "::INV_VARIANCE");
            attributes.set_mean(mean);
            attributes.set_inv_variance(invVariance);
        }

        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_bias(std::move(bias));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<LayerNormNode>(std::move(attributes), graph_attributes));

        return {y, mean, invVariance};
    }

    /** @brief Layer normalization backward pass
     *
     * Computes gradients with respect to input, scale, and bias.
     *
     * Formula:
     * @code
     * x_hat  = (x - mean) * invVariance
     * dscale = sum(rstd * dy * (x - mean))                                  // sum over normalized dims
     * dbias  = sum(dy)                                                      // sum over normalized dims
     * a      = rstd³ * (sum(dy * scale * x) - sum(dy * scale) * mean) / m   // sum over normalized dims
     * b      = rstd * sum(dy * scale) / m - a * mean                        // sum over normalized dims
     * dx     = rstd * dy * scale - a * x - b
     * @endcode
     * where m = product of normalized dims.
     *
     * @param dy Upstream gradient (loss gradient w.r.t. output, same shape as x)
     * @param x Original input from forward pass
     * @param scale Scale (gamma)
     * @param attributes Configuration; optional epsilon and optionally set saved mean and inverse
     *        variance from the forward pass via set_saved_mean_and_inv_variance()
     * @return Array of 3 output tensors:
     *         - [0] dx: Gradient w.r.t. input (same shape as x)
     *         - [1] dscale: Gradient w.r.t. scale
     *         - [2] dbias: Gradient w.r.t. bias
     *
     * @see hipdnn_frontend::graph::LayernormBackwardAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::array<std::shared_ptr<TensorAttributes>, 3>
        layernorm_backward(std::shared_ptr<TensorAttributes> dy,
                           std::shared_ptr<TensorAttributes> x,
                           std::shared_ptr<TensorAttributes> scale,
                           LayernormBackwardAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("LayernormBackward_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(dy, attributes.get_name(), "::DY");
        nameInputIfUnset(x, attributes.get_name(), "::X");
        nameInputIfUnset(scale, attributes.get_name(), "::SCALE");
        nameInputIfUnset(attributes.get_mean(), attributes.get_name(), "::MEAN");
        nameInputIfUnset(attributes.get_inv_variance(), attributes.get_name(), "::INV_VARIANCE");
        nameInputIfUnset(attributes.get_epsilon(), attributes.get_name(), "::EPSILON");

        const auto dx = outputTensor(attributes.get_name() + "::DX");
        const auto dscale = outputTensor(attributes.get_name() + "::DSCALE");
        const auto dbias = outputTensor(attributes.get_name() + "::DBIAS");

        attributes.set_dy(std::move(dy));
        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_dx(dx);
        attributes.set_dscale(dscale);
        attributes.set_dbias(dbias);

        _sub_nodes.emplace_back(
            std::make_shared<LayernormBackwardNode>(std::move(attributes), graph_attributes));

        return {dx, dscale, dbias};
    }

    /** @brief RMS normalization forward pass
     *
     * Normalizes the input using the root mean square over a trailing suffix of
     * its dimensions (the normalized shape), without mean subtraction. Unlike
     * layer normalization, RMSNorm does not center the activations.
     *
     * Formula (x and scale of shape [N, C, H, W], normalized over C, H and W):
     * @code
     * rms[n]          = sqrt(mean_{c,h,w}(x[n,c,h,w]^2) + epsilon)
     * y[n,c,h,w]      = scale[c,h,w] * (x[n,c,h,w] / rms[n]) + bias[c,h,w]
     * @endcode
     *
     * In training phase, the inverse RMS is also returned as an output for use
     * in the backward pass.
     *
     * @param x Input tensor [N, ...] (minimum 2 dimensions)
     * @param scale Scale (gamma) tensor of the rank of x. Its shape encodes the
     *        normalized shape: dim 0 is 1, the trailing dims equal x's, and every
     *        dim before them is 1, with at least one trailing dim matching x.
     *        For x [N, C, H, W] with C, H, W > 1, scale [1, C, H, W], [1, 1, H, W]
     *        and [1, 1, 1, W] are accepted; a per-channel scale [1, C, 1, 1] is
     *        rejected.
     * @param attributes Configuration including epsilon, forward phase,
     *        and optional bias (same shape as scale)
     * @return Array of 2 output tensors:
     *         - [0] y: Normalized output (same shape as x)
     *         - [1] invRms: Inverse RMS values (nullptr in inference mode). Its shape
     *           is x with the normalized dims set to 1.
     *
     * @see hipdnn_frontend::graph::RMSNormAttributes, hipdnn_frontend::graph::LayernormAttributes
     */
    std::array<std::shared_ptr<TensorAttributes>, 2>
        rmsnorm(std::shared_ptr<TensorAttributes> x,
                std::shared_ptr<TensorAttributes> scale,
                RMSNormAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("RMSNorm_" + std::to_string(_sub_nodes.size()));
        }

        const auto y = outputTensor(attributes.get_name() + "::Y");

        std::shared_ptr<TensorAttributes> invRmsOut;
        if(attributes.get_forward_phase() == NormFwdPhase::TRAINING)
        {
            invRmsOut = outputTensor(attributes.get_name() + "::INV_RMS");
            attributes.set_inv_rms(invRmsOut);
        }

        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<RMSNormNode>(std::move(attributes), graph_attributes));

        return {y, invRmsOut};
    }

    /** @brief RMS normalization backward pass
     *
     * Computes gradients with respect to input, scale, and optionally bias.
     *
     * @param dy Upstream gradient (loss gradient w.r.t. output, same shape as x)
     * @param x Original input from forward pass
     * @param scale Scale (gamma); its shape encodes the normalized shape
     * @param inv_rms Saved inv_rms from the forward pass
     * @param attributes Configuration; optionally include dbias
     *        computation via set_compute_dbias(true)
     * @return Array of 3 output tensors:
     *         - [0] dx: Gradient w.r.t. input (same shape as x)
     *         - [1] dscale: Gradient w.r.t. scale (shape of scale)
     *         - [2] dbias: Gradient w.r.t. bias (shape of scale); nullptr unless
     *           attributes.set_compute_dbias(true) was called before this
     *
     * @see hipdnn_frontend::graph::RMSNormBackwardAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::array<std::shared_ptr<TensorAttributes>, 3>
        rmsnorm_backward(std::shared_ptr<TensorAttributes> dy,
                         std::shared_ptr<TensorAttributes> x,
                         std::shared_ptr<TensorAttributes> scale,
                         std::shared_ptr<TensorAttributes> inv_rms,
                         RMSNormBackwardAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("RMSNormBackward_" + std::to_string(_sub_nodes.size()));
        }

        const auto dx = outputTensor(attributes.get_name() + "::DX");
        const auto dscale = outputTensor(attributes.get_name() + "::DSCALE");

        std::shared_ptr<TensorAttributes> dbias;
        if(attributes.get_compute_dbias())
        {
            dbias = outputTensor(attributes.get_name() + "::DBIAS");
            attributes.set_dbias(dbias);
        }

        attributes.set_dy(std::move(dy));
        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_inv_rms(std::move(inv_rms));
        attributes.set_dx(dx);
        attributes.set_dscale(dscale);

        _sub_nodes.emplace_back(
            std::make_shared<RMSNormBackwardNode>(std::move(attributes), graph_attributes));

        return {dx, dscale, dbias};
    }

    /** @brief Block-scale dequantization
     *
     * Dequantizes a blocked low-precision tensor using per-block scale factors.
     * Supports MX blocked data-types (mxfp8, mxbfp8, mxfp6, mxfp4).
     *
     * @param x Input blocked tensor to dequantize
     * @param scale Scale tensor for block dequantization
     * @param attributes Configuration: block_size, is_negative_scale
     * @return y: Dequantized output tensor
     *
     * @see hipdnn_frontend::graph::BlockScaleDequantizeAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes>
        block_scale_dequantize(std::shared_ptr<TensorAttributes> x,
                               std::shared_ptr<TensorAttributes> scale,
                               BlockScaleDequantizeAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("BlockScaleDequantize_" + std::to_string(_sub_nodes.size()));
        }

        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_x(std::move(x));
        attributes.set_scale(std::move(scale));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<BlockScaleDequantizeNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Block-scale quantization
     *
     * Quantizes an input tensor into a blocked low-precision representation
     * with per-block scale factors. Supports MX blocked data-types
     * (mxfp8, mxbfp8, mxfp6, mxfp4).
     *
     * @param x Input tensor to quantize
     * @param attributes Configuration: block_size, axis, transpose
     * @return [y, scale]: Quantized output tensor and computed scale tensor
     *
     * @see hipdnn_frontend::graph::BlockScaleQuantizeAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::array<std::shared_ptr<TensorAttributes>, 2>
        block_scale_quantize(std::shared_ptr<TensorAttributes> x,
                             BlockScaleQuantizeAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("BlockScaleQuantize_" + std::to_string(_sub_nodes.size()));
        }

        const auto y = outputTensor(attributes.get_name() + "::Y");
        const auto scale = outputTensor(attributes.get_name() + "::Scale");

        attributes.set_x(std::move(x));
        attributes.set_y(y);
        attributes.set_scale(scale);

        _sub_nodes.emplace_back(
            std::make_shared<BlockScaleQuantizeNode>(std::move(attributes), graph_attributes));

        return {y, scale};
    }

    /** @brief Unary element-wise operation
     *
     * Applies an element-wise function to a single input tensor. The operation
     * is specified by PointwiseAttributes::set_mode().
     *
     * @param in0 Input tensor (arbitrary shape)
     * @param attributes Configuration specifying the pointwise mode and any
     *        mode-specific parameters (e.g., relu_lower_clip, elu_alpha)
     * @return out0: Output tensor (same shape as in0)
     *
     * @see hipdnn_frontend::graph::PointwiseAttributes, hipdnn_frontend::PointwiseMode
     */
    std::shared_ptr<TensorAttributes> pointwise(std::shared_ptr<TensorAttributes> in0,
                                                PointwiseAttributes attributes)

    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Pointwise_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(in0, attributes.get_name(), "::IN_0");
        auto out0 = outputTensor(attributes.get_name() + "::OUT_0");

        attributes.set_input_0(std::move(in0));
        attributes.set_output_0(out0);

        _sub_nodes.emplace_back(
            std::make_shared<PointwiseNode>(std::move(attributes), graph_attributes));

        return out0;
    }

    /** @brief Binary element-wise operation
     *
     * Applies an element-wise function to two input tensors. Inputs support
     * broadcasting.
     *
     * @param in0 First input tensor
     * @param in1 Second input tensor (broadcastable to in0 shape)
     * @param attributes Configuration specifying the pointwise mode
     * @return out0: Output tensor (broadcast shape of in0 and in1)
     *
     * @see hipdnn_frontend::graph::PointwiseAttributes, hipdnn_frontend::PointwiseMode
     */
    std::shared_ptr<TensorAttributes> pointwise(std::shared_ptr<TensorAttributes> in0,
                                                std::shared_ptr<TensorAttributes> in1,
                                                PointwiseAttributes attributes)

    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Pointwise_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(in0, attributes.get_name(), "::IN_0");
        nameInputIfUnset(in1, attributes.get_name(), "::IN_1");
        auto out0 = outputTensor(attributes.get_name() + "::OUT_0");

        attributes.set_input_0(std::move(in0));
        attributes.set_input_1(std::move(in1));
        attributes.set_output_0(out0);

        _sub_nodes.emplace_back(
            std::make_shared<PointwiseNode>(std::move(attributes), graph_attributes));

        return out0;
    }

    /** @brief Ternary element-wise operation
     *
     * Applies an element-wise function to three input tensors.
     * Currently only BINARY_SELECT uses this overload:
     * `out[i] = in2[i] ? in0[i] : in1[i]`
     *
     * @param in0 Value selected where in2 is true
     * @param in1 Value selected where in2 is false
     * @param in2 Condition tensor (selector mask)
     * @param attributes Configuration specifying the pointwise mode
     * @return out0: Output tensor
     *
     * @see hipdnn_frontend::graph::PointwiseAttributes, hipdnn_frontend::PointwiseMode
     */
    std::shared_ptr<TensorAttributes> pointwise(std::shared_ptr<TensorAttributes> in0,
                                                std::shared_ptr<TensorAttributes> in1,
                                                std::shared_ptr<TensorAttributes> in2,
                                                PointwiseAttributes attributes)

    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Pointwise_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(in0, attributes.get_name(), "::IN_0");
        nameInputIfUnset(in1, attributes.get_name(), "::IN_1");
        nameInputIfUnset(in2, attributes.get_name(), "::IN_2");
        auto out0 = outputTensor(attributes.get_name() + "::OUT_0");

        attributes.set_input_0(std::move(in0));
        attributes.set_input_1(std::move(in1));
        attributes.set_input_2(std::move(in2));
        attributes.set_output_0(out0);

        _sub_nodes.emplace_back(
            std::make_shared<PointwiseNode>(std::move(attributes), graph_attributes));

        return out0;
    }

    /** @brief Reduction operation
     *
     * Reduces an input tensor along one or more dimensions using the specified
     * reduction mode. Creates a new output tensor managed by the graph.
     *
     * @param x Input tensor (arbitrary shape)
     * @param attributes Configuration specifying the reduction mode
     * @return y: Output tensor (graph-managed)
     *
     * @note The returned `y` tensor's dimensions must be set explicitly to the reduced
     *       shape with `set_dim(...)` before graph validation/build. If `y` dimensions
     *       are provided and strides are omitted, hipDNN infers the tensor strides.
     *
     * @see ReductionAttributes, ReductionMode
     */
    std::shared_ptr<TensorAttributes> reduction(std::shared_ptr<TensorAttributes> x,
                                                ReductionAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Reduction_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");
        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_x(std::move(x));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<ReductionNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Reduction operation with explicit output tensor
     *
     * Reduces an input tensor along one or more dimensions using the specified
     * reduction mode. The caller provides the output tensor, allowing explicit
     * control over output shape for partial reductions.
     *
     * @param x Input tensor (arbitrary shape)
     * @param y Output tensor (caller-provided, reduced shape)
     * @param attributes Configuration specifying the reduction mode
     * @return y: The provided output tensor
     *
     * @see ReductionAttributes, ReductionMode
     */
    std::shared_ptr<TensorAttributes> reduction(std::shared_ptr<TensorAttributes> x,
                                                std::shared_ptr<TensorAttributes> y,
                                                ReductionAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Reduction_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");
        nameInputIfUnset(y, attributes.get_name(), "::Y");

        attributes.set_x(std::move(x));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<ReductionNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Matrix multiplication
     *
     * Computes the matrix product of two tensors with optional batch dimensions.
     *
     * Formula:
     * @code
     * C[..., i, j] = sum_k( A[..., i, k] * B[..., k, j] )
     * @endcode
     *
     * Batch dimensions are broadcast when they differ (one must be divisible
     * by the other).
     *
     * @param a Left input matrix [..., M, K]
     * @param b Right input matrix [..., K, N]
     * @param attributes Additional configuration
     * @return c: Output matrix [..., M, N]
     *
     * @see hipdnn_frontend::graph::MatmulAttributes
     */
    std::shared_ptr<TensorAttributes> matmul(std::shared_ptr<TensorAttributes> a,
                                             std::shared_ptr<TensorAttributes> b,
                                             MatmulAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("Matmul_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(a, attributes.get_name(), "::A");
        nameInputIfUnset(b, attributes.get_name(), "::B");

        auto c = outputTensor(attributes.get_name() + "::C");

        attributes.set_a(std::move(a));
        attributes.set_b(std::move(b));
        attributes.set_c(c);

        _sub_nodes.emplace_back(
            std::make_shared<MatmulNode>(std::move(attributes), graph_attributes));

        return c;
    }

    /**
     * @brief Performs forward mixture-of-experts grouped matrix multiplication.
     *
     * `token`, `weight`, and `firstTokenOffset` are always required. Routing tensors
     * are mode-dependent: `tokenIndex` is required for `GATHER` and `SCATTER`;
     * `tokenKs` and a positive `top_k` not exceeding the expert count are required
     * for `SCATTER`.
     *
     * @param token Token activations.
     * @param weight Per-expert weight matrices, shaped `[experts, K, N]`.
     * @param firstTokenOffset First routed-token offset for every batch/expert pair.
     * @param tokenIndex Source-token index, or `nullptr` for `NONE`.
     * @param tokenKs Expert index for each routed token, or `nullptr` unless `SCATTER`.
     * @param attributes Routing configuration including mode and top_k.
     * @return Output tensor.
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes>
        moe_grouped_matmul(std::shared_ptr<TensorAttributes> token,
                           std::shared_ptr<TensorAttributes> weight,
                           std::shared_ptr<TensorAttributes> firstTokenOffset,
                           std::shared_ptr<TensorAttributes> tokenIndex,
                           std::shared_ptr<TensorAttributes> tokenKs,
                           MoeGroupedMatmulAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("MoeGroupedMatmul_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(token, attributes.get_name(), "::TOKEN");
        nameInputIfUnset(weight, attributes.get_name(), "::WEIGHT");
        nameInputIfUnset(firstTokenOffset, attributes.get_name(), "::FIRST_TOKEN_OFFSET");
        nameInputIfUnset(tokenIndex, attributes.get_name(), "::TOKEN_INDEX");
        nameInputIfUnset(tokenKs, attributes.get_name(), "::TOKEN_KS");

        auto output = outputTensor(attributes.get_name() + "::OUTPUT");
        attributes.set_token(std::move(token));
        attributes.set_weight(std::move(weight));
        attributes.set_first_token_offset(std::move(firstTokenOffset));
        attributes.set_token_index(std::move(tokenIndex));
        attributes.set_token_ks(std::move(tokenKs));
        attributes.set_output(output);

        _sub_nodes.emplace_back(
            std::make_shared<MoeGroupedMatmulNode>(std::move(attributes), graph_attributes));
        return output;
    }

    /**
     * @brief Performs backward mixture-of-experts grouped matrix multiplication.
     *
     * Computes `dweight` from `dOutput`, `token`, and `firstTokenOffset`. NONE-mode
     * routing only — there is no mode/top_k/token-index/token-ks support. `dweight` is
     * shaped `[firstTokenOffset.dim[0], token.dim[2], dOutput.dim[2]]`; leaving its
     * dimensions unset infers that shape, and supplying them validates against it.
     *
     * @param dOutput Output gradient, shaped `[1, tokens, N]`.
     * @param token Token activations, shaped `[1, tokens, K]`.
     * @param firstTokenOffset First routed-token offset for every expert, shaped `[experts, 1, 1]`.
     * @param attributes Operation configuration.
     * @return Weight gradient tensor.
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes>
        moe_grouped_matmul_bwd(std::shared_ptr<TensorAttributes> dOutput,
                               std::shared_ptr<TensorAttributes> token,
                               std::shared_ptr<TensorAttributes> firstTokenOffset,
                               MoeGroupedMatmulBwdAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("MoeGroupedMatmulBwd_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(dOutput, attributes.get_name(), "::DOUTPUT");
        nameInputIfUnset(token, attributes.get_name(), "::TOKEN");
        nameInputIfUnset(firstTokenOffset, attributes.get_name(), "::FIRST_TOKEN_OFFSET");

        auto dweight = outputTensor(attributes.get_name() + "::DWEIGHT");

        attributes.set_doutput(std::move(dOutput));
        attributes.set_token(std::move(token));
        attributes.set_first_token_offset(std::move(firstTokenOffset));
        attributes.set_dweight(dweight);

        _sub_nodes.emplace_back(
            std::make_shared<MoeGroupedMatmulBwdNode>(std::move(attributes), graph_attributes));

        return dweight;
    }

    /** @brief Add a custom operation to the graph
     *
     * Custom ops let users coordinate directly with plugins without requiring
     * hipDNN to understand the operation. hipDNN transports the tensor I/O
     * topology and an opaque byte payload, and the target plugin interprets
     * the payload.
     *
     * @param inputs Input tensors (variable length)
     * @param numOutputs Number of output tensors to create
     * @param attributes Custom op configuration including opaque payload
     * @return Vector of output tensors
     *
     * @note This operation requires a matching custom plugin to find an engine.
     *       It will fail engine selection unless a plugin is loaded that explicitly
     *       handles the specified `custom_op_id`.
     *
     * @see hipdnn_frontend::graph::CustomOpAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::vector<std::shared_ptr<TensorAttributes>>
        custom_op(std::vector<std::shared_ptr<TensorAttributes>> inputs,
                  size_t numOutputs,
                  CustomOpAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("CustomOp_" + attributes.get_custom_op_id() + "_"
                                + std::to_string(_sub_nodes.size()));
        }

        for(size_t i = 0; i < inputs.size(); ++i)
        {
            if(inputs[i] && inputs[i]->get_name().empty())
            {
                inputs[i]->set_name(attributes.get_name() + "::input_" + std::to_string(i));
            }
        }

        std::vector<std::shared_ptr<TensorAttributes>> outputTensors;
        outputTensors.reserve(numOutputs);
        for(size_t i = 0; i < numOutputs; ++i)
        {
            outputTensors.push_back(
                outputTensor(attributes.get_name() + "::output_" + std::to_string(i)));
        }

        attributes.set_inputs(std::move(inputs));
        attributes.set_outputs(outputTensors);

        _sub_nodes.emplace_back(
            std::make_shared<CustomOpNode>(std::move(attributes), graph_attributes));

        return outputTensors;
    }

#ifdef HIPDNN_ENABLE_SDPA
    /** @brief Scaled dot-product attention forward pass
     *
     * Computes scaled dot-product attention:
     * @code
     * Attention(Q, K, V) = softmax(scale * Q * K^T) * V
     * @endcode
     *
     * `scale` comes from the attributes and is 1.0 (no scaling) when none is set.
     *
     * Supports optional causal masking, attention bias, dropout, paged
     * attention, and FP8 quantization via descale/scale tensors.
     *
     * @param q Query tensor [B, H, S_q, D]
     * @param k Key tensor [B, H, S_kv, D]
     * @param v Value tensor [B, H, S_kv, D]
     * @param attributes Configuration: masking, dropout, attention scale,
     *        paged attention, and other SDPA options
     * @return [o, stats]: Output tensor [B, H, S_q, D] and optional softmax
     *         statistics (nullptr if generate_stats is not set)
     *
     * @see hipdnn_frontend::graph::SdpaAttributes
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    std::array<std::shared_ptr<TensorAttributes>, 2> sdpa(std::shared_ptr<TensorAttributes> q,
                                                          std::shared_ptr<TensorAttributes> k,
                                                          std::shared_ptr<TensorAttributes> v,
                                                          SdpaAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("SdpaFwd_" + std::to_string(_sub_nodes.size()));
        }
        if(attributes.unfuse_fma_hint)
        {
            HIPDNN_FE_LOG_WARN("Ignoring SDPA unfuse-FMA hint on node '"
                               << attributes.get_name() << "'; hipDNN selects fusion internally");
        }
        nameInputIfUnset(q, attributes.get_name(), "::Q");
        nameInputIfUnset(k, attributes.get_name(), "::K");
        nameInputIfUnset(v, attributes.get_name(), "::V");

        const auto o = outputTensor(attributes.get_name() + "::O");
        std::array<std::shared_ptr<TensorAttributes>, 2> ret = {o, nullptr};

        attributes.set_q(std::move(q));
        attributes.set_k(std::move(k));
        attributes.set_v(std::move(v));
        attributes.set_o(o);

        if(attributes.generate_stats.has_value() && attributes.generate_stats.value())
        {
            HIPDNN_FE_LOG_INFO("SDPA node '" << attributes.get_name()
                                             << "' is configured to generate stats output.");
            const auto stats = outputTensor(attributes.get_name() + "::STATS");
            attributes.set_stats(stats);
            ret[1] = stats;
        }

        _sub_nodes.emplace_back(
            std::make_shared<SdpaFwdNode>(std::move(attributes), graph_attributes));

        return ret;
    }

    /** @brief Scaled dot-product attention backward pass
     *
     * Computes gradients dQ, dK, dV for the backward pass of SDPA:
     * @code
     * Attention(Q, K, V) = softmax(scale * Q * K^T) * V
     * @endcode
     *
     * `scale` comes from the attributes and is 1.0 (no scaling) when none is set.
     *
     * Requires softmax statistics (logsumexp) from the forward pass, which
     * are generated when the forward pass is configured with
     * `set_generate_stats(true)`.
     *
     * @param q Query tensor from forward pass [B, H, S_q, D]
     * @param k Key tensor from forward pass [B, H, S_kv, D]
     * @param v Value tensor from forward pass [B, H, S_kv, D]
     * @param o Output tensor from forward pass [B, H, S_q, D]
     * @param dO Upstream gradient tensor [B, H, S_q, D]
     * @param stats Softmax statistics (logsumexp) from forward pass [B, H, S_q, 1]
     * @param attributes Configuration: masking, dropout, attention scale
     * @return Array of 3 output tensors:
     *         - [0] dQ: Gradient w.r.t. query [B, H, S_q, D]
     *         - [1] dK: Gradient w.r.t. key [B, H, S_kv, D]
     *         - [2] dV: Gradient w.r.t. value [B, H, S_kv, D]
     *
     * @see hipdnn_frontend::graph::SdpaBackwardAttributes, hipdnn_frontend::graph::SdpaAttributes
     */
    std::array<std::shared_ptr<TensorAttributes>, 3>
        sdpa_backward(std::shared_ptr<TensorAttributes> q, // NOLINT
                      std::shared_ptr<TensorAttributes> k,
                      std::shared_ptr<TensorAttributes> v,
                      std::shared_ptr<TensorAttributes> o,
                      std::shared_ptr<TensorAttributes> dO,
                      std::shared_ptr<TensorAttributes> stats,
                      SdpaBackwardAttributes attributes)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("SdpaBwd_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(q, attributes.get_name(), "::Q");
        nameInputIfUnset(k, attributes.get_name(), "::K");
        nameInputIfUnset(v, attributes.get_name(), "::V");
        nameInputIfUnset(dO, attributes.get_name(), "::dO");

        const auto dq = outputTensor(attributes.get_name() + "::dQ");
        const auto dk = outputTensor(attributes.get_name() + "::dK");
        const auto dv = outputTensor(attributes.get_name() + "::dV");

        attributes.set_q(std::move(q));
        attributes.set_k(std::move(k));
        attributes.set_v(std::move(v));
        attributes.set_o(std::move(o));
        attributes.set_do(std::move(dO));
        attributes.set_stats(std::move(stats));
        attributes.set_dq(dq);
        attributes.set_dk(dk);
        attributes.set_dv(dv);

        _sub_nodes.emplace_back(
            std::make_shared<SdpaBwdNode>(std::move(attributes), graph_attributes));

        return {dq, dk, dv};
    }
#endif // HIPDNN_ENABLE_SDPA

    /** @brief Resample forward pass
     *
     * Applies a pooling-style resample operation over the spatial dimensions of the input tensor.
     * Supported modes include max pooling and average pooling with either excluded or included
     * padding.
     *
     * Example for 2D max pooling (using NCHW notation for illustration):
     * @code
     * y[n,c,oh,ow] = max_{r,s} x[n, c,
     *                            oh*stride_h + r - pre_pad_h,
     *                            ow*stride_w + s - pre_pad_w]
     *
     * output_dim = floor((input + pre_padding + post_padding - window) / stride) + 1
     * @endcode
     *
     * @param x Input activation tensor (batch, channels, spatial dimensions)
     * @param attributes Resample parameters: mode, padding mode, pre/post padding, stride,
     *        window size, and optional max-pool index generation
     * @return Array of 2 output tensors:
     *         - [0] y: Resampled output tensor
     *         - [1] index: Max-pool indices when requested; nullptr otherwise
     *
      * @see hipdnn_frontend::graph::ResampleFwdAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::array<std::shared_ptr<TensorAttributes>, 2> resample(std::shared_ptr<TensorAttributes> x,
                                                              ResampleFwdAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ResampleFwd_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");

        const auto y = outputTensor(attributes.get_name() + "::Y");
        std::shared_ptr<TensorAttributes> index = nullptr;
        const bool generateIndex = attributes.get_generate_index().value_or(false);
        if(generateIndex && attributes.get_resample_mode() == ResampleMode::MAXPOOL)
        {
            index = outputTensor(attributes.get_name() + "::Index");
            // Index tensor needs to be an integer data type, default to int32.
            index->set_data_type(DataType::INT32);
            attributes.set_index(index);
        }

        attributes.set_x(std::move(x));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<ResampleFwdNode>(std::move(attributes), graph_attributes));

        return {y, index};
    }

    /** @brief Resample forward pass without index generation
     *
     * Applies a pooling-style resample operation over the spatial dimensions of the input tensor.
     * Supported modes include max pooling and average pooling with either excluded or included
     * padding.
     *
     * Example for 2D max pooling (using NCHW notation for illustration):
     * @code
     * y[n,c,oh,ow] = max_{r,s} x[n, c,
     *                            oh*stride_h + r - pre_pad_h,
     *                            ow*stride_w + s - pre_pad_w]
     *
     * output_dim = floor((input + pre_padding + post_padding - window) / stride) + 1
     * @endcode
     *
     * @param x Input activation tensor (batch, channels, spatial dimensions)
     * @param attributes Resample parameters: mode, padding mode, pre/post padding, stride,
     *        window size. Optional max-pool index generation parameter is ignored.
     * @return y Resampled output tensor
     *
     * @see hipdnn_frontend::graph::ResampleFwdAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> resample_fwd(std::shared_ptr<TensorAttributes> x,
                                                   ResampleFwdAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ResampleFwd_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");

        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_generate_index(false);
        attributes.set_x(std::move(x));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<ResampleFwdNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /**
     * @brief Add a resample backward (pooling gradient) operation to the graph
     *
     * @param dy: Input gradient tensor
     * @param attributes: Resample backward operation attributes
     * @param index: Optional max-pool index tensor produced by resample_fwd
     * @return dx: Output gradient tensor
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> resample_bwd(std::shared_ptr<TensorAttributes> dy,
                                                   ResampleBwdAttributes attributes,
                                                   std::shared_ptr<TensorAttributes> index
                                                   = nullptr)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ResampleBwd_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(dy, attributes.get_name(), "::DY");
        nameInputIfUnset(index, attributes.get_name(), "::INDEX");

        auto dx = outputTensor(attributes.get_name() + "::DX");

        attributes.set_dy(std::move(dy));
        if(index)
        {
            attributes.set_index(std::move(index));
        }
        attributes.set_dx(dx);

        _sub_nodes.emplace_back(
            std::make_shared<ResampleBwdNode>(std::move(attributes), graph_attributes));

        return dx;
    }

    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> conv_fprop(std::shared_ptr<TensorAttributes> x,
                                                 std::shared_ptr<TensorAttributes> w,
                                                 ConvFpropAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ConvolutionFprop_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");
        nameInputIfUnset(w, attributes.get_name(), "::W");

        auto y = outputTensor(attributes.get_name() + "::Y");

        attributes.set_x(std::move(x));
        attributes.set_w(std::move(w));
        attributes.set_y(y);

        _sub_nodes.emplace_back(
            std::make_shared<ConvolutionFpropNode>(std::move(attributes), graph_attributes));

        return y;
    }

    /** @brief Convolution data gradient (backward data)
     *
     * Computes the gradient of the loss with respect to the convolution input,
     * given the output gradient and the filter weights. Used during
     * backpropagation.
     *
     * Example for 2D (using NCHW notation for illustration):
     * @code
     * dx[n,c,h,w] = sum_k,r,s  dy[n, k, p, q] * w[k, c, r, s]
     *   where p = (h + pad_h - r*dilation_h) / stride_h  (integer, in [0, H_out))
     *         q = (w + pad_w - s*dilation_w) / stride_w  (integer, in [0, W_out))
     * @endcode
     *
     * @param dy Upstream gradient (loss gradient w.r.t. conv output)
     * @param w Filter/weight tensor
     * @param attributes Convolution parameters: padding, stride, dilation
     *        (must match forward pass)
     * @return dx: Gradient w.r.t. input (same shape as forward input)
     *
     * @note The returned `dx` tensor's dimensions must be set explicitly with
     *       `set_dim(...)` before graph validation/build. If `dx` dimensions are
     *       provided and strides are omitted, hipDNN infers the tensor strides.
     *
     * @see hipdnn_frontend::graph::ConvDgradAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> conv_dgrad(std::shared_ptr<TensorAttributes> dy,
                                                 std::shared_ptr<TensorAttributes> w,
                                                 ConvDgradAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ConvolutionDgrad_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(dy, attributes.get_name(), "::DY");
        nameInputIfUnset(w, attributes.get_name(), "::W");

        auto dx = outputTensor(attributes.get_name() + "::DX");

        attributes.set_dy(std::move(dy));
        attributes.set_w(std::move(w));
        attributes.set_dx(dx);

        _sub_nodes.emplace_back(
            std::make_shared<ConvolutionDgradNode>(std::move(attributes), graph_attributes));

        return dx;
    }

    /** @brief Convolution weight gradient (backward weights)
     *
     * Computes the gradient of the loss with respect to the filter weights,
     * given the output gradient and the original input. Used during
     * backpropagation.
     *
     * Example for 2D (using NCHW notation for illustration):
     * @code
     * dw[k,c,r,s] = sum_n,p,q  dy[n, k, p, q] * x[n, c, h, w]
     *   where h = p*stride_h - pad_h + r*dilation_h
     *         w = q*stride_w - pad_w + s*dilation_w
     * @endcode
     *
     * @param dy Upstream gradient (loss gradient w.r.t. conv output)
     * @param x Original input activation tensor
     * @param attributes Convolution parameters: padding, stride, dilation
     *        (must match forward pass)
     * @return dw: Gradient w.r.t. filter weights (same shape as forward weights)
     *
     * @note The returned `dw` tensor's dimensions must be set explicitly with
     *       `set_dim(...)` before graph validation/build. If `dw` dimensions are
     *       provided and strides are omitted, hipDNN infers the tensor strides.
     *
     * @see hipdnn_frontend::graph::ConvWgradAttributes
     */
    // NOLINTBEGIN(readability-identifier-naming)
    std::shared_ptr<TensorAttributes> conv_wgrad(std::shared_ptr<TensorAttributes> dy,
                                                 std::shared_ptr<TensorAttributes> x,
                                                 ConvWgradAttributes attributes)
    // NOLINTEND(readability-identifier-naming)
    {
        if(attributes.get_name().empty())
        {
            attributes.set_name("ConvolutionWgrad_" + std::to_string(_sub_nodes.size()));
        }
        nameInputIfUnset(x, attributes.get_name(), "::X");
        nameInputIfUnset(dy, attributes.get_name(), "::DY");

        auto dw = outputTensor(attributes.get_name() + "::DW");

        attributes.set_x(std::move(x));
        attributes.set_dy(std::move(dy));
        attributes.set_dw(dw);

        _sub_nodes.emplace_back(
            std::make_shared<ConvolutionWgradNode>(std::move(attributes), graph_attributes));

        return dw;
    }

    /**
     * @brief Set the preferred engine ID for execution plan selection
     *
     * The preference is soft. When the ID is among the ranked candidates its plan
     * becomes the active plan that build_plans() compiles. If that plan fails to
     * finalize for any reason, the other ranked plans are tried from the top of
     * the list and the engine that ends up serving the graph may differ; read it
     * with @c get_execution_plan_engine_id() or @c get_plan_name().
     *
     * @param engineId Engine ID to prefer, or std::nullopt to clear
     * @return Reference to this Graph for method chaining
     */
    // NOLINTBEGIN(readability-identifier-naming)
    Graph& set_preferred_engine_id_ext(std::optional<int64_t> engineId)
    // NOLINTEND(readability-identifier-naming)
    {
        _preferredEngineId = engineId;
        return *this;
    }

    /**
     * @brief Set the preferred engine by name
     *
     * The name is resolved to an engine ID here, not at plan-build time, so
     * @c get_preferred_engine_id_ext() returns a value as soon as this returns.
     * At plan-build time that ID is matched against the ranked candidates, and
     * selection falls back to the heuristics' own top choice if none carries it.
     *
     * Resolution goes through @c engineNameOrIdToId, so the hexadecimal ID an
     * unnamed engine displays under resolves to that engine rather than to the
     * hash of its spelling. Only the ID survives a round trip through a backend
     * graph descriptor, so this is what keeps such a preference from being
     * silently dropped on deserialize.
     *
     * The preference is soft. If the preferred engine's plan fails to finalize
     * for any reason, build_plans() falls back to another ranked engine, scanning
     * from the top of the list; read the engine that serves the graph with
     * @c get_execution_plan_engine_id() or @c get_plan_name().
     *
     * @param engineName Engine name to look up; empty string clears the preference
     * @return Reference to this Graph for method chaining
     */
    // NOLINTBEGIN(readability-identifier-naming)
    Graph& set_preferred_engine_id_ext(const std::string& engineName)
    // NOLINTEND(readability-identifier-naming)
    {
        if(engineName.empty())
        {
            _preferredEngineId = std::nullopt;
            HIPDNN_FE_LOG_INFO("Cleared preferred engine ID (empty string)");
            return *this;
        }

        auto engineId = hipdnn_data_sdk::utilities::engineNameOrIdToId(engineName);
        _preferredEngineId = engineId;

        HIPDNN_FE_LOG_INFO("Engine name '" << engineName << "' mapped to ID: " << engineId);
        return *this;
    }

    /**
     * @brief Choose the ranking metric engine selection and kernel choice optimize.
     *
     * @c "tflops" ranks higher first; @c "time" (milliseconds) lower first (RFC 0019 §4.4).
     * Engine order follows it under every heuristic mode while an applicable engine has a
     * model for the metric; engines with none rank last. HeuristicMode A (the default) ranks
     * by ModeA, B by ModeB; FALLBACK is model-free and ignores the metric for engine order.
     * An engine that ranks its own kernels ranks them by it in every mode. Applies to later
     * heuristic queries and explicit-engine configurations; HIPDNN_HEUR_RANKING_METRIC
     * overrides it for heuristic selection.
     *
     * @param metric A registered ranking metric name
     * @return ErrorCode::INVALID_VALUE, with the metric unchanged, for an unregistered name
     */
    // NOLINTNEXTLINE(readability-identifier-naming)
    Error set_ranking_metric(std::string metric)
    {
        if(hipdnn_data_sdk::utilities::findRankingMetric(metric) == nullptr)
        {
            return {ErrorCode::INVALID_VALUE, "Unregistered ranking metric '" + metric + "'"};
        }
        _rankingMetric = std::move(metric);
        return {};
    }

    /// The ranking metric this Graph requests: the one passed to set_ranking_metric(), or
    /// the registry default ("tflops") when none was.
    std::string get_ranking_metric() const // NOLINT(readability-identifier-naming)
    {
        return _rankingMetric.empty()
                   ? std::string(hipdnn_data_sdk::utilities::DEFAULT_RANKING_METRIC)
                   : _rankingMetric;
    }

#ifdef HIPDNN_ENABLE_SDPA
    /// Enable or disable runtime tensor-shape overrides for this graph.
    Graph& set_override_shape_enabled(bool enabled) // NOLINT(readability-identifier-naming)
    {
        const auto* execPlanCheck = activeExecutionPlanPtr();
        if((_graphDesc && _graphDesc->valid())
           || (execPlanCheck != nullptr && execPlanCheck->valid()))
        {
            HIPDNN_FE_LOG_WARN(
                "set_override_shape_enabled() called after graph descriptors or execution plans "
                "were created. Rebuild the graph for this flag to affect backend plugin "
                "selection and execution-plan override eligibility.");
        }
        _isOverrideShapeEnabled = enabled;
        return *this;
    }

    /// Whether this graph has opted into runtime tensor-shape overrides.
    bool is_override_shape_enabled() const // NOLINT(readability-identifier-naming)
    {
        return _isOverrideShapeEnabled;
    }
#endif // HIPDNN_ENABLE_SDPA

    /**
     * @brief Create a new tensor with similar properties to an existing tensor
     * @param tensor The tensor to copy properties from
     * @param name Optional name for the new tensor
     * @return Shared pointer to the newly created TensorAttributes
     *
     * Creates a new TensorAttributes object by copying properties from the provided
     * tensor, but clears the UID and optionally assigns a new name. This is useful
     * for creating tensors with similar dimensions and data types but representing
     * different data.
     *
     * @code{.cpp}
     * // Create a tensor similar to x but with a different UID
     * auto y = Graph::tensor_like(x, "output");
     * y->set_uid(2);
     * @endcode
     *
     * @see tensor() for creating a tensor with all properties preserved
     */
    // NOLINTBEGIN(readability-identifier-naming)
    static std::shared_ptr<TensorAttributes>
        tensor_like(const std::shared_ptr<TensorAttributes>& tensor, const std::string& name = "")
    // NOLINTEND(readability-identifier-naming)
    {
        auto newTensor = std::make_shared<TensorAttributes>(*tensor);

        newTensor->clear_uid();
        newTensor->set_name(name);

        return newTensor;
    }

    /**
     * @brief Create a new tensor from existing tensor attributes
     * @param tensor The tensor attributes to copy
     * @return Shared pointer to the newly created TensorAttributes
     *
     * Creates a new TensorAttributes object as a copy of the provided tensor,
     * preserving all properties including UID. This is the standard way to
     * create a tensor for use in graph operations.
     *
     * @code{.cpp}
     * // Create a tensor from attributes
     * auto x = Graph::tensor(TensorAttributes()
     *              .set_dim({1, 64, 28, 28})
     *              .set_stride({50176, 784, 28, 1})
     *              .set_data_type(DataType::HALF)
     *              .set_uid(0));
     * @endcode
     *
     * @note This creates a tensor descriptor (shape, type, strides) only.
     *       No device memory is allocated. Device pointers are provided
     *       at execution time via the variant pack.
     *
     * @see execute() for passing device memory pointers at execution time
     * @see tensor_like() for creating a tensor with cleared UID and custom name
     */
    static std::shared_ptr<TensorAttributes> tensor(const TensorAttributes& tensor)
    {
        auto newTensor = std::make_shared<TensorAttributes>(tensor);

        return newTensor;
    }

    /**
     * @brief Create a pass-by-value scalar tensor with an explicit mode
     * @tparam T Scalar type
     * @param scalar The scalar value
     * @param type RUNTIME_PARAM => runtime-with-default; COMPILE_TIME_CONST => compile-time constant
     * @return Shared pointer to the created tensor attributes
     */
    template <typename T>
    static std::shared_ptr<TensorAttributes> tensor(const T& scalar, ScalarType type)
    {
        return tensor(TensorAttributes(scalar, type));
    }
};

} // namespace hipdnn_frontend::graph
