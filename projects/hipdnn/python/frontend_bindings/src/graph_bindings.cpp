// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "bindings.hpp"
#include "cudnn_compat.hpp"
#include "dlpack_adapter.hpp"

#include <hipdnn_frontend/Graph.hpp>
#include <hipdnn_frontend/attributes/BatchnormAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributes.hpp>
#include <hipdnn_frontend/attributes/BatchnormInferenceAttributesVarianceExt.hpp>
#include <hipdnn_frontend/attributes/BlockScaleDequantizeAttributes.hpp>
#include <hipdnn_frontend/attributes/BlockScaleQuantizeAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionDgradAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionFpropAttributes.hpp>
#include <hipdnn_frontend/attributes/ConvolutionWgradAttributes.hpp>
#include <hipdnn_frontend/attributes/CustomOpAttributes.hpp>
#include <hipdnn_frontend/attributes/LayernormAttributes.hpp>
#include <hipdnn_frontend/attributes/LayernormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/MoeGroupedMatmulAttributes.hpp>
#include <hipdnn_frontend/attributes/PointwiseAttributes.hpp>
#include <hipdnn_frontend/attributes/RMSNormAttributes.hpp>
#include <hipdnn_frontend/attributes/RMSNormBackwardAttributes.hpp>
#include <hipdnn_frontend/attributes/ReductionAttributes.hpp>
#include <hipdnn_frontend/attributes/ResampleBwdAttributes.hpp>
#include <hipdnn_frontend/attributes/ResampleFwdAttributes.hpp>
#include <hipdnn_frontend/autotune/AutotuneTypes.hpp>
#include <hipdnn_frontend/autotune/PlanSpec.hpp>
#include <hipdnn_frontend/knob/Knob.hpp>
#include <hipdnn_frontend/knob/KnobSetting.hpp>
#ifdef HIPDNN_ENABLE_SDPA
#include <hipdnn_frontend/attributes/SdpaAttributes.hpp>
#include <hipdnn_frontend/attributes/SdpaBackwardAttributes.hpp>
#endif
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <utility>

namespace nb = nanobind;
using namespace hipdnn_frontend;

namespace
{

// Shared body for the autotune() binding. variant_pack keys may be tensor UIDs or
// tensors, and values take the same kinds as execute(), so the conversion happens
// here, while the GIL is still held.
std::vector<AutotuneResult> autotunePy(graph::Graph& g,
                                       const nb::object& handle,
                                       const nb::dict& variantPack,
                                       const nb::object& workspace,
                                       std::optional<int64_t> workspaceSize,
                                       const AutotuneConfig& config,
                                       const AutotuneStorageConfig& storageConfig)
{
    const auto handlePtr = handle.attr("get")();
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

    const auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
    void* workspacePtr = hipdnn_python::workspacePointer(workspace);

    // Benchmarking touches no Python object: config/settings are native types, and
    // AutotuneConfig::rankingFn (the one field that could call back into Python) is
    // deliberately unbound, so nothing here needs to reacquire the GIL mid-loop. This
    // can run for minutes across many candidates, so release it for the duration:
    // other Python threads proceed, and a pending Ctrl-C is delivered promptly
    // instead of waiting for the whole benchmarking loop to finish.
    std::vector<AutotuneResult> results;
    Error err;
    {
        const nb::gil_scoped_release release;
        err = workspaceSize
                  ? g.autotune(rawHandle,
                               cppVariantPack,
                               workspacePtr,
                               *workspaceSize,
                               config,
                               storageConfig,
                               &results)
                  : g.autotune(
                        rawHandle, cppVariantPack, workspacePtr, config, storageConfig, &results);
    }
    if(err.is_bad())
    {
        throw std::runtime_error("Autotune failed: " + err.get_message());
    }
    return results;
}

// Shared body for the autotune_exhaustive_sweep() binding. Forces exhaustive mode and
// benchmarking, accepts no sweep/variant parameter, and returns both the per-engine
// results and the exact-match cache write outcome as a tuple, since nanobind does not
// expose C++ out-parameters to Python.
// Only a UID-keyed variant pack reaches C++, because Graph::autotuneExhaustiveSweep()
// itself takes only that form; tensor keys are mapped to their UIDs first.
std::pair<std::vector<AutotuneResult>, AutotuneCacheWriteOutcome>
    autotuneExhaustiveSweepPy(graph::Graph& g,
                              const nb::object& handle,
                              const nb::dict& variantPack,
                              const nb::object& workspace,
                              int64_t workspaceSize,
                              const AutotuneConfig& config,
                              const AutotuneStorageConfig& storageConfig)
{
    const auto handlePtr = handle.attr("get")();
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

    const auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
    void* workspacePtr = hipdnn_python::workspacePointer(workspace);

    // Same rationale as autotunePy: benchmarking touches no Python object, so the GIL
    // can be released for the duration of what may be a minutes-long call.
    std::vector<AutotuneResult> results;
    AutotuneCacheWriteOutcome outcome
        = AutotuneCacheWriteOutcome::NOT_ATTEMPTED_NO_SUCCESSFUL_ENGINE;
    Error err;
    {
        const nb::gil_scoped_release release;
        err = g.autotuneExhaustiveSweep(rawHandle,
                                        cppVariantPack,
                                        workspacePtr,
                                        workspaceSize,
                                        config,
                                        storageConfig,
                                        &results,
                                        &outcome);
    }
    if(err.is_bad())
    {
        throw std::runtime_error("autotune_exhaustive_sweep failed: " + err.get_message());
    }
    return {results, outcome};
}

// Shared bodies for bindings that are registered twice: once with hipDNN's
// parameter name and once more, after every existing overload, with cuDNN's.
Error executePlanAtIndexPy(const graph::Graph& g,
                           const nb::object& handle,
                           const nb::dict& variantPack,
                           const nb::object& workspace,
                           int64_t planIndex)
{
    const auto handlePtr = handle.attr("get")();
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

    const auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
    void* workspacePtr = hipdnn_python::workspacePointer(workspace);

    return g.execute_plan_at_index(rawHandle, cppVariantPack, workspacePtr, planIndex);
}

int64_t workspaceSizePlanAtIndexPy(const graph::Graph& g, int64_t planIndex)
{
    int64_t size = 0;
    const auto err = g.get_workspace_size_plan_at_index(planIndex, size);
    if(err.is_bad())
    {
        throw std::runtime_error("Failed to get workspace size for plan: " + err.get_message());
    }
    return size;
}

std::string planNameAtIndexPy(const graph::Graph& g, int64_t planIndex, const nb::object& handle)
{
    std::string name;
    const auto err
        = g.get_plan_name_at_index(hipdnn_python::rawHandleOrNull(handle), planIndex, name);
    if(err.is_bad())
    {
        throw std::runtime_error("Failed to get plan name: " + err.get_message());
    }
    return name;
}

std::shared_ptr<graph::TensorAttributes> tensorLikePy(nb::handle tensor, const std::string& name)
{
    if(nb::isinstance<graph::TensorAttributes>(tensor))
    {
        return graph::Graph::tensor_like(nb::cast<std::shared_ptr<graph::TensorAttributes>>(tensor),
                                         name);
    }
    return hipdnn_python::tensorAttributesFromDlpack(tensor, name);
}

// cuDNN's pygraph.tensor(). reordering_type is a cuDNN feature hipDNN tensors do
// not have, so it accepts only None.
std::shared_ptr<graph::TensorAttributes>
    cudnnTensorPy(const std::vector<int64_t>& dim,
                  const std::vector<int64_t>& stride,
                  nb::handle dataType,
                  bool isVirtual,
                  bool isPassByValue,
                  const std::shared_ptr<graph::TensorAttributes>& raggedOffset,
                  nb::handle reorderingType,
                  const std::string& name,
                  int64_t uid)
{
    hipdnn_python::requireNone(reorderingType, "reordering_type");

    const auto type = hipdnn_python::dataTypeFromObject(dataType);
    if(!type)
    {
        throw nb::type_error("data_type must be a hipdnn.DataType or a torch/numpy dtype");
    }

    auto tensor = std::make_shared<graph::TensorAttributes>();
    tensor->set_dim(dim)
        .set_stride(stride)
        .set_data_type(*type)
        .set_is_virtual(isVirtual)
        .set_is_pass_by_value(isPassByValue)
        .set_ragged_offset(raggedOffset)
        .set_name(name);
    if(uid != -1)
    {
        tensor->set_uid(uid);
    }
    return tensor;
}

template <typename T>
std::shared_ptr<graph::TensorAttributes> tensorScalar(T value, graph::ScalarType scalarType)
{
    return graph::Graph::tensor(value, scalarType);
}

} // namespace

void graphBindings(nb::module_& m)
{
    nb::class_<graph::Graph> graphClass(m, "Graph");
    graphClass.def(nb::init<>())
        .def("validate", &graph::Graph::validate)
        .def("checkNoDuplicateTensorIds", &graph::Graph::checkNoDuplicateTensorIds)
        .def("topologicallySortGraph", &graph::Graph::topologicallySortGraph)
        .def("checkTensorUidsSet", &graph::Graph::checkTensorUidsSet)
        .def("getTensorsByUid",
             &graph::Graph::getTensorsByUid,
             "Return a dict mapping tensor UID to TensorAttributes for every tensor in "
             "the graph.")
        .def("getTensorsByName",
             &graph::Graph::getTensorsByName,
             "Return a dict mapping tensor name to TensorAttributes for every named "
             "tensor in the graph. Unnamed tensors are omitted.")
        .def(
            "build_operation_graph",
            [](graph::Graph& g, const nb::object& handle) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));
                return g.build_operation_graph(rawHandle);
            },
            nb::arg("handle"),
            "Build the operation graph with the given handle")
        .def("create_execution_plans",
             &graph::Graph::create_execution_plans,
             nb::arg("modes") = std::vector<HeuristicMode>{HeuristicMode::A},
             "Create execution plans with specified heuristic modes")
        .def("create_execution_plan_ext",
             &graph::Graph::create_execution_plan_ext,
             nb::arg("engine_id"),
             nb::arg("knob_settings") = std::vector<KnobSetting>{},
             "Hard-select an engine: create/select the execution plan descriptor for "
             "this exact engine id, optionally overriding its knobs (call build_plans() "
             "to finalize). Knobs the engine does not expose are ignored with a warning; "
             "a value that violates a knob's constraint, or an engine that is not "
             "valid/applicable, returns an Error whose is_bad() is set (no heuristic "
             "fallback).")
        .def(
            "get_execution_plan_engine_id",
            [](const graph::Graph& g) {
                int64_t engineId = 0;
                const auto err = g.get_execution_plan_engine_id(engineId);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get execution plan engine id: "
                                             + err.get_message());
                }
                return engineId;
            },
            "Engine id actually backing the built execution plan (ground truth; "
            "detects a silent soft-preference fallback).")
        .def(
            "get_ranked_engine_ids",
            [](graph::Graph& g, const std::vector<HeuristicMode>& modes) {
                std::vector<int64_t> ids;
                const auto err = g.get_ranked_engine_ids(ids, modes);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get ranked engine ids: "
                                             + err.get_message());
                }
                return ids;
            },
            nb::arg("modes") = std::vector<HeuristicMode>{HeuristicMode::A},
            "Get ranked engine IDs for the built operation graph. Requires "
            "build_operation_graph() to have been called first.")
        .def(
            "get_behavior_notes_for_engine",
            [](graph::Graph& g, int64_t engineId) {
                std::vector<BehaviorNote> notes;
                const auto err = g.get_behavior_notes_for_engine(engineId, notes);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get behavior notes for engine: "
                                             + err.get_message());
                }
                std::vector<BehaviorNote> knownNotes;
                knownNotes.reserve(notes.size());
                for(const auto note : notes)
                {
                    if(isKnownBehaviorNote(note))
                    {
                        knownNotes.push_back(note);
                    }
                }
                return knownNotes;
            },
            nb::arg("engine_id"),
            "Get behavior notes for an engine applicable to the built operation graph.")
        .def(
            "get_numerical_notes_for_engine",
            [](graph::Graph& g, int64_t engineId) {
                std::vector<NumericalNote> notes;
                const auto err = g.get_numerical_notes_for_engine(engineId, notes);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get numerical notes for engine: "
                                             + err.get_message());
                }
                std::vector<NumericalNote> knownNotes;
                knownNotes.reserve(notes.size());
                for(const auto note : notes)
                {
                    if(isKnownNumericalNote(note))
                    {
                        knownNotes.push_back(note);
                    }
                }
                return knownNotes;
            },
            nb::arg("engine_id"),
            "Get numerical notes for an engine applicable to the built operation graph.")
        .def("check_support",
             &graph::Graph::check_support,
             "Check that the graph is supported. With no engine filter set, checks that an "
             "execution plan exists. With a filter set (deselect_engines, a note filter, "
             "deselect_workspace_greater_than), returns OK when at least one created plan "
             "passes the filters, in ranked order, and otherwise an error with code "
             "GRAPH_EXECUTION_PLAN_CREATION_FAILED that lists each skip reason, or the error "
             "of a failed note read. Finalizes nothing and marks nothing.")
        .def("build_plans",
             &graph::Graph::build_plans,
             nb::arg("policy") = BuildPlanPolicy::HEURISTICS_CHOICE,
             "Finalize execution plans. Every engine filter applies (deselect_engines, the "
             "note filters, deselect_workspace_greater_than against the engine-config "
             "workspace); a plan a filter removes is never finalized. HEURISTICS_CHOICE "
             "compiles the active plan (the preferred engine's plan when it is among the "
             "ranked candidates, otherwise the top-ranked plan). If a filter removes it or "
             "it fails to finalize for any reason, the other ranked plans are tried, from "
             "the top of the list; the first that passes the filters and finalizes becomes "
             "active, so a filter can replace the preferred engine. A plan that finalizes "
             "over the workspace limit despite its engine config is rejected and the walk "
             "moves on. If no plan is built, an error with code "
             "GRAPH_EXECUTION_PLAN_CREATION_FAILED lists every skipped or failed engine and "
             "its reason, and the active plan is unchanged. A repeated HEURISTICS_CHOICE call "
             "after a plan is built returns success and leaves the active plan unchanged. "
             "ALL evaluates every plan's filters, then compiles the plans that pass, "
             "skipping any that fail; a plan built earlier stays active and is not built "
             "again. It succeeds whenever a plan is active afterwards, even if a new filter "
             "removes that plan.")
        .def(
            "build",
            [](graph::Graph& g,
               const nb::object& handle,
               const std::vector<HeuristicMode>& modes,
               BuildPlanPolicy policy) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));
                return g.build(rawHandle, modes, policy);
            },
            nb::arg("handle"),
            nb::arg("modes") = std::vector<HeuristicMode>{HeuristicMode::FALLBACK},
            nb::arg("policy") = BuildPlanPolicy::HEURISTICS_CHOICE,
            "One-shot graph build: validates, builds the operation graph, creates "
            "execution plans from the given heuristic modes, runs check_support(), "
            "and finalizes with the given policy. Equivalent to calling validate(), "
            "build_operation_graph(), create_execution_plans(), check_support(), and "
            "build_plans() in sequence. Returns an Error after add_engine_*() specs "
            "have been added, since those require the plan-spec autotune path instead.")
        .def(
            "get_workspace_size",
            [](const graph::Graph& g) {
                int64_t workspaceSize = 0;
                const auto result = g.get_workspace_size(workspaceSize);
                if(!result.is_good())
                {
                    throw std::runtime_error("Failed to get workspace size: "
                                             + result.get_message());
                }
                return workspaceSize;
            },
            "Get the workspace size required for graph execution")
        .def(
            "execute",
            [](const graph::Graph& g,
               const nb::object& handle,
               const nb::dict& variantPack,
               const nb::object& workspace) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

                auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
                void* workspacePtr = hipdnn_python::workspacePointer(workspace);

                return g.execute(rawHandle, cppVariantPack, workspacePtr);
            },
            nb::arg("handle"),
            nb::arg("variant_pack"),
            nb::arg("workspace") = 0,
            "Execute the graph with the given handle, variant pack, and optional workspace. "
            "variant_pack keys are tensor UIDs or tensors. Values and workspace may be int "
            "pointers, DeviceBuffer objects, objects with data_ptr(), or __dlpack__ "
            "producers in host, ROCm, or pinned host memory; a runtime pass-by-value "
            "tensor takes a host tensor. Callers must keep producers alive until the HIP "
            "work completes.")
        .def(
            "execute_timed_ext",
            [](const graph::Graph& g,
               const nb::object& handle,
               const nb::dict& variantPack,
               const nb::object& workspace) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

                const auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
                void* workspacePtr = hipdnn_python::workspacePointer(workspace);

                ExecutionTiming timing;
                Error err;
                {
                    const nb::gil_scoped_release release;
                    err = g.execute_timed_ext(rawHandle, cppVariantPack, workspacePtr, timing);
                }
                return std::make_pair(err, timing);
            },
            nb::arg("handle"),
            nb::arg("variant_pack"),
            nb::arg("workspace") = 0,
            "Execute the active plan once and return (Error, ExecutionTiming). "
            "Blocks until timing completes, with no hidden warmup or retry. "
            "Allocate workspace before the call. variant_pack and workspace accept the "
            "same keys and values as execute().\n"
            "On success, quality is DEVICE_ONLY when the stall removed host submission "
            "overhead, UNSTALLED when the stall was not used, or INVALID when the "
            "watchdog invalidated timing after execution completed. A watchdog release "
            "sets timed_out=True and elapsed_ms=None; it does not disable later calls.\n"
            "A bad Error reports execution or profiling failure and invalidates timing. "
            "Profiling can fail after execution; do not assume an error means no work ran.")
        .def("get_execution_plan_count",
             &graph::Graph::get_execution_plan_count,
             "Number of compiled plans, including ones that failed to compile. Use with "
             "build_plans(BuildPlanPolicy.ALL) to drive a manual per-plan tuning loop.")
        .def("get_autotune_workspace_size",
             &graph::Graph::get_autotune_workspace_size,
             "Largest workspace across the compiled, non-barred plans, or 0 when none "
             "compiled. This is the compiled-plan counterpart of "
             "get_estimated_max_workspace_size(), which covers the plan-spec path and "
             "errors when no add_engine_*() spec was added.")
        .def(
            "get_plan_name",
            [](const graph::Graph& g, const nb::object& handle) {
                std::string name;
                const auto err = g.get_plan_name(hipdnn_python::rawHandleOrNull(handle), name);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get plan name: " + err.get_message());
                }
                return name;
            },
            nb::arg("handle") = nb::none(),
            "Engine name of the active plan, for example the autotune winner. Pass the "
            "handle the graph was built with to name plugin-supplied engines; without it "
            "only the built-in registry is consulted and such engines report a hex ID. "
            "Raises RuntimeError when no plan is active.")
        .def("execute_plan_at_index",
             &executePlanAtIndexPy,
             nb::arg("handle"),
             nb::arg("variant_pack"),
             nb::arg("workspace"),
             nb::arg("plan_index"),
             "Execute one compiled plan without making it active. Returns an Error whose "
             "is_bad() is set for an out-of-bounds, barred or uncompiled plan, so a manual "
             "tuning loop can skip it and continue. variant_pack and workspace accept the "
             "same keys and values as execute().")
        .def("get_workspace_size_plan_at_index",
             &workspaceSizePlanAtIndexPy,
             nb::arg("plan_index"),
             "Workspace size cached for one compiled plan. Raises RuntimeError for an "
             "out-of-bounds index; the C++ overload that reports -1 instead is not bound "
             "separately, since the exception already separates that case from a zero size.")
        .def("get_plan_name_at_index",
             &planNameAtIndexPy,
             nb::arg("plan_index"),
             nb::arg("handle") = nb::none(),
             "Engine name backing one compiled plan. Pass the handle the graph was built "
             "with to name plugin-supplied engines; without it only the built-in registry "
             "is consulted and such engines report a hex ID.")
        .def("build_plan_at_index",
             &graph::Graph::build_plan_at_index,
             nb::arg("plan_index"),
             "Compile if needed and make the plan at this index active, so the following "
             "execute() uses it. Returns an Error whose is_bad() is set for an "
             "out-of-bounds, barred or invalid plan.")
        .def(
            "get_engine_configs",
            [](graph::Graph& g, const std::vector<HeuristicMode>& modes, const nb::object& handle) {
                std::vector<EngineConfigInfo> configs;
                const auto err
                    = g.get_engine_configs(hipdnn_python::rawHandleOrNull(handle), configs, modes);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get engine configs: " + err.get_message());
                }
                return configs;
            },
            nb::arg("modes") = std::vector<HeuristicMode>{HeuristicMode::A},
            nb::arg("handle") = nb::none(),
            "Discover engine metadata (id, name, knobs, workspace estimate) for the built "
            "operation graph. Requires build_operation_graph() to have been called first. "
            "Pass the handle the graph was built with to name plugin-supplied engines; "
            "without it engine_name falls back to the built-in registry and reports a hex "
            "ID for engines it does not carry.")
        .def(
            "get_knobs_for_engine",
            [](const graph::Graph& g, int64_t engineId) {
                std::vector<Knob> knobs;
                const auto err = g.get_knobs_for_engine(engineId, knobs);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get knobs for engine: "
                                             + err.get_message());
                }
                return knobs;
            },
            nb::arg("engine_id"),
            "Get the tunable knobs an engine exposes for the built operation graph.")
        .def(
            "get_knob_lookup_for_engine",
            [](const graph::Graph& g, int64_t engineId) {
                std::unordered_map<KnobType_t, Knob> knobs;
                const auto err = g.get_knob_lookup_for_engine(engineId, knobs);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get knob lookup for engine: "
                                             + err.get_message());
                }
                return knobs;
            },
            nb::arg("engine_id"),
            "Same knobs as get_knobs_for_engine(), keyed by knob id for direct lookup.")
        .def(
            "get_estimated_max_workspace_size",
            [](const graph::Graph& g) {
                int64_t maxSize = 0;
                const auto err = g.get_estimated_max_workspace_size(maxSize);
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to get estimated max workspace size: "
                                             + err.get_message());
                }
                return maxSize;
            },
            "Maximum workspace estimate across the plan specs added by add_engine_*(). "
            "Allocate this much workspace before calling autotune().")
        .def("add_engine_configs",
             &graph::Graph::add_engine_configs,
             nb::arg("configs"),
             "Add engine configs (from get_engine_configs()) as autotune plan specs.")
        .def("add_engine",
             &graph::Graph::add_engine,
             nb::arg("engine_id"),
             nb::arg("knob_settings") = std::vector<KnobSetting>{},
             "Add one engine with optional knob settings as an autotune plan spec.")
        .def("add_engines",
             &graph::Graph::add_engines,
             nb::arg("engine_ids"),
             "Add several engines, each with its default knob settings, as plan specs.")
        .def("add_engine_variants",
             &graph::Graph::add_engine_variants,
             nb::arg("variants"),
             "Add one plan spec per EngineVariant (engine id plus explicit knob settings).")
        .def("add_engine_sweep",
             &graph::Graph::add_engine_sweep,
             nb::arg("specs"),
             "Add the Cartesian product of each EngineSweepSpec's knob axes as plan specs.")
        .def("add_all_engines",
             &graph::Graph::add_all_engines,
             nb::arg("modes") = std::vector<HeuristicMode>{HeuristicMode::A},
             "Add every engine applicable to the built operation graph as a plan spec.")
        .def("deselect_workspace_greater_than",
             &graph::Graph::deselect_workspace_greater_than,
             nb::arg("workspace"),
             nb::rv_policy::reference_internal,
             "Bar plans whose engine-config workspace exceeds this many bytes, or whose "
             "engine-config workspace cannot be read while the limit is set. Replaces the "
             "previous limit; a negative value means no limit. The limit persists, applies to "
             "plans created later, and is not reset by creating plans. A plan an earlier "
             "evaluation barred stays barred when a filter is relaxed or cleared, until the "
             "plans are recreated (create_execution_plans(), create_execution_plan_ext(), "
             "rebuilding the operation graph, deserialization or plan-spec autotune()).")
        .def("deselect_engines",
             nb::overload_cast<const std::vector<std::string>&>(&graph::Graph::deselect_engines),
             nb::arg("engine_names"),
             nb::rv_policy::reference_internal,
             "Bar plans belonging to these engine names. Replaces the list it shares with the "
             "ID overload (the last call of either kind wins) and an empty list clears it. "
             "Persists until changed or the Graph is destroyed, and applies to plans created "
             "later. A plan an earlier evaluation barred stays barred until the plans are "
             "recreated.")
        .def("deselect_engines",
             nb::overload_cast<const std::vector<int64_t>&>(&graph::Graph::deselect_engines),
             nb::arg("engine_ids"),
             nb::rv_policy::reference_internal,
             "Bar plans belonging to these engine IDs. Replaces the list it shares with the "
             "name overload (the last call of either kind wins) and an empty list clears it. "
             "Persists until changed or the Graph is destroyed, and applies to plans created "
             "later. A plan an earlier evaluation barred stays barred until the plans are "
             "recreated.")
        .def("select_numeric_notes",
             &graph::Graph::select_numeric_notes,
             nb::arg("notes"),
             nb::rv_policy::reference_internal,
             "Keep only engines that report every one of these NumericalNotes. Appends to "
             "the selected notes; an empty list is a no-op. Engines are read only when a "
             "note filter is set. Returns the graph (cuDNN returns None). Persists until the "
             "Graph is destroyed and applies to plans created later.")
        .def("deselect_numeric_notes",
             &graph::Graph::deselect_numeric_notes,
             nb::arg("notes"),
             nb::rv_policy::reference_internal,
             "Drop engines that report any of these NumericalNotes. Appends to the "
             "deselected notes. See select_numeric_notes for the match rule and lifetime.")
        .def("select_behavior_notes",
             &graph::Graph::select_behavior_notes,
             nb::arg("notes"),
             nb::rv_policy::reference_internal,
             "Keep only engines that report every one of these BehaviorNotes (hipDNN's own "
             "members). See select_numeric_notes for the match rule and lifetime.")
        .def("deselect_behavior_notes",
             &graph::Graph::deselect_behavior_notes,
             nb::arg("notes"),
             nb::rv_policy::reference_internal,
             "Drop engines that report any of these BehaviorNotes. See select_numeric_notes "
             "for the match rule and lifetime.")
        .def("autotune",
             &autotunePy,
             nb::arg("handle"),
             nb::arg("variant_pack"),
             nb::arg("workspace") = 0,
             nb::arg("workspace_size") = nb::none(),
             nb::arg("config") = AutotuneConfig{},
             nb::arg("storage_config") = AutotuneStorageConfig{},
             "Benchmark autotune candidates and return one AutotuneResult per candidate.\n"
             "variant_pack maps tensor UIDs or tensors to the same value kinds execute() "
             "accepts.\n"
             "Pass workspace_size for the plan-spec path added via add_engine_*(), sized "
             "with get_estimated_max_workspace_size(); omit it for the compiled-plan path "
             "built with build_plans(BuildPlanPolicy.ALL), sized with "
             "get_autotune_workspace_size(). The winning plan is left active, so a "
             "following execute() uses it, and get_plan_name() reports it. The winning "
             "plan executes last and the call waits for it, so the caller's buffers hold "
             "its output unless the graph writes one of its own inputs. Raises "
             "RuntimeError if autotuning fails, including a failure of that final run.\n"
             "The two C++ overloads taking a trailing userImpl pointer are not bound: that "
             "argument exists for cuDNN signature compatibility and is ignored, so calling "
             "this method covers them.")
        .def("autotune_exhaustive_sweep",
             &autotuneExhaustiveSweepPy,
             nb::arg("handle"),
             nb::arg("variant_pack"),
             nb::arg("workspace"),
             nb::arg("workspace_size"),
             nb::arg("config") = AutotuneConfig{},
             nb::arg("storage_config") = AutotuneStorageConfig{},
             "Benchmarks every candidate engine for this graph and caches the measured "
             "ranking.\n"
             "Compiles and times every plan spec added via "
             "add_engine_configs()/add_all_engines()/add_engine(), ranks the engines by "
             "measured speed, and writes that order to the exact-match autotune cache. "
             "Takes no sweep/variant argument: populate candidates before calling.\n"
             "This is a FULL sweep, meant to run once so every later run of the same graph "
             "on the same device inherits the order. The cache record is keyed on the graph "
             "and device only -- not on knobs, filters, or the workspace budget -- and is "
             "consulted by every later run of that graph however it is configured. A "
             "ranking is therefore only persisted when the sweep covered every engine a "
             "later run could see, which means two things:\n"
             "  1. One candidate per engine, no knob variants. Use add_engine_configs(), "
             "add_all_engines(), or add_engine() with no knob settings. A record stores "
             "engine ids, so several plan specs for one engine (add_engine_sweep(), "
             "add_engine_variants(), or repeated add_engine() with different knobs) "
             "collapse to one id: the best-ranked variant wins and the winning knob "
             "settings are not recorded. Sweep knobs with autotune() instead, which keeps "
             "them on the active plan.\n"
             "  2. No filtering, and a workspace large enough for every candidate. Leave "
             "config.engine_id_filter empty, apply no deselect filter, and pass a "
             "workspace_size at least as large as get_autotune_workspace_size() reports. "
             "Each of these can hold an applicable engine out of the timing loop while "
             "leaving it a live candidate for a later unrestricted run -- an engine the "
             "ranking never measured. Rather than persist a record that is wrong or "
             "unusable, this call declines the write and reports "
             "AutotuneCacheWriteOutcome.NOT_ATTEMPTED_PARTIAL_SWEEP. The sweep still runs "
             "and still returns its results; only the cache write is skipped.\n"
             "Engines are ranked on AutotuneResult.robust_time_ms -- the mean of a "
             "candidate's iterations after discarding its slow tail -- so the order "
             "reflects what each engine usually costs. A candidate that is normally slower "
             "but occasionally lucky does not outrank a consistently faster one on the "
             "strength of a single good iteration.\n"
             "Two config fields are set by this call and ignored on input: mode "
             "(TuneMode.EXHAUSTIVE) and the priming-failure policy (benchmark unprimed). "
             "Every other field is honoured as given, including strategy.\n"
             "More iterations improve the odds that the genuinely fastest engine ranks "
             "first, at a proportional cost in sweep time. Engines whose true times differ "
             "by a wide margin separate reliably at any count; engines within a few percent "
             "of each other need substantially more iterations to order correctly, because "
             "each measurement carries run-to-run jitter of a similar size. Which dial "
             "applies depends on the strategy you set: config.timed_iterations is the exact "
             "count per candidate under AutotuneStrategy.FIXED_AVERAGE, and is unused under "
             "the default AutotuneStrategy.RUN_UNTIL_STABLE, which instead runs until the "
             "trailing-window variation falls below config.stability_threshold or "
             "config.max_iterations is reached. Set config.strategy = "
             "AutotuneStrategy.FIXED_AVERAGE before raising config.timed_iterations, or the "
             "raise has no effect.\n"
             "The cached order is keyed on this graph's serialized content and the "
             "handle's device. Returns a (results, cache_write_outcome) tuple: the "
             "per-engine AutotuneResult list and the AutotuneCacheWriteOutcome reporting "
             "whether that write happened. The winning plan executes last and the call "
             "waits for it, so the caller's buffers hold its output unless the graph writes "
             "one of its own inputs. Raises RuntimeError if the sweep fails, including a "
             "failure of that final run.")
        .def("set_name", &graph::Graph::set_name, nb::rv_policy::reference_internal)
        .def("set_compute_data_type",
             &graph::Graph::set_compute_data_type,
             nb::rv_policy::reference_internal)
        .def("set_intermediate_data_type",
             &graph::Graph::set_intermediate_data_type,
             nb::rv_policy::reference_internal)
        .def("set_io_data_type", &graph::Graph::set_io_data_type, nb::rv_policy::reference_internal)
        .def("batchnorm",
             &graph::Graph::batchnorm,
             nb::arg("x"),
             nb::arg("scale"),
             nb::arg("bias"),
             nb::arg("attributes"))
        .def("batchnorm_backward",
             &graph::Graph::batchnorm_backward,
             nb::arg("dy"),
             nb::arg("x"),
             nb::arg("scale"),
             nb::arg("attributes"))
        .def("batchnorm_inference",
             &graph::Graph::batchnorm_inference,
             nb::arg("x"),
             nb::arg("mean"),
             nb::arg("inv_variance"),
             nb::arg("scale"),
             nb::arg("bias"),
             nb::arg("attributes"))
        .def(
            "pointwise",
            nb::overload_cast<std::shared_ptr<graph::TensorAttributes>, graph::PointwiseAttributes>(
                &graph::Graph::pointwise),
            nb::arg("in0"),
            nb::arg("attributes"))
        .def("pointwise",
             nb::overload_cast<std::shared_ptr<graph::TensorAttributes>,
                               std::shared_ptr<graph::TensorAttributes>,
                               graph::PointwiseAttributes>(&graph::Graph::pointwise),
             nb::arg("in0"),
             nb::arg("in1"),
             nb::arg("attributes"))
        .def("pointwise",
             nb::overload_cast<std::shared_ptr<graph::TensorAttributes>,
                               std::shared_ptr<graph::TensorAttributes>,
                               std::shared_ptr<graph::TensorAttributes>,
                               graph::PointwiseAttributes>(&graph::Graph::pointwise),
             nb::arg("in0"),
             nb::arg("in1"),
             nb::arg("in2"),
             nb::arg("attributes"))
        .def("conv_fprop",
             &graph::Graph::conv_fprop,
             nb::arg("x"),
             nb::arg("w"),
             nb::arg("attributes"))
        .def("matmul", &graph::Graph::matmul, nb::arg("a"), nb::arg("b"), nb::arg("attributes"))
        .def("conv_dgrad",
             &graph::Graph::conv_dgrad,
             nb::arg("dy"),
             nb::arg("w"),
             nb::arg("attributes"))
        .def("conv_wgrad",
             &graph::Graph::conv_wgrad,
             nb::arg("dy"),
             nb::arg("x"),
             nb::arg("attributes"))
        .def("batchnorm_inference_variance_ext",
             &graph::Graph::batchnorm_inference_variance_ext,
             nb::arg("x"),
             nb::arg("mean"),
             nb::arg("variance"),
             nb::arg("scale"),
             nb::arg("bias"),
             nb::arg("epsilon"),
             nb::arg("attributes"))
        .def(
            "layernorm",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> x,
               std::shared_ptr<graph::TensorAttributes> scale,
               std::shared_ptr<graph::TensorAttributes> bias,
               graph::LayernormAttributes attributes) {
                const auto outputs = graph.layernorm(
                    std::move(x), std::move(scale), std::move(bias), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1], outputs[2]);
            },
            nb::arg("x"),
            nb::arg("scale"),
            nb::arg("bias"),
            nb::arg("attributes"))
        .def(
            "layernorm_backward",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> dy,
               std::shared_ptr<graph::TensorAttributes> x,
               std::shared_ptr<graph::TensorAttributes> scale,
               graph::LayernormBackwardAttributes attributes) {
                const auto outputs = graph.layernorm_backward(
                    std::move(dy), std::move(x), std::move(scale), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1], outputs[2]);
            },
            nb::arg("dy"),
            nb::arg("x"),
            nb::arg("scale"),
            nb::arg("attributes"))
        .def(
            "rmsnorm",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> x,
               std::shared_ptr<graph::TensorAttributes> scale,
               graph::RMSNormAttributes attributes) {
                const auto outputs
                    = graph.rmsnorm(std::move(x), std::move(scale), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1]);
            },
            nb::arg("x"),
            nb::arg("scale"),
            nb::arg("attributes"))
        .def(
            "rmsnorm_backward",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> dy,
               std::shared_ptr<graph::TensorAttributes> x,
               std::shared_ptr<graph::TensorAttributes> scale,
               std::shared_ptr<graph::TensorAttributes> invRms,
               graph::RMSNormBackwardAttributes attributes) {
                const auto outputs = graph.rmsnorm_backward(std::move(dy),
                                                            std::move(x),
                                                            std::move(scale),
                                                            std::move(invRms),
                                                            std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1], outputs[2]);
            },
            nb::arg("dy"),
            nb::arg("x"),
            nb::arg("scale"),
            nb::arg("inv_rms"),
            nb::arg("attributes"))
        .def("block_scale_dequantize",
             &graph::Graph::block_scale_dequantize,
             nb::arg("x"),
             nb::arg("scale"),
             nb::arg("attributes"))
        .def(
            "block_scale_quantize",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> x,
               graph::BlockScaleQuantizeAttributes attributes) {
                const auto outputs
                    = graph.block_scale_quantize(std::move(x), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1]);
            },
            nb::arg("x"),
            nb::arg("attributes"))
        .def(
            "reduction",
            nb::overload_cast<std::shared_ptr<graph::TensorAttributes>, graph::ReductionAttributes>(
                &graph::Graph::reduction),
            nb::arg("x"),
            nb::arg("attributes"))
        .def("reduction",
             nb::overload_cast<std::shared_ptr<graph::TensorAttributes>,
                               std::shared_ptr<graph::TensorAttributes>,
                               graph::ReductionAttributes>(&graph::Graph::reduction),
             nb::arg("x"),
             nb::arg("y"),
             nb::arg("attributes"))
        .def("moe_grouped_matmul",
             &graph::Graph::moe_grouped_matmul,
             nb::arg("token"),
             nb::arg("weight"),
             nb::arg("first_token_offset"),
             nb::arg("token_index"),
             nb::arg("token_ks"),
             nb::arg("attributes"))
        .def("custom_op",
             &graph::Graph::custom_op,
             nb::arg("inputs"),
             nb::arg("num_outputs"),
             nb::arg("attributes"))
#if defined(HIPDNN_ENABLE_SPECIALIZED_OPS) && !defined(HIPDNN_FRONTEND_SKIP_JSON_LIB)
        .def(
            "megakernel_decode",
            [](graph::Graph& g,
               const std::shared_ptr<graph::TensorAttributes>& tab,
               const std::shared_ptr<graph::TensorAttributes>& glob,
               const graph::MegakernelDecodeAttributes& attributes) {
                const auto err = g.megakernel_decode(tab, glob, attributes);
                if(err.is_bad())
                {
                    throw nb::value_error(err.get_message().c_str());
                }
            },
            nb::arg("tab").none(),
            nb::arg("glob").none(),
            nb::arg("attributes"),
            "Add a megakernel decode with two INT64 device tensors and no outputs.")
#endif // defined(HIPDNN_ENABLE_SPECIALIZED_OPS) && !defined(HIPDNN_FRONTEND_SKIP_JSON_LIB)
#ifdef HIPDNN_ENABLE_SDPA
        .def(
            "sdpa",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> q,
               std::shared_ptr<graph::TensorAttributes> k,
               std::shared_ptr<graph::TensorAttributes> v,
               graph::SdpaAttributes attributes) {
                const auto outputs
                    = graph.sdpa(std::move(q), std::move(k), std::move(v), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1]);
            },
            nb::arg("q"),
            nb::arg("k"),
            nb::arg("v"),
            nb::arg("attributes"))
        .def(
            "sdpa_backward",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> q,
               std::shared_ptr<graph::TensorAttributes> k,
               std::shared_ptr<graph::TensorAttributes> v,
               std::shared_ptr<graph::TensorAttributes> o,
               std::shared_ptr<graph::TensorAttributes> dO,
               std::shared_ptr<graph::TensorAttributes> stats,
               graph::SdpaBackwardAttributes attributes) {
                const auto outputs = graph.sdpa_backward(std::move(q),
                                                         std::move(k),
                                                         std::move(v),
                                                         std::move(o),
                                                         std::move(dO),
                                                         std::move(stats),
                                                         std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1], outputs[2]);
            },
            nb::arg("q"),
            nb::arg("k"),
            nb::arg("v"),
            nb::arg("o"),
            nb::arg("dO"),
            nb::arg("stats"),
            nb::arg("attributes"))
        .def("set_override_shape_enabled",
             &graph::Graph::set_override_shape_enabled,
             nb::arg("enabled"),
             nb::rv_policy::reference_internal,
             "Enable or disable runtime tensor shape and stride overrides during "
             "execution. Must be set before build(). When enabled, the execute overload "
             "accepting override UIDs, shapes, and strides becomes usable.")
        .def("is_override_shape_enabled",
             &graph::Graph::is_override_shape_enabled,
             "Query whether runtime shape override mode is enabled.")
        .def(
            "execute",
            [](const graph::Graph& g,
               const nb::object& handle,
               const nb::dict& variantPack,
               const nb::object& workspace,
               const std::vector<int64_t>& overrideUids,
               const std::vector<std::vector<int64_t>>& overrideShapes,
               const std::vector<std::vector<int64_t>>& overrideStrides) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));

                auto cppVariantPack = hipdnn_python::toVariantPack(variantPack);
                void* workspacePtr = workspace.is_none()
                                         ? nullptr
                                         : hipdnn_python::toDataPointer(workspace, "workspace");

                Error err;
                {
                    const nb::gil_scoped_release release;
                    err = g.execute(rawHandle,
                                    cppVariantPack,
                                    workspacePtr,
                                    overrideUids,
                                    overrideShapes,
                                    overrideStrides);
                }
                return err;
            },
            nb::arg("handle"),
            nb::arg("variant_pack"),
            nb::arg("workspace"),
            nb::arg("override_uids"),
            nb::arg("override_shapes"),
            nb::arg("override_strides"),
            "Execute the graph with runtime tensor shape and stride overrides. "
            "Requires set_override_shape_enabled(True) before build(). "
            "override_uids, override_shapes, and override_strides must have the same "
            "length; each entry overrides the shape and stride of the tensor with the "
            "corresponding UID. variant_pack and workspace accept the same keys and "
            "values as execute().")
#endif
        .def(
            "resample",
            [](graph::Graph& graph,
               std::shared_ptr<graph::TensorAttributes> x,
               graph::ResampleFwdAttributes attributes) {
                const auto outputs = graph.resample(std::move(x), std::move(attributes));
                return nb::make_tuple(outputs[0], outputs[1]);
            },
            nb::arg("x"),
            nb::arg("attributes"))
        .def("resample_fwd", &graph::Graph::resample_fwd, nb::arg("x"), nb::arg("attributes"))
        .def("resample_bwd",
             &graph::Graph::resample_bwd,
             nb::arg("dy"),
             nb::arg("attributes"),
             nb::arg("index") = nb::none())
        .def("set_preferred_engine_id_ext",
             nb::overload_cast<std::optional<int64_t>>(&graph::Graph::set_preferred_engine_id_ext),
             nb::arg("engineId") = std::nullopt,
             nb::rv_policy::reference_internal,
             "Prefer an engine ID for plan selection (None clears it). The preference is soft: "
             "if the preferred engine's plan fails to finalize for any reason, build_plans() "
             "falls back to another ranked engine (the list is scanned from the top). Read "
             "the serving engine with get_execution_plan_engine_id() or get_plan_name().")
        .def("set_preferred_engine_id_ext",
             nb::overload_cast<const std::string&>(&graph::Graph::set_preferred_engine_id_ext),
             nb::rv_policy::reference_internal,
             "Prefer an engine by name (an empty string clears it). The preference is soft: "
             "if the preferred engine's plan fails to finalize for any reason, build_plans() "
             "falls back to another ranked engine (the list is scanned from the top). Read "
             "the serving engine with get_execution_plan_engine_id() or get_plan_name().")
        .def("set_ranking_metric",
             &graph::Graph::set_ranking_metric,
             nb::arg("metric"),
             "Choose the registered ranking metric ('tflops' or 'time') engine selection and "
             "kernel choice optimize. Returns an Error whose is_bad() is set, leaving the "
             "metric unchanged, for an unregistered name. HIPDNN_HEUR_RANKING_METRIC "
             "overrides it for heuristic selection.")
        .def("get_name", &graph::Graph::get_name)
        .def("get_compute_data_type", &graph::Graph::get_compute_data_type)
        .def("get_intermediate_data_type", &graph::Graph::get_intermediate_data_type)
        .def("get_io_data_type", &graph::Graph::get_io_data_type)
        .def("get_preferred_engine_id_ext", &graph::Graph::get_preferred_engine_id_ext)
        .def("get_ranking_metric",
             &graph::Graph::get_ranking_metric,
             "The requested ranking metric; 'tflops' unless set_ranking_metric() chose another.")
        .def_static("tensor",
                    static_cast<std::shared_ptr<graph::TensorAttributes> (*)(
                        const graph::TensorAttributes&)>(&graph::Graph::tensor),
                    nb::arg("tensor"),
                    nb::rv_policy::reference)
        .def_static(
            "tensor_like",
            &tensorLikePy,
            nb::arg("tensor"),
            nb::arg("name") = "",
            "Create a tensor with the metadata of a hipdnn Tensor or a __dlpack__ producer. "
            "A host (cpu) producer becomes a runtime pass-by-value tensor "
            "whose value is passed to execute() as a host tensor.")
        .def_static("tensor_scalar",
                    &tensorScalar<float>,
                    nb::arg("value"),
                    nb::arg("scalar_type"),
                    "Create a pass-by-value scalar tensor. scalar_type selects a compile-time "
                    "constant or a runtime parameter with a default value.")
        .def_static(
            "tensor_scalar", &tensorScalar<double>, nb::arg("value"), nb::arg("scalar_type"))
        .def_static(
            "tensor_scalar", &tensorScalar<int32_t>, nb::arg("value"), nb::arg("scalar_type"))
        .def_static(
            "tensor_scalar", &tensorScalar<int64_t>, nb::arg("value"), nb::arg("scalar_type"))
        .def(
            "to_json",
            [](graph::Graph& g) {
                auto [json, err] = g.to_json();
                if(err.is_bad())
                {
                    throw std::runtime_error(err.get_message());
                }
                return json;
            },
            "Serialize the graph to a JSON string")
        .def(
            "from_json",
            [](graph::Graph& g, const nb::object& handle, const std::string& jsonStr) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));
                return g.deserialize(rawHandle, jsonStr);
            },
            nb::arg("handle"),
            nb::arg("json_string"),
            "Deserialize and finalize graph from JSON with a backend handle.\n"
            "The graph is ready for create_execution_plans() after this call.")
        .def(
            "from_json",
            [](graph::Graph& g, const std::string& jsonStr) { return g.deserialize(jsonStr); },
            nb::arg("json_string"),
            "Deserialize graph structure from JSON without a handle.\n"
            "Only restores the graph topology and attributes (nodes, tensors, parameters).\n"
            "Call build_operation_graph(handle) after to finalize for execution.")
        .def(
            "to_binary",
            [](graph::Graph& g) {
                auto [data, err] = g.to_binary();
                if(err.is_bad())
                {
                    throw std::runtime_error(err.get_message());
                }
                return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
            },
            "Serialize the graph to binary bytes")
        .def(
            "from_binary",
            [](graph::Graph& g, const nb::object& handle, const nb::bytes& data) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));
                return g.deserialize(rawHandle, hipdnn_python::bytesToVector(data));
            },
            nb::arg("handle"),
            nb::arg("data"),
            "Deserialize and finalize graph from binary with a backend handle.\n"
            "The graph is ready for create_execution_plans() after this call.")
        .def(
            "from_binary",
            [](graph::Graph& g, const nb::bytes& data) {
                return g.deserialize(hipdnn_python::bytesToVector(data));
            },
            nb::arg("data"),
            "Deserialize graph structure from binary without a handle.\n"
            "Only restores the graph topology and attributes (nodes, tensors, parameters).\n"
            "Call build_operation_graph(handle) after to finalize for execution.")
        .def(
            "to_compiled_plan_binary",
            [](const graph::Graph& g) {
                auto [data, err] = g.to_compiled_plan_binary();
                if(err.is_bad())
                {
                    throw std::runtime_error("Failed to serialize compiled plan: "
                                             + err.get_message());
                }
                return nb::bytes(reinterpret_cast<const char*>(data.data()), data.size());
            },
            "Serialize the compiled execution plan to binary bytes. The graph must "
            "have been built and a plan must be active. The result can be passed to "
            "from_compiled_plan_binary() to restore the plan without recompilation.")
        .def(
            "from_compiled_plan_binary",
            [](graph::Graph& g, const nb::object& handle, const nb::bytes& data) {
                const auto handlePtr = handle.attr("get")();
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                auto rawHandle = reinterpret_cast<hipdnnHandle_t>(nb::cast<uintptr_t>(handlePtr));
                const auto* ptr = reinterpret_cast<const uint8_t*>(data.c_str());
                const std::vector<uint8_t> vec(ptr, ptr + data.size());
                return g.from_compiled_plan_binary(rawHandle, vec);
            },
            nb::arg("handle"),
            nb::arg("data"),
            "Deserialize and restore a compiled execution plan from binary bytes "
            "previously obtained from to_compiled_plan_binary(). The graph is ready "
            "for execute() after this call without recompilation.");

    // cuDNN spellings and call shapes. Each is registered after every existing
    // overload of its name, and either repeats that overload with only the
    // keyword renamed or requires arguments the existing overload cannot take,
    // so calls that work today keep resolving to the existing overload.
    graphClass
        .def("execute_plan_at_index",
             &executePlanAtIndexPy,
             nb::arg("handle"),
             nb::arg("variant_pack"),
             nb::arg("workspace"),
             nb::arg("index"),
             "execute_plan_at_index() with cuDNN's parameter name for the plan index.")
        .def("get_workspace_size_plan_at_index",
             &workspaceSizePlanAtIndexPy,
             nb::arg("index"),
             "get_workspace_size_plan_at_index() with cuDNN's parameter name.")
        .def("get_plan_name_at_index",
             &planNameAtIndexPy,
             nb::arg("index"),
             nb::arg("handle") = nb::none(),
             "get_plan_name_at_index() with cuDNN's parameter name.")
        .def("build_plan_at_index",
             &graph::Graph::build_plan_at_index,
             nb::arg("index"),
             "build_plan_at_index() with cuDNN's parameter name.")
        .def_static("tensor",
                    &cudnnTensorPy,
                    nb::arg("dim"),
                    nb::arg("stride"),
                    nb::arg("data_type") = DataType::NOT_SET,
                    nb::arg("is_virtual") = false,
                    nb::arg("is_pass_by_value") = false,
                    nb::arg("ragged_offset").none() = nb::none(),
                    nb::arg("reordering_type") = nb::none(),
                    nb::arg("name") = "",
                    nb::arg("uid") = -1,
                    "Create a tensor the way cudnn.pygraph.tensor() does. data_type takes a "
                    "hipdnn.DataType or a torch/numpy dtype; uid=-1 leaves the UID unset.")
        .def_static("tensor_like",
                    &tensorLikePy,
                    nb::arg("input"),
                    nb::arg("name") = "",
                    "tensor_like() with cuDNN's parameter name.");

    graphKwargsBindings(graphClass);
    pointwiseBindings(graphClass);

    // Private test hook: resolves a variant-pack value exactly as execute() does.
    m.def(
        "_get_data_ptr",
        [](nb::handle value) {
            return reinterpret_cast<uintptr_t>(hipdnn_python::toDataPointer(value, "value"));
        },
        nb::arg("value"));
}
