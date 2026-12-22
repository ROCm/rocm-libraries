.. meta::
  :description: A granular breakdown of the hipDNN system architecture and the backend API.
  :keywords: hipDNN, ROCm, framework, C, frontend, backend

.. _backend-architecture:

***************************
hipDNN backend architecture
***************************

The hipDNN framework consists of a frontend (C++ Graph API), a backend (core runtime), and a plugin system. The backend prepares and dispatches execution to dynamically loaded plugins via a C-API interface.

.. important::

  This topic is for advanced users who want a more granular breakdown of the system architecture and the backend API. See :ref:`architecture` for a high-level overview of the system architecture.

The C-API plugin separates the plugin implementation and engine details from the hipDNN backend.

SDKs are provided to assist plugin developers, but the implementation details are otherwise at the discretion of the developer.
The goal of the Plugin SDK is to standardize and provide these as reusable components for plugin development, so developers can focus on implementing the underlying kernels and libraries.

Functions and call flow
=======================

hipDNN uses a three-layer architecture:

.. code::

   User Application
         |
      1. Frontend (C++ API) -- hipdnn_frontend namespace
         |
      2. Backend (C API) -- hipdnn_backend.h
         |
      3. Plugin SDK (C API) -- PluginApi.h + EnginePluginApi.h
         |
         Engine Plugin (.so) -- e.g., MIOpen plugin

The frontend provides a high-level graph-based C++ API. It translates user operations into backend descriptor calls. The backend manages descriptors, handles, and the plugin system. Plugins implement the actual GPU computation.

Frontend API control flow
=========================

``setEnginePluginPaths`` (frontend -> backend)
----------------------------------------------

.. code::

   Frontend: setEnginePluginPaths(paths, mode)
      -> Backend: hipdnnSetEnginePluginPaths_ext(count, cPaths, backendMode)
         -> EnginePluginResourceManager::setPluginPaths() [stores paths in static config]
         [No plugin calls -- paths stored for later use during hipdnnCreate]


``createHipdnnHandle`` (frontend -> backend -> plugin)
------------------------------------------------------

.. code::

   Frontend: createHipdnnHandle(handle, stream)
      -> Backend: hipdnnCreate(handlePtr)
         -> HandleFactory::createHandle()
            -> EnginePluginResourceManager::create()
               -> EnginePluginManager::loadPlugins(paths)
                  -> For each plugin .so:
                     1. SharedLibrary::load() -- dlopen
                     2. Resolve symbols: PluginGetName, PluginGetVersion, PluginGetApiVersion, PluginGetType
                     3. Plugin: hipdnnPluginGetName()
                     4. Plugin: hipdnnPluginGetVersion()
                     5. Plugin: hipdnnPluginGetApiVersion()
                     6. Plugin: hipdnnPluginGetType()
                     7. Plugin: hipdnnPluginSetLoggingCallback()
               -> For each EnginePlugin:
                  1. Plugin: hipdnnEnginePluginCreate(handle*)
                  2. Plugin: hipdnnEnginePluginGetAllEngineIds()
                  3.  Map engine IDs to plugin handles
      -> Backend: hipdnnSetStream(handle, stream) [if stream != nullptr]
         -> For each plugin handle:
            1.  Plugin: hipdnnEnginePluginSetStream(handle, stream)

``setHipdnnHandleStream`` (frontend -> backend -> plugin)
---------------------------------------------------------

.. code::

   Frontend: setHipdnnHandleStream(handle, stream)
      -> Backend: hipdnnSetStream(handle, stream)
         -> EnginePluginResourceManager::setStream(stream)
            -> For each (pluginHandle, plugin):
               Plugin: hipdnnEnginePluginSetStream(pluginHandle, stream)


``graph.build()`` (full compilation pipeline)
---------------------------------------------

.. code::

   Frontend: graph.build(handle, modes, policy)
     1. graph.validate()              [Frontend-only: DAG validation, topological sort]
     2. graph.build_operation_graph(handle)
           a. For each node: node->create_operation() [creates backend operation descriptors]
           b. Backend: hipdnnBackendCreateDescriptor(GRAPH)
           c. Backend: hipdnnBackendSetAttribute(graphDesc, HANDLE, ...)
           d. Backend: hipdnnBackendSetAttribute(graphDesc, OPERATIONS, ...)
           e. Backend: hipdnnBackendSetAttribute(graphDesc, COMPUTE_DATA_TYPE, ...)
           f. Backend: hipdnnBackendSetAttribute(graphDesc, INTERMEDIATE_DATA_TYPE, ...)
           g. Backend: hipdnnBackendSetAttribute(graphDesc, IO_DATA_TYPE, ...)
           h. Backend: hipdnnBackendSetAttribute(graphDesc, PREFERRED_ENGINE_ID, ...) [if set]
           i. Backend: hipdnnBackendFinalize(graphDesc)
     3. graph.create_execution_plans(modes)
        a. Backend: hipdnnBackendCreateDescriptor(HEURISTIC)
        b. Backend: hipdnnBackendSetAttribute(heuristic, GRAPH, graphDesc)
        c. Backend: hipdnnBackendSetAttribute(heuristic, HEURISTIC_MODE, modes)
        d. Backend: hipdnnBackendFinalize(heuristic)
           -> EngineHeuristicDescriptor::finalize()
              -> Plugin: hipdnnEnginePluginGetApplicableEngineIds()  [one pass across plugins]
              -> Plugin: hipdnnEnginePluginGetPrediction()          [per applicable engine,
                                                                     prediction-ranked policies only]
              [No engine details are loaded here; see get_knobs_for_engine()]
        e. initializeEngineConfig() [selects best engine config from heuristic results]
     4. graph.check_support()         [validates descriptors exist; with an engine filter set, checks that a created plan passes the filters]
     5. graph.build_plans()          [finalizes the active plan; if a filter removes it or it fails, tries the other ranked plans]
        a. Backend: hipdnnBackendSetAttribute(execPlan, ENGINE_CONFIG, engineConfig)
        b. Backend: hipdnnBackendFinalize(execPlan)
           -> ExecutionPlanDescriptor::finalize()
              -> Plugin: hipdnnEnginePluginCreateExecutionContext()
              -> Plugin: hipdnnEnginePluginGetWorkspaceSize()
              -> Record the device of the graph handle's stream
        c. If finalize fails (any error), log a warning and repeat a-b for another
           ranked plan (the list is scanned from the top) until one finalizes. A plan
           an engine filter removes is skipped before a-b. If none finalizes,
           build_plans() returns GRAPH_EXECUTION_PLAN_CREATION_FAILED listing every
           skipped or failed engine and its reason.


``graph.get_workspace_size()``
------------------------------

.. code::

   Frontend: graph.get_workspace_size(workspaceSize)
      -> Backend: hipdnnBackendGetAttribute(execPlanDesc, WORKSPACE_SIZE, ...)
         [No plugin calls -- workspace size was cached during build_plans]


``graph.execute()``
-------------------

.. code::

   Frontend: graph.execute(handle, variantPack, workspace)
     1. Backend: hipdnnBackendCreateDescriptor(VARIANT_PACK)
     2. Backend: hipdnnBackendSetAttribute(variantPack, DATA_POINTERS, ...)
     3. Backend: hipdnnBackendSetAttribute(variantPack, UNIQUE_IDS, ...)
     4. Backend: hipdnnBackendSetAttribute(variantPack, WORKSPACE, ...)
     5. Backend: hipdnnBackendFinalize(variantPackDesc)
     6. Backend: hipdnnBackendExecute(handle, execPlanDesc, variantPackDesc)
        -> Check that the handle's stream is on the plan's device [else BAD_PARAM]
        -> EnginePluginResourceManager::executeOpGraph()
           -> Extract engine ID from execution plan chain
           -> Look up plugin handle for engine ID
           -> Plugin: hipdnnEnginePluginExecuteOpGraph(handle, ctx, workspace, buffers, count)
              [Actual GPU kernel execution happens here]

An execution plan is bound to the device of the handle it was finalized on, or of the
handle passed to ``hipdnnBackendCreateAndDeserializeExecutionPlan_ext()``. A concrete
stream maps to the device that owns it; the null, ``hipStreamLegacy`` and
``hipStreamPerThread`` streams map to the calling thread's current device. The plan can
run on any handle whose stream is on that device, for example one handle per thread, at
the cost of one HIP device query per execute. A handle on another device fails with
``HIPDNN_STATUS_BAD_PARAM`` before any plugin is called. If the device could not be
determined when the plan was created, the check is skipped.

The binding exists because a finalized plan holds provider state created on its device:
kernel modules loaded on that device, MIOpen compiled fusion invokers, and the hipBLASLt
algorithm chosen on that device. HIP refuses to launch a module from a stream on another
device, even when both devices have the same architecture. Two devices with identical
properties therefore cannot share one plan object.

To run a plan on another device, serialize it with
``hipdnnBackendGetSerializedExecutionPlan_ext()`` (frontend:
``Graph::serialize_compiled_plan()``) and deserialize it with a handle on the target
device (``hipdnnBackendCreateAndDeserializeExecutionPlan_ext()``, frontend:
``Graph::deserialize_compiled_plan()``). The deserialized plan is bound to that device.
The target device must be able to run the stored plan; the provider checks this when it
loads the plan. Alternatively, build the plan again from its graph with a handle on the
target device.


Handle destruction (implicit via RAII)
--------------------------------------

.. code::

   Frontend: ~HipdnnHandlePtr()
      -> Backend: hipdnnDestroy(handle)
         -> ~EnginePluginResourceManager()
            -> For each execution context:
               Plugin: hipdnnEnginePluginDestroyExecutionContext(handle, ctx)
            -> For each engine details:
               Plugin: hipdnnEnginePluginDestroyEngineDetails(handle, details*)
            -> For each plugin handle:
               Plugin: hipdnnEnginePluginDestroy(handle)

``get_knobs_for_engine()``
--------------------------

.. code::

   Frontend: graph.get_knobs_for_engine(engineId, knobs)
      -> detail::createEngineDescriptorForGraph()
         -> Backend: hipdnnBackendCreateDescriptor(ENGINE)
         -> Backend: hipdnnBackendSetAttribute(engine, GRAPH, graphDesc)
         -> Backend: hipdnnBackendSetAttribute(engine, ENGINE_ID, engineId)
         -> Backend: hipdnnBackendFinalize(engine)
            -> Plugin: hipdnnEnginePluginGetApplicableEngineIds()  [only the plugin that owns the engine; its error is returned]
      -> detail::unpackKnobsFromDescriptors(engineDesc, knobs)
         -> Backend: hipdnnBackendGetAttribute(engine, KNOB_INFO, ...)
            -> Plugin: hipdnnEnginePluginGetEngineDetails(handle, engineId, graph, details*)

Engine finalization checks applicability, not plugin metadata. The first engine-name,
knob-info, behavior-note, or numerical-note read fetches and validates ``EngineDetails``; count-only
queries also trigger this load. Retrieval or validation errors are therefore returned
by ``hipdnnBackendGetAttribute()``, even after successful finalization. Callers that
need eager metadata validation can issue a metadata query immediately after finalizing.
Successful metadata loads are cached; a failed load can be retried without exposing
partial metadata.

``get_ranked_engine_ids()``
---------------------------

.. code::

   Frontend: graph.get_ranked_engine_ids(ids, modes)
      for each requested mode, in the order given:
      -> detail::createEngineHeuristicDescriptorForGraph()
         -> Backend: hipdnnBackendCreateDescriptor(HEURISTIC)
         -> Backend: hipdnnBackendSetAttribute(heuristic, GRAPH, graphDesc)
         -> Backend: hipdnnBackendSetAttribute(heuristic, HEURISTIC_MODE, mode)
            [HIPDNN_HEUR_MODE_A, _B or _FALLBACK]
         -> Backend: hipdnnBackendSetAttribute(heuristic, RANKING_METRIC_EXT, metric)
            [only when graph.set_ranking_metric() was called]
         -> Backend: hipdnnBackendFinalize(heuristic)
            -> Plugin: hipdnnEnginePluginGetApplicableEngineIds()  [one pass across plugins]
            -> Prediction policy: query engine/configuration predictions in the metric
               [only when ModeA or ModeB is reached in the policy list]
      -> detail::getEngineConfigs(configs, ids, heuristicDesc)
      -> results concatenated across modes; an engine an earlier mode returned is skipped

``HeuristicMode::A``, ``HeuristicMode::B`` and ``HeuristicMode::FALLBACK`` map to the
backend heuristic modes ``HIPDNN_HEUR_MODE_A``, ``HIPDNN_HEUR_MODE_B`` and
``HIPDNN_HEUR_MODE_FALLBACK`` set through ``HIPDNN_ATTR_ENGINEHEUR_MODE``
(``HeuristicMode::OPENSOURCE`` maps to fallback). The frontend does not set
``HIPDNN_ATTR_ENGINEHEUR_POLICY_ORDER_EXT``; that attribute, like the
``HIPDNN_HEUR_POLICY_ORDER`` environment variable, is only an explicit override of the
list the mode selects. The frontend runs one heuristic query per requested mode, in the
order given, and concatenates the results without repeating an engine; an empty mode
list is an error. Mode A requests graph-level predictions
without materializing candidate catalogs. Mode B first requests an exact, calibrated
configuration prediction for each engine and uses its graph-level prediction if that is
unavailable or invalid. Both rank usable predictions best first in the ranking
metric's direction -- descending for ``tflops``, ascending for ``time`` -- and retain
unscored applicable engines afterward. The metric comes from ``HIPDNN_HEUR_RANKING_METRIC``,
else ``HIPDNN_ATTR_ENGINEHEUR_RANKING_METRIC_EXT``, else ``tflops``; an engine with no
model for it is unscored rather than ranked by another metric. If all predictions are
unusable, the policy declines and the next policy in the order runs.

When no explicit policy order is set, the heuristic mode selects the list; there is
no mode-independent default list. ``HIPDNN_HEUR_MODE_FALLBACK`` is model-free:
``SelectionHeuristic::Config``, then ``SelectionHeuristic::StaticOrdering``.
``HIPDNN_HEUR_MODE_A`` (alias ``HIPDNN_HEUR_MODE_INSTANT``) uses
``SelectionHeuristic::Config``, ``SelectionHeuristic::ModeA``, then
``SelectionHeuristic::StaticOrdering``; ``HIPDNN_HEUR_MODE_B`` uses
``SelectionHeuristic::Config``, ``SelectionHeuristic::ModeB``, then
``SelectionHeuristic::StaticOrdering``. ``SelectionHeuristic::Config`` runs first in
every list, so ``HIPDNN_HEUR_CONFIG_PATH`` rules and the exact-match autotune cache win.
The frontend's default mode list is ``{HeuristicMode::A}``, so a call that names no mode
ranks engines by their graph-level predictions and selects as ``FALLBACK`` does wherever
no applicable engine has one.

Heuristic results carry the engine ID, the ranking metric and, for scored
configurations, the owned knob tuple. Plan construction preserves those settings to
execute the scored configuration. Graph-level selections use the chosen engine's
normal selector, ranking its kernels by the same metric, with
``global.benchmarking=0``. The engine cache behaves as it does for any other selection.


``create_execution_plan_ext()``
-------------------------------

.. code::

   Frontend: graph.create_execution_plan_ext(engineId, knobSettings)
     -> compilePlanFromSpec(engineId, knobSettings, plan)
        1. detail::createEngineDescriptorForGraph(engineDesc, graphDesc, engineId)
           -> Backend: hipdnnBackendCreateDescriptor(ENGINE)
           -> Backend: hipdnnBackendSetAttribute(engine, GRAPH, graphDesc)
           -> Backend: hipdnnBackendSetAttribute(engine, ENGINE_ID, engineId)
           -> Backend: hipdnnBackendFinalize(engine)
              -> Plugin: hipdnnEnginePluginGetApplicableEngineIds()  [only the plugin that owns the engine; its error is returned]
        2. Backend: hipdnnBackendCreateDescriptor(ENGINECFG)
           -> Backend: hipdnnBackendSetAttribute(engineConfig, ENGINE, engineDesc)
           -> Backend: hipdnnBackendSetAttribute(engineConfig, RANKING_METRIC_EXT, metric)
              [only when graph.set_ranking_metric() was called; the engine picks
               its kernel by this metric]
        3. knobLookupFromEngineDescriptor(engineDesc, knobs)  [reads this engine's knobs]
           -> detail::unpackKnobsFromDescriptors(engineDesc, knobs)
              -> Backend: hipdnnBackendGetAttribute(engine, KNOB_INFO, ...)
                 -> Plugin: hipdnnEnginePluginGetEngineDetails()  [loaded here, this engine only]
        4. validateAndFilterKnobSettings(knobSettings, knobs, validatedSettings)
        5. detail::applyKnobSettingsViaDescriptors(engineConfig, validatedSettings)
           -> Backend: hipdnnBackendSetAttribute(engineConfig, KNOB_CHOICES, ...)
        6. Backend: hipdnnBackendFinalize(engineConfig)
           -> EngineConfigDescriptor::finalize()
              -> Plugin: hipdnnEnginePluginGetWorkspaceSize()
        7. Backend: hipdnnBackendCreateDescriptor(EXECUTION_PLAN)  [unfinalized]

   Frontend: graph.build_plans()
     -> finalizePlanDescriptor(plan)
        -> Backend: hipdnnBackendSetAttribute(execPlan, ENGINE_CONFIG, ...)
        -> Backend: hipdnnBackendFinalize(execPlan)
           -> ExecutionPlanDescriptor::finalize()
              -> Plugin: hipdnnEnginePluginCreateExecutionContext()
              -> Plugin: hipdnnEnginePluginGetWorkspaceSize()
        -> Backend: hipdnnBackendGetAttribute(execPlan, WORKSPACE_SIZE, ...)


Plugin lifecycle
=================

1. **Discovery**: ``Plugin.so`` loaded, metadata queried (name, version, type)
2. **Instance creation**: ``PluginCreate`` and ``GetAllEngineIds`` during handle creation
3. **Engine selection**: ``GetApplicableEngineIds`` during graph build, plus ``GetPrediction`` for prediction-ranked policies
4. **Engine details**: ``GetEngineDetails`` on the first engine-name, knob-info, behavior-note, or numerical-note query for an engine
5. **Context creation**: ``CreateExecutionContext`` and ``GetWorkspaceSize`` during plan finalization
6. **Execution**: ``ExecuteOpGraph``
7. **Cleanup**: ``DestroyExecutionContext``, ``DestroyEngineDetails``, and ``PluginDestroy``

By default, hipDNN keeps plugins loaded after all hipDNN handles are closed.
This reduces the overhead of reloading plugins when subsequent hipDNN handles are created.
The ``hipdnnSetPluginUnloadMode_ext()`` backend API function can be used to change this behaviour so that plugins unload immediately once all hipDNN handles are closed.

Backend descriptor types
========================

The backend uses descriptors as opaque handles to manage different aspects of graph execution:

Tensor descriptor (``HIPDNN_BACKEND_TENSOR_DESCRIPTOR``)
--------------------------------------------------------

``hipdnnBackendFinalize()`` returns ``HIPDNN_STATUS_BAD_PARAM`` for a tensor
with a negative dimension or stride, or with a byte alignment that is not a
positive power of two. The element count and the byte span through the last
addressed element must fit in a signed 64-bit integer. A zero dimension
gives an empty tensor. A zero stride remains valid for a broadcast axis.

After you set ``HIPDNN_ATTR_TENSOR_VALUE_EXT``, an attempt to change the
tensor's data type returns ``HIPDNN_STATUS_BAD_PARAM`` and keeps the original
type and value.

Operation graph descriptor (``HIPDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR``)
-------------------------------------------------------------------------

- Represents the computational graph to be executed.
- Contains nodes, tensors, and their connections.

Engine heuristic descriptor (``HIPDNN_BACKEND_ENGINEHEUR_DESCRIPTOR``)
----------------------------------------------------------------------

- Manages the selection of appropriate engines for a graph.
- Queries plugins for applicable engines.
- Extensible plugin design to control engine selection.

Engine config descriptor (``HIPDNN_BACKEND_ENGINECFG_DESCRIPTOR``)
------------------------------------------------------------------

- Represents a specific engine configuration.
- Contains engine ID and configuration parameters.
- Retrieved from heuristic results.

Engine descriptor (``HIPDNN_BACKEND_ENGINE_DESCRIPTOR``)
--------------------------------------------------------

- Represents a backend engine.
- Binds the engine ID to an operation graph; finalization validates applicability.
- Retrieved from engine config descriptor.
- Exposes the engine name through the read-only ``HIPDNN_ATTR_ENGINE_NAME_EXT`` attribute (``HIPDNN_TYPE_CHAR``).
- Loads name, knob-info, behavior-note, and numerical-note metadata on the first corresponding attribute query.
- Serves ``HIPDNN_ATTR_ENGINE_NUMERICAL_NOTE`` read-only; an engine whose plugin omits the numerical-note list is reported ``HIPDNN_NUMERICAL_NOTE_NONDETERMINISTIC``.

Execution plan descriptor (``HIPDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR``)
------------------------------------------------------------------------

- Combines an engine configuration with a graph.
- Manages workspace requirements.
- Prepares for actual execution.

Variant pack descriptor (``HIPDNN_BACKEND_VARIANT_PACK_DESCRIPTOR``)
--------------------------------------------------------------------

- Contains runtime data for execution.
- Maps tensor UIDs to device memory pointers.
- Includes workspace device memory pointer.
