.. meta::
  :description: Learn how to select, filter, and autotune hipDNN execution engines using heuristics and benchmarking.
  :keywords: hipDNN, ROCm, autotune, heuristics, engine selection, ranking, cache

.. _autotune-and-heuristics:

*******************************************************
Select engines with heuristics and autotuning in hipDNN
*******************************************************

hipDNN selects an execution engine for each operation graph either statically through its heuristic policy framework or empirically by benchmarking candidate engines on the target GPU with ``Graph::autotune()`` and ``Graph::autotuneExhaustiveSweep()``.

This topic covers:

- Heuristic modes, ranking metrics, and environment overrides.
- Engine discovery, preference, and filtering APIs.
- Benchmarking candidate engines and knob sweeps with autotuning.
- Persisting and reusing autotune rankings through the exact-match cache or a JSON config file.

Heuristic modes and ranking metrics
===================================

When you call ``Graph::create_execution_plans()`` or ``Graph::get_ranked_engine_ids()``, hipDNN runs an ordered list of selection policies (the heuristic outer loop) to rank the applicable engines. Each ``HeuristicMode`` selects a policy list:

.. list-table::
   :widths: 2 5
   :header-rows: 1

   * - ``HeuristicMode``
     - Policy order and behavior
   * - ``HeuristicMode::A`` *(default)*
     - ``SelectionHeuristic::Config``, then ``SelectionHeuristic::ModeA`` (engine-level L1 UHD predictions), then ``SelectionHeuristic::StaticOrdering``.
   * - ``HeuristicMode::B``
     - ``SelectionHeuristic::Config``, then ``SelectionHeuristic::ModeB`` (configuration-level L2 UHD predictions with L1 fallback), then ``SelectionHeuristic::StaticOrdering``.
   * - ``HeuristicMode::FALLBACK``
     - Model-free static ordering: ``SelectionHeuristic::Config``, then ``SelectionHeuristic::StaticOrdering``.
   * - ``HeuristicMode::OPENSOURCE``
     - cuDNN compatibility alias that runs ``FALLBACK`` (logs a warning once per process).

Neither ``ModeA`` nor ``ModeB`` runs GPU benchmarks. If no applicable engine has a trained prediction model for the active device and metric, the prediction policy declines and ``SelectionHeuristic::StaticOrdering`` ranks the candidates, so plan creation still succeeds.

Passing a vector of modes (for example, ``{HeuristicMode::A, HeuristicMode::FALLBACK}``) runs one query per mode in order and appends any engines not returned by earlier modes.

Ranking metrics
---------------

Prediction policies rank engines by a single metric:

- ``"tflops"`` *(default)*: Calibrated throughput in TFLOPS (higher ranks first).
- ``"time"``: Predicted device execution time in milliseconds (lower ranks first).

Set the metric on a graph before querying heuristics:

.. code:: cpp

  HIPDNN_FE_CHECK(graph.set_ranking_metric("time"));
  std::string activeMetric = graph.get_ranking_metric();

An unregistered metric name returns an error and leaves the metric unchanged. An engine without a model for the requested metric is ranked after engines that have one.

Environment overrides
---------------------

These environment variables override heuristic selection without changing application code (see :ref:`variables` for full syntax and precedence):

- ``HIPDNN_HEUR_POLICY_ORDER``: Comma-separated list of policy names or raw ``int64_t`` IDs. Replaces the mode's default policy list completely; ``SelectionHeuristic::StaticOrdering`` runs only if listed.
- ``HIPDNN_HEUR_RANKING_METRIC``: Overrides the graph's ranking metric (``tflops`` or ``time``) during heuristic finalization.
- ``HIPDNN_HEUR_CONFIG_PATH``: Path to a JSON rule file consumed by ``SelectionHeuristic::Config`` to promote a preferred engine for matching operations and shapes.
- ``HIPDNN_HEUR_FALLBACK_ENGINE_ORDER``: Comma-separated list of engine names or IDs (decimal or ``0x`` hex) that restricts eligibility to the listed engines and sets their tie-break and fallback order.

Discover, prefer, and filter engines
====================================

Inspect loaded engines from the command line with ``hipdnn_list_engines``, which prints each loaded engine's plugin, name, and hexadecimal ID.

In C++, query the ranked engines after ``build_operation_graph(handle)``:

.. code:: cpp

  std::vector<int64_t> rankedEngineIds;
  auto err = graph.get_ranked_engine_ids(rankedEngineIds, {HeuristicMode::A});

You can steer or constrain engine selection before calling ``create_execution_plans()``, ``check_support()``, ``build_plans()``, or ``autotune()``:

- **Prefer an engine**: ``graph.set_preferred_engine_id_ext(engineId)`` or ``graph.set_preferred_engine_id_ext("MIOPEN_ENGINE")`` requests a specific engine by ID or name. If that engine is unavailable for the graph, hipDNN falls back to the heuristic ranking.
- **Exclude engines**: ``graph.deselect_engines({"MIOPEN_ENGINE"})`` or ``graph.deselect_engines({engineId})`` removes matching engines from consideration. Passing an empty vector clears the filter.
- **Cap workspace size**: ``graph.deselect_workspace_greater_than(maxBytes)`` skips plans whose workspace exceeds ``maxBytes``.
- **Filter by behavior notes**: ``graph.select_behavior_notes({BehaviorNote::SUPPORTS_GRAPH_CAPTURE})`` requires all listed notes; ``graph.deselect_behavior_notes({BehaviorNote::RUNTIME_COMPILATION})`` excludes engines carrying any listed note.
- **Filter by numerical notes**: ``graph.select_numeric_notes({NumericalNote::TENSOR_CORE})`` and ``graph.deselect_numeric_notes({NumericalNote::NONDETERMINISTIC})`` filter on numerical properties.

All filter methods return ``Graph&`` so calls can be chained:

.. code:: cpp

  graph.deselect_workspace_greater_than(256 * 1024 * 1024)
       .deselect_numeric_notes({NumericalNote::NONDETERMINISTIC})
       .select_behavior_notes({BehaviorNote::SUPPORTS_GRAPH_CAPTURE});

Autotuning with ``Graph::autotune()``
=====================================

``Graph::autotune()`` compiles and benchmarks candidate plans on the active GPU, ranks them, and sets the winning plan as active on the graph so subsequent ``execute()`` calls use it directly.

Candidate selection
-------------------

1. **Plan-spec workflow** *(recommended for tuning)*: Register candidates with ``add_all_engines()``, ``add_engine_configs()``, ``add_engine_variants()``, or ``add_engine_sweep()``, then call the ``autotune()`` overload that accepts ``workspaceSize``.
2. **Compiled-plan workflow** *(cuDNN-compatible)*: Call ``create_execution_plans()`` and ``build_plans(BuildPlanPolicy::ALL)``, then call the ``autotune()`` overload without ``workspaceSize``.

Use ``get_engine_configs(handle, configs)`` to inspect each candidate's ``EngineConfigInfo`` (``engineId``, ``engineName``, ``knobs``, ``supportsExhaustive``, and ``estimatedWorkspaceSize``) before adding candidates.

Tuning modes, strategies, and configuration
-------------------------------------------

Configure benchmarking behavior with ``AutotuneConfig``:

- ``mode`` (``TuneMode``):
  - ``TuneMode::STANDARD`` *(default)*: Benchmarks each engine as-is with no engine-internal cache priming.
  - ``TuneMode::EXHAUSTIVE``: For engines that expose the ``global.benchmarking`` knob, builds and runs a temporary priming plan to populate engine-internal caches before timing the real plan.
- ``strategy`` (``AutotuneStrategy``):
  - ``AutotuneStrategy::RUN_UNTIL_STABLE`` *(default)*: Runs timed iterations until the trailing window (``windowSize``, default ``3``) has a coefficient of variation below ``stabilityThreshold`` (default ``0.05``), or until ``maxIterations`` (default ``100``) is reached.
  - ``AutotuneStrategy::FIXED_AVERAGE``: Runs exactly ``timedIterations`` (default ``10``) iterations.
- ``warmupIterations``: Untimed iterations before timing begins (default ``1``).
- ``engineIdFilter``: Optional list of engine IDs to benchmark (empty benchmarks all added candidates).
- ``rankingFn``: Optional custom comparator sorting ``std::vector<AutotuneResult>&`` in place (default ranks by ``minTimeMs`` ascending).
- ``primingFailurePolicy`` (``PrimingFailurePolicy``): Controls ``TuneMode::EXHAUSTIVE`` when priming fails — ``ABORT_ON_PRIMING_FAILURE`` *(default)* or ``BENCHMARK_UNPRIMED``.

Standard autotune example
-------------------------

The following example (from `samples/autotune/AutotuneSample.cpp <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/samples/autotune/AutotuneSample.cpp>`_) adds all applicable engines, benchmarks them, inspects ``AutotuneResult``, and executes the winner:

.. code:: cpp

  #include <hipdnn_data_sdk/utilities/Workspace.hpp>
  #include <hipdnn_frontend.hpp>

  using namespace hipdnn_frontend;
  using namespace hipdnn_data_sdk;

  // After graph.validate() and graph.build_operation_graph(handle):
  graph.add_all_engines();

  int64_t maxWs = 0;
  graph.get_estimated_max_workspace_size(maxWs);
  utilities::Workspace workspace(static_cast<size_t>(maxWs));

  AutotuneConfig config;
  config.mode = TuneMode::STANDARD;
  config.strategy = AutotuneStrategy::RUN_UNTIL_STABLE;
  config.warmupIterations = 1;

  std::vector<AutotuneResult> results;
  auto err = graph.autotune(
      handle, variantPack, workspace.get(), maxWs, config, {}, &results);

  for (const auto& r : results) {
      if (r.succeeded) {
          std::cout << "#" << r.rank << " " << r.engineName
                    << " min=" << r.minTimeMs << " ms"
                    << " avg=" << r.avgTimeMs << " ms"
                    << " ws=" << r.workspaceSize << " B\n";
      }
  }

  // The winning plan is now active on the graph.
  int64_t activeWs = 0;
  graph.get_workspace_size(activeWs);
  utilities::Workspace execWorkspace(static_cast<size_t>(activeWs));
  graph.execute(handle, variantPack, execWorkspace.get());

Sweeping engine knobs
---------------------

To benchmark a Cartesian product of knob values for an engine, build an ``EngineSweepSpec`` with one or more ``KnobSweepAxis`` entries and pass it to ``add_engine_sweep()``:

.. code:: cpp

  EngineSweepSpec sweep;
  sweep.engineId = engineId;
  sweep.axes = {
      KnobSweepAxis{"tile_size", {int64_t{64}, int64_t{128}, int64_t{256}}},
      KnobSweepAxis{"split_k", {int64_t{1}, int64_t{2}}},
  };
  sweep.fixedSettings = {{"global.workspace_size_limit", int64_t{64 * 1024 * 1024}}};

  graph.add_engine_sweep({sweep});
  graph.autotune(handle, variantPack, workspace.get(), maxWs, config, {}, &results);

For explicit per-variant knob lists rather than a full Cartesian product, use ``add_engine_variants()`` with ``EngineVariant`` entries.

Persisting rankings and the autotune cache
==========================================

hipDNN provides two ways to reuse autotune results across runs.

Exact-match autotune ranking cache
----------------------------------

Use ``Graph::autotuneExhaustiveSweep()`` to run an exhaustive benchmark (ranked by ``robustTimeMs``) and automatically write the resulting engine ranking to hipDNN's exact-match cache:

.. code:: cpp

  AutotuneCacheWriteOutcome cacheOutcome{};
  auto err = graph.autotuneExhaustiveSweep(
      handle, variantPack, workspace.get(), maxWs, config, {}, &results, &cacheOutcome);

``SelectionHeuristic::Config`` consults this cache first on subsequent runs for the same serialized graph and device. Because a cached ranking must cover every applicable engine, ``autotuneExhaustiveSweep()`` only writes when no caller filter (``engineIdFilter``, ``deselect_engines()``, note filters, ``deselect_workspace_greater_than()``, or an insufficient ``workspaceSize``) excluded an applicable candidate; otherwise ``cacheOutcome`` is ``AutotuneCacheWriteOutcome::NOT_ATTEMPTED_PARTIAL_SWEEP``.

Control the cache location and behavior with environment variables:

- ``HIPDNN_CACHE_DIR``: Root directory for hipDNN disk caches (rankings are stored under ``$HIPDNN_CACHE_DIR/autotune-rankings/``).
- ``HIPDNN_DISABLE_CACHE``: Set to a truthy value (``1``, ``true``, ``on``, ``yes``) to disable all hipDNN disk caching.
- ``HIPDNN_DISABLE_EXACT_ENGINE_CACHE``: Set to a truthy value to disable reading and writing only the exact-match autotune ranking cache while keeping fuzzy ``HIPDNN_HEUR_CONFIG_PATH`` rules active.

JSON heuristic config file
--------------------------

To export autotune results as a human-readable JSON rule file for ``HIPDNN_HEUR_CONFIG_PATH``, pass an ``AutotuneStorageConfig`` to ``autotune()``:

.. code:: cpp

  AutotuneStorageConfig storage{"autotune_results.json", /*deleteAllExistingFileContent=*/false};
  graph.autotune(handle, variantPack, workspace.get(), maxWs, config, storage, &results);

On subsequent runs, load the rules with:

.. code:: bash

  export HIPDNN_HEUR_CONFIG_PATH=autotune_results.json

See also
========

- :ref:`build-execute`
- :ref:`set-engine-knobs`
- :ref:`serialize-graphs-plans`
- :ref:`variables`
