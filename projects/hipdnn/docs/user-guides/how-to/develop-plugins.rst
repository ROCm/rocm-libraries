.. meta::
  :description: Learn how to develop plugins for hipDNN.
  :keywords: hipDNN, ROCm, plugins

.. _develop-plugins:

**************************
Develop plugins for hipDNN
**************************

hipDNN supports a plugin architecture that allows for modular extensions to the framework. Plugins are designed to be separate projects that extend the capabilities of hipDNN without being part of the core repository.
The backend discovers and manages these plugins, leveraging them across different aspects of deep learning routines. This architecture provides flexibility in implementation choices and enables optimizations for specific hardware or use cases.

.. important::

  This topic is for advanced users such as senior developers, engineers, and system administrators who are looking to extend hipDNN with custom plugins. Most users should use the default plugins described in :ref:`build-execute`.

Review the :ref:`architecture` and :ref:`backend-architecture` topics for context before beginning plugin development.

.. important::

  Custom plugins installed in the ROCm distribution folder will be included by default when hipDNN graphs are built. If supported graphs fail to build or execute after installing your custom plugin, remove the custom plugin(s) from the ROCm distribution folder. If this resolves the problem, then the custom plugin implementation will need to be updated. Logging can be enabled using the ``HIPDNN_LOG_LEVEL`` environment variable to help in diagnosing any issues. See :ref:`variables` for more info.

Plugin types
============

hipDNN supports two dynamically loaded plugin types plus a declarative kernel-ingestion path:

- **Kernel engine plugins** (``hipdnn_plugins/engines/``): Provide compute kernels and execution plans for hipDNN operations. Engine plugins implement ``EnginePluginApi.h`` (current C ABI version ``1.7.0``) and are discovered from ``hipdnn_plugins/engines/`` or ``HIPDNN_PLUGIN_DIR``.
- **Heuristic plugins** (``hipdnn_plugins/heuristics/``): Provide custom engine selection and ranking policies for the heuristic outer loop. Heuristic plugins implement ``HeuristicsPluginApi.h`` (current C ABI version ``0.1.0``), are loaded from ``hipdnn_plugins/heuristics/`` by default, and can be redirected with ``HIPDNN_HEURISTIC_PLUGIN_DIR`` or ``hipdnnSetHeuristicPluginPaths_ext()``. Each heuristic plugin must declare a unique policy ID and policy name.
- **Kernel Ingestor descriptors**: Providers built with ``HIPDNN_ENABLE_KERNEL_INGESTOR`` (such as :ref:`hip-kernel-provider`) can register engines declaratively from JSON descriptor trees without writing per-kernel C++ boilerplate:

  - **UKD** (Universal Kernel Descriptor): Kernel binary/code-object metadata and launch signature.
  - **UMD** (Universal Mapping Descriptor): Maps graph tensor/attribute inputs to kernel arguments.
  - **UED** (Universal Engine Descriptor): Declares an engine's identity, graph match (native C++ symbol or declarative ``nodes`` pattern), knobs, and numerical/behavior notes.
  - **UHD** (Universal Heuristic Descriptor): Trained performance prediction models for ``ModeA`` / ``ModeB`` ranking.

  Descriptor discovery is controlled by ``HIPDNN_DESCRIPTOR_DIR`` (replaces the provider's shipped tree), ``HIPDNN_DESCRIPTOR_RUNTIME_DIR`` and ``HIPDNN_DESCRIPTOR_PATH`` (additive roots), and ``HIPDNN_DISABLE_ENGINES`` (skips named engines). See :ref:`variables` for details.

SDK libraries
=============

hipDNN provides several C++ SDK libraries for plugin development.

Data SDK (``data_sdk``)
-----------------------

The Data SDK contains shared types and utilities used across hipDNN. It includes:

- Type helpers (for example, ``half`` and ``bfloat16``).
- Tensor and memory utilities.
- The engine name registry.

FlatBuffers SDK (``flatbuffers_sdk``)
-------------------------------------

The FlatBuffers SDK contains the FlatBuffers schemas, generated headers, and graph wrapper classes. It includes:

- FlatBuffers schema definitions for graphs, nodes, and attributes.
- Generated headers under ``hipdnn_flatbuffers_sdk/data_objects/``.
- Wrapper classes (``GraphWrapper``, ``NodeWrapper``, ``IEngineConfig``) for working with serialized graphs.

Plugin SDK (``plugin_sdk``)
---------------------------

The Plugin SDK contains the plugin API and utilities needed to create a plugin that hipDNN can consume. See :ref:`plugin-sdk-api` for the full API reference. It includes:

- Plugin interface definitions (``PluginApi.h``, ``EnginePluginApi.h``, ``HeuristicsPluginApi.h``).
- Base classes for engine implementation and kernel ingestion.
- Utilities for plugin development.

Test SDK (``test_sdk``)
-----------------------

The Test SDK provides utilities for testing plugins. It includes:

- `CPU reference implementation <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/OperationSupport-ReferenceImpl.md>`_ for validation (convolution, batchnorm, etc.). This implementation:

  - Provides ground-truth results for validating GPU implementations.
  - Supports core operations (convolution, batchnorm, pointwise).
  - Isn't intended for performance or production use.

- Test utilities (tolerances, seeds, logging).
- Mock objects for unit testing.
- FlatBuffer test utilities.

Plugin API
==========

The plugin API defines how kernel engine plugins interact with hipDNN:

- **Graph processing**: Topologically sorted graphs are passed in a serialized format to plugins using FlatBuffers.
- **FlatBuffers SDK objects**: Plugins use FlatBuffers SDK objects to deserialize and process graphs.
- **Capability reporting**: Plugins analyze graphs and report whether they can execute them.
- **Execution interface**: Plugins provide execution methods for supported operations.

Engine IDs
==========

Every engine used by hipDNN requires an engine ID that is unique among all loaded engines. hipDNN enforces this at load time. A plugin that repeats an ID within itself is rejected outright. When two plugins claim the same ID, the plugin that loaded first keeps the engine; hipDNN logs an error and drops the later plugin's engine, leaving the rest of that plugin loaded. A dropped engine doesn't appear in enumeration and can't be selected or executed.

hipDNN uses a deterministic hash-based system for managing engine IDs. This system converts human-readable engine names to ``int64_t`` identifiers.

When creating a new engine, select a unique descriptive name.
During development, add the ``HIPDNN_REGISTER_ENGINE(MY_CUSTOM_ENGINE)`` macro to a source file in your project.
This creates variables such as ``MY_CUSTOM_ENGINE_ID`` for retrieving the engine's unique ID, and checks the name against other engine names registered in the same module.

Benefits
--------

- **Deterministic**: The same name always produces the same ID.
- **Collision-resistant**: Hash algorithm minimizes collision risk.
- **Human-readable**: Debug logs can show meaningful engine names.
- **Forward compatible**: New engines can be used without registry updates.

Use engine IDs
--------------

.. code:: cpp

  #include <hipdnn_data_sdk/utilities/EngineNames.hpp>

  // This macro registers the engine name and creates helper variables
  // such as MY_CUSTOM_ENGINE_ID for this engine.
  HIPDNN_REGISTER_ENGINE(MY_CUSTOM_ENGINE)

  class MyCustomEngine : public hipdnn_plugin_sdk::IEngine< ... >
  {
  public:
      explicit MyCustomEngine(int64_t id);

  private:
      int64_t _id;
  };
  ...
  auto engine = std::make_unique<MyCustomEngine>(MY_CUSTOM_ENGINE_ID);

Register new engine names
----------------------------

Adding your engine name to the built-in registry is optional. A plugin that reports its own engine names, as described in :ref:`engine-names`, is displayed correctly without being registered, so a drop-in plugin can ship without any change to hipDNN source.

Engines that are built into the hipDNN tree are listed in `data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/data_sdk/include/hipdnn_data_sdk/utilities/EngineNames.hpp>`_. To add one, submit a GitHub pull request in this format:

.. code:: cpp

  HIPDNN_REGISTER_ENGINE(MY_CUSTOM_ENGINE)

Registration lets hipDNN name the engine even when the plugin that provides it doesn't report a name of its own.

Test it locally. You can use unregistered names during development, and you can keep the ``HIPDNN_REGISTER_ENGINE()`` macro in your plugin after the name is added to the registry.

.. _engine-names:

Engine names
============

hipDNN shows a human-readable name for every engine it knows about. The name appears in ``hipdnn_list_engines`` output, in frontend graph and autotune logging, in the ``HIPDNN_ATTR_ENGINE_NAME_EXT`` attribute of an engine descriptor, and in the ``engineName`` field returned by ``hipdnnGetEngineInfo_ext``.

Report names from your plugin
-----------------------------

Add a static ``getEngineName`` member to your container type. The plugin SDK detects it and exports the ``hipdnnEnginePluginGetEngineName`` entry point on your behalf, so you never write the ``extern "C"`` function yourself:

.. code:: cpp

  // MyContainer.hpp
  static hipdnnPluginStatus_t getEngineName(int64_t engineId, const char** name);

  // MyContainer.cpp
  hipdnnPluginStatus_t MyContainer::getEngineName(int64_t engineId, const char** name)
  {
      if(name == nullptr)
      {
          return HIPDNN_PLUGIN_STATUS_BAD_PARAM;
      }

      if(engineId == MY_CUSTOM_ENGINE_ID)
      {
          *name = MY_CUSTOM_ENGINE_NAME;
          return HIPDNN_PLUGIN_STATUS_SUCCESS;
      }

      return HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE;
  }

The status contract is:

- ``HIPDNN_PLUGIN_STATUS_SUCCESS``: ``*name`` points at a NUL-terminated name for the engine. A ``NULL`` or empty ``*name`` alongside this status leaves the engine unnamed, exactly as ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` would.
- ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE``: the plugin supplies no name for this engine. Report this for an ``engineId`` you don't recognize too — it is the only penalty-free decline.
- ``HIPDNN_PLUGIN_STATUS_BAD_PARAM``: ``name`` is ``NULL``. hipDNN never passes ``NULL``, so reaching this is a defect.

Other requirements:

- The string is owned by the plugin and must stay valid for the lifetime of the loaded library. Use a string literal or an entry in a static table; returning a stack buffer is a use-after-free.
- On any status other than ``HIPDNN_PLUGIN_STATUS_SUCCESS``, hipDNN doesn't read ``*name``. ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` is the supported way to leave an engine unnamed; any other failure is treated as a plugin defect and drops that engine with an error naming the status.
- The engine ID must be the hash of the reported name, so that ``engineNameToId(name) == engineId``. Deriving both from ``HIPDNN_REGISTER_ENGINE`` satisfies this automatically. hipDNN verifies it when it loads the plugin and drops any engine that fails; see :ref:`engine-name-conflicts`.
- The name must not parse as an engine ID, unless it is registered with ``HIPDNN_REGISTER_ENGINE``, which keeps its registered ID. hipDNN replaces an unregistered name such as ``1234`` or ``0xFF`` with the hexadecimal form of the engine's own ID and logs a warning naming the plugin, the engine, and the replaced name.
- The implementation must be thread-safe.

``getEngineName`` is optional. The entry point is emitted whether or not your container defines the member; when the member is absent, it reports ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` and hipDNN names the engine itself.

Detection is by callability, so a member the SDK cannot call reads as opting out and the engine falls back to a hex ID. To have the compiler confirm the member is seen, assert the trait the SDK uses:

.. code:: cpp

  static_assert(hipdnn_plugin_sdk::HasGetEngineName<MyContainer>::value);

The entry point is available to build against from Plugin SDK engine API version 1.4.0 onward. hipDNN calls it whenever the symbol is exported, regardless of the API version your plugin reports.

Name resolution
---------------

hipDNN resolves a name by trying ``hipdnnEnginePluginGetEngineName``, then the registry in ``EngineNames.hpp``, then a zero-padded uppercase hexadecimal rendering of the engine ID, such as ``0x000000000000001A``. A resolved name is therefore never empty. Every backend surface uses this same order, so enumeration through ``hipdnnGetEngineInfo_ext`` and graph-scoped reporting through ``HIPDNN_ATTR_ENGINE_NAME_EXT`` always agree on an engine's name.

Frontend calls reach the plugin entry point only when given a handle. The handle-free overloads of ``Graph::get_engine_configs()``, ``Graph::get_plan_name()``, and ``Graph::get_plan_name_at_index()``, kept for callers written against their earlier signatures, start at the registry instead, so an unregistered plugin engine reads as its hexadecimal ID there. Pass a handle to see the name your plugin reports.

The ``name`` field of the engine's ``EngineDetails`` payload records the name an engine carries, but hipDNN never resolves from it. ``EngineDetails`` exists only once a graph does, so a name carried there is invisible to the load-time checks under :ref:`engine-name-conflicts`. Implementing ``hipdnnEnginePluginGetEngineName`` is the only way a plugin can name its engines; filling in ``EngineDetails.name`` without it makes hipDNN log a warning identifying the plugin, the engine, and the name it had to ignore.

When the entry point and the ``EngineDetails`` record disagree, hipDNN uses the entry point's name and logs a warning naming the plugin, the engine ID, and both strings.

.. _engine-name-conflicts:

Name conflicts
--------------

An engine name is a key, not just a display label. hipDNN admits an engine only when the two rules below hold, and drops it otherwise — logging an error that names the plugin, the engine, and the reason. The rest of the plugin still loads.

- **The name must hash to the engine ID**: ``engineNameToId(name) == engineId``. An engine that reports no name at all is exempt, so plugins built before the entry point existed keep loading unchanged.
- **The engine ID must be unused**: the first plugin to declare an ID keeps it.

Because names hash to IDs and IDs are unique, engine names are unique across loaded engines as well, and a name can never resolve to an engine other than the one that reports it. The same rules apply to names in the built-in registry, whose IDs are hashes of the same names.

Since a name is a key, namespace it. Prefix every engine name with your vendor or plugin name — ``acme::fast_conv`` or ``ACME_FAST_CONV`` — so a generic name such as ``FAST_CONV`` cannot collide with an engine hipDNN or another vendor ships under the same name. A collision drops one of the two engines, and which one survives depends on load order, so a namespaced name is what keeps your engine available.

Addressing an engine by name
----------------------------

``hipdnnGetEngineIdByName_ext`` resolves any name the enumeration reports back to its engine ID, and ``hipdnnGetEngineNameById_ext`` resolves an engine ID back to that same name without needing the engine's index. The two are exact inverses over the loaded engines, so an ID read from a log line, a serialized plan, or ``HIPDNN_ATTR_ENGINE_GLOBAL_INDEX`` can be turned into a name and back. An ID that no loaded engine provides reports ``HIPDNN_STATUS_NOT_SUPPORTED`` rather than a synthesized name.

``Graph::set_preferred_engine_id_ext(name)`` and ``Graph::deselect_engines(names)`` take a string rather than an ID. Neither is given a handle, so neither queries the loaded engines: each turns the string into an ID with ``engineNameOrIdToId``, which tries the built-in registry, then a numeric parse accepting decimal and ``0x``-prefixed hexadecimal, then the ``engineNameToId`` hash. A plugin engine's declared name hashes to that engine's own ID, so the hash alone lands on the right engine, and a hexadecimal ID pasted from ``hipdnn_list_engines`` selects or bars the engine it identifies.

The string therefore always yields an ID, and a name that names nothing is indistinguishable from one naming an engine this graph has no candidate for. A misspelled name resolves to an ID no candidate carries: ``deselect_engines`` bars nothing and ``set_preferred_engine_id_ext`` falls back to the heuristics' top pick. To check a name took effect, read the log — ``deselect_engines`` reports each name with the ID it resolved to when it is called, and the graph reports each plan it bars when the plans are built. A string that appears only in ``EngineDetails.name`` never becomes an engine's name, so it selects nothing on these surfaces either.

A declared name that is itself a number, such as ``1234`` or ``0xFF``, would read here as that numeric ID rather than as the engine declaring it, because the numeric parse runs before the hash. hipDNN therefore never lists an engine under such a name: it uses the hexadecimal form of the engine's own ID instead, so every name the enumeration reports resolves back to its engine. Namespacing an engine name avoids the replacement.

Both surfaces retain the resolved ID whether or not it selected anything. That ID is what ``Graph::get_preferred_engine_id_ext()`` reports back and what a serialized graph descriptor carries, so a preference set from a string that matched nothing reads back as the hash of that string rather than as "unset".

A policy is handed bare engine IDs through ``hipdnnHeuristicPolicySetEngineIds`` and no handle, so the ``HIPDNN_HEUR_FALLBACK_ENGINE_ORDER`` environment variable and the engine override rules in the heuristic config file turn an operator's string into an ID without the resolver. They can do so exactly: a declared name hashes to the engine's ID, and an engine that declares none is displayed as its ID in hexadecimal, which both surfaces also parse. Either spelling can be pasted from the enumeration.

.. _optional-prediction-exports:

Optional prediction exports
===========================

hipDNN looks each of the following entry points up when the plugin loads. Every one is optional. Where an entry point accepts ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` as an answer, that answer is treated exactly like a missing export; what hipDNN then reports differs per entry point, as each item states. The declarations and full contracts are in ``EnginePluginApi.h`` and ``HeuristicsPluginApi.h``.

Engine plugins (engine plugin API 1.7.0)
----------------------------------------

The current Engine Plugin C ABI version is ``1.7.0`` (``HIPDNN_ENGINE_API_VERSION`` in ``hipdnn_plugin_sdk/engine_api_version.h``). Minor versions are backward compatible; hipDNN checks the plugin's reported API version against graph-level feature gates defined in ``PluginVersionConstants.hpp``:

.. list-table::
   :widths: 1 5
   :header-rows: 1

   * - Min API version
     - Gated capability / additive ABI surface
   * - ``1.0.0``
     - Baseline Engine Plugin C ABI (``K_ENGINE_PLUGIN_API_VERSION_BASELINE``).
   * - ``1.1.0``
     - Runtime override-shape execution (``K_OVERRIDE_EXECUTE_MIN_API_VERSION``).
   * - ``1.2.0``
     - Runtime pass-by-value scalar tensors (``K_PASS_BY_VALUE_MIN_API_VERSION``).
   * - ``1.3.0``
     - Ragged tensors and non-default tensor byte alignment (``K_RAGGED_TENSOR_MIN_API_VERSION``, ``K_TENSOR_ATTRIBUTE_ALIGNMENT_MIN_VERSION``).
   * - ``1.4.0``
     - Non-default ragged offset multiplier (``K_RAGGED_OFFSET_MULTIPLIER_MIN_VERSION``) and plugin-reported engine names (``hipdnnEnginePluginGetEngineName``).
   * - ``1.5.0``
     - Optional UHD prediction and candidate enumeration exports (``hipdnnEnginePluginEnumerateCandidates``, ``hipdnnEnginePluginGetPrediction``).
   * - ``1.6.0``
     - SDPA forward ``cu_seq_len_q`` / ``cu_seq_len_kv`` support (``K_CU_SEQ_LEN_MIN_API_VERSION``).
   * - ``1.7.0``
     - SDPA backward extensions: ``dSink``, RNG dump, and deterministic execution (``K_SDPA_BWD_EXTENSIONS_MIN_API_VERSION``).

The following optional prediction entry points were introduced in engine plugin API ``1.5.0``:

- ``hipdnnEnginePluginEnumerateCandidates`` returns one page of the engine's matched catalog in the ``candidate_page`` of a serialized ``EngineDetails``. Explicit knob settings in the engine config restrict the catalog. ``offset`` is zero-based and must not exceed the total count; ``limit`` must be in ``[1, 10000]``. Candidate IDs are non-empty and unique, and their order is stable across calls and independent of ranking. A page must hold exactly ``min(limit, total_count - offset)`` candidates and echo the requested engine ID and ``offset``; hipDNN rejects any other page with ``HIPDNN_STATUS_PLUGIN_ERROR``. An empty page is therefore a successful answer: at ``offset`` 0 it means the engine has no candidates (``total_count`` is 0), and at ``offset`` equal to ``total_count`` it means the catalog is exhausted. A missing export or ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` makes the candidate query fail with ``HIPDNN_STATUS_NOT_SUPPORTED`` instead, and any other failure status with ``HIPDNN_STATUS_PLUGIN_ERROR``. Free a successful response with ``hipdnnEnginePluginDestroyEngineDetails``.
- ``hipdnnEnginePluginGetPrediction`` describes (``evaluate`` = 0) or evaluates (``evaluate`` = 1) a UHD prediction for an engine (``HIPDNN_ENGINE_PREDICTION_ENGINE``, tuning off) or for one exact configuration (``HIPDNN_ENGINE_PREDICTION_CONFIGURATION``, complete knob settings). It must not benchmark, tune, or run GPU work, and a missing prediction never changes applicability. The result's metric is always the engine config's ranking metric (``tflops`` when empty); an engine with no model for that metric reports ``UNAVAILABLE``, and an unregistered metric is ``HIPDNN_PLUGIN_STATUS_BAD_PARAM``. Free the serialized ``EnginePrediction`` with ``hipdnnEnginePluginDestroyEngineDetails``; it is left empty on failure. A missing export or ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` reaches the caller as an ``UNAVAILABLE`` prediction whose reason says the engine exposes no prediction capability, so the status alone does not tell it apart from an engine with no model for the metric. Any other failure status, and a malformed or inconsistent response, reaches the caller as an ``INVALID`` prediction rather than an error.

Plugins built on ``EnginePluginImpl.inl`` export both entry points. The ``IEngine`` defaults report enumeration as ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` and every prediction as ``UNAVAILABLE``; override ``enumerateCandidates`` and ``getPrediction`` to provide them.

Heuristic plugins (heuristic plugin API 0.1.0)
----------------------------------------------

- ``hipdnnHeuristicPolicyFinalizeWithHost`` is called instead of ``hipdnnHeuristicPolicyFinalize`` when exported. It receives a ``hipdnnHeuristicHostCallbacks_t`` table whose ``get_prediction`` callback returns verified ``EnginePrediction`` buffers for the input candidate engine IDs only, in the units of ``ranking_metric``. The table, its strings, and every returned buffer are borrowed for the duration of the call: don't retain or free them, and don't call back after returning. Check ``version`` and ``struct_size`` before reading fields; a version 1 table has no ``ranking_metric`` and means ``tflops``. A ``NULL`` host means predictions are unavailable. A prediction-ranking policy orders by ``ranking_metric`` in that metric's direction and declines (``out_applied`` = 0) when no candidate has a usable prediction. Declining is the only way to opt out once exported: any status other than ``HIPDNN_PLUGIN_STATUS_SUCCESS``, ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` included, is a plugin error.
- ``hipdnnHeuristicPolicyGetEngineConfig`` returns the exact serialized ``EngineConfig`` chosen for an engine ID the policy returned, after a successful finalize. Its ``engine_id`` must match that engine and it must keep every knob setting that was scored. The buffer stays owned by the policy descriptor until the descriptor's next mutation or destruction; the host doesn't free it. A missing export or ``HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE`` means the policy has no configuration for that engine.

Create a kernel engine plugin
=============================

This section focuses on developing kernel engine plugins.

Prerequisites
-------------

Before creating a plugin, ensure you've installed hipDNN. Plugins depend on the hipDNN Data SDK and Plugin SDK headers.

Steps
-----

1. Create the plugin structure.

   1. Create a new project or repository for your plugin.
   2. Add definitions for the plugin interface defined in `plugin_sdk/include/hipdnn_plugin_sdk/EnginePluginApi.h <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/EnginePluginApi.h>`_. See :ref:`miopen-provider` for an implementation reference.

2. Implement the plugin API functions.

   The underlying implementation below the plugin API level is entirely at the developer's discretion. While the following architectural components are recommended for code organization and maintainability, the only true requirement is to implement the exported API functions defined in ``EnginePluginApi.h``. However, the common architectural pattern consists of:

   - **Engine manager**: Manages available engines and their capabilities.
   - **Engine**: Implements graph execution for specific operations (each engine must have a globally unique ``int64_t`` ID).
   - **Execution plans**: Define how operations are executed.
   - **Engine name and ID**: Name your engine, derive its ID from that name, and report the name through your container's ``getEngineName``. See :ref:`engine-names`.

3. Build and deploy the plugin.

   - Configure CMake to build the plugin as a shared library.
   - Install it in the ROCm hipDNN plugin directory where hipDNN can discover it at runtime or use the ``HIPDNN_PLUGIN_DIR`` environment variable to force hipDNN to only load plugins from the folder specified in the environment variable.

Typical implementation details
------------------------------

The **Engine manager** is responsible for:

- Creating and managing engine instances.
- Reporting supported operations.
- Handling resource allocation.
- Managing device-specific contexts.

For **Engine implementations**:

- Each engine must have a globally unique ``int64_t`` identifier.
- Implement ``isApplicable()`` to check if the engine solves the given graph. Return ``false`` to decline a graph; that is the supported way to opt out. A ``std::exception`` thrown from ``isApplicable()`` is skipped with a warning for that engine; any other exception type ends the plugin's applicability query and the host skips the plugin. An error status from ``hipdnnEnginePluginGetApplicableEngineIds`` makes the host skip the plugin with a warning on the heuristic path, but when a caller pins one of the plugin's engines, the plugin's error is returned to that caller. A graph the engine accepts must be one it can build a plan for. If an engine that accepted a graph fails to create the plan (any failure from ``hipdnnEnginePluginCreateExecutionContext``), the frontend's default ``build_plans`` tolerates it: it logs a warning and tries the other ranked engines, scanning from the top, and fails with ``GRAPH_EXECUTION_PLAN_CREATION_FAILED`` only when no engine's plan builds. That tolerance is a safety net for a plugin bug, not a way to decline; fix the plugin or decline at ``isApplicable()``.
- Create execution contexts for executing plans.

  - Handle operation-specific kernel launches.
  - Manage memory transfers and synchronization.

**Execution plans** for kernel engines:

- Map hipDNN operations to backend-specific kernel implementations.
- Define memory layouts and data transformations.
- Specify kernel launch configurations.
- Handle device-specific optimizations.

In general, the best practices consist of:

- Organizing kernels by operation type.
- Efficiently managing device memory allocations and transfers.
- Validating inputs and providing meaningful error messages and logs via the SDK.
- Properly managing compute streams for asynchronous execution.
- Profiling kernels and optimizing for target hardware.
- Validating and documenting supported operations, hardware requirements, and limitations.
- Including unit tests and integration tests.

Example engine plugin implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A fully functional example of a hipDNN engine plugin is available `here <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/samples/example_engine_plugin/README.md>`_.

Build configuration
~~~~~~~~~~~~~~~~~~~

Your plugin's ``CMakeLists.txt`` must:

- Build as a shared library.
- Enable Position Independent Code (PIC) compilation for the library.
- Link against the hipDNN Data SDK and Plugin SDK.
- Set appropriate install paths.
- Link to the required compute libraries (that is, HIP).

Use hipDNN SDKs in external plugins
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When building an external plugin, the hipDNN Data SDK provides CMake variables to help you install your plugin in the correct location:

- Absolute path: (``HIPDNN_FULL_INSTALL_PLUGIN_ENGINE_DIR``):

  - Computed at ``find_package()`` time relative to the installed hipDNN location.
  - This is intended for *developer use only*.

- Relative path (``HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR``):

  - This is recommended for installations.
  - Automatically prepends the ``CMAKE_INSTALL_PREFIX`` of the consumer.
  - Remains correct when setting the prefix during the CMake install command.

.. code:: cmake

  find_package(hipdnn_data_sdk CONFIG REQUIRED) # or hipdnn_frontend which includes hipdnn_data_sdk

  # Example: Configure your plugin to install to the correct location
  install(
      TARGETS your_plugin_name
      LIBRARY DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}
  )

This ensures your plugin will be installed to the same directory structure that hipDNN expects for plugin discovery.

Build and install directory structure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The hipDNN build system maintains consistent directory structures for plugins:

The hipDNN plugins are installed in the ROCm install folder:

.. code::

  /opt/rocm/lib/
  └── hipdnn_plugins/
      └── engines/
          └── your_plugin.so


Install your plugin to this folder to have it included automatically by hipDNN. Note that if the ``HIPDNN_PLUGIN_DIR`` environment variable is set, the plugins will only be loaded from that folder and not the ROCm folder.

.. _plugin-loading:

Plugin loading
==============

hipDNN supports dynamic plugin loading with configurable search paths.

Default plugin loading
----------------------

By default, hipDNN loads plugins from ``./hipdnn_plugins/engines/``.
This path is relative to the hipDNN backend shared library location in the ROCm install folder, typically ``/opt/rocm/lib/`` on Linux.

Default structure example:

.. code::

  /opt/rocm/lib/
  └── hipdnn_plugins/
      └── engines/
          ├── miopen_plugin.so
          └── other_plugin.so

Environment variable override
------------------------------

You can override the default plugin directory using the ``HIPDNN_PLUGIN_DIR`` environment variable. This is particularly useful for testing and development:

.. code:: bash

  # Load plugins from a custom directory
  export HIPDNN_PLUGIN_DIR=/path/to/test/plugins

  # Example: Load test plugins during testing
  export HIPDNN_PLUGIN_DIR=/home/user/hipDNN/build/lib/test_plugins

When ``HIPDNN_PLUGIN_DIR`` is set, hipDNN will *only* load plugins from the specified directory and supplementary custom paths, ignoring the default location. This allows complete control over which plugins are loaded, which is essential for:

- Running tests with test-specific plugins.
- Development and debugging of new plugins.
- Isolating production plugins from test plugins.

See :ref:`plugin-loading-variables` for details on using the ``HIPDNN_PLUGIN_DIR`` to control plugin loading.

Custom plugin paths
-------------------

Prior to creating a hipDNN handle, you can specify custom plugin paths using the ``hipdnnSetEnginePluginPaths_ext`` backend API function before the hipDNN handle is created:

.. code:: c

  hipdnnStatus_t hipdnnSetEnginePluginPaths_ext(
      size_t num_paths,
      const char* const* plugin_paths,
      hipdnnPluginLoadingMode_ext_t loading_mode
  );

Plugin symbol resolution
------------------------

On Linux, all plugins are loaded with ``RTLD_NOW | RTLD_LOCAL`` to ensure that all symbols are resolved at load time.
This means that all dependencies must be satisfied when the plugin is loaded. To avoid symbol conflicts, all plugins must be built with ``-fvisibility=hidden`` to limit symbol exposure.

Path resolution
~~~~~~~~~~~~~~~

Custom paths can be:

- **Relative paths**: Resolved from the backend shared library location.
- **Absolute paths**: Used as specified.

Loading modes
~~~~~~~~~~~~~~

``HIPDNN_PLUGIN_LOADING_ADDITIVE``: Adds new paths to the existing plugin search paths.
``HIPDNN_PLUGIN_LOADING_ABSOLUTE``: Only loads from the specified paths.

Example usage
~~~~~~~~~~~~~

.. code:: c

  // Add custom plugin directories
  const char* custom_paths[] = {
      "/home/user/my_plugins",        // Absolute path
      "./local_plugins",              // Relative to backend shared library
      "/opt/custom/hipdnn/plugins"
  };

  hipdnnSetEnginePluginPaths_ext(
      3,                              // Number of paths
      custom_paths,                   // Array of path strings
      HIPDNN_PLUGIN_LOADING_ADDITIVE  // Add to existing paths
  );

Plugins are loaded according to the selected path schema during hipDNN handle creation. Changing paths after handle creation has no effect until another handle is created.

Query loaded plugins
--------------------

After creating a hipDNN handle, you can query which engine plugins were successfully loaded using the ``hipdnnGetLoadedEnginePluginPaths_ext`` backend API function:

.. code:: c

  hipdnnStatus_t hipdnnGetLoadedEnginePluginPaths_ext(
      hipdnnHandle_t handle,
      size_t* numPluginPaths,
      char** pluginPaths,
      size_t* maxStringLen
  );

This function uses a two-call pattern:

- **First call**: Query the number of plugins and required buffer size:

  .. code:: cpp

    size_t num_plugins = 0;
    size_t max_len = 0;

    hipdnnGetLoadedEnginePluginPaths_ext(handle, &num_plugins, nullptr, &max_len);

- **Second call**: Retrieve the actual plugin paths:

  .. code:: cpp

    std::vector<std::vector<char>> buffers(num_plugins, std::vector<char>(max_len));
    std::vector<char*> ptrs;
    ptrs.reserve(num_plugins);
    for(size_t i = 0; i < num_plugins; ++i) ptrs.push_back(buffers[i].data());

    hipdnnGetLoadedEnginePluginPaths_ext(handle, &num_plugins, ptrs.data(), &max_len);

    for(size_t i = 0; i < num_plugins; ++i)
    {
        std::cout << "Loaded plugin: " << buffers[i].data() << '\n';
    }

Test plugins
============

Testing is crucial for ensuring plugin reliability and correctness. Plugins should include both unit tests and integration tests to validate their functionality.

Test structure
--------------

Following the `Testing Strategy <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/testing/TESTING_STRATEGY.md>`_, plugins should organize tests as follows:

.. code::

  your_kernel_plugin_project/
  ├── tests/                    # Unit tests
  │   ├── TestEngine.cpp
  │   ├── TestKernels.cpp
  │   └── TestUtilties.cpp
  └── integration_tests/        # End-to-end integration tests
      ├── Operation1Test.cpp
      └── Operation2Test.cpp

Unit tests
----------

Unit tests focus on the internal implementation of your plugin components:

- **Location**: ``<plugin_name>/src/tests/``
- **Purpose**: Test individual components in isolation (engines, utilities, kernel logic).
- **Requirements**:

  - Must be fast-running.
  - Typically, unit tests should never access GPU hardware. If unit tests need to access the GPU hardware, use the ``SKIP_IF_NO_DEVICES()`` macro to automatically skip the test if no HIP devices are found.
  - Use mocking/stubbing for dependencies where appropriate.
  - Should work on both Windows and Linux.

Integration tests
-----------------

Integration tests validate end-to-end functionality of your plugin. There are currently two categories of integration tests, internal and external.

Internal integration tests are run as part of the plugin's own test suite:

- **Location**: ``<plugin_name>/src/integration_tests/``
- **Purpose**: Validate correctness of graph execution and accuracy of results.
- **Requirements**:

  - Test complete operation graphs.
  - Validate against reference implementations.
  - Test different data types, layouts, dimensions, and edge-cases for each.
  - Enable tests for all supported ASICs.
  - A GPU is typically required for meaningful validation. Use the ``SKIP_IF_NO_DEVICES()`` macro to automatically skip the test if no HIP devices are found.
  - Tests are divided into two categories designated by the prefix argument passed to ``INSTANTIATE_TEST_SUITE_P``.

The internal integration tests are typically simple tests to ensure that the plugin is able to properly load and run kernels on GPU hardware. Integrations tests for numerical accuracy are better handled using the external integration tests (below).

    - **Smoke**: These tests are designed to test features using the smallest possible shape and run quickly (the combined smoke test run time must be under 5 mins).
    - **Full**: These tests can contain regression shapes, large shapes, or slow shapes.

External integration tests use a cross-provider test executable (``hipdnn_integration_tests``) that loads plugins, runs end-to-end graph bundles, and validates each engine's declared ``.support.json`` support claims. For details on bundles, sweeps, and support claims, see `Integration Tests <https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/integration-tests/docs/README.md>`_ in the hipDNN repository.

.. note::

  See `general testing principles <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/testing/TESTING_STRATEGY.md#methodology>`_.

Example: MIOpen provider plugin
================================

See :ref:`miopen-provider` for more information.

Troubleshooting
===============

Plugin loading failures
-----------------------

When a plugin fails to load or initialize, hipDNN logs an error and continues loading other plugins. Common issues include the following.

Plugin handle creation fails
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

If you see errors like ``"Failed to create handle for plugin 'PluginName'"``, this typically indicates:

- Missing dependencies that the plugin requires at runtime.
- GPU initialization failures (for example, no compatible device found).
- Plugin internal initialization errors.

**Solution**: Check that all plugin dependencies are satisfied, library load paths are set correctly, and a compatible GPU device is available.

Null handle returned
~~~~~~~~~~~~~~~~~~~~~

If you see ``"Plugin 'PluginName' returned null handle"``, the plugin's ``hipdnnEnginePluginCreate`` function returned a null pointer without throwing an exception.

**Solution**: Review the plugin's handle creation logic to ensure it either returns a valid handle or throws an exception with a meaningful error message.

Symbol collisions between plugins
---------------------------------

When multiple plugins are loaded and one or more plugins don't properly hide their symbols, you may encounter:

- Handle collision errors: ``"Plugin 'PluginName' returned a handle that collides with another plugin"``
- Unexpected behavior where one plugin's functions are called instead of another plugin's functions.
- Crashes or undefined behavior during plugin operations.

This occurs because dynamically loaded shared libraries can inadvertently share symbols, causing one plugin's function to override another plugin's function.
If the plugin loads successfully in isolation, then this could be the issue.

Example error log
~~~~~~~~~~~~~~~~~

.. code::

  [ERROR] Plugin 'my_plugin' returned a handle that collides with another plugin.
          This may indicate a symbol collision between plugins.
          Ensure all plugins are built with -fvisibility=hidden.


Solution
~~~~~~~~

All plugins must be built with symbol visibility hidden to prevent symbol collisions:

1. Add this code to your plugin's ``CMakeLists.txt``:

   .. code:: cmake

     set(CMAKE_CXX_VISIBILITY_PRESET hidden)
     set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

   Alternatively, add ``-fvisibility=hidden`` to your compiler flags:

   .. code:: cmake

     target_compile_options(your_plugin PRIVATE -fvisibility=hidden)

2. Only export the required plugin API symbols. The plugin SDK macros handle this automatically when visibility is hidden by default.

Verification
~~~~~~~~~~~~

To verify your plugin has proper symbol visibility:

.. code:: bash

  # List exported symbols (should only show plugin API functions)
  nm -gD your_plugin.so | grep " T "

  # Expected output should only contain:
  # hipdnnEnginePluginCreate
  # hipdnnEnginePluginDestroy
  # hipdnnEnginePluginGetAllEngineIds
  # hipdnnEnginePluginGetEngineName
  # ... (other plugin API functions)

If you see many internal symbols exported, your visibility settings are incorrect.

``hipdnnEnginePluginGetEngineName`` is present whether or not your container implements ``getEngineName``. See :ref:`engine-names`. The same holds for ``hipdnnEnginePluginEnumerateCandidates`` and ``hipdnnEnginePluginGetPrediction``; see :ref:`optional-prediction-exports`.
