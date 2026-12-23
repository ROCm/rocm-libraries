.. meta::
  :description: Learn how to serialize and deserialize hipDNN operation graphs and compiled execution plans.
  :keywords: hipDNN, ROCm, serialization, FlatBuffers, JSON, execution plan

.. _serialize-graphs-plans:

************************************************
Serialize graphs and execution plans in hipDNN
************************************************

hipDNN supports two levels of serialization:

- **Graph serialization**: Save and restore a portable operation graph as JSON or binary FlatBuffers so you can inspect graphs, share reproducers, or rebuild plans on any supported GPU.
- **Compiled execution plan serialization**: Save and restore a finalized backend execution plan as binary bytes to avoid recompiling kernels across process launches.

Graph serialization
===================

Graph serialization encodes the operation graph (nodes, tensors, attributes, and graph-level data types) into either a JSON string or a binary byte vector.

Binary FlatBuffer serialization
-------------------------------

Use ``serialize(std::vector<uint8_t>&)`` or ``to_binary()`` to serialize a graph, and ``deserialize()`` or ``from_binary()`` to restore it:

- Passing a ``hipdnnHandle_t`` to ``deserialize(handle, data)`` or ``from_binary(handle, data)`` reconstructs the frontend graph and finalizes the backend operation graph descriptor in one step — no separate ``validate()`` or ``build_operation_graph()`` call is required.
- Calling the handle-free overload ``deserialize(data)`` or ``from_binary(data)`` restores only the frontend graph structure. Call ``build_operation_graph(handle)`` before creating execution plans.

.. note::

  When a graph has a finalized execution plan whose engine supports plan serialization, binary ``serialize()`` / ``to_binary()`` embeds that active compiled plan alongside the graph. Restoring with ``deserialize(handle, data)`` restores both; calling the handle-free ``deserialize(data)`` drops the embedded plan so you can rebuild a fresh plan.

JSON serialization
------------------

Use ``serialize(std::string&)`` (or ``serialize(nlohmann::json&)``) and ``deserialize(handle, jsonString)`` for human-readable graph dumps, debugging, or sharing reproducers.

.. note::

  JSON cannot represent ``NaN`` or infinity. Graphs containing non-finite scalar values fail JSON serialization; use binary serialization for those graphs.

Worked example
--------------

The following example (from `samples/serialization/SerializationRoundTrip.cpp <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/samples/serialization/SerializationRoundTrip.cpp>`_) serializes a built convolution graph to JSON and binary, restores each copy, looks up tensors by name, and executes:

.. code:: cpp

  #include <hipdnn_data_sdk/utilities/Tensor.hpp>
  #include <hipdnn_data_sdk/utilities/Workspace.hpp>
  #include <hipdnn_frontend.hpp>

  using namespace hipdnn_frontend;
  using namespace hipdnn_data_sdk;

  // 1. JSON round-trip (requires JSON support; omit if HIPDNN_FRONTEND_SKIP_JSON_LIB is defined)
  std::string jsonData;
  HIPDNN_FE_CHECK(originalGraph.serialize(jsonData));

  graph::Graph jsonGraph;
  HIPDNN_FE_CHECK(jsonGraph.deserialize(handle, jsonData));
  HIPDNN_FE_CHECK(jsonGraph.create_execution_plans());
  HIPDNN_FE_CHECK(jsonGraph.check_support());
  HIPDNN_FE_CHECK(jsonGraph.build_plans());

  auto jsonTensors = jsonGraph.getTensorsByName();
  auto xJson = jsonTensors.at("x");
  auto wJson = jsonTensors.at("w");
  auto yJson = jsonTensors.at("y");

  // 2. Binary FlatBuffer round-trip
  std::vector<uint8_t> binaryData;
  HIPDNN_FE_CHECK(originalGraph.serialize(binaryData));
  // Equivalent convenience wrapper:
  // auto [binaryData, err] = originalGraph.to_binary();

  graph::Graph binaryGraph;
  HIPDNN_FE_CHECK(binaryGraph.deserialize(handle, binaryData));
  // Equivalent convenience wrapper:
  // HIPDNN_FE_CHECK(binaryGraph.from_binary(handle, binaryData));
  HIPDNN_FE_CHECK(binaryGraph.create_execution_plans());
  HIPDNN_FE_CHECK(binaryGraph.check_support());
  HIPDNN_FE_CHECK(binaryGraph.build_plans());

  auto binaryTensors = binaryGraph.getTensorsByName();
  std::unordered_map<int64_t, void*> variantPack = {
      {binaryTensors.at("x")->get_uid(), xTensor.memory().deviceData()},
      {binaryTensors.at("w")->get_uid(), wTensor.memory().deviceData()},
      {binaryTensors.at("y")->get_uid(), yTensor.memory().deviceData()},
  };

  int64_t wsSize = 0;
  HIPDNN_FE_CHECK(binaryGraph.get_workspace_size(wsSize));
  utilities::Workspace workspace(static_cast<size_t>(wsSize));
  HIPDNN_FE_CHECK(binaryGraph.execute(handle, variantPack, workspace.get()));

Compiled execution plan serialization
=====================================

Compiled execution plan serialization saves only the finalized backend execution plan (including any compiled kernel code objects and launch metadata) without requiring you to re-run heuristics or recompile kernels on the next launch.

Check engine support
--------------------

Not every engine supports plan serialization. Check before saving — or require support during plan selection — using ``BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION``:

.. code:: cpp

  // Option 1: Restrict selection to engines that support plan serialization
  graph.select_behavior_notes({BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION});
  HIPDNN_FE_CHECK(graph.build(handle));

  // Option 2: Query a specific engine's behavior notes after build_operation_graph()
  std::vector<BehaviorNote> notes;
  HIPDNN_FE_CHECK(graph.get_behavior_notes_for_engine(engineId, notes));
  bool canSerialize = std::find(notes.begin(),
                                notes.end(),
                                BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION)
                      != notes.end();

Save and restore a compiled plan
--------------------------------

After ``build(handle)`` or ``build_plans()`` finalizes an active plan, serialize it with ``serialize_compiled_plan()`` or ``to_compiled_plan_binary()``, and restore it onto a fresh ``Graph`` with ``deserialize_compiled_plan()`` or ``from_compiled_plan_binary()``:

.. code:: cpp

  // Save the finalized execution plan
  auto [planBytes, saveErr] = builtGraph.to_compiled_plan_binary();
  // Or: std::vector<uint8_t> planBytes; builtGraph.serialize_compiled_plan(planBytes);

  // Restore in the same or a later process (must use the same tensor UIDs)
  graph::Graph restoredGraph;
  auto loadErr = restoredGraph.from_compiled_plan_binary(handle, planBytes);
  // Or: restoredGraph.deserialize_compiled_plan(handle, planBytes);

  int64_t wsSize = 0;
  restoredGraph.get_workspace_size(wsSize);
  utilities::Workspace workspace(static_cast<size_t>(wsSize));

  // Execute directly using the original tensor UIDs
  restoredGraph.execute(handle, variantPack, workspace.get());

.. important::

  ``deserialize_compiled_plan()`` restores only the backend execution plan, not frontend ``TensorAttributes``, names, or declared shapes. Keep track of the tensor UIDs you assigned when building the original graph so you can populate ``variantPack`` at execution time. If you need tensor metadata restored as well, use binary graph serialization (``to_binary()`` / ``from_binary(handle, data)``).

Device binding rules
--------------------

A finalized execution plan holds provider state created on a specific GPU (such as loaded HIP modules, MIOpen invokers, or hipBLASLt algorithms) and is bound to the device of the handle's stream:

- Executing a plan on a handle whose stream belongs to a different GPU fails with ``HIPDNN_STATUS_BAD_PARAM`` before any plugin is called, even when both GPUs have identical architecture.
- A concrete HIP stream maps to its owning device; the null stream, ``hipStreamLegacy``, and ``hipStreamPerThread`` map to the calling thread's current device.
- To run the same compiled plan on another compatible GPU, serialize it with ``serialize_compiled_plan()`` and deserialize those bytes with a handle on the target device via ``deserialize_compiled_plan()``. The deserialized plan is bound to that target device.

See :ref:`backend-architecture` for the low-level backend C API calls (``hipdnnBackendGetSerializedExecutionPlan_ext()`` and ``hipdnnBackendCreateAndDeserializeExecutionPlan_ext()``).

See also
========

- :ref:`build-execute`
- :ref:`autotune-and-heuristics`
- :ref:`backend-architecture`
