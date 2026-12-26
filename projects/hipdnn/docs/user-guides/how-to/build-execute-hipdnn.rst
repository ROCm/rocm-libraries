.. meta::
  :description: Learn how to build and execute operation graphs in hipDNN.
  :keywords: hipDNN, ROCm, graphs

.. _build-execute:

********************************************
Build and execute operation graphs in hipDNN
********************************************

This topic covers how to use the frontend API to build and execute graph operations in hipDNN.

The hipDNN frontend provides a C++ header-only API for building and executing operation graphs.

Frontend file structure
=======================

Here's the basic frontend file structure with links to the GitHub repository:

- `Library includes <https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/frontend/include>`_
- `Samples <https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/samples>`_
- `Unit tests <https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/frontend/tests>`_


Frontend architecture
=====================

See :ref:`architecture` for a conceptual description of the hipDNN graph, tensors, nodes, and attributes.

See :ref:`plugin-support` for a detailed list of the supported operations.

Simplified workflow example
===========================

Add ``hipdnn_frontend`` to your CMake project. See :ref:`add-hipdnn-steps` in :ref:`add-project` for more information.

This simplified sample code creates a graph, creates tensors, and adds operations before building and executing them:

.. code:: cpp

  #include <hipdnn_data_sdk/utilities/Constants.hpp>
  #include <hipdnn_data_sdk/utilities/Tensor.hpp>
  #include <hipdnn_data_sdk/utilities/Workspace.hpp>
  #include <hipdnn_frontend.hpp>

  using namespace hipdnn_frontend;
  using namespace hipdnn_data_sdk;

  // Create a graph
  graph::Graph graph;
  graph.set_io_data_type(DataType::FLOAT)
      .set_intermediate_data_type(DataType::FLOAT)
      .set_compute_data_type(DataType::FLOAT);

  // Create input tensors
  auto x = graph::Graph::tensor(graph::TensorAttributes()
                                    .set_dim({16, 16, 16, 16})
                                    .set_stride({4096, 256, 16, 1})
                                    .set_data_type(DataType::FLOAT));
  auto scale = graph::Graph::tensor(graph::TensorAttributes()
                                        .set_dim({1, 16, 1, 1})
                                        .set_stride({16, 1, 1, 1})
                                        .set_data_type(DataType::FLOAT));
  auto bias = graph::Graph::tensor(graph::TensorAttributes()
                                       .set_dim({1, 16, 1, 1})
                                       .set_stride({16, 1, 1, 1})
                                       .set_data_type(DataType::FLOAT));
  auto epsilon = graph::Graph::tensor(utilities::BATCHNORM_DEFAULT_EPSILON,
                                      ScalarType::COMPILE_TIME_CONST);

  // Add operations
  graph::BatchnormAttributes bnAttributes;
  bnAttributes.set_name("bn_training_node").set_epsilon(epsilon);

  auto [y, mean, inv_var, next_running_mean, next_running_var]
      = graph.batchnorm(x, scale, bias, bnAttributes);
  y->set_output(true);
  mean->set_output(true).set_data_type(DataType::FLOAT);
  inv_var->set_output(true).set_data_type(DataType::FLOAT);

  // Validate, build the operation graph, select an engine, and build plans.
  // (graph.build(handle) runs these five steps together.)
  graph.validate();
  graph.build_operation_graph(handle);

  // [Optional: apply engine filters or custom knob settings]

  graph.create_execution_plans();
  graph.check_support();
  graph.build_plans();

  int64_t workspaceSize = 0;
  graph.get_workspace_size(workspaceSize);
  utilities::Workspace workspace(static_cast<size_t>(workspaceSize));

  // Define memory for each tensor.
  // The utilities::Tensor class ensures sufficient memory is allocated on the
  // host and GPU and uses MigratableMemory to synchronize data between them.
  utilities::Tensor<float> xTensor(x->get_dim(), utilities::TensorLayout::NCHW);
  utilities::Tensor<float> scaleTensor(scale->get_dim());
  utilities::Tensor<float> biasTensor(bias->get_dim());
  utilities::Tensor<float> meanTensor(mean->get_dim());
  utilities::Tensor<float> invVarianceTensor(inv_var->get_dim());
  utilities::Tensor<float> yTensor(y->get_dim(), utilities::TensorLayout::NCHW);

  // [... populate input tensor data on host ...]

  // Map tensor UIDs to GPU device pointers in the variant pack.
  // MigratableMemory::deviceData() syncs host data to the GPU and returns its address.
  std::unordered_map<int64_t, void*> variantPack;
  variantPack[x->get_uid()] = xTensor.memory().deviceData();
  variantPack[scale->get_uid()] = scaleTensor.memory().deviceData();
  variantPack[bias->get_uid()] = biasTensor.memory().deviceData();
  variantPack[mean->get_uid()] = meanTensor.memory().deviceData();
  variantPack[inv_var->get_uid()] = invVarianceTensor.memory().deviceData();
  variantPack[y->get_uid()] = yTensor.memory().deviceData();

  // Execute the graph
  graph.execute(handle, variantPack, workspace.get());

  // Make graph output available on host.
  yTensor.memory().markDeviceModified();
  auto* yHostPtr = yTensor.memory().hostData();
  // Results available via yHostPtr[].

This is the basic frontend workflow:

1. Instantiate a :ref:`graph` that houses tensors and operations.
2. Create input tensors for the operations within the graph.
3. Add operations, which become :ref:`nodes`, attaching the input tensors to the nodes and creating output tensors from the node's operation. Any :ref:`attributes` you add configure the behavior of these nodes.
4. Continue adding operations and attributes using the output tensors from prior nodes as input tensors to new nodes.
5. The graph is processed to find a matching engine.
6. (Optional) Any non-default engine-specific configuration knobs are applied.
7. Execution plans are built, memory is allocated, tensor data is initialized.
8. The resulting plan is executed on the GPU hardware.

For complete working examples covering ``batchnorm``, ``convolution``, ``sdpa``, ``knobs``, ``dynamic``, ``autotune``, and ``serialization``, see the official `samples on GitHub <https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipdnn/samples>`_.

Next steps:

- :ref:`autotune-and-heuristics` to rank, filter, or benchmark candidate engines.
- :ref:`set-engine-knobs` to query and apply engine-specific configuration knobs.
- :ref:`serialize-graphs-plans` to save and restore graphs or compiled execution plans.
- :ref:`python-frontend` to build and run graphs from Python.

Variant pack
------------

The variant pack specifies which GPU memory address correspond to which tensors.
The tensors are added to the variant pack using the tensor UID as the key and the GPU memory address as the value.
It's the responsibility of the application to ensure sufficient GPU memory is allocated for each tensor, and to ensure data is synchronized between the GPU and host memory.
The Data SDK ``utilities::Tensor`` class assists with tensor host and GPU memory management, though it may not be suitable for all applications.

Measure execution time
======================

Use ``Graph::execute_timed_ext()`` to execute the active plan once and obtain an
``ExecutionTiming`` result. Allocate buffers and workspace before the call. The call
waits for timing to complete, but it does not perform hidden warmups or retries.

Check the returned ``Error`` before using the timing:

* ``DEVICE_ONLY`` means that a stall gate excluded host submission gaps.
* ``UNSTALLED`` means that the measurement did not use the gate. Depending on the
  runtime and engine, the event interval may include host submission time.
* ``INVALID`` means that no usable elapsed value is available.

Do not rank ``DEVICE_ONLY`` and ``UNSTALLED`` samples together. Valid elapsed values
are finite and non-negative; zero is valid for work below the event timer's resolution.

A watchdog timeout sets ``timedOut`` to true, ``quality`` to ``INVALID``, and leaves
``elapsedMs`` empty, even if execution succeeds. It does not disable later timed
executions. A bad ``Error`` also invalidates the timing; it does not imply that no
device work ran.

A finite negative elapsed time is a bad reading, not a failure: the call still returns
an OK ``Error``, ``quality`` is ``INVALID``, ``elapsedMs`` is empty, and execution ran
exactly once with no retry or replay. Only a non-finite (NaN or Inf) elapsed time is a
backend error and returns a bad ``Error``.

Python returns ``(Error, ExecutionTiming)`` from ``graph.execute_timed_ext()``. The
corresponding result fields are ``quality``, ``timed_out``, and ``elapsed_ms``.

Autotune and ingestor benchmarking discard a stalled pass on timeout or a valid
unstalled sample, then rerun every candidate unstalled once. Each new comparison
attempts device-only timing again. A finite negative elapsed reading during a timed
run is re-measured without disturbing the requested sample count or the convergence
window, within a per-candidate budget that counts every negative reading in the pass.
A stalled pass allows two re-measurements; one more negative reading reruns every
candidate unstalled, so that bad stalled readings do not remove the fastest
candidates. An unstalled pass allows two in ingestor benchmarking, and one per
requested sample (at least two) in autotune, because the Windows HIP runtime reads
negative at a steady rate (ROCm/rocm-systems#12925). An unstalled candidate that
exhausts its budget fails.

See :ref:`backend-api-attribute` for the low-level profiling attributes and
backend context reuse.
