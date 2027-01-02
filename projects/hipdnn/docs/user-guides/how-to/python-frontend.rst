.. meta::
  :description: Learn how to build, install, and use the hipDNN Python frontend bindings (hipdnn-frontend).
  :keywords: hipDNN, ROCm, Python, nanobind, pygraph, DLPack, autotune

.. _python-frontend:

**********************************
Use the hipDNN Python frontend API
**********************************

The ``hipdnn-frontend`` Python package (version ``0.2.0``) provides nanobind-based Python bindings for the hipDNN C++ frontend API. It exposes both hipDNN's native ``Graph`` API and a cuDNN-compatible ``pygraph`` surface, with zero-copy DLPack tensor interoperability.

.. note::

  The hipDNN Python frontend is a **Tech Preview**. API coverage is expanding alongside the C++ frontend; see `Current scope and limitations`_ below for details. Report issues or unexpected behavior at `ROCm/rocm-libraries issues <https://github.com/ROCm/rocm-libraries/issues/new/choose>`_.

Requirements
============

- Python ``>=3.12`` (including development headers when building from source)
- CMake ``>=3.26`` and Ninja (or another CMake generator)
- A C++17 compiler (such as ``clang++``)
- ROCm/HIP runtime and hipDNN backend/frontend libraries
- ``nanobind`` and ``tsl-robin-map`` CMake packages (or network access at configure time so CMake can fetch pinned archives)
- Python ``build`` package when creating a wheel; ``numpy`` and ``pytest`` when running source-tree samples or tests

Build and package the wheel
===========================

The recommended way to build the bindings is through the ``rocm-libraries`` superbuild, which links the in-tree ``hipdnn_frontend`` and ``hipdnn_backend`` targets directly. From the repository root:

.. code:: bash

  cmake --preset hipdnn-python -GNinja -DROCM_PATH=/opt/rocm
  cmake --build build --target hipdnn_frontend_bindings

To build standalone against an already-installed hipDNN prefix instead:

.. code:: bash

  cmake -S projects/hipdnn/python/frontend_bindings -B build/hipdnn-python -GNinja \
      -DCMAKE_PREFIX_PATH=/path/to/hipdnn/install
  cmake --build build/hipdnn-python

Stage and pack the ``hipdnn-frontend`` wheel with ``pack_frontend_wheel.py``:

.. code:: bash

  python projects/hipdnn/python/frontend_wheel_package/pack_frontend_wheel.py \
      --build-dir build \
      --wheel-dir build/wheel_package

Install the resulting ``.whl`` file with ``pip install``, or import directly from the staged tree during development:

.. code:: bash

  PYTHONPATH=build/wheel_package python -c "import hipdnn_frontend as hipdnn; print(hipdnn)"

Runtime library discovery
-------------------------

The wheel contains ``hipdnn_frontend/__init__.py`` and the native extension module; it does not bundle ``libhipdnn_backend.so`` (Linux) or ``hipdnn_backend.dll`` (Windows). Ensure the hipDNN runtime and ROCm libraries are discoverable at runtime:

- **Linux**: Add the directory containing ``libhipdnn_backend.so`` to ``LD_LIBRARY_PATH`` (or install hipDNN into the active ROCm prefix).
- **Windows**: Set ``ROCM_PATH`` to the hipDNN/ROCm install prefix so ``hipdnn_frontend/__init__.py`` registers its ``bin/`` directory.

Build and execute graphs in Python
==================================

``hipdnn_frontend`` provides two graph interfaces:

- ``hipdnn.Graph``: Mirrors the C++ ``hipdnn_frontend::graph::Graph`` API. Operation methods accept ``*Attributes`` objects and lifecycle methods return an ``Error``.
- ``hipdnn.pygraph``: A ``Graph`` subclass with cuDNN-style lifecycle semantics — accepts keyword arguments on operations, creates a handle on demand if none is passed, and raises Python exceptions (``ValueError``, ``hipdnn.GraphNotSupportedError``, or ``RuntimeError``) on failure.

cuDNN-style ``pygraph`` example
-------------------------------

The following example (from `samples/cudnn_style_conv_bias_relu.py <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/python/frontend_wheel_package/samples/cudnn_style_conv_bias_relu.py>`_) builds and runs a fused convolution + bias + ReLU graph:

.. code:: python

  import numpy as np
  import hipdnn_frontend as hipdnn

  FLOAT = hipdnn.data_type.FLOAT
  graph = hipdnn.pygraph(
      io_data_type=FLOAT,
      intermediate_data_type=FLOAT,
      compute_data_type=FLOAT,
  )

  X = graph.tensor(name="X", dim=[2, 8, 16, 16], stride=[2048, 256, 16, 1], data_type=FLOAT)
  W = graph.tensor(name="W", dim=[16, 8, 3, 3], stride=[72, 9, 3, 1], data_type=FLOAT)
  B = graph.tensor(name="B", dim=[1, 16, 1, 1], stride=[16, 1, 1, 1], data_type=FLOAT)

  conv = graph.conv_fprop(image=X, weight=W, padding=[1, 1], stride=[1, 1], dilation=[1, 1])
  Y = graph.relu(input=graph.bias(input=conv, bias=B))
  Y.set_output(True).set_data_type(FLOAT)

  graph.build([hipdnn.heur_mode.FALLBACK])

  # Allocate device buffers (or pass PyTorch / DLPack tensors directly)
  x_buf = hipdnn.DeviceBuffer(2 * 8 * 16 * 16 * 4)
  w_buf = hipdnn.DeviceBuffer(16 * 8 * 3 * 3 * 4)
  b_buf = hipdnn.DeviceBuffer(16 * 4)
  y_buf = hipdnn.DeviceBuffer(2 * 16 * 16 * 16 * 4)
  workspace = hipdnn.DeviceBuffer(max(graph.get_workspace_size(), 1))

  graph.execute({X: x_buf, W: w_buf, B: b_buf, Y: y_buf}, workspace)

DLPack tensor interop and pass-by-value tensors
-----------------------------------------------

``execute()``, ``execute_timed_ext()``, ``execute_plan_at_index()``, ``autotune()``, and ``autotune_exhaustive_sweep()`` accept a ``variant_pack`` dictionary keyed by tensor object or tensor UID. Each value (and ``workspace``) can be:

1. An ``int`` raw device pointer.
2. A ``hipdnn.DeviceBuffer``.
3. An object exposing ``data_ptr()`` (such as a PyTorch tensor).
4. Any zero-copy ``__dlpack__(copy=False)`` producer in host (``cpu``), ROCm (``rocm``), or pinned host (``rocm_host``) memory.

No data is copied; keep every buffer object alive until GPU work completes.

Use ``Graph.tensor_like(obj, name="")`` to create a hipDNN tensor descriptor from a DLPack producer. A host (``cpu``) producer automatically creates a runtime pass-by-value tensor (requires an engine plugin implementing Plugin API ``>=1.2.0``). For a compile-time constant (works with Plugin API ``1.0.0``), call ``set_value()``:

.. code:: python

  import numpy as np
  import torch
  import hipdnn_frontend as hipdnn

  x = torch.randn(8, 16, device="cuda")
  scale = np.full((1, 1), 0.5, dtype=np.float32)

  x_t = graph.tensor_like(x, "x")
  # Host DLPack producer -> runtime pass-by-value tensor
  scale_t = graph.tensor_like(scale, "scale")

  # Compile-time constants (baked into the graph; omit from variant_pack)
  const_scale_t = graph.tensor_like(scale, "const_scale").set_value(0.5)
  eps_t = hipdnn.Tensor().set_value(1e-5, hipdnn.DataType.DOUBLE)

Autotuning in Python
--------------------

``Graph.autotune()`` works on both ``Graph`` and ``pygraph`` (pass an explicit ``handle``). The following excerpt is from `samples/autotune.py <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/python/frontend_wheel_package/samples/autotune.py>`_:

.. code:: python

  handle = hipdnn.create_handle()
  # ... build graph, call graph.validate() and graph.build_operation_graph(handle) ...

  graph.add_all_engines()
  workspace_size = max(graph.get_estimated_max_workspace_size(), 1 << 20)
  workspace = hipdnn.DeviceBuffer(workspace_size)

  config = hipdnn.AutotuneConfig()
  config.mode = hipdnn.TuneMode.STANDARD
  config.strategy = hipdnn.AutotuneStrategy.RUN_UNTIL_STABLE
  config.warmup_iterations = 2
  config.max_iterations = 20

  results = graph.autotune(
      handle,
      {x: x_buf, weight: w_buf, y: y_buf},
      workspace,
      workspace_size=workspace_size,
      config=config,
  )

  for r in sorted(results, key=lambda r: (r.rank < 0, r.rank)):
      if r.succeeded:
          print(f"#{r.rank} {r.engine_name}: min={r.min_time_ms:.4f} ms")

  # The winning plan is active on the graph
  graph.execute(handle, {x: x_buf, weight: w_buf, y: y_buf}, workspace)

Current scope and limitations
=============================

The current Python bindings have the following known scope boundaries (see `projects/hipdnn/python/README.md <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/python/README.md>`_ for the full list):

- **SDPA build gate**: ``sdpa`` and ``sdpa_backward`` bindings require hipDNN to be built with ``-DHIPDNN_ENABLE_SDPA=ON``.
- **Unbound C++ ops**: ``moe_grouped_matmul_bwd`` is present on the C++ ``Graph`` but is not yet bound in Python.
- **Unprovided cuDNN operations and helpers**: Operations hipDNN does not implement (such as ``instancenorm``, ``adalayernorm``, ``rope``, ``slice``, ``concatenate``, ``reshape``, ``transpose``, ``genstats``, FP8/MXFP8 SDPA variants, and CUDA-graph methods) are absent, as are cuDNN-only utilities (``backend_version*``, ``get_last_error_string``, ``create_kernel_cache``, ``create_device_properties``, ``cudnn.graph`` context manager, and ``cudnn.jit`` / ``cudnn.graph_cache`` decorators).
- **Pointwise modes**: ``mod``, ``pow``, and ``cos`` are not exposed as named cuDNN-style pointwise methods.
- **Sub-byte DLPack**: Packed exports with ``lanes > 1`` (for example, ``torch.float4_e2m1fn_x2``) raise ``ValueError``.

See also
========

- :ref:`build-execute`
- :ref:`autotune-and-heuristics`
- :ref:`inject-hipdnn-pytorch`
