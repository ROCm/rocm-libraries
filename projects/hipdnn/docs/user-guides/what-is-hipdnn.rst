.. meta::
   :description: hipDNN (Deep Neural Network) is a graph-based library providing improved performance for deep learning workloads with AMD GPUs.
   :keywords: hipDNN, ROCm, documentation

.. _what-is:

******************
What is hipDNN?
******************

hipDNN (Deep Neural Network) is a graph-based library that improves performance for deep learning workloads on AMD GPUs.

hipDNN uses operation graphs as an intermediate representation for describing computations, allowing different backend engines to optimize and execute them efficiently.

hipDNN provides an interface that follows established deep learning conventions and a plugin-based architecture, which allows advanced users to extend hipDNN without modifying the core library.

.. note::

  hipDNN is currently in **Tech Preview**. If you encounter issues or unexpected behavior, please report them on `GitHub Issues <https://github.com/ROCm/rocm-libraries/issues/new/choose>`_.

  hipDNN is included in **ROCm 10.0 and later**. Because hipDNN is under rapid development, upgrade to the latest ROCm release for the newest operations, engines, and fixes.

hipDNN and the ROCm ecosystem
=============================

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Layer
     - Component
     - Function
   * - Framework / serving
     - AI frameworks and serving stacks
     - High-level training frameworks, ML compilers, and inference engines (such as PyTorch, JAX/XLA, vLLM, or SGLang) that target hipDNN.
   * - Interface
     - **hipDNN**
     - Portable graph-based C++ and Python API (plus cuDNN compatibility layer) for deep learning operations.
   * - Engine selection and execution
     - Engine provider & heuristic plugins
     - Matches fused graph operations with backend engines and ranks candidates for execution.
   * - Runtime
     - HIP
     - Translation layer between C++ and AMD GPU hardware.
   * - Hardware
     - AMD Instinct™ / Radeon™
     - Physical AMD GPU hardware.

Features
========

- **Graph-based API**: Express operations as computational graphs—covering convolution (fprop, dgrad, wgrad), normalization (batchnorm, layer norm, RMSNorm), scaled dot-product attention (SDPA forward and backward), matrix multiplication (matmul), MoE grouped matmul, block-scale MX quantization and dequantization, pointwise, reduction, resample, and custom operations.
- **Plugin architecture**: Engine provider plugins and heuristic plugins load at runtime without modifying the core library.
- **Fusion and execution optimization**: Multiple operations can be fused into single kernels, with support for engine configuration knobs, autotuning, heuristic engine ranking, compiled-plan serialization, and ``hipGraph`` stream capture.
- **Multiple entry points**: Provides a header-only C++ frontend (including a runtime-loaded backend mode), a Python frontend (Tech Preview), and a cuDNN compatibility layer (see :ref:`migrate-cudnn`).

Components
==========

- **Frontend**: A header-only C++ library (``hipdnn_frontend`` / ``hipdnn_frontend_dynamic``) that wraps the backend C API, plus the Python frontend bindings (Tech Preview) and optional ``cudnn_compatibility`` headers.
- **Backend**: A shared library (``libhipdnn_backend``) that provides a stable C API and acts as the plugin and heuristics manager, matching graphs to engines and orchestrating execution.
- **SDKs**: Four header-only libraries providing shared utilities and interfaces: Data SDK (shared types, tensor and memory utilities, logging, engine registry), FlatBuffers SDK (graph and plan schemas), Plugin SDK (engine and heuristic plugin C ABIs and base classes), and Test SDK (testing utilities and CPU reference implementations).
- **Plugins**: Runtime-loaded engine provider plugins and heuristic plugins.

Engine provider plugins
=======================

hipDNN ships three in-repo engine provider plugins:

- **MIOpen Provider** (``miopen-provider``): Convolution, batchnorm, and fused normalization/activation engines backed by MIOpen.
- **hipBLASLt Provider** (``hipblaslt-provider``): Matrix multiplication, epilogue fusion, and block-scale MX GEMM engines backed by hipBLASLt.
- **HIP Kernel Provider** (``hip-kernel-provider``): Descriptor-driven kernel-ingestor, assembly, and FlyDSL engines (see :ref:`hip-kernel-provider`).

See :ref:`plugin-support` for the full operation support matrix.

Component versions
==================

hipDNN components are versioned independently (following RFC 0005); the umbrella ``projects/hipdnn`` project is intentionally unversioned.

.. list-table::
   :widths: 4 2 6
   :header-rows: 1

   * - Component
     - Version
     - Notes
   * - ``hipdnn_frontend``
     - ``0.7.0``
     - Header-only C++ frontend library
   * - ``hipdnn_backend``
     - ``0.6.0``
     - Core C API shared library
   * - ``hipdnn_data_sdk``
     - ``0.2.1``
     - Shared types, logging, and engine name registry
   * - ``hipdnn_flatbuffers_sdk``
     - ``0.3.0``
     - FlatBuffers graph and plan schemas
   * - ``hipdnn_plugin_sdk``
     - ``1.2.0``
     - Plugin interfaces and helpers
   * - ``hipdnn_test_sdk``
     - ``0.5.0``
     - CPU reference implementations and test utilities
   * - Engine Plugin C ABI
     - ``1.7.0``
     - ``engine_api_version.h``
   * - Heuristic Plugin C ABI
     - ``0.1.0``
     - ``heuristic_api_version.h``
   * - ``miopen-provider``
     - ``0.2.0``
     - MIOpen engine provider plugin
   * - ``hipblaslt-provider``
     - ``0.2.0``
     - hipBLASLt engine provider plugin
   * - ``hip-kernel-provider``
     - ``0.3.0``
     - HIP Kernel engine provider plugin
   * - ``hipdnn-frontend`` (Python wheel)
     - ``0.2.0``
     - Python ``>=3.12`` bindings (Tech Preview)
