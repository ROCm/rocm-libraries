.. meta::
  :description: The MIOpen provider plugin serves as the kernel provider. It employs a modular C++ architecture, largely decoupled from the API layer.
  :keywords: hipDNN, ROCm, API, MIOpen

.. _miopen-provider:

*********************************
MIOpen provider operation support
*********************************

The MIOpen provider plugin (component version ``0.2.0``) adds MIOpen operations to hipDNN.
`MIOpen <https://rocm.docs.amd.com/projects/MIOpen/en/latest/index.html>`_ is an AMD ROCm deep-learning primitives library for GPUs.
It implements fusion to optimize memory bandwidth and GPU launch overheads, and provides multiple algorithms to optimize convolutions for different filter and input sizes.

The provider registers two engines:

- ``MIOPEN_ENGINE``: Default (non-deterministic) engine supporting all operations listed below.
- ``MIOPEN_ENGINE_DETERMINISTIC``: Guarantees bit-reproducible results across executions with the same inputs. Supports convolution (Forward, Dgrad, Wgrad, and fused Convolution Forward + (Bias) + Activation), standalone pointwise activation, standalone binary pointwise, and standalone resample forward (pooling). Batchnorm operations, standalone reduction, and 4/5-node Convolution Forward + Residual Add + Bias + ReLU are available only through ``MIOPEN_ENGINE``.

.. code:: cpp

  #include <hipdnn_data_sdk/utilities/EngineNames.hpp>

  graph.set_preferred_engine_id_ext(MIOPEN_ENGINE_DETERMINISTIC_NAME);

.. _operation-support:

Operation support
=================

These are the supported datatypes:

- ``FP16``: Half-precision floating point (16-bit)
- ``BFP16``: Brain floating point (16-bit)
- ``FP32``: Single-precision floating point (32-bit)

These are the supported layouts:

- **NCL**: Batch, Channels, Length (1D, channel-first)
- **NLC**: Batch, Length, Channels (1D, channel-last)
- **NCHW**: Batch, Channels, Height, Width (2D, channel-first)
- **NHWC**: Batch, Height, Width, Channels (2D, channel-last)
- **NCDHW**: Batch, Channels, Depth, Height, Width (3D, channel-first)
- **NDHWC**: Batch, Depth, Height, Width, Channels (3D, channel-last)

This table lists all operations supported in hipDNN:

.. list-table::
   :widths: 3 3 3 5
   :header-rows: 1

   * - Operation
     - Datatypes
     - Layouts
     - Notes
   * - Batchnorm Inference
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Spatial mode only¹
   * - Batchnorm Inference + Activation
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Fused graph³
   * - Batchnorm Inference with Variance
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Spatial mode only¹
   * - Batchnorm Inference with Variance + Activation
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Fused graph³
   * - Batchnorm Inference + DRelu + Backward
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Fused graph³
   * - Batchnorm Training
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Spatial mode only¹, optional running stats⁴
   * - Batchnorm Training + Activation
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Fused graph³ ⁴
   * - Batchnorm Backward
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Spatial mode only¹
   * - Convolution Dgrad
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Cross-correlation only², explicit ``dx`` dimensions⁶, applicability limits⁹
   * - Convolution Forward
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Cross-correlation only², applicability limits⁹
   * - Convolution Forward + (Bias) + Activation⁵
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Fused graph²³, applicability limits⁹
   * - Convolution Forward + Residual Add + Bias + ReLU⁵
     - ``FP16``, ``BFP16``, ``FP32``
     - NHWC, NDHWC
     - Fused graph²³, non-deterministic only, ``FP32`` on CDNA only
   * - Convolution Wgrad
     - ``FP16``, ``BFP16``, ``FP32``
     - NCL, NLC, NCHW, NHWC, NCDHW, NDHWC
     - Cross-correlation only², explicit ``dw`` dimensions⁶, applicability limits⁹
   * - Pointwise Activation (standalone)
     - ``FP16``, ``FP32``
     - Rank 1–4, any dimension order
     - Single-node graph
   * - Pointwise Unary Elementwise (standalone)
     - ``FP16``, ``FP32``
     - Any dense dimension order; rank 1-5
     - Single-node graph
   * - Pointwise Binary Elementwise (standalone)
     - ``FP16``, ``FP32``
     - NCHW, NCDHW
     - Single-node graph⁷
   * - Reduction (standalone)
     - ``FP16``, ``FP32``
     - Any, rank 1-5
     - Single-node graph⁸
   * - Resample Forward (pooling, standalone)
     - ``FP16``, ``BFP16``, ``FP32``
     - NCHW, NHWC, NCDHW, NDHWC
     - Single-node graph¹⁰

.. note::

  For annotations ¹ through ¹⁰, see :ref:`operations` (annotation ⁵ refers to :ref:`detailed`).

.. _detailed:

Detailed requirements
=====================

Convolution Forward + (Bias) + Activation
-----------------------------------------

Convolution forward node
~~~~~~~~~~~~~~~~~~~~~~~~

- Compute data type: ``FP32``

- Y tensor

    - Virtual
    - Data type: ``FP32`` or the input data type (the latter only if bias is used)

Bias node (optional)
~~~~~~~~~~~~~~~~~~~~

- Compute data type: input data type
- Output tensor
    - Virtual
    - Data type: ``FP32`` or the input data type
- Bias operand (the ADD operand that is not the convolution output)

    - Rank: at most the convolution output rank; a lower-rank bias is right-aligned against the output, so its missing leading dimensions are 1
    - Dims, once aligned: ``[1, K, 1, ..]``, where K is the convolution output channel count
    - Channel stride: 1 when K > 1
    - Data type: the input data type

Activation node
~~~~~~~~~~~~~~~

- Compute data type: ``FP32``
- Activation mode: RELU_FORWARD
- Supports
    - Standard ReLU: no clips set, or ``relu_lower_clip`` = 0
    - Clipped ReLU: ``relu_upper_clip`` set
    - CLAMP: ``relu_lower_clip`` set, with or without ``relu_upper_clip``
- ``relu_lower_clip_slope`` must be unset or 0 (leaky ReLU is not supported when fused)

Convolution Forward + Residual Add + Bias + ReLU
------------------------------------------------

- 4-node graph: ``ConvolutionFwd -> ADD(z) -> ADD(bias) -> RELU_FWD`` or ``ConvolutionFwd -> ADD(bias) -> ADD(z) -> RELU_FWD`` (both ADD orders, implicit unit scales ``alpha1 = alpha2 = 1.0``).
- 5-node scaled residual graph: ``ConvolutionFwd -> MUL(z, alpha2) -> ADD -> ADD(bias) -> RELU_FWD`` (either ADD order, commutative ``MUL``/``ADD`` operand slots, any valid topological node order), where ``alpha1 = 1.0`` and ``alpha2`` is a compile-time constant scalar (``FP32``, ``FP16``, ``BFP16``, or finite ``FP64`` within float range; ``alpha2`` data type may differ from the IO data type).
- Default (non-deterministic) engine only (``MIOPEN_ENGINE``); declined by ``MIOPEN_ENGINE_DETERMINISTIC``.
- Layout: 2D canonical packed ``NHWC`` and 3D canonical packed ``NDHWC`` (``x``, ``w``, ``z``, ``y``).
- Data types: ``FP16``, ``BFP16``, ``FP32`` on supported CDNA architectures (``gfx908``, ``gfx942``, ``gfx950``); ``FP16`` and ``BFP16`` on supported RDNA architectures (``FP32`` requires CDNA). All external tensor buffers share one data type; virtual intermediates use ``FP32`` or the IO data type.
- Compute types: ``FP32`` on Convolution Forward and ReLU; ``FP32`` or IO data type on both ADD nodes and the optional MUL node.
- Activation: plain ``RELU_FWD`` only (no upper clip, non-zero lower clip, or leaky slope).
- Bias operand: per-channel ``[1, K, 1, 1]`` (2D) or ``[1, K, 1, 1, 1]`` (3D), or right-aligned lower-rank ``[K, 1, ...]`` with unit channel stride when ``K > 1``.
- Size limits: positive ``int32_t``-bounded dims/strides, fewer than ``2^31`` elements per tensor, and at most 2 GiB per external tensor. Runtime pass-by-value, non-``alpha2`` pass-by-value, ragged, and override-shape graphs are declined.

.. _operations:

Operation notes
================

- ¹ **Batchnorm Operations**: Only spatial batchnorm mode is supported. Spatial mode computes statistics over the batch (N) and spatial dimensions (H, W, or D, H, W) for each channel.
- ² **Convolution Operations**: Only cross-correlation convolutions are supported. True mathematical convolution (with kernel flipping) is not yet implemented. In practice, cross-correlation is the standard operation used in modern deep learning frameworks.
- ³ **Fused Operations**: Fused graph patterns combine multiple operations.

  - **Batchnorm Inference + Activation**: Combines batchnorm inference (using ``inv_variance``) with forward activation (ReLU).
  - **Batchnorm Inference with Variance + Activation**: Combines batchnorm inference (using ``variance``) with forward activation (ReLU).
  - **Batchnorm Inference + DReLU + Backward**: Combines batchnorm inference, activation backward (DReLU), and batchnorm backward.
  - **Batchnorm Training + Activation**: Combines batchnorm training with forward activation.
  - **Convolution Forward + (Bias) + Activation**: Combines convolution forward, optional bias addition, and forward activation.
  - **Convolution Forward + Residual Add + Bias + ReLU**: Combines 2D NHWC or 3D NDHWC convolution forward, optional compile-time scalar residual scaling (``MUL(z, alpha2)``), residual tensor addition, per-channel bias addition (either ADD order), and plain ReLU activation.

- ⁴ **Batchnorm Training Running Statistics**: Batchnorm training can update running statistics. Supply the previous running mean and variance (read-only inputs), the momentum and the next running mean and variance (write-only outputs). All five must be present together; hipDNN rejects a partial set of running statistics, or running statistics without the momentum, when the graph is built. A momentum given without the running statistics is ignored, as in cuDNN. Training that updates running statistics also requires the saved mean and inverse variance as non-virtual outputs, and so does Batchnorm Training + Activation. Training without running statistics or a fused activation can leave both saved statistics virtual, and then they are not computed, or make both non-virtual outputs; the plugin declines a graph that outputs only one of them.
- ⁵ **Detailed Requirements**: See :ref:`detailed` for node, tensor, bias, and fusion requirements for ``Convolution Forward + (Bias) + Activation`` and ``Convolution Forward + Residual Add + Bias + ReLU``.
- ⁶ **Convolution Backward Output Dimensions**: Convolution Dgrad requires explicit ``dx`` dimensions matching the original forward input tensor. Convolution Wgrad requires explicit ``dw`` dimensions matching the original forward weights tensor. These dimensions aren't inferred from ``dy`` and the other convolution tensors because floor division in the forward spatial formula can make multiple input or kernel shapes map to the same output-gradient shape. Output strides may still be inferred once explicit dimensions are present.

- **Activation Functions (fused)**: Supports ReLU, Clipped ReLU (with configurable upper clip), and CLAMP (with a configurable lower clip and an optional upper clip; a batchnorm fusion needs the upper clip, see ReLU Parameters). Leaky ReLU (non-zero ``relu_lower_clip_slope``), Sigmoid and Tanh are not supported when fused onto a producer op; use a standalone activation node for those.
- **Standalone Activation**: A single-node pointwise graph supports ReLU, Clipped ReLU (configurable upper clip), CLAMP (configurable lower clip and optional upper clip), Leaky ReLU (configurable negative slope), Sigmoid and Tanh. Tensors have rank 1–4; ``x`` and ``y`` have identical dims and are both packed with the same layout in any dimension order (strides of unit dimensions are ignored). Padded, sliced, broadcast, or otherwise non-packed tensors are declined because of `MIOpen issue 16024 <https://github.com/ROCm/rocm-libraries/issues/16024>`_.
  Standalone ELU and Softplus forward are not supported: MIOpen produces incorrect results for negative inputs.
- **Standalone Unary Elementwise**: A single-node pointwise graph supports ABS and IDENTITY. ``x`` and ``y`` are both FP16 or both FP32 with FP32 compute, have rank 1-5 and identical dims, share one dense dimension order with positive strides, and hold at most ``INT32_MAX`` elements.
- **ReLU Parameters**: An unset ``relu_lower_clip`` is treated as 0, an unset ``relu_upper_clip`` as no upper bound, and an unset ``relu_lower_clip_slope`` or a slope of exactly 0 as no leaky slope, so equivalent encodings select the same MIOpen activation. A non-zero ``relu_lower_clip`` without an upper clip runs as CLAMP with the float maximum as its upper bound, as the hipDNN reference does, in a standalone activation and in a convolution + (bias) + activation fusion. A batchnorm fusion (training, inference and backward) declines it because of `MIOpen issue 16803 <https://github.com/ROCm/rocm-libraries/issues/16803>`_: MIOpen reuses a cached fused batchnorm kernel without comparing the activation clips, so a later graph can run with an earlier graph's clips. Leaky ReLU with a non-zero ``relu_lower_clip`` is not supported.
- ⁷ **Standalone Binary Elementwise**: A single-node pointwise graph supports ADD, SUB, MUL, MAX and MIN across ranks 3-5, with packed channels-first strides and ``FP16``/``FP32`` datatypes only. ``in_0`` must be the full-shape operand; only ``in_1`` may broadcast per-axis at matching rank, and all three tensors must share one datatype. In-place execution (``out_0`` aliasing an input) isn't supported.
- ⁸ **Standalone Reduction**: A single-node reduction graph supports ADD, MUL, MIN, MAX, AMAX, AVG, NORM1 and NORM2 with an ``FP32`` compute type. Input and output share one datatype and one rank (1-5), and each output dimension is either 1 (reduced) or equal to the input dimension, with at least one dimension reduced. MUL_NO_ZEROS, ``BFP16``, deterministic reduction (``is_deterministic``) and in-place execution aren't supported; reduction is only available through the default (non-deterministic) engine.
- ⁹ **Convolution Applicability**: The plugin declines the convolution graphs below. A declined graph falls to another engine, or no engine is found for it. These are limits of the plugin's MIOpen-backed convolution engines, not errors in the graph: for graphs of these kinds MIOpen can return wrong output or fault. The rules are conservative and also decline some graphs MIOpen computes correctly. The data type, layout and packing rules apply to the plain Convolution Forward, Dgrad and Wgrad rows; the size rule applies to the plain and fused Convolution Forward rows and the plain Dgrad row; the fused row is subject to the size rule and the last rule only.

  - **Data type** (plain Convolution Forward, Dgrad and Wgrad): the three tensors (``x``, ``w``, ``y``; ``dy``, ``w``, ``dx``; ``x``, ``dy``, ``dw``) must share one data type, ``FP32``, ``FP16`` or ``BFP16``.
  - **Layout** (plain Convolution Forward, Dgrad and Wgrad): the three tensors must share one layout: all channels-first (NCL, NCHW, NCDHW) or all channels-last (NLC, NHWC, NDHWC). A packed tensor is judged by its exact canonical strides, including those of extent-1 dimensions; a non-packed tensor is judged by its stride order. Forward also accepts three packed tensors whose strides, read in one layout's order, never increase, extent-1 dimensions included: for example a 1x1 convolution on an ``[N, C, 1, 1]`` channels-first input with a channels-last output, or a batch-1 input sliced from a wider channel dimension.
  - **Packing, plain Convolution Forward**: a non-packed tensor (its elements do not fill one dense block without gaps or overlaps) is declined in a grouped convolution and in a 3D channels-last convolution. Any tensor, packed or not, is declined when its strides may let two elements share an address (a zero, negative or overlapping stride; the check is conservative). Other non-packed tensors, such as padded rows or a channel slice, are accepted.
  - **Packing, plain Convolution Dgrad and Wgrad**: a channels-last non-packed tensor is declined. As for Forward, any tensor, packed or not, is declined when its strides may let two elements share an address. Other channels-first non-packed tensors, such as padded rows or a channel slice, are accepted.
  - **Size, Convolution Forward (plain and fused) and plain Convolution Dgrad**: ``x`` and ``y`` (forward) and ``dy`` and ``dx`` (backward data) must each have at most 2^31 - 1 elements. On ``gfx125*`` and ``gfx120*``, plain Convolution Forward also declines small-grid graphs whose MIOpen naive-kernel spatial tiling would exceed the hardware ``gridDim.y`` limit (``65535`` tiles on ``gfx125*``, ``65536`` on ``gfx120*``, when the naive grid size is below 32).
  - **Fused Convolution Forward + (Bias) + Activation**: the data type, layout and packing rules above are not applied to its ``x``, ``w`` and ``y``, while the 2^31 - 1 element size limit applies to ``x`` and ``y``. The graph is declined when the bias operand does not meet the requirements under :ref:`detailed` (dims, channel stride and data type), or when the final activation output does not have the data type of ``x`` and the dims of the convolution output, packed in the same layout as ``x``. An ADD with any other operand, for example a residual of the output's shape, is not treated as a bias and the graph is declined.

- ¹⁰ **Standalone Resample Forward**: A single-node graph supports ``MAXPOOL``, ``AVGPOOL_EXCLUDE_PADDING`` and ``AVGPOOL_INCLUDE_PADDING`` across ranks 4-5, with packed X and Y sharing one datatype and layout, and an ``FP32`` compute type. Padding must be symmetric and smaller than the window, and each spatial input size plus its padding may not exceed INT_MAX (a known MIOpen limitation); unless the padding is all zero, ``MAXPOOL`` needs ``NEG_INF_PAD`` and the average modes need ``ZERO_PAD``. An ``AVGPOOL_INCLUDE_PADDING`` window may hold at most UINT32_MAX positions (a known MIOpen limitation). Y must have the floor-mode output size, and its spatial sizes may not exceed INT_MAX - 127 (a known MIOpen limitation). The index output (``generate_index``) is supported for ``MAXPOOL`` in NCHW/NCDHW only, as ``INT8`` or ``INT32``; with ``INT8`` the input spatial size may not exceed 128, and on ``BFLOAT16`` tensors the padding must be zero (a known MIOpen limitation). The index tensor needs ``generate_index``, Y's dimensions and packed NCHW/NCDHW strides, and must not alias X or Y. On channels-last tensors, graphs whose window, stride, datatype and rank need a per-thread tile above the scratch limit of MIOpen's tiled kernels (about 128 KiB) aren't supported; on channels-first tensors, graphs whose window and stride overflow the tile-size estimate of those kernels aren't supported (a known MIOpen limitation). Pass-by-value and ragged tensors, in-place execution and override-shape graphs aren't supported.
- **Sparse Support**: All operations only work with dense tensors.

Knobs
=====

The MIOpen provider plugin supports :ref:`knobs` that control kernel selection, performance tuning, and memory usage. These knobs allow you to optimize MIOpen's behavior for your specific workload and hardware configuration.

The MIOpen provider plugin supports two types of knobs:

- **Global Knobs**: Standard knobs available for all engines (namespace: ``global.*``)
- **Custom Knobs**: The MIOpen provider currently exposes only global knobs; custom engine knobs are supported by the knob API and used by providers such as the :ref:`hip-kernel-provider`.

This table lists all configuration knobs supported by the MIOpen Provider plugin:

.. |br| raw:: html

    <br />

.. list-table::
   :widths: 3 3 3 3 3 5
   :header-rows: 1

   * - Knob
     - Type
     - Scope
     - Default
     - Valid Range
     - Description
   * - ``global.benchmarking``
     - Integer (int64)
     - All operations
     - 0 (disabled)
     - 0-1
     - Enable benchmarking mode for kernel selection
   * - ``global.workspace`` |br| ``_size_limit``
     - Integer (int64)
     - Convolution operations only
     - Maximum
     - Dynamic (solver-dependent)
     - Maximum workspace memory in bytes

.. note::

  The ``global.workspace_size_limit`` knob is only available for convolution operations (Forward, Backward Data, Backward Weights). It's not supported for batchnorm or other operations.

Knob benchmarking
-----------------

The MIOpen Provider plugin uses the ``global.benchmarking`` knob to control whether MIOpen performs kernel benchmarking to find the optimal solver for a given operation. It's an int64 integer-type knob and has these values:

- ``0`` (Benchmarking disabled (default)): MIOpen uses its default find mode (``DYNAMIC_HYBRID`` for convolutions) to select a kernel. First execution is faster, though it may not select the optimal solver for every shape.
- ``1`` (Benchmarking enabled): MIOpen benchmarks multiple solver candidates (using Normal find mode with exhaustive search for convolutions). Subsequent executions reuse the cached solver, which can improve kernel execution time at the cost of a one-time benchmarking step on first execution.

The ``HIPDNN_FORCE_BENCHMARKING`` environment variable overrides this knob for the whole process. See :ref:`engine-selection-variables`.

MIOpen environment variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Standard MIOpen find-mode environment variables also apply to the MIOpen provider:

- ``MIOPEN_FIND_MODE``: Sets the convolution find mode when ``global.benchmarking`` is disabled (default ``DYNAMIC_HYBRID``). Enabling ``global.benchmarking`` overrides it with ``NORMAL``.
- ``MIOPEN_FIND_ENFORCE``: Enforcing values (``DB_UPDATE``, ``SEARCH``, ``SEARCH_DB_UPDATE``, ``DB_CLEAN``, or ``2``–``5``) apply for every operation regardless of ``global.benchmarking``.
- ``MIOPEN_FIND_MODE_FUSION``: Sets the find mode for fused convolution plans (default ``FAST``), which ``global.benchmarking`` does not change.

The MIOpen provider does not report ``SUPPORTS_GRAPH_CAPTURE``. Benchmarking inside HIP stream capture fails. For a conditional workaround for convolutions, see :ref:`capture-miopen`.

Caching
~~~~~~~

Benchmark results are cached in MIOpen's performance database. The default location is ``~/.config/miopen/`` on Linux.
The cache persists across application runs. It's specific to the GPU model, operation parameters, tensor dimensions, and data types.

Code sample
~~~~~~~~~~~

.. code:: cpp

  // Enable benchmarking
  std::vector<KnobSetting> settings;
  settings.emplace_back("global.benchmarking", 1);
  graph.create_execution_plan_ext(engineId, settings);

Workspace size limit
--------------------

The MIOpen provider plugin uses the ``global.workspace_size_limit`` knob (Integer (int64)) to limit the maximum workspace memory that MIOpen solvers can use for convolution operations (Forward, Backward Data, and Backward Weights).

The valid range for the knob is dynamic, that is, determined at runtime based on the available MIOpen solvers with this workflow:

1. MIOpen queries all available solvers for the specific operation and tensor configuration.
2. Each solver reports its workspace memory requirement.
3. The minimum workspace is the smallest requirement across all solvers.
4. The maximum workspace is the largest requirement across all solvers.
5. Default is set to the maximum for optimal performance.

The range is operation-specific and depends on the:

- Convolution type
- Tensor dimensions and data types
- Available MIOpen solvers for the configuration
- GPU memory constraints

Here's an example range for a specific convolution forward operation:

- **Minimum**: 512 KB (lightweight kernel with minimal workspace)
- **Maximum**: 128 MB (high-performance kernel with large workspace)
- **Default**: 128 MB (use maximum for best performance)

Setting ``global.workspace_size_limit`` to a value lower than the maximum range:

- Constrains solver selection to only those requiring less than the specified workspace.
- Can reduce performance if optimal solvers require more workspace.
- Is useful for memory-constrained systems where total GPU memory is limited.

Setting ``global.workspace_size_limit`` to the maximum range (or not setting it):

- Allows all solvers to be considered.
- Provides the best performance.
- Uses more GPU memory.

.. important::

  The ``global.workspace_size_limit`` knob is dynamically provided *only* when applicable. It won't appear in the knobs list for non-convolution operations (for example, batchnorm, pointwise).

.. warning::

  Setting a workspace limit below the minimum required by all solvers will result in an error when creating the execution plan.

Code sample
~~~~~~~~~~~

.. code:: cpp

  // Query knobs to find valid range
  std::vector<Knob> knobs;
  graph.get_knobs_for_engine(engineId, knobs);

  for (const auto& knob : knobs) {
      if (knob.knobId() == "global.workspace_size_limit") {
          // Check constraints to see valid range
          const auto* constraint = knob.constraint();
          std::cout << "Workspace range: " << constraint->toString() << "\n";
      }
  }

  // Limit workspace to 32 MB
  std::vector<KnobSetting> settings;
  settings.emplace_back("global.workspace_size_limit", 32LL * 1024 * 1024);
  graph.create_execution_plan_ext(engineId, settings);
