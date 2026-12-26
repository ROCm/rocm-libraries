.. meta::
  :description: Learn about hipBLASLt provider operation support in hipDNN.
  :keywords: hipDNN, ROCm, API,  hipBLASLt

.. _hipblaslt:

************************************
hipBLASLt provider operation support
************************************

The hipBLASLt provider plugin (component version ``0.2.0``) integrates with the ROCm `hipBLASLt library <https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/index.html>`_ to provide optimized GEMM operations through the ``HIPBLASLT_ENGINE`` engine.

``HIPBLASLT_ENGINE`` reports the ``SUPPORTS_GRAPH_CAPTURE`` behavior note; see :ref:`capture-hipgraph`.

Layout convention
=================

hipBLASLt is **column-major**, whereas hipDNN outputs are **row-major**. To compute ``C = A × B`` in row-major order, every plan computes ``C^T = B^T × A^T`` by passing ``B`` as the first operand and ``A`` as the second, with ``transA = getTrans(B)`` and ``transB = getTrans(A)``.

- **Matrix order rule**: Looking at the last two dimensions of a tensor, a matrix is row-major when ``dims[-1] == 1`` or ``stride[-1] == 1``; otherwise it is column-major when ``dims[-2] == 1`` or ``stride[-2] == 1``; otherwise it is declined. Size-1 dimensions accept any stride.
- **Leading dimensions**: The leading dimension (row stride for row-major, column stride for column-major) must be non-negative for ``A`` and ``B`` (``0`` is allowed for broadcast operands).
- **Output layout**: The final written output (activation output, else bias output, else matmul output) must be row-major and non-overlapping: its row stride must be at least its column count (single-row outputs accept any row stride), and for batched outputs its batch stride must be at least ``(rows - 1) × row_stride + cols``. Column-major outputs are declined.

Operation support
=================

Standalone and fused Matmul (GEMM)
----------------------------------

The hipBLASLt provider plugin supports standalone and fused Matmul (general matrix multiplication) operations with these features and constraints:

- **Input and output data types**: ``FP32``, ``FP16``, and ``BFP16``. ``A`` and ``B`` must share the same data type. With a fused activation, the activation output must be ``FP32``, ``FP16``, or ``BFP16``.
- **Compute data type**: ``FP32``.
- **Transposed inputs**: Supported via strides (both row-major and column-major inputs are accepted).
- **Batched matmuls**: Equal batch sizes are supported, as well as broadcasting when one input has ``batch = 1``. Batch axes with extent greater than 1 must nest contiguously so hipBLASLt can address them with a single flattened batch stride; size-1 batch axes are ignored. In fused graphs, the final output must match the matmul output batch dimensions (it may have its own padded batch stride).
- **Pass-by-value tensors**: ``A``, ``B``, the bias input, and the output must all be device buffers (pass-by-value tensors are declined).
- **Tensor roles**: Every fused intermediate (the matmul output when bias or activation follows, and the bias output when activation follows) must be ``virtual``; all external inputs and the final output must be non-virtual.
- **Fused intermediate data types**: Fused intermediates must have data type ``FP32``. hipBLASLt executes epilogues on the ``FP32`` accumulator and rounds once to the final output type, so narrower intermediate types are declined. Half-precision inputs and outputs with ``FP32`` intermediates are accepted.
- **Bias**: Must have packed strides (size-1 dimension strides are ignored) and data type ``FP32`` or the final output type.
- **Fused epilogues**: Supports fused bias, forward activation (ReLU, clamp, GELU with tanh approximation, and Swish with unit beta), and fused bias + forward activation.
- **ReLU parameters (``RELU_FWD``)**: An unset ``relu_lower_clip`` is treated as ``0``, an unset ``relu_upper_clip`` as no upper bound, and an unset ``relu_lower_clip_slope`` or a slope of ``0`` as no leaky slope.

  - Standard ReLU: no upper clip and a lower clip of ``0`` (or unset).
  - Clamp: ``relu_upper_clip`` set; the lower bound is ``relu_lower_clip``, or ``0`` if unset (so ReLU6 requires only ``relu_upper_clip``).
  - Not supported: non-zero ``relu_lower_clip_slope`` (leaky ReLU), or a non-zero ``relu_lower_clip`` without an upper clip.

MX block-scaled Matmul (``BlockScaleDequantize`` + ``Matmul``)
--------------------------------------------------------------

The hipBLASLt provider plugin supports OCP MX (microscaling) block-scaled GEMM expressed as two ``BlockScaleDequantize`` nodes feeding one ``Matmul`` node:

.. code:: text

  BlockScaleDequantize(x_a: MX type, scale_a: UE8M0) -> a (virtual)
  BlockScaleDequantize(x_b: MX type, scale_b: UE8M0) -> b (virtual)
  Matmul(a, b) -> d

Build-time feature flag
~~~~~~~~~~~~~~~~~~~~~~~

MX GEMM support is **ON by default in ROCm releases**. When building directly from source (standalone or superbuild), CMake defaults ``HIPBLASLTPROVIDER_ENABLE_MX_GEMM`` to ``OFF``:

- **ROCm releases (TheRock)**: ``ON`` by default (opt out with ``-DTHEROCK_FLAG_HIPBLASLTPROVIDER_ENABLE_MX_GEMM=OFF``).
- **Direct source builds (standalone / superbuild)**: ``OFF`` by default (enable with ``-DHIPBLASLTPROVIDER_ENABLE_MX_GEMM=ON``).

When disabled, MX GEMM graphs are reported as unsupported. When enabled, the plugin requires and links ``hiprtc`` to compile its MX scale relayout kernel at runtime for the active GPU; if compilation fails, plan creation fails rather than falling back to rocRoller. With ``HIPBLASLT_USE_ROCROLLER=1``, hipBLASLt serves ``gfx950`` FP4 and E4M3 pre-swizzled requests on Tensile.

Supported types and hardware layouts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **A and B data types**: ``FP8_E4M3``, ``FP8_E5M2``, ``FP6_E2M3``, ``FP6_E3M2``, or ``FP4_E2M1`` (mixed pairs allowed).
- **Scale tensors**: ``FP8_E8M0`` (UE8M0), natural (unswizzled) values, one scale per 32-element block along K: ``[M, K/32]`` for ``scale_a`` and ``[K/32, N]`` for ``scale_b``.
- **Output data types**: ``FP32``, ``FP16``, or ``BFP16`` (compute type ``FP32``).
- **FP8 A with FP6 B**: Supported only when ``A`` is row-major (K-contiguous); column-major ``A`` is declined due to a hipBLASLt issue (``#10811``).

Each MX operand must be a packed matrix (no padded leading dimensions):

.. list-table::
   :widths: 4 4 2 2
   :header-rows: 1

   * - A ``[M, K]``
     - B ``[K, N]``
     - ``gfx950``
     - ``gfx1250``
   * - Row-major (K-contiguous)
     - Column-major (K-contiguous)
     - Yes
     - Yes
   * - Column-major (M-contiguous)
     - Row-major (N-contiguous)
     - Yes
     - No
   * - Row-major
     - Row-major
     - Yes
     - No
   * - Column-major
     - Column-major
     - Yes
     - No

On ``gfx1250``, only the type pairs for which the installed hipBLASLt provides ``gfx1250`` MX kernels are supported (graphs with ``FP6`` inputs are declined).

Graph constraints
~~~~~~~~~~~~~~~~~

- **Tensor roles**: MX inputs, UE8M0 scales, and output ``d`` must be non-virtual; dequantize outputs ``a`` and ``b`` must be ``virtual``.
- **Scale and output layouts**: Each scale tensor may be packed row-major or column-major in either order (reordered on device in workspace if needed); output ``d`` must be packed row-major.
- **Dequantize attributes**: Innermost ``block_size == 32`` for both scales; ``is_negative_scale`` is declined.
- **Shape and batch**: ``M % 16 == 0``, ``N % 16 == 0``, ``K % 128 == 0``; ``batch == 1`` only.
- **Epilogue**: None (fused bias and activation are not supported on the MX GEMM path).
