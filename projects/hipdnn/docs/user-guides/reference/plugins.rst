.. meta::
  :description: Learn about the operations supported in hipDNN.
  :keywords: hipDNN, ROCm, operations

.. _plugin-support:

************************
hipDNN operation support
************************

hipDNN operations are implemented through plugins. Each plugin provides its own set of supported operations. For detailed information about what operations are available, refer to the plugin-specific documentation.

Plugins
=======

- :ref:`miopen-provider` (v0.2.0): Integrates AMD's `MIOpen library <https://rocm.docs.amd.com/projects/MIOpen/en/latest/index.html>`_ for GPU-accelerated deep learning operations.

  - Convolution operations (Forward, Dgrad, Wgrad) and fused convolution graphs (Bias + Activation; Residual Add + Bias + ReLU)
  - Batchnorm operations (Training, Backward, Inference, Inference with Variance) and fused Batchnorm graphs
  - Standalone pointwise activation, unary elementwise, and binary elementwise operations
  - Standalone reduction and standalone resample forward (pooling)

- :ref:`hipblaslt` (v0.2.0): Integrates AMD's `hipBLASLt library <https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/index.html>`_ for optimized GEMM operations.

  - Matmul (GEMM), with optional fused bias and activation
  - OCP MX block-scaled Matmul (``BlockScaleDequantize`` + ``Matmul``)

- :ref:`hip-kernel-provider` (v0.3.0): In-repo provider built alongside hipDNN via the repository superbuild or standalone, providing runtime-compiled HIPRTC kernels, assembly SDPA kernels, and descriptor-backed AOT kernel packs.

  - HIP MLOps engines (Batchnorm, Layernorm, RMSNorm, Resample forward/backward), ``StandalonePointwise`` (25 modes), and composed ``PRelu``
  - Scaled dot-product attention forward and backward (``ASM_SDPA_ENGINE``, FlyDSL prebuilt AOT, pure-HIP ``gfx1250``, and optional ``HIP_FLASH2_ENGINE``)
  - FlyDSL RMSNorm forward and backward

Operation support overview
==========================

.. list-table::
   :widths: 3 3 3 3
   :header-rows: 1

   * - Operation
     - :ref:`miopen-provider`
     - :ref:`hipblaslt`
     - :ref:`hip-kernel-provider`
   * - Convolution (Fwd / Dgrad / Wgrad)
     - Fwd, Dgrad, Wgrad; fused Bias+Act and Residual+Bias+ReLU (CDNA/RDNA)
     - —
     - —
   * - Batch normalization
     - Inference, Training, Backward, and fused Activation/DRelu (CDNA/RDNA)
     - —
     - Inference, Training, Backward, and fused ReLU/IDENTITY (CDNA/RDNA)
   * - Layer normalization
     - —
     - —
     - Forward and Backward, rank 4–5 (CDNA/RDNA)
   * - RMS normalization
     - —
     - —
     - HIP MLOps (rank 4–5, fused ReLU/IDENTITY) and FlyDSL AOT (rank >= 2, ``gfx90a``/``gfx942``/``gfx950``/``gfx11``/``gfx12``)
   * - Matmul (GEMM)
     - —
     - Standalone and fused Bias / Activation (CDNA/RDNA)
     - —
   * - MX block-scaled Matmul
     - —
     - ``BlockScaleDequantize`` + ``Matmul`` (``gfx950``, ``gfx1250``; gated by ``HIPBLASLTPROVIDER_ENABLE_MX_GEMM``)
     - —
   * - Scaled dot-product attention (SDPA)
     - —
     - —
     - Forward and Backward via ``ASM_SDPA_ENGINE`` (``gfx942``/``gfx950``), FlyDSL AOT (CDNA/RDNA/``gfx1250``), pure-HIP ``gfx1250``, optional ``HIP_FLASH2_ENGINE`` (``gfx942``)
   * - Pointwise & PReLU
     - Standalone activation, unary (``ABS``, ``IDENTITY``), binary (``ADD``, ``SUB``, ``MUL``, ``MAX``, ``MIN``)
     - —
     - ``StandalonePointwise`` (25 unary/binary/select modes) and composed ``PRelu`` (CDNA/RDNA)
   * - Resample (pooling)
     - Forward (``MAXPOOL``, ``AVGPOOL``; ranks 4–5)
     - —
     - Forward and Backward (HIP MLOps; CDNA/RDNA)
   * - Reduction
     - Standalone (``ADD``, ``MUL``, ``MIN``, ``MAX``, ``AMAX``, ``AVG``, ``NORM1``, ``NORM2``; ranks 1–5)
     - —
     - —

.. _dimension-layouts:

Tensor dimensions and layouts
=============================

Tensor dimension ordering in hipDNN is *operation-specific*, following the same conventions as
PyTorch and cuDNN. The *memory layout* (channel-first vs channel-last) is always controlled by
strides and stride order, not by the order of the tensor dimension vector that always holds values as [N,C,H,W] or [N,C,D,H,W].

For example, memory arranged as NCHW corresponds to stride order {3,2,1,0} (W is the most tightly packed), and NDHWC corresponds to stride order {4,0,3,2,1} (C is the most tightly packed).
Use the ``TensorLayout`` constants and the ``generateStrides()`` utility to compute strides for common layouts.

The following tables outline the specific dimensions and layouts for supported hipDNN operations.

Convolution
-----------

.. list-table::
   :widths: 3 3 3 5
   :header-rows: 1

   * - Tensor
     - Shape (4D)
     - Shape (5D)
     - Description
   * - Input (x)
     - ``(N, C, H, W)``
     - ``(N, C, D, H, W)``
     - Batch, channels, spatial dims
   * - Weights (w)
     - ``(K, C/groups, R, S)``
     - ``(K, C/groups, T, R, S)``
     - Output channels, input channels per group, kernel spatial dims
   * - Output (y)
     - ``(N, K, H_out, W_out)``
     - ``(N, K, D_out, H_out, W_out)``
     - Batch, output channels, output spatial dims
   * - Backward data output (dx)
     - ``(N, C, H, W)``
     - ``(N, C, D, H, W)``
     - Must match the original forward input ``x`` shape; set explicitly before graph validation/build
   * - Backward weights output (dw)
     - ``(K, C/groups, R, S)``
     - ``(K, C/groups, T, R, S)``
     - Must match the original forward weights ``w`` shape; set explicitly before graph validation/build

For convolution backward data and backward weights, hipDNN does not infer the ``dx`` or ``dw`` dimensions from the other tensors. Set ``dx`` to the original forward input shape and ``dw`` to the original forward weights shape before graph validation/build. The forward convolution spatial formula uses floor division, so multiple input or kernel shapes can produce the same ``dy`` shape; only output strides may be inferred once explicit output dimensions are present.

.. code:: cpp

  // Convolution example: dims always follow (N, C, spatial...) ordering
  auto x = TensorAttributes()
              .set_dim({1, 64, 28, 28})   // N=1, C=64, H=28, W=28
              .set_stride(generateStrides({1, 64, 28, 28}, TensorLayout::NHWC.strideOrder));

  auto w = TensorAttributes()
              .set_dim({128, 64, 3, 3})   // K=128, C=64, R=3, S=3
              .set_stride(generateStrides({128, 64, 3, 3}, TensorLayout::NHWC.strideOrder));

Batch normalization
-------------------

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input (x)
     - ``(N, C, H, W)`` or ``(N, C, D, H, W)``
     - Same ordering as convolution
   * - Scale, Bias, Mean, Variance
     - ``(1, C, 1, 1)`` or ``(1, C, 1, 1, 1)``
     - Per-channel parameters
   * - Output (y)
     - Same as input
     - Shape preserved

Statistics are computed per-channel over the batch and spatial dimensions.

Layer normalization
-------------------

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input (x)
     - ``(N, ...)``
     - Batch first, then feature dims
   * - Scale, Bias
     - ``(1, ...)`` or lower rank
     - Full rank: batch dim = 1, feature dims match x. Lower rank: see normalization rule below
   * - Mean, Inv variance
     - Stats dims
     - Batch dims from input, normalized dims = 1

A full-rank scale (or bias) — same rank as x — derives the normalized dimension count k as ``rank(x) - i``, for the first dimension i (0-indexed, up to but excluding x's last dimension) whose value is not 1; if every such dimension is 1, k = 1. A scale with a 1 after its first non-1 dimension where x's dimension there is not 1, such as ``(1, C, 1, 1)`` on x ``(N, C, H, W)``, derives a k that would span non-trailing feature dims and is rejected: no hipDNN provider normalizes non-trailing axes (`Graph validation <https://github.com/ROCm/rocm-libraries/blob/develop/projects/hipdnn/docs/KNOWN_DIVERGENCES.md#graph-validation>`__). A scale of lower rank than x that equals x's own trailing dims normalizes all of them: k equals the scale's rank. For example, scale ``(1, 14, 14)`` on x ``(2, 1, 14, 14)`` gives k = 3. Any other lower-rank scale is right-aligned to x's rank by prepending 1s and then follows the full-rank rule above. For example, scale ``(1, 5)`` on x ``(2, 3, 4, 5)`` right-aligns to ``(1, 1, 1, 5)``, so k = 1.

Matrix multiplication
---------------------

.. list-table::
   :widths: 3 3 5
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - A
     - ``(...batch, M, K)``
     - Leading batch dims, last two are matrix dims
   * - B
     - ``(...batch, K, N)``
     - K must match A's last dim
   * - C (output)
     - ``(...batch, M, N)``
     - Batch dims are broadcast

Batch dimensions support broadcasting (dims must be equal or divisible).

.. code:: cpp

  // Matmul example: A(batch, M, K) @ B(batch, K, N) -> C(batch, M, N)
  auto a = TensorAttributes()
              .set_dim({4, 128, 64})    // batch=4, M=128, K=64
              .set_stride({128*64, 64, 1});

  auto b = TensorAttributes()
              .set_dim({4, 64, 256})    // batch=4, K=64, N=256
              .set_stride({64*256, 256, 1});


Pointwise operations
--------------------

Pointwise operations (ReLU, Sigmoid, Add, Mul, and so on) are *dimension-agnostic* — they accept
tensors of any shape. For binary and ternary operations, inputs are broadcast using NumPy-style
broadcasting rules (dimensions compared right-to-left; compatible if equal or 1).

Scaled dot-product attention (SDPA)
-----------------------------------

SDPA tensors always use logical **BHSD** dimension ordering ``(B, H, S, D)``. Physical memory layout is controlled by strides—use ``TensorLayout::BHSD`` for head-major or ``TensorLayout::BSHD`` for sequence-major storage.

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Q (query)
     - ``(B, H_q, S_q, D_qk)``
     - Batch, query heads, query sequence length, Q/K head dimension
   * - K (key)
     - ``(B, H_k, S_kv, D_qk)``
     - ``H_k`` divides ``H_q`` for GQA/MQA; in paged attention, holds the KV cache blocks
   * - V (value)
     - ``(B, H_v, S_kv, D_v)``
     - ``S_kv`` matches K; ``D_v`` may differ from ``D_qk`` (for example, MLA)
   * - O (output)
     - ``(B, H_q, S_q, D_v)``
     - Attention output; backward also takes ``dO`` and produces ``dQ``, ``dK``, ``dV`` with the shapes of ``Q``, ``K``, ``V``
   * - Stats (LSE)
     - ``(B, H_q, S_q, 1)``
     - Optional ``FP32`` softmax log-sum-exp output in forward (``generate_stats``); required input in backward
   * - Bias (``attn_mask``)
     - Broadcastable to ``(B, H_q, S_q, S_kv)``
     - Optional additive attention bias
   * - ``SEQ_LEN_Q``, ``SEQ_LEN_KV``
     - ``(B, 1, 1, 1)``
     - Optional per-batch ``INT32`` valid sequence lengths for padded or paged attention
   * - ``CU_SEQ_LEN_Q``, ``CU_SEQ_LEN_KV``
     - ``(B + 1, 1, 1, 1)``
     - Optional cumulative ``INT32`` sequence lengths for ragged (packed THD) forward attention; pair with ``ragged_offset`` on Q/K/V/O
   * - ``Page_table_K``, ``Page_table_V``
     - ``(B, 1, max_blocks, 1)``
     - Optional ``INT32`` block indices mapping logical KV pages to physical cache blocks in paged attention

RMS normalization (RMSNorm)
---------------------------

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input (x)
     - ``(N, ...)``
     - Leading batch/row dimensions followed by trailing normalized feature dimensions
   * - Scale (gamma), optional Bias (beta)
     - Same rank as ``x``: ``(1, ..., d_k)``
     - Encodes the normalized trailing dimensions using the same rule as layer normalization
   * - Epsilon
     - Scalar (all dims 1)
     - Numerical stability constant (device tensor or pass-by-value scalar)
   * - Output (y)
     - Same as ``x``
     - Normalized output; backward takes ``dy`` and produces ``dx``, ``dscale`` (and optional ``dbias``)
   * - ``Inv_rms`` (training)
     - Row dims from ``x``, normalized dims = ``1``
     - ``FP32`` saved inverse RMS per row (required when ``forward_phase == TRAINING``; input to backward)

Resample (pooling)
------------------

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input (x)
     - ``(N, C, H, W)`` or ``(N, C, D, H, W)``
     - Same ``(N, C, spatial...)`` ordering as convolution
   * - Output (y)
     - ``(N, C, H_out, W_out)`` or ``(N, C, D_out, H_out, W_out)``
     - Inferred per spatial axis as ``(x + pre_padding + post_padding - window) / stride + 1`` (truncating division)
   * - Index (optional)
     - Same as ``y``
     - Optional argmax index tensor for ``MAXPOOL`` when ``generate_index`` is enabled
   * - Backward (``dy``, ``dx``)
     - ``dy`` matches ``y``; ``dx`` matches ``x``
     - Set ``dx`` dimensions explicitly before graph validation/build

Reduction
---------

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input (x)
     - Any rank (1–5 in MIOpen)
     - Tensor to reduce along one or more axes
   * - Output (y)
     - Same rank as ``x``
     - Each dimension equals ``x`` (kept) or ``1`` (reduced), with at least one axis reduced. Set ``y`` dimensions explicitly before graph validation/build; strides may be inferred

Block-scale quantize and dequantize (MX)
----------------------------------------

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - Input / Output (``x``, ``y``)
     - Same shape (for example, ``(M, K)`` or ``(K, N)`` in MX GEMM)
     - High-precision and MX low-precision (``FP8_E4M3``, ``FP8_E5M2``, ``FP6_E2M3``, ``FP6_E3M2``, ``FP4_E2M1``) tensors
   * - Scale
     - Same rank as ``x``; blocked axes have extent ``>= ceil(dim / block_size)``
     - ``FP8_E8M0`` (UE8M0) block scales. In ``BlockScaleDequantize``, ``block_size`` applies to the trailing dimensions (for MX GEMM with ``block_size = {32}`` along K: ``[M, K/32]`` for A and ``[K/32, N]`` for B)

MoE grouped matmul
------------------

.. list-table::
   :widths: 3 3 6
   :header-rows: 1

   * - Tensor
     - Shape
     - Description
   * - ``token``
     - ``(1, tokens, K)``
     - Input token rows with singleton leading dimension
   * - ``weight``
     - ``(experts, K, N)``
     - Per-expert weight matrices (``experts >= 1``)
   * - ``first_token_offset``
     - ``(batch * experts, 1, 1)``
     - ``INT32`` starting token offsets per expert group (length divisible by ``experts``)
   * - ``token_index``, ``token_ks`` (optional)
     - ``(1, routed_tokens, 1)``
     - ``INT32`` routing indices: ``token_index`` is used in ``GATHER`` and ``SCATTER`` modes; ``token_ks`` and ``top_k`` are used in ``SCATTER`` mode
   * - ``output``
     - ``(1, out_tokens, N)``
     - Grouped output rows (``out_tokens = routed_tokens`` in ``GATHER`` mode)

Custom operations (``CustomOp``)
--------------------------------

``CustomOp`` nodes carry positional ``inputs`` and ``outputs`` tensor vectors rather than fixed named slots. Tensor ranks, shapes, and memory layouts are defined by the target plugin identified by ``custom_op_id`` (using dotted ``"<plugin>.<operation>"`` notation), together with an opaque byte payload ``data`` that hipDNN transports to the plugin without interpreting.
