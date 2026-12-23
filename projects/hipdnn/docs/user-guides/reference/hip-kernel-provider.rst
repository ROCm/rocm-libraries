.. meta::
  :description: Learn about the HIP kernel provider plugin, its engines, build options, and operation support in hipDNN.
  :keywords: hipDNN, ROCm, HIP kernel provider, SDPA, FlyDSL, kernel ingestor

.. _hip-kernel-provider:

*************************************
HIP kernel provider operation support
*************************************

The HIP kernel provider plugin (component version ``0.3.0``) provides custom HIP kernels compiled at runtime with HIPRTC, precompiled assembly SDPA kernels, and descriptor-backed ahead-of-time (AOT) kernel packs loaded through hipDNN's generic kernel ingestor.

- **Plugin library**: ``libhip_kernel_provider.so`` (Linux) / ``hip_kernel_provider.dll`` (Windows)
- **Superbuild presets**: ``hip-kernel-provider`` (hipDNN + HIP kernel provider + integration tests) or ``hipdnn-providers-all`` / ``hipdnn-dev-all`` (all providers)

.. note::

  To construct scaled dot-product attention (SDPA) graphs through the C++ frontend (``Graph::sdpa()``, ``Graph::sdpa_backward()``, or the cuDNN compatibility shim), build hipDNN with ``-DHIPDNN_ENABLE_SDPA=ON``.

Build options
=============

Configure the HIP kernel provider with these CMake options:

.. list-table::
   :widths: 4 2 6
   :header-rows: 1

   * - CMake option
     - Default
     - Description
   * - ``HIPDNN_ENABLE_KERNEL_INGESTOR``
     - ``ON``
     - Enables the generic kernel ingestor and all descriptor-backed engines (HIP MLOps, ``StandalonePointwise``, ``PRelu``, pure-HIP ``gfx1250`` SDPA, plus optional FlyDSL packs). Requires concrete architectures in ``GPU_TARGETS``, the ``rocm-kpack`` package, and Python 3 with ``msgpack`` and ``zstandard``.
   * - ``ENABLE_ASM_SDPA_ENGINE``
     - ``ON``
     - Builds ``ASM_SDPA_ENGINE`` (AITER assembly FMHA v3 forward and backward kernels for ``gfx942`` and ``gfx950``).
   * - ``ENABLE_HIP_FLASH2_ENGINE``
     - ``OFF``
     - Builds ``HIP_FLASH2_ENGINE`` (precompiled FP16 Flash-Attention 2 forward kernel for ``gfx942``). Set ``HIP_FLASH2_BUILD_VARIANTS=ON`` and build target ``hip_flash2_variants`` to regenerate per-shape variant ``.co`` objects.
   * - ``HIPKERNELPROVIDER_ENABLE_FLYDSL``
     - **ON** in ROCm releases (``OFF`` in source builds)
     - Packs prebuilt FlyDSL AOT ``.hsaco`` objects (fetched via DVC) for the kernel ingestor. Requires ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON``.
   * - ``HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS``
     - ``OFF``
     - Fails CMake configure instead of warning when DVC-stored FlyDSL descriptors have not been pulled.

.. note::

  The legacy CMake options ``ENABLE_HIP_MLOPS_ENGINE`` and ``HIPKERNELPROVIDER_MLOPS_ENABLE_INGESTOR`` were removed along with the hand-written ``HIP_MLOPS_ENGINE``. All HIP MLOps operations are now served exclusively by the kernel ingestor's per-operation engines whenever ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON``.

Engine families and supported operations
========================================

Kernel ingestor — HIP MLOps and pointwise
-----------------------------------------

Built whenever ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON``. Each operation is served by its own descriptor-backed engine:

.. list-table::
   :widths: 4 3 5
   :header-rows: 1

   * - Engine
     - Operation
     - Key capabilities and constraints
   * - ``hipkernel:ResampleFwd``, ``hipkernel:ResampleBwd``
     - Resample (pooling) forward and backward
     - Output (``y`` forward, ``dx`` backward) up to ``2^32 - 256`` elements; input extent plus padding and window product must fit in ``int64``.
   * - ``hipkernel:LayernormFwd``, ``hipkernel:LayernormBwd``
     - Layer normalization forward and backward
     - Input rank 4–5 only; single normalization node (no fused pointwise). At most ``2^22 - 1`` rows. Scale/bias/stats must be device tensors matching ``x``'s stride order; ``dx`` must match ``x`` dtype.
   * - ``hipkernel:RmsNormFwd``, ``hipkernel:RmsNormBwd``
     - RMS normalization forward and backward
     - Input rank 4–5; at most ``2^24 - 1`` rows. Supports fused ReLU, clipped ReLU, clamp (including lower-clip-only), and unary ``IDENTITY`` (forward and backward). Leaky ReLU is not supported in fusion.
   * - ``hipkernel:BatchnormInference``, ``hipkernel:BatchnormTraining``, ``hipkernel:BatchnormBackward``
     - Batch normalization inference, training, and backward
     - Supports fused ReLU, clipped ReLU, clamp (including lower-clip-only), and forward ``IDENTITY``; leaky ReLU is not supported in fusion. Training and backward use Welford variance reduction.
   * - ``hipkernel:StandalonePointwise``
     - Standalone single-node pointwise
     - 25 unary, binary, and select modes: ``ABS``, ``NEG``, ``IDENTITY``, ``RELU_FWD``, ``SIGMOID_FWD``, ``TANH_FWD``, ``GELU_FWD``, ``GELU_APPROX_TANH_FWD``, ``SWISH_FWD``, ``ELU_FWD``, ``SOFTPLUS_FWD``, ``GEN_INDEX``, ``ADD``, ``SUB``, ``MUL``, ``MIN_OP``, ``MAX_OP``, ``CMP_GT``, ``RELU_BWD``, ``SIGMOID_BWD``, ``TANH_BWD``, ``ELU_BWD``, ``SOFTPLUS_BWD``, ``SWISH_BWD``, ``BINARY_SELECT``. Ranks 1–5, right-aligned broadcasting, positive padded/permuted strides, ``FP32`` compute with ``FP32``/``FP16``/``BFP16`` storage, ``BOOLEAN`` masks/comparisons, ``INT32`` for ``GEN_INDEX``. Accepts device buffers, baked scalars, and runtime pass-by-value scalars (runtime pass-by-value plans cannot be serialized).
   * - ``hipkernel:PRelu``
     - Composed standalone PReLU
     - Accepts composed ``CMP_GT`` / ``MUL`` / ``BINARY_SELECT`` forward graphs, ``reduce_ADD`` backward graphs, or combined forward+backward graphs. Ranks 1–5, ``FP32`` compute with matching ``FP32``/``FP16``/``BFP16`` storage, shared scalar or per-channel ``[1, C, 1, ...]`` device ``alpha``. No workspace or atomics; plan serialization is not supported.

ASM SDPA (``ASM_SDPA_ENGINE``)
------------------------------

Enabled by ``ENABLE_ASM_SDPA_ENGINE=ON`` (default). Uses vendored AITER FMHA v3 assembly code objects for ``gfx942`` (with automatic MI300/MI308 selection for forward) and ``gfx950``:

.. list-table::
   :widths: 2 3 3 4
   :header-rows: 1

   * - Direction
     - Architectures
     - Data types
     - Notes
   * - Forward
     - ``gfx942``, ``gfx950``
     - ``BFP16``; ``FP8_E4M3_FNUZ`` on ``gfx942`` (with scalar ``FP32`` Q/K/V descales; ``BFP16`` output)
     - ``FP32`` compute and accumulation. Optional ``FP32`` Stats (LSE) output. Supports dense tensors and ragged Q/K/V/O (AITER group mode with ``CU_SEQ_LEN_Q`` / ``CU_SEQ_LEN_KV``). All operands must be non-virtual, non-pass-by-value device buffers with 16-byte-multiple alignment.
   * - Backward
     - ``gfx942``, ``gfx950``
     - ``BFP16``, ``FP16``
     - ``FP32`` compute; requires ``FP32`` Stats (LSE) input. Batch mode only (declines ragged tensors). Verified head dimensions: ``64x64``, ``128x128``, ``192x192`` on ``gfx942``; ``128x128``, ``192x128`` on ``gfx950``. Select ``FP32`` (``a32``, default) or 16-bit (``a16``) dQ accumulation with the ``hipkernel.sdpa.bwd.accumulator_type`` knob.

FlyDSL prebuilt AOT (``hipkernel:flydsl_*``)
--------------------------------------------

Enabled by default in ROCm releases (when building from source, pass ``-DHIPKERNELPROVIDER_ENABLE_FLYDSL=ON`` with ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON``). Prebuilt ``.hsaco`` objects are fetched from DVC and packed per target without invoking a kernel compiler at build time:

.. list-table::
   :widths: 4 3 5
   :header-rows: 1

   * - Engine
     - Targets
     - Scope
   * - ``hipkernel:flydsl_rmsnorm``, ``hipkernel:flydsl_rmsnorm_bwd``
     - ``gfx90a``, ``gfx942``, ``gfx950``, ``gfx11-generic``, ``gfx12-generic``
     - RMSNorm forward (inference and training with ``inv_rms``) and deterministic two-stage backward (``dx`` and ``dgamma``). ``BFP16``, ``FP16``, ``FP32``, plus ``FP32`` gamma beside 16-bit inputs. Specialized baked widths plus generic tier (backward up to width 16384). Packed row-major, rank >= 2, no bias/dbias or fusion.
   * - ``hipkernel:flydsl_sdpa_cdna``, ``hipkernel:flydsl_sdpa_cdna_dualwave``, ``hipkernel:flydsl_sdpa_cdna_decode``
     - ``gfx90a``, ``gfx942``, ``gfx950`` (``dualwave`` on ``gfx950`` only)
     - CDNA SDPA forward: generic MFMA prefill, ``gfx950`` dual-wave MFMA, and split-KV decode. ``BFP16``/``FP16`` (plus exact ``FP32`` on generic prefill), causal/sliding-window masks, additive bias, attention sinks, padding, packed THD sequences, Philox dropout, and MLA head dimensions.
   * - ``hipkernel:flydsl_sdpa_rdna``, ``hipkernel:flydsl_sdpa_rdna_decode``, ``hipkernel:flydsl_sdpa_aiw``
     - ``gfx11-generic``, ``gfx12-generic`` (``aiw`` on ``gfx12-generic`` only; ``rdna_decode`` also has concrete ``gfx1250`` payloads)
     - RDNA SDPA forward: prefill, split-KV decode, and AOTriton-derived RDNA4 forward (``aiw``). ``BFP16``/``FP16`` (plus exact ``FP32`` on prefill), causal/window masks, additive bias, sinks, padding, packed THD sequences, Philox dropout, and MLA head dimensions.
   * - ``hipkernel:flydsl_sdpa_bwd_merged``, ``hipkernel:flydsl_sdpa_bwd_split``
     - ``merged``: ``gfx90a``, ``gfx942``, ``gfx950``; ``split``: ``gfx90a``, ``gfx942``, ``gfx950``, ``gfx11-generic``, ``gfx12-generic``, ``gfx1250``
     - SDPA backward (``BFP16``, ``FP16``, ``FP32``). Single-launch merged kernel and 3-slot (``prep``, ``dK/dV``, ``dQ``) split kernel with companion dBias/dSink reduction and padding tail-zero kernels. Split outranks merged by default.
   * - ``hipkernel:flydsl_sdpa_gfx1250``, ``hipkernel:flydsl_sdpa_gfx1250_prefill``
     - ``gfx1250``
     - Concrete ``gfx1250`` FlyDSL SDPA forward: general WMMA/VALU engine (head widths through 512, absorbed-MLA through 1024, masks, bias, sinks, padding, packed sequences, dropout) and AITER-derived TDM/WMMA prefill engine (exact head pairs ``64/64``, ``128/128``, ``192/128``, ``256/256``).
   * - ``hipkernel:flydsl_sdpa_bwd_decode``, ``hipkernel:flydsl_sdpa_bwd_direct``, ``hipkernel:flydsl_sdpa_bwd_selective``
     - ``gfx1250``
     - Concrete ``gfx1250`` FlyDSL SDPA backward engines complementing ``flydsl_sdpa_bwd_split``. Ranked ahead of ``flydsl_sdpa_bwd_split`` by default.

.. note::

  When ``HIPDNN_ENABLE_KERNEL_INGESTOR=ON`` and ``gfx1250`` is in ``GPU_TARGETS``, the provider also packages two pure-HIP ``.kpack`` SDPA engines with no DVC dependency: ``hipkernel:gfx1250_sdpa_split_kv`` (forward, including constrained paged decode for equal Q/K/V widths 64/128/256 and up to 64 queries with ``INT32`` page tables and device lengths) and ``hipkernel:gfx1250_sdpa_grouped_bwd`` (backward). FlyDSL ``gfx1250`` engines rank ahead of these pure-HIP engines by default.

Optional ``HIP_FLASH2_ENGINE``
------------------------------

Enabled by ``ENABLE_HIP_FLASH2_ENGINE=ON`` (default ``OFF``). Ships a precompiled ``.co`` Flash-Attention 2 forward kernel for ``FP16`` dense attention on ``gfx942`` (with optional per-shape variant ``.co`` objects when ``HIP_FLASH2_BUILD_VARIANTS=ON``).

GPU architecture coverage
=========================

.. list-table::
   :widths: 3 9
   :header-rows: 1

   * - Architecture family
     - Available engine families
   * - CDNA2 (``gfx90a``)
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, FlyDSL RMSNorm (fwd/bwd), FlyDSL SDPA CDNA (fwd, split/merged bwd)
   * - CDNA3 (``gfx942``)
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, ``ASM_SDPA_ENGINE`` (fwd/bwd), FlyDSL RMSNorm (fwd/bwd), FlyDSL SDPA CDNA (fwd, split/merged bwd), optional ``HIP_FLASH2_ENGINE``
   * - CDNA4 (``gfx950``)
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, ``ASM_SDPA_ENGINE`` (fwd/bwd), FlyDSL RMSNorm (fwd/bwd), FlyDSL SDPA CDNA (fwd incl. dual-wave, split/merged bwd)
   * - RDNA3 / RDNA3.5 (``gfx11-generic``: ``gfx1100``–``gfx1103``, ``gfx1150``–``gfx1153``)
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, FlyDSL RMSNorm (fwd/bwd), FlyDSL SDPA RDNA (fwd, split bwd)
   * - RDNA4 (``gfx12-generic``: ``gfx1200``, ``gfx1201``)
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, FlyDSL RMSNorm (fwd/bwd), FlyDSL SDPA RDNA & AIW (fwd, split bwd)
   * - ``gfx1250``
     - HIP MLOps, ``StandalonePointwise``, ``PRelu``, FlyDSL ``gfx1250`` SDPA (fwd/bwd), pure-HIP ``gfx1250`` SDPA (``split_kv`` fwd, ``grouped_bwd``)

Knobs
=====

Query available knobs and constraints for any engine at runtime with ``graph.get_knobs_for_engine()`` (see :ref:`knobs`).

- ``hipkernel.sdpa.bwd.accumulator_type`` (``ASM_SDPA_ENGINE``, string): Selects the backward dQ accumulator on ``gfx942`` and ``gfx950``. Valid values are ``"a32"`` (FP32 workspace accumulator, default) and ``"a16"`` (16-bit accumulator).
- ``global.workspace_size_limit`` (integer, bytes): Honored by engines that allocate caller workspace, including the pure-HIP ``gfx1250`` SDPA engines (which enforce an internal 16 MiB ceiling).
- **Per-UED ingestor knobs**: Descriptor-backed engines can declare operation- and schedule-specific knobs in their Universal Engine Descriptors (UEDs)—for example, tile and schedule knobs on FlyDSL engines.

Environment variables
=====================

.. list-table::
   :widths: 4 8
   :header-rows: 1

   * - Variable
     - Description
   * - ``HIPDNN_APPLICABILITY_MIN_OFFLOAD_VARIANTS``
     - Minimum number of pending catalog variants before staged ingestor applicability offloads work across worker threads (up to 9 total threads, caller included). Default: ``50``.
   * - ``HIP_FLASH2_KERNEL_DIR``
     - Runtime directory override for locating ``HIP_FLASH2_ENGINE`` ``.co`` kernel objects. Required for build-tree runs when ``ENABLE_HIP_FLASH2_ENGINE=ON``.
   * - ``HIPDNN_DESCRIPTOR_DIR``
     - Overrides the provider's default descriptor root directory. See :ref:`descriptor-root-variables`.
   * - ``HIPDNN_DESCRIPTOR_RUNTIME_DIR``
     - Additive descriptor root directory loaded after the provider's tree (or ``HIPDNN_DESCRIPTOR_DIR``). See :ref:`descriptor-root-variables`.
   * - ``HIPDNN_DESCRIPTOR_PATH``
     - Colon-separated (Linux) or semicolon-separated (Windows) list of additional additive descriptor roots. See :ref:`descriptor-root-variables`.
   * - ``HIPDNN_DISABLE_ENGINES``
     - Comma-separated list of engine names or IDs to disable at runtime. See :ref:`plugin-loading-variables`.

Behavior notes
==============

- **``SUPPORTS_EXECUTION_PLAN_SERIALIZATION``**: Reported automatically by kernel ingestor engines when every launch of every kernel in the engine is a ``.kpack`` code object and every dispatch handler supports saving (including multi-kernel slotted plans such as ``hipkernel:flydsl_sdpa_bwd_split``). ``ASM_SDPA_ENGINE``, ``HIP_FLASH2_ENGINE``, ``hipkernel:PRelu``, and ``hipkernel:StandalonePointwise`` plans with runtime pass-by-value scalars cannot be serialized. See :ref:`serialize-graphs-plans`.
- **``SUPPORTS_GRAPH_CAPTURE``**: Reported by ``ASM_SDPA_ENGINE``, ``HIP_FLASH2_ENGINE``, all FlyDSL engines, and qualifying kernel ingestor engines. See :ref:`capture-hipgraph`.
