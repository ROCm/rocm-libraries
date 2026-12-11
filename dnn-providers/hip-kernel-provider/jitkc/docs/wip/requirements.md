> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Requirements

These are the requirements jitkc is built against as it grows beyond hipDNN's kernel tool. **MUST** items
gate the ROCm-wide release in the [plan](plan.md); **SHOULD** items are targets. The MVP's own gates are in the
plan. Where a requirement follows from a recorded decision, the [design](../design.md) has the reasoning. For
what is met today, see [status](status.md).

## 1. Platform and packaging

- MUST: ship as part of the ROCm libraries, built by the ROCm build system.
- MUST NOT: use Python anywhere in the compile path, ahead of time or on demand.
- MUST: build offline from pinned third-party sources.
- MUST: be optional at build time. The hip kernel provider's switch is off by default.
- MUST: build and run on Linux and Windows.
- MUST: provide a stable C API with a written ABI policy and a shared-library version.
- MUST: support ahead-of-time compilation inside library builds through `jitkc`. Code objects are built
  from source in the build; no prebuilt binaries are stored in the repository.

## 2. Targets

- MUST: compile for every target in the [README](../../README.md#supported-targets), RDNA and CDNA,
  including the generic targets.
- MUST: let each kernel family declare its own target set, and decline other targets with a diagnostic.
  Convolution supports the full set. Other families set theirs by demand; LLM-serving and
  mixture-of-experts kernels need at least gfx942, gfx950, gfx120x and gfx1250.
- MUST: support generic code objects for RDNA (`gfx11-generic`, `gfx12-generic`); build CDNA per chip.
- MUST: support targets without matrix cores (gfx906, gfx103x) through a vector-ALU or dot-product path.
- MUST: give the same results on every target and family, matching cuDNN and PyTorch semantics.

## 3. Safety and compile behavior

- MUST: never terminate or corrupt the host process. Failures are reported as diagnostics.
- MUST: compile every request, on demand or ahead of time, in a supervised worker process; nothing
  compiles in the caller's process. If a worker cannot be started, compiles fail with a clear diagnostic.
- MUST: bound every compile with a deadline and a memory limit enforced on the worker.
- MUST: support concurrent compiles.
- MUST: be deterministic: identical inputs and toolchain give identical bytes on any machine.
- MUST: use a content key that identifies the compiler build, the exact toolchain, every option, every
  imported module, the target, the knobs and the fusion request.
- MUST: write no files from the library. Persistent caching belongs to consumers; the library keeps only
  an in-process cache and offers serialize and load.
- MUST: validate an artifact on a machine with no GPU.
- SHOULD: compile a kernel cold in under one second.
- SHOULD: compile typical convolution, GEMM and pointwise kernels in tens of milliseconds.

## 4. Kernel interface

- MUST: keep the descriptor the single source of truth for parameters, knobs and their domains,
  constraints, applicability, launch geometry, fusion hooks and workspace size.
- MUST: let kernel source use descriptor names without declaring them again.
- MUST: never require two hand-written sources to be kept in sync.
- MUST: keep each kernel's variant space bounded, so it can be enumerated and ranked before compiling.
- MUST: publish applicability separately from launch metadata.
- MUST: fail closed on unknown keys, unknown names and expressions that cannot be evaluated.
- MUST: define exactly one kernel per descriptor and kernel source. The C API has no concept of a
  sequence of kernels.
- MUST: report, per kernel, the workspace size it needs and its preconditions, such as an output that
  must be zeroed before launch, so that a consumer can chain kernels correctly.

## 5. Consumers

jitkc's first consumer is hipDNN. The design keeps room for two more:

1. **hipDNN**, through its plugin SDK and descriptor files, with on-demand and prebuilt kernels.
2. **Libraries that call the C API directly,** such as a tensor-contraction library like hipTensor, which
   compile, load and launch kernels themselves, keep their own selection and caches, and need free strides,
   workspace reporting and the [β = 0 rule](open-decisions.md#fusion-details).
3. **Python,** as bindings over the same C API.

- MUST: give all three the same kernel description and the same C API. Nothing a consumer needs may be
  available only through another consumer's files.
- MUST: provide launch helpers in the C API: loading an artifact, packing arguments, evaluating the grid
  and launching one kernel on the caller's stream. There is no separate runtime library.
- MUST NOT: select, rank or tune kernels, keep a persistent cache, allocate workspace, or chain kernels.
  These belong to the consumer.
- SHOULD: offer Python bindings as a thin layer over the C API, never in the compile path.

## 6. Fusion

- MUST: match cuDNN's runtime-fusion scope, not only a pointwise chain on one core operation.
- **Unit of fusion:** a pointwise graph with multiple inputs and outputs, broadcast operands, intermediate
  (virtual) tensors with their own data types, and explicit casts.
- **Shapes of fusion:**
  - pointwise-only graphs, with no core operation, compiled to one kernel;
  - a core operation with an epilogue graph that reads its output and other tensors, and may write side
    outputs;
  - a core operation with a prologue graph on each operand, elementwise per operand element;
  - terminal reductions (sum, max, min, absolute max, average, norms) over chosen axes, ending a
    pointwise-only or epilogue graph.
- MUST: cover hipDNN's full pointwise and reduction operation sets, which follow cuDNN.
- MUST: generate fused kernels from the core operation's kernel; no kernel is written per fusion.
- MUST: keep prologues zero-safe at padding and tile edges.
- MUST: support per-channel scale fusion before and after convolution (NHWC, fp16 and bf16).
- MUST: keep compute precision: a compute type per node and a data type per intermediate tensor.
- MUST: make a fused kernel at least as fast as the unfused sequence, and within a margin of existing
  fused engines.
- MUST: give equivalent fusion graphs the same content key.
- MUST: report an error when a requested fusion cannot be applied; never drop it silently.
- MUST: compile pointwise-only graphs on demand. Their space is too large to prebuild.
- MUST: keep the fusion request format independent of any one consumer's graph representation.

## 7. Kernel coverage

- MUST: express every class below with kernel source, a descriptor and standard-library modules only,
  with no compiler change per class.

| Domain | Kernel classes |
|---|---|
| GEMM | Dense, batched, strided, grouped with per-group sizes; split-K and stream-K; fused prologues and epilogues |
| Convolution | Forward, data gradient, weight gradient; 1-D to 3-D; groups and depthwise; direct, implicit GEMM, Winograd, FFT |
| Attention | Forward and backward; decode and split-KV; paged KV cache; variable length; grouped-query, multi-query and multi-head latent attention; bias, ALiBi, sinks, soft-capping, masks, dropout |
| Normalization | Layer, RMS, batch, group and instance norm; forward and backward; fused residual add |
| Reductions and softmax | Softmax and log-softmax; reductions over any axes, within and across workgroups |
| Pointwise | Pointwise graphs, standalone or fused |
| Resampling | Pooling and interpolation, forward and backward |
| Quantization | Block-scaled quantize and dequantize at every scale granularity; absolute-max |
| Mixture of experts | Gating and top-k; token sorting and alignment; permute and unpermute; grouped GEMM; fused expert MLP; weighted combine |
| LLM serving | Paged-attention decode; KV-cache writes; rotary embedding; fused add and RMSNorm; gated activations; quantized GEMM; embedding gather; sampling |

- MUST: support NCHW and NHWC natively wherever a class has a layout.
- MUST: support tensors larger than 2 GiB, with 64-bit indexing.
- MUST: reach performance at or above the best existing engine, as judged by hipDNN autotuning.
- MUST: never run at lower precision silently. Reduced-precision variants are separate engines that the
  user enables explicitly. See the [best practices](../kernel-best-practices.md#correctness-and-precision).

## 8. Data types

- MUST: support fp32, fp16 and bf16 in every kernel class.
- MUST: cover hipDNN's full data-type set in the type system: fp64, int8, uint8, int32, int64, bool and
  packed int8 forms, plus the low-precision types below.
- MUST: treat explicit TF32 as a precision tag that is never chosen implicitly.
- **Low-precision types are required; their design is a proposal** (see
  [low-precision design](low-precision-design.md)):
  - fp8 in OCP (E4M3, E5M2) and FNUZ forms, as distinct types that are never interchanged silently;
  - MX scales (E8M0), fp6 (E2M3, E3M2), fp4 (E2M1) and int4, as packed storage types;
  - conversions with round-to-nearest-even and stochastic rounding, saturating and non-saturating, and
    scaled by E8M0 or fp32 scales, bit-exact with the OCP MX specification and PyTorch;
  - scale granularity per tensor, row, channel, group and MX block.
- MUST: where an operation is not native on a target, emulate it by conversion, as a separate engine.

## 9. Authoring

- MUST: support kernels written outside this repository.
- MUST: keep the compiler, the standard library, the knowledge base and the kernels as separate parts.
- MUST: support agent-driven development: structured diagnostics, fast checks without compiling, and a
  knowledge base checked against the code. Kernel source must stay readable for people.
- MUST: version the standard library, and ship the modules an artifact used with that artifact.
