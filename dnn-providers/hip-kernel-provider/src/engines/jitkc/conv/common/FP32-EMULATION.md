<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# fp32 emulation with bf16 matrix instructions (bf16x9)

**Status: Proposal, deferred (not scheduled).** Nothing in this document is implemented. It records the idea, the
investigation behind it, a proposed design and an experiment plan, so the work can start from here if it is
scheduled.

## At a glance

- **The idea.** Emulate fp32 convolution with bf16 matrix instructions. Each fp32 operand splits exactly into three
  bf16 parts, and the nine pairwise products accumulate in fp32 (bf16x9). Accuracy matches native fp32 to within
  rounding order; throughput follows the bf16 matrix rate.
- **Why.** Some workloads require fp32: for example, large 3-D volumetric segmentation networks. On recent GPUs the
  bf16 matrix rate is far above the fp32 rate.
- **NVIDIA.** cuBLAS ships this as BF16x9, opt-in. cuDNN has no equivalent for convolution.
- **Hardware ceiling.** On gfx950 the peak gain is about 1.78x over fp32 matrix instructions. On gfx942 it is 0.89x,
  a loss.
- **Proposed hipDNN form:**
  - an opt-in `_EXT` graph permission;
  - an `_EXT` numerical note on the emulated engines;
  - cuBLAS-style environment variables;
  - sibling engines, starting with `conv_direct` (K2) on gfx950.
- **Gate.** No product work before the note-semantics prerequisite (section 7) lands and the experiment in
  section 6 passes.

## 1. Motivation

- **fp32 is mandatory for some classes of layer.** Examples are scientific and medical volumetric workloads, where
  callers ask for fp32 and do not accept TF32. The dominant layers in volumetric segmentation networks are:
  - dense 3x3x3, stride-1 convolutions with 32 to 512 channels;
  - spatial extents up to 160^3 at batch 1-2.

  In one internal real-model corpus, these layers carry about 91-94% of the arithmetic in each direction (forward,
  backward data, backward weights) of that class.
- **These layers are compute bound, and fp32 throughput limits them.**

  | GPU | fp32 matrix peak | bf16 matrix peak | Ratio |
  |---|---|---|---|
  | gfx950 (MI355X) | 157.3 TFLOP/s | about 2.5 PFLOP/s | about 16x |
  | gfx942 (MI300X / MI325X) | 163.4 TFLOP/s | 1307 TFLOP/s | 8x |

  bf16x9 does nine times the matrix work of a native product, so it can win only where the ratio is well above 9.
- **TF32 does not meet the fp32 requirement.** TF32-class plans (xf32 on gfx942, the three-product bf16 split
  elsewhere) are reduced precision.

## 2. What NVIDIA provides

**cuBLAS.** BF16x9 has been available since CUDA 12.9.

| Item | Detail |
|---|---|
| Split | a = a0 + 2^-8 a1 + 2^-16 a2: three bf16 parts, exact for all normal and subnormal fp32 values. The nine products are recombined with scaling. |
| Request | compute type `CUBLAS_COMPUTE_32F_EMULATED_16BFX9`; math mode `CUBLAS_FP32_EMULATED_BF16X9_MATH`; or env `CUBLAS_EMULATE_SINGLE_PRECISION=1`, which needs no code change |
| Strategy | `cublasSetEmulationStrategy()` or env `CUBLAS_EMULATION_STRATEGY`. `performant` emulates when expected to be faster; `eager` emulates whenever supported. The env overrides only the default strategy. |
| cuBLASLt | per-op `CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR`: strategy and special-value support |
| Results | "same or better accuracy", not IEEE-754 compliant |
| When it pays | "only ... when peak BF16 throughput is more than nine times greater than peak FP32 throughput"; supported on select architectures |
| fp64 | emulated separately, with fixed-point Ozaki schemes on int8 matrix units |

Sources: the [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/) and
[Unlocking Tensor Core Performance with Floating Point Emulation in cuBLAS](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/).

**cuDNN** (9.x through 9.28) has no fp32-emulation attribute, math mode, note or environment variable for
convolution, matmul or attention.
- Its fp32 controls are the TF32 ones:
  - `CUDNN_DEFAULT_MATH` (TF32 allowed) and `CUDNN_FMA_MATH`;
  - `NVIDIA_TF32_OVERRIDE=0`;
  - in the graph API, engine filtering on numerical notes.
- A `FULL_PRECISION_MATH` numerical note is proposed in
  [cudnn-frontend PR #2259](https://github.com/NVIDIA/cudnn-frontend/pull/2259). No released cuDNN defines it.
- Sources: [cudnn_graph library](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-graph-library.html),
  [release notes](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/release-notes.html).

**PyTorch.**

| Setting | Values | Effect |
|---|---|---|
| `torch.backends.cuda.matmul.fp32_precision` | `"ieee"`, `"tf32"`, `"bfx9"` (CUDA 12.9 and later) | `"bfx9"` selects `CUBLAS_COMPUTE_32F_EMULATED_16BFX9`. GPUs without BF16x9 run native fp32. Fused paths that cannot honour it warn once and use IEEE. |
| `torch.backends.cudnn.conv.fp32_precision` | `"ieee"`, `"tf32"` | No `"bfx9"`. |

PyTorch's cuDNN engine filter (`aten/src/ATen/native/cudnn/Conv_v8.cpp`, `filterEngineConfigs`):
- always drops engines noted `DOWN_CONVERT_INPUTS`;
- drops engines noted `TENSOR_CORE` for fp32 when TF32 is disallowed.

Sources: [CUDA semantics](https://docs.pytorch.org/docs/main/notes/cuda.html),
[numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html),
[pytorch #195301](https://github.com/pytorch/pytorch/pull/195301),
[Conv_v8.cpp](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cudnn/Conv_v8.cpp).

## 3. Accuracy and performance

### Published results

- **BF16x9:**
  - Error is equal to or slightly below native fp32 SGEMM, over the full exponent range.
  - Accuracy depends on how the nine products are implemented.
  - Source: [Exceeding the Numerical and Performance Characteristics of IEEE-754 SGEMM with BFloat16 Tensor Cores](https://arxiv.org/abs/2605.16617).
- **BF16x6** (the three smallest products dropped):
  - Close to bf16x9 on average; slightly worse worst case.
  - Correct only for exponents in about [-110, 111] without scaling.
  - Saves less than one third of the time, because splitting and data movement are shared (same source).
- **Speedups reported by NVIDIA:**
  - 2.4x on the matrix products of a weather-model spectral transform;
  - 2.2-2.5x on large GEMMs of a machine-learned interatomic potential;
  - about 3x over fp32 on B200;
  - small or skinny shapes can be neutral or slower.
  - Sources: the blog above,
    [Unlocking Tensor Core Performance for Machine Learning Interatomic Potentials](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-for-machine-learning-interatomic-potentials/),
    pytorch #195301.

### Peak ceilings on AMD hardware

Peak speedup over fp32 matrix instructions:

| GPU | bf16x9 | bf16x6 | bf16x3 | xf32 |
|---|---|---|---|---|
| gfx950 | **1.78x** | 2.67x | 5.3x | none (no xf32 instruction) |
| gfx942 | **0.89x** | 1.33x | 2.67x | 4x |

- **Sources:** [MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html),
  [MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html),
  [CDNA 4 whitepaper](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf).
  The gfx950 bf16 dense rate is derived from 4096 FLOP/clock/CU.
- **Consequences:**
  - bf16x9 is worth building only for gfx950.
  - On gfx942 the fp32-grade engine stays native fp32 MFMA.
  - gfx90a and RDNA have bf16 : fp32 ratios well below 9.
- **Rule:** build an emulated engine only where the bf16 : fp32 matrix peak ratio is at least 12x. That leaves room
  for the split and data movement.

## 4. Proposed hipDNN design

### 4.1 Principles

Each layer of the design mirrors an NVIDIA counterpart. Every name is `_EXT`, hipDNN's marker for "not in cuDNN".
Three properties carry over from NVIDIA:
- **Opt-in.**
- **A permission, not a requirement.** Without an applicable emulated engine, the graph runs IEEE fp32.
- **Separate settings** for whether emulation is allowed and how eagerly it is used.

A new compute data type, the literal analogue of cuBLAS's compute type, is not proposed:
- `hipdnnDataType_t` is also the tensor element type.
- A compute type is a requirement in cuDNN, so providers that do not know the value would decline the graph instead
  of running IEEE.

### 4.2 API sketch

**Backend: new header `HipdnnEmulation.h`:**

```c
typedef enum {
    HIPDNN_FP32_EMULATION_NONE_EXT   = 0,  // default: IEEE / TF32 rules only
    HIPDNN_FP32_EMULATION_BF16X9_EXT = 1,  // permits fp32 emulation via bf16x9
} hipdnnFp32Emulation_t;

typedef enum {
    HIPDNN_EMULATION_STRATEGY_DEFAULT_EXT    = 0,  // PERFORMANT unless overridden
    HIPDNN_EMULATION_STRATEGY_PERFORMANT_EXT = 1,  // emulated engines compete on time
    HIPDNN_EMULATION_STRATEGY_EAGER_EXT      = 2,  // emulated engines rank first where applicable
} hipdnnEmulationStrategy_t;
```

**Graph attributes** (the operation-graph block of `HipdnnBackendAttributeName.h`):

```c
HIPDNN_ATTR_OPERATIONGRAPH_FP32_EMULATION_EXT     = 610,
HIPDNN_ATTR_OPERATIONGRAPH_EMULATION_STRATEGY_EXT = 611,
```

**Numerical note.** hipDNN's numerical notes carry cuDNN's values, so hipDNN-only notes go in a reserved range that
future cuDNN notes cannot reach:

```c
HIPDNN_NUMERICAL_NOTE_EXT_BASE                 = 1000,
HIPDNN_NUMERICAL_NOTE_FP32_EMULATED_BF16X9_EXT = 1000,
```

- Engine descriptors spell it `fp32_emulated_bf16x9_ext`.
- The frontend member is `NumericalNote::FP32_EMULATED_BF16X9_EXT`.
- The cuDNN compatibility layer maps notes by name, so its callers do not see this note.

**Frontend and Python:**

```cpp
graph.set_fp32_emulation_ext(Fp32Emulation::BF16X9);
graph.set_emulation_strategy_ext(EmulationStrategy::EAGER);   // optional
```

The cuDNN compatibility layer gains the same `_ext` setters: v9 `graph_wrapper`, and
`OperationGraphBuilder::setFp32Emulation_ext` in the v8 builders. Callers guard them with
`#ifdef HIPDNN_COMPATIBILITY_CUDNN_FRONTEND`.

**Environment** (cuBLAS's names and precedence):
- `HIPDNN_EMULATE_SINGLE_PRECISION=1` makes `BF16X9` the default permission. An explicitly set `NONE` is kept.
- `HIPDNN_EMULATION_STRATEGY=performant|eager` overrides only the default strategy.

### 4.3 Backend rule

The backend applies one rule while it enumerates engines, so every frontend inherits it:

| Effective permission and strategy | Engines that report `FP32_EMULATED_BF16X9_EXT` |
|---|---|
| `NONE` | excluded (logged at info level) |
| `BF16X9`, PERFORMANT | kept; ranked on time with the other engines |
| `BF16X9`, EAGER | kept and placed first in the heuristic and fallback order; autotune still times every candidate |
| `BF16X9`, no emulated engine applies | the graph runs on IEEE engines (TF32 engines too, if not deselected) |

The effective permission and strategy (after the environment) are part of the graph's serialized form and of plan
cache keys. A backend that predates the attributes drops them and runs IEEE.

### 4.4 Comparison with TF32 today

| | TF32-class plans | bf16x9 (proposed) |
|---|---|---|
| Default | allowed (cuDNN's default math) | not allowed |
| Caller control | opt out: `deselect_numeric_notes({TENSOR_CORE})` on fp32 graphs | opt in: graph attribute or environment |
| Notes | `TENSOR_CORE` | `FP32_EMULATED_BF16X9_EXT` only |
| Graded as | TF32-class tolerance | fp32 tolerance |

**Open decision:** whether the bf16x9 default stays opt-in permanently, as at NVIDIA (proposed), or becomes
allowed once the engines pass fp32 grading corpus-wide.

### 4.5 PyTorch mapping for `"bfx9"`

Three changes in a PyTorch build whose cuDNN backend is hipDNN:
1. **`aten/src/ATen/Context.cpp`:** accept `"bfx9"` for `cudnn.conv` (today it is accepted only for `cuda.matmul`).
2. **`aten/src/ATen/native/cudnn/Conv_v8.cpp`:**
   - The plan cache key carries the precision mode (ieee / tf32 / bfx9) instead of `allow_tf32`.
   - `filterEngineConfigs` treats `bfx9` exactly as `ieee`, so TF32 is never admitted.
   - For fp32 convolutions, set the permission:
     ```cpp
     #if defined(HIPDNN_COMPATIBILITY_CUDNN_FRONTEND)
       opGraphBuilder.setFp32Emulation_ext(HIPDNN_FP32_EMULATION_BF16X9_EXT);
     #else
       TORCH_WARN_ONCE("conv fp32_precision='bfx9': cuDNN has no fp32 emulation for convolutions; using IEEE fp32");
     #endif
     ```
3. **Docs:** document the value.

**On real cuDNN,** `"bfx9"` behaves as `"ieee"` with a one-time warning. This is PyTorch's existing rule where
BF16x9 is unavailable.
- Everything except the `#if` line is vendor-neutral and could be proposed upstream as "permission for emulated
  fp32 of at least fp32 accuracy, else IEEE".
- Without any PyTorch change, `HIPDNN_EMULATE_SINGLE_PRECISION=1` lets PyTorch on hipDNN use bf16x9 for `"ieee"`
  convolutions.

## 5. Engine plan

- **Sibling engines** with their own engine ids, for example `jitkc:conv_direct_fwd_bf16x9` and
  `jitkc:conv_direct_bwd_bf16x9`.
  - Targets: gfx950 only.
  - Numerical notes: `[fp32_emulated_bf16x9_ext]`. No cuDNN note, so cuDNN-compatibility callers see `[]` and the
    engines are graded at fp32 tolerance.
  - Deterministic: fixed order, no atomics.
- **First engine: `conv_direct` (K2)**, forward and backward data. Its TF32 form already runs an fp32 graph on bf16
  matrix instructions over a multiple of C reduction channels (`math 1`).
  - The split pre-pass (`conv_tf32_split`) and the weight format (`conv_direct_format`) lay out the bf16 parts as
    channel blocks, and the main kernel is unchanged. bf16x9 is a pattern change in those two kernels plus planner
    arithmetic.
  - It serves the dense 3x3x3 stride-1 layers that dominate the motivating class.
- **Next engines, in order:**
  - `conv_wrw` (K3, backward weights);
  - `conv_igemm` (K1), after its TF32 form exists;
  - stride-2 and transposed layers.
- **Split.** For each fp32 value v, in x (or dy) and w alike, a truncation split by bit masks:
  1. x0 = bits(v) & 0xFFFF0000;
  2. r = v - x0 (exact);
  3. x1 = bits(r) & 0xFFFF0000;
  4. x2 = r - x1 (exact, at most 8 significant bits).

  Properties:
  - v = x0 + x1 + x2 exactly while the parts stay normal, down to about |v| = 2^-100. The exact edge is to be
    measured.
  - A truncation split never overflows, which a round-to-nearest split can for |v| above the bf16 maximum.
  - NaN gives a canonical bf16 NaN in x0, with x1 = x2 = 0. Inf gives x0 = inf and x1 = x2 = 0.
  - x0' is x0 with infinities zeroed. It pairs with the other operand's lower parts, so only x0 * w0 sees inf and
    `inf * 0` gives NaN, as in PyTorch.
- **Products, smallest level first** (level = i + j for xi * wj). Each block is C reduction channels:

  | Order | Level | Blocks |
  |---|---|---|
  | 1 | 4 | x2 * w2 |
  | 2-3 | 3 | x1 * w2, x2 * w1 |
  | 4-6 | 2 | x0' * w2, x1 * w1, x2 * w0' |
  | 7-8 | 1 | x0' * w1, x1 * w0' |
  | 9 | 0 | x0 * w0 |

  - bf16x6 is the last six blocks.
  - K2 iterates depth tap, then channel chunk, then in-plane tap, so each depth tap adds its blocks smallest first
    into one fp32 accumulator.
- **Storage:**
  - A first form materialises the nine x blocks (4.5x the fp32 bytes). It needs no main-kernel change.
  - The intended form stores four parts (x0, x0', x1, x2: 2x the fp32 bytes) and has the halo loader read block b
    from part p(b).
  - An in-register split of an fp32 halo is the fallback if the pre-pass is more than 15% of the end-to-end time.
- **Not proposed:**
  - bf16x6 as a shipped engine. Tagged as TF32-class it always loses to the three-product split; untagged it does
    not meet fp32 on every input.
  - Emulated engines on gfx942.

## 6. Experiment design

**Shapes.** Dense 3x3x3, stride 1, pad 1, fp32, channels-first and channels-last, from the volumetric
segmentation class of the internal corpus; forward and backward data for each.

| Layer class | N, C -> K, D = H = W |
|---|---|
| full-resolution encoder / decoder | 2, 32 -> 32, 160 |
| full-resolution decoder after skip concatenation | 2, 64 -> 32, 160 |
| second-stage decoder after concatenation | 2, 128 -> 64, 80 |
| third-stage decoder after concatenation | 2, 256 -> 128, 40 |
| near-bottleneck decoder | 2, 512 -> 256, 20 |
| full resolution, smaller patch | 2, 32 -> 32, 128 |
| mid-stage | 2, 64 -> 64, 64 |
| low-work control | 1, 64 -> 64, 48 |

The first three lead the analysis, because their absolute times are large.

**Arms.** All run on the same inputs:
1. the HIP `CONV_DIRECT` engine, fp32;
2. the HIP `CONV_DIRECT_TF32` engine (bf16x3);
3. `jitkc:conv_direct` fp32;
4. `jitkc:conv_direct_tf32` (bf16x3);
5. jitkc bf16x6;
6. jitkc bf16x9;
7. the best plan hipDNN autotune finds among all fp32-grade engines.

**Ablation.** Large-first product order, on bf16x9 and on bf16x3.

**Performance metrics:**
- kernel and end-to-end time (split, weight format and convolution);
- speedup as baseline time / arm time, against arms 1, 3 and 7;
- attained over attainable matrix throughput;
- fp32-equivalent TFLOP/s;
- energy per call;
- bitwise repeatability.

**Accuracy metrics:**
- Reference: f64, on a deterministic sample of 10^5 outputs per tensor plus one plane's boundary.
- Input distributions:
  - normal inputs with He-scaled weights;
  - post-ReLU activations;
  - log-uniform magnitudes over 2^-20..2^20;
  - cancellation-heavy inputs;
  - special values: inf, NaN, +-0, subnormals, |v| < 2^-100, |v| near the fp32 maximum.
- Metrics:
  - condition-normalised max and RMS error;
  - the error ratio to arm 3;
  - pass or fail at fp32 and at TF32-class tolerance.

**GPUs:**
- gfx950 decides.
- gfx942 is a control. The prediction there is bf16x9 at or below 0.9x of fp32 MFMA. It also calibrates the
  TF32-class tolerance on xf32.

**Go / no-go:**
- **Go to the four-part storage form:**
  - bf16x9 passes fp32 grading on every shape, distribution and special value;
  - kernel-only, it beats arm 7 on the three leading shapes on gfx950;
  - it is bitwise repeatable.
- **Go to product engines:** end-to-end at least 1.25x arm 7 on the three leading shapes on gfx950, with accuracy
  unchanged.
- **Stop:**
  - if bf16x9 needs a looser tolerance than fp32 (root-cause it first);
  - if end-to-end stays below arm 7 after the in-register form.

## 7. Prerequisites and open questions

**Prerequisite: numerical-note semantics match cuDNN.**
- cuDNN signals TF32 on an fp32 graph with `TENSOR_CORE`, and reserves `DOWN_CONVERT_INPUTS` for single-part
  narrowing (fp32 to fp16 or bf16).
- The current state:
  - The jitkc TF32 descriptors (`conv_direct_*_tf32`, `conv_group_*_tf32`) report
    `[tensor_core, down_convert_inputs]`. The HIP engines they port report `[tensor_core]`.
  - The integration harness keys the reduced-precision tolerance term on `DOWN_CONVERT_INPUTS`.
- Required before this work:
  - the TF32 descriptors report `[tensor_core]`;
  - the harness keys the TF32-class term on `TENSOR_CORE` with a float output;
  - the cuDNN compatibility layer maps `TENSOR_CORE` select and deselect.
- bf16x9 relies on fp32 grading meaning "no `TENSOR_CORE`".

**Other prerequisites:**
- The extension-note range and the `fp32_emulated_bf16x9_ext` engine-descriptor name are added to RFC 0025 and
  RFC 0020.
- RFC 0012's "no extension methods" rule is amended for the `_ext` setters.

**Open questions:**
1. Does the default permission stay opt-in permanently (proposed, as at NVIDIA)?
2. If cuDNN releases `FULL_PRECISION_MATH`, which notes do emulated engines carry?
3. MFMA behaviour with bf16x9 parts:
   - the internal summation order and rounding of the bf16 MFMA;
   - whether bf16 denormal inputs (lowest parts of |v| < about 2^-110) are flushed.
4. Channels-first fp32 inputs:
   - does K2's channels-first kernel accept the bf16 split operands;
   - or should the split pre-pass emit channels-last blocks, fusing the layout change?
5. Should the backward-weights engine (K3) use the same split kernel, or its own?
6. Should the three-product TF32 split also adopt smallest-first ordering? The ablation answers this independently.
