<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# jitkc convolution engine design docs

The hip kernel provider's convolution engines are ported to jitkc kernels under `src/engines/jitkc/conv/`. Each engine
family has one design doc, `DESIGN.md`, in the family's primary directory, next to its kernels and its `NOTES.md`
journal. Every design doc opens with an **At a glance** summary and then covers these sections:
- why the engine exists;
- how it works;
- the jitkc implementation (kernels, knobs, auxiliary kernels, planner);
- fusion;
- strengths and weaknesses;
- numerical precision;
- comparison with MIOpen;
- the prior art considered;
- current status against the HIP engine;
- next steps;
- its tests.

The engines are JIT-compiled at plan build, sit behind `HIPKERNELPROVIDER_ENABLE_JITKC`, and carry `jitkc:`
engine ids.

| Doc | Engines (`jitkc:` ids) | One line |
|---|---|---|
| [IGEMM](../igemm/DESIGN.md) | `conv_igemm_fwd/bwd`, TF32 siblings (K1) | Implicit GEMM on MFMA/WMMA or FMA micro-tiles; the general forward and backward-data workhorse. |
| [IGEMM_NCHW](../igemm_nchw/DESIGN.md) | `conv_igemm_nchw_bwd`, `conv_igemm_nchw_bwd_tf32` (K7) | Channels-first backward data with col2im fused, in place; the TF32 sibling runs it on three-bf16 splits of dy and the filter. |
| [GEMM](../gemm/DESIGN.md) | `conv_gemm_fwd/bwd`, TF32 siblings (`_tf32` bf16x3; `_xf32` opt-in, `HIP_KERNEL_PROVIDER_JITKC_CONV_XF32`) | 1x1 stride-1 convolutions as one explicit GEMM (NHWC rows of positions, NCHW positions across images), no BLAS library. |
| [DIRECT](../direct/DESIGN.md) | `conv_direct_fwd/bwd`, `conv_direct_fwd/bwd_tf32` (K2) | Stride-1 direct convolution on matrix cores: halo tiles, and filter-row reuse with batch packing. |
| [WRW](../wrw/DESIGN.md) | `conv_wrw`, `conv_wrw_tf32` (K3) | Backward weights as a row-direct implicit GEMM with a deterministic split reduction. |
| [WINOGRAD](../winograd/DESIGN.md) | `conv_winograd_fwd/bwd/wrw`, `conv_winograd_fwd/bwd_bf16`, `conv_winograd_fwd/bwd_f43` (K5) | Winograd 3x3: fused, cooperative and multipass forms in all three directions. |
| [WINOGRAD_ND](../winograd_nd/DESIGN.md) | `conv_winograd_nd_fwd` | Dilated 3x3 fp32 forward on gfx1250: F(2,3) on the output's dilation residue classes, the GEMM on exact-fp32 WMMA. |
| [GROUP](../group/DESIGN.md) | `conv_group_fwd/bwd/wrw`, `conv_group_fwd/bwd/wrw_tf32` (K4) | Grouped convolution on block-diagonal matrix-core tiles. |
| [GROUP_VALU](../group_valu/DESIGN.md) | `conv_group_valu_fwd/bwd/wrw` | Grouped and small-group convolution on the vector ALU, lanes along the row; 1-D, 2-D and 3-D. |
| [DEPTHWISE](../depthwise/DESIGN.md) | `conv_depthwise_{mfma,rows,valu}_fwd/bwd`, `conv_depthwise_valu_wrw` | The depthwise engines, with a selection guide. |
| [SMALLC](../smallc/DESIGN.md) | `conv_smallc_fwd/bwd` | Few-channel stems forward, and stride-1 backward data into few channels. |
| [STEM_BWD](../stem_bwd/DESIGN.md) | `conv_stem_bwd` | Backward data for stems (up to 4 input channels) using stride-phase super-pixels. |
| [NARROW](../narrow/DESIGN.md) | `conv_narrow_fwd/bwd/wrw` | At most 8 channels on one side: taps on the GEMM's N axis, the wide tensor read once. |
| [FFT](../fft/DESIGN.md) | `conv_fft_fwd/bwd/wrw` | Tiled overlap-save FFT convolution for large filters and large-kernel depthwise. |
| [NAIVE](../naive/DESIGN.md) | `conv_naive_fwd/bwd/wrw` | Coverage-first engines for graphs no faster engine serves, admitted within a workload budget. |

## Proposals (not implemented)

- [FP32-EMULATION](FP32-EMULATION.md): fp32 emulated with bf16 matrix instructions (bf16x9). Status: proposal,
  deferred (not scheduled).

## Short names

The short names K1 to K5 and K7 are the engine families' names in the hip kernel provider's code: kernel and host
identifiers (`k1ConvMma`, `K3Tiles`, `K5Args`, `K7Block`) and compile-time defines (`K1_BUFFER`, `CONV_K3_LOOP`)
use them. The jitkc ports keep them in comments, module names and docs, so a port can be read against its source:

| Short name | Family | hip kernel provider engine | jitkc directory |
|---|---|---|---|
| K1 | implicit GEMM | `CONV_IGEMM` | `conv_igemm` |
| K2 | halo-tile direct | `CONV_DIRECT` | `conv_direct` |
| K3 | backward weights | `CONV_WRW` | `conv_wrw` |
| K4 | small-group convolution | `CONV_GROUP` | `conv_group` |
| K5 | Winograd | `CONV_WINOGRAD` | `conv_winograd` |
| K7 | channels-first backward data | `CONV_IGEMM_NCHW_BWD` | `conv_igemm_nchw_bwd` |

The other engines have no short name.

## Shared plumbing

What every jitkc conv engine shares lives in the provider and in this directory. The dated journal of decisions
about it is [NOTES.md](NOTES.md).

- **Graph parse:** `src/engines/jitkc/conv/common/JitkcConvProblem.{hpp,cpp}`.
  - Gates every field of a single-node convolution graph in all three directions.
  - Describes the problem in forward roles, padded to 3-D.
  - Binds the runtime names every conv descriptor uses.
- **Engine template:** `src/engines/jitkc/conv/common/JitkcConvEngine.hpp`.
  - Turns a spec (direction, admission, score, fusion, coverage floor) into an engine.
  - Ranks each engine after the provider's other conv engines of its direction.
  - Every engine family's pack is a set of specs on this template.
- **Plans:** `src/engines/jitkc/conv/common/JitkcConvPlan.{hpp,cpp}`.
  - Multi-launch plans: pre-passes, main kernel, reduce and epilogue launches.
  - Each launch has its own grid.
  - Workspace regions are carved from hipDNN's workspace; no engine allocates.
- **Split reduce rows:** `src/engines/jitkc/conv/common/JitkcConvSplitReduce.{hpp,cpp}`.
  - One rule for every planner that launches `conv_split_reduce` at groups 1 (implicit GEMM, direct, group VALU
    backward weights): an output indexed like the partials, with no fused epilogue, is walked in rows of the widest
    4 x 2^k elements (at most 1024) dividing it, so no lane idles.
  - The sums keep their order: the rule changes the walk, not the association.
- **Fused epilogues:** `src/engines/jitkc/conv/common/JitkcConvEpilogue.{hpp,cpp}` parses a pointwise chain into a jitkc fusion request.
  jitkc lowers it at the kernel's hook:
  - multiply-add pairs contract to FMAs;
  - activations are built from the hardware exp2, log2 and reciprocal with correction terms;
  - special values follow PyTorch.

  NOTES.md, "Fused epilogue activations", has the accuracy and the cost.
- **Shared kernels** (this directory): strided copy, LDS-tiled transpose, fixed-order split reduce and the
  three-bf16 TF32 split, which the engines launch around their main kernels.
- **Compilation and module loading:** `src/engines/kernel_ingestor_engine/JitkcKernelCode.cpp`.
  - A JIT compile runs in the jitkc worker, memoized by compile key and persisted in hipDNN's cache directory.
  - Each JIT code object is loaded once per process and device, and plans share the module. Modules unload at
    plugin teardown.
  - Prebuilt (AOT) objects use the kpack module cache.
- **Tolerances:** the integration harness grades every jitkc conv engine against hipDNN's references with the
  dynamic convolution tolerance (`dnn-providers/integration-tests/docs/tolerances.md`). The terms are keyed on
  each plan's declared numerical notes:
  - `WINOGRAD` (transform growth and internal rounding);
  - `FFT`;
  - `DOWN_CONVERT_INPUTS` (reduced-precision products).

  An engine without notes is graded at the plain tolerance of its data type.

## Determinism

Every jitkc conv engine is bitwise deterministic run to run on one device: no kernel uses atomics, and every split
reduction writes fp32 (or f64) partials to the workspace and sums them in a fixed order. The provider device tests
relaunch each plan over a scrambled workspace and compare bits. None of the engines carries the `NONDETERMINISTIC`
behavior note.

Bits can differ between devices. Several planners size their splits, parts or chunks from the device: the compute
unit count (implicit GEMM, explicit GEMM except Stream-K, direct, backward weights, group backward weights, group
VALU backward weights, depthwise VALU backward weights, narrow backward weights, Winograd backward weights, FFT
backward weights) or a workspace cap read from the environment (Winograd backward weights, FFT). A different split
count sums in a different order, so the same graph can round differently on two SKUs, on two partition modes of one
SKU, or under a different cap. Explicit GEMM's Stream-K plans are device-independent by design.

## Capability exceptions

The goal is that every engine supports TF32, tensors past 2 GiB, fused pointwise epilogues and determinism wherever
that makes sense. Where an engine does not, and that is a decision rather than open work, the reason is here.

| Engine | Capability | Reason |
|---|---|---|
| every backward-data and backward-weights engine | fusion | The shared epilogue (`JitkcConvEpilogue`) parses forward graphs only. A dw output followed by an activation is not a real pattern; dgrad + drelu is, but needs a `ConvolutionBwdPointwise` bundle and a backward parse across engines, not per-engine work. |
| `conv_depthwise_*`, `conv_group_valu_*`, `conv_fft_*`, `conv_naive_*` | TF32 | Vector ALU only (or bandwidth-bound): no matrix-core path to round operands for, so TF32 would only lose precision. |
| `conv_smallc_*`, `conv_stem_bwd` | TF32 | The HIP originals measured three-bf16 at 0.25-0.75x of exact fp32 MFMA on these few-channel shapes ([SMALLC](../smallc/DESIGN.md), [STEM_BWD](../stem_bwd/DESIGN.md)). |
| `conv_winograd_wrw`, `conv_winograd_nd_fwd` | TF32 | fp32 already runs on a matrix atom with exact fp32 products: the f32 MFMA atom (backward weights), gfx1250's 16x16x4 fp32 WMMA (dilated forward). |
| `conv_wrw_tf32` on gfx90a | TF32 | Not registered: three-bf16 never pays against gfx90a's fp32 MFMA ([WRW](../wrw/DESIGN.md)). |
| `conv_igemm_nchw_bwd_tf32` on CDNA | registration | Three-bf16 measured 0.05-0.74x of the best exact config on gfx90a, gfx942 and gfx950, so the engine admits only gfx11, gfx12 and gfx1250 and is registered only there. |
| `conv_group_fwd`, `conv_group_bwd` on gfx906, gfx103x, gfx1250 | f16 / bf16 | The matrix forms need MFMA or gfx11 / gfx12 WMMA, and the FMA form is fp32 only (LLVM on gfx942 cannot select its 16-bit code). 16-bit grouped graphs there go to `conv_group_valu_*` (every arch, every dtype). The registration stays `ALL`: fp32 serves on these arches. |
| `conv_smallc_fwd`, `conv_smallc_bwd` on gfx906, gfx103x | f16 / bf16 | No matrix atom, and the FMA kernel stages weights in fp32 and is fp32 only. 16-bit stems there go to the implicit GEMM's FMA configs, which ship all three dtypes. The registration stays `ALL`: fp32 serves on these arches. |
| every engine | cross-device bit identity | Split counts follow the device (see Determinism): run-to-run identity holds, identity across SKUs does not. A device-independent split count costs per engine and is done only where it was free (Stream-K). |

## Measurements

Performance figures in the design docs compare each jitkc engine with the hip kernel provider engine it ports:
- **Speedup:** HIP time divided by jitkc time, usage-weighted geomean over the real-model shapes of an internal
  corpus that the engine admits.
- **Engine level:** each side autotunes its own configurations.
- **Matched configuration:** the same configuration forced on both, which isolates code generation.

Comparisons with MIOpen name the MIOpen mode used.
