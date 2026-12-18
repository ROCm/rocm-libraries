# conv_winograd_nd notes

Design (algorithm, knobs, planner, precision, status): [DESIGN.md](DESIGN.md). This file is the dated journal.

## Scope and members

- Operation: FLOAT forward 2-D 3x3 convolution, stride 1, dilation above 1 on at least one axis, groups, any padding,
  both conv modes, any positive element strides; Winograd F(2,3) on the output's dilation residue classes.
- Member kernels: `src/engines/jitkc/conv/winograd_nd/kernels/conv_winograd_nd/conv_winograd_nd_fwd.jitkc` with its
  descriptor
  `conv_winograd_nd_fwd.jitkcd.json` (four stages through the `stage` knob), the run spec `conv_winograd_nd_fwd.run.py`
  and its cases. hipDNN engine `jitkc:conv_winograd_nd_fwd` (JIT only). Modules from the winograd family:
  `k5.multipass` (filter stage, exact-fp32 WMMA GEMM) and `k5.wino` (transforms), in
  `src/engines/jitkc/conv/winograd/kernels/conv_winograd/modules/k5/`.
- Targets: gfx1250 only (compiled; no hardware or emulator run yet).
- KB pages relied on: `kb/language/descriptor.md` (lets marked for the kernel, applicability), `kb/language/pitfalls.md`
  (rows 6, 29, 40), `kb/gpu/gfx1250.md` (the f32 WMMA layout `k5.multipass` uses), `kb/policy/testing.md` (run specs).
- Source ported: the hip kernel provider's `ConvWinogradNd.cpp`, `ConvWinogradNdArgs.h`, `ConvWinogradNdProblem.cpp`,
  `ConvWinogradNdNative.cpp`, tests `TestConvWinogradNdProblem.cpp` and `TestGpuConvWinogradNd.cpp` (hipdnn-conv
  branch, commit 4f0809f0ab9).

## Findings

- Residue tiling: tile q along an axis with dilation d and output extent P lies in class `q % min(d, P)` and starts
  at output `q % min(d, P) + 2 d (q / min(d, P))`; `min(d, P) ceil(ceil(P / d) / 2)` tiles cover the axis with every
  output written once, including dilations past the extent (classes with one output) and asymmetric padding. Scope:
  F(2,3), any d >= 1. VERIFIED(CPU: the run spec's four stage references chained over chunks of 3 to 256 tiles
  reproduce an f64 direct convolution to 3e-15 on NCHW and NHWC, both modes, dilations 2 x 4, 6 x 12, 4 x 1 and
  24 x 36; host gtest `ResidueClassesAndChunksWriteEveryOutputOnce` for the planner). Evidence: journal 2026-12-08.
- Every stage of the catalog compiles on gfx1250 with no scratch and no spills: filter 61 VGPRs, input 62, main 56
  (`gemm_bm` 64) / 97 (128), output 56; 68 SGPRs. Scope: gfx1250, LLVM of TheRock 10.3.0a20261121.
  VERIFIED(compile resources, `jitkc compile` metadata). Evidence: journal 2026-12-08.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| F(2,3) on dilation residue classes | 16 products for 4 outputs (2.25x fewer than direct); V and M round trip a chunk | 3x3, stride 1, any dilation | `conv_winograd_nd_fwd.jitkc` | shipped (compiled) | hip kernel provider CONV_WINOGRAD_ND_FWD; Lavin and Gray, CVPR 2016, arXiv:1509.09308 |
| Exact-fp32 WMMA batched GEMM | 16x16x4 f32 atoms, `gemm_bm` x 64 x 16 tiles, LDS-staged | gfx1250 | `k5.multipass` `gemm_stage_wmma` (catom `wmma125`) | shipped (compiled) | the winograd family (`../winograd/DESIGN.md`) |
| Chunked V / M | U once; V and M sized for one chunk of tiles, within 256 MiB | every problem | planner, knob `chunk` | shipped | the original's chunk_tiles |
| Space-to-batch | copies each class's subgrid, then an undilated convolution | any dilation | not implemented | rejected (copies the input; the residue tiling reads it in place) | TensorFlow `SpaceToBatchND` |

## Decision journal

### 2026-12-08  Port CONV_WINOGRAD_ND_FWD onto the winograd family's modules  [keep]
- Hypothesis: the original's four kernels port with no new GEMM or transform code: `k5.multipass` already has the
  original's U layout, filter pass and the gfx1250 exact-fp32 GEMM (`catom` `wmma125`), and `k5.wino` the F(2,3)
  transforms in the original's operation order; only the residue-class input and output stages are new.
- Source: the original (`ConvWinogradNd.cpp`: `ConvWinogradNdFilter` is `k5FilterTile<2>` over the same U layout,
  `ConvWinogradNdGemm` is `k5GemmWmma`); `../winograd/kernels/conv_winograd/modules/k5/multipass.lua` header.
- Bound: not measured (no gfx1250 hardware).
- Scope: gfx1250, f32.
- Before: no engine.
- Change: the descriptor's `module_paths` names the winograd family's module directory; the kernel hands
  `k5.multipass` a knob table of its own (F(2,3), forward, f32, `wmma125`, `gemm_bm` x 64 x 16) for the filter and
  main stages and adds the input and output stages (64 tiles x 4 channels a block, tile origin and row / column
  offsets once a lane, a grid-stride loop over channel blocks). Residue tiling as descriptor lets marked for the
  kernel (`rh`, `rw`, `atw`, `per`); the chunk's first tile as (n0, r0), so no 64-bit division.
- After: every stage of the four catalog vectors compiles for gfx1250 with no scratch or spills (resources in
  Findings); the CPU chain of the run spec's stage references reproduces a direct convolution.
- Decision: keep.
- Follow-ups: hardware or emulator runs of the kernel-tree test, the stage cases and the GPU gtest; measure against
  the implicit GEMM on the dilated 3x3 class; ablate `chunk`.
- KB used: `kb/language/descriptor.md` (lets), `kb/language/pitfalls.md` rows 6 and 29 (`//` on jkl numbers; locals
  that shadow params: this kernel's params include `x`, `w`, `y`, `u`, `v`, `H`, `W`, `P`, `Q`, `K`).

### 2026-12-08  Chunks as launches of a fixed plan, capped at 1024  [keep]
- Hypothesis: the original's launch-time chunk loop maps onto jitkc's fixed launch lists (one input, main and output
  launch a chunk), and a cap on the chunk count keeps match and prepare cheap without losing coverage, because the
  4096-tile config needs 16x fewer chunks than the 256-tile one.
- Source: model reasoning: every launch of a plan is checked at kernel match (`checkPlanLaunches`, a descriptor
  check a launch) and prepared at plan build (`JitkcConvEngine.hpp`).
- Bound: launch (host preparation).
- Scope: every problem; the cap binds the 256-tile configs past 262,144 tiles (about 1M outputs per channel).
- Before: n/a.
- Change: `WINOGRAD_ND_MAX_CHUNKS` 1024 in `winogradNdPlan`.
- After: host gtest `TheChunkCapDeclinesOnlyTheSmallChunk`.
- Decision: keep until plan-build cost is measured; the alternative is a device-side chunk loop (DESIGN.md, next
  steps).
- KB used: none (the engine template's contract).

### 2026-12-08  Overlapping read-only views  [keep]
- Hypothesis: the original's proof that every view is free of overlapping elements is needed only for the written
  tensor; overlapping x or w is read-only and safe.
- Source: the original's `safeView` (`ConvWinogradNdProblem.cpp`); the shared parse's written-tensor check
  (`common/JitkcConvProblem.cpp`).
- Scope: every problem.
- Change: no view proof in the engine; the shared parse refuses an overlapping y.
- After: host gtest `PaddedAndMixedViewsAndAnOverlappingInput` (overlapping x admitted, overlapping y refused).
- Decision: keep (a divergence from the original, in DESIGN.md).
- KB used: none.

### 2026-12-08  Stage-level cases through a kernel run spec  [keep]
- Hypothesis: `jitkc-tools run` runs one launch, so a four-launch engine has no conv operation to bind; a kernel run
  spec whose reference computes the stage the `stage` knob names (and returns the other tensors unchanged) checks
  each transform and the GEMM on its own, with every pointer param in-out.
- Source: `B/tools/jitkc_run/spec.py` (kernel run specs); the winograd family has no cases for the same reason.
- Scope: gfx1250 (cases carry `wmma_layout` gfx1250 and skip elsewhere).
- Change: `conv_winograd_nd_fwd.run.py` and 19 cases (filter, input, main, output; NCHW and NHWC strides through
  the problem; chunks inside an image; dilations past the image; asymmetric padding; one axis dilated). `y` is not
  `writeonly` so that a stage that does not write it compares unchanged; `jitkc_conv_run_dry` also tries gfx1250.
- After: the references chain to a direct convolution on the CPU (Findings). Not run through `jitkc-tools run`
  locally: the provided jitkc build has no `libjitkc.so`.
- Decision: keep.
- KB used: `kb/policy/testing.md` (run files, `jitkc-tools run`).

### 2026-12-11  forward fusion at the output stage  [decided]
- Hook `y` (n, k, z, p, q) in i64 on each output before its store, including the exact zeros of windows wholly in
  the padding; every chunk's output launch is an epilogue launch (absolute image and output coordinates). The
  original takes no fused epilogue; this is new work.
- Compile-verified on gfx1250: output stage 56 to 59 VGPRs fused (bias + strided residual + relu), no spills;
  unfused objects unchanged. The kernel tree runs a fused chain in chunks of 37 tiles; not yet run on hardware.
