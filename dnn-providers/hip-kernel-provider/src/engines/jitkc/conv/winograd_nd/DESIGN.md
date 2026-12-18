<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# WINOGRAD_ND: dilated Winograd F(2,3) on residue classes (`jitkc:conv_winograd_nd_fwd`)

The dated journal is [NOTES.md](NOTES.md). The index of every engine family is
[../common/ENGINES.md](../common/ENGINES.md). The undilated Winograd engines are [../winograd/DESIGN.md](../winograd/DESIGN.md).

## At a glance

| | |
|---|---|
| Serves | FLOAT forward 2-D 3x3 convolution, stride 1, dilation above 1 on at least one axis; groups (at most 4095), any padding (asymmetric), both conv modes |
| Layouts | any positive element strides for x, w and y (NCHW, NHWC, padded and mixed views); read in place, no staging |
| Arches | gfx1250 only (its exact-fp32 16x16x4 WMMA); compiled, not yet run on gfx1250 |
| Form | the output's dilation residue classes, F(2,3) inside each class's subgrid: no inserted filter zeros, no space-to-batch copy |
| Launches | filter (w -> U), then per chunk of tiles input (x -> V), main (the batched GEMM M = U V) and output (M -> y) |
| Kernel | `kernels/conv_winograd_nd/conv_winograd_nd_fwd.jitkc`; the filter and main stages are the winograd family's `k5.multipass`, the transforms its `k5.wino` |
| Workspace | U plus one chunk's V and M, f32, at most 256 MiB |
| Knobs | `gemm_bm` 64 / 128 (GEMM rows a workgroup; 64 columns, 16 deep), `chunk` 256 / 4096 (tiles a chunk launch; a plan choice) |
| Catalog | the original's four configs: `gemm_bm` x `chunk` |
| Fusion | forward pointwise chains at the output stage (the original takes none) |
| Precision | `WINOGRAD`, `WINOGRAD_TILE_4x4`: f32 transforms, exact fp32 products, f32 accumulation; deterministic |
| Large tensors | 64-bit offsets into x, y and the workspace; sizes i32 |

## Why it exists

Dilated 3x3 convolutions appear in segmentation and dense-prediction networks (atrous spatial pyramids, dilated
residual stages) and in some audio and video models. The undilated Winograd engines decline them, and the
general engines (implicit GEMM, direct) serve them with 9 products an output. Winograd F(2,3) needs 16 products for
4 outputs, 2.25x fewer multiplies, if the dilation does not break the tile structure. The hip kernel provider added
`CONV_WINOGRAD_ND_FWD` for gfx1250 together with its exact-fp32 WMMA; this engine is its jitkc port. It serves the
FLOAT class only, as the original does.

## How it works

A 3x3 filter with dilation d reads input rows `oh - pad + r d`, r = 0..2. Output rows with the same `oh % d` read only
input rows with the same `(oh - pad) % d`: each residue class of the output is an undilated convolution on a
subgrid of stride d. F(2,3) therefore runs inside a class on 2x2 output tiles whose outputs are d rows (and d columns)
apart, from a 4x4 input patch whose taps are d apart. The filter keeps its 3x3 taps: nothing is inserted, and the
transformed filter is the undilated one.

Per axis the classes that exist are `rh = min(d, P)` (P the output extent), each with `ceil(ceil(P / d) / 2)` tiles. A
tile index q along H splits into its class `q % rh` and its tile in the class `q / rh`; its first output row is
`q % rh + 2 d (q / rh)`. Tiles are numbered (image, row tile, column tile); `per = ath atw` tiles an image.

The four stages, with G groups and 16 Winograd positions:

1. **filter:** `U[g][p][o][i] = (G f G^T)[p]` for each (out, in) channel pair of the group, reflected for true
   convolution. Runs on every execute (the filter's contents may change at one address).
2. **input:** `V[g][p][c][t] = (B^T d B)[p]` for each tile t of the chunk; taps in the padding read 0.
3. **main:** `M[g][p] = U[g][p] V[g][p]`, one (K/G x C/G) by (C/G x tiles) GEMM per group and position.
4. **output:** `y = A^T m A` at the tile's four outputs inside y. An output whose window lies wholly in the
   padding along either axis is exactly 0, as a direct convolution gives it.

The input, main and output stages repeat per chunk of tiles, so V and M hold one chunk; U is computed once.

## Implementation design

**Kernel.** One kernel file, one descriptor, four launches through the `stage` knob (the engine overlays it on the
UKD's vector; the UKD's own kernel is `main`). The filter stage and the GEMM are `k5.multipass` from the winograd
family (`module_paths` names `../winograd/kernels/conv_winograd/modules`): its filter pass writes the original's U
layout, and its `gemm_stage_wmma` is the gfx1250 exact-fp32 GEMM (`catom` `wmma125`, the original's atom 5) with the
original's `gemm_bm` x 64 x 16 tiles, 256 threads as 8 waves. This kernel hands `k5.multipass` a knob table of its
own (F(2,3), forward, f32, `wmma125`). The input and output stages are this kernel's: a 64 x 4 block of tiles by
channels (tiles fastest), striding over channel blocks along grid y; each lane forms its tile's origin and its four
row and column offsets once and reuses them for every channel. The transforms are `k5.wino`'s (`input_tile`,
`output_tile`, `filter_tile` through `k5.multipass`), built under LLVM's contract flag as the original's
HIPRTC compile (`-ffp-contract=fast-honor-pragmas`).

**Parameters.** Sizes are i32 (N, C, K, G, H, W, P, Q, padding, dilation, the chunk's n0, r0 and tiles); tensor
strides are i64. The residue tiling (`rh`, `rw`, `atw`, `per`) is a set of descriptor lets the host evaluates when it
packs the arguments, so the planner sets only the chunk. Offsets into x, y, U, V and M are 64-bit products of 32-bit
values. The GEMM indexes within one (group, position) matrix in 32 bits.

**Planner** (`JitkcConvWinogradNd.cpp`, `winogradNdPlan`):

- tiles a chunk: `min(total tiles, chunk, what fits)`, where U plus one chunk's V and M fit the original's 256 MiB
  limit (U, V and M each start on a 256-byte boundary);
- launches: filter, then for each chunk input, main and output with `n0 = first / per`, `r0 = first % per`, `tiles`;
- at most 1024 chunks (3,073 launches); a problem that needs more is declined by that config and served by the
  4096-tile one.

**Applicability.** The engine gates gfx1250, 2-D, FLOAT, 3x3, stride 1, a dilation above 1, at most 4095 groups
(the GEMM's grid z is 16 a group) and channel counts below 2^31 - 128. The descriptor adds the kernel's own limits:
the GEMM's row blocks (65535), its 32-bit matrix indexes, the filter pass's 32-bit grid-stride index, the input reach
in i32, and the tile numbering in i32.

### Differences from the original

- **Overlapping input views are served.** The original proves every view (x, w, y) free of overlapping elements.
  The kernels only read x and w, so the port admits overlapping read-only views; the shared parse refuses a written
  y with overlapping elements.
- **Chunks are launches of a fixed plan.** The original loops over chunks at launch time. jitkc plans are fixed lists
  of launches prepared at plan build, so each chunk is three launches, and the plan is capped at 1024 chunks.
- **Transform blocks** are 64 tiles x 4 channels with a grid-stride loop over channel blocks (the original: one
  flat grid-stride index over channel x tile in 64 bits). Every index stays 32-bit; the tile decomposition runs once
  a lane, not once an element.
- **The chunk's first tile** is (n0, r0), image and tile in the image, so the kernels never divide a 64-bit index.
- **Tile counts are descriptor lets**, not host-set arguments.
- `gemm_bn` and `gemm_bk` (64 and 16 in every original config) are constants of the kernel, not knobs.

## Fusion

`jitkc:conv_winograd_nd_fwd` takes a forward convolution followed by a chain of pointwise nodes (the shared conv
epilogue). The output stage applies it at hook `y` on (n, k, z, p, q), in i64, to each output's fp32 value before
the store, including the exact zeros of windows wholly in the padding. Each chunk's output launch writes final y
values for its own tiles at absolute image and output coordinates, so every output launch is an epilogue launch
(`ConvPlan::epilogueLaunches`); the filter, input and GEMM launches stay unfused. With no fusion request the hook
emits nothing. The original takes no fused epilogue. Compile-verified on gfx1250 (the fused output stage: 59 VGPRs
against 56, no spills); not yet run on hardware.

## Strengths and weaknesses

- **Strength:** 2.25x fewer multiplies than a direct or implicit-GEMM form at every dilation, with the GEMM on the
  exact-fp32 matrix atom; no padding of the filter with zeros and no copy of the input into subgrids.
- **Weakness:** four launches and a round trip of V and M through memory per chunk (the multipass shape). Small
  channel counts leave the GEMM thin; the transforms are memory-bound.
- **Weakness:** dilations past the output extent leave one tile per class with three quarters of its outputs past
  the edge (the classes are as many as the outputs).

## Numerical precision

- Notes: `WINOGRAD`, `WINOGRAD_TILE_4x4`. Winograd's rounding error scales with the magnitude of the tile (the sum of
  |products| over the outputs one dilated step away), not with the output alone; an infinity in a tile poisons its
  neighbours (infinity times a structural zero is NaN). These are what the notes declare.
- Transforms in f32 with contraction (as the original); the GEMM's products are exact fp32 (16x16x4 WMMA, no TF32
  rounding); accumulation f32 in a fixed order. No TF32 anywhere: the engine is exact-fp32 in the operands.
- An output whose window lies wholly in the padding is exactly 0.
- Deterministic: no atomics, fixed-order sums.
- Tolerance in the tests: the original's, 1e-5 x the tile's sum of |products| plus two f32 epsilons of the value.

## Comparison with MIOpen

MIOpen's Winograd solvers checked here (`ConvBinWinograd3x3U`, `ConvBinWinogradRxS` and the `conv_winoRxS.cpp`
family) admit dilation 1 only (SOURCED: their `IsApplicable`). MIOpen serves dilated 3x3 convolutions with its
implicit-GEMM, direct and naive solvers. The jitkc engines against which this one competes are the implicit GEMM
(`../igemm`) and the naive floor.

## Prior art considered

- Winograd minimal filtering, F(2,3): A. Lavin, S. Gray, "Fast Algorithms for Convolutional Neural Networks", CVPR
  2016, arXiv:1509.09308 (the transforms B^T, G, A^T).
- Residue classes of a dilated convolution: the hip kernel provider's `CONV_WINOGRAD_ND_FWD` (`ConvWinogradNd.cpp`,
  `ConvWinogradNdProblem.cpp`; hipdnn-conv branch, commit 4f0809f0ab9), which this engine ports. The same
  decomposition underlies the space-to-batch form of atrous convolution (TensorFlow's `SpaceToBatchND` around an
  undilated convolution), which materializes the subgrids; the residue tiling here reads them in place.
- The winograd family's multipass form (`../winograd/DESIGN.md`) for the filter pass, the GEMM and the transforms.

## Status and measurements

- Compiled for gfx1250 (LLVM in TheRock 10.3.0a20261121): every stage of every catalog vector, no scratch, no
  spills. Filter 61 VGPRs, input 62, main 56 (`gemm_bm` 64, 8,704 bytes of LDS) or 97 (128, 12,800 bytes), output 56;
  68 SGPRs each.
- No gfx1250 hardware run yet: numerics are checked by the CPU reference of the run spec (the four stage references
  chained reproduce a direct convolution) and await the emulator and hardware runs of the tests below.
- No timing yet: the engine ranks after the provider's other forward conv engines and before the naive floor.

## Next steps and deferred ideas

1. Run the kernel-tree test, the stage cases and the GPU gtest on gfx1250 (emulator, then hardware).
2. Measure against the implicit GEMM on the dilated 3x3 class of the internal real-model corpus; then decide the
   order rule and whether `chunk` earns its place (ablate 256 against 4096; derive it from the cache size if one
   value wins by class).
3. A device-side chunk loop (one launch a stage) if host preparation of long plans shows in plan-build time.
4. F(4,3) on residue classes (fewer multiplies, larger tiles), if the f32 error allows it at the corpus' depths.

## Tests

- Host: `src/tests/engines/jitkc/conv/winograd_nd/TestJitkcConvWinogradNd.cpp`: accepted graphs, one
  mutation-checked refusal per gated field, the planner (every output written once across residue classes and
  chunks; the workspace; the limit; the chunk cap; overflow), the kernel matcher against the descriptor, the score,
  the order.
- Device (gfx1250): `src/tests/engines/jitkc/conv/winograd_nd/TestGpuJitkcConvWinogradNd.cpp`, the original's cases
  through the engine's prepare and launch against an FP64 direct convolution, with rebinding and bitwise relaunch.
- Kernel tree: `src/tests/engines/jitkc/conv/winograd_nd/kernels/test_conv_winograd_nd.cpp` (every catalog vector,
  stage by stage, chunks of the vector's size and of 37 tiles, a case past element 2^31, and a fused chain on the
  output stage in chunks that start inside an image);
  `kernels/conv_winograd_nd/conv_winograd_nd_fwd.cases.json` with the run spec `conv_winograd_nd_fwd.run.py`: each
  stage alone against its f64 reference (`jitkc-tools run`, gfx1250 only).
