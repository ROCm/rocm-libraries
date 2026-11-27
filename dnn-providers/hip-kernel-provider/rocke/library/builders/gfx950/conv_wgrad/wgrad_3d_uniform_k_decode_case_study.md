<!--
Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
-->

# 3-D implicit-GEMM wgrad: the per-tile reduction decode — gfx950 case study

Why the fp32 / TF32 3-D (NDHWC) 3x3x3 implicit-GEMM wgrad kernels from the AOT
cache issued their MFMAs well below the atom rate on large-volume layers, and
what changed (`WgradConvSpec.uniform_k_decode`, tag `ukd`). Per
[`platform/AGENTS.md`](../../../../platform/AGENTS.md) §Compliance this
document records methodology, levers and qualitative outcomes only: no
latency, throughput or bandwidth figures appear here.

## Table of contents

- [What was investigated](#what-was-investigated)
- [The instrument](#the-instrument)
- [Finding 1: the K loop is VALU-bound on the address decode](#finding-1-the-k-loop-is-valu-bound-on-the-address-decode)
- [Finding 2: decode once per K tile](#finding-2-decode-once-per-k-tile)
- [Finding 3: the split-K tiles of one slice miss in L2](#finding-3-the-split-k-tiles-of-one-slice-miss-in-l2)
- [Finding 4: selection and split degree after the change](#finding-4-selection-and-split-degree-after-the-change)
- [Not taken](#not-taken)
- [Correctness gate](#correctness-gate)
- [Replay](#replay)

## What was investigated

The 3-D wgrad layers of the volumetric segmentation corpus (`K` = 32..128
output channels, `C` = 32..256, 3x3x3 filters, `Do*Ho*Wo` up to 160^3) are
GEMMs with a short M (`K`), a moderate N (`27*C`) and a very long reduction
(`N*Do*Ho*Wo`), run split-K from the cache's fp32 K-outer tiles
(`t32x192x16`, `t32x128x64`, `t64x192x32`, ...). The winners ran at a modest
fraction of the fp32 MFMA rate, and TF32 (BF16x3) at a much smaller fraction
of its own.

## The instrument

- `rocprofv3 --pmc` over `--run-from-cache --kernels-file <one label>
  --split-k <degree>`: `SQ_INSTS_VALU`, `SQ_INSTS_MFMA`, `SQ_INSTS_SALU`,
  `SQ_INSTS_LDS`, `SQ_LDS_BANK_CONFLICT`, `TCC_HIT_sum` / `TCC_MISS_sum`,
  `TCC_EA0_RDREQ_sum`, `TCP_TCC_READ_REQ_sum`, `SQ_WAVES`.
- The K loop's instruction mix from the cached binary: `llvm-objdump -d` and
  the instructions between the loop head and its backward branch.

## Finding 1: the K loop is VALU-bound on the address decode

Per K tile the `t32x192x16` K-outer loop issues 24 `v_mfma_f32_16x16x4_f32`
and, next to them, about fifty quarter-rate vector multiplies
(`v_mul_lo_u32`, `v_mul_hi_u32`, `v_mad_u64_u32`) out of roughly a hundred
VALU instructions. Every loaded row decodes its own reduction index
`k_wg = k0 + r` into `(n, do, ho, wo)` with three magic divisions, then forms
the dY offset, the X offset and X's `(di, hi, wi)` bounds from the digits. The
quarter-rate work alone takes longer per tile than the tile's MFMAs, so the
matrix core idles. LDS bank conflicts were zero (the fp32 K-outer tile), and
the L2 hit rate was low but the fabric traffic was far from its limit.

An earlier attempt decoded `k0` and the lane's column separately and added the
digits with three carries (a mixed-radix add). It removed the multiplies but
hoisted four digits and their dot products per loaded row; on the wide tiles
the register growth cost occupancy and spilled scalars, and it was dropped.

## Finding 2: decode once per K tile

A K tile is `tile_k` consecutive `k_wg`. When `Wo >= tile_k` the tile crosses
at most one output row, so every row of it lies either on `k0`'s output row
or on the next one. `uniform_k_decode` therefore decodes, once per tile and
on the scalar unit (`k0` is uniform):

- the digits of `k0`, `(n0, [do0,] ho0, wo0)`, and of the next row
  (`ho0 + 1`, carried into `do` and `n`);
- for each of the two rows, the dY and X offsets of its `wo = wo0` (row 0) or
  `wo = wo0 - Wo` (row 1) element, and X's scaled `(di, hi, wi)` bases.

A loaded row `r` picks its pair with one compare (`r >= Wo - wo0`) and adds a
loop-invariant lane term: `r * stride_wo + k_out` for dY,
`r * sW * stride_wi + tap` for X, `r * sW + xo`, `yo`, `zo` for the bounds,
each checked with one unsigned compare. Per loaded row the loop keeps a
compare and a few selects and adds; the quarter-rate multiplies are gone and
the VALU count per tile roughly halves, while the scalar work grows by a
fixed per-tile amount the scalar unit absorbs. The register footprint went
down, not up (the column decodes are the only hoisted state).

The binary is shape-generic but serves only `Wo >= tile_k`: a tile that
crosses two rows would need a second carry. `identity_supports_problem`
filters the cache by that rule, and the AOT grid builds a `ukd` twin of
every 3-D wgrad job next to the plain kernel, against a probe wide enough
for every `tile_k`. On the corpus all the large-volume layers satisfy it; the
small-volume layers (`Wo` of 12 or 16 under a wider K tile) keep the plain
kernel, and the ranking picks whichever is faster per problem.

The same tile geometry ran faster with the flag on every measured layer
where it applies, fp32 and TF32 alike, and the per-case winners after a
same-session re-sweep are `ukd` kernels on every large-volume layer. TF32
gains more than fp32: its BF16x3 MFMAs are short, so the address VALU was a
larger share of its loop.

## Finding 3: the split-K tiles of one slice miss in L2

With the decode fixed the L2 hit rate of the `K = 32` kernels stayed near zero:
almost every L1 miss went out to the fabric. The split-K grid is
`(N tiles, M tiles, groups * slices)`, and the hardware hands workgroups to
the eight XCDs round-robin in that launch order, so the nine N tiles of one K
slice -- which read the same dY rows and overlapping X rows -- run on
different XCDs, each with its own L2.

`xcd_tile_order` (tag `xcd`) remaps the flat launch id with the shared
`helpers.grid.xcd_remap(mode="contiguous")` so each XCD walks one contiguous
range of `(z, m, n)` tiles, and decodes the N tile, the M tile and `z` from
the remapped id. It is a pure permutation of the tiles. The L2 hit rate rose to
about one half and the fabric reads halved. The effect on time depends on how
close the kernel is to its fabric budget: modest on fp32, clearly positive on
TF32 (whose MFMA phase is short, so the loads are a larger share), and within
noise on the small-volume layers. The AOT grid's `ukd` twin therefore carries
both flags on gfx950; the plain kernel remains next to it for the ranking.

## Finding 4: selection and split degree after the change

With the decode cheap, the split-K two-stage register-prefetch loop (`pgr`)
moved ahead of the carried-offset loop on the `K = 32` fp32 layers, and the
`t64x192x32` / `t64x256x16` tiles stayed best for `K = 64`. A full probe of
every cached `ukd` geometry was too slow to finish on the heaviest layers
(tens of thousands of candidates at multi-millisecond launches); the seeded
geometry list was kept.

The split degree is a launch parameter resolved by the split-K planner. A
degree sweep of the winners showed fp32 within noise of the planner's pick,
but TF32 frequently better at a different degree (larger or smaller): the
planner's cost model was fitted before the decode change and on fp32-like
per-iteration costs. Refitting it on the `ukd` kernels is left open.

## Not taken

- **TF32 pre-split under the register-prefetch loop.** Letting the
  `prefetch_global_regs` loop store its tiles pre-split (and building TF32
  `pgr` jobs) gave winners on some `K = 32` / `K = 64` layers, but within
  noise of the carried-offset pre-split kernels; not added to the grid.
- **What still bounds TF32.** After the decode change the TF32 K loop is
  VALU-bound on the BF16x3 split itself: every X element is split on its LDS
  store once per CTA, and with `M = K = 32` each split element feeds only 32
  output rows, so the split costs more issue cycles than the three BF16
  MFMAs it feeds. Each X element is also split again by every filter tap's
  N tile. Splitting X and dY once in global memory (a pre-pass writing the
  `big` / `small` planes) and loading the planes directly is the remaining
  large lever; it needs a new operand path and is left open.

- **A 2-D twin.** The 2-D decode divides once less per row and the 2-D
  winners are mostly wide tiles that amortise it; on a sample of the heaviest
  2-D 3x3 layers the twin gained little or nothing. Small-channel stems (C = 3,
  7x7) gained clearly; a 2-D twin limited to small `cpg` is a candidate.

## Correctness gate

- `--verify` on every finalist of every sweep (fp32: sweep tolerance; TF32:
  max|err|/peak <= 1e-4).
- `test_conv_wgrad_correctness.py::TestConvWgradUniformKDecode`: row, plane
  and batch carries inside a tile, `Wo == tile_k`, stride 2, grouped, 2-D,
  the prefetch / register-prefetch / unroll_k loops and TF32 pre-split.
- `test_conv_wgrad_uniform_k_decode.py`: gates, refusals, the serving rule
  and the AOT twin (host only).
- Byte identity: parity configs 120-127 of the wgrad emitters (124 and 127
  are refusals both engines must agree on).

## Replay

```bash
# one cached kernel, its ukd twin, one problem
python -m benchmarks.common.reproduce_kernel <label> --out-dir <dir>
python -m benchmarks.common.benchmark_implicit_gemm_conv --run-from-cache <cache> \
  --arch gfx950 --dtype fp32 --miopen-file <case line> --kernels-file <labels> \
  --split-k <degree> --verify --timing staged
# counters
rocprofv3 --pmc SQ_INSTS_VALU SQ_INSTS_MFMA SQ_INSTS_SALU SQ_WAVES \
  --pmc TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum -d <out> -o p --output-format csv -- \
  python -m benchmarks.common.benchmark_implicit_gemm_conv ... --iters 3 --warmup 1
```
