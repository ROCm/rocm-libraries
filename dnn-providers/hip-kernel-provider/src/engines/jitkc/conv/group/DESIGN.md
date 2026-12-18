<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# CONV_GROUP (K4) in jitkc: grouped convolution on block-diagonal matrix-core tiles

> Engines: `jitkc:conv_group_fwd`, `jitkc:conv_group_bwd`, `jitkc:conv_group_fwd_tf32`, `jitkc:conv_group_bwd_tf32`,
> `jitkc:conv_group_wrw`, `jitkc:conv_group_wrw_tf32` · Kernels: `src/engines/jitkc/conv/group/kernels/conv_group/conv_group.jitkc` (fwd / bwd, knob `dir`),
> `conv_group_expand.jitkc` (filter expansion), `src/engines/jitkc/conv/group/kernels/conv_group_wrw/conv_group_wrw.jitkc` (wrw, knob `math`) · Descriptors:
> `conv_group_{fwd,bwd,fwd_tf32,bwd_tf32}.jitkcd.json`, `conv_group_wrw{,_tf32}.jitkcd.json` · Planner:
> `src/engines/jitkc/conv/group/JitkcConvGroup.{hpp,cpp}` · Port of the hip kernel provider's
> `CONV_GROUP_*` engines (`conv/docs/engines/GROUP.md`, base 59049d015af). Journal: [NOTES.md](NOTES.md).

## At a glance
- **What:** a direct convolution in which each 16-channel block multiplies on a 16x16 matrix-core atom against the
  block-diagonal expansion of its groups' filters, so one multiply serves 16 / (C/g) whole groups. The input halo is
  staged once in LDS (`halo`, `wide`), or the band's input rows stream through LDS once each while the filter stays
  in registers (`rows`). Backward weights keeps the diagonal blocks of the same products and reduces fp32 partials
  in a fixed order.
- **Covers:** fwd, bwd-data, wrw. fp32, fp16 and bf16, plus three-bf16 fp32 sibling engines for wide groups
  (`conv_group_fwd_tf32` / `_bwd_tf32` / `_wrw_tf32`). Channels-last activations, or packed channels-first read in
  place (`cf`); other layouts are staged. Filters 3x3 and 3x3x3 (1x3x3 runs as 2-D); 2-D and 3-D; unit dilation; any padding; both
  convolution modes.
- **Groups:** small groups of 2, 4, 8 or 16 channels with C a multiple of 16; wide groups of 17 to 64 channels a
  group (a multiple of 8) in fwd/bwd; wrw small groups and wide groups of 17 to 32 channels (MFMA only).
- **Strides:** row stride equals column stride, 1 or 2 per config. Forward takes any depth stride; backward data
  strides 1 or 2 on every axis, run by stride phases or phase-fused (`pf`); wrw row/column stride 1 or 2 and any
  depth stride.
- **Large tensors:** element offsets are 64-bit from the image base; the grid is a flattened 64-bit block id. The
  kernel-tree tests run every form on a tensor of more than 2^31 elements.
- **Arches:** MFMA 16x16x16 f16/bf16 and 16x16x4 f32 on gfx908 to gfx950 (gfx908's bf16 runs its own 16x16x8
  atom); WMMA on gfx11 and gfx12 (16-bit only); an fp32 FMA form on every arch, gfx906 included. The fwd/bwd TF32
  engines ship where their bf16 atoms run (gfx90a, gfx942, gfx950, gfx11, gfx12); the wrw TF32 engine ships on
  gfx90a, gfx942 and gfx950 only, because the wrw wide form is MFMA-only.
- **Instances (shipped configs, union over gfx90a / 908 / 942 / 950 / 1100 / 1201):** fwd 541, bwd 1253, fwd TF32 48,
  bwd TF32 60, wrw 278, wrw TF32 24 (12 wide tiles x 2 stride classes on each of gfx90a / 942 / 950). The atom is
  the target's, so one catalog entry serves every arch; per-arch register bounds remove the configs that would spill
  there.
- **Status:** correct on gfx942, gfx1201, gfx908 and gfx90a (kernel trees, provider device tests, engine-pinned
  integration suites). Against the HIP engine (usage-weighted, internal real-model corpus): gfx942 fwd 1.09x,
  bwd 1.08x, wrw 0.78x; gfx1201 fwd 0.93x, bwd 0.94x, wrw 0.83x. `conv_group_wrw_tf32` has not yet been run on a GPU:
  its correctness and performance come from the next integration run.

## Why it exists
- In a grouped convolution with C/g of 2 to 16, an implicit GEMM per group has a reduction of C/g x taps and an N of
  K/g. The matrix tile is mostly empty, and each load reads a 4- to 32-byte channel slice.
- Expanding a 16-channel block's filters into a block-diagonal 16x16 matrix turns 16 / cg groups into one
  dense-shaped multiply. The off-diagonal zeros cost less than the wasted tile and the narrow loads.
- Backward weights uses the same block-diagonal products, so per-group GEMMs are not needed there either.

## How it works
Forward, per output plane and per depth tap:

```
stage halo[(TH-1)*st + R][(TW-1)*st + S][16*CB (+pad)]       # once per depth tap, in LDS
for each wave item (output row, channel block):
  for each tap (r, s):
    A = halo fragment: 16 output columns x 16 channels       # from LDS
    B = expanded filter of this block and tap: 16 x 16       # block-diagonal, zero off-group
    acc[item][frag] += A x B                                 # 16x16 atom
store acc (fp32 -> T)
```

- **Filter expansion** (`conv_group_expand`, an auxiliary launch). Writes each phase's expanded filter into the
  workspace: block-diagonal `[block][tap][16][16]` for small groups, dense per group padded to `nbi` blocks each way
  for wide groups. True convolution reflects the filter; backward data also swaps the K/C roles.
- **Backward data.** dy is gathered into dx with the filter rotated. At stride 2 the work splits by stride phase:
  dx[st·j + p] sums the ceil(F/st) compact taps that reach phase p, one launch per phase with its own padding and
  expanded filter. With `pf` (row/column stride 2), one launch per depth phase runs all four row/column phases from
  one staged dy halo into an LDS output tile. A strided phase's compact taps past the filter are skipped by a
  per-tap uniform branch on the plan's `LIVE` mask. At unit stride in every dimension every compact tap is a filter
  tap, so the `halo` and `wide` forms drop that branch and the filter loads of successive taps stay in flight
  together, as in forward (`rows` and `fma` keep it: their filter is not loaded a tap at a time, and dropping it
  only grew their registers).
- **Backward weights.** Per 16-channel block, D[k][c] += dy[k][q] · x[c][q + tap], keeping the cg x cg diagonal
  blocks. A workgroup owns `cb` blocks, one depth tap and a split's run of `th` x `tw` dy tiles; the tile's positions
  are flattened into the atom's k-steps. Partials `[split][g][k][c][tap]` go to an fp32 workspace and
  `conv_split_reduce` adds them in a fixed order into dw; at one split the workgroups write dw directly.
- **FMA form (fp32).** Same grid and halo, multiplying only the group's own inputs (no block-diagonal zeros).

## Implementation design
- **Forms** (`form` knob, one jkl kernel file per direction family):

  | Form | Origin (HIP) | Shape of the work |
  |---|---|---|
  | `halo` | `k4ConvMma` (+ `pf`: `k4ConvMmaPhased`) | 4 waves, TH x 16·WP x CB blocks of one plane; halo in LDS per depth tap (16-byte pixel pad; stride-2 columns de-interleaved); B fragments of the expanded filter from global; `cf` gathers channels-first in place and parks the output tile in LDS |
  | `rows` | `k4ConvMmaRows` | CB waves, one block each (wide: `nbi` blocks a group, whole groups a workgroup); the band's filter in registers; input rows double-buffered in LDS with `rs` rows in flight; a ring of R accumulator rows; per-row buffer records |
  | `wide` | `k4ConvMmaWide` (+ `pf`, + `math` 1) | 16 < cg <= 64, group padded to `nbi` blocks; `nbo` output blocks a workgroup; `cf` |
  | `fma` | `k4ConvFma` | fp32 only, 256 threads, channels-a-group baked (`cg`), `oc` output channels and `px` columns a thread |
  | wrw `mma` / `wide` / `fma` | `k4WrwMma` / `k4WrwMmaWide` / `k4WrwFma` | see Backward weights; `tw` tile columns |
  | wrw `wide` + `math` 1 | none (new in the port) | the wrw TF32 sibling: the `wide` form on the bf16 atom over three bf16 parts of x and dy |

- **Planner** (`JitkcConvGroup.cpp`). `groupAdmits` gates the graph (C == K, groups of the sizes above, unit
  dilation, equal row/column stride, backward data stride <= 2, filter 3x3 / 3x3x3). `groupPlan` builds the launch
  list: staging in (`conv_transpose` / `conv_copy_strided`) unless the activation is channels-last or `cf`, one
  `conv_group_expand` per phase, `conv_tf32_split` for the three-bf16 engines, the gathers (per phase or
  phase-fused), staging out. The workspace is one region per role, carved by the shared plan code. `groupWrwPlan`
  sizes the splits to whole rounds of workgroups over the device's dispatch units (`WRW_BLOCKS_PER_UNIT` = 4
  workgroups a unit, at least 4 tiles a split, partials capped at 1 GiB) and adds `conv_split_reduce` (alpha 1,
  beta 0) at the original's split groups (`groupWrwReduceGroups`: the split count rounded up to a power of two, at
  most 16). G lane groups share each partial row: group j adds splits j, j + G, ... and the groups add in group
  order through LDS, the original `k4WrwReduce`'s association, so the reduce spreads over G times the workgroups.
  - The original's `bpu` is a catalog knob (4, 8 or 16 a tile, one compiled kernel) that autotune picks. Here it is
    one plan value with no knob: 4, the original's most frequent autotune winner (gfx942: 19 of 29 2-D shapes and
    9 of 25 3-D; gfx1201 2-D mostly 4). At 4 the partials and the reduce's loads are half those at 8.
- **wrw TF32 sibling** (`conv_group_wrw_tf32`; `groupWrwTf32Admits`, `groupWrwTf32Plan`). It reuses the wrw kernel
  with knob `math` 1: x and dy are bf16 and dw is f32. It follows the non-grouped `conv_wrw_tf32`:
  - `conv_tf32_split` first writes x as `[hi | hi' | lo]` and dy as `[hi | lo | hi']` (patterns 24 and 36), each
    part the graph's N packed images, image-outermost, into workspace regions `xs` and `ys`.
  - The wrw kernel then reads the parts as 3N images. Its sum over images adds hi·hi + hi'·lo + lo·hi' into the same
    fp32 accumulators, so the kernel's multiply, tile, split and reduce code is unchanged.
  - The rest of the plan is `groupWrwPlan` on the 3N-image problem: the split count planned for three times the
    tiles, the fp32 partials and the fixed-order reduce, or dw written directly at one split.
  - The graph gate is `groupWrwAdmits` plus three checks: an fp32 graph; wide groups only (17-32 channels, as the
    fwd/bwd siblings, which measured small groups slower than exact fp32); and 3N within 32 bits (N is an `i32`
    argument).
  - The catalog is the fp32 engine's 12 wide tiles. gfx908 is excluded, as for the fwd/bwd siblings, whose arch
    set follows the original's `threeBf16Pays` (gfx90a, gfx942, gfx950, gfx11, gfx12).
  - Resources (`jitkc compile` of every catalog vector, both strides): gfx90a, gfx942 and gfx950 have no VGPR
    spills and no scratch. The stride-2 and channels-first tiles spill up to 28 SGPRs to VGPR lanes on gfx90a /
    gfx942 (up to 6 on gfx950), the same as the fp32 engine's bf16 wide tiles; the descriptor defaults spill none.
- **Kernel matcher.** A UKD matches when its `dtype` metadata is the graph's, its baked filter / stride / depth-stride
  classes are the graph's, the descriptor's applicability holds (channel tiling, wide groups of exactly `nbi`
  blocks for `rows`, launch and 64-bit limits) and every launch of its plan passes the descriptor constraints.
- **Descriptor constraints (register model).** Beyond the original's LDS and tile checks:
  - `rows`: `rowsregs` = accumulators + the band's filter fragments + rows in flight, in VGPRs a lane, with gfx11's
    WMMA operands counted twice. Wave32: <= 216. Wave64: 64·(acc + filt/2 + rows) <= 31 · (512 / max(1, cb·64/256)),
    the registers a lane has at the workgroup's waves a SIMD. Fitted on compile sweeps of every rows config so that
    no spill-free config is dropped on any swept target (gfx942, gfx1100, gfx1201). On gfx942 no kept config spills;
    on wave32 the configs kept beside the spill-free ones spill at most 8 VGPRs on gfx1201 and up to 85 on gfx1100
    (33 configs, kept pending gfx1100 measurements).
  - `wide` on gfx11: accumulators <= 64 VGPRs.
  - `fma`: fp32 only (the catalog ships fp32; gfx942's LLVM cannot select the 16-bit fma code).
- **Codegen measures.**
  - The wrw chunk loop's trip count is hidden from LLVM (`jitkc.opaque`) so it stays a device loop; a constant trip
    count was unrolled in full with every chunk's addresses live. The fwd / bwd non-finite tap loop is kept rolled
    with `{unroll = 1}` and its count known on wave64 (up to 10% fewer instructions, same registers), opaque on
    wave32.
  - Staging: the wrw matrix forms on wave64 load a tile's units in one batch before the barrier while they fit 48
    VGPRs (6 units of 16-bit channels-first, 12 of the other classes: every shipped gfx942 tile but three 16-bit
    channels-first ones); larger tiles, wave32 and the fma form stage in rounds (4 units a thread, 2
    channels-first). fwd/bwd halos stage in rounds on wave32 only. On gfx942 the batch changes no shipped config's
    occupancy (VGPR medians 84-117 -> 102-148, no spills); the original holds every unit too (138-227 VGPRs).
  - Channels-first wide groups test the group edge once a unit (cg is a multiple of 8, so a unit is wholly inside
    or past it) and step one address a channel apart, instead of a clamped address and select per element.
  - A scheduling fence (`std.sched.fence`) after each filter tap in the wide form on wave32 and in the wrw multiply on
    gfx11, so one tap's fragments are in flight at a time.
  - wrw fragments on gfx950 (16-bit atoms of 4 or 8 positions a lane) use the transpose read `ds_read_b64_tr_b16`
    (`std.lds.read_tr16`), as the original's `K4WrwFrag`: in each 16-lane group, source lane s addresses the 4
    channels 4 (s % 4) .. of the group's position s / 4, and the read hands lane j channel j at the 4 positions, so
    a fragment is KPL / 4 reads instead of KPL element reads and their packing. Every lane supplies its own address:
    chunks spanning rows and the zero pixel work unchanged. Other targets and fp32 keep element reads. On the gfx950
    16-bit wide tile (8 x 8 positions, 2 x 2 blocks) a 2-chunk loop step is 22 transpose reads, as the original's,
    and the kernel takes 126-128 VGPRs (occupancy 4, the original's); element reads need 4x the reads plus a
    `v_perm` a pair and one VGPR past the 128 of occupancy 4.
  - wrw epilogue: a (k, c) pair's taps are stored together. The tap coordinates come from the compile-time tap and
    one uniform select under true convolution (the reflected tap is (FT - 1 - ft, R - 1 - r, S - 1 - s)), each tap's
    dw or partial offset is a uniform value formed once a workgroup, and the one-split / partial choice is one
    uniform branch a pair. Per element the store is one add to its pair's row, with no tap division or 64-bit
    stride product an element (72 elements a lane on the wide tile). gfx950 wide tile: 2,477 instructions (SALU
    1,016); the original 2,779 (SALU 1,385). The epilogue runs once a workgroup, and the planner's 4 workgroups a
    unit give each only a few tiles on small grouped layers, so its length weighs on a workgroup's time there.
- **Catalog knobs:**

  | Knob | Meaning |
  |---|---|
  | `dir`, `dtype`, `form` | direction (fwd / bwd kernel file), element type, form |
  | `t`, `r`, `s`, `stride` (bwd: `dstride`, `pf`) | compile-time filter and stride classes; phase fusion |
  | `th`, `wp`, `cb` | output rows, 16-column fragments, channel blocks |
  | `cf` | channels-first in place |
  | `nbi`, `nbo` | wide groups' blocks a group and output blocks a workgroup |
  | `rs` | rows form: input rows in flight (0 otherwise) |
  | `cg`, `oc`, `px` | fma: channels a group, output channels and columns a thread |
  | `math` | 1 for three-bf16 (TF32 engines) |
  | wrw: `tw`, `nbi`, `nbo`, `cg`, `px` | tile columns; wide and fma tiles |

  The tile lists are the original's (its per-target bench winners); replacing them with a rule over a stated domain
  is an open catalog decision. The original's `bpu` wrw variants collapse to one config with the split target in
  the planner (4 workgroups a unit). Shapes are runtime values.

## Fusion
`conv_group_fwd` and `conv_group_fwd_tf32` declare a forward epilogue (`fusion.epilogues`, `y` at the f32 accumulator,
coordinates n, k, z, p, q): the fused pointwise chain applies before the single rounding in every store path. When the
output is staged (channels-first y without `cf`), the epilogue runs in the gather, before the copy-out (the plan's
`epilogueLaunch`). Backward data and backward weights decline fused graphs. The cost of fusion has not been measured
on the port.

## Strengths and weaknesses
- **gfx942, against the HIP engine** (internal real-model corpus, autotuned, usage-weighted):

  | Engine | Speedup | Matched config | Below 0.95x |
  |---|---|---|---|
  | fwd | 1.092x | 1.032x | 9 shapes, none below 0.8x |
  | bwd | 1.080x | 1.035x | 2 shapes |
  | wrw | 0.782x | 0.608x | 31 shapes, 18 below 0.8x |

  The fwd/bwd wins come mostly from channels-first in-place configs (matched 1.26-1.38x on stride-2 and stride-1
  wide groups). On gfx1201 the port runs fwd 0.93x, bwd 0.94x and wrw 0.83x of the HIP engine.
- **Coverage of the gaps** (all hipDNN engines, autotuned, internal real-model corpus):
  - The engine exists for grouped convolutions with 2-64 channels a group, where per-group GEMMs leave matrix tiles
    mostly empty. Every slow shape above is a real-model layer: the 3x3 grouped convolutions of 32-group and 8-group
    residual blocks, 2-D and 3-D, and the 64-channel group layers of image generators.
  - wrw on gfx942: the HIP engine is the fastest hipDNN engine on 31 of the 36 grouped wrw shapes (128 of 152 layer
    uses); `CONV_GROUP_VALU_WRW` wins the other 5. The wrw gap is therefore real and uncovered.
  - gfx1201: of the 44 fwd shapes below 0.95x, 38 are won by another engine (implicit GEMM or Winograd), so most of
    the fwd gap costs nothing in practice; of 32 bwd shapes 17, and of 22 wrw shapes 6, are won elsewhere.
- **wrw split plan (measured cause of the wrw gap).** The wrw figures above were measured with the reduce at one
  split group and 8 workgroups a unit (gfx942 0.782x engine, 0.608x matched, worst 0.39x on channels-last th4 tw7
  cb4). The main kernels are the original's (equal or better VGPRs, LDS and occupancy); the time went to the split
  plan:
  - Reduce parallelism. With one split group a lane walked every split of its row serially, on 6 to 384
    workgroups; the original's `k4WrwReduce` spreads each element over up to 16 lane groups (288 to 18432
    workgroups). A model of both reduces at the measured split counts reproduces each gap's size (130 -> 337 us on
    the worst channels-last 56x56 layer). A shape whose split count was equal on both sides still lost about 20 us,
    which the serial reduce accounts for.
  - Split count. At 8 workgroups a unit the port ran twice the splits and partial traffic of the original's usual
    `bpu` 4 winner.
  - The fix is the plan above: the original's split groups (which also make the reduce's association the
    original's) and 4 workgroups a unit. gfx942 matched A/B (68771469, 3 rounds, kernel trace): the reduce runs at
    parity (10.9 vs 14.0 us on the channels-last 56x56 layer, 5.7 vs 4.5 us on the stride-2 channels-first one),
    and the channels-last 4x7x4 tile reaches 1.026x of the original at `bpu` 4.
- **Channels-first wrw staging (measured cause of the remaining cf gap).** After the split-plan fix the
  channels-first tiles stayed at 0.68x (56x56 stride 2, 4x28x1), 0.80x (16x16 wide, 4x16x2) and 0.77x (3-D 4x16x2)
  of the original at `bpu` 4, all in the main kernel (142.7 vs 92.7 us on the stride-2 layer). The kernels' loads
  are identical (8 `global_load_ushort` a 16-byte unit), but the original issues a tile's 48 loads in one batch,
  while the port, with more than 2 channels-first units a thread, staged them in device-loop rounds of 2 units
  after the barrier: 4 dependent load round trips a tile, re-deriving each unit's pixel by division every round
  (2.4x the SALU). Channels-last 4x7x4 (3 units) took the one-batch path and ran at parity. The staging rule above
  removes the rounds for every tile the measured shapes use. Measured (gfx942 68772623, matched median of 3
  rounds against the original at `bpu` 4): channels-last 56x56 4x7x4 1.006x, stride-2 channels-first 4x28x1 0.918x
  (from 0.678x), 16x16 wide channels-first 0.994x (from 0.796x), 3-D channels-first 4x16x2 0.898x (from
  0.766x), stride-2 channels-last 4x7x4 (6 units) 0.968x, control 0.981x. Kernel trace: main kernel 98.6 vs 94.8 us
  (stride-2 cf) and 58.3 vs 52.1 us (3-D cf); reduce within about 1 us.
- **Chunk loop, two chunks a step.** The remaining main-kernel gap sat in the chunk loop: one 9-MFMA chunk a device loop
  step, its 40 LDS fragment reads waiting on the previous chunk (19 waits a step), where the original unrolls its
  2-chunk tiles (18 MFMAs, 82 reads, 32 waits in one straight run). On wave64 the loop now takes two chunks a step (a
  2-chunk tile is one step), still a device loop past that; on wave32 WMMA the second chunk's operands spilled (gfx1201,
  24 of 88 matrix configs), so wave32 keeps one chunk a step. The prologue and epilogue SALU excess (2986 vs 1237 in
  total) is outside the tile loop (tile-loop SALU 84 vs the original's 102), so it is not the cause.
- **`bpu` on the 16x16 wide channels-first layer.** The port at 4 a unit runs 1.137x of the original's `bpu` 8 and
  0.80x of its `bpu` 4, and the original's autotune picks `bpu` 4 there (gfx942 perf 68752675: 0.140 ms against
  0.212 ms at 8). The fast pairing is the original at 4, so this layer gives no reason for a `bpu` class rule.
- **Weaknesses:**
  - The rows form runs 0.57-0.92x of the original on the same config (stride 2 with 16 channels a group the worst),
    with equal resources and fewer instructions.
  - On gfx1201 the original's rows configs win real shapes (32-group layers at stride 2), so the wave32 rows bound
    keeps every spill-free rows config.
  - Seven gfx1100 backward-data wide configs at stride 2 still spill 1-4 VGPRs.

## Numerical precision
- **Accumulation.** fp32 in every form (MFMA f32 accumulators; WMMA f32 accumulators; the fma form's fp32 FMAs);
  fp32 graphs on MFMA use the 16x16x4 f32 atom. Each output rounds once to the element type; wrw partials are fp32
  and the reduce rounds once into dw.
- **Contraction.** The kernels' arithmetic is MFMA / WMMA or explicit `fma` calls, so FMA counts match the
  original's (checked on gfx942 ISA for the wrw mma and fma forms and the fwd fma form); no separate multiply-add is
  left to contract.
- **Determinism.** No atomics; sums run in a fixed order. The wrw association depends on the split count only and
  is the original's (`k4WrwReduceGroups`), so at equal splits and equal partials dw is bitwise the original's. The
  tree tests and the provider device tests relaunch every config and require bitwise-equal results.
- **TF32 engines.** Three-bf16 (`math` 1): x (or dy) and the expanded filter split into bf16 parts, three part
  products accumulated in fp32 (about 2^-16 per product). The wrw sibling splits x and dy the same way and sums the
  part products over 3N images; its partials, reduce and the single rounding into dw are the fp32 engine's. None of
  the three uses native xf32: they run bf16x3 on every arch they ship on, gfx942 included. The engines declare
  `tensor_core`, as cuDNN marks its TF32-class plans.
- **inf / NaN.** Infinities follow PyTorch: an output is what an exact convolution of its own group gives. On
  groups narrower than the block, an inf in a fragment would otherwise meet a structural zero of the block-diagonal
  expansion (0 x inf = NaN). The rows form multiplies such a fragment one group at a time (a ballot per fragment).
  The halo form marks a non-finite input while staging (an LDS flag) and multiplies that plane one group at a time
  in a compact device loop; other planes run the plain multiply, so the normal path is unchanged (equal or fewer
  VGPRs, same occupancy).
- **inf / NaN at the dy edge (backward data).** PyTorch's dx sums only the dy elements whose window holds it. The
  gather multiplies a tap past the dy edge as a staged zero (halo, wide, fma) or an empty record's zero (rows), and
  an infinite or NaN filter value turns that zero into NaN where PyTorch's dx is finite: the border rows and columns
  of every dx channel the filter value reaches. Every backward-data store site (all forms, phase-fused or not,
  both layouts; not the three-bf16 sibling) folds its outputs into a probe (probe + v x 0, NaN once any output is
  NaN or infinite: one FMA an output, no branch) and, only when the probe is NaN, marks the NaN outputs before
  storing them. After the stores one rolled pass rewrites each marked output with the exact sum over the live compact
  taps whose dy element is inside, the group's channels and the expanded filter's values (the lane's second store to
  the element, or to its LDS tile slot before the tile's barrier). A finite output is the MFMA value, unchanged.
  Forward multiplies the padding's zeros as PyTorch's padded convolution does, so it needs no fix-up.
- The kernel-tree test checks the block-diagonal forms with +inf, -inf and NaN inputs, and every backward-data form
  with filter infinities as well.
- **Hardware effects.** The tree and device tests pass at the same tolerances on gfx90a, gfx908, gfx942 and gfx1201;
  no K4-specific effect of gfx12 WMMA rounding or gfx90a subnormal flushing has been measured on finite data.
  gfx90a's 16-bit MFMA flushes denormal operands, so an infinity times a denormal filter value is NaN there; in
  backward data the fix-up then rewrites that output with the exact f32 sum, which keeps the denormal (the
  infinity, as PyTorch's exact convolution gives it). Forward keeps the flushed NaN.

## Comparison with MIOpen
- **`ConvHipImplicitGemmGroup{Fwd,Bwd,Wrw}Xdlops` and the `3DGroup` forms** (CK grouped implicit GEMMs, one GEMM
  per group): K4 replaces the per-group GEMM with block-diagonal tiles, or the fma form for fp32 without a matrix
  core.
- **`ConvHipConv`** (hipconv's grouped direct kernel) is the strongest competitor on NHWC 16-channel groups.
- **Grouped Winograd** wins wide compute-bound groups; in hipDNN those belong to the Winograd engine.
- The port has not been measured against MIOpen directly; its acceptance baseline is the HIP engine.

## Prior art considered
- The hip kernel provider's `CONV_GROUP` engines (base 59049d015af), the source of the port: algorithm, forms, tile
  lists, planner and gates.
- MIOpen's CK grouped solvers, as the baseline whose tile under-use motivated the design.
- hipconv's grouped direct kernel, for halo staging and channels-first in-place I/O.
- K1's group fusion (`fuse`), the same block-diagonal idea inside an implicit GEMM.
- K3's split planner and fixed-order reduce, reused for wrw (`conv_split_reduce`).
- K3's `conv_wrw_tf32`, whose split of x and dy into three bf16 parts read as 3N images the wrw TF32 sibling
  reuses.

No CK or hipconv code was copied; the jitkc kernels are written in jkl against jitkc's standard library.

## Next steps and deferred ideas
1. **wrw gap.** Measure the split-plan fix on gfx942 (matched base `bpu` 4 / 8 against the port, kernel trace for
   main and reduce time, bitwise dw at equal splits). If 3-D tiles favour another split target, derive it by class
   in the planner rather than adding a knob. The original unrolls a 2-chunk loop that the port keeps as a device
   loop; the bound can stay opaque only where the full unroll spilled. (`jitkc.for_`'s `{unroll = 1}` with the count
   known is not the way: it raised VGPRs on most wrw vectors, NOTES 2026-12-05.)
2. **Rows form gap.** The same profile covers two rows configs (0.57x and 0.87x matched).
3. **RDNA cost of the codegen measures.** The wave32 round staging and per-tap fences need a gfx1201 perf run at the
   current port; where they do not remove a spill, they move to the configs that need them.
4. **gfx950 wrw: measure the transpose reads and the epilogue** against the original (matched pairs on the 32-group
   residual-block layers, both layouts), and correctness of every shipped gfx950 wrw config through the tree test.
   Then the split target there: on gfx950 the original's autotune picks 16 workgroups a unit on 13 of the 36
   grouped wrw layers of the internal real-model corpus and 8 on 9 (small batches and 3-D layers mostly), against the
   planner's 4 (the gfx942 measurement). gfx950's 160 KiB of LDS holds 2.5x gfx942's resident workgroups of a tile,
   so 4 a unit can leave LDS slots empty there; derive the target from the tile's residency rather than a knob, once
   a matched A/B of 4 / 8 / 16 on those layers shows the rule.
5. **Descriptors as narrow as the catalog.** The device test takes its configs from the shipped catalog, and a class
   audit (form x dtype x cf x pf x wide x rows x stride x t) of admitted against shipped configs per arch closes
   any class the sweeps do not compile.
6. **gfx1100 rows configs that spill** (kept so no spill-free or winning config is lost): decide with gfx1100
   measurements.
7. **Catalog decision.** The tile lists are the original's bench winners; a rule over a stated domain needs a user
   decision.
8. **wrw TF32 sibling.** Measure it against the fp32 engine on gfx942 (matched A/B on real-model wide-group wrw
   layers). Group wrw is mostly bound by bandwidth and the reduction, and the sibling adds a split pass that reads x
   and dy once and writes 1.5x their bytes. Its gain is expected on wide groups only, if at all. The fp32 engine's
   own wrw gap (0.78x of the HIP engine on gfx942, usage-weighted, above) is the larger lever and is not addressed by
   the sibling. On RDNA the wrw wide form is MFMA-only, so there is no wrw TF32 config there; a WMMA wide form, or a
   small-group TF32 form, would need measurements first.

## Tests
- Kernel trees (`src/tests/engines/jitkc/conv/group/kernels/test_conv_group.cpp`, `test_conv_group_wrw.cpp`): every shipped config of every
  case (groups of 2-16 and wide groups of 24-56 channels, stride 1 and 2, padding, both convolution modes, 2-D and
  3-D, both layouts) against an f64 CPU reference through the C API JIT; a bitwise relaunch; a >2^31-element case per
  form; wrw at one and three splits with both dw layouts. Non-finite twins: forward on the block-diagonal forms with
  infinities and a NaN in x; backward data on every form with infinities and a NaN in dy and filter infinities,
  each output's class (NaN, +inf, -inf) against the reference's (PyTorch's semantics). The wrw TF32 sibling runs its catalog on every fp32 case
  (wide-group cases apply) after the three-bf16 split, at the fwd/bwd TF32 tolerance row (4e-5 a product added).
- Provider host tests (`src/tests/.../jitkc_conv/TestJitkcConvGroup.cpp`): one decline per gated graph field, the
  stride phases against a brute-force gather, the plans (staging, expansion per phase, phase fusion, three-bf16
  split, wrw splits and reduce, the wrw TF32 split and 3N-image plan), and the kernel matchers against the real
  descriptors (dtype, wide and rows groups, fma fp32 only, TF32 for fp32 wide groups only, wrw TF32 on gfx90a / 942 /
  950 but not gfx908 or RDNA). The wrw TF32 gate has one decline test per field, each against the accepted base
  graph.
- Provider device tests (`TestGpuJitkcConvGroup.cpp`): prepare, launch and compare against hipDNN's CPU reference for
  each form and direction, with a relaunch check; `TestGpuJitkcConvGroupTf32.*` requires each TF32 sibling to run
  on gfx90a, gfx942 and gfx950. `TestGpuJitkcConvGroupFused.cpp`: fused chains through the forward engine on every
  form (and the forward TF32 sibling); the kernel tree runs a fused chain on each form too.
- Engine-pinned integration suites (`jitkc-conv-group-{fwd,bwd,wrw,fwd-tf32,bwd-tf32,wrw-tf32}-<arch>`).
- Compile sweeps of every shipped config per target (registers, spills, compile time) back the register bounds.
