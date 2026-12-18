<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# jitkc:conv_wrw — backward weights as a row-direct implicit GEMM, deterministic split reduction

> Engine ids: `jitkc:conv_wrw` and its TF32-class sibling `jitkc:conv_wrw_tf32` · Descriptors: `conv_wrw.jitkcd.json`,
> `conv_wrw_tf32.jitkcd.json` (one kernel `conv_wrw.jitkc`, modules under
> `modules/k3/`) · Auxiliaries: `conv_wrw_reduce_tile`, `conv_wrw_reduce_deep`, `conv_wrw_reduce_accurate`,
> `conv_wrw_fold_x` and `conv_wrw_reduce_fold` (the width fold), `conv_tf32_split` (the sibling's) ·
> Planner: the hip kernel provider's `src/engines/jitkc/conv/wrw/JitkcConvWrw.{hpp,cpp}` · Port of the hip kernel provider's
> `hipkernel:CONV_WRW` (K3) at 59049d015af. The dated journal is [NOTES.md](NOTES.md).

## At a glance
- **What:** dW[k][c][tap] = Σ dy·x over images and output positions, as an implicit GEMM. A block owns the filter
  taps of its filter rows and stages each input window once for all of them. The `loop` knob selects the loop body:
  output rows (0), the row ring (1), FMA ring and FMA rows (3, 4), the gfx950 direct loop (5), small-C rows (6),
  packed rows (7) and the runtime-geometry generic tier (8, with flattened positions and a gfx942 ping-pong form), and
  on gfx1250 small K (9),
  the fp32 accuracy floor (10: f64 products, partials and reduce) and the tap-tiled GEMM (12).
- **Covers:** backward weights in fp32, fp16 and bf16. x and dy packed NCHW or packed NHWC; the generic tier reads
  any strides. dW through any strides (the planner writes K C T R S and K T R S C). 1-D, 2-D and 3-D, groups, any
  stride, dilation and padding, both convolution modes. A width stride that divides the filter width (patchify
  layers) runs as the width fold: a unit-width-stride problem over s C input channels.
- **Large tensors:** offsets within an image are 32-bit; images past 2 GiB run on block-based-buffer configs
  (`pb 1`, generic tier).
- **Arches:** MFMA on gfx908-gfx950 (gfx908 bf16 on its 32x32x4 atom), WMMA on gfx11 and gfx12, gfx1250's native
  WMMA (atom `wmma125`, loops 0, 1, 6 and 8: 16x16x32 fp16 / bf16 and the exact-fp32 16x16x4; compiled, not yet run
  on gfx1250 hardware). FMA thread tiles: the FMA loops (3, 4) take fp32 on every arch (on CDNA for channel counts the
  matrix loops' vectors leave out) and every dtype on gfx906 and gfx10; the generic FMA form runs where no matrix
  atom takes the element.
- **Precision:** fp32 accumulation; split partials in fp32, summed in a fixed order that depends only on the split
  count, dW rounded once. On gfx1250 the accuracy floor (loop 10) accumulates fp32 inputs in fp64 and rounds only
  at dW. Deterministic, no atomics. Non-finite values follow PyTorch's zero-padded products.
- **Catalog:** 4,059 knob vectors: row ring 1,475; FMA rows 1,034; output rows 605; small-C rows 429; FMA ring 266;
  generic 130 (flattened ping-pong 6); direct loop 80 (gfx950); packed rows 40. JIT only (compiled at plan build).
- **Status:** correctness clean on gfx90a, gfx942, gfx950, gfx1201 and gfx908. Speed on gfx942 against the HIP
  engine: usage-weighted geomean 0.836x before the pointwise one-row view and the channels-first load and fragment
  forms; matched pairs since then run 0.74-1.20x (see Strengths and weaknesses).

## Why it exists
- MIOpen's wrw is split across CK grouped implicit GEMM (NHWC only, NCHW through full-tensor transposes, atomic
  split-K), im2col + BLAS (`GemmWrwUniversal`), hipconv `direct_wgrad` (gfx950, NHWC 16-bit) and legacy asm/OpenCL
  kernels. On RDNA and older CDNA it often falls to universal GEMM or naive.
- One engine covers every layout, dtype, rank and stride on every arch, reads NCHW in place (positions are already
  the reduction axis) and stays deterministic.
- jitkc compiles each knob vector for the device at plan build, so the catalog carries geometry as knobs without
  shipping a code object per (vector, arch); problem sizes stay runtime arguments.

## How it works
Per group, filter row (t, r) and width tap s: D[k][c] += A[k][q]·B[c][q]. A is a dy row chunk (BK x BQ positions),
B is the x window under it, and the reduction runs over output positions q.

**Width.** The window a chunk's taps reach, WIN = (BQ-1)·sw + (S-1)·dw + 1, is staged once and split into sw stride
phases. Tap s reads phase (s·dw) mod sw, shifted by ⌊s·dw/sw⌋. Odd 16-bit shifts are built from aligned dword reads
and `v_alignbyte`. On CDNA the taps of one phase share one read of the window's dwords (8-byte pairs, then a single;
for a 3-wide filter a b64 and a b32 serve all three taps), as the original's fragment reads do.

**Loops** (the `loop` knob; module in brackets):

| loop | name | what a step is | serves |
|---|---|---|---|
| 0 | output rows [`k3.ring`] | one output-row chunk with `taps` filter rows' windows | any stride |
| 1 | row ring [`k3.ring`] | one input row; the last R dy rows' fragments stay in registers, so one window feeds all R x S taps. `wq` 2 / 4: a stage of that many steps of fewer positions behind one barrier | unit height stride (any dilation); height stride > 1 as one ring per phase |
| 3 / 4 | FMA ring / FMA rows [`k3.fma`] | loops 1 / 0 on FMA thread tiles | exact fp32 on RDNA; every dtype on gfx906 and gfx10 |
| 5 | direct loop [`k3.direct`] | gfx950, 16-bit: one input row of a 32-column strip; the row and its dy row arrive by 16-byte DMA into a ring of `ns` LDS slots, the filter height's dy fragments stay in registers, so one staged row feeds every (r, s) tap. An 8-wave ping-pong; a persistent grid over (channel tile, strip) units (below) | packed channels-last layers at unit height and width stride: 3x3, pointwise and 1-D wide filters (1x7, 1x11 at width dilation 1, 3, 5) |
| 6 | small-C rows [`k3.ring`] | loop 0 with the GEMM's N axis the (input channel, width tap) pairs | stems, at most 16 input channels a group |
| 7 | packed rows [`k3.ring`] | several narrow output rows of one plane in one step, each padded to the taps' reach | narrow channels-first outputs |
| 8 | generic taps [`k3.generic`, `k3.flatpp`] | runtime filter, strides and dilations; the dy chunk once, then the x positions each tap reads. `flat 1`: bq consecutive flattened positions. `flat 2`: the same as an 8-wave ping-pong of one tap a block (gfx942) | the long tail, strided views, output rows shorter than a step |
| 9 | small K [`k3.smallk`] | gfx1250: a thread owns one input channel and all (at most 4) output channels in f32 FMA chains over loop 8's flattened steps; four positions of one row at a time where x lies inside the image; no LDS, no barriers | packed channels-last layers with K / G <= 4 (heads, small-K grouped layers) |
| 10 | fp32 accuracy floor [`k3.accurate`] | gfx1250, f32: a thread owns one (output, input channel) pair of one tap and one f64 accumulator; a step's bq flattened positions are decoded once into LDS, x and dy staged unrounded as f32, then widened and multiplied with f64 FMAs in position order; f64 partials, f64 reduce | fp32 problems that need dW within one fp32 rounding of the exact sum (long or cancelling reductions); any filter, strides, dilations, packed NCHW or NHWC |
| 12 | tap-tiled GEMM [`k3.taptiled`] | gfx1250: the GEMM's N axis is the flattened (tap, input channel) column, so a small-C layer's taps share one fragment and one dy tile; positions decoded once a step into an LDS cache; runtime geometry over loop 8's flattened steps | small-C layers of any filter, strides and dilations (stems, few-channel inputs) |

**Ring tracks.** The ring walks tracks: (image, output depth, height class ρ mod dh, width chunk). Each track runs
its full length (`tlen` / `tlong`, the planner's `wrwRingTrack`), so padding rows multiply as zeros and a
non-finite dy meets them as the reference does.

**Split and reduce.** Steps split evenly over grid z to fill the dispatch units: units x blocks-per-unit, at most
steps / 4, workspace at most 1 GiB, then the count that best fills the last round (`wrwSplitsWanted`, the original's
`splitsWanted`). Each split writes fp32 partials [split][g][tap][k][c]; one auxiliary then sums them:
- `conv_wrw_reduce_tile`: a packed K C T R S dW of two or more taps at up to 8 splits. A block sums a tile of output
  by input channels with every tap in the same order, stages the sums in LDS in dW's order and writes each output
  channel's run contiguously (a quad reduce's stores land `taps` elements apart).
- `conv_wrw_reduce_deep` (the quad reduce): every other split count. Blocks of four-channel quads by four
  interleaved split groups, the groups then added in order, 16 loads a lane in flight: 64 quads a block (the
  original's k3Reduce), or 16-32 when 32 or more splits feed so few quads that 64 a block would fill at most a third
  of the units (the original's k3ReduceDeep). The shared `conv_split_reduce` sums in the same order but ran
  1.6-2x the original's k3Reduce on gfx942 (generic row walk, 64-bit indexing: SALU 4-5x, VALU 2x).

All three use the same association, so dW is bitwise the same whichever runs. At one split the main kernel writes
dW itself (`direct 1`): no workspace and no reduce.

The accuracy floor (loop 10) writes f64 partials into the same [split][g][tap][k][c] slabs (8 bytes an element, so
the 1 GiB cap holds half as many splits), and `conv_wrw_reduce_accurate` adds them in split order in f64
(0 + p0 + p1 + ..., the original's `ConvWrwAccurateReduce`), then rounds once to fp32. At one split the main kernel
rounds its f64 sum once into dW, which is the same value.

**Width fold** (the original's `widthFoldOf`, `ConvWrwFoldX`, `ConvWrwReduceFold`). A width stride s > 1 that
divides the filter width S, at unit width dilation and one group, is the same backward weights as a width-stride-1
problem: position u s + j of input channel c is folded channel j C + c at position u, so the folded problem has
s C input channels, filter width fw and the graph's dy. Every row-loop vector of unit width stride (`sw` 1, loops 0-7)
serves it; patchify layers (S = s, no padding) fold to one-column filters. The planner's `wrwFoldOf` /
`wrwFoldFor` form the view, and the main launch binds its extents and strides over the graph's.
- Channels-first x is staged first by `conv_wrw_fold_x` into the workspace region `folded_x`
  (xf[n][j C + c][d][h][u] = x[n][c][d][h][u s + j - r], zero outside the row), shifted by the padding's phase
  r = p mod s so the folded filter has exactly S / s taps at padding (p - r) / s, over ceil((W + r) / s) positions
  rounded up to whole 16-byte vectors (the extra positions are zeros no dy position reads). A thread stages one
  16-byte run of one phase: phases are fastest across the threads, so a wave's loads share x's cache lines and its
  stores are s contiguous runs. 64-bit offsets throughout.
- Channels-last x is read in place: only its width stride changes (s C elements a folded position), so the input
  width must be a multiple of s and the folded channels whole 16-byte vectors for the channels-last row loops (the
  4x4 patchify layer's 12 folded channels are not: declined, as by the original). The folded filter is
  ceil((S - p) / s) + ceil(p / s) taps at padding ceil(p / s); taps reaching outside the filter are dropped.
- The main kernel writes f32 partials at every split count (a folded tap is no dw tap, so it never stores dw), and
  runs the folded problem as cross-correlation: `conv_wrw_reduce_fold` sums the partials in the wrw reduces' fixed
  order (four split groups, then the groups in order; 4 loads a lane in flight, quads a block from
  `wrwDeepReduceQuads`) and writes folded channel j C + c, tap (t, r, tau) to dw tap (t, r, (tau - pre) s + j + p - r)
  of channel c, reflecting the graph's taps for true convolution (reflecting in the main kernel would mix the
  phases). Every dw element is exactly one folded element.
- Not folded: the generic tier (loop 8 reads any strides itself), the TF32-class sibling (its operands are the split
  copies, the original's `noFold`), width-dilated and grouped problems, mixed or unpacked layouts.

## Implementation design
- **Kernel and modules.** `conv_wrw.jitkc` binds the descriptor's parameters into one table and dispatches on
  `loop` (and `flat`) to a module under `modules/k3/`: `ring.lua` (loops 0, 1, 6, 7), `fma.lua` (3, 4),
  `generic.lua` (8, flat 0 / 1, block-based buffers), `flatpp.lua` (8, flat 2), `smallk.lua` (9), `accurate.lua`
  (10), `taptiled.lua` (12) and `out.lua`, which every loop uses to write partials (f32, or f64 for loop 10) or, at
  one split, dW through its strides.
- **Knobs.** `dtype`, `loop`, `atom` (mfma32k16, mfma32, mfma16, mfma32k4, mfma16k32, mfma16k8, wmma11, wmma12,
  fma), `layout`, `tile` (bk, bc, wave or thread grid, bq in one integer), `taps`, the baked width class `s`, `sw`,
  `dw`, `align`, `wq`, `flat`, `pb`, `vec` (FMA loops) and `xcd`. Problem sizes, strides, padding and the plan's
  values (`sps`, ring tracks, packed-row geometry, `direct`) are runtime arguments.
- **Layouts.** `layout 0` reads NCHW in place (`align 1`: units start on vector boundaries). `layout 1` transposes
  NHWC into LDS on the store (`align 2`: dy at any element, for output channel counts that are not whole vectors).
  `layout 2` keeps NHWC channels-last on gfx950 with transposing LDS reads. CDNA channels-last rows use an odd
  count of fragment-read-wide dword groups (`cl_pitch`), channels-first an odd count of 16-byte units.
- **Channels-first loads and edge steps.** Every 16-byte run is one load from the nearest in-image offset (the run's
  start clamped to the image), on every step, with no branch around a load: a step's loads stay in flight across the
  multiply. A step whose chunk or window reaches past its row (an edge step, wave-uniform) fixes each run at the LDS
  store, as the original's `fixOf` / `storeFixed`: a run clamped at an image's ends is shifted back into place, and
  its elements outside the row are zeroed by a keep-mask built from the staged step's scalars and the lane's run
  position (one-bit field extracts, no compares). Nothing extra stays live across the multiply.
- **Ring stages.** At `wq` 2 / 4, where a slot's units leave threads idle, slot i's units go to threads rotated by
  THREADS / `wq` (gfx942 and gfx950), so a stage's loads and stores spread over the waves. The rotated geometry is
  formed from an opaque thread id at each use, which keeps its lane masks out of the loop's scalar registers.
- **Step cursor** (`modules/k3/cursor.lua`, the original's `K3Track`). The ring and rows loops (0, 1, 3, 4, 6, 7)
  decode the split's first step from its index once a block (magic-number divisions); after that a cursor of the
  step's coordinates (ring: m, chunk, height class, depth, image; rows: chunk, row, depth, image) advances a step
  at a time with compares and selects, each field wrapping into the next at its extent (the ring's m at its
  class's track length). The loop carries one cursor, the stage it multiplies, and advances a copy to the stage it
  loads, so no step is decoded twice (carrying both cursors cost SGPRs: an unused emergency scratch slot on some
  gfx942 / gfx90a vectors). The generic loop decodes its one row a step from the index (one decode a step); the
  flattened ping-pong already walks its positions with carries.
- **Packed rows (loop 7).** A step holds `segrows` output rows of one plane at `segs`-column spacing
  (segs = Q + (S-1)·dw/sw, the planner's). The columns between packed rows and past them are no output position:
  their dy is zero, but a tap there reads a real x element (the row's tail or the next row's head). Each lane keeps
  one bit per (k-atom, element) for the columns that are output positions, and every x fragment of a packed step is
  masked by its k-atom's bits, so those columns multiply zeros.
- **Flattened ping-pong (`flat 2`, gfx942).** One tap a block; 256 x 128, 128 x 256 or 128 x 128 channels by 32
  positions; channels-last 16-bit on the 32 x 32 x 8 atoms. Two four-wave groups (the input-channel halves) share
  one LDS stage, the second a phase behind; a step is [mem A] every fragment read, [compute A] half the k-atoms and
  the next step's loads packed into position-pair words, [mem B] the words written, [compute B] the other half and
  the loads of three steps ahead. A thread's two positions advance by the step's fixed (image, depth, row, column)
  digits with carries, so the loop divides nothing. Blocks run in XCD order.
- **Direct loop (loop 5, gfx950).** A workgroup of 8 waves owns a channel tile (group, depth tap, bc input by bk
  output channels) and walks items: an (image, output depth) plane's 32-column strip over a segment of input rows.
  The waves of an item split the channels (wc x wk), `wq` items run side by side and their sums meet in item order
  through LDS. Each step reads one x row at every filter-width shift and one dy row; both arrive by 16-byte buffer to
  LDS DMA into one of `ns` ring slots (each its own LDS array, so a read waits only for its own slot), `ns` - 1 rows
  ahead of the row multiplied, with an exact `vmcnt`. A row's 4-channel groups are XOR-rotated by column (the
  first conflict-free of three bit choices, picked at compile time), so the `ds_read_b64_tr_b16` fragment reads hit
  32 distinct 8-byte slots; the DMA source address is the rotation's inverse. The 16x16x32 atom multiplies x
  (input channels) by dy (output channels) over the strip's 32 columns. The two four-wave groups run a half step
  apart: a memory phase (transpose reads, the next DMA) and a compute phase at priority 1, each closed by a
  barrier. The multiplies of x row h with dy row h + ph - r run exactly where the reference has them (h in the
  segment or a padding row, the dy row inside the output), so a non-finite value
  meets a padding x of 0 as the reference does; the last segment of a plane walks its bottom padding rows. With
  more than one filter row, a step whose x row is in the segment and whose every dy row is inside the output
  multiplies all rows behind one uniform branch; other steps test each row (one branch a row).
  The planner (`wrwDirectPlan`, the original's directPlanFor) picks the walk: cells when the tiles fill at most half
  the dispatch units (a tile's items in `tlen` pieces of `sps`, one workgroup a cell), else a stream (workgroup w
  takes units [w sps, w sps + sps) tile-major; a tile's last piece writes zeros into the slots past its pieces);
  then 1 to 64 row segments (each of 4 rows or more) by a modelled time (rows at a tile's MACs at 6.25 TFLOP/s a
  unit, partials at 4 TB/s). Workgroups take their logical index in XCD order. The kernel's `segs` / `segrows`
  carry the segments, `tlen` / `tlong` the pieces and the walk. Where it differs from the original: one workgroup a
  cell (the original's grid is at most one workgroup a unit, striding over the cells); at one split the main
  kernel writes dw (the original always reduces); dy is read where the depth tap is padding (x reads zero there),
  and the multiplies are masked as above, for the zero-padded products (the original multiplies every row of the
  segment's ring and skips padding rows below the image).
- **Planner** (`wrwPlanShape`, `wrwPlan`). Per loop it forms the steps and blocks a split, the ring's track lengths,
  the packed-row geometry, the splits and the reduce, and binds the main and reduce launches and the workspace.
- **Pointwise view** (`wrwLaunchProblem`, the original's `wrwLaunchFor`). For every loop but the generic one, a
  problem with filter 1, stride 1 and no padding on every axis, input extents equal to the output's and more than one
  row a plane, on packed channels-first x and dy, runs each image plane (D·H·W positions, one contiguous run in x and
  dy alike) as one row: D = H = 1, W = Q = the plane, depth and height strides the plane, dilation 1. Position chunks
  then run across row ends rather than leaving most of a short row's chunk idle and making every step an edge step.
  The main launch binds the view's extents and strides over the graph's; the tensors are read in place.
- **Blocks per unit:**

  | tiles | blocks a unit | basis |
  |---|---|---|
  | row ring (loop 1), every tile | 2; 1 when 2 leaves fewer than 8 steps a split for each row a split start replays (taps - 1) | 512-thread tiles at 1 ran 1.03-1.45x the best of 1 / 2 / 4; 2 within 5% of 4 (gfx942, main + reduce). A one-block 3x3 grid at 2 ran 14-step splits: 2x the waves and partials, 10% more loads, 2x the reduce's reads (the original autotunes 1 there) |
  | TF32-class sibling's row ring on 8-wave CDNA tiles | 1 | the original's three-bf16 catalog ships only 1; these tiles hold one block a CU, so 2 doubled the splits and partials (40 x 40 layer: 63 splits of 32 steps against 32 of 63; 1 ran 1.15x, gfx950). Its 4-wave tiles hold two a CU and keep 2 (at 1 they ran 0.71-0.73x) |
  | flattened ping-pong (`flat 2`) | 1 | 2 ran up to 2.48x: the extra splits' partials and reduce; at 1 a small problem is one split, dW written directly |
  | output rows, small-C rows, packed rows | 1 at 512 threads or more, else 2 | small-C rows at 4 won 1.32x on two layers and lost 1.15x on two others |
  | small-C rows (loop 6) on tiles of at most two 64-lane waves | 4 | the original's autotuned choice on every gfx950 graph such a tile won (60 of 114 on gfx942); at 2 the same tile ran 1.3-1.9x its time on depthwise grids of a few hundred two-wave blocks |
  | generic and FMA loops | 2 | the original's generic value |

- **Partials epilogue** (`modules/k3/out.lua`). A block's partials go through one buffer resource over its slab, its
  base and size passed through `jitkc.uniform`: they are built from K / G and C / G, which LLVM divides in VALU code,
  and a descriptor left in VGPRs makes LLVM wrap every store in a `v_readfirstlane` waterfall loop.
- **Applicability.** The descriptor's constraints and applicability gate every knob against the target (atoms per
  arch and dtype, LDS, register fits on gfx908, the generic tier's ASPP-class, narrow-group, stem and short-row
  declines) and every problem field against the loop (packed layouts, the width class, 32-bit spans). The provider
  evaluates them through the jitkc C API without compiling.
- **Resources.** Every vector compiles with no VGPR spill or scratch except the cases the kernel test file
  `conv_wrw.test.json` lists with their reasons (SGPR lane spills, RDNA's widest WMMA ring tiles as the original's).
- **Engine order.** Depthwise backward weights is served by the VALU engines ahead of this one: the jitkc conv
  registry orders the group VALU wrw engine first on channels-first depthwise graphs and the depthwise VALU wrw engine
  first on channels-last ones, both ahead of `jitkc:conv_wrw` (an order rule with a graph condition). This engine
  wins none of those graphs on gfx942.

- **The original's gfx1250-only loops.**
  - Loop 9 (small K) is ported as loop 9, with the original's 9 tiles (bc 64 / 128 / 256 threads by bq 64 / 128 /
    256 positions) for every dtype. The original's `bpu` (2 or 4 blocks a unit) is not a knob: the planner's generic
    blocks a unit apply.
  - Loop 11 (a runtime-geometry GEMM of one tap a block over flattened positions) is what loop 8 already is: it runs
    as loop 8 with `taps 1` on the `wmma125` atom, with the original's six tiles in both layouts, `flat` 0 or 1, and
    `pb 1` for images past 2 GiB. It differs from the original in its loads: buffer loads with 32-bit offsets within
    an image (whole-tensor offsets at `flat 1`) instead of 64-bit scalar gathers.
  - The original's gfx1250 loops 0, 1 and 6 are the `wmma125` rows of loops 0, 1 and 6, including its one-wave
    small-C tile (16 output by 8 input channels, 32 positions; 3-wide filters at width stride 1 and 2): the small-C
    rows' N axis is the (input channel, width tap) pairs, so 8 channels by 3 taps are two 16-column fragments, as
    on the four-wave 64 x 8 tiles.
  - Loop 10 (the fp32 accuracy floor) is ported as loop 10 (`k3.accurate`, reduce `conv_wrw_reduce_accurate`),
    with the original's three tiles (8 x 8 and 16 x 16 channels by 32 positions, 16 x 16 by 64) in both packed
    layouts: 6 knob vectors for the original's 12 configs, whose `bpu` (2 or 4 blocks a unit) is not a knob (the
    planner's generic 2, as for loop 9). It is admitted for every f32 problem on packed NCHW or NHWC x and dy on
    gfx1250 (the original's qualification), scores below every other loop (the original's priority -10000) and
    is left to autotune. Where it differs from the original: the planner's one-split plan writes dW from the main
    kernel (the original always launches its reduce; the value is the same single rounding of the f64 sum); the
    step's positions are decoded once into an LDS cache rather than per staged element; positions past the last
    one are staged as 0 x 0 and multiplied (they add +0) instead of a runtime-count inner loop; the grid is the
    engine's (channel tiles in x, group x tap in y); the reduce walks the partials' order (coalesced f64 loads)
    rather than dW's packed order.
  - Loop 12 (tap-tiled) is ported as loop 12, with the original's 11 tiles in both layouts plus its fp16 64x64x32
    tile. The original's `dws 2` (its epilogue writing a K C T R S dw at one split) needs no knob: k3.out writes dw
    through any strides at one split. Single-buffered, as the original.

## The TF32-class sibling (`jitkc:conv_wrw_tf32`)
- **What:** the original's `CONV_WRW_TF32`: f32 backward weights on the bf16 matrix atoms. Plan: `conv_tf32_split`
  (one launch over x and dy) writes three bf16 copies of each whole packed tensor, images outermost, into the
  workspace regions `xs` and `ys` (x [hi | hi' | lo], dy [hi | lo | hi'], patterns 24 and 36); conv_wrw's bf16
  loop (0, 1, 5 or 6) reduces over the 3N images (`wrwLaunchProblem` triples the batch); then the exact engine's
  partials and reduces, dW f32. At one split the main kernel writes f32 dW itself (`E.dw_dtype`); the original
  always launched its reduce there because its direct epilogue would have written bf16.
- **Descriptor:** `conv_wrw_tf32.jitkcd.json` shares `conv_wrw.jitkc`; its knobs are conv_wrw's with `dtype` f32
  (the graph's) and `math` "bf16x3", x and y `ptr<bf16>` (the copies), and its lets, constraints and applicability
  are conv_wrw's read with the element type bf16 (a host test checks it stays so: jitkc descriptors have no
  inheritance, GAPS K2-5) plus three constraints and one applicability row.
- **Catalog:** the original's 868 three-bf16 configs of loops 0, 1 and 6 (its x3 KDPs for gfx90a / gfx942
  (`x3cdna`), gfx950, gfx11, gfx12 and gfx1250; bpu and xcd dropped as in conv_wrw), each already a conv_wrw bf16
  vector, and its 16 gfx950 direct-loop configs (`x3direct`: loop 5, the 128 x 64, 64 x 128, 32 x 64 and 32 x 32
  tiles on the 3x3, 1x1, 1x7 and 1x11 classes; `ns` 3 / 4 and `wq` 1 / 2 as conv_wrw's). On gfx950 the admission
  below leaves the direct loop the 3x3 class and 3-D filters of 9 taps or more.
- **Admission (the original's `threeBf16Pays`):** gfx942 and gfx950 take unit strides, 9 taps or more, 128 input
  and 64 output channels a group or more; gfx11, gfx12 and gfx1250 take at most 4 input channels a group, or 256
  or more with 9 taps or more; nothing else (gfx90a never). As constraints: the CDNA x3 vectors off gfx90a, and on
  gfx942 / gfx950 the width-strided and small-C-rows vectors (which that rule can never admit) are off.
- **Engine order:** registered after `jitkc:conv_wrw`, before the naive floor.

## Fusion
No pointwise fusion: the graph matcher serves a single ConvolutionWrw node.

## Strengths and weaknesses
Against the HIP engine, measured with the shared acceptance harness on gfx942 (MI325X): each engine autotuned on a
fresh cache over the internal real-model corpus's wrw layers, speedup = HIP time / jitkc time.

**What it is for.** Backward weights of every dense, grouped, pointwise, 3-D and stem layer in both packed layouts,
deterministic. Depthwise layers belong to the VALU engines (Engine order, above).

**Latest full run (before the pointwise view and the channels-first load and fragment forms):** usage-weighted
geomean 0.836x over 559 captured-layout layers (1,090 in both layouts); 0.852x counting the best hipDNN wrw engine on
each side. The flattened, flat ping-pong and generic classes are at parity (1.01x median). The loss by class, its
cause and status:

| class (base winner form) | share of the gap | cause | status |
|---|---|---|---|
| channels-first pointwise (rows and ring) | ~27% | rows of W positions against 32-64-position chunks: idle positions, every step an edge step | pointwise view (planner); GPU proof pending |
| gfx942 16-bit 3x3 8-wave ring tiles, channels-last | ~25% | the original's ring ping-pong (two four-wave groups, phase barriers) is not ported | next steps |
| channels-first ring and rows, non-pointwise | ~26% | edge steps waited on every load before the multiply; 3-4 LDS reads a shifted-tap fragment | clamped loads with the fix at the store, shared window reads; GPU proof pending |
| gfx942 16-bit 4-wave one-fragment ring tiles, channels-last | ~5% | the original's second load register set is not ported | next steps |
| f32 stage-rotation ring on tiny 3-D maps | ~2% | not pinned (same split count both sides) | next steps: kernel trace |
| packed rows | <1% | not analysed (gap-mask registers the candidate) | next steps |
| gfx950 16-bit channels-last 3x3, pointwise and 1-D wide filters (base winner: the direct loop) | gfx950: 13 of the 27 shapes below 0.8x (geomean 0.70x over the 20 where the original's winner is loop 5) | the direct loop was not ported | ported (loop 5, 40 configs a 16-bit type); GPU proof pending |
| small-C and depthwise rows | 0 effective | served 5-760x faster by the VALU engines on both sides | no action |
| patchify (12 layers declined) | coverage | the original's width fold | served by the width fold (GPU run pending) |

**Matched pairs since the pointwise view and the channels-first load and fragment forms** (gfx942, same config on
both sides, 3 interleaved rounds, median of 20, HIP time / jitkc time; the earlier matched or engine ratio in
brackets):

| layer class | loop, tile | ratio |
|---|---|---|
| channels-first pointwise, 16 x 16 maps | ring 128 x 64 x 64 | 0.975 (0.16) |
| channels-first pointwise, 12 x 12 maps, bf16 | rows 128 x 64 x 64 | 0.977 (0.26) |
| channels-first pointwise, 14 x 14 maps, large batch | rows 128 x 128 x 32 | 1.20 (0.55) |
| channels-first pointwise, 7 x 7 maps, small batch | rows 128 x 128 x 32 | 0.74 (0.60) |
| channels-first 3x3x3, bf16 | ring 64 x 128 x 64 | 0.94 (0.69) |
| channels-first 3x3 width stride 2 | ring 64 x 32 x 32 | 0.90 (0.56) |
| channels-first 3x3, align 1 | ring 64 x 64 x 32 | 0.83 (0.78) |
| channels-first 3x3, small batch | rows 128 x 64 x 64 | 0.88 (0.80) |

Counters on the last four (main kernel, port / original): vector-memory reads 1.00-1.10x, LDS instructions
0.98-1.08x, MFMAs 1.00x, LDS bank conflicts 1.00-1.03x, wait-instruction cycles 0.92-1.49x, VALU 1.05-1.31x and
SALU 1.3-3.7x per MFMA. The main kernel runs 0.83-0.94x the original's time; what remains is scalar and vector
overhead a step, not memory or LDS. The align-1 pair also runs twice the original's waves: the planner's 2 blocks a
unit for every ring tile against the original's measured 1 for that config (its reduce then sums twice the splits).
The gfx942 ring ping-pong and two register sets do not apply to these channels-first tiles. The 7 x 7 pointwise
pair (kernel trace): main kernel 27.3 against 22.9 us, reduce 12.5 against 7.8 us. Its reduce then was the shared
split reduce, 1.6-2x the original's on every traced pair (14 x 14 pointwise 13.4 against 6.7, align-1 3x3 24.6
against 13.5); the planner now takes the quad reduce (above). Per step the static scalar counts match the
original's (105 against 109 on the 7 x 7 rows tile); the dynamic SALU excess, about 390 a wave there, sat outside
the step loop, so it weighed most on short splits. Its main part was the step-decode divisors: each workgroup
set up up to six magic-number divisors in the kernel, a 64-bit division each. The host now computes the magic
numbers (descriptor lets `m_z`, `m_p`, `m_q`, `m_chunks`, `m_plane`, `m_l`, `m_l1`, `m_dh`, `m_wv`, `m_wvs`;
`std.index.divisor_from`), and the kernel derives only each shift (two scalar instructions): the gfx942 code
objects of the four edge-step configs lose 360-750 instructions, all before the step loop.
**Blocks a unit, align-1 3x3 tile:** one channel tile makes the grid one block a split, so 2 blocks a unit planned
595 splits of 14 steps (the original autotunes 1 there: 295). Each split replays up to taps - 1 rows and writes a
partial slab, so the ring now takes 1 when 2 would leave fewer than 8 steps a replayed row; the long-split shapes
behind the rule of 2 are unchanged.

**ISA against the original** (gfx942, the bf16 64 x 128 x 64 3x3 channels-first ring tile, per step of the loop
nest, shipped code objects): 4 vector-memory loads (original 4), 4 `vmcnt(0)` waits, 68 LDS reads (68), 142 MFMAs,
22 `s_nop` (4 next to an MFMA); 241 VGPRs, no spills.
- **Strong:** RDNA wrw, 16-bit 3x3 and 3x3x3 channels-last layers, small-C stems, dilated rows and narrow
  channels-first maps against MIOpen; deterministic everywhere.
- **Weak:** the gfx942 ring ping-pong and two register sets, and the original's gfx950 DMA ring (loop 2) are
  not ported (see Next steps).

## Numerical precision
- **Accumulation:** fp32. 16-bit products are exact in the atoms; fp32 runs on fp32 MFMA (CDNA) or FMA (RDNA,
  gfx906, gfx10). Split partials stay fp32 and are summed in an order that depends only on the split count, then
  rounded once; the one-split direct store rounds the accumulators once. The FMA loops accumulate with explicit
  fused multiply-adds (`jitkc.fma`), as the original's `__builtin_fmaf`; the matrix loops have no float VALU math
  and the reduces only add, so contraction does not differ from the HIP build.
- **NaN and Inf:** PyTorch's zero-padded products. A padding position is an x of 0, so a non-finite dy that meets
  it makes NaN, as the reference does: the ring runs full tracks, the FMA ring masks its rows, and padding windows
  multiply as zeros. Infinities in x propagate. Packed rows mask their gap columns (above) so no product the
  reference lacks is formed. Known open item: in the row loops a row's last chunk multiplies its positions past the
  row (dy zero) by real x, so a non-finite x in a row's last (S-1)·dw columns can make a NaN the reference does not
  have; masking it costs registers and awaits a decision.
- **Hardware effects:** gfx90a's f16 MFMA flushes subnormal inputs to zero, so an f16-subnormal x times an infinite
  dy is NaN there (0 x inf); the tree test's reference reads subnormal inputs as zero on gfx90a.
- **gfx12 16-bit WMMA accumulation: the alternating accumulation sign (`k3.alt`).** gfx12's f16 and bf16 WMMA
  round C + sum(products) toward -inf at about fp32 precision (the direct engine's DESIGN.md has the instruction
  probe and emulation). A backward-weights reduction runs over every output position, so its chains are long, and
  the error is one-sided and grows with the chain rather than with its square root.
  - *Evidence* (the gfx1201 wide acceptance, bf16 and three-bf16 WMMA configs; the HIP original fails the same graphs
    with ratios of the same order, either side up to 3x the other with the config's chain length). Of the worst elements over the
    tolerance's 0.6, every one lies below the exact sum: 56 of 56 bf16 and 39 of 39 three-bf16 port runs, 61 of
    61 and 38 of 38 original runs. At reductions of 2^18 or more positions, 100% of the worst elements of f16, bf16
    and three-bf16 runs lie below; on gfx942 48-51%. The worst element needs up to 7.5 (bf16) and 426 (three-bf16)
    times the sqrt(K) u32 sigma summation allowance, against at most 1 on gfx942 and gfx950 on the same graphs.
    A dense 3x3 layer at 16 x 200 x 200 positions: 96% of the outputs fail the three-bf16 bound, impl -0.5% from
    the exact sum at its worst element; at 2 x 200 x 200 positions the error is 11.6x smaller (8x shorter chains:
    linear, not square-root, growth). f16 reaches the bound only on its longest reductions (2^26 positions).
  - *The algorithm:* as the direct engine's, without its format pass. On gfx12 16-bit WMMA tiles (loops 0, 1, 6, 7
    and 8) every accumulator is negated on entry to every reduction step, multiplied that step or not (a negation
    that feeds the step's first WMMA folds into its C-operand negate modifier); the step's dy fragments have their
    sign bits flipped on the steps whose products need the accumulators' new sign (one v_xor a fragment dword under
    a uniform mask), and the ring (loop 1) toggles each held dy row as it moves down, since every step's sign is
    the last one's negated. dy is the side to flip: each step reads it once (the ring holds it), while the x window
    fragments are per tap and, on the ring, shared by every ring row (flipping them cost up to 15 VGPRs, a spill on
    the widest ring tile and an occupancy step on 16-tap rows). After an odd number of steps a uniform branch
    negates every accumulator once more, so the partials and the one-split store see the true sign. Loops 0, 1, 6
    and 7 count every step they run (the replayed ring rows and the steps past the split's end too). The products
    and their rounding are those of the plain loop; only the sign the rounding sees alternates. Other targets, the
    FMA loops and fp32 are unchanged.
- **Tolerance:** the tree test grades against an f64 reference with compensated (Neumaier) summation, as the
  original's independent validator (`ValidateWrw.cpp` / `Fp64WrwReference.hpp`); long sequential f32 sums use the
  `dot_seq` row of `conv_wrw.test.json` (1e-3 at 32,800 products). The accuracy floor is also held to its own
  bound: one fp32 ulp of the reference plus 2 (positions + splits) 2^-53 sum |dy x|, on every case and on two
  cancelling-sum cases (x offset by 4096) that run for it alone.
- **Against the original's validator.** The validator runs every hipDNN CONV_WRW candidate on hashed finite
  inputs against a GPU f64 reference with compensated summation and accepts |err| <= tol (1 + |ref|), tol 1e-4 /
  2e-3 / 2e-2 for fp32 / fp16 / bf16, any non-finite result failing. The tree test already checked the same
  relative form against an f64 reference for every catalog vector, plus non-finite propagation and bitwise
  determinism; at its sizes (at most about 10^5 products a weight) an uncompensated f64 sum is within 10^-11 of
  sum |dy x|, far below every tolerance. What it lacked was a check of the floor's own contract, which neither
  tolerance tests (an fp32-accumulating kernel passes both): the tree test's checker now has the compensated
  reference, the per-weight magnitude sum |dy x|, the floor bound, the f64 split-order sum check of the partials
  and the cancelling-sum cases. The validator's tool itself is not ported.
- **The fp32 accuracy floor (loop 10, gfx1250):** every fp32 x fp32 product is exact in f64, the per-position
  sums, the partials and the reduce are f64, and dW is rounded once: |dW - exact| <= 1/2 fp32 ulp plus
  (positions + splits) x 2^-53 x sum |dy x|. It is an explicit catalog candidate, not a mode of the other loops,
  and ranks last; it is not a speed claim (one serial f64 FMA chain a thread).
- **Reduced precision:** none in `jitkc:conv_wrw`. The three-bf16 fp32 form is the separate engine
  `jitkc:conv_wrw_tf32` (numerical note `tensor_core`, as cuDNN states its TF32 plans, so a caller deselects it by
  note): `conv_tf32_split` splits x into [hi | hi' | lo] and dy into [hi | lo | hi'] (hi = bf16(v), lo =
  bf16(v - hi), hi' = hi with infinities zeroed, so an infinite value never meets a lo as inf x 0), and the bf16
  loops sum x hi dy hi + x hi' dy lo + x lo dy hi' over the 3N images in f32. About 2^-16 relative a product
  (x lo dy lo dropped, each lo rounded to bf16); f32 accumulation, partials and reduces as the exact engine's, dW
  f32. The tree test bounds it by the f32 tolerance plus 3e-5 sum |dy x|.
- **Determinism:** no atomics; the tree test relaunches every run and compares bits, and checks dW bit for bit
  against the fixed-order sum of the workspace's partials.

## Comparison with MIOpen
- **CK `ConvHipImplicitGemm{,3D}GroupWrwXdlops`:** NHWC only; NCHW through full-tensor transposes; split-K by
  atomics, one split in deterministic mode. This engine reads NCHW in place and splits deterministically.
- **`GemmWrwUniversal` / `GemmWrw1x1_stride1`:** im2col plus a BLAS GEMM per image; strong on CDNA for large layers,
  slow on RDNA. The 1x1 form keeps an fp16 accumulator across images; this engine accumulates in fp32.
- **`ConvHipConv` (`direct_wgrad`, gfx950):** the design source of the original's direct loop (loop 5 here).
- **Winograd wrw:** the counterpart is a separate Winograd engine.

## Prior art considered
- **The hip kernel provider's CONV_WRW (K3):** the source of every loop, tile and planner rule here; ported loop by
  loop, measured against it on the same harness.
- **hipconv `direct_wgrad`:** all taps in registers, a dy ring, 16-byte swizzled DMA, transpose reads, ping-pong,
  fp32 partials with a fixed-order reduce. The original reimplemented it as the ring and its gfx950 direct loop.
- **CK grouped wrw:** studied for mapping and split policy; its atomic split-K was rejected for determinism.
- **rocKE wgrad work:** an AOT implicit GEMM and a direct wgrad with all taps in registers and a dy ring; its
  "per-slice slabs, no atomics" scheme is this engine's.

No code was copied.

## Next steps and deferred ideas
0. **gfx1250:** the first hardware run of the `wmma125` tiles, the accuracy floor and the three-bf16 sibling.
1. **Scalar overhead** of the ring and rows main kernel: the divisor setup is host-side and the steps advance a
   cursor; measure what remains of the SALU excess per MFMA on the edge-step pairs (the block order's runtime
   divisions by the grid dimensions are the next candidate).
2. **gfx942 ring ping-pong** (the original's `k3WrwRingPP`, about a quarter of the remaining gap): 16-bit 3x3 8-wave
   one-fragment ring tiles as two four-wave groups taking the halves of the k-atoms, phase barriers double-buffering
   the stage, under the original's implicit rule (no knob). `flatpp.lua` holds the group / phase-barrier skeleton.
   Large: a new loop-1 form, gfx942 only, with a ring class in the tree test per tile.
3. **gfx942 two register sets** (the original's `k3RingLoadSets`): 16-bit channels-last 4-wave one-fragment bq-32
   ring tiles load two steps ahead; shares #2's staging.
4. **f32 stage-rotation ring on tiny 3-D maps:** a kernel trace of a matched pair (main against reduce) first; if
   the main kernel dominates, the stage-rotation hot loop against the original's.
5. **Packed rows:** after #1, compare the gap-column mask's cost (VGPRs, VALU) with the original's.
6. **Width fold, measured:** the first GPU run of the fold (correctness in the tree test, then the patchify layers
   against the original on gfx950); the staging is a separate pass over x, which the original also runs.
7. **gfx950 DMA ring** (the original's loop 2). The direct loop (5) is ported; measure it against the original on
   gfx950 (matched pairs on the grouped, pointwise and 3-D channels-last classes it wins) and ablate `ns` (3 / 4,
   which the original autotunes on its pointwise configs) and the multiply masks (one branch a step on interior
   steps, one a filter row on edge steps).
8. **RDNA shared window reads:** on gfx11 / gfx12 each tap still reads its own fragment (holding the window cost the
   widest WMMA ring tiles more spills); the channels-first store fix adds spill bytes to those already-spilling
   tiles (gfx1201 widest 3x3 ring: about 15%). Re-measure on gfx1201 before changing either.
9. **Three-bf16 sibling, measured:** `jitkc:conv_wrw_tf32` carries the original's admission rule; measure it
   against the exact engine per class (gfx942, gfx950, gfx12, gfx1250), its direct-loop configs with the direct
   loop (#7).
10. **Non-temporal partial loads** in the deep reduce: the original's are non-temporal below 64 splits; jitkc has no
    such hint yet.
11. **The row loops' chunk tail** (NaN and Inf above): a mask with its register cost measured, for a decision.

## Tests
- **Tree test** (`src/tests/engines/jitkc/conv/wrw/kernels/test_conv_wrw.cpp`, device, f32 / f16 / bf16 against an f64 reference):
  every catalog vector the target admits runs at least once, as the engine runs it (main plus the planner's
  reduce, or main alone at one split). Cases: NCHW and NHWC packed tensors and strided views, 1-D / 2-D / 3-D,
  groups, strides, dilations, padding before, at and past the filter, odd channels and partial tiles, both dW
  layouts, true convolution, several split counts, one class per ring, rows, small-C and packed-rows geometry,
  flattened maps whose steps span rows and images, many splits into few quads, large tensors and images past
  2 GiB, and non-finite twins (infinities in x, non-finite dy at padding rows and row ends). The width fold runs
  as the engine plans it (staging, every admitted unit-width-stride row-loop vector on the folded problem, the fold
  reduce) on patchify layers in both layouts and on a padded width stride 2 (shifted staging; dropped taps in place;
  true convolution), f32 / f16 / bf16, checked against the graph's reference and bit for bit against the fixed-order
  sum of the folded partials. Every run poisons dW
  and the partials first, relaunches and compares bits, and checks dW against the fixed-order sum of the partials
  (for the accuracy floor: its f64 partials summed in split order in f64, rounded once). The reference is
  compensated f64 and also returns each weight's sum |dy x|; the accuracy floor's vectors are held to their bound
  (Numerical precision) on every case, and two cancelling-sum cases (x offset by 4096; 3x3 NCHW, and 3-D NHWC true
  convolution with a K T R S C dW) run for them alone.
- **Host tests** (`src/tests/engines/jitkc/conv/wrw/TestJitkcConvWrw.cpp`): the split
  planner, the direct loop's walk (cells, stream, segments) and its plan bindings, its gfx950 16-bit channels-last
  admission with one mutation-checked decline per gated field, every loop's plan shape and bindings, one-split direct stores, the blocks-per-unit rule, the reduce
  choice (split, tile, deep) with its tiling and declines, one mutation-checked decline per gated field, the dW
  span limit, gfx908's and gfx942's atom and loop gates, the pointwise one-row view (which problems take it, the
  plan and bindings on it, the kernel match on it), the depthwise engine order per layout, and the accuracy floor
  on gfx1250 (f64 partials halving the workspace cap's splits, its reduce and bindings, one-split direct store,
  target, dtype, layout and tile declines, last in score, its f64 workspace query), and the width fold (the view in
  both layouts, which UKDs fold, the three-launch plan with its bindings and workspace, the patchify layers served
  and declined as by the original, one mutation-checked decline per fold condition).
- **Three-bf16 sibling:** the tree test also runs every `conv_wrw_tf32` vector the target admits (split, main on the
  copies, reduce; bitwise relaunch and fixed-order sum checks) on a wide (256 input channels, 9 taps or more) and a
  small-C (4 input channels) twin of each catalog class; host tests: its plan (split launch, regions, tripled
  batch, f32 reduce, one-split f32 store), the admission rule per target family, and the descriptor drift check.
- **Provider GPU test** (`TestGpuJitkcConvWrw.cpp`): catalog configs through the engine on NCHW and NHWC graphs,
  with the determinism relaunch.
- **Budgets and goldens:** `conv_wrw.test.json` (resource budgets with reasons, tolerance rows) and the kernels'
  `*.golden.json` resource reports.
