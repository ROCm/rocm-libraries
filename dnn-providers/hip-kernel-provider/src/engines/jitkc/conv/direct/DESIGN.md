<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# CONV_DIRECT — stride-1 direct convolution on matrix cores, halo tiles and filter-row reuse (jitkc)

> Engine ids: `jitkc:conv_direct_fwd`, `jitkc:conv_direct_bwd`, and the three-bf16 siblings
> `jitkc:conv_direct_fwd_tf32`, `jitkc:conv_direct_bwd_tf32` · Kernel: `conv_direct.jitkc` with the jkl modules
> `modules/k2/{common,halo,fma,rows,rows_cf,zring}.lua` · Descriptors: `conv_direct_{fwd,bwd}{,_tf32}.jitkcd.json`,
> auxiliaries `conv_direct_format`, `conv_direct_large` and the shared `conv_common` passes · Provider:
> `src/engines/jitkc/conv/direct/JitkcConvDirect.{cpp,hpp}` · Journal: [NOTES.md](NOTES.md)

This engine is the jitkc port of the hip kernel provider's CONV_DIRECT engine (`hipkernel:CONV_DIRECT_*`, base commit
59049d015af). The algorithms, tile kinds and catalog are the original's; this document describes them as the port
implements them, and states where the port stands against the original.

## At a glance
- **What:** direct convolution with every filter tap run as a small GEMM over an LDS-staged input window. Three
  kernel kinds: the halo tile (`mma`, and `fma` micro-tiles); `rows`, the filter-row-reuse form with LDS DMA and a
  persistent tile walk; and the 3-D `zring` tile (forward and backward data), which keeps the filter depth's output
  planes in its accumulators and stages each input plane once per workgroup range.
- **Covers:** forward and backward data; fp32, fp16 and bf16; a three-bf16 fp32 form in the `_tf32` sibling
  engines. Channels-last activations natively; packed channels-first 16-bit graphs in place on the channels-first
  configs (`cf`: halo tiles and `rows`), other layouts staged by the shared transpose and strided-copy passes. 2-D
  and 3-D; 1-D graphs and one-row 2-D graphs under 1 x S filters on the `rows` line tiles.
- **Geometry limits:** filters 3x3, 5x5, 7x7, 1x7, 7x1, 3x3x3 and 5x5x5, and 1x3, 1x5, 1x7 and 1x11 on one-row
  images, fixed per config. Groups 1, stride 1. Dilation 1, or the dilation a `rows` config fixes (2 and 4 for 2-D
  3x3, 3 and 5 for one-row 1 x S). Any padding, asymmetric included, and both convolution modes.
- **Large tensors:** two builds of each config. The main kernel addresses each image through one buffer of 31-bit
  offsets. Past 2 GiB the planner takes the `conv_direct_large` build (knob `large 1`): each load addresses a window
  of the input from a 64-bit wave-uniform base, with 32-bit offsets within it. The default build carries none of the
  large build's code.
- **Arches:** MFMA on gfx908 to gfx950 and WMMA on gfx11 and gfx12, through `std.mfma` / `std.wmma` atoms; gfx1250's
  native WMMA (atom `wmma125`: 16x16x32 f16 / bf16, exact-fp32 16x16x4; compiled, not yet run on gfx1250 hardware).
  FMA micro-tiles everywhere as the floor. `rows` on gfx908, gfx90a, gfx942 (dword LDS DMA) and gfx950 (16-byte DMA).
- **Instances:** 828 exact configs per direction (260 halo-tile MMA, 56 of them gfx1250's `wmma125`; 24 channels-first
  halo, 118 `rows`, 70 channels-first `rows`, 16 dilated `rows`, 288 line tiles, 44 FMA, 8 `zring`) and 21
  three-bf16 per direction (3 gfx1250). This is the original's whole catalog. Each config keeps the original's
  per-architecture ship list as the `ship` knob.
- **Status:** bitwise-identical outputs to the original (gfx942: every dtype over the measured real-model graphs;
  gfx950: the three-bf16 study layer), except three-bf16 on gfx12, which alternates its accumulation sign to cancel
  the instruction's rounding drift (Numerical precision); on gfx942 0.99x of the original's speed with the same
  configuration forced on both (see Status).

## Why it exists
- An implicit GEMM re-gathers the input for every tap. A direct kernel stages each input window once per channel
  chunk and reuses it across all R x S taps from LDS. On stride-1 3x3 / 3x3x3 16-bit layers the original measured
  1.1-2.5x over the implicit GEMM engine on gfx942, gfx950, gfx1100 and gfx1201.
- The `rows` kind brings a filter-row-reuse design (weights as the matrix M operand read through L1, input rows reused
  across filter rows, LDS DMA, 8-wave ping-pong) to every CDNA generation and to 3x3x3.
- The channels-first configs read and write packed N C H W activations in place, so those graphs pay no staging.

## How it works
Backward data at stride 1 is the forward convolution of dy with the filter rotated 180 degrees and its K / C roles
swapped, padded by F - 1 - p. Both changes, and the reflection for true convolution, happen in the weight pre-pass
(`conv_direct_format`), so one kernel serves both directions. The pre-pass also lays the filter out in the order a
config reads (MMA fragment order, per-tap LDS tiles, or the `rows` lane-major runs), zero-padded to whole chunks
and blocks, so the inner loops carry no bounds checks. It runs on every execution. For `rows` configs it is the
original's LDS-tiled transpose (`k2rFormatWeights`): every (column group, K slice, filter column, filter row) run of
the layout is one tile of 16·FN output columns x KA reduction elements, a block step takes up to four consecutive
tiles, each thread issues its gathers (16-byte vectors along the filter's unit-stride channel where there is one,
else element by element) before its LDS writes, and the block stores each tile as whole KPL-element pieces; the grid
is a block per four tiles, at least 256 while there are tiles. Channels-first filters in backward data, whose two
channel strides are both large, are the case this serves most: one element a thread there was 2.3x the original's
pass on 2560-channel 3x3 layers. The three-bf16 values stay one element a thread, as in the original.

**Halo tile (`mma`, `fma`).** A block owns `th x tw` output pixels of `ds` output planes of one image, times `bn`
output channels:

```
for each channel chunk (bc channels):
    stage input halo (th+R-1) x (tw+S-1) x bc of one plane in LDS (double-buffered)
    for each tap (r, s):  acc += halo shifted by (r, s)  x  W[tap]   # one GEMM step per tap
store acc (via an LDS strip, 16-byte rows)
```

3-D runs in two modes, both configs: **ring** streams each input plane once into KD rotating accumulator sets (the
plane loop is unrolled by KD, so set indices are compile-time constants), and **non-ring** keeps one set and
re-stages the KD input planes of each output plane. **Run tiles** (`run`) cut the output into 16-column strips and
give a block BM consecutive pixels of one strip's raster of rows over the planes, so widths that are not whole tiles
leave no pixel slot idle. The FMA kernel keeps an fp32 channel-major halo and slides TM + S - 1 values across the S
taps.

**Channels-first halo tiles (`mma`, `cf 1`).** Wide, short tiles (at least 32 output columns where the output
allows) whose loader (`k2.common.loader_cf`) reads runs of two columns of eight channel rows as they lie in memory,
transposes the 8 x 2 block in registers into two 8-channel pixel granules, and stores them to the same pixel-major
stage the channels-last tiles use. The epilogue stores channel-major runs of 8 pixels of one channel through a
column-major LDS strip.

**Z-ring tile (`zring`, 3-D, 16-bit, 16x16 MFMA atoms).** The ring lives in the accumulators. Output planes are
numbered in the order (tile, z); the launch has one workgroup per compute unit, and each takes one contiguous range of
that order, one pencil per tile it touches:

```
for each pencil (tile, output planes zs .. zs+L-1):
    for each input plane zs - pd + t, t = 0 .. L + KD - 2:          # each staged once
        for each 32-channel chunk: stage the plane's halo in LDS (double-buffered)
            for each (r, s, depth tap dz):  acc[dz] += halo shifted by (r, s)  x  W[dz, r, s]
        store acc[KD-1]; shift the ring: acc[dz] <- acc[dz-1], acc[0] <- 0
```

LDS is chunk-major, each chunk's positions padded to the conflict-free period of 128-bit reads. Where an output
plane is not whole tiles, the planner takes the `edges` build of `conv_direct_large`: the columns past the last whole
16-column strip go to narrow tiles, and the edge steps run only the fragments whose rows lie in the output.

**Rows (`rows`).** D = W x X^T per 16x16 MFMA atom: weights are the M operand (output channels) and the input is the
N operand (16 output columns of one row). A wave owns PW output rows x 16 columns x 16·FN channels. One step is one
filter column and one K slice: R x FN weight fragments and PW + R - 1 input-row fragments feed R x FN x PW MMAs, so
every input fragment serves R filter rows. The halo is filled by LDS DMA into two stages: with 16-byte DMA (gfx950)
a pixel's 16-byte granules are rotated by the column, so 16-byte reads are conflict-free; with dword DMA and 8-byte
fragments its 8-byte chunks are XOR-permuted by the column's 128-byte period, so each b64 read pass covers 16
distinct bank pairs. At most `bpu` blocks per
dispatch unit walk their share of the tiles. Forms: ping-pong (`pp 1`: two wave groups one barrier apart, the gfx950
column-strip DMA, exact DMA waits, a barrier-free staged epilogue), batch unfold (`un 2/4`: an MFMA's 16 columns hold
16/un columns of un images), split-C (`split 1`: fp32 partials reduced in split order by `conv_split_reduce`; see
the planner's split-C reduce below), 3-D
(per output plane over the depth taps whose input plane lies in the image), dilated (`dil`), line tiles (`line`:
segments of one row end to end) and narrow 32- / 64-wide tiles.

**Channels-first rows (`rows_cf.lua`, `cf 1` / `cf 2`).** Packed N C H W 16-bit 2-D graphs. The halo is fetched by
LDS DMA as it lies in memory; once a chunk lands the block transposes the raw stage into the channels-last stage
(gfx950 `ds_read_b64_tr_b16` with 16-byte DMA, `cf 1`; a 2-byte gather with dword DMA elsewhere, `cf 2`), and the
`rows` step loop runs on it. The epilogue stores channels-first.

## Implementation design
- **jkl modules.** `conv_direct.jitkc` dispatches on the `kind` and `cf` knobs to `k2.halo` (halo tiles, through
  `k2.fma` for `fma`), `k2.rows`, `k2.rows_cf` and `k2.zring`. `k2.common` holds what they share: the matrix atoms
  (`std.mfma` / `std.wmma` with the original's lane maps), the 64-bit windows of the large build, the halo loaders
  (channels-last and channels-first), the tile and block decode, and the main-loop driver (`drive`: the ring and
  non-ring plane walks, double-buffered stages, cross-chunk prefetch).
- **Knobs** (one descriptor template, generated per engine): `dtype`, `xt`, `math` (three-bf16), `kind`, `atom`,
  filter (`kd`, `r`, `s`), tile (`bm`, `bn`, `bc`, `wm`, `wn`, `vec`), `ring`, `bl`, `split`, `xpf`, `run`, `cf`,
  FMA (`tm`, `tn`, `nt`, `threads`, `pipe`), rows (`pw`, `fn`, `wp`, `wq`, `wk`, `pp`, `epi`, `un`, `line`, `dil`,
  `bpu`), the build variants (`large`, `edges`: `conv_direct_large` only) and `ship` (the original's per-architecture
  ship list as arch-group bits; policy C). Constraints admit a config on a target only with its atom and LDS; the
  descriptor's applicability checks each graph against the config.
- **Atoms.** MFMA 16x16 and 32x32 (f16, bf16, f32; gfx950's 16x16x32 and 32x32x16), the CDNA1 bf16 forms on gfx908
  (16x16x8 and 32x32x4), and WMMA 16x16x16 on gfx11 and gfx12. `jitkc.fma` for the FMA tiles.
- **Planner (provider).** Every field the shared conv parse gates, plus direction, dtype, filter, stride 1, groups 1
  and dilation. Per config: the tile (halo: `tw` then the largest `th` within the compile-time halo bound; run tiles:
  16-column strips; channels-first halo: the narrowest tile at least 8 columns wide; `rows`: fixed; `zring`: fixed,
  one block per unit, at least six units per dispatch unit), depth split until the grid fills the device, split-C only
  where the tiles leave most units idle, and the large or edge build where an image passes 31 bits or an output plane
  is not whole tiles. The plan's workspace is carved in order: staged activations, formatted weights, the three-bf16
  input copy, split partials (256-byte aligned regions).
- **Split-C reduce (provider).** `conv_split_reduce` at groups 1 adds each element's splits in split order, as the
  original's `ConvDirectReduce`, so the sums are bitwise the original's. It writes the output in channels-last order:
  the graph's output when that is packed channels-last, else the staged channels-last copy, which the transpose or
  strided copy then moves out, as in the original (a reduce straight through channels-first strides scatters every
  store a plane apart; it cost 32 us against the original's 13 on a 384-channel 3-D layer). Without a fused
  epilogue that output is one run indexed like the partials, and the shared rule `splitReduceFullLaneRows`
  (`common/JitkcConvSplitReduce.hpp`, also used by the implicit GEMM planner) walks it in rows of the widest
  4 x 2^k elements (at most 1024) dividing it, so no lane idles; rows of the output channels, which the reduce rounds
  up to a power of two of lanes, leave a quarter idle at 384 channels. A fused epilogue reads the channel
  coordinate and keeps rows of the channels.
- **Codegen choices.**
  - Lane-derived offsets that are loop-invariant go through opaque copies (`jitkc.opaque`), so LLVM does not hoist
    them into live registers across the main loop: the halo loader's per-load offsets, the tap stride per chunk, and
    the channels-first epilogue's lane per output slab.
  - Wave-uniform bases pass through `jitkc.uniform`, so buffer resources stay in SGPRs (no waterfall loops).
  - Flat weight loads (the halo tiles on gfx908, gfx90a and gfx942; the FMA tiles on gfx908 and gfx942) address a
    fragment as three separate indices: the step's wave-uniform pointer, the lane's column, and the fragment's
    constant (`P.w:at(step):at(column):load(j * DIM * KA)`). Each index is sign-extended on its own, so the uniform
    part stays in SGPRs, the lane part costs one 64-bit add a step, and the constant becomes the load's immediate
    offset, as in the original. A single `i32` sum (`step + column + constant`) is sign-extended after the add,
    which LLVM cannot split: it costs an add, a sign extension and a 64-bit address add on every load. Where the
    depth tap is a device value (3-D ring 0), the step's offset goes through an opaque SGPR copy: without it LLVM
    forms one 64-bit pointer per (tap, prefetched step) ahead of time, and the 3x3x3 fp32 tiles spill SGPRs. On
    gfx942 the halo tiles' MFMA span has the original's VALU count (25 on the 2-D 128x128 bf16 tile, 24 on the
    3-D run tile).
  - The FMA kernel's FMAs are explicit (`jitkc.fma`; contraction is not needed), with the SLP vectorizer off
    (`jitkc.autovectorize(false)`). On CDNA2+ wave64 (not gfx908) it pairs output columns itself: one `vec<f32,2>`
    FMA on the broadcast halo value, which is the original's SLP-paired `v_pk_fma_f32` (two FMAs an issue; the same
    products in the same order, so the bits are unchanged). Scalar FMAs on 16-bit weights fold into
    `v_fma_mix_f32`, one FMA an issue, twice the original's FMA slots. On CDNA2+ the channel loop takes one channel
    an iteration for every filter but 3x3: with the original's two, the schedule held both channels' R x S weight
    loads at once, the 7x7 16-bit tiles spilled and the 1x7 tiles ran at occupancy 2. 3x3 keeps two channels, which
    measured 3-7% faster on gfx942 at the same registers.
  - The FMA kernel issues an iteration's weight loads ahead of its FMAs, behind a `sched.barrier`, where their raw
    registers fit the original's own footprint on the 3x3 two-channel 16-bit tile (CPI x R x S x the weight
    vectors' dwords <= 72): the original's schedule has those 18 loads in flight from the iteration's top. Without
    the fence LLVM issues each tap's load just before its FMAs and waits on it at once (one load in flight). On a
    grid of a few blocks over a deep reduction (a 1x3x3 backward-data layer with 921 reduction channels: 16 blocks)
    every tap then pays a memory latency: 0.27x of the original on gfx950. gfx950 f16 3x3 128x64 t4x8: 139 VGPRs
    (original 129, both occupancy 3), 288 `v_pk_fma_f32` (original 288), 18 loads in flight (original 18). RDNA
    (gfx11, gfx12) takes 16-bit weights ahead in the original's staggered order: the first channel's
    R x S loads behind the fence, then each later channel's filter row r after the previous channel's row r is
    multiplied (fenced on both sides), so one channel's raw weights are live at a time. gfx1201 f16 3x3 128x64
    t4x8: 111 VGPRs (original 110, both occupancy 13), 9 loads in flight at the first wait (original 9); all 18 at
    the top would take 134 VGPRs and two waves. RDNA fp32 weights keep LLVM's order, as the original's (one load a
    wait; ahead they took 121 VGPRs against its 84), and so does gfx1250.
  - The halo tile's main loop is one scheduling region a step (`sched.fence()` at each step's top: the step's
    weight loads for step q + PD, its A reads, its MMAs), so the weights stay PD steps ahead and a step's A reads
    go out at that step, as in the original's code object. Without it LLVM's scheduler moved them across steps:
    its high-pressure reschedule stage sank the fp32 3x3x3 tile's weight loads to their MMAs (one step in flight,
    0.81x of the original), and its memory-op clustering pulled the next k-step's A reads forward on the 2-D 128x128
    tiles (206-264 VGPRs; 142-150 with the fence). Dword A fragments (fp32 atoms) read a tap's k-step pair at
    the first of the two, so the pair still merges into one `ds_read2_b32`. With the fence the prefetch depth is
    exactly PD, so on the wave64 MFMA atoms PD is at least two steps: the original's unfenced one-step ring runs two
    steps ahead in its code object, and the gfx950 3x3x3 128x128 mfma16x32 tile at one step waited on every step's
    weight loads (0.71x of the original; two steps: the original's waits at its 162 VGPRs).
  - Waits around lane-varying conditions are kept exact by passing the condition through `jitkc.uniform`, so the
    structurizer does not turn it into a lane mask that splits the loads into paths.

## Fusion
`jitkc:conv_direct_fwd` and `jitkc:conv_direct_fwd_tf32` claim a forward convolution followed by a chain of pointwise
nodes, under the same engine ids and configs, through the shared jitkc epilogue hooks (`jitkc.epilogue("y", ...)`):
the chain runs on the fp32 accumulator, and the kernel rounds once.
- FMA kernel: per thread, before its output stores.
- Halo tiles: before the accumulators go to the wave's LDS strip.
- `rows` kernels: once per tile on the accumulators, before either store.
- Split-C configs: the main kernel writes raw fp32 partials, and the reduce applies the chain to each sum.
- Staged outputs (channels-first through the transpose): the chain moves to the plan's epilogue launch (the
  convolution, or the reduce of a split-C plan), before the copy-out.

The weight format, the three-bf16 input split and the staging copies take no epilogue. Backward data does not fuse.

## Strengths and weaknesses
The port runs the original's algorithms and catalog; its strengths and weaknesses against other engines are the
original's (measured with autotune against MIOpen in search mode on a subset of an internal real-model corpus):
- **Strong:** dense stride-1 3x3 and 3x3x3 16-bit layers, channels-last (diffusion and video autoencoder classes);
  narrow-channel, dilated and one-row 1 x S 16-bit layers on the `rows` tiles; packed channels-first 16-bit graphs read
  in place; exact fp32 3-D layers on RDNA, where MIOpen falls back to naive or GEMM kernels.
- **Weak:** the largest 16-bit autoencoder maps on gfx950 against MIOpen's hipconv solver (1.01-1.03x behind);
  384-channel 3x3x3 on gfx90a / gfx942 against CK's 3-D grouped forward (1.09-1.16x behind); gfx908 bf16 on its
  half-rate atom.
- **Coverage gaps:** 1-D only under the line tiles' filters, dilation only where a `rows` config fixes it, no generic
  tier for other filter sizes, and one-row images past 2 GiB. The implicit GEMM engine serves these graphs.

## Status against the original
- **Correctness.** Every admitted config passes the kernel-tree test against an fp64 reference on gfx90a, gfx942,
  gfx950 and gfx1201, and the integration lanes (forward and backward data, exact and three-bf16) pass on gfx90a; with
  the alternating accumulation sign, gfx1201's three-bf16 3x3x3 study layer passes the integration tolerance (it
  exceeded it by 1.12x without). On gfx908 the kernel-tree run needs more than the default test time limit and runs
  outside it. Outputs are bitwise identical to the original's on gfx942 for every dtype over the measured real-model
  graphs and on gfx950 for the three-bf16 study layer; gfx12 three-bf16 differs by design.
- **Speed (gfx942, MI325X; autotuned engine against engine on the same graphs, port at an earlier commit than this
  document's):** usage-weighted 0.992x forward and 0.992x backward over 554 / 444 real-model graphs; with the same
  configuration forced on both, 0.990x and 0.979x. Of the shapes below 0.95x:
  - most run the same configuration on both sides at 0.95-0.99x when forced, the engine-level gap coming from
    autotune choosing differently between configurations within about 3% of each other;
  - the FMA tiles of that run predate the one-channel FMA loop (one 1x7 16-bit backward tile ran 0.79x at 174 VGPRs
    and occupancy 2 against the original's 113 and 4; the current loop compiles it at 128 VGPRs, occupancy 4);
  - shapes the original wins with a channels-first halo tile predate the port of those tiles (0.78x on one 3-D
    layer; the same channels-last configuration forced on both, 0.997x).
- **Open gap:** channels-first `rows` on a small-plane, large-channel 2-D backward layer runs 0.76x of the original on
  the same configuration (455 against 347 us). Register use, LDS, MFMA, memory and barrier counts and the main loop's
  wait sequence match the original; the differences are the transpose stage's LDS wait ladder and about 10% more
  scalar address arithmetic. A hardware profile against a parity control shape is the next step.
- A fresh gfx942 measurement at the current commit is in progress; the numbers above will be replaced by it.

## Numerical precision
- **Accumulation:** every config accumulates in fp32. 16-bit products are exact in the atoms, and fp32 runs exactly
  on the fp32 MFMA atoms (CDNA) or FMA. The output is rounded once to its type. Split-C writes fp32 partials and
  reduces them in a fixed order. Deterministic: fixed-order sums, no atomics; each config is launched twice and must
  reproduce its bits.
- **Contraction:** the FMA tiles call `jitkc.fma` explicitly; the halo, `rows` and `zring` main loops are matrix
  instructions only. No multiply-add pair is left to contract, so jitkc's contract-off default changes nothing.
- **inf / NaN:** an infinity in the input reaches every output it touches as that infinity (NaN where +inf and -inf
  meet), as in the reference. Halo positions outside the image and padded channels read zero on both operands, so
  padding never multiplies a real infinity by a structural zero. The three-bf16 split keeps infinities.
- **Three-bf16 (the `_tf32` engines):** x' = [x hi | x hi | x lo] and w' = [w hi | w lo | w hi'] along a 3C reduction
  give x hi·w hi + x hi·w lo + x lo·w hi on bf16 atoms (`convc.bf16`: round to nearest even on the bits; lo x lo
  dropped, about 2^-16 of each product). Admitted only for fp32 graphs; as in cuDNN, the engines report
  `TENSOR_CORE` only, by which a caller excludes them, and the integration harness grades their fp32 outputs with
  the three-bf16 term.
- **gfx12 bf16 WMMA accumulation: the alternating accumulation sign.** The three-bf16 WMMA tiles on gfx12
  alternate the sign of their accumulation from one channel chunk to the next. This section records why, how, and
  what it measured.
  - *The bias.* Without the alternation, gfx1201's three-bf16 results drift negative. On a 3x3x3 layer with 320 input
    and output channels (1620 WMMAs an output), the error against an fp64 convolution of the same fp32 inputs had mean
    -6.77e-4, rms 8.68e-4 and worst 5.8e-3, with 98.4% of the outputs below the reference; that layer failed the
    integration tolerance (worst 5.85e-3 against a bound of 5.20e-3). gfx950 on the same layer and inputs: mean
    -4.2e-6, rms 1.09e-4, 51% below. The hip kernel provider's original engine produced byte-identical output on
    gfx1201, so the drift is a property of the instruction, not of either implementation.
  - *The root cause.* gfx12's bf16 WMMA (`v_wmma_f32_16x16x16_bf16`) rounds C + sum(products) toward -inf at about
    fp32 precision. Evidence, from the gfx1201 dump of that layer, emulated offline over a sample of output channels
    in the kernel's chunk order: the exact three-bf16 sum (exact products, exact sum) is unbiased (mean +7.5e-7, rms
    1.05e-4), and so is round-to-nearest fp32 accumulation (+4.4e-7), so neither the split nor the summation order
    is the cause; modelling each WMMA as C + sum(products) rounded toward -inf to fp32 gives mean -8.9e-4 and a
    correlation of 0.993 with the measured per-output error, and the same with one guard bit -4.2e-4 (0.985): the
    instruction sits between the two. A probe of one WMMA with C = +-1 and products of +-2^-30 returns C unchanged:
    a product shifted wholly past the alignment window is dropped, so the probe cannot see the floor on the bits
    that stay in the window. The one-sided error grows with the chain: about -0.4 units of 2^-24 |acc| a WMMA.
  - *The algorithm.* Rounding toward -inf is biased only while every rounded value has the same sign. The kernel
    keeps the accumulator negated on every other channel chunk and gives that chunk's products the same sign, so the
    rounding falls on +x and -x in turn and its bias cancels:
    - the format pre-pass negates the weights of every even chunk of the 3x reduction (bc channels a chunk; bc is a
      power of two, so a chunk's parity is one bit of the channel index: a test and a select a weight element);
    - the kernel negates the accumulator on entry to every chunk; LLVM folds that negation into the chunk's first
      WMMA as the C operand's negate modifier (`neg_lo:[0,0,1]`), so the main loop's instruction stream is otherwise
      unchanged (registers and VALU counts equal);
    - with an odd chunk count, one more negation after a tap's last chunk (a uniform branch: 32-64 VALU
      instructions, only in that case) keeps chunk parity and sign in step across depth taps; every tap ends with the
      accumulator's true sign, so the store and the fused epilogue see the plain result.
    It applies to the three-bf16 WMMA tiles with one accumulator set (non-ring, or 2-D ring) on gfx12, which are all
    of gfx12's three-bf16 configs. The kernel and the pre-pass gate it on the compiled target; the planner passes the
    chunk to the pre-pass (`alt`) for those tiles on every target, and other targets ignore it. Nothing is declined:
    odd chunk counts run with the compensation above, and gfx11 and the CDNA targets are unchanged.
  - *Why.* The engines' rule is the same result across architectures, matching fp64 and cuDNN. With the drift, a
    gfx12 TF32-class plan's error was one-sided and grew with the reduction length, unlike every other target's.
  - *Accuracy* (the same layer, against fp64, gfx1201): mean -6.77e-4 -> -2.8e-7, rms 8.68e-4 -> 1.13e-4, worst
    5.8e-3 -> 6.9e-4 (8.4x lower), share below the reference 98.4% -> 50.07% (the fp32 reference's own: 50.08%). The
    layer passes the integration tolerance with no gfx12 term.
  - *Performance* (gfx1201, autotuned device time over the integration bundles both builds pass, interleaved rounds,
    against the engine without the alternation): the pre-pass's division form cost 0.973x forward geomean (0.977x
    time-weighted, 82 layers) and 0.968x backward; timed apart, the kernel's negation alone was 1.006x forward
    (0.997x backward) and the pre-pass's division-form negation alone 0.997x (0.990x), so the division was the cost.
    The bit-test form adopted here measured 1.002x forward geomean and 1.002x time-weighted over 83 layers. Three
    small layers measured 0.88-0.92x: a 3-D layer whose time swings by about 15% between rounds on every build,
    including the one without the alternation, and two 2-D layers of about 30 us whose time steps by about 3 us in
    some processes, also seen in one round of each half-variant; none is tied to the alternation's code. The measured
    layers all have even chunk counts; the odd-count compensation (one uniform branch a tap) was not timed.
  - *Coverage.* Unchanged: every config and graph the engines served before is served, on every target.
  - *Parity with the original.* On gfx12 the three-bf16 results no longer match the hip kernel provider's original
    engine bit for bit (it keeps the drift). This is deliberate: matching fp64 and the other architectures takes
    precedence over bitwise parity with the original, which stays exact on every other target and dtype.
  - *Attribution.* The three-bf16 form and the tiles are the original's. The diagnosis, the sign alternation and
    its folding into the WMMA modifier were developed for this port; the idea is the standard one of cancelling a
    directed rounding by alternating the sign of what is rounded.

## Comparison with MIOpen
Measured on the original, whose outputs the port reproduces bitwise (gfx12 three-bf16 aside) and whose speed it
matches within the margins in Status.
- **hipconv (`ConvHipConv`, gfx950):** the same filter-row-reuse design as `rows`, NHWC 16-bit only. On the subset
  graphs where hipconv runs its `direct_l1` kernel, the original is 1.05x faster usage-weighted; it trails on the
  largest autoencoder maps by at most 1.03x. hipconv serves NCHW through three transposes; the `cf` configs read NCHW
  in place.
- **CK grouped implicit GEMM (`ConvHipImplicitGemm{,3D}Group{Fwd,Bwd}Xdlops`, NHWC):** beaten on most 3x3 / 3x3x3
  layers by reusing the staged halo across taps; ahead on 384-channel 3-D shapes on gfx90a / gfx942.
- **Winograd** serves NCHW fp16 3x3 (our `CONV_WINOGRAD` engine). **GEMM / naive fallbacks:** exact fp32 3-D on RDNA
  has no optimized MIOpen solver; the FMA tiles are 50-100x faster there.

## Prior art considered
- **hipconv `direct` / `direct_l1`** (gfx950, plain HIP): weights as the M operand through L1, input-row reuse across
  filter rows, swizzled 16-byte DMA, 8-wave ping-pong with priority, K-fill tiles, batch-packed tiles for narrow
  maps. The original's `rows` reimplements these and generalizes them to dword DMA, exact fp32 and 3x3x3; the port
  carries them over.
- **The hip kernel provider's CONV_DIRECT engine** (59049d015af): the source of every algorithm, tile, planner rule
  and catalog entry here. The port re-expresses its kernels in jkl; no HIP source is compiled into the port.
- **CK grouped forward:** studied as MIOpen's main competitor on CDNA, not as a design source.
- **The implicit GEMM engine:** the matrix atoms' lane maps and the staging passes are shared with it.

No code was copied.

## Next steps and deferred ideas
**Pending gfx942 confirmation:** the LDS-tiled `rows` weight format (one element a thread ran 195 us against the
original's 85 on 2560-channel channels-first backward-data layers, the whole 0.75x of those plans) and the
channels-last split-C reduce (the whole 0.94x residual of a 384-channel 3-D channels-first split plan). Both match
the original's launch geometry and memory instruction forms offline.

1. **Channels-first `rows` gap** on small-plane, large-channel layers (0.76x of the original on the same
   configuration): profile against a parity control, then fix.
2. **gfx1250, first hardware run:** the `wmma125` halo tiles (atom `wmma125`, `std.wmma`'s gfx1250 family; fragments a
   contiguous run of 16 a lane as the original's `K1Wmma125`, a K permutation A and B share; weights by flat loads,
   as the original's `K2_MMA_WBUF` leaves gfx1250) compile with no spills over a sample of every filter class
   (110-230 VGPRs). Run the kernel-tree tests and the matched comparison on gfx1250.
3. **Z-ring SGPR spills:** the z-ring tiles spill 7-33 SGPRs to VGPR lanes where the original spills none (VGPRs at
   the original's); not on the critical path measured so far.
4. **gfx908 FMA bf16 tiles** run 30-65 VGPRs above the original on its flat-load weight path. On gfx942 the 3x3
   two-channel FMA tile (f16 128x64, 4x8 per thread) compiles at 202 VGPRs against the original's 132.
5. **3-D 16-bit 128x192 ring-0 tile on gfx942** compiles at 130 VGPRs (occupancy 3) against the original's 122
   (occupancy 4); every other halo config is at or above the original's occupancy.
6. **3-D run tiles' LDS waits:** 49 `s_waitcnt` in the MFMA span against the original's 22. The extra waits are a
   countdown on A-fragment reads issued about ten reads earlier (`lgkmcnt(10)` to `(7)`), not waits on reads just
   issued; a measured gap here would call for issuing a step's reads as one group.
7. The original's own next steps: the largest gfx950 maps against hipconv, 384-channel 3x3x3 on gfx90a / gfx942
   against CK, a generic tier, one-row images past 2 GiB.

## Tests
- `src/tests/engines/jitkc/conv/direct/TestJitkcConvDirect.cpp` (host, no device): the gates
  field by field; the form of backward data; the planner (halo bound, depth split, run tiles, the large build at the
  exact 31-bit boundary, declines, channels-first halo tiles, z-ring tiles and edges, rows grid, batch unfold, split-C,
  channels-first rows, the gfx950 small-tile rule); the launches (format then convolution, channels-first staging,
  split-C reduce, three-bf16 input split, the CDNA1 atoms' weight granule); the kernel matcher on channels-last and
  channels-first graphs; the workspace; the engine order. Every gate test is mutation-checked.
- `TestGpuJitkcConvDirect.cpp` (device): the first admitted config of each kind (mma, fma, rows, channels-first rows
  and halo) per case, fp32 / fp16 / bf16, forward and backward data, channels-last and channels-first, asymmetric
  padding, convolution mode, 2-D and 3-D, against hipDNN's CPU reference, each relaunched to reproduce its bits; the
  three-bf16 forward engine on an fp32 graph.
- `src/tests/engines/jitkc/conv/direct/kernels/test_conv_direct.cpp` (kernel tree, device): every shipped config of the target against
  an fp64 reference, forward and backward data, fused bias + relu, split-C, three-bf16, channels-first, 3-D, batch
  unfold, z-ring with edge tiles, and one image past 2^32 bytes per kernel kind through the large build (inputs in
  {-1, 0, 1}, sampled outputs exact).
- The external integration lanes `jitkc-conv-direct-{fwd,bwd,fwd-tf32,bwd-tf32}-<arch>` run the hipDNN integration
  bundles through each engine pinned.
