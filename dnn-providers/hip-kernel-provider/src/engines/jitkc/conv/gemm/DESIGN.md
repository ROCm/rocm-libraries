<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# GEMM: explicit-GEMM pointwise convolution (`jitkc:conv_gemm_fwd`, `jitkc:conv_gemm_bwd` and their TF32-class siblings)

The dated journal is [NOTES.md](NOTES.md). The index of every engine family is
[../common/ENGINES.md](../common/ENGINES.md).

## At a glance

| | |
|---|---|
| Serves | 1x1 convolutions (1-D k=1, 2-D 1x1, 3-D 1x1x1) with stride 1, no padding and one group, forward and backward data |
| Layouts | packed NHWC / NDHWC and packed NCHW / NCDHW activations (x and y in the same one), the K x C filter |
| Types | fp32, fp16, bf16; fp32 accumulation, one rounding at the store. TF32-class fp32 siblings (numerical note `tensor_core`): `jitkc:conv_gemm_{fwd,bwd}_tf32` (bf16x3) and `jitkc:conv_gemm_{fwd,bwd}_xf32` (xf32, gfx942) |
| Form | one GEMM: NHWC rows are positions; NCHW rows are channels and columns are positions across images, in one launch |
| Kernel | `kernels/conv_gemm/conv_gemm.jitkc` (one file, descriptors `conv_gemm_fwd`, `conv_gemm_bwd` and their `_tf32` / `_xf32` siblings) on `std.block.gemm` |
| Atoms | MFMA (gfx908, gfx90a, gfx942, gfx950), WMMA (gfx11, gfx12; 16-bit types), gfx1250 WMMA (16x16x32 16-bit, exact-fp32 16x16x4; compiled, not yet run on gfx1250), a VALU fma tile on every target |
| Workspace | split-K plans: fp32 partials, then the shared fixed-order reduce (`conv_split_reduce`); Stream-K tails: the `sk_partials` region; bf16x3: the three-bf16 parts of the read activation and the filter |
| Fusion | forward pointwise chains at the f32 accumulators (split plans: on the reduce) |
| Determinism | deterministic: no atomics; splits add in split order |
| Large tensors | NHWC tensors past 2^31 elements (a 64-bit window base per tile, 32-bit offsets inside it) |

## Why it exists

Pointwise (1x1) convolutions are a large share of convolution work in the internal real-model corpus: about 40% of
the graphs and a third of the usage weight, in bottleneck expand and reduce layers, projections and
attention-projection layers, video and VAE shortcuts, and 1-D k=1 layers. Every such graph is ungrouped and
unpadded. On CDNA a BLAS library wins most of them through an explicit-GEMM formulation, but loading a BLAS library
costs seconds of process time and gigabytes of host memory, it is not built for every target, and its tuning on a new
target lags. This engine runs the same GEMM from a jitkc kernel, so hipDNN serves pointwise convolutions without a
BLAS library; the BLAS engines stay optional candidates where they are installed.

The class it serves, the shapes in it and the engines that served it before are in the GEMM study of the conv port
(go/no-go: a plain `std.block.gemm` tile reached 0.97x of the best BLAS engine, usage-weighted, on the corpus' NHWC
pointwise shapes on gfx942).

## How it works

A 1x1, stride-1, unpadded convolution is a matrix product with no gather. With S the positions of an image (D x H x W),
forward computes y[n, k, s] = sum over c of w[k, c] x[n, c, s] and backward data dx[n, c, s] = sum over k of
w[k, c] dy[n, k, s]. The engine maps the two directions and two layouts onto one GEMM of rows x columns with a
reduction r:

| Layout | Direction | Rows | Columns | Reduction | A (rows x r) | B (columns x r) |
|---|---|---|---|---|---|---|
| NHWC | forward | positions (n, s) | K | C | x, r contiguous | w [K][C], r contiguous |
| NHWC | backward data | positions | C | K | dy, r contiguous | w [K][C] read transposed (columns contiguous) |
| NCHW | forward | K | positions (n, s) | C | w [K][C], r contiguous | x per image [C][S], columns contiguous |
| NCHW | backward data | C | positions | K | w read transposed (rows contiguous) | dy per image [K][S], columns contiguous |

In NCHW the columns run across images: a tile of positions may span several images, and the address of position
(n, s) is decoded once per load chunk with a host-computed magic divisor. A strided-batched GEMM over images would
under-fill its tiles on small images (7 x 7 = 49 positions) and re-read the filter for every image; one GEMM over
all positions does neither.

## Implementation design

**Kernel** (`kernels/conv_gemm/conv_gemm.jitkc`):
- The matrix-core tiles are `std.block.gemm`: its LDS layouts (rows of bk + 8 elements), fragment reads, the
  target's `std.mma` atom and the accumulator fragment. The main loop is `std.pipeline.kloop`.
- The tile loads are the kernel's own, replacing the block's `issue` / `commit`:
  - every load is a buffer load whose out-of-range lanes read 0: rows past the GEMM, chunks a round leaves idle and
    the reduction tail (masked offsets), so any M, N and reduction length runs without a remainder path;
  - an operand contiguous along its reduction ("rc") loads `va` / `vb` elements along it (the `std.lds` copy plan);
  - an operand contiguous along its rows ("xc": the transposed filter, the NCHW activation) loads chunks of vec rows
    x kv reductions and writes each row's kv elements to LDS as one store (the transpose happens in registers). Two
    chunk orders, knobs `xa` / `xb` per operand:
    - `red` (default): 8 bytes each way (16-bit: 4 rows x 4 reductions; f32: 2 x 2), consecutive threads along the
      reduction. A wave's stores cover whole padded LDS rows (no bank conflicts); its global loads read 64 bytes of
      each of 8 reduction rows, half of each 128-byte line.
    - `row`: up to 16 bytes along the rows, consecutive threads along the rows. Global loads read whole lines; the
      rows one thread holds lie a multiple of 128 bytes apart in LDS, so every lane of a store writes the same banks.
    On MFMA tiles `auto` (the catalog's value) is the k-major tile below; on fma and WMMA tiles it is `row` where the
    row-order chunks hold at least 2 reductions (4-byte LDS stores) on a 256-thread tile, `red` elsewhere: on gfx942, of 40 same-tile pairs over four NCHW and NHWC backward-data
    layers, `row` won 10 of the 12 such pairs (by up to 19%, one tie), `red` all 7 256-thread pairs with
    one-reduction row chunks and 19 of the 21 512-thread pairs.
  - MFMA tiles keep a transposed operand (order `auto`) k-major in LDS: [reduction][rows + pad], passed to
    std.block.gemm as its layout for that operand. Chunks of up to 16 bytes along the rows with consecutive threads
    along the rows (whole-line global reads), one store a chunk, no transpose in registers. f32 (16 x 16 x 4 atom,
    one element a lane): rows + 16, so a half-wave's 16 rows at two reduction indices land on 32 distinct banks.
    16-bit (32 x 32 x 8 atom, four reductions a lane): rows, the four elements gathered one by one (`ds_read_u16`,
    as the BLAS kernels on these layers read their transposed operand). On gfx950 16-bit tiles take std.block.gemm's
    k-major layout (`kmajor_layout`) instead: each fragment is read with `ds_read_b64_tr_b16`, one read per four
    reductions in place of four gathers, rows padded by the pad the target's LDS model finds conflict-free (32
    elements on the catalog's tiles; the descriptors bound k-major rows by `kpad`, 64 on gfx950 16-bit tiles, 16
    elsewhere).
- LDS rows hold bk + pad elements (the row-major tiles). f32 matrix-core tiles use the 16 x 16 x 4 atom with pad 2: a half-wave's
  fragment reads (16 rows x 2 K groups, one dword each) land on 32 distinct banks. With the 32 x 32 x 2 atom and
  pad 8 (rows 40 dwords apart, 8 mod 32) they landed on 4 banks: on gfx942, 82% of the f32 tiles' LDS cycles were
  bank-conflict cycles, matched to three digits by a bank model of the stores and fragment reads (seven tiles, both
  layouts). 16-bit MFMA tiles (32 x 32 x 8, 8 bytes a lane) use pad 4: rows an odd multiple of 8 bytes apart put a
  read pass's fragments on distinct banks, where pad 8 (an odd multiple of 16 bytes) is 2-way; the 16-byte tile
  stores become `ds_write2_b64`, which the CDNA LDS model prices as the aligned `ds_write_b128`. On gfx950,
  16-bit tiles with bk >= 32 use pad 8: 16-byte rows let std.block.gemm run them on the double-K atoms (32 x 32 x 16
  and 16 x 16 x 32, 16-byte fragment reads, half the MFMAs for the same work). WMMA and fma tiles keep pad 8. Stores claim only the alignment the padded rows keep. xf32 tiles (16 x 16 x 8, 8 bytes a lane) use
  pad 2 as the exact f32 tiles (see "TF32-class siblings").
- MFMA main loop (std.block.gemm `overlap`): a tile's k-steps are one fenced schedule region in which step s + 1's
  fragments are read between step s's MFMAs, so LDS latency hides under MFMAs already queued (a wave issues in
  order; an f32 16 x 16 x 4 MFMA holds the matrix pipe for tens of cycles). With two LDS buffers and loads that
  commit in straight-line code (no partial round of load chunks, whose stores sit under a condition), tile t's compute is deferred to tile t + 1's commit and both run
  as one region (`compute_fused`): tile t's MFMAs with the next k-step's reads and tile t + 1's LDS writes (into the
  other buffer) between them, one barrier before tile t's last k-step, and that step's MFMAs covering the reads of
  tile t + 1's first fragments, which stay in registers into the next region. One barrier a tile; the matrix pipe
  waits only for that barrier's skew. MFMA tiles prefetch two tiles of global loads ahead (the loop unrolls by
  two); the last tile computes alone. fma and WMMA tiles keep the read-then-compute order with two barriers a tile.
  The fused loop trades occupancy for in-wave overlap: two LDS buffers halve the workgroups a CU holds (gfx942 f32
  128 x 64 x 16: 2 waves a SIMD against 4 in one stage), and the one-stage loop hides its barriers with the other
  waves, so at equal tile size the two tie on long reductions and the one-stage loop wins on short ones (a
  workgroup's prologue and epilogue need other resident workgroups to hide them). Where occupancy is one workgroup
  a CU either way the fused loop wins (128 x 128 x 16: 7-11%). The tiles made for it are the large ones:
  256 x 128 and 128 x 256 f32 (per wave 128 x 64 or 64 x 128, about 250 VGPRs, 52-54 KB of LDS, one workgroup a CU),
  whose 256-row side spans the 256 channels of the common NCHW layers in one tile (the activation read once).
- The prefetch depth rounds a launch's k-tiles up to a multiple of 2; a last tile past the reduction is loaded and
  written to LDS (zeros) but not computed (a scalar branch on the final compute; std.pipeline.kloop `last`).
- The fma tile (knob `atom` fma): 16 x 16 threads, each (bm / 16) x (bn / 16) outputs, 4-element LDS reads along
  the reduction, one fused multiply-add per product in reduction order; a scheduling fence per step keeps the
  LDS reads from being hoisted (register pressure).
- Output: each element through hook `y` (forward), rounded once, stored with a masked buffer store. Split
  variants store fp32 partials laid out like the output, split ks at ks x N x S x channels.
- **Large tensors:** sizes are i32 params; the activation read (NHWC), the output and the partials each start at a
  64-bit window base for the tile (its first row, or its first image in NCHW), and offsets inside the window are
  32-bit buffer offsets. The descriptor's applicability bounds the window (bm rows of channels; in NCHW the images
  a tile spans), never the tensor, so an NHWC tensor past 2^31 elements runs. Positions (N x S) stay below 2^31.

**Knobs:**

| Knob | Set by | Values |
|---|---|---|
| `dir`, `dtype` | descriptor, graph | fwd / bwd; f32, f16, bf16 |
| `layout` | planner | cl (NHWC), cf (NCHW) |
| `va`, `vb` | planner | the widest load (at most 16 bytes) the operand's contiguous extent divides |
| `xa`, `xb` | catalog (auto) | transposed-load chunk order of operand A / B: auto (the kernel's pick by layout and direction), red or row (`xa`: backward data only) |
| `split` | catalog | 0, or 1 (served only where the planner splits) |
| `atom`, `bm`, `bn`, `bk`, `wm`, `wn` | catalog | the tile |
| `stages` | catalog | 2: two LDS buffers (MFMA: the fused main loop); 1: one buffer and two tiles of register prefetch (half the LDS: occupancy) |
| `stage` | catalog (main), engine | main; unit and reduce: the Stream-K tail's launches of the same UKD |
| `chunk` | catalog | 0, or 1 on f32 two-stage MMA tiles: the chunked twin (Stream-K capable) |

No shape is baked in: N, C, K and the spatial extents are runtime values.

**Catalog** (`hipdnn.catalog`, 129 variants): 16-bit matrix-core tiles from 256 x 256 down to 32 x 32 (the gemm go/no-go
sweep's best tiles per class: 128 x 64 x 32 for medium M, 256 x 64 x 16 and 128 x 64 x 16 for short reductions,
256 x 128 x 32 and the one-stage 128 x 128 x 32 for large M, 32 x 32 x 64 for tiny grids; 128 x 256 and 64 x 256 for
NCHW, whose columns are positions; the one-stage 256 x 256 x 32 for large NCHW layers), fp32 matrix-core tiles up to
256 x 128 and 128 x 256 (one stage, bk 16: the BLAS libraries' fp32 macro tiles on the same layers are 256 x 96 to
288 x 128) and one-stage bk 16 tiles of 64 x 64 to 128 x 128 (gfx942: 82 to 168 VGPRs and 10 to 18 KB of LDS, three to
six waves a SIMD, against two for the bk 32 ones) and their two-stage twins for the fused main loop (128 x 64, 64 x 128,
64 x 64; gfx942 128 x 64 x 16: 98 VGPRs, 28 KB of LDS), two-stage f32 256 x 128 and 128 x 256 bk 16 (one workgroup a
CU, the fused loop's regime), and fma tiles in every type; each with split 0 and 1. A wave32
(WMMA) tile holds at most 64 accumulators a thread on gfx11 / gfx12 (128 x 128 on four waves spilled there); gfx1250,
whose waves of up to 256 threads a block get 512 VGPRs, holds 448 / ceil(threads / 128) (the K7 bound's form): there
the wave64 tiles join, up to 428 VGPRs without spills (COMPILED, LLVM 24); every
shipped vector compiles without scratch or spills on gfx942, gfx950, gfx1151 and gfx1201 in both layouts. Autotune picks among them; the score ranks matrix-core tiles
first, then the tiles that fill the device with the least padding.

**Planner** (`JitkcConvGemm.cpp`, `gemmPlan`):
- `layout` from the activations' strides; `va` / `vb` from the operands' contiguous extents.
- Split-K for a grid under two tiles a unit (one on WGP-reporting RDNA), with at least two k-steps a split (64 on
  RDNA), at most 16 splits, every split with work, partials within 1 GiB. A split variant is declined where the plan
  does not split; its unsplit twin always serves.
- Split plans: the kernel writes the partials to the workspace; `conv_split_reduce` sums them in split order into the
  output's own strides and applies a fused epilogue at its hook.

**Gates** (`gemmAdmits`, one mutation-checked host test each): groups, filter extents, stride, pre- and post-padding,
the activations' layout (both packed channels-last or both packed channels-first), the filter's packing (K x C),
positions within 31 bits; sizes within 32 bits (the shared engine). The descriptor adds the kernel's limits: vector
widths that divide their extents, the windows, the split count, and the LDS the tile's stages take (padded A and B
tiles, row-major or k-major, whichever is larger) within the target's.

**Stream-K tail.** A launch runs its tiles in rounds of `slots` = CUs x workgroups a CU, and the last round is
often nearly empty: gfx942, f32 1x1 backward data at 40000 positions x 256 channels, 313 tiles of 256 x 128 on 304
CUs run two rounds, the second with 9 tiles (300 us for 144 us of work a round; 128 x 64 two-stage: 1250 tiles
over 608 slots, three rounds at 69% fill). Inside a round the matrix pipe is 83-90% busy. The tail's tiles are
cut into pieces across the device and reduced in a fixed order, with the same bits as the unsplit run.
- Split-independent sums. Every Stream-K variant accumulates a tile in fixed k-chunks: each chunk from zero in its
  own accumulators, the tile's sum ((0 + P0) + P1) + ... in chunk order in a second set (std.block.gemm chunked /
  fold / total). The chunks follow from the launch's k-tiles alone: chunk = align_up(max(ceil_div(kper, 8), 4),
  depth) k-tiles, at most 8 chunks, the last shorter; never from the device. A fold costs about as much as a fifth
  of one k-tile's MFMAs on 256 x 128 (the totals sit in AGPRs there: 256 moves and 128 packed adds a fold), so a
  chunk is at least 4 k-tiles (gfx942 measured: 2-k-tile chunks cost 17% on a reduction of 256). Whoever computes a
  chunk computes it in the same instruction order from zero, so a tile split at chunk boundaries and reduced in
  chunk order has the bits of the unsplit tile: a variant's result on a shape is the same on every device,
  whatever its CU count, Stream-K on or off.
- Variants (knob `chunk`): every fused f32 two-stage MMA tile ships as twins (256 x 64 x 16 on 4 x 2 waves is not
  fused: no twin), chunk 0 (one accumulator set, the code of
  the unchunked tile) and chunk 1 (the chunked sums; the Stream-K tail can split it when the tile is fused: the
  kernel publishes that as the artifact note `conv_gemm.stream_k`). Autotune picks per problem and device. Each
  variant is deterministic, and a variant gives the same bits on every GPU family (chunk 1 is chunked on every
  target); which twin autotune picks may differ between devices. One-stage, fma, WMMA and 16-bit tiles have
  chunk 0 only (16-bit: ahead of the BLAS engines on the measured layers, and a second set costs them occupancy:
  gfx942 128 x 128 x 16 backward 3 to 2 workgroups a CU, 34 tiles on gfx950).
- The chunked twin is applicable only for reductions of 64 k-tiles or more (descriptor applicability `chunk == 0
  || kper >= 64`; a shape-derived rule, the same on every device): measured matched against the unchunked twin,
  chunk 1 won at kper 64 (gfx942 #16-class 256 x 128 1.45, 128 x 64 1.09; gfx950 256 x 128 1.25) and lost at kper
  16 on every tile and both targets (0.85-0.98). Below it autotune is not offered the twin, so it cannot pick it on
  noise. kper 32 is not measured (it folds as often as kper 16).
- Why twins: chunking costs where Stream-K does not repay it. The second accumulator set and its folds cost the
  main kernel 4-10% a tile on gfx942 (256 x 128: 265 to 411 unified VGPRs, the totals in AGPRs; 3.5% even with no
  fold) and 2-15% on gfx950 (VGPRs bind occupancy there). Stream-K repays it on long reductions with a nearly
  empty last round (gfx942 #16-class layer, reduction 1024: 1.43 against the unchunked tile; gfx950: 1.25) but
  not on reductions of 256 (gfx942 0.96) or where the last round is over half full (gfx950: Stream-K off on most
  layers).
- Stages (knob `stage`, the same descriptor and kernel; catalog entries fix `main`; unit and reduce only for
  chunk 1). `main` computes whole tiles
  (workgroup i: tile i of the grouped raster). The tail is the last `tail` tiles; unit and reduce take tail and the
  piece count from their execute-time grid (no argument). A tail tile's NC chunks are cut into c pieces at chunk
  boundaries. `unit` (grid tail x c): piece 0 folds its chunks as main does and stores its running total; a later
  piece stores each chunk's sum apart (a range not starting at chunk 0 cannot be pre-summed without changing the
  association). `reduce` (grid tail x RG; RG = bm bn / (4 x threads) workgroups a tile, 4 elements a thread, every
  partial loaded before the adds) starts from the prefix total, adds the chunk sums in chunk order, rounds once and
  stores through the main output path and epilogue. On a tile that is not a Stream-K tile unit and reduce compile
  to an empty kernel.
- Workspace (`sk_partials`, declared at plan build, the same for every device of the target): a 256-byte header
  (the prefix's chunk count, written by the unit stage), then per tail tile NC - NC / c + 1 partial tiles. For a
  tail of at most slots / c tiles the largest need over c is the bound (c = 2: slots / 2 x (NC / 2 + 1) tiles),
  slots = the target's largest CU count (gfx90a 110, gfx942 304, gfx950 256) x the workgroups a CU the tile's LDS
  allows: 256 x 128 on gfx942, 760 tiles of 128 KiB (95 MiB). Carved per plan from hipDNN's workspace; a device
  whose need passes it runs Stream-K off (same bits either way).
- Schedule, at execute (the shared engine's runtime schedule): at the first execute on a device the engine reads
  the device's CU count (cached per device) and each launch's workgroups a CU from its compiled resources (unified
  VGPRs, LDS, waves a workgroup; computed at prepare), and the plan's schedule decides, once per (plan, device),
  logged: slots = CUs x workgroups a CU, tail = tiles mod slots, c = min(NC, slots / tail). On when the main
  kernel is chunked and c >= 2 (the last round at most half full; derived, no knob): main on grid tiles - tail
  (skipped when 0), unit on tail x c, reduce on tail x RG. The tail then takes ceil(NC / c) / NC of a round
  instead of a full one. Off: main as prepared, unit and reduce skipped.
- Determinism: fixed split given (shape, variant, device CU count); fixed-order reduce; no atomics, no waits between
  workgroups; and, by the chunked sums, the same result for every split, including none (checked bit for bit by
  the kernel test: main on all tiles against main, unit and reduce on a 3-tile tail for 2, 3 and NC pieces).
- Measured (gfx942, 256 x 128, before the parallel reduce and the 4-k-tile chunk minimum): main plus unit beat the
  unsplit plan (#16-class layer 197 against 302 us; BLAS 181-190), but a reduce of one workgroup a tail tile with
  serial loads took 66-250 us and lost it all.
- The existing split-K plan (split 1) picks its split from the device at plan build; on chunked variants it can
  split at chunk boundaries the same way (same bits as unsplit) and take its split at execute too (follow-up).

### Raster

Kernel params `xcds` and `group`, set by the planner (`gemmRasterFor`); no knob.

- Order: the tiles form a grouped raster (`std.grid.grouped`): groups of `group` row tiles walked column by column,
  so the tiles in flight share A rows and B columns. `main`, `unit` and `reduce` use the same raster (the Stream-K
  tail is its last tiles).
- XCDs (gfx942, gfx950): the hardware deals a dispatch's workgroups round-robin over the XCDs, each with its own
  4 MB L2: workgroup w runs on XCD w % xcds as that XCD's (w / xcds)-th. Without a remap, consecutive raster tiles
  (the ones that share panels) land on different XCDs and each XCD's L2 fetches the shared panel again: on a
  gfx942 backward-data layer of 40000 x 256 positions x channels, reduction 1024 (NCHW, 64 x 64 tiles, 4 row tiles
  a group), each activation panel was read by 4 XCDs, 5.4x hipBLASLt's DRAM read requests. The `main` stage
  therefore maps workgroup w to raster tile start(x) + w / xcds, x = w % xcds, giving XCD x a contiguous run
  (the first total % xcds XCDs one tile more; a bijection for any grid size, as the implicit-GEMM family's
  `xcd` order). `xcds` is the device's XCD count (`device_units::xcdCount`: MI300X / MI325X / MI355X 8,
  MI300A 6, MI308X 4, a one-XCD partition 1); split plans pass 1, since a split grid's flat workgroup order (x
  fastest, the split along y) is not the tile order. Targets with one L2 compile no remap.
- Group size: one L2 runs about one tile a compute unit of its XCD at once (W = CUs / xcds: 38 on gfx942, 32 on
  gfx950, the whole die on gfx90a). As a block of g row tiles x W / g column tiles they read g A panels of bm rows
  and W / g B panels of bn columns, fewest bytes at g = sqrt(W bn / bm): `group` = round(sqrt(W x bn / bm)),
  clamped to 1 .. the row tiles (64 x 64 tiles: 6 on gfx942 and gfx950, 10 on gfx90a). The square root makes
  the choice insensitive to the workgroups a CU (2x occupancy: 1.4x the side). Before it was 8 everywhere.
- Cost: two 32-bit divisions by `xcds` once a workgroup (about 40 scalar and 8 vector instructions outside the
  loop); 2 SGPRs of arguments.

## TF32-class siblings

Four engines, one form each, as the implicit-GEMM family's siblings (`../igemm`): `jitkc:conv_gemm_{fwd,bwd}_tf32`
(bf16x3, the default) and `jitkc:conv_gemm_{fwd,bwd}_xf32` (native xf32, opt-in). They serve fp32 graphs only, with
the exact engines' gates, planner, tiles, split-K, Stream-K tail and fusion, and carry the `tensor_core` note: a
caller that deselects it never gets either. Their descriptors are `conv_gemm_{fwd,bwd}_{tf32,xf32}.jitkcd.json`
(knob `math`); the kernel file is the same.

- bf16x3, the default on every GPU (gfx90a, gfx942, gfx950, gfx11, gfx12, gfx1250): one algorithm on every family,
  so a graph gets the same TF32-class arithmetic wherever it runs. The plan runs `conv_tf32_split` first. It writes
  the read activation as [hi | hi' | lo] and the filter as [hi | lo | hi'] along the reduction (hi the
  round-to-nearest-even bf16 of the value, lo that of the remainder, hi' = hi with infinities zeroed), packed in the
  activation's own layout: [positions][3r] (NHWC), [n][3r][S] (NCHW), the filter [K][3C] forward and [3K][C]
  backward data. The kernel then runs its bf16 tile with the reduction channels tripled (the planner passes C = 3C
  forward, K = 3K backward data, and plans splits and the Stream-K chunks on that problem). The f32 sum of the 3r
  products is hi hi + hi' lo + lo hi' for every element pair: lo lo is dropped (about 2^-16 relative a product), and
  an infinite operand stays infinite through hi hi alone. The output stays f32. Every 16-bit tile of the exact
  engine is in its catalog, with the chunked twins of the two-stage tiles.
- bf16x3 in registers (knob `operands` f32; the planner's form on gfx11 and gfx12, `gemmSplitsInRegisters`): no
  pass. The kernel loads the graph's f32 tensors, and each loader splits its elements at the LDS store into the
  same three parts (`convc.bf16`), written to a tile of 3 x bk bf16 columns a row: the activation's [hi | hi' | lo],
  the filter's [hi | lo | hi'] for every k-step of bk f32 channels, so each MFMA / WMMA k-step pairs the parts as the
  pass does. One compare an element finds infinities and NaNs; where a commit has none (finite data always), its
  stores take `split3_finite` (about 8 VALU an element: the clamp, the integer rounding with value(hi) kept in the
  high half, the subtraction, the rounding of lo, the halves packed), else a branch computes `hi_sat` / `lo` /
  `finite` as the pass does. A transposed operand loads in reduction order (`red`): row-order chunks would put
  three plane stores a row on the lanes' shared banks. The planner passes the graph's channel count and no split workspace; split-K plans
  run on the untripled reduction. Its catalog: bk 16 and 32 tiles whose 3 x bk columns fit gfx11 / gfx12's 64 KiB
  of LDS (128 x 64 and 64 x 128 at bk 16 two stages, 128 x 128 on 2 x 4 waves, 64 x 64, 32 x 64; 64 x 256 and
  256 x 64 one stage; 64 x 64 at bk 32); every one compiles without spills on gfx1151 and gfx1201.
  - Why per target. The pass reads the activation once and writes its parts (about 12 bytes an element, with the
    kernel's extra 2 bytes a read), which costs about as much as the GEMM on RDNA's memory: on gfx1201 the bf16x3
    kernel of a 40000 x 256 x 1024 layer takes 779 us and the pass moves about 0.4 GB at about 0.6 TB/s. The split
    in registers costs VALU instead: a 128 x 64 tile with 16 f32 channels a k-step issues about 250 VALU against 24
    WMMAs a k-step on gfx1201 (the pass's tile: about 46 VALU for the same WMMAs). On gfx950 the same split puts
    435 VALU against 48 double-K MFMAs in a 256 x 128 tile's loop (about 1740 VALU against 1536 MFMA issue cycles a
    wave) and grows the tile's LDS from 61440 to 88064 bytes (one workgroup a CU instead of two), while the pass
    costs 60-80 us on the 40000 x 1024 activations at 6-8 TB/s. CDNA, and gfx1250, keep the pass.
- xf32 (gfx942 only, the only target with the xf32 MFMA), opt-in: the engines decline every graph unless
  `HIP_KERNEL_PROVIDER_JITKC_CONV_XF32` is set (to anything but empty, `0`, `false` or `off`; the same variable gates
  the implicit-GEMM `_xf32` siblings, `../common/JitkcConvXf32.hpp`). The f32 tile runs on the 16x16x8 xf32 atom.
  Each operand element is rounded to TF32 once, at its LDS store, half up on the magnitude (2^12 added to the 13
  dropped mantissa bits, which are then cleared: the half-ulp bound of nearest-even, ties away from zero), a NaN
  replaced by the canonical quiet NaN; four VALU operations an element. LDS rows are padded by 2 elements, as the
  exact f32 tiles (the atom reads two elements of a row a lane, 8 bytes: rows BK + 2 dwords apart put the 16 rows
  of a read pass on distinct bank pairs; a pad of 4 made them 2-way). Its catalog is the exact engine's f32
  matrix-core tiles.
- Tolerance: one TF32-class row for both forms, set by the worse (xf32), in their `.test.json` files (`dot`, f32,
  0.04 at n_ref 4608; the derivation is in the row).

### What differs when xf32 is opted in (gfx942)

xf32 is a different arithmetic from the default bf16x3, not a faster form of it:

- Precision. xf32 keeps 10 explicit mantissa bits of each operand (at most 2^-11 relative an operand, so about 2^-10
  a product); bf16x3 keeps about 16 and drops only lo x lo (about 2^-16 a product). On uniform [-1, 1] operands (a
  CPU replay of 4e6 products): xf32 errs by 8.7e-5 root mean square a product, at most 9.4e-4 relative; bf16x3 by
  1.26e-6, at most 2.7e-5. A sum of n products: about 5.9e-3 against 8.6e-5 at n = 4608, a factor of 69. Half up and
  nearest-even give the same statistics (only ties differ, 1.3e-4 of the values).
- Special values. Both propagate NaN (xf32 as the canonical quiet NaN, bf16x3 with its high payload), Inf x finite
  as Inf, Inf x 0 as NaN, and a denormal operand times Inf as Inf (no flush), as PyTorch. One xf32 exception: a
  denormal whose bits all lie in the 13 bits TF32 drops becomes 0, so times Inf it gives NaN. The MFMA on a raw
  operand truncates everything below 2^-136 to 0 (MI325X probe: 2^-149 x Inf is NaN, 2^-127 x Inf is Inf); the
  kernel rounds first, so a magnitude below 2^-137 becomes a zero of its sign and one from 2^-137 to 2^-136 becomes
  2^-136.
- NaN operands stay NaN. The xf32 MFMA drops the 13 bits before it classifies an operand, so a raw NaN whose
  payload lies only in them (a signalling NaN: 7f800001, 7f801fff) would read as Inf of its sign, and the rounding
  add alone would turn such a NaN into Inf (7f800001 to 7f800000) or an all-ones payload into a zero (7fffffff to
  80000000). The guard at the LDS store (`fcmp uno`, then a select of 7fc00000) replaces every NaN, whatever its
  payload, by the canonical quiet NaN, and every operand that reaches the MFMA has its 13 low bits clear, so the
  MFMA's drop never meets a NaN payload. The implicit-GEMM `_xf32` siblings' rounding (`std.mfma`, nearest even)
  sets the quiet bit (bit 22, kept) on every NaN, which covers the same case.
- Near the top of the range both keep finite operands finite: bf16x3's split saturates the high part of a value at or above bf16's overflow
  (3.3962e38) at the largest finite bf16 (`convc.bf16` `hi_sat`, in `conv_tf32_split`), and its low part carries
  the rest; xf32 keeps an operand finite below 3.4028e38 (where TF32 rounding overflows) and makes it Inf above.
- Results are therefore not bit-equal to bf16x3 on any GPU; a caller that needs gfx942 to agree with the other
  families keeps the default. bf16x3 itself gives the same bits on gfx942 and gfx950 at one knob vector (the kernel
  test's tf32parity mode: every output hash and special operand equal across the two).
- bf16x3 in registers (gfx11, gfx12) forms the same parts and the same products as the pass, so its precision and
  special values are the pass's. Its sums are not bit-equal to the pass's: the pass's tripled reduction adds every
  hi x hi product first and the cross terms after, where the in-register tile adds the three products of each
  k-step's channels together (the accumulation order differs, not the error bound).

## Fusion

Forward: the shared pointwise chain (bias, scale, residual in any layout, scalars, activations) at hook `y` on
(n, k, z, p, q), at the f32 accumulator before the single rounding. The kernel decodes (z, p, q) from the position
only when a chain is attached, and unused coordinates fold away. Split plans run the chain on the reduce.

## Strengths and weaknesses

- Strengths: no gather, no staging and no workspace for unsplit plans; NCHW served in one launch across images;
  any channel count (masked tails, 1-element vectors); deterministic split-K; every target has the fma tile.
- Weaknesses:
  - NCHW positions an image are loaded one element wide when S is odd (S = 49, 196): correct, more load
    instructions.
  - The epilogue stores one element per lane (no LDS-staged 16-byte stores).
  - NCHW problems whose image is too large for a 31-bit window (about 1 GiB a tile spans) are declined.
  - Exact fp32 on gfx11 / gfx12 runs only the fma tile (gfx1250 runs fp32 on its exact 16x16x4 WMMA); the
    bf16x3 sibling runs fp32 graphs on their bf16 WMMA when TF32-class math is allowed.
  - bf16x3 on CDNA and gfx1250 reads and writes the operands once more (the split pass) and the kernel reads 6 bytes
    an element instead of 4: it pays where the GEMM is compute-bound, not on short reductions. On gfx11 / gfx12 the
    split runs in registers (no pass) at about 8 VALU an element a tile, and its tiles hold 3 x bk LDS columns.

## Numerical precision

- fp32 accumulation for every type; one rounding at the store (or at the reduce for split plans).
- MFMA and WMMA accumulate in the hardware's order within an atom; fma tiles add products in reduction order with
  fused multiply-adds. Split plans add the splits in order, so every plan is bitwise repeatable.
- fp32 runs the fp32 MFMA atoms (full fp32 products) on the exact engines. Reduced-precision math runs only on
  the TF32-class siblings (section "TF32-class siblings"), which declare the `tensor_core` numerical note, as cuDNN
  states its TF32 plans: a caller that excludes that note never gets them.
- NaN and Inf propagate as in PyTorch: masked lanes read 0 only outside the problem, so every product of the
  convolution is formed (Inf x 0 is NaN, a NaN input makes its outputs NaN). The kernel tree test checks it.
- Fused epilogue activations follow the shared epilogue's accuracy (`../common/NOTES.md`).

## Comparison with MIOpen

Through the hipDNN MIOpen provider, pointwise convolutions reach MIOpen's GEMM solvers (rocBLAS or hipBLASLt inside
MIOpen) where MIOpen is built with them, and its implicit-GEMM solvers otherwise. This engine is the explicit-GEMM
form with no BLAS dependency; it has not been timed against MIOpen.

## Prior art considered

- The hip kernel provider's explicit-GEMM conv engines on hipBLASLt and rocBLAS (`ConvGemmFormulation`): the
  one-by-one pixel-rows (NHWC) and channel-rows (NCHW, strided-batched over images) forms. This engine keeps the
  NHWC form and replaces the per-image batch with one GEMM over all positions.
- jitkc's `std.block.gemm` and its reference kernel `tests/kernels/gemm_blocks` (grouped raster, deterministic
  split-K): the main loop, LDS layouts and atoms.
- The implicit-GEMM engine (`../igemm`): split planning (`igemmSplitsFor`) and the reduce launch pattern.
- CUTLASS's FastDivmod (Granlund-Montgomery magic division, via `std.index`) for the cross-image column decode.

## Status and measurements

Merged state (users/brpepers/jitkc_convs-gemm at 3184c014cb3, jitkc_convs integration run 10): the fused two-stage
main loop, the padding-tile skip, one-workgroup-a-CU f32 tiles, the deterministic Stream-K tail (chunked sums,
pieces with an in-register prefix, parallel reduce; bit-equality verified on gfx942), the chunked / unchunked twins
of the f32 two-stage tiles with the kper >= 64 rule. CPU gates pass (compile of every direction, layout, type and
atom on gfx906, gfx908, gfx90a, gfx942, gfx950, gfx1030, gfx1151, gfx1201, gfx1250; zero scratch and spills;
budgets; the kernel-tree checks).

Measured, f32 NCHW pointwise layers (internal real-model corpus), what autotune picks, timed as whole executes
(engine time; gfx942 MI325X; BLAS = the hipBLASLt conv engine; speedup = the other side's time / ours):

| Layer (class) | gfx942 against BLAS | gfx942 against the engine before this work | gfx950 against the engine before |
|---|---|---|---|
| #3 forward, C 1024, 40000 positions | 1.46 | 1.05 | 1.01 |
| #14 backward data, C 1024 | 1.08 | 1.01 | 0.99 |
| #18 backward data, 640000 positions, C 64 | 1.01 | 1.04 | 0.96 (near-tie pick) |
| #37 forward, K 1024 | 0.97 | 0.95 (near-tie / order bias) | 1.00 |
| #39 forward, C 64, 640000 positions | 0.95 | 1.00 | 1.00 |
| #16 backward data, C 256, K 1024 | 0.91 | 1.07 | 1.00 |

gfx950 against BLAS was not measured in this work. 16-bit layers are unchanged by it (controls 0.99-1.01); bf16
NCHW measured 1.55x BLAS before it. The #16-class layer gains most from Stream-K (the chunked twin 1.45 against the
unchunked one on gfx942, 1.25 on gfx950).

TF32-class siblings (correct on gfx90a, gfx942 and gfx950 in integration run 11). Measured on the same six layers,
autotune, whole executes, medians of 9 alternating rounds (speedup = the other side's time / ours):

| Layer (GEMM M x N, reduction) | gfx942 xf32 against exact | gfx942 bf16x3 against exact | gfx942 xf32 against hipBLASLt TF32 | gfx950 bf16x3 against exact |
|---|---|---|---|---|
| #16 backward data, 40000 x 256, 1024 | 1.46 | 0.79 | 0.62 | 0.79 |
| #37 forward, 40000 x 1024, 256 | 1.37 | 1.06 | 0.85 | 1.19 |
| #3 forward, 40000 x 256, 1024 | 1.40 | 0.75 | 0.51 | 0.78 |
| #14 backward data, 40000 x 1024, 256 | 1.63 | 1.11 | 0.95 | 1.18 |
| #18 backward data, 640000 x 64, 256 | 1.17 | 0.36 | 0.95 | 0.39 |
| #39 forward, 640000 x 256, 64 | 1.22 | 0.83 | 0.86 | 0.93 |

- xf32 reaches 126-151 TFLOP/s on the four compute-heavy layers, whatever the shape. Its main loop is VALU-bound
  by the TF32 rounding at the LDS store: on gfx942 the two-k-tile loop of the picked 128 x 128 x 16 tile issues
  380 VALU instructions (about 12 an element) for 64 xf32 MFMAs (the exact tile: 12 VALU for 128 f32 MFMAs).
  hipBLASLt's FAST_TF32 kernels (235-256 TFLOP/s on #16 and #3) pass the f32 operands to the xf32 MFMA as they
  are, so the instruction truncates (TensileLite source; their ISA was not captured here).
- bf16x3 pays the split pass: about 12 bytes an element of the read activation (an f32 read, a 3 x bf16 write,
  and 6 bytes read by the kernel in place of 4). It wins where the reduction is short against the output
  (#37, #14) and loses where the read activation is large (#3, #16: M x 1024; #18: 164 M elements, 0.36-0.39x).
  On gfx942 it is slower than xf32 on every layer (1.24-3.2x).

gfx950 16-bit double-K tiles and tr16 k-major reads (std.block.gemm v6), against the engine before them; gfx1201
bf16x3 split in registers against the pass. Autotune, whole executes (the pass included), medians of 9
alternating rounds, min-max of the rounds in brackets:

| Layer | gfx950 | gfx1201 (in registers against the pass) |
|---|---|---|
| f16 #47 forward NCHW, 262144 x 2048, 512 | 1.18 (1.16-1.18), 916 -> 779 us | |
| f16 #19 backward data NCHW, 32768 x 1024, 1024 | 1.36 (1.30-1.41) | |
| f16 #1 forward NCHW, 25088 x 1024, 1024 | 1.37 (1.35-1.38) | |
| bf16 #7 backward data NHWC | 1.06 (1.06-1.07) | |
| bf16x3 #16 backward data, 40000 x 256, 1024 | 1.21 (1.19-1.22) | 1.38 (1.38-1.44), 1414 -> 1022 us |
| bf16x3 #3 forward, 40000 x 256, 1024 | 1.12 (1.09-1.14) | 1.99 (1.98-2.05), 1403 -> 707 us |
| bf16x3 #37 forward, 40000 x 1024, 256 | 1.23 (1.22-1.24) | 1.31 (1.31-1.32) |
| bf16x3 #14 backward data, 40000 x 1024, 256 | 1.28 (1.24-1.30) | 0.94 (0.93-0.96) with row-order operands; 1.34 (1.32-1.35) over that after the fix, 1057 -> 787 us (below) |
| bf16x3 #18 backward data, 640000 x 64, 256 | 1.01 (1.01-1.01) | 3.40 (3.39-3.43), 4794 -> 1409 us |
| bf16x3 #39 forward, 640000 x 256, 64 | 1.03 (1.02-1.04) | 1.64 (1.64-1.64) |
| controls (f32 #37, #16; bf16 #6 NHWC; gfx1201 f16 #47, f32 #37) | 1.01, 1.00, 0.97 | 1.00, 1.00 |

- gfx942 (nothing changed there): every item 0.98-1.02x.
- bf16 #6 on gfx950 (0.97, 711 -> 737 us) is an autotune near-tie: the port's pick (128 x 128 one stage) tuned
  2% faster than the base's 256 x 128 tile and ran 3% slower.
- gfx1201 bf16x3 #3 (707 us) and #16 (1022 us) now run faster than the best exact-f32 BLAS kernels measured on
  that GPU for the same layers (870 and 822 us), where the pass made them 1.6-1.7x slower.
- #14 on gfx1201: its 256 x 64 tile reads the filter transposed, and with row-order chunks each of a chunk's rows
  took three conflicting plane stores (tuned at 1.11 ms, the forward layer's same tile 0.76 ms). In registers,
  transposed operands now load in reduction order (conflict-free stores): #14 1.34x (1.32-1.35) and #16 1.40x
  (1.38-1.41) over the row-order form, #3 1.00, controls 1.00 (A/B 68867911); against the pass's 974 us (another
  node) #14 is about 1.24x.

Coverage-aware notes:
1. Purpose: pointwise convolutions without a BLAS library.
2. Real gap: the class is real (about a third of corpus usage weight).
3. Other engines: the BLAS engines where installed; `jitkc:conv_igemm` serves 1x1 as a one-tap implicit GEMM at
   about half BLAS's speed on the median shape.
4. Fix cost: the remaining gaps (NCHW big images, wrw, strided 1x1) are later phases.

## Next steps and deferred ideas

- Parked (the remaining f32 gaps to BLAS): (1) the output path: vector stores for unsplit MMA tiles, and an NCHW
  address path with one position decode a 16-column run instead of a divide per element (#39: the epilogue
  dominates a 4-k-tile reduction); (2) the XCD-aware raster ("Raster") is in, its timing pending; (3) trim the
  Stream-K unit stage's fixed cost (~8 us of prologue and partial store; #16); then global loads direct to
  registers for the operand that needs no transpose.
- Phase 2: backward weights (dW = dY^T X, split-K over positions) and strided 1x1.
- NCHW images past the 31-bit window: per-k-step window bases with two image resources.
- xf32 (decision pending): a cheaper rounding at the LDS store (round-half-up in two integer operations, or the
  instruction's own truncation as hipBLASLt does) to take the loop off the VALU; truncation doubles the per-operand
  error bound (2^-10) and needs the tolerance row re-derived.
- bf16x3 (decision pending): offer it only where no xf32 exists (drop gfx942 from its targets). The in-register
  split runs on gfx11 / gfx12; on gfx950 it is about 13% VALU-bound against the double-K MFMAs and its LDS halves
  the workgroups a CU, so the pass stays there until a timing says otherwise (a gfx950 A/B of the `operands` forms).

## Tests

- Kernel tree: `src/tests/engines/jitkc/conv/gemm/kernels/test_conv_gemm.cpp` (every tile class x layout x direction x
  type against an f64 reference, split partials summed on the host, NaN / Inf, an NHWC tensor past element 2^31),
  and `jitkc-tools run` cases (`kernels/conv_gemm/*.cases.json`).
- Host: `src/tests/engines/jitkc/conv/gemm/TestJitkcConvGemm.cpp` (accepted graphs, one refusal per gated field,
  planner, descriptor limits, score, order, the Stream-K plan and schedule).
- Stream-K, bit for bit: the kernel test's stream-k runs (main on every tile against main, unit and reduce on a
  3-tile tail; both directions and layouts, f32).
- Device: `src/tests/engines/jitkc/conv/gemm/TestGpuJitkcConvGemm.cpp` (the engines through match, prepare and launch,
  split plans with the reduce, fused chains).
- TF32-class siblings: the kernel test runs both forms on their matrix-core tiles (bf16x3 through the
  `conv_tf32_split` kernel as planned, the tripled reduction), every case and layout, split-K, NaN / Inf and the
  Stream-K bit-equality, graded by the TF32-class row; the host test checks fp32-only admission, each form's
  targets, bf16x3's split launch, regions, tripled channel count and schedule, and the `tensor_core` note.
