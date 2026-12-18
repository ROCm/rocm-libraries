<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# Depthwise convolution engines (jitkc)

> Engine ids: `jitkc:conv_depthwise_valu_fwd`, `jitkc:conv_depthwise_valu_bwd`, `jitkc:conv_depthwise_rows_fwd`,
> `jitkc:conv_depthwise_rows_bwd`, `jitkc:conv_depthwise_valu_wrw`, `jitkc:conv_depthwise_mfma_fwd`,
> `jitkc:conv_depthwise_mfma_bwd` · Descriptors: `src/engines/jitkc/conv/conv_depthwise_{valu_fwd,valu_bwd,rows_fwd,rows_bwd,valu_wrw,valu_wrw_fold,mfma_fwd,mfma_bwd}/`
> · Modules: `conv_depthwise_common/dw/{common,valu,rows,wrw,mfma,hankel}.lua` · Engines:
> `src/engines/jitkc/conv/depthwise/JitkcConvDepthwise{Valu,Rows,ValuWrw}.cpp` · Journal:
> [NOTES.md](NOTES.md)
>
> These engines are the jitkc ports of the hip kernel provider's `CONV_DEPTHWISE_*` engines. They build behind
> `HIPKERNELPROVIDER_ENABLE_JITKC` and compile each kernel at plan build.

## At a glance
- **What:** four engine families for depthwise convolution (one input channel and one output channel per group):
  - `VALU` and `ROWS`: bandwidth-bound vector-ALU kernels with register and LDS tiling.
  - `MFMA`: a CDNA matrix-core forward and backward-data kernel.
  - `VALU_WRW`: a deterministic partial-plus-fold backward-weights engine with vector-ALU configs and 4x4x4-MFMA
    ("Hankel") configs.
- **Covers:**
  - Directions: forward, backward data and backward weights.
  - Types: fp32, fp16 and bf16 with fp32 accumulation. MFMA and Hankel are 16-bit only.
  - Layouts: packed NHWC / NDHWC and NCHW / NCDHW.
  - Shapes: 1-D, 2-D and 3-D. MFMA and ROWS are 1-D and 2-D only.
  - Geometry: any stride, dilation and padding on the floors, and both convolution modes. The backward-weights
    engine also takes depth multiplier 2 (K = 2C) on its vector-ALU configs.
- **Runtime shapes:** every extent, padding, stride and dilation is a kernel argument. A kernel bakes only its
  variant, its tile and, where the variant needs it, the filter size and stride. The convolution mode (`flip`) is a
  runtime argument.
- **Large tensors:** the VALU floors switch to a 64-bit index body past 2^31 bytes. The rowtile core rebases per
  row, so it needs only rows below 2^31 bytes. The other tile cores need each image under 2 GiB and use 64-bit
  image bases. ROWS uses 64-bit plane bases.
- **Arches:** VALU, ROWS and the vector-ALU backward-weights configs run on every jitkc target, wave32 and wave64.
  MFMA and Hankel run on CDNA only (see their sections).
- **Precision:** fp32 accumulation, one explicit fused multiply-add per tap, and one rounding at the store. Every
  config is bitwise deterministic with no atomics. Backward weights folds its partials in a fixed order. Non-finite
  inputs give PyTorch's outputs (see [Numerical precision](#numerical-precision)).

## Selection guide

Autotune picks among every admitted config. This table shows which engine and config kind serves which regime, so
a reader can predict coverage and the likely winner.

| Regime | Engine (config kind) | Arch |
|---|---|---|
| fwd / unit-stride bwd, 2-D, 16-bit, NHWC or NCHW, 3x3-9x9 (stride 2: 3x3, 5x5 fwd) | `MFMA` | CDNA (see the MFMA section) |
| fwd, NHWC 2-D, 3x3/5x5/7x7, stride 1 or 2, any dtype | `VALU` `rowtile` (f16 via `v_fma_mix_f32`) | all |
| fwd / unit-stride bwd, NHWC 2-D, 3x3 halo, 5x5 and 7x7 fused, 9x9 LDS; NDHWC 3x3x3 | `VALU` `microtile` / `fused` / `lds` | all |
| fwd / unit-stride bwd, NCHW 2-D 3x3, 5x5, 7x7 (plane tiles, small whole planes) | `VALU` `lds` (channels-first) | all |
| anything depthwise: any filter, stride, dilation, 1-D/2-D/3-D, >2 GiB | `VALU` `floor` | all |
| strided bwd-data, 2-D, 3x3/5x5/7x7 at stride 2 | `VALU` `phase` | all |
| strided bwd-data, any filter, any stride, 1-D/2-D/3-D | `VALU` `gather` | all |
| fwd NCHW 1-D/2-D with dilation, 1xk rows (1x3 to 1x31) | `ROWS` `tile` / `band` | all |
| strided depthwise ConvTranspose1d (bwd-data, row-separable), NCHW or NHWC | `ROWS` `phase` / `lanes` | all |
| wrw, NHWC 2-D 16-bit, 3x3/5x5/7x7, stride 1 or 2 (both axes) | `VALU_WRW` `hankel` | CDNA (see the Hankel section) |
| wrw, NHWC 2-D, 3x3/5x5/7x7, unit width stride, any dtype | `VALU_WRW` `vtile` | all |
| wrw, 3x3/5x5/7x7/1x4/1x31/3x3x3, either layout | `VALU_WRW` `tile` | all |
| wrw, anything depthwise (multiplier 1 or 2) | `VALU_WRW` `floor` | all |

## Why it exists
- Depthwise layers are memory-bound. A per-group implicit GEMM has a 1x1 channel tile per group and wastes almost
  all of it, so dedicated kernels are the only route to a bandwidth-limited time.
- The vector-ALU forward and backward-data cores derive from hipconv's hand-written VALU depthwise kernels (the
  same code MIOpen's direct depthwise solver uses). They add the filter reflection for backward data and reworked
  code generation. ROWS reimplements techniques from open MIOpen RDNA pull requests: channel-row blocks, scalar
  filters, and stride-phase ConvTranspose1d.
- On CDNA a vector-ALU 7x7 kernel cannot keep up with matrix-core depthwise. That is why `MFMA` exists, and why
  `VALU_WRW` carries the Hankel configs.
- No other engine serves depthwise backward weights at speed: GEMM and naive forms run it at a small fraction of
  its bandwidth floor.

## How it works

### VALU forward and backward data
- Every config computes a forward convolution of `in` into `out`.
  - Backward data at unit stride is the forward convolution of dy with the filter reflected and the padding
    mirrored (`pad' = dil (k - 1) - pad`). True convolution reflects once more, so the two reflections cancel.
  - The reflection is the runtime `flip` argument. A tile loads its taps in either order under one uniform branch.
- Backward data at stride above 1 runs only on two variants:
  - `gather`: one thread per dx element, summing over the taps that land on it, with no zero upsampling.
  - `phase`: blocks in which a thread owns the S x S dx pixels that share one dy window.
- Cores:
  - **Floors:** the W-strip floor (channels-last) and the one-element-a-thread floor (channels-first). Both take
    any filter, stride and dilation.
  - **`microtile`:** a register 2-D halo, no LDS.
  - **`fused`:** an LDS block stage plus a register micro-tile.
  - **`lds`:** an LDS stage with taps read from LDS. It is register-light, which suits big filters and 3x3x3. The
    channels-first `lds` plane tiles include whole small planes per block.
- **`rowtile`:** each lane owns a TH x TW output tile of 1 or 2 channels.
  - It streams the input rows through registers: each row feeds every output row for which it is a filter row.
  - It takes its spatial tile from the block index and uses no LDS.
  - For fp16 the operands stay 16-bit and the backend folds both conversions into `v_fma_mix_f32`, at half the
    operand registers. bf16 widens by a shift.

### ROWS forward and backward data
- Every block works inside one channel row or plane, so the filter is uniform across the block and is held in
  scalar registers.
- **Forward** (channels-first, 1-D and 2-D):
  - `tile` is a plane tile. `band` is a band of whole rows, with no tile edge along the width.
  - Both stage the input halo in LDS as fp32.
  - With dilation d, each thread's outputs step along the dilation grid. Neighbouring outputs share inputs, so a
    patch row costs RW + KW - 1 LDS reads, not RW x KW.
  - Any stride, dilation and padding.
- **Strided backward data:** a strided 1-D (or height-1, row-separable 2-D) depthwise convolution is a depthwise
  ConvTranspose1d, and its backward data runs by stride phases.
  - With `i + pad = s q + r`, `dx[i] = sum_m w[r + s m] dy[q - m]`. No multiply is spent on a skipped tap, and no
    index needs a modulo.
  - `phase` uses a block per row, channels-first or channels-last.
  - `lanes` (channels-last) puts the lanes over (position, channel) with the channel fastest, so dy loads and dx
    stores are contiguous for any channel count.
- **Unit-stride backward data** runs as the reflected forward form.
- A runtime-size filter (`kh = kw = 0`) loads four taps per vector load.

### CONV_DEPTHWISE_MFMA_FWD / BWD (`jitkc:conv_depthwise_mfma_fwd`, `jitkc:conv_depthwise_mfma_bwd`)

**Algorithm.** Depthwise convolution on CDNA matrix cores, 16-bit inputs, fp32 accumulation.
- *Channels-last core (channel-diagonal).* One MFMA multiplies a filter row by an input row. The A operand holds
  the filter row's taps as a one-hot diagonal over an 8-channel granule; the B operand holds the input row, one
  16-byte channel granule per lane; the result is 8 channels x 32 output columns. The off-diagonal products are
  zeros; in a memory-bound kernel they cost no time. A filter row takes `ceil((kw + 1) / P)` passes, with
  P = K / 8 input positions a pass. A wave streams down the image with one 16x16 fp32 accumulator per filter
  row, used as a ring: output row y collects input rows `y - pad .. y - pad + kh - 1`, then is stored.
- *Channels-first core (Toeplitz).* Channel pairs lie along the MFMA's K and the filter row is a Toeplitz B
  operand. One MFMA gives 2 channels x 128 columns and covers a filter row up to `kw = P + 1 - 7 S` in one pass.
  Each wave loads its own rows with unaligned 16-byte loads; no LDS.
- *Atoms.* 16x16x16 on gfx908 (fp16), gfx90a, gfx942 and gfx950. 16x16x32 dense on gfx950, and the 2:4-sparse
  `smfmac` on gfx942 for the channel-diagonal core: its taps hold at most one nonzero per 4 channels, so they
  compress exactly. The channels-first input operand is dense, so channels-first uses the 16x16x16 atom on gfx942.
- *Stride and direction.* Forward at stride 1, and stride 2 for 3x3 and 5x5 (the block stages the 64 + halo input
  columns its 32 outputs read). Backward data at unit stride, as the forward convolution of dy with the
  reflected filter and mirrored padding; strided backward data goes to the VALU `phase` and `gather` forms.
- *Narrow images* share the MFMA columns (`fold`: up to 4 images channels-last, up to 8 channels-first).

**jitkc implementation.**
- Module `dw.mfma` (`conv_depthwise_common/dw/mfma.lua`) holds both cores and the streaming loop; the two
  descriptors (`conv_depthwise_mfma_fwd/`, `conv_depthwise_mfma_bwd/`) are thin and select the direction. The MFMA
  atoms come from the jitkc standard library (`std.mfma`: 16x16x16, 16x16x32, sparse `smfmac`).
- Knobs: `dtype` (f16, bf16), `layout` (NHWC, NCHW), `atom` (16, 32), `k` (3, 5, 7, 9; square filter), `stride`
  (1, 2 forward; 1 backward), `waves` (1-16, power of two), `depth` (1-4 rows in flight), `fold` (1, 2, 4, 8),
  `rows` (8-64 output rows a block), `fastnf` (0, 1; see precision). Filter extent, stride and the tile knobs are
  compile-time; every extent, padding and dilation is a runtime argument, and so is the convolution mode (the
  taps are loaded once per block, so the reflection is a select on the tap index).
- Catalog: 640 vectors, 384 forward and 256 backward data: per layout x stride x filter class a list of
  (waves, depth, fold, rows) tuples, x atom x dtype, reproduced from the HIP engine's catalog. Arch gates are
  descriptor constraints by target name.
- Launch: one kernel, block 64 x `waves` threads, grid `ceil_div(N, fold) x ceil_div(Ho, rows) x` the channel
  blocks (channels-last 8 x `waves` channels a block, which needs `C % (8 x waves) == 0`; channels-first takes
  any C). No workspace. The provider engine (`JitkcConvDepthwiseMfma.cpp`) parses the problem, gates every
  field and plans the launch.
- Code generation choices that keep the HIP engine's instruction mix:
  - The streaming loop runs whole U-step blocks plus one nested tail block, so the memory-wait pass sees
    complete steps and keeps loads in flight across them (a per-step guard that rejoins the loop forces a full
    wait at every step).
  - The row index enters each row's address arithmetic through `jitkc.opaque` (after `jitkc.uniform`), which
    keeps LLVM from strength-reducing the per-step offsets into loop-invariant vector registers; the row offset
    is computed once a row.
  - Channels-first edge tests are two row thresholds; output offsets carry validity as an out-of-range buffer
    offset, so out-of-image stores drop without exec-masked blocks.
  - Values needed only by the cold non-finite path are stashed in LDS, which keeps scalar-register pressure
    off the hot loop.
  - A scheduling barrier after each row's stores keeps them batched ahead of the next row's MFMAs.
- Fusion: the forward engine claims a depthwise convolution followed by a pointwise chain (the conv engines'
  epilogue menu). The epilogue runs on each fp32 accumulator element before the single rounding, under
  `jitkc.fast_math("contract")` (multiply-add pairs contract into FMAs). The backward engine declines fused graphs.

**Numerical precision.**
- 16-bit products are exact in fp32 and accumulate in fp32 inside the instruction; one rounding at the store.
  Every config is bitwise repeatable; no atomics.
- gfx90a (and the gfx908 bound) fp16 MFMA flushes denormal inputs: a hardware property. The device tests add a
  per-tap term of 6.11e-5 to the bound for f16 on those targets.
- NaN and infinity follow PyTorch's outputs: forward multiplies the zero padding (an infinite tap over padding
  gives NaN at the border); backward data sums only the dy that exist. The diagonal and Toeplitz operands
  multiply zero taps with real inputs, so a non-finite input would otherwise spread to the other channels of its
  granule or pair and to columns whose window covers it. With `fastnf` 0 (the default) each completed row folds
  its accumulators into a probe (`x * 0` sums); a wave ballot sets a scalar flag, and a flagged block is
  recomputed exactly on VALU after its stores. Cost, kernel time on gfx942 without the check / with it: geomean
  0.980-0.987 by direction and layout, 0.907 at the worst config. `fastnf` 1 keeps the HIP engine's behaviour
  (the leak) and is not in the default catalog.

**Status (gfx942 MI325X, against the HIP engine, usage-weighted over the internal real-model corpus).** Engine
time 1.030x forward and 1.018x backward data (matched configs 1.010x and 1.012x), with the non-finite check on;
accuracy at parity, bitwise repeatable. The slowest shapes are channels-first, all at 0.8x or better. Device
correctness passes on gfx908 (fp16), gfx90a and gfx942.

**Prior art.** The channel-diagonal idea is hipconv's (`ConvHipConv`, gfx950 1-D Toeplitz MFMA depthwise); the
HIP engine applied it to 2-D rows with an accumulator ring, added the channels-first Toeplitz core and the
sparse atom on gfx942. The jitkc engine ports that HIP engine; no code was copied from CK, rocKE or FlyDSL.

**Next steps.**
1. **Channels-last 9x9 at 16 waves (and 7x7 at 16 waves on gfx908) spill registers.** At 1024 threads a lane
   has 128 VGPRs (AGPRs included on gfx90a and later). The filter-row tap fragments stay live for the whole
   stream (9 rows x 5 passes x 2 VGPRs = 90 on the 16x16x16 atom; 54 on the gfx942 sparse atom; 108 on the
   gfx950 dense 16x16x32), next to a 36-VGPR accumulator ring, so every atom spills; the HIP engine spills the
   same way. Coverage: every shape these configs admit is also admitted by seven other channels-last 9x9 configs
   (8 waves and fewer), so no shape loses the engine; 16 waves only sets a 128-channel block. 9x9 depthwise
   occurs in public architectures (isotropic patch-mixer blocks at about 1.5K channels, mixed-kernel depthwise
   blocks) but not in the internal real-model corpus, and no gfx942 perf run selected a 9x9 config. The same
   16-wave tuple at 7x7 is the fastest config for a large-channel 7x7 shape on gfx942. Options under evaluation:
   keep, trim (no coverage loss), or fix by rebuilding the tap fragments per use from raw taps in LDS (about
   20 KB a block), which frees most of the 54-108 tap VGPRs.
2. Channels-first shapes below 0.95x on gfx942: per-shape reasons in the lane notes; the remaining gap is
   dependency wait, not instruction count.
3. Deferred as in the HIP engine: strided backward data and 3-D on matrix cores.

### VALU_WRW (backward weights)
- **Schedule (all configs).**
  - The reduction over images x output depth x output rows is cut into partitions.
  - The partial kernel (the engine's UKDs) sums one partition per output channel and tap, in fp32, into a
    workspace region laid out [partition][K][taps].
  - The fold (`conv_depthwise_valu_wrw_fold`, the engine's auxiliary kernel) adds the partitions in a fixed order,
    with 16 loads in flight per thread, and rounds once into dw.
  - With one partition, the partial kernel writes dw itself with the same rounding. There is then no workspace and
    no fold.
- **Partitions (the engine's planner, host-only).**
  - A config's `bpc` sets the blocks per dispatch unit (0 means 4).
  - At `fill` 1 the planner trades partitions for whole rounds. Of target / 2 .. target partitions, it takes the
    count with the fewest rounds of blocks over the units times rows per partition, and the most partitions on a
    tie. `fill` 0 keeps the target.
  - The tiles and vector tiles ship at `bpc` 0, 1, 2 and 8 and at both `fill` values, and autotune picks.
  - Workspace is partitions x K x taps x 4 bytes.
- **`floor`:** any filter, stride, dilation and padding, 1-D to 3-D, both layouts, multiplier 1 or 2.
- **`tile`:** compile-time filter (3x3, 5x5, 7x7, 1x4, 1x31, 3x3x3), with every tap's sum in registers and dy read
  once per position.
  - At unit width stride and dilation, x is read in 8-column register strips. A filter row outside x is skipped
    under a branch that is uniform per wave where the row is.
  - Otherwise each position adds every tap's product.
  - Multiplier 2 is available for the 2-D square filters.
- **`vtile`:** channels-last, unit width stride and dilation.
  - A thread owns `cv` consecutive channels (one vector load per column) and every tap's sum of each.
  - It walks its rows in strips of `strip` columns. The row lanes' sums are added through LDS in lane order.
- **`hankel`:** the 4x4x4-MFMA configs, below.

#### `hankel` configs (`jitkc:conv_depthwise_valu_wrw`, variant `hankel`)

**Algorithm.** Depthwise backward weights for NHWC 2-D 16-bit, 3x3, 5x5 and 7x7 filters at stride 1 or 2,
on the 4x4x4 MFMA with 16 channels as the instruction's 16 blocks. For input row y, channel c and a 4-column
step q:

```
A[s][k] = x[y][S (q + k) + s - pw]        (Hankel: the tap column shift s)
B[k][r] = dy[(y + ph - r) / S][q + k]     (the filter rows' dy rows; zero where S does not divide)
C[s][r] += sum_k A[s][k] B[k][r]          (= dw[c][r][s] over this row and step)
```

Filters past 4 taps tile into 4x4 tap groups, each with its own accumulator. The dy rows sit in an LDS ring of
`KH + G - 1` slots plus a zero slot. At stride 2 each x row is staged as two phase rows (even and odd columns),
so `A[s][k]` is phase `s % 2` at `k + s / 2`: again a shift along one row, read as one 64-bit window a lane.

The schedule is the engine's partial-plus-fold one: the reduction over images x output rows is cut into
partitions; the partial kernel writes fp32 sums per (partition, channel, tap) into a workspace laid out
`[partition][K][taps]`, and the fold auxiliary adds the partitions in a fixed order and rounds once. With one
partition the partial kernel writes dw directly (no workspace, no fold).

**jitkc implementation.**
- Module `dw.hankel` (`conv_depthwise_common/dw/hankel.lua`); `dw.wrw` dispatches the `hankel` variant to it, and
  the fold auxiliary is shared unchanged with the VALU variants.
- Knobs on top of the wrw descriptor's: `hankel` (schedule `q<cols>g<rows>w<groups>`: q output columns a tile,
  4-64 in steps of 4; g rows a step, 1-4; w channel groups of 16 per block, 1/2/4), `hstride` (1, 2), `form` (0, 1),
  with `filter`, `bpc` (blocks per dispatch unit: 1, 2, 4) and `fill` (whole rounds of blocks) shared with
  the VALU variants. Lets derive the LDS pitches, ring slots and size; constraints gate the arch (gfx90a, gfx942,
  gfx950; gfx908 fp16 only) and the LDS size (64 KiB; 160 KiB on gfx950).
- Applicability: NHWC 2-D, multiplier 1, the vector's filter and stride on both axes, unit dilation,
  `C % 8 == 0`, x and dy 16-byte aligned, each image under 2^31 bytes.
- Two kernel bodies (`form`) compute the same products in the same order. Form 0 lets any thread stage any unit
  of the step's rows; form 1 stages whole rows a wave through per-row buffer resources (a row outside the image
  or partition has zero records, so its loads read zeros) and computes each lane's column and LDS offsets once
  per tile.
- Hot loop, as the HIP engine's form 1:
  - The column mask is applied only on the tile that crosses `wo`. The row loop of a tile is built twice, masked
    and plain, behind one block-uniform branch on `q0 + q > wo`, so a tile of whole columns issues no mask
    instructions. (A branch per step around the products costs registers: both copies stay live in one loop.)
    The HIP engine compiles `CONV_DW_COLMASK` per problem; the jitkc vector serves every width at run time.
  - A padding row (outside the image) skips its products. All it could add is NaN, where the lane's dy column
    holds an infinity or a NaN (0 x inf), so it reads the lane's B words once and sets NaN in those sums: no MFMA
    and no x staging for padding rows, with PyTorch's non-finite behaviour kept.
  - Form 1 loads and stores only the rows a wave owns that are staged (an x row inside the image and before the
    tile's last row, a dy row entering the ring), behind block-uniform branches; the last step stages nothing.
    The staging transposes sit outside the MFMA path.
  - Result on gfx942 (bf16 7x7 `q16g2w1`, form 1): an interior row of the plain loop issues 95 VALU per 32 MFMA
    against 91 for the HIP engine built without the column mask, and the executed buffer loads and MFMAs of the
    7x7 bf16 and 3x3 fp16 layers are at most the HIP engine's (MFMA equal; loads 0.6-0.85x, as the HIP engine
    also loads padding rows).
- Planner (`JitkcConvDepthwiseValuWrw.cpp`): blocks per partition = `ceil(C / (64 x nwg))`; the partition count
  follows the `bpc` and `fill` rules shared with the VALU variants; one partition selects the direct mode.
- Catalog: 504 vectors, as the HIP engine's (schedules x filters 3/5/7 x stride 1/2 x fp16/bf16, in both forms,
  plus the `fill` 1 forms). 98 of them need gfx950's LDS and are declined elsewhere by constraint.
- Codegen on gfx942: all 406 admitted vectors compile without waterfall loops, VGPR spills or scratch. Scalar
  spills (up to 31) sit in the tile and partition loops and the dw write-out; no innermost MFMA loop holds a
  spill. gfx908, gfx90a and gfx950 also compile every vector without VGPR spills or scratch.

**Numerical precision.**
- 16-bit products exact in fp32, fp32 accumulation inside the instruction, fp32 partials folded in partition
  order, one rounding into dw; bitwise repeatable, no atomics. gfx90a fp16 MFMA denormal-input flush applies.
- NaN and infinity follow PyTorch: x padding rows are multiplied as zeros (an infinite dy against padding gives
  NaN, as `torch.nn.grad.conv2d_weight`; the padding rows set that NaN without multiplying), and columns past the
  end of the row contribute nothing (a runtime column mask zeroes the lane's A operand in the tile that crosses
  the row's end). The tree test runs every case also with special-value inputs
  against the PyTorch rule.

**Status.** Kernel and planner integrated; every catalog vector compiles on gfx908 (fp16), gfx90a, gfx942 and
gfx950. On gfx942 (MI325X, matched configs) form 0 runs at parity or faster than the HIP engine (0.99-1.17) and
stride-2 form 1 is faster (1.04-1.16). Stride-1 form 1, which the HIP engine's autotune picks on the 7x7 bf16
layers, is being re-measured with the mask-free hot loop above.

**Prior art.** The Hankel wgrad construction is hipconv's (`ConvHipConv`, 4x4x4 MFMA). The HIP engine added
stride 2 by phase split, the parity masks, the LDS ring with conflict-free pitches (odd dword-pair pitch, a skew
every 8 rows) and the deterministic fold; the jitkc variant ports that engine. No code was copied from CK, rocKE
or FlyDSL.

**Next steps.** Measure the gfx942 and gfx950 performance against the HIP engine; the HIP engine's open item
(gfx950 NHWC 16-bit wrw bound by VALU and scalar issue, about 6 of each per MFMA) carries over.

## Implementation design

### Common (`dw.common`)
- **Run geometry.** One geometry record per run holds the shapes, padding, strides, dilations and `flip`, in
  forward form or gather form.
  - Arguments are i32.
  - Offsets that can pass 2^31 are formed in i64: element offsets, image and plane bases, and the floors' 64-bit
    body.
- **Element conversions.** Loads widen to fp32 and stores narrow once.
- **Filter taps.** Taps are loaded as 16-byte vectors at element alignment.
  - Under `flip`, a reflected filter loads the mirrored chunks and reverses them inside one branch. A select form
    spilled on wave32. The branch waits for its loads, so the filters of all the lane's channels load in one
    branch (`taps_of`), and a caller issues its own first loads (the rowtile's first input row) ahead of it: the
    filter and that row share one memory latency.
  - Lazy form, for the channels-last LDS tiles and the one-wave channels-first plane tiles: each 16-byte chunk loads from its order's address (a uniform select) with no
    branch, the chunks are held packed (two 16-bit taps a register) while the block stages its input, and after
    the barrier a select a register takes the reflected order's chunks reversed. The filter's loads are in flight
    with the stage's, instead of waiting a second memory latency after the barrier. The taps past the whole chunks
    load as one dword-granular vector overlapping them: a 16-byte one left lanes unused, which the register
    allocator reused while the load was in flight, and the reuse waited for it. Channels-first plane tiles of more
    than one wave load the filter after the barrier: there the other waves hide the stage's latency, and the early
    filter measured 2-5% slower (gfx950 matched, backward data b16x32x2 r2x4 and b8x8x8 r2x2).
  - Taps from a wave-uniform channel go through a buffer resource with immediate offsets. Separate 64-bit addresses
    per tap cost SGPR spills.
- **Buffer resources.**
  - Whole-tensor or whole-image resources at 32-bit offsets let out-of-range loads read hardware zero and
    out-of-range stores drop, instead of exec-masked blocks around each output's FMA chain.
  - A resource is built only from a wave-uniform base. A divergent base compiles but becomes a readfirstlane
    waterfall loop per load. The lane tool `waterfall_scan.py` checks catalogs for this.
- **Codegen.**
  - Per-lane predicates are branch-free: an out-of-range element loads an in-range address and its value is
    selected away.
  - The IR vectorizers are off, so each tap is one scalar `llvm.fma.f32`.
  - Scheduling fences (`std.sched`) keep the rowtile's streamed rows and the phase blocks' LDS taps from being
    hoisted.
  - `jitkc.opaque` copies keep wave-uniform loop positions out of SGPRs where hoisting them would spill.

### VALU forward and backward data (`dw.valu`)
- **Knobs:** `dtype`, `layout`, `ndims`, `variant`, `k` (the baked filter), `stride`, `tile` (one enum code per
  core, for example `t4x8` or `b16x16x32r4x4`, which the module parses and the descriptor's lets restate) and
  `vec`. A single tile code keeps the knob product small (48,600 forward, 132,300 backward data).
- **Applicability:**
  - `floor` takes everything.
  - `microtile`, `fused` and `lds` need unit stride and dilation and their compile-time filter.
  - `rowtile` needs its baked stride on height and width, unit dilation and its filter.
  - `phase` needs 2-D backward data at its stride and filter with unit dilation, and channels-last vectors of at
    most 16 bytes.
  - `gather` is backward data only and, with `phase`, the only form for strided backward data.
- **Large tensors:** the tile cores have a 32-bit form only and decline past it. A second 64-bit body would set the
  register count of every launch. The floors pick a body at run time under a uniform branch.
- **Floors' input:** the 32-bit body reads the input through a whole-tensor buffer resource, so a tap outside the
  image reads hardware zero at an out-of-range offset: no 64-bit address and no select on the value. A select of the
  widened value also kept fp16 out of `v_fma_mix_f32` (gfx950 3-D fp16 inner tap loop: 18 instructions against 24
  before, 17 in the HIP original, with 6 VALU against its 10). The 64-bit body loads element 0 where a tap is
  outside and selects zero.
- **Launch:** 256-thread blocks for the floors and `gather`, the variant's tile for the rest, and for `rowtile`,
  64 lanes x channel groups by output-row tiles.
- **Catalog:** the HIP engine's 162 forward and 180 backward-data configs across 3 dtypes:
  - 4 floors, 3 microtile, 4 fused, 2 NHWC LDS (9x9, 3x3x3) and 10 NCHW LDS plane tiles;
  - 22 stride-1 `rowtile` (3x3, 5x5, 7x7 tiles x vec 1/2) and 10 stride-2 `rowtile`, forward only;
  - 4 `gather` and 12 `phase`, backward only.
  The floors come first in declared order.

### ROWS forward and backward data (`dw.rows`)
- **Applicability:**
  - Forward is channels-first, 1-D (as height 1) or 2-D. Backward data takes either layout but not 3-D.
  - `phase` and `lanes` need a row-separable problem: identity height axis, unit width dilation, and the config's
    stride.
  - The LDS halo must fit the target's LDS as fp32.
- **Filter:** compile-time (1x3, 1x7, 1x9, 1x31, 3x3, 5x5, 9x9; ConvTranspose 12/29/43 taps) or read at runtime.
- **Launch:** the row band launches its full thread count. A jitkc workgroup size is a knob expression, so the HIP
  launch-time rounding has no form; idle threads skip the unit loop.
- **Catalog:** 75 forward-form vectors (tile and band, also used for unit-stride backward data) and 147
  backward-data vectors, the HIP engine's 222 kernels.

### MFMA forward and backward data (`dw.mfma`)
- See the MFMA engine section under How it works: module, knobs, catalog, launch and code generation.

### VALU_WRW (`dw.wrw`, the fold, and the planner)
- **Knobs:** `dtype`, `layout`, `variant`, `mult`, `filter`, `vtile` (`v<cv>s<strip>`), `bpc` and `fill`. The
  Hankel configs add `hankel`, `hstride` and `form`.
- **Plan (`JitkcConvDepthwiseValuWrw.cpp`, host-only, no GPU work):**
  - It computes the partitions and rows per partition from the device's dispatch units, the config's `bpc` and
    `fill`, and the blocks per partition.
  - It binds the partial output to the workspace region, or to dw in direct mode.
  - It adds the fold launch (`ConvLaunch.auxiliary`) when there is more than one partition.
  - The alignments come from the graph's tensors.
- **Partial kernel argument conventions:**
  - `partitions`, `rows_per_partition` and `direct` are arguments.
  - Never-negative indices widen by zero extension, so a wave-uniform one keeps its high word a constant 0.
  - `jitkc.opaque` copies keep loop positions and dilations in VGPRs. Hoisted as wave-uniform values they spilled
    SGPRs.
- **Applicability** (the Hankel configs' gates are in the Hankel section):
  - `floor` takes everything. `tile` needs its filter.
  - `vtile` needs NHWC 2-D, multiplier 1, its filter, unit width stride and dilation, and `cv` dividing C.
  - `vtile` pointers must be aligned to `min(cv x element bytes, 16)`.
  - A register-budget constraint keeps over-budget vector tiles off, such as fp32 7x7 at one channel and 8-column
    strips.
- **Catalog:** the HIP engine's vector-ALU configs (floor, tile and vtile at every shipped `bpc` and `fill`) for 3
  dtypes, plus the Hankel configs.

## Fusion
- **Coverage:** `jitkc:conv_depthwise_valu_fwd`, `jitkc:conv_depthwise_rows_fwd` and
  `jitkc:conv_depthwise_mfma_fwd` claim a forward depthwise convolution followed by a chain of pointwise nodes,
  using the conv engines' epilogue menu and operand kinds. The MFMA engine's epilogue is described in its section.
- **Mechanism:**
  - The epilogue runs on each fp32 result before the single rounding, at every forward store of every core: the
    floors, microtile, fused, LDS tiles and rowtile (VALU), the plane tiles and row bands (ROWS).
  - It goes through `jitkc.epilogue` with the output element's coordinates in i64, so a per-element operand's
    offsets may pass 2^31. The widening is dead unless a chain reads a coordinate.
- **Cost:** with fusion off, the hook folds away and the kernels match the unfused build.
- **Gaps:** the backward engines decline fused graphs (the shared epilogue is forward only).

## Strengths and weaknesses
- **Status against the HIP engines (gfx942 MI325X, internal real-model corpus, autotuned on both sides):**

  | Engine | Speedup vs HIP (engine level) | Matched config (5 s steady) |
  |---|---|---|
  | `VALU` fwd | 0.97x | 0.98x |
  | `VALU` bwd | 0.98x | 0.99x |
  | `ROWS` fwd | 1.25x | 1.12x |
  | `ROWS` bwd | 1.22x | 1.11x |
  | `VALU_WRW` | 0.84x | 0.99x |
  | `MFMA` fwd | 1.03x | 1.01x |
  | `MFMA` bwd | 1.02x | 1.01x |

  - **`VALU_WRW` engine level:** the shortfall is the HIP engine's Hankel configs, which win most channels-last
    16-bit shapes until the Hankel port ships here.
  - **Slow shapes:** per-shape reasons for every shape below 0.95x are kept with the acceptance harness. Most are
    small layers (5-35 us) where autotune picks a different, equally fast config, or 20-sample timing spread on a
    config that runs at parity in the matched comparison.
- **Correctness:** clean on gfx90a, gfx950 and gfx1201 (RDNA4).
  - Kernel tree tests cover every shipped vector, including the special-value twins.
  - The provider unit tests and the end-to-end integration suites for all five engines are clean.
- **Weak spots:**
  - Without Hankel, channels-last 16-bit backward weights on CDNA is 0.4-0.8x of the HIP engine.
  - Depth multiplier above 1 is not served in forward or backward data.
  - Large-kernel depthwise goes to the FFT engine.
  - On gfx906, three configs spill to scratch: fp32 7x7 rowtile 2x14 at two channels, and the 16-bit 5x5 wgrad
    vtile cv 4 strip 2.
  - The 9x9 row bands at 1024 threads spill on gfx942, as the HIP original does.

## Numerical precision
- **Accumulation** is fp32 everywhere.
  - Each tap is one explicit `jitkc.fma`; no product is a separate multiply and add, so contraction does not depend
    on compiler flags. The ISA of the hot configs shows FMA-family instructions throughout. The only plain adds
    are the backward-weights lane sums through LDS, which the HIP engine also forms as adds.
  - 16-bit outputs round once at the store.
  - fp16 `rowtile` operands feed `v_fma_mix_f32`, which is the fma of the converted operands bit for bit.
- **Backward weights:** fp32 partials per (partition, channel, tap), folded in partition order and rounded once.
  One partition rounds its sums once into dw. No atomics.
- **Determinism:** bitwise run to run and plan to plan. The tree tests relaunch every vector, and the integration
  harness checks two runs of one plan plus a second plan.
- **Non-finite inputs follow PyTorch** (the default for every depthwise engine):
  - Forward and backward weights multiply the padding as zeros, so 0 x inf is NaN.
  - Backward data sums the existing dy only.
  - A dead output column past the row contributes nothing.
- **How the fast forms implement this.** The tiles keep their fast products: staged zeros, skipped rows, and dead
  strip columns with g = 0. Every product they add or drop relative to PyTorch is 0, or NaN with a non-finite
  operand, so a finite result already matches PyTorch.
  - **Backward data:** each output adds one fused multiply-add to a probe (x * 0 + s). A thread whose probe is NaN
    recomputes its outputs from in-bounds products after the stores. This runs as device loops behind one
    wave-uniform (ballot) branch, with opaque coordinates so it shares no registers with the hot loop. Every
    backward-data tile compiles to the base's register count.
  - **Backward weights:** each thread folds its probe into tap 0's sum, and a channel whose totals are non-finite
    has its taps redone exactly after the stores.
  - **Strips:** they run only where every dy position has a tap inside x (per axis: no padding, or padding within
    the filter's reach and a dilation within the extent). Otherwise the strided path, which multiplies the
    padding, serves the problem.
  - **Cost:** the vector-ALU cores run at parity with the skip-padding form in the matched comparison on gfx942.
    The MFMA cores pay about 2% kernel time (geomean 0.980-0.987, minimum 0.907) for their check, which the
    MFMA section describes; it is the default there too.
  - The HIP engine's variants differ among themselves here, so integration reports flag the class against the HIP
    engine. The engines match PyTorch's f64 CPU output class for class on the harness's inputs.
- **No reduced-precision siblings:** there is no TF32 or three-bf16 form, and fp32 stays on the vector ALU.
- **Hardware effects:** none on the vector-ALU paths. gfx90a's (and gfx908's) fp16 MFMA flushes denormal inputs;
  see the MFMA and Hankel sections.

## Comparison with MIOpen
- **`ConvHipConv` (hipconv):** MFMA depthwise and the Hankel 4x4x4 backward weights. `MFMA` and `hankel` cover the
  same ground (see their sections).
- **MIOpen's direct depthwise forward solvers and the CK grouped depthwise forward:**
  - The `VALU` cores start from the same validated kernels and add the codegen choices above.
  - They add backward data (reflected forward, gather, phase), true convolution and every architecture.
- **`ConvHipDirectFwd`:** its phase-blocked strided idea was taken, accumulating in fp32.
- **GEMM, Winograd and `ConvDirectNaive`:** these serve depthwise in MIOpen where nothing better applies, notably
  strided backward data through zero-upsampled dy and all backward weights on older architectures. That is where
  the depthwise class gains most over MIOpen.

## Prior art considered
- hipconv v0.5 depthwise (1-D Toeplitz forward and backward data on MFMA, Hankel backward weights, 2-D Toeplitz)
  was studied by the HIP engine. The 2-D Toeplitz is not used; the 1-D MFMA Toeplitz is deferred.
- hipconv's VALU depthwise kernels (rocm-libraries PR #10945) are the base of the `VALU` cores.
- Open MIOpen RDNA PRs (#15100, #15130, #15233) supplied the channel-row, scalar-filter, dilation-grid and
  ConvTranspose1d phase techniques, which `ROWS` reimplements.
- MIOpen `ConvHipDirectFwd` contributed phase blocking for strided backward data. hipconv's zero-upsampled dy was
  rejected, because it wastes 3/4 of the multiply-accumulates at stride 2.
- rocKE and FlyDSL ports of the depthwise VALU forward were compared cell by cell with the HIP engine.
  - Where the ports were faster, the cause was expressible codegen: buffer loads with hardware-zero bounds,
    branch-free predicates, wave-uniform values made scalar, and keeping guarded stores from swallowing FMA
    chains. The jitkc cores use all four.
  - `rowtile` reimplements rocKE's register-tiled kernel with `v_fma_mix_f32`.
- The jitkc port is a reimplementation of the HIP engine in jkl. No code was copied from CK, rocKE or FlyDSL.

## Next steps and deferred ideas
1. **Hankel backward weights in `jitkc:conv_depthwise_valu_wrw`** (lane DW2). This closes the CDNA channels-last
   16-bit gap.
2. **gfx906 trim** of the configs that spill to scratch, and the 9x9 row band at 1024 threads on CDNA (spills as in
   the HIP original). Both are catalog decisions.
3. **Host-computed magic numbers for the floors' thread decode** (measured +8-10% on an RDNA4 NCHW floor in the HIP
   engine). This needs an argument-block change.
4. **Depth multiplier above 1 in forward and backward data.** Backward weights already carries `mult` 2.
6. **Deferred:** the 1-D MFMA Toeplitz for long 1-D filters, MFMA strided backward data and 3-D.

## Tests
- **Kernel tree tests** (`src/engines/jitkc/conv/tests/test_conv_depthwise_{valu,rows,valu_wrw}.cpp`):
  - Coverage: every shipped vector on device cases.
  - Cases include odd and narrow extents, asymmetric padding, single-pixel and k x k-to-1-pixel geometries, true
    convolution, strided cases, 3-D, and both layouts.
  - Each case is checked against an f64 reference and relaunched for a bitwise repeat.
  - Every case has a special-value twin (inf, NaN and -inf planted in the inputs) checked class for class against
    the PyTorch rules.
  - Backward weights runs each case at 1 and 3 partitions and at one row per partition, plus the fold.
  - The ROWS forward kernels run a fused chain (bias, per-element residual, clipped relu, add 1) on the first
    shipped vector of each variant and dtype.
- **Provider host tests** (`TestJitkcConvDepthwise{Valu,Rows,ValuWrw}.cpp`):
  - The problem parse and a refusal test per field.
  - Catalog counts, and the floors scoring first.
  - The backward-weights partition planner: whole rounds, and one partition without workspace.
- **Provider device tests** (`TestGpuJitkcConvDepthwise{Valu,Rows,ValuWrw}.cpp`,
  `TestGpuJitkcConvDepthwise{Valu,Rows,Mfma}Fused.cpp`):
  - Every admitted config runs through the engines' own match, plan and launch against the CPU reference.
  - The fused tests run the forward cores with the epilogue chains.
- **Integration:** the external-integration comprehensive suites run per engine, including the depthwise
  backward-data and backward-weights bundles; the three forward engines also run the `ConvolutionFwdPointwise`
  bundle.
