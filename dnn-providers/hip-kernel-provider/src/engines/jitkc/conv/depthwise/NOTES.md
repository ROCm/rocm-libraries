# Depthwise convolution (ported) notes

Design doc (current state, algorithms, selection guide, prior art): [DESIGN.md](DESIGN.md). This file is the dated
journal.

## Scope and members

- Operation: depthwise convolution (groups = C, K = C; backward weights also K = 2C), forward, backward data and
  backward weights; f32, f16, bf16 with f32 accumulation; packed NHWC / NDHWC or NCHW / NCDHW; 1-D to 3-D; both
  convolution modes.
- Member kernels:
  - `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_valu_fwd`, `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_valu_bwd`: the VALU cores (floor,
    microtile, fused, lds, rowtile; backward data adds gather and phase), port of the hip kernel provider's
    CONV_DEPTHWISE_VALU_FWD / _BWD. The cores live in the module `dw.valu`
    (`src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_common/dw/valu.lua`); `dw.common` holds the run geometry, conversions,
    buffer resources and filter taps every depthwise kernel shares.
  - `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_rows_fwd`, `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_rows_bwd`: the channel-row cores (plane
    tiles and row bands, channels-first; backward data also the stride phases of a depthwise ConvTranspose1d),
    port of CONV_DEPTHWISE_ROWS. Module `dw.rows` (`src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_common/dw/rows.lua`).
  - `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_valu_wrw` and its fold `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_valu_wrw_fold`: backward
    weights, the VALU configs (floor, tile, vtile) of CONV_DEPTHWISE_VALU_WRW, a partial kernel over partitions
    of the reduction rows and a fold adding them in order (an auxiliary of the same engine). Module `dw.wrw`
    (`src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_common/dw/wrw.lua`).
  - `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_mfma_fwd`, `src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_mfma_bwd`: the matrix-core cores
    (channel-diagonal channels-last, channel-pair channels-first), 2-D 16-bit at unit stride (forward also 2),
    port of CONV_DEPTHWISE_MFMA_FWD / _BWD. Module `dw.mfma` (`src/engines/jitkc/conv/depthwise/kernels/conv_depthwise_common/dw/mfma.lua`).
- Targets: every jitkc target (VALU only, wave32 and wave64); `dw.mfma` gfx908 (f16), gfx90a, gfx942, gfx950.
- KB pages relied on: `kb/language/reference.md`, `kb/language/descriptor.md` (hipdnn.catalog, lets, host-only
  params), `kb/language/modules.md` (module_paths), `kb/playbooks/conv.md`.

## Findings

- A depthwise descriptor serves several cores whose tile shapes differ, so the tile is one enum knob
  (`tile`, a code such as `t4x8` or `b16x16x32r4x4` that the module parses and the descriptor's lets restate),
  next to `k` (the baked filter), `stride` and `vec`. The knob product is 48,600 (forward) and 132,300 (backward
  data). A first form with one integer knob per tile field had a product of about 10^10, and `jitkc hipdnn`
  over it exhausted the laptop's memory (RCA in the lane notes). The hipdnn.catalog entries name every knob.
  Scope: the depthwise descriptors. VERIFIED(jitkc hipdnn: 162 / 180 UKDs, the conv branch's shipped set).
- A filter loaded from a wave-uniform channel (the channels-first plane tiles) through global loads keeps a
  64-bit SGPR address a tap: a 7x7 f16 filter spilled 13 SGPRs on gfx942. One buffer resource with immediate
  offsets removes them (106 -> 54 SGPRs, no spill). Scope: uniform filter loads, CDNA. VERIFIED(jitkc compile,
  gfx942).
- Pitfall: a buffer resource needs a wave-uniform base. Built from a divergent pointer it still compiles, but
  LLVM wraps every load through it in a readfirstlane waterfall loop (one iteration per distinct base in the
  wave), with no diagnostic and no spill to notice. The channels-first lds tiles above did that when a channel
  had fewer threads than a wave (8x8 / 16x16 tiles of 2x2 / 4x4 results: 16 threads a channel): gfx942 bf16
  7x7 had 395 `v_readfirstlane` and 98 loop branches, and ran at 0.40x of the HIP original on MI325X. Use a
  resource only where the base is uniform by construction (here: a channel's threads fill whole waves), and
  scan catalogs for waterfalls (`v_cmp_eq_u64` counts; the lane tool `jitkc-convs/tools/waterfall_scan.py`).
  Scope: every jitkc kernel using `jitkc.buffer`. VERIFIED(jitkc compile ISA, gfx942; MI325X timing).
- The channels-last LDS variant loads each tap where it is used; preloading the 9x9 filter into registers took
  166 VGPRs against 45. Scope: lds k9 NHWC, gfx942. VERIFIED(jitkc compile).
- The stride-phase backward data (channels-last, 16-byte channel vectors) needs its filter slice in LDS in the
  element type, not f32, and its dy window masked as whole vectors: with f32 taps and per-element selects a 7x7
  16-bit config spilled on gfx1201 (256 VGPRs). Element-type taps are exact (the filter is stored in it) and
  halve the LDS. Scope: phase NHWC k7 f16/bf16, wave32. VERIFIED(jitkc compile, gfx1201: 189 / 215 VGPRs, no
  spill).
- On gfx906 the fused 7x7 16x16x32 tile (512 threads, so at most 128 VGPRs) spills 1 VGPR in f32 and bf16; the
  conv branch has no gfx906 census to compare. Scope: gfx906 only. VERIFIED(jitkc compile). Open.
- Full-catalog sweep (every shipped UKD of the five descriptors and the wgrad fold on gfx942, gfx950, gfx90a,
  gfx1201, gfx1151, gfx906: 10,698 compiles): no waterfall loop, no compile failure. Scratch spills only in the
  9x9 row bands (the 1024-thread band on CDNA, as in the HIP original; on gfx906 also the 512-thread 9x9 bands),
  and on gfx906 (no AGPRs, 256 VGPRs) in the f32 7x7 rowtile 2x14 of two channels (1 VGPR, 8 B; the 16-byte
  filter loads cost the last registers it had: 254 before) and the 16-bit 5x5 wgrad vtile cv 4 strip 2 (5-11
  VGPRs). Scope: those configs. VERIFIED(cluster CPU sweep). Open: a gfx906 catalog trim is a user decision.

- The 9x9 row band at 1024 threads (at most 128 VGPRs on CDNA) spills on gfx942 in the jitkc port and in the HIP
  original alike (HIP with the same toolchain: f16 342 VGPR spills, f32 10 VGPR + 272 SGPR spills; jitkc: 170-276
  VGPR spills). The gfx942 backend pairs the band's independent fmas into `v_pk_fma_f32` even with the IR
  vectorizers off (the IR holds scalar `llvm.fma.f32`), and the pairs' operand moves cost registers; gfx90a and
  gfx1201 compile the same configs without spills. Scope: band k9 t1024, gfx942. VERIFIED(jitkc compile; hipcc
  -O3 of the original's source). Kept for parity; a user decision whether the CDNA catalog drops it.
- The row band launches its full thread count: a jitkc workgroup size is a knob expression, so the original's
  launch-time rounding (the units rounded up to whole waves, at most the config's threads) has no form; idle
  threads only skip the unit loop. Scope: band. UNVERIFIED (cost unmeasured).

- Backward weights: wave-uniform loop positions (a strip's first column; a channels-last row, uniform on wave64
  because the four row lanes are whole waves) made every per-column offset, clamp and mask derived from them
  wave-uniform, hoisted into SGPRs: the vtile and tile configs spilled SGPRs on every target, and to memory on
  wave32 and gfx90a (13 configs, 20-36 B of scratch). Routing those positions through `jitkc.opaque` (a VGPR
  copy), the dilations of the strided path likewise, and widening never-negative indices by zero extension
  (no sign word) leave RDNA with no spill and CDNA with SGPR spills to VGPR lanes only (15 tile and 23-28
  vtile of 75 configs a target, no scratch). The HIP original, built with the same toolchain, spills SGPRs in
  the same configs (7x7 channels-first tile 21, 3x3x3 channels-last tile 20, 7x7 vtile cv 2: 109). Scope: dw.wrw
  tile / vtile. VERIFIED(jitkc compile, gfx942 / gfx950 / gfx90a / gfx1201 / gfx1151; hipcc -O3 of the
  original). The lane spills are written once at entry; the hot strip loop reloads a few (gfx942 f32 5x5
  vtile cv 2 / strip 8: 21 spilled, 4 `v_readlane` in a 1393-instruction loop body). Open: the CDNA lane spills.
- The f32 7x7 vtile at one channel and 8-column strips spills 48-52 VGPRs on wave32 (98 x values in flight,
  each with its own 64-bit address); a constraint keeps it off every target, so every target ships one set
  (`jitkc hipdnn` applies no target). Scope: gfx1201, gfx1151. VERIFIED(jitkc compile).

- Non-finite inputs follow PyTorch's outputs, the default (no measured cost) (torch f64 CPU on the perf harness's inf / NaN / -inf inputs, four
  geometries): forward and backward weights multiply the padding as zeros (0 x inf is NaN), backward data sums the
  existing dy only. The HIP original and the first port differed by variant (the floors skipped padding, the tiles
  multiplied staged zeros, the wgrad tile's dead strip columns multiplied 0 x x). Forward floors multiply padding.
  The fast forms keep their products otherwise and are checked through their outputs: every product they add or
  drop that PyTorch does not is 0, or NaN with a non-finite operand, so a finite result already matches PyTorch.
  Backward-data tiles, phase blocks and row lanes fold each output into a probe (x * 0 + s: one fma an output);
  a thread with a non-finite output rewrites its outputs from the existing dy after the stores, behind one
  wave-uniform branch (ballot). The wgrad strips skip out-of-x rows and multiply dead columns' g = 0; each thread
  folds its sums into tap 0's, and a channel whose totals are non-finite has its taps redone exactly after the
  stores. That needs every dy position to have a tap inside x (per axis: no padding, or padding within the
  filter's reach and a dilation within the extent); otherwise the strided path, which multiplies padding, runs.
  Checking the operands instead (a filter check a thread, an inline recompute an output, masked tail strips)
  cost 0.83-0.87x matched on gfx942. Scope: every depthwise core. VERIFIED(tree-test special twins
  against the torch rules, gfx90a; flagged graphs' classes equal torch f64 on the harness inputs; matched A/B on
  gfx942: backward data 0.99x, row tiles 1.11x, wgrad 0.99x, at parity with the skip-padding form).
  The matrix-core cores (`dw.mfma`) are the exception to "no measured cost": a ballot of each completed row's
  accumulators flags a block, and an exact VALU recompute after the stores rewrites it (fwd multiplies the
  padding, bwd data sums the existing dy). Kernel time on gfx942, without the check / with it: geomean
  0.980-0.987, min 0.907. The user kept it as the default (2026-12-04); knob `fastnf` 1 is the original's
  leak across a granule / pair and window. VERIFIED(tree-test special twins, gfx942).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| W-strip / one-output floors, 32- and 64-bit bodies | each input read KH x KW times through L1/L2; a uniform branch picks the 32-bit body below 2^31 bytes and threads | any geometry | `dw.valu` floor | shipped | conv branch ConvDepthwiseValuCores.h v2 |
| register halo patch | (TH+KH-1)(TW+KW-1) loads for TH x TW outputs, no LDS | small filters, unit stride | microtile | shipped | PR #10945 |
| LDS halo stage + register tile | one global load a staged element; 16-byte channel vectors where C allows | 5x5 / 7x7 unit stride | fused | shipped | PR #10945 |
| LDS stage, taps from LDS | register-light | 9x9, 3x3x3, channels-first planes | lds | shipped | PR #10945; conv branch v3b_lds_core_nchw |
| input rows streamed through registers | no LDS; f16 operands kept 16-bit for v_fma_mix_f32; two rows live on wave64, one on wave32 | channels-last 3x3-7x7, stride 1 or 2 | rowtile | shipped | conv branch v7_rowtile_core_nhwc |
| gather over the taps | no zero upsampling | strided backward data | gather | shipped | conv branch v5_gather_bwd |
| stride phase blocks | an S x S dx block shares one dy window | backward data at stride 2, 3x3-7x7 | phase | shipped | conv branch v6_phase_block |
| channel-row plane tiles and bands | one block a channel plane (or band), the filter uniform; halo staged as f32; outputs on the dilation grid share LDS reads | channels-first 1-D / 2-D, any stride and dilation | dw.rows tile, band | shipped | conv branch rowsFwdNchw, rowsFwdBandNchw (MIOpen RDNA PRs #15100, #15130, #15233) |
| partitioned reduction + ordered fold | rows cut into partitions; fp32 sums a partition in a workspace; the fold adds them in partition order (16 loads in flight); one partition writes dw directly | backward weights, any shape | `dw.wrw` partial kernel + fold | shipped | conv branch ConvDepthwiseValuWrw (hipconv Hankel wgrad schedule) |
| every tap's sum in registers, x strips | one dy read a position; x read once a filter row in 8-column strips | backward weights, compile-time filter, unit width stride | `dw.wrw` tile | shipped | conv branch ConvDepthwiseValuWrw accumulateStrips |
| channel-vector tile | cv channels a thread, one vector load a column; row lanes added in LDS in order | channels-last 2-D backward weights, multiplier 1 | `dw.wrw` vtile | shipped | conv branch ConvDepthwiseValuWrw variant 3 |
| ConvTranspose1d by stride phases | no multiply on a skipped tap, no modulo; dy span in LDS | strided row-separable backward data | dw.rows phase, lanes | shipped | conv branch rowsBwdPhase(Lanes) |
| channel-diagonal MFMA | one MFMA multiplies a filter row (one-hot diagonal over 8 channels) by an LDS-staged input row: 8 channels x 32 columns; an accumulator ring a live output row; rows streamed, one LDS barrier a row | channels-last 2-D 16-bit, 3x3-9x9, stride 1 or 2 | `dw.mfma` nhwc | shipped | conv branch ConvDepthwiseMfma.cpp |
| 2:4-sparse diagonal (smfmac) | the diagonal holds one nonzero per 4 channels, so it compresses exactly into the 16x16x32 sparse MFMA | gfx942 channels-last | `dw.mfma` nhwc atom 32 | shipped | conv branch ConvDepthwiseMfma.cpp |
| channel-pair Toeplitz MFMA | channel pairs along K, the filter row a Toeplitz B operand: 2 channels x 128 columns; each wave loads its own rows (unaligned 8/16-byte buffer loads, masks), element loads only where a load may straddle the buffer | channels-first 2-D 16-bit | `dw.mfma` nchw | shipped | conv branch ConvDepthwiseMfma.cpp |

## Decision journal

### 2026-12-02  Port the VALU cores as one module, one descriptor per direction  [done]
- Hypothesis: the seven HIP cores fit one jkl module selected by a `variant` knob; one descriptor per hipDNN engine.
- Source: conv branch ConvDepthwiseValu.cpp (one source, defines per core); `kb/language/descriptor.md`.
- Bound: n/a (structure).
- Scope: all targets, all dtypes.
- Before: HIP: one HIPRTC source, 15 defines, 342 configs.
- Change: `dw.valu`, `conv_depthwise_valu_{fwd,bwd}` descriptors; the filter reflection is a runtime param
  (`flip`), weights loaded in both orders under a uniform branch.
- After: every shipped vector compiles on gfx942, gfx950, gfx90a, gfx908, gfx1201, gfx1151 without spills
  (gfx906 fused 7x7: see Findings).
- Decision: keep.
- Follow-ups: device correctness on the GPU cluster; matched-config timing against the HIP original.
- KB used: `kb/language/reference.md`, `kb/language/modules.md`.

### 2026-12-03  Backward weights: partial kernel and fold as two descriptors of one engine  [done]
- Hypothesis: the HIP partial and fold kernels map to one descriptor (the UKDs: the partial kernel's
  variants) and one auxiliary descriptor (the fold), launched by the engine's plan with a workspace.
- Source: conv branch ConvDepthwiseValuWrw.cpp, ConvDepthwiseValuWrwNative.cpp (partition planner).
- Bound: n/a (structure).
- Scope: all targets, all dtypes.
- Before: HIP: one source, the partial or fold kernel by define; the conv mode and the direct store baked.
- Change: `dw.wrw` build (partial) and fold; the conv mode (`flip`) and the direct store (`direct`) are runtime
  params; partitions, rows a partition and the alignments are params the plan sets.
- After: every shipped vector compiles on gfx942, gfx950, gfx90a, gfx1201, gfx1151 without scratch or VGPR
  spills (CDNA SGPR lane spills: see Findings).
- Decision: keep.
- Follow-ups: device correctness on the GPU cluster; the engine (plan: workspace, partial + fold); matched-config timing.
- KB used: `kb/language/reference.md` (jitkc.opaque, ucast), `kb/language/descriptor.md` (auxiliaries).

### 2026-12-03  Matrix-core cores: one module, the original's loop exit as whole blocks plus a tail  [done]
- Hypothesis: the HIP MFMA kernel's two cores port to one module with the original's config knobs; its
  unrolled U-step loop (left by `goto` after the last step) needs a form without break.
- Source: conv branch ConvDepthwiseMfma.cpp (59049d015af); `kb/language/reference.md` (`jitkc.if_`, iter_args).
- Bound: n/a (structure).
- Scope: gfx908 f16, gfx90a, gfx942, gfx950; f16, bf16.
- Before: a guard per step (`if_ (s < steps)` with results, merging back) compiled, but the waitcnt pass
  then put a vmcnt(0) before every staged LDS row (gfx942 f16 3x3: the rows in flight drained every step;
  the HIP original keeps vmcnt(2)).
- Change: the loop runs the whole U-step blocks with no branch between steps; the last steps % U steps follow
  as a tail, each nested in the previous step's branch.
- After: vmcnt(0) only in the prologue and the drain (gfx942 3x3: 2 against the original's 2).
- Decision: keep. TODO(break): with a loop exit the tail copy goes.
- Follow-ups: matched-config timing on gfx942.
- KB used: `kb/language/pitfalls.md` (33: branches in the main loop).


### 2026-12-03  Matrix-core cores: PyTorch non-finite semantics by an exact recompute  [done, A/B pending]
- Hypothesis: the zero taps of the MFMA operands (other channels of a granule or pair, columns outside a
  window) and the buffers' padding zeros meet inf / NaN inputs and taps; the products they add can only make
  an output non-finite, and a real non-finite product makes its output non-finite too, so a check of the
  stored outputs' f32 accumulators finds every block whose outputs may differ from PyTorch, and an exact
  VALU recompute of that block (wave, channels-first) gives PyTorch's values.
- Source: user decision (match PyTorch); PyTorch CPU f64 probes (`F.conv2d`, `grad.conv2d_input`): forward
  multiplies the zero padding (an inf tap gives NaN at the border), backward data sums only existing dy.
- Bound: n/a (semantics).
- Scope: `dw.mfma`, every target.
- Before: the original's behaviour (inf / NaN leak across a granule / pair and a window).
- Change: knob `fastnf` (0 default: the check and recompute; 1: the original). The check is a ballot of the
  completed row's accumulators and one LDS word store under a wave-uniform branch; the recompute uses device
  loops with opaque bounds.
- After: gfx942 compile: VGPRs +0 to +6, occupancy unchanged on every sampled config (3x3 / 7x7 / 9x9
  channels-last, sparse, channels-first); SGPRs +4 to +30, no spill. A first form carrying the check as a loop
  value took 60 more VGPRs on 7x7 channels-last 4 waves (122 -> 182, occupancy 4 -> 2): dropped.
- Decision: keep as the default (user decision 2026-12-04). Kernel-only A/B on gfx942 (time without the check /
  with it, every shipped f16 config on 8 generic shapes a layout): geomean 0.980-0.987 by direction and
  layout, min 0.907 (channels-first 5x5 stride 1). The ~2 % is accepted for PyTorch-exact inf / NaN.
- Follow-ups: the cost on real-model shapes and the engine that wins them (staged).
- KB used: `kb/language/reference.md` (`jitkc.opaque`, `jitkc.intrinsic`, `jitkc.uniform`).

### 2026-12-04  Hankel form 1: the original's executed work (mask, staging, padding rows)  [done, A/B staged]
- Before: stride-1 form 1 ran 0.87-0.95 of the HIP engine on matched configs (7x7 bf16, 3x3 fp16 layers). Executed
  against the HIP engine's form 1: buffer loads 2.1-2.9x (every wave loaded every task slot each step, as form
  0), MFMA 1.08-1.16x (padding rows multiplied), VALU 1.19-1.28x. Static inner loop (gfx942 bf16 7x7
  `q16g2w1`): 131 VALU per 32 MFMA against 91; 36 of them the column mask `v_and_b32` on every fragment, all ones
  but in the tile that crosses `wo`.
- Change (dw/hankel.lua):
  - the tile's row loop built twice, masked and plain, behind one block-uniform branch on the tile crossing `wo`
    (a branch per step around the products kept both copies live: +6 VGPRs on gfx942);
  - padding rows skip their products and set NaN where the lane's dy column is non-finite (the only thing 0 x dy
    can add), so PyTorch's non-finite behaviour stays;
  - form 1 loads and stores only the rows a wave owns and that are staged, behind block-uniform branches (the
    unloaded words are poison, no moves); the last step stages nothing.
- After (offline): the interior row of the plain loop issues 95 VALU per 32 MFMA (HIP without the mask: 91);
  modelled executed counts per item: MFMA equal to the HIP engine's, buffer loads 0.59-0.85x (the HIP engine also
  loads padding rows through empty resources); the model reproduces the measured old ratios (2.15 / 2.91 loads,
  1.080 / 1.157 MFMA). Catalog sweep (gfx908, gfx90a, gfx942, gfx950): no VGPR spill, no scratch; occupancy
  unchanged on gfx908 / gfx90a / gfx942; gfx950 loses one wave on 30 of 504 vectors (VGPRs +2 to +9 across a
  granule, 3x3 and the 5x5 stride-2 form 0); scalar spills grow (gfx942: 258 -> 334 vectors, max 29 -> 31) and
  stay outside every innermost MFMA loop (no lane reads or writes there on any gfx942 vector). An LDS-derived
  `amdgpu-waves-per-eu` floor kept the gfx950 waves but spilled VGPRs on 56 vectors: dropped.
- Follow-ups: the staged gfx942 matched A/B; a gfx950 measurement of the 30 vectors.

### 2026-12-05  Exact recompute loops: {unroll = 1} measured, rejected  [done]
- Change tried: `dw.mfma` `exact_output`'s KH x KW loops with constant counts and `{unroll = 1}` instead of the
  opaque SGPR counts.
- A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151. fwd and bwd, 17 vectors on gfx90a / gfx942 / gfx950: all changed, instructions -1 to -30 (at most 1.2%), VGPRs
  +2 to +6 on 13 (gfx942 occupancy 5 -> 4 and 4 -> 3 on two).
- Decision: the opaque counts stay.

### 2026-12-11  ROWS forward fusion  [decided]
- `jitkc:conv_depthwise_rows_fwd` claims fused graphs (FUSION). `dw.rows`' hook now widens its i32 coordinates to
  i64, as `dw.valu`'s does, so it is the shared default hook and a per-element operand past 2^31 elements needs no
  decline. The widening is dead without a chain that reads a coordinate: unfused code objects unchanged
  (golden.py check on the five targets).
- `jitkc:conv_depthwise_rows_fwd` and `jitkc:conv_depthwise_mfma_fwd` run the `ConvolutionFwdPointwise` bundle.

### 2026-12-14  VALU tiles: one memory latency for the filter and the first input; floors through a buffer  [done, A/B staged]
- Hypothesis: the gfx950 VALU gaps (forward 0.989x, backward data 0.991x usage-weighted at 4e216bfdee2) come from
  a second, serial memory latency in each wave's prologue that the HIP original does not pay (or pays once), not
  from the hot loops (same FMA, LDS and global-load counts).
- Source: the run's configs recompiled from the base tree and the HIP original's source (hipcc -O3, contract fast),
  gfx950 code objects, `s_waitcnt vmcnt` positions against the loads issued.
- Before:
  - `rowtile`: the filter's branch on `flip` waits for its loads (the reflected order is a permutation of the
    loaded elements) and the first input rows issued only after it: two latencies. With two channels a lane the
    filters loaded in a branch a channel: three. The HIP original (flip baked) loads both channels' filters as one
    run of 16-byte loads and then the rows: two (bf16 7x7 t7x7 two channels: 0.78-0.89x matched).
  - Channels-first `lds` plane tiles (and channels-last `lds` / `fused`): the stage's loads, then its LDS stores,
    the barrier, and only then the filter's loads, whose wait opens the FMAs: two latencies a block, as the HIP
    original. bf16 7x7 b16x16x4 r4x4 (one wave a block, 31 stage loads a lane): matched 0.928.
  - Channels-first floor: the padding's zero selected after the widening, so fp16 lost `v_fma_mix_f32` (a
    `v_cvt_f32_f16` and a select a tap), and a 64-bit address a tap: inner tap loop 24 instructions against the
    original's 17.
- Change (`dw.common` `taps_of`, `dw.valu`):
  - `taps_of` loads several channels' filters under one branch; the rowtile issues its first input row ahead of
    it, so the row and the filters share one latency (the prefetched second row issues after the branch, as before:
    issuing it ahead too held more registers, gfx950 f32 5x5 t2x8 95 -> 102 VGPRs).
  - A lazy form for the LDS tiles: no branch at load (each 16-byte chunk from its order's address, a uniform
    select), the chunks held packed through the stage, the reflected order's chunks reversed after the barrier by a
    select a register (a branch there duplicated the FMAs into both arms: +283 to +465 static instructions). The
    filter's loads issue with the stage's (channels-first: between the stage's loads and its stores; channels-last:
    ahead of the stage). The tail past the whole chunks is one dword-granular vector
    overlapping them; a 16-byte tail left lanes unused, the allocator reused them while the load was in flight and
    the reuse waited for it (gfx950 bf16 7x7 fused b16x16x32: a `vmcnt(0)` ahead of the stage).
  - Channels-first `lds` keeps fp16 taps 16-bit (widened inside the fma).
  - Floors, 32-bit body: the input through a whole-tensor buffer resource; an out-of-range tap reads hardware zero
    at an out-of-range offset (no select, no 64-bit address).
- After (gfx950 code objects, `jitkc compile`):
  - rowtile bf16 7x7 t7x7 two channels: one wait for the first row and both filters, then the loop as before
    (FMAs 4902, VGPRs 256 -> 255); one channel: one wait (VGPRs 137 = 137).
  - lds bf16 7x7 b16x16x4 r4x4: the 31 stage loads and the filter's chunks in flight together, one wait before
    the stores; VGPRs 100 -> see the A/B record below; occupancy unchanged (4 waves).
  - floor fp16 3-D channels-first: inner tap loop 24 -> 18 instructions (6 VALU; the original 10).
- Decision: keep, pending the staged gfx950 timing A/B (base fa647d95389).
- Trade-off: fp16 `lds` 7x7 b16x16x4 r4x4 goes from 92 to 99-106 VGPRs on gfx950 (5 -> 4 waves; the LDS stage
  also allows 5): the filter held through the stage. The config wins no graph of the internal real-model corpus on
  gfx950 (the bf16 twin, which does, stays at 4 waves).

### 2026-12-14  gfx950 timing A/B of the VALU latency change (port vs port, base fa647d95389)  [done]
- Two replicate runs (68863180, 68863206; 38 graphs, 14 matched configs; spreads p75/p25 under 2.5% except one
  9.7 us forward floor at 46%), 9a3898d32f2 against the base:
  - engine level, usage-weighted: forward 1.016x / 1.011x, backward data 1.007x / 1.005x;
  - floors 1.02-1.05x (fp16 3-D channels-first 1.04x matched), rowtile 1.00-1.03x (bf16 7x7 t7x7 two channels
    1.02x matched), channels-last 3-D lds 0.97-1.08x;
  - channels-first lds: the one-wave b16x16x4 r4x4 1.07x (n16 forward), 0.98-1.00x elsewhere; the multi-wave tiles
    0.95-0.99x in backward data (b16x32x2 r2x4 bf16 7x7 0.945-0.959 engine, f16 3x3 0.96 matched; b8x8x8 r2x2
    0.98).
- Decision: the early filter stays for one-wave channels-first blocks only; multi-wave blocks load it after the
  barrier as before (code objects equal to the base's up to register names: gfx950 bf16 7x7 b8x8x8 identical,
  b16x32x2 72 VGPRs as the base).

### 2026-12-14  gfx950 instruction profile against the HIP original; MFMA filter through LDS; Hankel spills  [fix done, A/B staged]
- Profile (job 68863507, PC sampling on all CUs; the per-instruction trace captured no dispatch), same config on both
  sides:
  - MFMA channels-first 1-wave 7x7 bf16, forward and backward data (28.9 / 31.6 us and 26.3 / 28.2 us): 24-35% of the
    port's samples on the filter's element loads (56 `buffer_load_ushort` a lane, mostly for the Toeplitz zeros;
    issue stalls, arbiter not won 20-39% against 13%), against 6-8% on the original's exec-masked loads. Fixed: the
    wave loads its pair's filters into LDS once and the lanes read their elements from there (32b5205d3a5).
  - Hankel q16g2w1 (23.5 / 28.2 us): the port spends 25.8% of its samples in `s_waitcnt` (lgkmcnt(0) the hottest,
    17.7%) against 10.2%; the original waits at its barrier instead (20.9% against 8.8%). Not fixed.
  - Tile wgrad 3x3x3 NHWC and 5x5 NCHW (23.7 / 27.0 and 25.9 / 31.5 us): `s_waitcnt` on the strips' x loads 19.7% /
    16.7% against 14.0% / 9.4%; the port issues fewer loads between its waits (static global loads 24 / 18 against
    the original's 97 / 62). Not fixed.
- Hankel f16 3x3 q32g1w1: the epilogue's operands (kernel-argument pointer, first channel, partition) lived in SGPRs
  through the loop and spilled to VGPR lanes (4 on gfx950 / gfx942, 8 on gfx90a). Formed before the loop as VGPR
  copies: no spills on that config on the three targets, occupancy unchanged (f7681a64fe7). Other q32g1w1 3x3 forms
  keep 0-6 lanes (form 0 stride 2: 3 on gfx950, 6 on gfx90a).

### 2026-12-14  wgrad tile x loads in flight; Hankel SGPR spill audit  [tile done; audit open]
- Tile wgrad: below 2^31 bytes of x the strips read x through a buffer resource with no branch a filter row, the
  next row's loads ahead of this row's FMAs (2efd8a88fab). Loads outstanding at the strip loop's waits (gfx950 f16):
  3x3x3 channels-last 9 -> 27, 5x5 channels-first 11 -> 23 (the original's deepest wait: 17). Occupancy kept or
  raised (3x3x3 NHWC f16 4 -> 5 waves; 5x5 NCHW f16 6 = 6). Larger x: channels-last takes the per-position path,
  channels-first keeps the branch form.
- Hankel SGPR lane spills, compile sweep of every Hankel kernel vector (bpc / fill collapsed) at f7681a64fe7 with
  the 51810fbbc08 core: gfx950 140 of 252, gfx942 72 of 186, gfx90a 110 of 186 (max 50 / 26 / 32 lanes; no VGPR
  spill, no scratch). Largest at stride 2, form 0 and the g4 / w2 schedules. The worst (bf16 3x3 q32g4w1 stride 2
  form 0, 46-50 lanes) keeps its spills in the row and tile loop latches (loop counters, row geometry), not in the
  step's MFMA loops; lane predicates as VGPR 0 / 1 values did not change it (46 -> 48). Open.
- golden.py check (jitkc_conv_budgets) compiles the descriptor defaults only (variant floor), so it compiles no
  Hankel vector.
