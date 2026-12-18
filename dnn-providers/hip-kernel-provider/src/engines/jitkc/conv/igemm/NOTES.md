# conv_igemm notes

Design (algorithm, knobs, planner, precision, measured status): [DESIGN.md](DESIGN.md). This file is the dated
journal.

## Scope and members

- Operation: implicit-GEMM convolution, forward and backward data, NDHWC activations, K T R S C/g filter, fp32,
  fp16 and bf16, 1-D/2-D/3-D, any groups, stride, dilation and padding; f32 accumulation, one rounding.
- Member kernels: `conv_igemm.jitkc`, one kernel file for two descriptors, `conv_igemm_fwd.jitkcd.json` and
  `conv_igemm_bwd.jitkcd.json` (knob `dir`). A port of the hip kernel provider's K1 unsplit core
  (`ConvIgemmCore.h`: `K1Tiles`, `K1Halo`, `k1ConvMma`, `k1ConvFma`) with its swz, halo, dma, pack and xcd variants.
  hipDNN engines `jitkc:conv_igemm_fwd`, `jitkc:conv_igemm_bwd` (JIT only), on every target the atoms below serve,
  gfx11 WMMA included.
- Targets: MFMA gfx90a, gfx942, gfx950 (gfx950 adds 16x16x32 / 32x32x16 and the LDS DMA ring); WMMA gfx11, gfx12;
  gfx1250's native WMMA (`wmma125`, compiled only); FMA every target. gfx908 waits for std.mfma's gfx908 rows.
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/gpu/gfx942.md`,
  `kb/gpu/gfx950.md`, `kb/gpu/cdna-common.md`, the conv family notes `kernels/conv/NOTES.md`.

## Findings

- Two descriptors share one kernel file only without a `kernel:` header line (the loader checks it against the
  descriptor name). Scope: any jitkc kernel tree. VERIFIED(jitkc check).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Implicit GEMM, register-staged single LDS stage | A gathered per k-step (one tap x bk channels), B the filter row; two barriers a k-step | every layer | `conv_igemm.jitkc` (default) | port | hip kernel provider `ConvIgemmCore.h` `k1ConvMma` |
| XOR-swizzled LDS rows | conflict-free 16-byte fragment reads, no row padding | 16-bit, vec 8 | knob `swz` | port | same, `K1Swz` |
| Halo A tile | a block's rows plus the shift range staged once per channel chunk, every tap reads at an offset | unit stride, "same" extents, shift range <= 64 rows | knob `halo` | port | same, `K1Halo`; rocKE dgrad |
| LDS DMA ring | buffer -> LDS loads into 2-4 swizzled stages, one barrier a k-step | gfx950, 16-byte vectors | knob `dma` | port | same, `loadLds` |
| Tap packing / flat reduction | k-steps of whole taps / taps x channels end to end | reduction channels below bk / not dividing bk | knob `pack` 1 / 2 | port | same, `K1Tiles` PACK |
| Stride-phase backward data | one GEMM per (group, stride phase), dy gathered at unit stride with a negative tap step | every backward-data layer | `dir` bwd | port | same, `k1PhaseAxis` |
| XCD-contiguous block order | blocks sharing an A tile on one L2 | gfx942, gfx950 | knob `xcd` | port | same, `k1XcdOrder`; `kb/gpu/gfx942.md` |

## Decision journal

### 2026-12-02  Port of the K1 unsplit core  [open]
- Hypothesis: the K1 main loops port one for one onto std.mma atoms and std.buffer resources, at matched-config
  parity with the HIP code objects.
- Source: hip kernel provider conv branch, `descriptors/conv/igemm/kernels/ConvIgemmCore.h`.
- Bound: per config, the HIP original's time (matched-config A/B, ACCEPTANCE.md).
- Scope: gfx942 MI325X first, then gfx1201; gfx950 at the milestone sweep.
- Before: HIP CONV_IGEMM_FWD / BWD (baseline captures).
- Change: `conv_igemm.jitkc` and its two descriptors.
- After: pending.
- Decision: pending.
- KB used: `kb/language/reference.md`, `kb/language/pitfalls.md`.

### 2026-12-03  Backward data sums only in-range dy (PyTorch NaN / inf semantics)  [done]
- Hypothesis: PyTorch's backward data (conv*_input) sums only the dy positions that exist; the stride-phase GEMM
  reads a tap past the dy edge as zero and multiplies it by the filter, so an infinite filter value there makes a
  dx element NaN where PyTorch's is finite. Recomputing only the NaN outputs, over in-range taps, matches PyTorch
  at no main-loop cost.
- Source: PyTorch f64 on the harness's NaN / inf input patterns (forward multiplies padding as zeros, backward data
  skips missing dy).
- Bound: the unchanged kernel's time, per config (matched A/B).
- Change: the epilogue folds every output into a per-thread probe (`probe + v x 0`, one fma); a wave or thread whose
  probe is NaN rereads its stored outputs and rewrites the NaN ones with the in-range sum. The phase's gather
  offsets wait in LDS (dead across the main loop otherwise).
- Static cost (114 sampled vectors, gfx942 / gfx950 / gfx1201): main loops within +-3 instructions; LDS +12 bytes;
  MFMA / WMMA register use within +-3; the FMA tiles take 12-34 more VGPRs (the scheduler's choice: the main
  loops' instructions are unchanged), 4 vectors lose an occupancy step.
- After (gfx942 MI325X, 576 real-model backward-data graphs, each side autotuned, against the run before the
  change): engine-level speedup over the HIP original 0.737x before, 0.741x after; per graph, the after/before
  ratio of (HIP time / port time) has geomean 0.997 (graphs above 100 us: 1.001), 5th-95th percentile 0.94-1.07
  (run-to-run noise, symmetric). On the harness's NaN / inf-pattern graphs the NaN outputs drop to PyTorch f64's
  counts where checked (grouped 3-D 183 -> 108, two channels a group 48 -> 18); the device test's infinite-filter
  cases pass on gfx942.
- Decision: adopted (no loss).

### 2026-12-04  Split reduce: the original's order, full-lane rows  [pending measurement]
- Hypothesis: the reduce after flex and split-K tiles traced 1.1-1.3x the original's on four of five layer
  classes (gfx942 MI325X). The original's `ConvIgemmReduce` (`k1ReduceSplits`) walks the partial run flat, one
  element a thread, adding splits in order from 0 (groups 1, one dword load and wait a split). The port already
  passes groups 1, so its order is bitwise the original's; the grouped wrw reduce's lane groups (G = the split
  count rounded up to a power of two) would reassociate the sums and are not the fix here. What differs is the
  walk: rows of the output channels, rounded up to a power of two of lanes, leave lanes idle (384 channels: 128
  lanes a row for 96 chunks of 4, a quarter idle; 640 / 1280: three eighths), and the idle lanes still issue their
  clamped loads.
- Change: a packed channels-last output without a fused epilogue is one run; the planner gives the reduce rows of
  the widest 4 x 2^k (at most 1024) dividing it. Same kernel and knobs (no new code object), same order.
- Static: port reduce 81 VGPRs / 106 SGPRs against the original's 9 / 26; its split loop issues 4 loads before
  adding them, and below 4 splits one at a time (dependent wait each).
- After: pending (matched trace of the five traced split items).
- Decision: pending.
### 2026-12-04  Flex register tile: fast offsets and the tap cursor as uniform branches  [open]
- Hypothesis: the gfx942 flex tile's forward main kernel at 0.94x on an unpadded 3-D 384-channel 3x3x3 16-bit
  layer (executed VALU 1.31x, SALU 1.58x the original at equal MFMA, LDS and VMEM; a padded 2-D control on the same
  config at parity) comes from the k-step's offset code, not the tap decode: the port selected between the fast and
  the masked offsets, so every step ran both, and its cursor evaluated every wrap level with selects. The original
  branches on both (uniform), and the 3-D layer's blocks take the fast form.
- Source: `ConvIgemmFlexReg.h` (`offsets`, `advance`) at the original's commit; both code objects at
  gfx942:sramecc+:xnack-, the main loop's basic blocks counted per path.
- Before (per k-step, a wave): fast blocks 34 VALU / 54 SALU (original 6 / 23); masked blocks 34 / 54 (original
  22 / 37). From the measured counters: 3-D excess 29 VALU and 30 SALU a step, 2-D excess 13 VALU a step, as the
  static paths predict.
- Change: `k1flex.reg` offsets: `jitkc.if_(fast, ...)` with results instead of selects; `k1flex.common` cursor
  option `branchy` (nested `jitkc.if_` with results), used by `k1flex.reg`. `k1flex.dma` keeps the selects: as
  branches its two cursors cost 12-28 VGPRs and spill the 256-wide tile to scratch.
- After (static): fast 6 VALU / 24 SALU, masked 22 / 38; backward data 22 VALU, SALU 49 -> 37 a step. Every gfx942
  flex vector stays within 256 VGPRs (2 waves a SIMD, unchanged), no new spills; every gfx950 flex object and the
  sampled gfx90a / gfx1201 objects (which do not import `k1flex`) are byte-identical.
- Decision: pending the gfx942 matched A/B and counters (staged).

### 2026-12-04  Full-lane rows rule moved to a shared helper  [done]
- The split reduce rows rule above is now `splitReduceFullLaneRows` in `common/JitkcConvSplitReduce.hpp`, applied
  to the reduce launch as built: it rewrites the launch only where y's strides are the partials' packed strides,
  the reduce runs groups 1 and no fused epilogue is fused, so the planner no longer decides the run form itself.
  Same plans as before for igemm; conv_direct's split-C and the group VALU wrw reduce call it too.
- The host test of a run 4 does not divide (7 x 7 x 70) expected 49 rows; the plan keeps the output's own (h, w)
  rows, 7 x 7, as the rule says: corrected.


### 2026-12-05  xf32: a k step's fragment reads as one LDS clause  [open]
- Evidence (matched, gfx942, maskrcnn-class c256 200^2 fp32 fwd/bwd, 128x128x16 2x2 xf32: 0.932 / 0.940, all three
  measures): the hot loop's static counts are below the original's (454 against 590 instructions, VALU 344 against
  312, MFMA 32 both), LDS 20 KB on both sides (equal occupancy), but each of the 8 fragment reads was followed at
  once by `s_waitcnt lgkmcnt(0)` and its TF32 rounding; the original issues 4 reads as a clause, waited on with
  lgkmcnt(3..0).
- Change: `multiply` reads the k step's A and B fragments, then `sched.fence()`, then rounds (xf32, unswizzled).
- After (COMPILED, gfx942): the loop's reads form one clause per k step with progressive waits; 128x128x16 fwd VGPR
  142 -> 130. Sample of 20 xf32 vectors: VGPRs down on 17 (up to -68), up on 2 (+8, +1), one bwd VGPR spill
  62 -> 16, SGPR spills within +-3. Tried: all k steps' reads before one fence keeps the reads paired (ds_read2
  across steps) but adds up to 69 VGPRs on bk 32 / 64 tiles. GPU proof staged (perf/stage/parity-resid).

### 2026-12-05  FMA k loop: the original's unroll 2, no further  [done]
- Hypothesis: the FMA form's k loop (two k-steps an iteration, as the original's `#pragma unroll 2`) has a
  constant trip count, so LLVM unrolled it further than the original does, holding more steps' fragments live.
- Change: `fmaMultiply`'s device loop takes `{unroll = 1}` (jitkc.for_'s unroll option); the two steps an
  iteration stay as written.
- After: A/B of shipped catalog vectors (`atom = fma`), base jitkc_convs 4eb91236e7b against the change, one
  jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object; gfx942,
  gfx90a, gfx950, gfx1201, gfx1151. fwd 35 vectors (30 changed): VGPRs median -16 (-52 to +4; 2 higher),
  instructions median -9.2%, occupancy up on 10 (gfx942 / gfx90a / gfx950 6 -> 8, gfx1201 / gfx1151 12 -> 16),
  down on none. bwd 20 vectors (15 changed): VGPRs median -16 (-30 to +5), spills lower on 4, occupancy up on 7 and
  down on 1 (gfx90a 8 -> 7). Default-knob goldens unchanged (the defaults use MFMA).
- Decision: keep. Speed: next acceptance run (the loop now matches the original's shape).

### 2026-12-08  gfx1250 native WMMA (`wmma125`)  [open]
- Hypothesis: the K1 kernel runs gfx1250's 16x16x32 / exact-fp32 16x16x4 atoms through the std.mma contract with no
  kernel change beyond the atom choice, at the original's gfx1250 catalog.
- Source: hip kernel provider commit 4f0809f0ab9 (native gfx1250 bring-up): `K1AtomWmma125{F16,Bf16,F32}`,
  `conv_igemm_{fwd,bwd}[_tf32]_gfx1250` KDPs.
- Bound: the original's gfx1250 engine, config for config (no gfx1250 hardware yet).
- Scope: gfx1250 only; gfx11 / gfx12 catalogs unchanged (separate atom value).
- Before: FMA only on gfx1250 (225 forward / 243 backward-data UKDs).
- Change: atom `wmma125` (constraint, `ka`, `swzk`), 15 + 15 base tiles, 2 + 2 three-bf16 tiles; TF32 siblings
  registered for gfx1250.
- After: `jitkc hipdnn --arch gfx1250` ships 850 forward / 890 backward-data UKDs (625 / 647 `wmma125`) and 30 / 24
  TF32-class; gfx1201 and gfx942 counts unchanged. A 10-config sample compiles, no spills (COMPILED).
- Decision: pending the first emulator and hardware runs.
- KB used: `kb/gpu/gfx1250.md`.

### 2026-12-08  gfx1250 `cf=2` and `split_policy`  [open]
- The original's `cf=2` (fp16 64x64x32 channels-first pointwise in / out) maps to the port's `cfx` + `cf` 1; `wmma125`
  admits `cfx` on that tile only (with the halo loop it needs). `jitkc hipdnn --arch gfx1250`: +2 forward and +2
  backward-data UKDs (852 / 892); a 4-config sample per direction compiles (158 VGPRs; backward data 12 SGPR lane
  spills).
- `split_policy` 1 (no split-K for the qualified HALF backward-data config) needs no knob: the `split` 0 twin of every
  split tile never splits.

### 2026-12-08  E3: gfx1250 code objects against the original's  [open]
- Method (COMPILED): 12 `wmma125` configs from the original's `conv_igemm_{fwd,bwd}_gfx1250` KDPs, plain form (fp16,
  bf16, fp32; 64x64 to 128x256 tiles; swizzled and backward-data `wdirect` tiles), against the port at 76ec38686a9.
- Same in every config: WMMA kind and count, LDS size, `buffer_load_b128` count; the k-loop's LDS reads / writes,
  global loads and barriers; k-loop length within 7 instructions (106-144 against 107-150).
- k-loop schedule: the port issues the next k-step's global loads before the WMMAs (`sched.fence`); in the original's
  object LLVM sinks them past the last WMMA with `s_wait_loadcnt 0` straight after, exposing their latency. The port's
  in-flight registers raise its VGPR peak (102-175 against 73-163; fewer waves a SIMD on 7 of 12, e.g. 6 against 8 on
  bf16 128x64, 6 against 9 on fp32 128x128x16).
- Backward data `wdirect`: the port's k-loop is 24-45 instructions shorter (the original keeps an exec-masked branch,
  64-bit address adds and more SALU in it).
- Whole kernel: the port is 0.35-0.5x the original's instructions forward, 0.2x backward data (the original carries
  split-K as a runtime branch, 64-bit output indices with in-kernel divisions, rolled epilogue loops; the port has the
  `split` 1 twin, host magic numbers, unrolled epilogues and buffer stores).
- SGPRs: forward 68 against 76; backward data 107 both, lane spills 5-13 against 2-8; no VGPR spills or scratch.
- Tool: the lane's E3 scripts (originals by amdclang++ with their pack's defines, the port by `jitkc compile`,
  objects compared with llvm-objdump and the code-object notes; hot loops by dominator analysis).

### 2026-12-10  fp32 accuracy against the original: split-K twins paired by plan  [done: analysis]
- Symptom (gfx950 acceptance pilot, 261afd1a3fa): fp32 max / mean error against the fp64 reference 1.96x / 1.45x the
  original's (forward), 1.76x / 1.40x (backward data), worst 5.8x; 16-bit 1.00x, but not all bitwise.
- Evidence (the pilot's accuracy rows and output hashes):
  - every port fp32 config of a graph gives one hash whatever its atom (fma, mfma16, mfma32) or tile: fp32 MFMA
    here is the FMA chain in k order, so atoms, tiles and contraction are not the cause (the FMA tile already uses
    `jitkc.fma`, as the original's `__builtin_fmaf`); no TF32 rounding (errors are fp32-sized);
  - the worse graphs are exactly the under-filled grids (edge graphs, two-image 40x40 3x3, batch-2 160x160
    pointwise); filled ones (batch-16 200x200 3x3, batch-16 50x50 pointwise) are bitwise equal;
  - the port's error matches one simulated fp32 chain (K 2304: 9.4e-6 sigma measured, 9.9e-6 simulated), the
    original's matches split chains (its split-32 twin: 1.2e-6).
- Cause: twin pairing, not the kernel. The original ships a `.nosplit` twin of every gfx9 matrix-core config (gfx950
  fp32: 50 forward, 45 backward data); its policy-0 config splits wherever the plan does. The port's `split` 0 never
  splits and `split` 1 is the plan. The harness's match key leaves both knobs out, so it graded the port's unsplit
  `split` 0 run against the original's split policy-0 run of the same tile. Re-graded with the twins paired by plan
  (port `split` 1 with policy 0; `split` 0 with `.nosplit`, or with policy 0 where the plan does not split): fp32
  1.00 / 1.00 (4/4 forward, 1/1 backward data bitwise), bf16 and f16 1.00 / 1.00, all bitwise. Every non-bitwise
  pilot pair was a mis-paired twin. Harness patch (report.py) handed to the harness owner.
- Engine change considered and rejected: declining exact-fp32 `split` 0 where the plan splits makes every port fp32
  config at least as accurate as the original's policy-0 config, but removes the plan the original also ships and
  its autotune picks (`.nosplit` wins two of the pilot's real fp32 backward-data graphs), at a perf cost.

### 2026-12-10  Backward data channels-first epilogue: the original's staged runs  [open: gfx950 measurement]
- Symptom (gfx950 pilot): the 64-channel-from-256 1x1 backward-data layer at batch 128, 64x64, NCHW f16 ran 0.69x
  (engine level, 104.8 against 151.8 us) and 0.58-0.67x with the same config forced on both (mfma16 128x64x32,
  4x1 waves, halo, cf, cfx); four other NCHW f16 backward-data layers on `cf` tiles ran 0.81-0.89x.
- Before (gfx950 code objects, that config; the original compiled with amdclang at 59049d015af): main loop at
  parity (port 109 / 115 instructions, 16 MFMAs, 6-8 waits; original 106 / 112, 16, 4-6), same VGPRs (113). The
  epilogue differs: the port stores each accumulator as a 2-byte element (33 `buffer_store_short`); the original
  stages a wave's slab in LDS and writes runs of consecutive positions of one channel as wider stores
  (`global_store_dword`, element stores only where a run is not contiguous). On a layer that writes 64 MiB of dx,
  2-byte scattered stores dominate.
- Change (`conv_igemm.jitkc`): backward data takes the forward channels-first epilogue (LDS strip, runs of
  16-byte vectors); contiguity from the run's last dx offset (`outOff(rl + OV - 1) - outOff(rl) == OV - 1`, aligned,
  inside the block's rows), element stores otherwise; the NaN fix-up runs after it as before. LDS: the strip
  (WTN x (DIM + 16 / EB) a wave), as forward `cf`.
- After (code objects): the pointwise config stores 16-byte vectors (4 `buffer_store_dwordx4` beside the element
  fallback), 115 VGPRs (113 before). Sweep of every backward-data catalog tile with `cf` 1 (plain and halo + `cfx`;
  gfx950, gfx942, gfx1201; 136 compiles a side): no scratch or VGPR spills; VGPRs +0.4 on average; LDS up on 8
  (the strip); 3 tiles cross an occupancy step by 2 VGPRs (128x64 96 -> 98, 128x128 128 -> 130); SGPR lane spills
  up on 5. Also compiled: gfx90a, gfx1151, gfx1250 samples, no spills. Default-knob goldens unchanged.
- Also found (not changed): the original's gfx950 winner on four large bf16 / f16 3x3 backward-data layers
  (0.79-0.81x) is the 256x256 LDS-DMA flex tile, which the port's backward catalog leaves out (`bn != 256`):
  compiled now it still needs 256 VGPRs, 3 VGPR spills, 52 SGPRs spilled to memory and 16 B of scratch (the NaN
  fix-up's live values across the k-loop); its 192-wide sibling (203 VGPRs, 29 SGPR lane spills) serves those
  layers. Next step: keep the fix-up's tap / stride values out of the k-loop (recompute them in the rarely taken
  pass) and re-admit the 256-wide tile.


### 2026-12-11  Flex backward data: the NaN fix-up's values parked in a VGPR; the 256-wide LDS-DMA tile re-admitted  [done: static]
- Cause (gfx950 pilot, e467033c0cf): the original's winner on the large 16-bit 3x3 backward-data layers is the
  256 x 256 LDS-DMA flex tile, which the port's backward catalog excluded (`bn != 256`): compiled, it took 256
  VGPRs, 3 VGPR spills, 52 SGPRs spilled to memory, 16 B of scratch. With the NaN fix-up removed it compiles as
  the forward tile (252 VGPRs, 102 SGPRs, no spills): the fix-up's problem values (the gather geometry, the
  row's first position, the tap counts) were SGPRs live through the k-loop. Reading the params afresh behind
  `jitkc.opaque` in the fix-up only took the spills to 36 (the kernargs themselves stay live).
- Change: setup parks those values (22, split 29) in the lanes of one VGPR (`writelane`, then `opaque`); the
  fix-up reads them back with `readlane`, as conv_igemm_nchw_bwd parks its row geometry. Backward descriptor:
  `bn != 256` dropped from the mfma16x32 flex constraint.
- After (COMPILED, bf16 unless noted, before -> after; VGPRs / SGPR spills, no VGPR spills or scratch after):
  gfx950 256x256 - -> 255 / 10 lanes (k-loop the forward tile's: 1261 instructions, 384 MFMAs, no readlane);
  256x192 203 / 29 -> 200 / 0; 256x192 split 203 / 43 -> 200 / 0; 256x128 f16 151 / 6 -> 148 / 0.
  gfx942 register-staged: 256x256 209 / 48 -> 207 / 10; split 209 / 52 -> 207 / 10; 256x128 207 / 3 -> 204 / 0;
  wdirect f16 215 / 4 -> 212 / 0; f32 207 / 2 -> 204 / 0. k-loops unchanged on every one.
- Speed: pending the gfx950 run (the 0.74-0.84x backward-data layers whose original winner is this tile).

### 2026-12-11  Flex LDS-DMA epilogue: the original's staged 16-byte output runs  [done: static; speed pending]
- Cause (gfx950 pilot): all 12 forward shapes under 0.95x (0.88-0.94x) run the LDS-DMA flex tile on both sides
  (matched 256x256: 0.90x). The k-loops match (the run's own code objects: 1261 / 1210 instructions, 384 MFMAs,
  48 DMA loads, 24 barriers and 12 waits each; the port's 78 extra SALU are cursor selects issued beside the
  MFMAs). The epilogue differs: the port stored four channels a lane (`buffer_store_dwordx2`, 32 a wave: each
  instruction 16 positions x 32 bytes), the original stages each wave's 64 positions x BN / 2 channels in the
  free stages and stores 16-byte runs (`global_store_dwordx4`). The 256x256 output tile is 128 KiB a block
  against 18-36 k-steps on these layers.
- Change: `k1flex.common` epilogue: with `E.stage` (k1flex.dma, BN 256 / 128; 192's 12-granule rows store
  directly, as the original's) and unsplit, a uniform branch on 8-channel aligned runs takes the staged form:
  block barrier, each fragment's four channels to granule (2j + fg / 2) ^ key(p) of row p, wave barrier, then
  GO lanes a position read and store 16 bytes. The fused epilogue and the NaN probe apply before staging; the
  fix-up rereads the stored outputs as before. Both directions.
- After (COMPILED, gfx950): forward 256x256 bf16 252 -> 256 VGPRs (2 waves a SIMD either way), 16
  `buffer_store_dwordx4` a wave; 256x128 f16 146 -> 152; backward 256x256 255 -> 256, SGPR lane spills 10 -> 11;
  192-wide, split and gfx942 register-staged objects unchanged in resources; k-loops identical.

### 2026-12-13  Padded MFMA tiles with 8-byte fragments: rows padded by 8 bytes, not 16  [done: static; speed pending A/B]
- Cause (static LDS audit of 14f65095679, Finding A): the padded row-major tiles were `BK + 16 / EB` elements apart
  (16 bytes of pad) to keep the 16-byte stores aligned. The mfma16 / mfma32 fragments are 8 bytes a lane (16-bit)
  or 4 (f32); at a 16 x odd byte row pitch two rows of a read pass share each bank pair (2-way; f32 32x32x2 4-way).
- Change: `KB.rpad` 8 bytes for non-swizzled MFMA tiles whose fragment is at most 8 bytes (atoms mfma16 / mfma32),
  16 elsewhere (swizzled, xf32 (owned by the xf32 lane), gfx950 K-packed 16-byte fragments, WMMA, fma, bf16x3's own
  planes). The row-major stores (A, B, halo, channels-first units) claim at most the pad's alignment; 16-byte stores
  become `ds_write2_b64`. Descriptors' `ld` let follows (the LDS constraint stays exact).
- Model (check_lds_emitted --report, loop LDS cycles before -> after; MFMAs a loop, spills unchanged):
  fwd f16 mfma32 64x128x64 270 -> 144 (= floor) on gfx90a / gfx942 / gfx950; bf16 mfma16 128x64x32 144 -> 96;
  f32 mfma16 128x128x16 192 -> 128; f32 mfma32 128x128x16 320 -> 192; bwd f16 mfma32 128x128x32 192 -> 112;
  patch 1 mfma16 64x64x32 64 -> 64 (the before had 4 unpriced write2st64). Unchanged (same code object): mfma32x16
  (gfx950), patch 2 (swizzled), wmma (gfx1201), xf32 mfma16 (gfx942). VGPRs +0..+6, LDS 4-10% smaller.
- Speed: port-vs-port A/B staged (r3-lds).

### 2026-12-14  xf32 tiles: rows padded by 8 bytes, not 16  [done: static; speed pending A/B]
- Cause: the xf32 fragments (16x16x8 and 32x32x4: two f32 of one row a lane, 8 bytes) at a 16 x odd byte row
  pitch put two rows of a read pass on each bank pair (2-way), as the other 8-byte-fragment tiles before 2026-12-13;
  the pad-8 change left xf32 to the xf32 lane. Same cause as conv_gemm's xf32 pad (gemm/NOTES.md, 2026-12-14).
- Change: `KB.rpad` 8 bytes for xf32 too; the `_xf32` descriptors' `ld` let follows (bk + 2).
- Model (check_lds_emitted, gfx942, loop LDS cycles before -> after; halo 0 / 1 x cf 0 / 1, both directions):
  mfma16 128 x 128 x 16 and mfma32 128 x 128 x 16 192 -> 128; mfma16 256 x 64 x 16 208 -> 144; halo tiles
  176 -> 144. VGPRs +1..+7, WGs a CU and spills unchanged (backward's SGPR spills to VGPR lanes are the
  descriptor's recorded budget).

### 2026-12-14  Flex LDS-DMA tile: the branchy cursor at 128 and 192 wide  [done: static; speed pending A/B]
- Question (gfx950 acceptance 4e216bfdee2): the 256x192 LDS-DMA flex tile runs on both sides on the 192-channel 3-D
  layers (fwd 0.90-0.94x, bwd 0.81-0.94x engine level); r2-igemm found a k-loop SALU excess from the select cursor.
- Evidence (COMPILED, gfx950, fa647d95389): the six-step k-loop body issues 462 SALU on 256x192 and 450 on 256x128
  (the original's 256x192: 396) at equal MFMA (288), LDS reads (120), DMA loads (42), barriers (24) and waits (12):
  both cursors evaluate every wrap level with selects on every step.
- Change (`k1flex.dma`): the cursors take `C.cursor`'s branchy form (nested uniform branches, as `k1flex.reg` and the
  original) unless the tile is 256 wide.
- After (COMPILED, gfx950, all 24 mfma16x32 flex vectors: fwd / bwd, f16 / bf16, split 0 / 1): 192-wide 462 -> 385-386
  SALU a body, 200 -> 228 VGPRs; 128-wide 450 -> 373-374, 146-154 -> 158-166 VGPRs; no VGPR or SGPR spills, no
  scratch; occupancy unchanged (8-wave blocks, one a CU by LDS; 3 waves a SIMD at 158-166 as at 146-154). 256-wide
  objects unchanged (selects kept: as branches they spill).
- Speed: gfx950 port-vs-port A/B staged (r4-wrwigemm).
