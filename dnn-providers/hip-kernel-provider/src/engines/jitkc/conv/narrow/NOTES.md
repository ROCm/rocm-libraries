# Narrow-output convolution notes (conv_narrow, conv_narrow_wrw)

Design: [DESIGN.md](DESIGN.md) (the engine as it is now). This file is the dated journal.

Lane journal for the NARROW port; the integrator promotes general findings to jitKC's conv playbook
(`kb/playbooks/conv.md`) at merge. No
customer shapes: shape classes only.

## Scope and members

- Operation: convolutions with at most 8 channels on one side, forward (output layers, K <= 8), backward data
  (stem input gradients, C <= 8) and backward weights (both sides); fp32/fp16/bf16; NCHW, NHWC and strided views;
  1-D to 3-D; groups 1.
- Members (port of the hip kernel provider's CONV_NARROW_FWD/BWD/WRW, `descriptors/conv/narrow/kernels/` on the
  conv branch):
  - `src/engines/jitkc/conv/narrow/kernels/conv_narrow/conv_narrow_fwd.jitkcd.json`, `src/engines/jitkc/conv/narrow/kernels/conv_narrow/conv_narrow_bwd.jitkcd.json`
    (kernel module `src/engines/jitkc/conv/narrow/kernels/conv_narrow/conv_narrow_main.lua`) and their first launch
    `src/engines/jitkc/conv/narrow/kernels/conv_narrow/conv_narrow_prepare.jitkcd.json`;
  - `src/engines/jitkc/conv/narrow/kernels/conv_narrow_wrw/conv_narrow_wrw.jitkcd.json` and its reduce
    `src/engines/jitkc/conv/narrow/kernels/conv_narrow_wrw/conv_narrow_wrw_reduce.jitkcd.json`.
- Targets: 16x16 MFMA (gfx90a, gfx942, gfx950 incl. 16x16x32), WMMA (gfx11, gfx12; gfx1250 16x16x32 and exact-fp32
  16x16x4, new work), the vector ALU everywhere.
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/language/modules.md`.

## Findings

- LLVM hoists tid-derived per-lane invariants of a fully unrolled per-step load or decode (KS x KPL channel
  offsets and bounds, a window decode with WPT elements) out of the step loop, where they stay live as registers;
  an opaque copy of the lane base inside the step keeps them there at a few VALU per element. Scope: gfx942, gfx1100,
  matrix-atom narrow configs. VERIFIED(compiler): 284 VGPR + 28 AGPR -> 202 VGPR (fwd 16-bit 64x1 channels-first),
  wrw scratch spills -> 0 (journal 2026-12-03).

- The step-invariant part of the wrw B expand (an element's window index, B index and pixel) is worth keeping in
  registers; the opaque device loop that stopped the spills also put the whole decode back into every step. The
  profile phase (rocprofv3, GAPS P4) measured 1.9-4.5x the original's VALU instructions on the 9 slowest matched
  wrw configs with equal MFMA, LDS, VMEM and wave counts. Scope: gfx942, matrix-atom wrw. VERIFIED(hw counters)
  for the cause; the fix (094489b8a4e) is VERIFIED(compiler) only (expand 280 -> 20-30 instructions a step on the
  32x2 stem tile), GPU re-measure pending.
- The VALU fwd/bwd filter row is wave-uniform: read through the constant address space in wide pieces from one
  uniform row address (an opaque, readfirstlane'd base: LLVM otherwise re-reads the pointer from the kernel
  arguments every iteration). gfx942 channels-last f32 loop 167 -> 58 instructions; matched 0.21-0.26x -> 0.74-0.79x
  after the first half (3eda177df03, VERIFIED(hw)); the second half (c5962a5715d) VERIFIED(compiler).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Taps on the GEMM's N axis, gather of products | wide tensor read once (+ band / strip halo); N = narrow channels x taps | one side <= 8 channels | `src/engines/jitkc/conv/narrow/kernels/conv_narrow/conv_narrow_main.lua` | port, not yet GPU-validated | the original's NARROW.md |
| Wide-pixel reduction for backward weights, split partials + fixed-order reduce | wide operand read once; partials [split][wide][ncp] | one side <= 8 channels | `src/engines/jitkc/conv/narrow/kernels/conv_narrow_wrw/conv_narrow_wrw.jitkc` | port, not yet GPU-validated | the original's NARROW.md |

## Decision journal

### 2026-12-03  Catalog as knob domains and constraints (policy B)                        [keep]
- Hypothesis: the original's generator rules (filter classes, ko and cm tiers, named tiles, LDS and A-register
  legality) are expressible as descriptor knobs + constraints, widened by "each atom on every arch that runs it".
- Result: per-arch counts equal the original's basis (gfx942 fwd 1210 / bwd 1272, gfx950 2160 / 2586, gfx1100
  742 / 800); tile and filter class are enum knobs (40k-vector product, 0.3 s per arch, against 3.3M / 30 s with
  separate tile knobs). `av` (vector loads) replaces the original's layout field, which its kernel never read.

### 2026-12-03  Per-lane invariants stay in the step (opaque copies)                      [keep]
- Hypothesis: the fwd channels-first configs need ~100 more VGPRs than the original because the per-element channel
  offsets and bounds are hoisted out of the step loop.
- Experiments (gfx942, f16 64x1 p3, cm 128): removing the tail turns 268, no prefetch 258, plain division 285,
  block order / no SLP 284: none moved it. An opaque lane base and stride per step: 202 (the original: 186).
- wrw: the window decode at a runtime row length (divisions) was hoisted the same way; a compile-time pitch, an
  opaque thread id per step and a device expand loop removed the scratch spills (gfx1100 wmma 3x3x3: 163 VGPR
  spills -> 0; gfx942 16-bit ko 8 3x3x3: 446 + 190 AGPR -> 310 + 54; the original: 167 + 976 B scratch).

### 2026-12-03  Register pressure: B base, expand unrolling, reach mask, accumulator cap           [keep]
- CDNA, one column group in LDS (no CN_BR): the B fragment addresses are loop-invariant and LLVM hoisted every
  read out of the step loop (gfx950 8-wave 64x2 tiles at cm 320: 256 VGPR + scratch). An opaque lane B base per
  step: 238-242 VGPR, no spills. On gfx11 the same change spilled more (the reads cluster ahead of the WMMAs), so
  wave32 keeps the plain address.
- wrw expand: a device loop with a constant trip count was fully unrolled again; an opaque trip count keeps it a
  loop (gfx1100 WMMA 1x4x4 stem: 256 + 60 spilled -> 166 VGPR; the original: 250).
- wrw vector ALU, output layers: the non-finite tap test's per-column decode is uniform and was hoisted into SGPRs
  (gfx1100: 1443 SGPR spills); a device function returns the column group's reach mask once per non-finite pixel
  (119 VGPR, none).
- wrw WMMA 2-row tiles over wide column sets held 224 fp32 accumulators a lane; the BUDGETS.md cap acc <= 128 is
  now a descriptor constraint (removes 152 vectors on gfx950, 52 on gfx11 / gfx12).
- Still open: gfx11 channels-first 16-bit A loads (16 elements a fragment, one VGPR each in flight; the original
  spills on the same configs). A full-catalog compile sweep will set a register-model constraint for them.

### 2026-12-03  gfx11 channels-first spills: keep, except the groups where every vector spills    [keep]
- A full compile of the gfx1100 matrix catalog (fwd, part of bwd) shows the spilling vectors are not monotone in
  any budget feature (column tiles, cm, prefetch): LLVM allocation near 256 VGPRs. Decision (coordinator, logged
  for the user; reversible): keep the spilling vectors (the original spills on many of the same configs; autotune
  picks), and drop the two groups where every vector spilled: gfx11 channels-first (av 0) 64x1 p3 at cm 64 and
  32x2 p1 at cm 128 (fwd 742 -> 686, bwd 800 -> 738 on gfx1100; gfx12 unchanged).

### 2026-12-03  wrw expand: hoist the step-invariant decode, compactly                    [keep]
- Hypothesis (from the profile phase, job 68745393, 9 worst matched wrw configs on gfx942): the main kernel's
  extra time is ALU work, not memory or LDS: port/base `SQ_INSTS_VALU` 1.9-4.5x, `SQ_INSTS_MFMA` / `SQ_INSTS_LDS` /
  `SQ_INSTS_VMEM_RD` / `SQ_WAVES` ~1.0, `SQ_LDS_BANK_CONFLICT` 1.00, TCC misses 1.00; reduce kernels equal.
- ISA (32x2 stem tile, f16): the original's expand is 4 ds_read_u16 + 4 ds_write_b16 a step on hoisted addresses;
  the port's ~60 instructions an element (signed divisions by constants, select chains) every step.
- Change: <= 8 elements a thread: tables once a block (window index, B index, pixel; 3 registers an element), a step
  checks the pixel edge (output layers: when the step width is a multiple of the stride, else the per-step path).
  More elements: the thread's pixel is fixed (NT a multiple of KR), the column decodes unsigned by constants.
- Result (compiler, gfx942): 32x2 stem tile expand 280 -> 20-30 instructions a step; 64x1 output layer: the 8 LDS
  reads issue together (VGPR 70 -> 92, no spills); 7x7 stem: 85 -> 50 instructions an element. GPU: pending.

### 2026-12-04  matrix step loop: the original's LDS and scalar forms                      [keep]
- Gaps (parity re-measure at 48ffe8d0be9, gfx942, matched): 1x7 1-D dense forward f16 0.914 channels-first and
  0.877 channels-last; single-channel 3-D input gradient f32 (c1 k32 3x3x3) 0.860. Narrow is the cross-engine
  winner on both classes.
- ISA (shipped code objects against the original through HIPRTC, `gfx942:sramecc+:xnack-`, one 4-step round):
  16 `ds_write_b32` product stores where the original pairs 8 `ds_write2_b32`; 8 `s_mul_hi_u32` of the per-turn
  step division; on the 3-D layer 16 `ds_read2_b32` B reads where the original issues 8 `ds_read_b128`; VGPRs 96 /
  88 / 96 against the original's 74 / 60 / 70 (1x7 channels-first SGPR spills 5).
- Changes: incremental step walk; products from one lane address at compile-time offsets; B runs of U k-steps in
  one 16-byte read; turns after a round's first behind a uniform step-count branch (ceil rounds, no separate tail),
  and the skipped path zeroes the buffer the turn would reload.
- Result (compiler, gfx942, a round): 1x7 channels-first 8 `ds_write2_b32`, 0 `s_mul_hi_u32`, 70 VGPRs, 84 SGPRs,
  no spills (7 waves a SIMD, LDS-bound; was 5); channels-last 70 VGPRs (7 waves, as the original's 60; was 88 and
  5); 3-D input gradient 8 `ds_read_b128` + 8 `ds_write2_b32`, 66 VGPRs. VALU and SALU a round at or below the original's.
  Sampled catalog vectors (100 over gfx942 / gfx90a / gfx950 / gfx1201 / gfx1151): VGPRs lower on 88, higher on
  6; vectors with VGPR spills or scratch 16 -> 3 (two that spilled before, with fewer spills; one new: a gfx12
  wave32 16-bit cm 128 tile at the 256-VGPR edge, 3 VGPRs). The sampled budget sweep found one more such gfx12
  tile (2 VGPRs). GPU: pending (matched proof staged as parity-nar).

### 2026-12-05  gfx12 tiles at the 256-VGPR edge: keep                                  [keep]
- The two gfx12 wave32 16-bit cm 128 tiles that spill 3 and 2 VGPRs after the matrix step loop change stay in the
  catalog. Decision (user): same rule as the gfx11 channels-first spills; autotune picks around them, and no group
  spills on every vector.

### 2026-12-05  wrw expand loops: {unroll = 1} instead of an opaque trip count  [keep]
- Hypothesis: the expand loops' opaque trip counts (NAR7) were VGPR values, so LLVM treated the loops as divergent
  (exec-mask loops) and hid the count; jitkc.for_'s `{unroll = 1}` keeps them rolled with the count known.
- Change: both expand loops (`conv_narrow_wrw.jitkc`) take `cdiv(EPT, 4)` as a constant bound and `{unroll = 1}`.
- After: A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151. 55 vectors, 28 changed: VGPRs median -3 (lower on 20, higher on 3; -25 to +15), instructions
  median -2.0% (-8.5% to +0.4%), occupancy up on 5 (gfx942 / gfx90a 6 -> 8, gfx1151 10 -> 12 and 6 -> 7) and down on 2
  (gfx942 / gfx90a 8 -> 7, a VALU f16 1x1x7 tile at 63 -> 65 VGPRs); spills lower on 10, higher on 2 (+1, +3 on gfx950
  tiles that already spilled).
- Decision: keep (net gain, two occupancy losses noted). Speed: next acceptance run.

### 2026-12-08  gfx1250 matrix forms (wmma125_*): new work, not a port                  [keep]
- Context: the original ships no gfx1250 narrow matrix configs (its next-steps list names gfx1250 matrix cores);
  on gfx1250 the port had the VALU form only (fwd 384, bwd 546, wrw 996 vectors).
- Change: atoms `wmma125_f16`, `wmma125_bf16` (16x16x32) and `wmma125_f32` (exact fp32 16x16x4) in fwd, bwd and
  wrw, wired as the gfx12 atoms: descriptor lets `ka` 32 / 4 and `kpl` 16 / 2 (reduction step 32 / 8 channels),
  atom on target `wmma_layout == "gfx1250"`, planner `atomOf`. The kernels already take every lane's run from
  `A:k0(ln)` on both operands and the C slots from `c_row`; no `a_coord` / `b_coord(ln, 0)` and no hard-coded K 16
  or 8-element run (loads up to 32 bytes a fragment, LDS reads through `A:load`). The fp32 atom's 8-byte runs pair
  into one 16-byte load (U 2), as `mfma16_f32`'s U 4.
- Catalog (`jitkc hipdnn`, 13 targets, before / after): gfx1250 fwd 384 -> 1184, bwd 546 -> 1650, wrw 996 -> 2454
  (wmma125 f16 / bf16 / f32: fwd 288 / 288 / 224, bwd 400 / 400 / 304, wrw 486 each); every other target's
  vector set identical. 320 KiB LDS admits the 7x7 / 3x7x7 stem classes up to ko 8 on the matrix forms.
- Compile (gfx1250, `jitkc compile`, the CLI at this tip's jitkc): a 150-vector sample (each engine / atom /
  filter group's largest cm plus a seeded fill): 0 failures, no VGPR spills or scratch, up to 580 VGPRs; SGPR
  spills to VGPR lanes in 33 wrw vectors and 3 fp32 fwd / bwd vectors (wrw spills them on the other targets
  too). The whole new catalog: see the next entries.
- Not run on gfx1250 hardware or the emulator.

### 2026-12-08  gfx1250 VALU vector-load rows: a rolled loop                              [keep]
- Finding (E1 / E3 compile sweeps): VALU bwd f16 `av` 1 configs on gfx1250 at 552-1024 VGPRs with SGPR spills to
  memory and scratch (3x7x7s2 ko 4 w32r2n4o2p0d1: 1024 VGPRs, 196 VGPR spills, 76 SGPR spills to memory; 1x7x7s2
  ko 4 w32r4n4o2p0d0: 552 VGPRs, 381 to memory, 324 B scratch). The original compiles the same configs at 573 /
  338 VGPRs without memory spills.
- Not the register budget: the workgroup is 128 threads, where LLVM's gfx1250 budget is already 1024 VGPRs
  (kb/gpu/gfx1250.md), and the 3x7x7 config uses all 1024 and still spills, so an occupancy or
  workgroup-size attribute cannot help.
- Cause: VALU tiles on gfx1250 hold up to CPT 294 product columns a thread: the 320 KiB LDS admits tiles that
  every other target's LDS bound excludes (their largest CPT: gfx950 74, gfx11 / gfx12 56, gfx942 28). With
  `av` 1 one channel iteration's 16-byte load feeds VE rows (8 for 16-bit), unrolled, so the iteration needs VE x
  CPT wave-uniform filter values (up to 2352). LLVM issued the rows' scalar loads together (123 `s_load_b512` in
  the 1x7x7 channel loop) and moved the overflow through VGPR lanes (374 `v_readlane`, 381 `v_writelane`, 511
  `s_mov_b64` around the `v_pk_fma_f32` pairs) and scratch. The `av` 0 path (one row an iteration) of the same
  tiles had no memory spills (242-360 VGPRs).
- Experiments (23 VALU vectors over CPT 14-294, `jitkc compile --target gfx1250`, resources from the compile JSON):
  `jitkc.autovectorize(false)`: no change (the backend pairs the FMAs anyway, GAPS DW1-6); one scalar load a value:
  memory spills fewer but VGPRs up to 655; a `sched.barrier` after each row: worse on the large tiles (1024 VGPRs,
  402 VGPR spills); the VE rows as a rolled device loop (`{unroll = 1}`, the channel picked from the loaded words
  by the uniform counter): no memory spills, no scratch and no VGPR spills on any of the 23 (3x7x7 ko 4: 1024 ->
  364 VGPRs; 3x7x7 ko 3: 742 -> 282; 1x7x7 ko 4: 552 -> 244; the small tiles CPT 14-56: 100-228 -> 56-161 VGPRs,
  SGPR lane spills 34-61 -> 0-4). Two mid-size tiles take more VGPRs in exchange for their memory spills (CPT
  108: 206 -> 292; CPT 147: 206 -> 334, SGPR lane spills 312 -> 50).
- Change: gfx1250 runs the rows rolled (`ROLL_ROWS`, keyed on `wmma_layout == "gfx1250"`); other targets keep
  the unrolled rows they were measured with (their code objects are unchanged: disassembly of base and head
  compared on gfx1201, gfx942, gfx950 VALU `av` 1 vectors).
- Coverage-aware answers: the engine serves narrow layers (here stem input gradients, a real class); the 7x7 and
  3x7x7 stem classes with 2-4 channels now also have gfx1250 matrix forms (wmma125, previous entry) and the
  STEM_BWD engine's gfx1250 forms; the fix is cheap and keeps the configs, so nothing is trimmed. Whether the
  rolled rows cost speed on the small tiles (a loop branch and three selects a channel against CPT FMAs) is for
  the first gfx1250 measurement; extending the rolled form to other targets needs their measurement first.
- Remaining memory spills in VALU `av` 0 configs (unchanged by this entry): see the catalog compile below.

### 2026-12-08  gfx1250 catalog compile (matrix forms and the VALU rows)                   [record]
- Every gfx1250 vector of conv_narrow_fwd and conv_narrow_bwd (VALU included: their kernel changed) and every
  wmma125 vector of conv_narrow_wrw: 4292 `jitkc compile --target gfx1250` runs, resources from the compile JSON.
  0 failures.
- Matrix forms (3362): no VGPR spills, no scratch, no SGPR spills to memory; SGPR spills to VGPR lanes in wrw 611
  of 1458 (as on the other targets) and in 22 of 1904 fwd / bwd. VGPRs up to 977 (ko 8 7x7 stem tiles at cm 128:
  one wave a SIMD; 30 vectors above 512): occupancy, not correctness, and a tuning item once gfx1250 runs.
- VALU (930): no VGPR spills; max 364 VGPRs (was up to 1024). 23 ko 8 vectors (14 `av` 0, 9 `av` 1; 3x3, 3x3x3
  and 3x7x7 classes) still spill 3-182 SGPRs to memory (36-68 B scratch) at 183-250 VGPRs, so not for lack of
  VGPRs; not root-caused yet (next step: the ISA of the 3x7x7 ko 8 bwd tile, 181 spills).
- Other targets: `jitkc hipdnn` vector sets unchanged on 12 targets; VALU `av` 1 code objects identical
  (disassembly) on gfx1201, gfx942 and gfx950.

### 2026-12-11  VALU vector-load channel loop: the next group's load issued ahead            [keep]
- Gap: the f32 channels-last 3x3 output heads (k 8) at 0.84-0.87x on gfx950 (matched 0.838, 115 vs 138 us).
  Earlier fixes brought the VALU, VMEM and LDS counts to the original's; the extra wait was not isolated.
- Root cause (the run's code objects, gfx950 `w32r2n4o2p0d0` ko 8): the channel loop's body is the same as the
  original's (one 16-byte x load, 36 `v_pk_fma_f32` over four filter rows of 18 values), and both wait on the x
  load at the top of every iteration (`s_waitcnt vmcnt(0) lgkmcnt(0)`). The original holds the four rows in 72
  SGPRs, spilling other SGPRs to VGPR lanes to make room. The port issues three rows, waits, and only then the
  fourth row's scalar load into the first row's SGPRs, so it waits for a second load every iteration.
- Change: the next channel group's 16-byte load is issued ahead of the current group's FMAs (carried in the loop
  values; out of range after the last group). f32 with rows of at most 18 values unrolls the loop by 2, so the
  carried words alternate registers rather than being copied at the end (a copy waits on the load in flight).
  Larger rows and the 16-bit forms stay at one copy: unrolled, they spilled SGPRs to VGPR lanes inside the loop.
- Compile (gfx950 f32 ko 8 1x3x3 `w32r2n4o2p0d0`): 61 -> 65 VGPRs, SGPR lane spills 16 -> 29 (none in the
  channel loop), no scratch; f16 gfx950 71 -> 74 VGPRs; gfx942 f32 bwd and gfx1201 f32/bf16 compile with no
  scratch or VGPR spills; gfx1250 (rolled rows) code object unchanged. Speed: pending the gfx950 validation.

### 2026-12-11  forward fusion  [decided]
- `jitkc:conv_narrow_fwd` takes fused pointwise chains: hook `y` (n, k, z, p, q) in i64 in `storePlane`, on each
  fp32 sum before its rounding, inside the store's guard (one thread writes each output, so the chain runs once an
  element). Output heads are usually followed by a bias and a sigmoid or tanh. Backward data calls no hook.
- Unfused code objects unchanged (golden.py check: gfx1151, gfx11-generic, gfx942, gfx950, gfx1250).
- Cost, bias + strided residual + relu, gfx950: the VALU default vector keeps 48 VGPRs / 82 SGPRs; a matrix vector
  (mfma16_bf16 3x3x3 ds 1) goes from 170 to 186-193 VGPRs, SGPR spills to VGPR lanes 2 to 18 (none to memory):
  the request's pointer and stride params are kernel arguments.
