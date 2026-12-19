# Grouped convolution on block-diagonal 16x16 tiles (conv_group): notes

Design and current status of the engines: [DESIGN.md](DESIGN.md).

Policy for this file: `kb/policy/notes.md`. The K4 lane journals here; the integrator promotes general findings to
jitKC's conv playbook (`kb/playbooks/conv.md`) at merge. No customer shapes: shape classes only.

## Scope and members

- Operation: grouped convolution forward and backward data with groups of 2-16 channels (block-diagonal 16x16 matrix
  atoms: one atom serves 16 / cg groups) and of 17-64 channels (wide: each group padded to whole 16-channel blocks),
  3x3 and 3x3x3 / 1x3x3 filters, unit dilation, row stride = column stride; fp32, fp16, bf16; channels-last
  activations, or packed channels-first read in place (cf). Port of the hip kernel provider's CONV_GROUP_FWD / _BWD
  and their three-bf16 (TF32) siblings (conv branch 59049d015af: `ConvGroupCore.h`, `ConvGroupNative.cpp`,
  `gen_group.py`).
- Member kernels (one kernel file, `src/engines/jitkc/conv/group/kernels/conv_group/conv_group.jitkc`, knob `dir`):
  - `src/engines/jitkc/conv/group/kernels/conv_group/conv_group_fwd.jitkcd.json`, `conv_group_bwd.jitkcd.json`: forms halo, rows, wide, fma;
    backward data per stride phase or phase-fused (pf);
  - `conv_group_fwd_tf32.jitkcd.json`, `conv_group_bwd_tf32.jitkcd.json`: wide groups, three bf16 parts;
  - `src/engines/jitkc/conv/group/kernels/conv_group/conv_group_expand.jitkcd.json`: the filter expansion (an auxiliary of all four);
  - `src/engines/jitkc/conv/group/kernels/conv_group_wrw/conv_group_wrw.jitkcd.json` (its own kernel file): backward weights, forms mma,
    wide (MFMA) and fma; fp32 partials per split reduced by `conv_split_reduce`, or dw directly at one split;
  - `conv_group_wrw_tf32.jitkcd.json` (the same kernel file, knob `math` 1): wide groups on MFMA, three bf16 parts of
    x and dy read as 3N images.
- Auxiliaries from `src/engines/jitkc/conv/common/kernels`: the staging transpose and strided copy, the three-bf16 split, the
  fixed-order reduce (wrw).
- Targets: MFMA (gfx90a, gfx942, gfx950; gfx908 after S1's std.mfma rows), WMMA gfx11 / gfx12 (16-bit), and the fp32
  FMA form everywhere.
- Tests: `src/tests/engines/jitkc/conv/group/kernels/test_conv_group.cpp` (fwd, bwd, TF32) and `src/tests/engines/jitkc/conv/group/kernels/test_conv_group_wrw.cpp`
  (every catalog config of every case, f64 reference, relaunch bit-identity, images past element 2^31); shared
  pieces in `src/tests/engines/jitkc/conv/group/kernels/conv_group_test.h`.

## Findings

- Catalog by rule (policy B): constraints carry the original generator's LDS (64 KiB), cf-tile-in-halo and form
  rules, and the `hipdnn.catalog` entries list only tile knobs (dtype, filter and stride classes open). `jitkc hipdnn`
  then yields exactly the original's configs per dtype: fwd 584, bwd 1305 (3-D configs twice: depth stride class),
  fwd TF32 48, bwd TF32 60, wrw 278 (the original's per-atom duplicates collapse: the target picks the atom; wrw
  also drops its filter-depth and split-target twins, which compiled to the same code). VERIFIED(compile:
  `jitkc hipdnn` over gfx90a, gfx942, gfx950, gfx1100, gfx1151, gfx1201, gfx906, gfx1030 in 0.1-0.3 s).
- Registers at descriptor defaults (LLVM 24, `.golden.json`): fwd/bwd CDNA 54-56 VGPRs, no spills; RDNA 119-207
  VGPRs (gfx1151 three-bf16 wide 207): above the original's census median on gfx1201 (105). wrw 106 (gfx942) / 198
  (gfx1151). The wrw chunk loop unrolled (as the original's) reached 129 VGPRs on gfx942 and 170 spilled on gfx1201;
  as a device loop 119 / 0 (journal). To revisit with the performance work.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Block-diagonal 16x16 atom | one 16x16 MMA per 16-channel block and tap serves 16 / cg groups; 1 - cg / 16 of the MACs are structural zeros | cg in {2, 4, 8, 16} | halo, rows, fma (its filter rows) | under evaluation | conv branch 59049d015af `ConvGroupCore.h` k4ConvMma |
| LDS halo with column de-interleave at stride 2 | input halo once per depth tap; 16-byte pixel pad (banks) | small and wide groups | halo, wide, fma | under evaluation | same, k4ConvMma / k4HaloColumn |
| Row streaming | input rows once per band through a double-buffered LDS row, filter in registers, ring of R accumulator rows, per-row buffer records | channels-last, gather stride 1-2 | rows | under evaluation | same, k4ConvMmaRows |
| Stride phases | backward data at stride 2 as unit-stride gathers of the compact taps, per phase or phase-fused through an LDS output tile | backward data | halo / wide pf, the plan | under evaluation | same, phaseAxis, k4ConvMmaPhased |
| Three-bf16 parts | hi*hi + hi*lo + lo*hi into f32 accumulators | fp32 wide groups | wide (math 1) | under evaluation | same, k4ConvMmaWide P 3 |

## Decision journal

### 2026-12-03  Port the forward / backward-data forms with a rule-based catalog  [open]
- Hypothesis: one kernel file with four forms reproduces every shipped K4 fwd/bwd config, and constraints stating the
  original generator's checks reproduce its catalog from tile lists alone.
- Source: conv branch 59049d015af (files in Scope); `kb/language/descriptor.md` (hipdnn.catalog filter entries).
- Bound: memory (halo, rows) and matrix issue (wide).
- Scope: every target with an atom; fp32/fp16/bf16.
- Before: the HIP original (HIPRTC per config).
- Change: this directory; the K4 lane NOTES hold the port plan.
- After: catalog counts above; every sampled form compiles with no spills on gfx90a, gfx942, gfx950, gfx1151,
  gfx1201, gfx906 (fma). Device runs: pending (GPU cluster).
- Decision: open.
- Follow-ups: device correctness; RDNA register counts; the cg bake ablation (fma); gfx950 tr16 reads for wrw.
- KB used: `kb/language/reference.md`, `kb/language/pitfalls.md` (rows 1, 6, 29), `kb/language/modules.md`.

### 2026-12-04  wrw split plan: the original's reduce groups, 4 workgroups a unit  [open]
- Hypothesis: the wrw gap (gfx942 0.782x engine, 0.608x matched) is the split plan, not the main kernel: the reduce ran
  at one split group (one lane walks every split, 6 to 384 workgroups) where `k4WrwReduce` uses up to 16 lane groups
  (288 to 18432 workgroups), and the planner aimed at 8 workgroups a unit where the original's autotune mostly picks 4.
- Source: conv branch 59049d015af `ConvGroupArgs.h` k4WrwReduceGroups, `ConvGroupCore.h` k4WrwReduce,
  `ConvGroupNative.cpp` groupWrwLaunch; the K4 gfx942 perf run 68752675 (ac08c6cb49a); parity investigation grouped
  row 1 (split and reduce model).
- Bound: memory latency (serial dependent partial loads in the reduce).
- Scope: every target; conv_group_wrw multi-split plans.
- Before: groups 1, `WRW_BLOCKS_PER_UNIT` 8.
- Change: `conv_split_reduce` `groups` takes 1/2/4/8/16; `groupWrwPlan` passes `groupWrwReduceGroups(splits)` (the
  original's rule, which also makes the association the original's); `WRW_BLOCKS_PER_UNIT` 4.
- After: pending a gfx942 matched A/B (base `bpu` 4 and 8 against the port, kernel trace).
- Decision: open until measured.
- Follow-ups: a class rule for 3-D split targets if the A/B shows one.
- KB used: `kb/language/descriptor.md` (knob domains).

### 2026-12-04  wrw channels-first staging in one batch on wave64  [open]
- Hypothesis: after the split-plan fix (68771469: reduce at parity, channels-last 4x7x4 1.026x) the channels-first
  tiles (0.68x / 0.80x / 0.77x at `bpu` 4) lose in the main kernel's staging: with more than 2 channels-first units a
  thread the port stages in device-loop rounds of 2 units after the barrier, where the original issues the tile's
  every load in one batch before it.
- Source: 68771469 kernel trace (stride-2 4x28x1 cf main 142.7 vs 92.7 us) and the shipped code objects
  (`code-objects.tgz`): base 48 `global_load_ushort` in one straight-line batch; port 16 a round in a device loop,
  per-unit index division each round, SALU 3027 vs 1269.
- Bound: memory latency (serial load round trips a tile).
- Scope: conv_group_wrw mma and wide forms on wave64 targets; the wide channels-first group-edge check on every target.
- Before: STAGE_UNITS 4 (2 channels-first) everywhere; the wide channels-first loads a clamped address and select
  per element.
- Change: wave64 matrix forms batch up to 48 VGPRs of units (6 16-bit channels-first, 12 otherwise); the wide
  channels-first check is per unit with one stepped address.
- After: gfx942 compile sweep over the 278 shipped vectors: no spills, no scratch, no occupancy loss (two wide
  channels-first configs rise from 2 to 4 waves); gfx1201 168 vectors unchanged but one fma VGPR count (72 -> 68).
  Timing pending the staged re-proof.
- Decision: open until measured.
- Follow-ups: the fma form's rounds (unchanged here, unmeasured); the three 16-bit channels-first tiles past 6 units.
- KB used: parity/JITKC-LESSONS.md L4 (loads under per-lane structure serialise).

### 2026-12-04  wrw chunk loop two chunks a step  [open]
- Hypothesis: after one-batch staging (68772623: stride-2 cf 0.918x, 3-D cf 0.898x, main kernel 98.6 vs 94.8 and
  58.3 vs 52.1 us) the rest is the chunk loop: one chunk (9 MFMAs) a device-loop step serialises each chunk's LDS
  reads behind the previous chunk's multiplies; the original unrolls its 2-chunk tiles (18 MFMAs straight).
- Source: 68772623 code objects (port 3-D cf chunk loop 264 instructions, 40 LDS reads, 19 waits a step; base tile
  loop 550 with 18 MFMAs, 82 reads, 32 waits); SALU excess is outside the tile loop (84 vs 102 inside).
- Change: on wave64, two chunks a step, guarded when the trip count is odd; still a device loop past one step.
  Wave32 keeps one chunk a step: two spilled 1-40 VGPRs on 24 of 88 gfx1201 matrix configs.
- After: gfx942 278 vectors: no VGPR spills or scratch, no occupancy change; SGPR lane spills up to 29 on 16-bit
  wide. Timing pending the staged re-proof.
- Decision: open until measured.

### 2026-12-05  Loop bounds: {unroll = 1} measured against the opaque trip counts  [done]
- Question: jitkc.for_ now takes `{unroll = n}`; can it replace the opaque trip counts (K4-4, L11.1)?
- A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151.
- Kept: `multiplyByGroup`'s tap loop on wave64 (`FR * FS` with `{unroll = 1}`): fwd and bwd, 33 vectors each, the
  6 that build the loop change: same VGPRs, SGPRs and occupancy, instructions -0.7% to -9.6% (fwd 1627 -> 1443 on the
  gfx942 default). On wave32 the known count cost 8 VGPRs (gfx1151 119 -> 127, occupancy 12 -> 10; gfx1201
  175 -> 183): the bound stays opaque there, and wave32 code objects are the base's.
- Rejected:
  - fwd round staging (`stagedStrided`, wave32): a gfx1151 channels-first fma tile went from 97 VGPRs to 42 with 40
    spilled (465 -> 32 VMEM instructions);
  - wrw chunk loop and wrw round staging: instructions -1% to -5% but VGPRs up on most vectors (+2 typical; gfx942
    16-bit channels-first wide 162 -> 224, occupancy 3 -> 2, its 21 spills gone; gfx1151 16-bit channels-first
    155 -> 256 with 69 spills and 280 B of scratch). In the gfx1151 case the chunk loop and the dy staging run one
    step, and with the count known they became straight code.
- Decision: the wrw chunk loop and both stagings keep their opaque bounds; L11.1's "unroll the 2-chunk tiles" stays
  open.

### 2026-12-09  wrw TF32 sibling (conv_group_wrw_tf32)  [open]
- Question: does grouped wrw get a TF32-class sibling like the fwd / bwd engines? The TF32 audit rated it optional,
  with a modest gain (bandwidth- and reduction-bound, wide groups gain most); the user approved building it.
- Design: the non-grouped `conv_wrw_tf32` pattern. `conv_tf32_split` writes x `[hi | hi' | lo]` and dy
  `[hi | lo | hi']` image-outermost, and the wrw kernel (knob `math` 1: bf16 x / dy, f32 dw) reads them as 3N images,
  so the image sum adds the three part products. The kernel's multiply, tile and split code is unchanged. The gate
  is the fwd/bwd siblings' (fp32, wide groups) plus 3N within 32 bits; the catalog is the fp32 engine's 12 wide tiles
  on gfx90a / 942 / 950 (gfx908 excluded as for the siblings). It runs bf16x3 everywhere and has no xf32 form on
  gfx942, as the fwd / bwd siblings.
- Compile (`jitkc compile`, every catalog vector at both strides, LLVM 24): gfx90a, gfx942 and gfx950 have no
  scratch and no VGPR spills. Up to 28 SGPR lane spills (stride 2 and channels-first; gfx950 up to 6) match the fp32
  engine's bf16 wide vectors (two gfx942 channels-first stride-2 vectors at 24 vs 16). gfx1201 and gfx1250 have no
  config (the wide form needs MFMA). VERIFIED(compile).
- `conv_group_wrw`'s codegen at descriptor defaults is unchanged (`golden.py check`, five golden targets: no change).
- Open: correctness on GPUs (next integration run); a gfx942 matched A/B against the fp32 engine on real-model
  wide-group layers. The fp32 engine's own wrw gap (0.78x, DESIGN.md) is not addressed here.

### 2026-12-10  wrw on gfx950: transpose fragment reads and a per-pair epilogue  [open]
- Question: why does the wrw engine run 0.797x of the original on gfx950 (acceptance pilot, usage-weighted; matched
  configs 0.54-0.78x, the 16-bit wide tile flagged for one occupancy step below the original)?
- Source: the pilot's matched code objects (the run's own, `matched/co/*`) of the 16-bit wide 8 x 8 tile and the
  channels-last 4 x 14 x 4 tile, disassembled side by side.
- Findings:
  - Fragment reads: the original reads each 4-position fragment with one `ds_read_b64_tr_b16` (K4WrwFrag on
    gfx950); the port read 4 `ds_read_u16` and packed them (`v_perm`): 88 LDS reads against 22 a loop step on the
    wide tile, and 129 VGPRs (occupancy 3) against the original's 128 (occupancy 4).
  - Epilogue: 8,531 instructions in the port's kernel against 2,779, the excess (SALU 5,029 against 1,385) almost all
    in the stores: each of the 72 elements a lane re-derived its tap from a runtime-reflected index (divisions by S,
    R, TAPS), formed its 64-bit address from five stride products, and branched on DIRECT. With 4 workgroups a unit
    a workgroup walks few tiles on the small grouped layers, so the epilogue is a large share of its time.
- Change: the transpose read on gfx950 for 16-bit atoms of 4 or 8 positions a lane (other targets unchanged); the
  epilogue stores a (k, c) pair's taps together from uniform per-tap offsets (compile-time tap plus one select
  under REFLECT), one DIRECT branch a pair.
- After (compile, LLVM of 10.3.0a20261121): gfx950 wide tile 126 VGPRs / 69 SGPRs (cf 128 / 84), 2,477
  instructions, 22 transpose reads a step; 4 x 14 x 4: 94 VGPRs, 20 transpose reads a step. Every target's
  descriptor default shrinks (gfx942 5,145 -> 2,353 instructions, gfx1151 10,717 -> 4,220); goldens re-recorded;
  budgets clean on the five golden targets and on seeded samples of the enumerated vectors (gfx950 60 of each
  kernel, gfx942 40: no failure; gfx1201 40: one failure, the f16 mma 2 x 7 vector at 5 VGPRs spilled, the same
  before this change and not a shipped config).
- Decision: open until measured (gfx950 matched against the original and tree-test correctness of every shipped
  gfx950 config: staged).
- KB used: `kb/gpu/gfx950.md` (transpose reads), std.lds `read_tr16`.

### 2026-12-10  Backward data: PyTorch's NaN / Inf at the dy edge  [open]
- Finding (gfx950 acceptance pilot 261afd1a3fa): `conv_group_bwd` had another non-finite pattern than PyTorch on the
  edge graphs (groups of 2 and 4, pad 1, specials: inf and NaN in dy, -inf in the filter). Only NaN counts differed
  (port 48 / 94 against PyTorch 18 / 36; +inf and -inf counts equal). Cause: the gather multiplies a tap past the dy
  edge as a staged zero, and the filter's -inf turns it NaN on the border rows and columns of the dx channel it
  reaches (a hand count on the cg4 graph, 2 x 29 border positions, gives 36 + 58 = 94, the halo form's count).
  PyTorch's dx sums in-range dy only (the kernel-tree reference `refBwd` already did).
- Change: every backward-data store site folds its outputs into a probe (probe + v x 0) and, when it is NaN, marks
  the NaN outputs and rewrites them after the stores with the exact sum over the live taps whose dy is inside
  (`exactDx`). The marked outputs' indices come from a select chain of constants, so no coordinates are hoisted out
  of the rolled pass (the first form, closures of coordinates, hoisted them: +26 VGPRs on halo pf, +23 on wide pf).
  The rows form folds the whole band into one probe and runs its pass after the band (inside the row loop the
  direct sum's registers add to the ring's: rows wide 124 -> 133 VGPRs there, 126 after).
- Compile, gfx950, one pilot config per form class and layout (base 56e6ef6183b -> this change, VGPRs):
  fma 43 -> 55 (occupancy capped at 8 waves on both), halo 51 -> 52, halo pf 44 -> 48, rows 76 -> 80, rows wide
  124 -> 126, rows wide s2 74 -> 78, wide 72 -> 72, wide pf 40 -> 46; channels-first halo 52 -> 52, halo pf 44 -> 46,
  wide 72 -> 72, wide pf 51 -> 52, fma 49 -> 49. No scratch, no VGPR spills; SGPR lane spills fma 4 -> 40
  (cf 13 -> 27), wide pf cf 0 -> 3. Allocated VGPR occupancy unchanged on every one. Static instructions +5-100 %
  (the cold pass). Golden (descriptor defaults): gfx942 / 950 +182 instructions, +14 SGPRs. VERIFIED(compile).
- Open: correctness on GPUs (kernel-tree twins: NaN in dy, filter infinities on every backward-data form) and the
  matched timing against the pilot's matched items (staged job).

### 2026-12-10  gfx90a: backward-data infinities against the flushed reference  [open]
- Finding (integration run 12, gfx90a 68836752): `jitkc_test_conv_group` failed 164 "bwd (infinities) f16" runs,
  halo and rows forms, 1-3 elements each, every one "got +-inf ref NaN"; gfx942, gfx950 and gfx1201 passed.
- Cause: the test, not the kernel. On gfx90a the test flushes the reference's 16-bit denormals (the 16-bit MFMA
  does), so an infinity times a denormal filter value is NaN in the reference. The kernel's MFMA gives the same NaN,
  and the backward-data fix-up (a NaN output is rewritten with the exact f32 sum) then replaces it with the exact
  convolution's value, which keeps the denormal: +-inf. A host recomputation of the references reproduces the run's
  mismatches exactly (Groups4: elements 3435, 23611, 24746; Groups8: 977; flushed NaN, exact -inf).
- Change: on gfx90a backward data (not three-bf16), the test takes the unflushed reference where the flushed one is
  NaN (flushing only adds NaNs, so other non-finite outputs agree). No kernel change.
- Open: the gfx90a kernel-tree rerun.

### 2026-12-11  Backward data at unit stride: no live-tap branch in the halo and wide forms  [open]
- Question: why does `conv_group_bwd` run 0.73-0.89x of the original on the small grouped 3-D layers on gfx950
  (acceptance re-run e467033c0cf; matched 3x3x3 halo t4x2x2 channels-first, 23.0 against 16.9 us)?
- Source: the run's own code objects (`matched/co`), disassembled side by side; `jitkc compile` of the same vector
  reproduces the shipped object instruction for instruction.
- Finding: same occupancy (port 42 VGPRs, original 56; LDS within 4 bytes). The grid is 256 workgroups, one a
  compute unit, so the kernel time is one workgroup's serial path. Every tap's multiplies sat behind a uniform
  branch on the plan's live-tap mask (`tapLive`), which matters only for strided phases: each tap loaded its filter
  fragment, waited `s_waitcnt vmcnt(0)`, then ran its 2 MFMAs (81 `vmcnt(0)`, 172 branches in the kernel). The
  original keeps 3-4 filter loads in flight across taps (3 `vmcnt(0)`).
- Change: at unit stride in every dimension the `halo` and `wide` forms take every tap as live at compile time (no
  branch); the non-finite fix-up's tap test drops the term likewise. `rows` (filter in registers) and `fma` keep the
  always-true check: without it rows f16 rose 82 -> 106 VGPRs (5 -> 4 waves on gfx942 / gfx950) and fma SGPR lane
  spills 0 -> 30-480. Strided phases are unchanged.
- After (compile, 63 stride-1 class representatives of the shipped bwd catalog, gfx942 / gfx950 / gfx1201): no VGPR
  spill, no scratch, SGPR spills unchanged; halo / wide VGPRs +1 to +24 on CDNA (max 68, the f32 3-D channels-first
  halo whose 29 KiB of LDS caps residency below the VGPR limit), gfx1201 halo 16-bit up to 176. The matched vector:
  `vmcnt(0)` 81 -> 31, branches 172 -> 63, filter loads overlapped as in the original. Goldens re-recorded for
  `conv_group_bwd` and `conv_group_bwd_tf32` (same kernel; e.g. gfx942 tf32 default 1609 -> 1294 instructions).
- Decision: open until the staged gfx950 matched run.

### 2026-12-12  Backward data: LIVE passed as a signed 32-bit bit pattern  [decided]
- Finding (integration run 15, fbcfadc5294, gfx1201): `TestGpuJitkcConvGroup.{Half,BFloat16}/NcdhwGroups8Stride2_BWD`
  (`halo_pf`) failed at launch: `param 'LIVE' = 4283773713 does not fit its type i32`. A 3-D phase-fused launch's
  live-tap mask fills 32 bits (4 row / column phases x 8 compact taps; the odd depth phase's is 0xFF553311), and the
  engine passed it as an unsigned value. jitkc's argument check now takes i32 params in the signed range only.
- Change: the engine passes the mask's bit pattern as a signed 32-bit value (`groupLiveTapsParam`); the kernel tree
  test builds its mask unsigned and passes the same pattern. The kernel only tests single bits (`(LIVE >> b) & 1`,
  b < 32), which read the same either way, so the code objects are unchanged (`golden.py check`, 5 targets, 0
  changed). A mask never exceeds 32 bits: filters up to 3 and strides up to 2 give at most 2 x 2 x 2 compact taps
  a phase and 4 phases a launch.
- Test: `ThreeDPhaseFusedLiveMaskBindsAsASigned32BitPattern` (host): the 3-D stride-2 phase-fused plan's LIVE values
  lie in the i32 range and equal the mask's bit pattern.

### 2026-12-13  Wide form on CDNA: halo pixels 8 bytes apart past the channels, not 16  [done: static; speed pending A/B]
- Cause (static LDS audit of 14f65095679, Finding A, reported for `_bwd_tf32`; the f16 / bf16 wide tiles are the
  same code and were unpriced there): halo pixels were CH + 16 bytes apart. The 16x16x16 fragment read is 8 bytes a
  lane (16 pixels a pass); at a 16 x odd byte pitch two pixels share each bank pair (2-way).
- Change: on MFMA (wave 64) with fragments of at most 8 bytes, PITCH = CH + 8 bytes; `stageHalo` takes the store
  alignment (8: `ds_write2_b64`). Other forms and WMMA unchanged.
- Model (whole kernel LDS cycles, the multiply is unrolled: before -> after, floor): bwd tf32 wide 912 -> 480 (456);
  fwd f16 wide 304 -> 160 (152); fwd f16 wide channels-first 640 -> 352 (320); gfx1201 unchanged. VGPRs unchanged.
- Speed: port-vs-port A/B staged (r3-lds).
