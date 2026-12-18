# conv_igemm_nchw_bwd notes

Design: [DESIGN.md](DESIGN.md).

## Scope and members

- Operation: convolution backward data (dgrad), packed NCHW / NCDHW dy and dx, packed K C T R S filter, one group,
  cross-correlation, f32 / f16 / bf16 with f32 accumulation.
- Member kernels: `src/engines/jitkc/conv/igemm_nchw/kernels/conv_igemm_nchw_bwd/conv_igemm_nchw_bwd.jitkc`, one descriptor with two kernels:
  the matrix-core kernel (`mma` 16 / 32: MFMA on CDNA, WMMA 16x16 on gfx11 / gfx12) and the FMA kernel (`mma` 0, every
  target). Port of the hip kernel provider's CONV_IGEMM_NCHW_BWD (K7).
- TF32 sibling: `conv_igemm_nchw_bwd_tf32.jitkcd.json` (same kernel file, `math bf16x3`), engine
  `jitkc:conv_igemm_nchw_bwd_tf32` (numerical note `tensor_core`), after `conv_tf32_split`
  (`src/engines/jitkc/conv/common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json`). Port of CONV_IGEMM_NCHW_BWD_TF32.
- Targets: CDNA gfx90a / gfx942 / gfx950 (MFMA and FMA), gfx11 / gfx12 (WMMA and FMA), every other target (FMA).
  gfx1250 native WMMA (`mma` 16, compiled only, 2026-12-08). gfx908 matrix configs wait for std.mfma gfx908.
- KB pages relied on: `kb/language/reference.md`, `kb/language/pitfalls.md`, `kb/gpu/matrix-instructions.md`,
  `std/mma.lua`, `std/mfma.lua`, `std/wmma.lua`, `std/buffer.lua`.

## Findings

- Compile memory and size are modest across the catalog's code paths: worker peak 92-260 MB, BIR 2.4k-62k lines;
  the largest is the f32 FMA kernel at stride 8 (32 copies of the main loop: pad mod stride x full filter x fast /
  edge loads, as the original). Scope: gfx942, gfx1100, gfx1201. VERIFIED(compile, 2026-12-03, 9 vectors).
- Every wave-uniform `jitkc.if_` around the MMA taps (the original's `continue`) compiles without spills on CDNA at
  the tiles tried. Scope: gfx942. VERIFIED(compile).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| col2im fused by stride phase | each dx element written once; dy and the filter read once per k-step tile | strided backward data, channels-first | `tile`, `stride`, `taps` knobs | shipped | hip kernel provider IGEMM_NCHW.md |
| flat dy plane | one GEMM per filter class over every image's dy positions; only the phases a tap reaches | no padding, filter <= stride, dx = stride x dy | `flat` knob | shipped | same |
| branch-free buffer loads | out-of-range offsets with bit 31 set read zero | blocks inside the tensors | `fast_loads` path | shipped | same |

## Decision journal

### 2026-12-02  Port plan  [closed]
- Hypothesis: the original's two kernels port onto std.mma atoms and plain jkl loops without dynamic indexing.
- Source: hip kernel provider ConvIgemmNchwCore.h (k7DgradMma, k7DgradFma), gen_igemm_nchw.py.
- Bound: n/a (port).
- Scope: all targets, f32 / f16 / bf16.
- Before: HIP original.
- Change: this kernel; the tile as one integer code knob (the enumerated knob product stays at 698,544).
- After: 9 representative vectors compile on gfx942, gfx1100, gfx1201.
- Decision: keep.
- Follow-ups: register-extreme sweep per arch; device correctness on the GPU cluster.
- KB used: reference.md, pitfalls.md (29, 33), std headers.

### 2026-12-04: whole load clauses (device target)

- Bound: memory side (matched configs: same instructions, more L1-to-L2 requests, all L2 hits).
- Scope: gfx9 CDNA (every jitkc kernel the provider compiles there).
- Before: gfx942 matched 0.931x; the gfx9 resource word (6d61805ad17) changed nothing (0.935x -> 0.931x).
- Change: the provider compiles for the device's `sramecc` / `xnack` settings instead of the bare processor; LLVM no
  longer breaks load clauses for xnack replay (gfx942: 153 -> 0 breaks in a 16-bit stride-1 3-tap kernel, 11 -> 0 in
  an fp32 stride-2 kernel; the original has none). `target.name` stays the processor.
- After: pending (gfx942 matched A/B with profile counters).
- Decision: keep if the A/B holds; the provider part goes to W0-core.
- Follow-ups: if L2 requests stay high, compare the load issue order across waves.
- After (68764324, gfx942): matched 0.971x (from 0.931x); L1-to-L2 read requests at parity (0.98-1.00x of the
  original, from 1.10-1.33x); fp32 3x3x3 stride-2 3-D layers 0.99-1.00x (from 0.87x); engine level 0.998x. Decision:
  keep. Remaining: fp32 3x3 stride-1 64x32 tile on small 2-D layers 0.85-0.90x with +6-13% VALU (non-finite fix-up
  suspected, unmeasured).

### 2026-12-04: non-finite fix-up out of the k loop

- Bound: issue (edge-block element-load k loop: SGPR-spill reloads and VALU).
- Scope: every target; matrix-core kernels and the wave64 FMA kernel park, the wave32 FMA kernel does not.
- Before (the fix-up as first written): gfx942 fp32 mfma16 64x32 s1t3 edge loop 36 reloads / 104 VALU per iteration
  (24 / 92 without a fix-up), 55 SGPR spills (40); fp16 128x64: 90 / 289 (68 / 267), 56 (40); default FMA vector
  51 spills (8), gfx11 63 -> 97 VGPRs, 16 -> 9 (gfx11-generic) / 12 (gfx1151) waves.
- Change: edge test, pair stepping and gather shape values parked one per lane in a VGPR before the loop and read
  back after it in uniform control flow; matrix-core store loop emitted with and without the fix-up; FMA accumulator
  test as one running fma before the stores. Tried and dropped: re-deriving the values from the block id and the
  shape parameters after the loop (keeps more parameters live: 72 spills); a small LDS array (exact spill parity,
  but +80 B of LDS lowers occupancy on some catalog vectors, e.g. fp32 mfma16 128x16 taps 7 from 3 to 2 waves).
- After: gfx942 fp32 64x32 26 / 96, 42 spills; fp16 128x64 70 / 270, 40; default FMA 8 spills, edge loops 2 reloads
  (4 without a fix-up); gfx90a 30 / 100 and 80 / 280; gfx1100 / gfx1201 fp16 WMMA 42 / 429 and 43 / 430 (41 / 425,
  40 / 424 without); gfx11 default 63 VGPRs, 16 waves. Sampled catalog budgets (30 vectors x 4 targets): spills
  within +-3 of the code without a fix-up except two vectors.
- Decision: keep; gfx942 matched A/B pending.

### 2026-12-05  fp32 64x32 edge blocks: static ISA against the original; SGPR spills over the catalog  [open]
- Evidence: matched 0.85-0.92 on 7 x 7 fp32 layers (all blocks edge blocks) with executed VALU 1.11x, SALU 0.78x,
  LDS waits 1.17-1.31x (parity-m).
- ISA (COMPILED, gfx942:sramecc+:xnack-, `64x32x16.w2x2x1.v4.s1t3.h12` and plain; original by hipcc with HIPRTC's
  flags): the port's edge k loop is smaller than the original's in every class (446 against 536 instructions;
  VALU 75 against 82, v_readlane / v_writelane 26 against 44, SALU 238 against 294, LDS and MFMA equal). The A and
  B load forms (vector load or element loads per run, offset selects, the strided filter run), the per-shift
  `used` / tap branches and the read-wait-MFMA order of each shift are the original's; the original branches on
  exec masks where the port branches on scalar conditions. Outside the loop the port adds the parked fix-up
  values (17 v_writelane before the loop, 17 v_readlane and the non-finite test in edge blocks), about 1-2% of a
  7 x 7 block's VALU. Resources: VGPR 66 against 78, SGPR spills 42 against 50. Nothing static accounts for
  +11% executed VALU, so the excess is in which paths run per iteration.
- Next: per-instruction trace (profile_ab `--mode inst`: ATT on one CU plus PC sampling) of the `.h12` pair, both
  sides, then `inst_diff.py`; staged in perf/stage/parity-resid-inst.
- SGPR spills over the catalog (COMPILED, 80-82 sampled vectors a target, head 4eb91236e7b): over the test.json
  budget of 64 on gfx942 37 of 82 (max 596), gfx950 37 of 80 (596), gfx90a 40 of 80 (650), gfx1201 6 of 80 (135);
  every class (FMA and matrix core, all dtypes). The same vectors spill as much without the non-finite fix-up
  (6d61805ad17's kernel: 595 / 374 / 350 against 596 / 375 / 348) and the original spills 299 on one of them
  (`128x64x16.w4x1x1.v4.s1t11.h52`, port 348). No VGPR spills or scratch. `jitkc_conv_budgets` checks the
  descriptor defaults only (8), so the catalog is not gated.

### 2026-12-05  fp32 64x32: the A-address adds behind the VALU excess  [open]
- Evidence (per-instruction trace 68781233, gfx942, `.h12` on the 7x7 layer): per traced wave the port issued 976
  v_add_u32 against 507 (VALU 3670 against 3181, the whole excess) and spent 1.19x the cycles. Nine adds an
  iteration, the k rows' LDS addresses past the ds_read2 offset field (`v_add v46, 0x400 / 0x800 / 0xc00`),
  stalled 75-95k cycles a wave each: rematerialized in the k loop into the register the previous shift's MFMA
  still read as its A operand. Barrier waits followed (+15k cycles a wave).
- Change: stride 1, at most 3 taps, fp32 matrix core: one address register per (k row, shift) before the k loop
  behind `jitkc.opaque` (the original's form). VGPR 66 -> 75 (original 78); no adds in the loop.
- Not taken: the same for wider tap sets (5-11 taps: up to +31 VGPRs, occupancy down on sampled gfx942 vectors).
- Next: re-proof staged (perf/stage/parity-resid2).

### 2026-12-05  FMA k loop: {unroll = 1} measured, not applied  [open]
- Change tried: the FMA k loop (two k-steps an iteration in jkl, the original's `#pragma unroll 2`) with
  `{unroll = 1}`, so LLVM does not unroll it further.
- After: A/B of shipped catalog vectors, base jitkc_convs 4eb91236e7b against the change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object; `conv_igemm_nchw_bwd` `mma = 0`, 15 vectors over 5 targets, 3 changed (CDNA): instructions -17%,
  VGPRs +3, SGPRs -1, occupancy unchanged.
- Decision: not applied (VGPRs higher); a speed A/B would decide. The same change on conv_igemm's FMA loop was a
  clear register win and is in.

### 2026-12-08  gfx1250 native WMMA (`mma` 16)  [open]
- Source: hip kernel provider commit 4f0809f0ab9 (`conv_igemm_nchw_bwd_gfx1250_{bf16,f16,f32}` KDPs, 686 configs;
  the 28 three-bf16 `f32x3` configs wait for a K7 TF32 sibling).
- Change: admission of `mma` 16 on gfx1250 (every dtype); `ka` 32 / 4; fp32 tiles row-major on gfx1250 (`KMAJOR` and
  the `lds` let; the original's `KMAJOR = Atom::KPL == 1`); the wave32 register bound scaled to gfx1250's per-wave
  budget (`448 / ceil_div(threads, 128)`, DESIGN.md "gfx1250"); the gfx12 matrix-core exclude list does not apply to
  gfx1250.
- After: all 686 original vectors pass `jitkc check` on gfx1250 (432 with the gfx12 bound); `jitkc hipdnn --arch
  gfx1250` ships 2473 UKDs (1115 before, VALU only); gfx1201 unchanged. 12 newly admitted configs compile with no VGPR
  spills or scratch and 12-327 SGPR lane spills; four configs both targets admit spill 0-70 SGPRs on gfx1250 and 0-81
  on gfx1201 (the kernel's trait).
- Decision: pending the emulator / hardware runs and the E3 comparison of SGPR spills with the original's objects.

### 2026-12-08  E3: gfx1250 SGPR spills against the original's  [open]
- Method (COMPILED): 12 of the original's gfx1250 tiles (`conv_igemm_nchw_bwd_gfx1250_{bf16,f16,f32}`: the largest,
  the bk 64 tile, the port's worst spillers) against the port (`mma` 16) at 76ec38686a9.
- The original spills SGPRs on the same tiles: both at 107 SGPRs, no VGPR spills, no scratch, VGPRs within 32. SGPR
  spills port against original: 128x128 t5 327 / 326 against 239; 64x64 t9 182 against 200; fp32 128x64 t9 190
  against 221; fp16 64x64 t5 150 against 123; 256x16 33 against 35; 64x32 10 / 7 against 0 / 2.
- Both carry the same interior and edge k-loops with equal WMMA, LDS and VMEM counts. The port's interior k-loop has no
  lane spills (the original's 0-30 `v_readlane`) and 25-50% less SALU; its spills sit outside it (parked non-finite
  fix-up values among them).
- Tool: the lane's E3 scripts (originals by amdclang++ with their pack's defines, the port by `jitkc compile`,
  objects compared with llvm-objdump and the code-object notes; hot loops by dominator analysis).

### 2026-12-08  Three-bf16 TF32 sibling (all targets with bf16 atoms; gfx1250 first)  [open]
- Source: hip kernel provider 4f0809f0ab9 / 59049d015af: `conv_igemm_nchw_bwd_f32x3.kdp.json` (84: mfma16_bf16,
  wmma11_bf16, wmma12_bf16, 28 each) and `conv_igemm_nchw_bwd_gfx1250_f32x3.kdp.json` (28: wmma125_bf16);
  ConvIgemmNchwProblem.cpp (threeBf16ProblemOf, threeBf16Pays, nchwLaunchFor), ConvTf32Split.hpp.
- Change: the kernel separates the operand type from dx's (`DTY` bf16 / `OTY` f32 under `math bf16x3`; output tile
  through an f32 view of the LDS array); a sibling descriptor listing the original's 28 configs per atom family
  exactly; host plan = conv_tf32_split (dy pattern 24, filter 36, K-major blocks) then the kernel with K = 3K and
  the splits' packed strides; gate = the original's threeBf16Pays.
- After (COMPILED, 2026-12-08, scratch tf32-agent): `jitkc enumerate`: gfx1250 28, gfx90a / gfx942 / gfx950 28,
  gfx1100 / gfx1151 / gfx1153 / gfx1200 / gfx1201 23, gfx908 / gfx1030 0. All compile (gfx1250 28 of 28, gfx942 28,
  gfx1201 23, three each on gfx90a, gfx950, gfx1100, gfx1151, gfx1153, gfx1200): VGPR spills 0, scratch 0, VGPRs
  67-270, SGPR lane spills 10-194 (gfx1250 max 194 at stride 1 with 11 taps). The exact descriptor's code objects
  are byte-identical to the previous kernel (5 vectors on gfx942, gfx1201, gfx1250).
- The 5 wave32 configs the exact engine's register bound removes on gfx11 / gfx12, compiled without it for gfx1201:
  230-256 VGPRs, 41-77 VGPRs spilled and 168-312 bytes of scratch on four of them; the bound stays.
- Decision: keep; device runs (kernel-tree test `test_conv_igemm_nchw_bwd_tf32`, the engine on gfx1250) and the
  gfx1250 timing against the exact engine (exact-fp32 atom there) pending. The gate on MFMA targets declines every
  graph (the original's measurement); revisit only with a measurement.
- 2026-12-08 (gfx1250 lane): the TF32 sibling has no golden yet. Recording it (`golden.py update`) was denied by the
  permission classifier and is with the user; until then the tree check reports it missing.

### 2026-12-08  Filter-stride params under the bound names  [closed]
- Finding: both descriptors named the filter's depth, row and width strides `w_st`, `w_sr`, `w_ss`; the provider binds
  `w_sd`, `w_sh`, `w_sw` (forEachConvArg). jitkc skips an applicability entry naming a param the args leave out, so
  the filter-layout entry never ran for the exact engine (only the graph gate's channels-first check held). The TF32
  plan set the old names itself, so its entry ran, on the split's strides (packed by construction).
- Change: the params renamed to `w_sd`, `w_sh`, `w_sw` in both descriptors, the TF32 plan and the kernel-tree tests.
  The params are host-only (no kernel argument).
- Test: TestJitkcConvIgemmNchwKernel.DescriptorsRefuseEachFilterStrideOffPacked, through checkPlanLaunches with each
  filter stride mutated alone (the graph gate never sees the mutation). VERIFIED(host, jitkcKernelCheckArgs on both
  descriptors with the test's values, 2026-12-08): before, the exact descriptor accepts every mutation (the whole
  entry skipped, `w_sc` and `w_sk` too) and the TF32 one accepts `w_sw` / `w_sh` / `w_sd`; after, both refuse all five
  and accept the packed problem.
- Scan: every other conv descriptor's host-only and expression params are bound by name by forEachConvArg or their
  family's launch ints; no other mismatch.
