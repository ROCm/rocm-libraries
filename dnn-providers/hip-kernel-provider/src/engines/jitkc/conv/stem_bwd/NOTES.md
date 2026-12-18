# conv_stem_bwd (main, transform) notes

Design (current state, structure, status, next steps): [DESIGN.md](DESIGN.md). This file is the dated journal.

## Scope and members

- Operation: backward data for at most 4 input channels (stems) by stride-phase super-pixels; f32 / f16 / bf16, dy
  packed channels-first or channels-last, dx and the filter packed either way, unit H/W dilation, groups 1, 1-D to
  3-D (unit depth stride, up to 8 depth taps), both conv modes.
- Member kernels: `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd` (main) and `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd_transform` (the filter
  transform, first launch).
- Origin: the hip kernel provider's CONV_STEM_BWD (rocm-libraries,
  `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/conv/stem_bwd/kernels/ConvStemBwdCore.h`,
  branch hipdnn-conv-naive-gemm at 59049d015af).
- Targets: gfx90a, gfx942, gfx950 (MFMA 16x16; gfx950 also 16x16x32), gfx11 and gfx12 (WMMA, 16-bit), f32 FMA on
  every target, 16-bit FMA where no matrix atom takes the type (gfx906, gfx103x). gfx908 MFMA waits for std.mfma's
  gfx908 atoms. gfx1250 native WMMA (`wmma125`): 2026-12-08, compiled only.
- KB pages relied on: `kb/language/jkl.md`, `kb/language/descriptor.md`, `kb/language/pitfalls.md`.

## Findings

- The catalog is the original generator's universe (policy A): per target it reproduces the universe counts of the
  original (gfx950 2426, gfx942 / gfx90a 1834, gfx906 1158, gfx11 / gfx12 1244), with gfx11 and gfx12 WMMA sharing
  one knob vector (`atom` = wmma). VERIFIED(jitkc enumerate).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Stride phases on the GEMM N axis | N = channels x phases fills the MMA columns; every dx element one accumulator, written once | C <= 4 | `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd` | shipped (port) | HIP original (above) |
| Space-to-depth view at stride 1 | 2 x 2 super-pixels on a virtual stride 2; the sub-pixels join the reduction | stride 1, matrix atoms | `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd` (`geom` sd2u*) | shipped (port) | HIP original |
| Register-prefetched chunks | the next chunk's dy and B loads travel in registers during this chunk's multiplies | always | `src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd` | shipped (port) | HIP original |

## Decision journal

### 2026-12-02  Port plan  [open]
- Hypothesis: the HIP kernel ports one-to-one; the window, strides, depth taps and space-to-depth become one
  `geom` enum knob (16 values) so the knob space stays enumerable (415k vectors instead of 2.8M).
- Source: HIP original; CATALOG-SIZES.md (stem_bwd universe 6699).
- Bound: LDS and VALU address arithmetic (the original's notes).
- Scope: every target above.
- Before: HIP compile census: gfx942 median 123 VGPR, 35 configs spilling (fp32 FMA).
- Change: this port.
- After: compile-only so far.
- Decision: open (tree test and matched A/B on the GPU cluster).
- Follow-ups: the SD_KC_TILES prune inside the universe (user decision); fp32 FMA spills.
- KB used: `kb/language/jkl.md`.

### 2026-12-03  Resources against the HIP original, matched config  [open]
- Hypothesis: the port's resources match the original's at the descriptor default (f32 FMA, s2u4, channels-last
  vectors, nb 16, kc 8, th 16, fm 2).
- Source: HIP original compiled from the conv branch with the laptop SDK (clang++ -x hip, -O3), same defines.
- Bound: VGPRs (the FMA tile's accumulators and the register-prefetched chunk).
- Scope: gfx942, gfx950; f32.
- Before (HIP): gfx942 230 VGPR, 78 SGPR; gfx950 110 VGPR.
- Change: none.
- After (jitkc): gfx942 232 VGPR, 63 SGPR; gfx950 112 VGPR; no scratch on either. Parity; the gfx942 / gfx950
  difference is the compiler's on both sides.
- Decision: keep (parity).
- Follow-ups: channels-first scalar configs with large chunks (kc 64) reach 191 VGPR with SGPR spills on gfx942 and
  spill VGPRs on gfx1151 at the class maxima; compare against the original in the perf phase.
- KB used: `kb/skills/jitkc-port-kernel/SKILL.md`.

### 2026-12-03  FMA window loops: uniform trip counts, one add per offset  [done]
- Hypothesis: the f32 FMA path trails the original by a few percent on 3x3 / 3x3x3 stride-1 configs because of loop
  control, not the FMA body.
- Source: inner-loop listings of the port and of the original (same defines) for f32 FMA s1u3t3, channels-last
  vectors, nb 3, kc 16, th 16, fm 2, on gfx942.
- Bound: issue slots around the 96 `v_fmac` / 20 `ds_read_b128` body, which both sides share.
- Scope: f32 FMA (all geometries); the matrix-atom paths unroll at compile time and are unchanged.
- Before: the opaque trip counts were VGPR values, so LLVM treated both window loops as divergent (exec-mask loop
  control: `v_cmp`, `s_and_saveexec`, `s_andn2 exec` per iteration), and the window row address took a
  `v_mul_lo_u32` per iteration. Inner loop 135 lines against the original's 129; 162 VGPR against 158.
- Change: the trip counts are SGPR opaques (`jitkc.opaque(v, "s")`), and the window address is the thread's corner
  less a uniform `(u WC + v) KCP` per offset.
- After: scc loop branches and one `v_add` per offset, as in the original; gfx942 156 VGPR, no scratch. Sample of
  f32 FMA configs (s2u4, s1u3, s1u7, s1u3t3; gfx942 and gfx1151): 2-6 fewer VGPRs each, no scratch; gfx1151 now
  pairs part of the body into `v_dual_fmac`.
- Decision: keep; device check in the tree test and the next perf run.
- KB used: `kb/language/reference.md` (`jitkc.opaque`).

### 2026-12-04  Non-finite values as PyTorch  [done]
- Hypothesis: the GEMM's extra products (dy's zero padding times real taps, the transform's zero taps times
  real dy) put NaN where PyTorch's backward data (only existing dy times real taps) has an inf or a finite
  value; the HIP original does the same.
- Source: the acceptance run's special inputs (dy[0] = inf, dy[size/3] = NaN, w[2 size/3] = -inf) on the
  3x3 stride-1 edge graph, simulated in f64 (numpy) under three rules: PyTorch (29 NaN, 283 +inf, 290 -inf),
  dy zero-padded (99, 283, 290: the port's and the original's direct configs, exactly), and the
  space-to-depth view's extra zero taps besides (the original's sd2 configs differ again).
- Bound: correctness (class of each dx element), not speed.
- Scope: every config (FMA and matrix atoms, every geometry).
- Change: the main kernel tests its f32 accumulators (exponent all ones) after the chunk loop; a ballot and
  an LDS word (in As, free by then; two barriers) tell the block. A finite block stores as before; a block
  with any inf / NaN accumulator computes each of its outputs exactly on the VALU from dy and the filter
  (new params w, flip, T and the filter strides): one f32 fma per real product, in (t, r, s, k) order. The
  extra products can only make an output non-finite, so a block whose accumulators are all finite already
  holds PyTorch's values.
- After (gfx942, 11 configs of the acceptance run's matched set): inner loops unchanged, VGPRs equal (FMA
  s1u3t3 +2), SGPRs +10 to +14, occupancy unchanged on every one; gfx908 / gfx950 / gfx1151 / gfx1201
  samples the same. Tree test: a non-finite twin of every case (inf, -inf, NaN in dy and the filter), each
  dx element's class against the f64 reference, finite ones within the budget.
- Decision: keep (PyTorch semantics, no knob); speed checked in the next acceptance run against 68750211.
- KB used: `kb/language/reference.md` (ballot, pointer bitcast).

### 2026-12-04  No zeroing moves in the chunk loop  [done]
- Hypothesis: the space-to-depth f16 channels-first config (sd2u2, vec 8, nb 16, kc 16, th 4, fm 2) trails the
  original by 4% matched (acceptance 68750211) because of loop overhead, not the MFMA body.
- Source: chunk-loop listings of the port and the original (same defines), gfx942.
- Bound: issue slots around the 8 MFMAs a chunk.
- Before: the last chunk's "no next chunk" branch returned zero vectors, so every iteration zeroed the
  prefetch registers (12 `v_mov_b32 0` a chunk on this config).
- Change: those placeholders are poison (never stored): `jitkc.shuffle` with lanes -1.
- After: the 12 moves leave the loop; VGPRs unchanged on the 11 sampled acceptance configs and the gfx1151
  samples. The rest of the gap (the original waits for its first LDS read only, the port for all three) is
  the compiler's scheduling.
- Decision: keep; measure in the next acceptance run.

### 2026-12-04  Chunk 0's loads all in flight before its LDS stores  [done]
- Hypothesis: the patchify config (bf16 mfma s4u1, channels-last vec 8, nb 48, kc 32, th 4, fm 2) trails the
  original by ~8% matched because of its prologue: its blocks run 4 chunks, so one exposed load latency counts.
- Source: rocprofv3 kernel trace and counters, gfx942 (stemprof 68761589): main kernel 77.4 us against
  69.8 us (transforms equal, 4.29 / 4.25 us); same MFMA, VMEM, LDS-bank and TCC counts; the port with 29% fewer
  VALU but SQ_WAIT_ANY +31%, SQ_WAVE_CYCLES +10%. Listings: the original issues chunk 0's three buffer loads,
  then waits vmcnt(2/1/0) before each LDS store; the port's scheduler sank the filter load below the two dy
  stores (load, load, wait, store, store, load, wait, store), exposing its latency in every block.
- Change: `sched.fence(0)` between chunk 0's issue and its stores.
- After: the prologue is the original's (three loads, vmcnt(2), (1), (0) before each store); VGPRs unchanged on
  the 12 sampled gfx942 configs. Speed: next acceptance run.

### 2026-12-05  FMA window loops: {unroll = 1} measured, rejected  [done]
- Change tried: the U x V window loops with constant counts and `{unroll = 1}` instead of the opaque SGPR counts.
- A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151. 15 vectors, 5 changed: gfx1151 / gfx1201 `s1u1` fma tiles (U = V = 1: the loops become straight code)
  spilled 121 VGPRs to 488 B of scratch where the opaque form spills none; gfx90a / gfx942 / gfx950: VGPRs +0 to +2,
  spills -1 to -15 on tiles that already spill, instructions -57 to +5.
- Decision: the opaque counts stay (DESIGN.md next step 2 closed by measurement).

### 2026-12-08  gfx1250 native WMMA (`wmma125`)  [open]
- Hypothesis: the stem kernel runs gfx1250's atoms through the std.mma contract with only the atom choice changed.
- Source: hip kernel provider commit 4f0809f0ab9 (`wmma125_*` in `gen_conv_stem_bwd.py`, 1383 kept configs; 320 KiB
  LDS limit on gfx1250, clamped to the reported per-block size).
- Before: on gfx1250 only the fp32 FMA loop shipped (418 UKDs): no fp16 / bf16 stem bwd there (the 16-bit FMA loop
  is for targets without matrix atoms).
- Change: atom `wmma125` (value, `ka` 32 / 4, `ldslim` 327680, admission on gfx1250, every dtype); the kernel's atom
  choice.
- After: `jitkc hipdnn --arch gfx1250` ships 1241 UKDs (823 `wmma125`: f32 407, f16 208, bf16 208); gfx1201 unchanged.
  An 8-config sample compiles; three of them spill 26-35 SGPRs to VGPR lanes, and the same knob vectors spill
  25-64 SGPRs on gfx1201 (one to memory), so this is the engine's, not gfx1250's (budgets check default knobs only).
- Open: the device per-block LDS clamp (as smallc); the SGPR spills of the 3-tap geometries on every WMMA target.
