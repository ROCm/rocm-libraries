# conv_smallc (fwd, bwd, format) notes

Design (current state, structure, status, next steps): [DESIGN.md](DESIGN.md). This file is the dated journal.

## Scope and members

- Operation: forward convolution with few input channels (stems, C <= cmax), and unit-stride backward data into few
  dy channels run as the forward convolution over dy; f32 / f16 / bf16, any activation strides, groups 1,
  dilation 1, both conv modes, 2-D and 3-D.
- Member kernels: `src/engines/jitkc/conv/smallc/kernels/conv_smallc_fwd` and `src/engines/jitkc/conv/smallc/kernels/conv_smallc_bwd` (thin kernel files over the
  shared module `src/engines/jitkc/conv/smallc/kernels/smallc/core.lua`), `src/engines/jitkc/conv/smallc/kernels/conv_smallc_format` (the weight pre-pass, first
  launch of both engines).
- Origin: the hip kernel provider's CONV_SMALLC_FWD / CONV_SMALLC_BWD (rocm-libraries,
  `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/conv/smallc/kernels/ConvSmallcCore.h`,
  branch hipdnn-conv-naive-gemm at 59049d015af).
- Targets: gfx90a, gfx942, gfx950 (MFMA; gfx950 also 16x16x32), gfx11 and gfx12 (WMMA, 16-bit), every target for
  the f32 FMA kernel; gfx1250 native WMMA (`wmma125`, 2026-12-08, compiled only). gfx908 MFMA waits for std.mfma's
  gfx908 atoms.
- KB pages relied on: `kb/language/jkl.md`, `kb/language/descriptor.md`, `kb/language/pitfalls.md`,
  `kb/gpu/matrix-instructions.md`.

## Findings

- The port compiles every catalog class of the original with no scratch and no VGPR spills on gfx942, gfx950,
  gfx1151 and gfx1201 (compile only; resources in the lane's records). UNVERIFIED on hardware until the tree test
  runs.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Whole reduction from an LDS window | the input window and the BN x KP weight rows staged once per block; the (c, t, r, s) reduction as NS unrolled 16x16 MMA steps, no channel loop | C <= cmax, compile-time filter geometry | `src/engines/jitkc/conv/smallc/kernels/smallc/core.lua` | shipped (port) | HIP original (above) |
| Per-lane window offsets by K group | a lane's k run starts at its group's k0; the window offset of each step is one of G constants, chosen by select (no division) | every MMA atom | `src/engines/jitkc/conv/smallc/kernels/smallc/core.lua` (`per_group`) | shipped | model reasoning: G <= 4 groups, constants known at compile time |
| Register epilogue (ep 1) | the MMA computes D[channel][pixel], so a lane holds adjacent channels: 16-byte stores for channels-fastest output | output channels-fastest and aligned | `src/engines/jitkc/conv/smallc/kernels/smallc/core.lua` | shipped (port) | HIP original |

## Decision journal

### 2026-12-02  Port plan  [open]
- Hypothesis: the HIP kernel ports one-to-one onto std.mfma / std.wmma atoms with the same lane maps (16x16 tiles,
  c_row = the original's dRow), with fewer knobs: one `atom` knob for the original's 13 atom names (dtype and target
  pick the instruction), square filters (s = r, sw = sh).
- Source: HIP original (above); BUDGETS.md 2.9 (policy B rule).
- Bound: LDS (the original's own analysis: LDS-bound on gfx90a / gfx908).
- Scope: every target above, f32 / f16 / bf16.
- Before: HIP compile census: gfx942 median 60 VGPR, 95% at >= 4 waves.
- Change: this port.
- After: compile-only so far.
- Decision: open (tree test and matched A/B on the GPU cluster).
- Follow-ups: ablate the cmax bake (cmax 3 vs 4 on C = 3, matched tiles); wmma gfx1151 VGPR above the original's
  median (140 vs 96 at fm 2 fn 4 wm 4) to compare in the matched A/B.
- KB used: `kb/language/jkl.md`, `kb/language/pitfalls.md`.

### 2026-12-03  Resources against the HIP original, matched config  [open]
- Hypothesis: the port's ISA matches the original's at one config (7x7 s2, cmax 3, f16, fm 2 fn 4 wm 4 wq 1 wn 1,
  ep 0).
- Source: HIP original compiled from the conv branch with the laptop SDK (clang++ -x hip, -O3), same defines.
- Bound: LDS (36.5 KiB per block: one block of 4 waves per CU at this tile).
- Scope: gfx942, gfx1151; f16.
- Before (HIP): gfx942 64 VGPR, 1,712 instructions (1,029 VALU), 88 MFMA; gfx1151 112 VGPR.
- Change: none (measurement of the port as written).
- After (jitkc): gfx942 90 VGPR, 1,372 instructions (667 VALU), 88 MFMA; gfx1151 140 VGPR. Same MFMA count, fewer
  VALU (per-lane window offsets by select instead of division), more VGPRs. At this tile LDS sets the occupancy,
  so the extra VGPRs do not cost a wave here.
- Decision: open; the matched A/B on hardware decides whether the VGPR difference matters on the tiles where
  VGPRs set occupancy.
- KB used: `kb/skills/jitkc-port-kernel/SKILL.md` (ISA parity step).

### 2026-12-04  Non-finite values as PyTorch (both directions)  [done]
- Hypothesis: smallc's extra products (the window's zeros times real taps, the format's zero taps past S times
  real inputs) put NaN where PyTorch has an inf or a finite value.
- Source: the acceptance run 68750211's special inputs (read tensor [0] = inf, [size/3] = NaN, filter
  [2 size/3] = -inf), f64 simulation (`stem/scratch/naninf/pyref.py`, which reproduces every measured count).
  Forward edge graphs: port = base = PyTorch. Backward data: port and base multiply dy's zero padding
  (3-D 214 NaN against PyTorch's 100; 3x3 k3 182 against 64; k4 n1 91 against 74), and on k4 n1 the matrix
  configs (115) differ from the FMA ones (91): the zero taps past S.
- Bound: correctness (class of each written element).
- Change (smallc.core, both kernels): the f32 accumulators' exponent test after the reduction, a ballot and an
  LDS word in the weights' row padding (cleared before the staging barrier; one more barrier). A block with
  any inf / NaN accumulator computes every output exactly from the staged window and weights: forward every
  real tap times the zero-padded window, backward data (`dir = "bwd"`) only the taps over existing dy; the
  epilogue hook applies as before.
- After (gfx942, the 16 configs of 68750211's matched set): occupancy unchanged on all; VGPRs -6 to +3,
  SGPRs +0 to +5; no scratch. Tree test: a non-finite twin of every case, checked by class.
- Decision: keep; speed in the next acceptance run against 68750211.

### 2026-12-04  Non-finite check without a barrier  [done]
- Hypothesis: the block-wide check's barrier between the reduction and the epilogue is what the acceptance
  A/B measured (68755885 against 68750211, matched configs, port time over the base's run-to-run change:
  smallc_fwd 1.027, smallc_bwd 1.022 geomean; stem_bwd, whose blocks run far longer, 0.997).
- Change: the decision moves down to who owns the outputs. MMA: a wave ballots its own accumulators and
  recomputes only its outputs (rows wm FM.., columns wq 16.., channels wn 16 FN..). FMA: a thread recomputes
  its own FM x FN outputs on its own test. No LDS word, no barrier.
- After (gfx942, the 16 matched configs): barriers back to the original's one; occupancy unchanged; VGPRs
  within +3 of the block form. Speed: the next acceptance A/B.

### 2026-12-04  FMA window rows in 8-byte pairs  [done]
- Hypothesis: the f32 FMA 3-D one-channel config (kd 3, r 3, cmax 1, fm 4, fn 4, w 4x2x2) runs 0.944x the
  original matched (68750211 and 68755885 alike) because of its LDS reads, not its FMAs.
- Source: gfx942 listings of the port and the original (same defines).
- Before: same 216 `v_pk_fma_f32`, occupancy 8 both, the port with fewer VALU (202 against 336) but 50 LDS
  reads against 41: each window row (6 floats) came as `ds_read_b96` plus `ds_read2_b32`, where the original
  reads aligned pairs.
- Change: the window row loads in 8-byte pairs when its start is even (WCOLS and the planes are; the run's
  first column when FM sh is).
- After: 36 `ds_read_b128` + 4 `ds_read2_b64` + 1 `ds_read_b64` in the reduction, as the original; 64 VGPRs,
  occupancy 8 unchanged. Speed: next acceptance run.

### 2026-12-05  Exact-path loops: {unroll = 1} instead of opaque trip counts  [done]
- Change: `exact_outputs` (`smallc/core.lua`): the filter-row and tap loops take their constant counts
  (`g.ROWS`, `p.r`) with `{unroll = 1}`, replacing `jitkc.opaque(..., "s")` bounds.
- After: A/B: `jitkc compile` of shipped catalog vectors (`jitkc hipdnn --arch`), base (jitkc_convs 4eb91236e7b) against this change, one jitkc build, resources from the compile JSON and counts from `llvm-objdump` of the shipped code object (the hints lane's A/B sweep script); gfx942, gfx90a, gfx950, gfx1201, gfx1151. fwd 40 and bwd 38 vectors, all changed: no VGPR, spill or occupancy loss (VGPRs -1 to -4 on 4,
  gfx950 bwd occupancy 3 -> 4 on 2); SGPRs within -4 / +2; instructions median -2.9% (fwd) and -4.2% (bwd), at most
  +0.1%. Goldens at the descriptor defaults (gfx942): fwd 974 -> 681 instructions, VGPRs 38 -> 36.

### 2026-12-08  gfx1250 native WMMA (`wmma125`)  [open]
- Hypothesis: the small-C kernels run gfx1250's atoms with only the atom choice, K step and per-half K groups changed.
- Source: hip kernel provider commit 4f0809f0ab9 (`wmma125_*` in `gen_smallc.py`, `ConvSmallcNative.cpp` atom steps;
  193 forward and 52 backward-data gfx1250 configs).
- Before: on gfx1250 only the fp32 FMA kernel shipped (510 / 120 UKDs): no fp16 / bf16 small-C engine there.
- Change: atom `wmma125` (descriptors: value, `ka` 32 / 4, `lanes`, admission on gfx1250, every dtype); `core.lua`
  atom and K step, gfx12's per-half K groups; the planner's reduction step; the tests' atom lists.
- After: `jitkc hipdnn --arch gfx1250` ships 3524 forward (3014 `wmma125`) and 840 backward-data (720) UKDs; gfx1201
  unchanged. The engine ships every valid vector, and gfx1250's 320 KiB of LDS admits larger windows than gfx1201
  (up to 212 KiB in a 3x7x7 sample config). A 12-config sample compiles with no spills (45-234 VGPRs).
- Open: the original clamps LDS to the device's reported per-block size on gfx1250; the port has no such host check
  yet (PLAN.md, gfx1250 lane).
