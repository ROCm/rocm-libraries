# conv_group_valu_wrw notes

Design: [../conv_group_valu/DESIGN.md](../../DESIGN.md) (the engine family's design doc; this file is the dated journal).

## Scope and members

- Operation: grouped convolution backward weights, f32 / f16 / bf16, NCHW-family with the width packed or
  channels-last with the channels packed, 1-D to 3-D, any groups the tile divides, both conv modes. f32 sums in a fixed
  order (lane butterfly, waves in order, splits in order), one rounding at the store.
- Member kernels: `src/engines/jitkc/conv/group_valu/kernels/conv_group_valu_wrw/conv_group_valu_wrw.jitkc`, a port of the hip kernel provider's
  CONV_GROUP_VALU_WRW (`ConvGroupValuWrw.cpp`, conv branch 59049d015af): the pass, ring and dot2 forms. One split
  writes dw; several write f32 partials in dw's packed logical order (the filter reflected already), which a
  fixed-order reduce adds (the shared reduce of the W0-kernels lane, when it lands; the tree test adds them).
- Targets: every jitkc target (VALU; dot2 on targets with `fdot2`).
- KB pages relied on: `kb/language/reference.md` (intrinsics, `jitkc.lds`, barriers, iter_args, if results),
  `kb/language/pitfalls.md` (29: a local named `Q` shadowed the output-width param; renamed).

## Findings

- Resources at or below the HIP original's on gfx942 (LLVM 24): f32 NCHW 3x3 c4k4p8: 257 VGPRs, no spill (HIP: 297,
  2 VGPR spills); f16 dot2 of it: 229 (HIP 239); bf16 NHWC 3x3 s2 3-D c2k4p4: 148 (HIP 160); f16 NCHW 7x7 depthwise
  ragged: 107 (HIP 132); f32 NHWC 1x1 c8k16p4: 186 (HIP 188). Scope: gfx942, those configs. VERIFIED(compiler).
- All 241 catalog vectors compile on gfx942 with no VGPR spill or scratch (up to 316 VGPR+AGPR: the 144-accumulator
  3x3 tiles; HIP: 300 on the c2k8p8 f16 NHWC tile). On gfx1201 the 144-accumulator 3x3 tiles in bf16 spill up to 24
  VGPRs (100 B scratch) where HIP spills 49 (c4k4p8 nw4 bf16 NCHW, the one such tile that ships on RDNA). Scope: those
  tiles, wave32 targets. VERIFIED(compiler).
- With the ring form and the ragged variants (440 vectors): no VGPR spill on gfx942; on gfx1201 21 vectors of the
  144-accumulator 3x3 tiles spill, at most 80 VGPRs (ring c4k4p4 f32), each fewer than HIP's on the configs compared
  (HIP gfx1201: ring c4k4p4 f32 104; pass c4k4p8 nw4 ragged f32 90, ours 51). Scope: wave32. VERIFIED(compiler).
- The HIP `alignbit(hi, lo, 16)` of the dot2 path is `alignbyte(hi, lo, 2)`: `llvm.amdgcn.alignbit` is not a jitkc
  intrinsic-table row (clang lowers the builtin to `llvm.fshr.i32`). VERIFIED(compiler).

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| Register tile of every tap, lanes along the row, neighbour-lane halo | x and dy each read once a row; cb kb fr fs f32 accumulators a lane | narrow groups, depthwise, few-channel dense and pointwise layers | `conv_group_valu_wrw.jitkc` (`cb`, `kb`, `p`) | shipped | hip kernel provider `ConvGroupValuWrw.cpp`; `conv/docs/engines/GROUP_VALU.md` |
| Halving butterfly + wave-ordered LDS sum | NAP/2 + NAP/4 + ... ds_bpermute a lane; NW x NAP floats of LDS | always | end of the kernel | shipped | same |
| dot2 on column pairs | two exact f16 products a v_dot2_f32_f16 | f16 NCHW, width stride 1, p even, whole dwords | `dot2` | shipped | same |
| Row ring (input rows in registers across output rows) | each input row read once, not once a filter row; the next row's loads ahead of the current row's multiplies | NCHW, unit height stride and dilation, 2-D | `ring` (chunk a multiple of fr) | shipped | same |

## Decision journal

### 2026-12-03  partials in dw's logical order  [decided]
- Hypothesis: writing the split partials in dw's packed logical order, the filter reflected already, lets the shared
  fixed-order reduce (S slabs to a strided output) do the HIP fold's job.
- Source: model reasoning; W0-kernels' `split_reduce` operation (y = sum over s of p[s], strided y).
- Bound: n/a (structure).
- Scope: every split > 1 plan.
- Before: HIP writes [split][tile][element] and folds with its own kernel.
- Change: `part[split][K][C/G][T][R][S]`.
- After: tree test folds them in split order on the host.
- Decision: keep.
- Follow-ups: wire the shared reduce when it lands; the engine waits for it and for the multi-launch spec.
- KB used: none (ad hoc).

### 2026-12-03  ring form: colmask on the sum  [decided]
- Hypothesis: in the ring form, selecting the x operand per (filter row, column, tap) for colmask keeps the selected
  copies live across the unrolled ring steps; selecting the updated sum instead keeps only the sums.
- Source: model reasoning from the bisection (ring F7 depthwise f32: 168 VGPRs plain, 170 ragged, 290 ragged + colmask).
- Bound: occupancy.
- Scope: ring form, colmask configs.
- Before (gfx942): F7 dw f32 290, c4k4p2 f32 269, c2k4p8 f16 295, F5 dw f32 168 VGPRs.
- Change: `sum = select(column inside, fma(x, dy, sum), sum)` in the ring form.
- After: 163, 245, 247, 104 (HIP: 204 on F7 dw f32). In the pass form the same change raised c4k4p8 f32 from 284 to
  335, so the pass form keeps the operand select.
- Decision: keep for the ring form only.
- KB used: none (ad hoc).

### 2026-12-03  ablation of the edge knobs  [decided]
- Hypothesis: vbx / vby / ragged / colmask earn their bake in the WRW passes as in fwd / bwd.
- Source: the HIP original bakes them; the fwd / bwd ablation (`conv_group_valu/NOTES.md`).
- Bound: VALU FMA.
- Scope: f32 NCHW, gfx942 (MI325X); grouped 4 channels a group and depthwise, 3x3 56x56. Bench
  `hipdnn/tests/bench_conv_group_valu.cpp`.
- Before: the planner's form (1.00x).
- Change: none (measurement); element loads forced (ragged + colmask on, vbx = vby = 0).
- After: 1.11x (grouped), 1.18x (depthwise).
- Decision: keep, because the bake is worth 11 to 18 percent.
- Follow-ups: none.
- KB used: none (ad hoc).

### 2026-12-04  FMA contraction parity with the HIP original  [decided]
- Hypothesis: as in `conv_group_valu/NOTES.md` (HIP contracts by flag, jitkc only inside `jitkc.fast_math("contract", ...)`).
- Source: LANE-RULES (FMA contraction parity, 2026-12-04).
- Bound: VALU FMA.
- Scope: gfx942, 3x3: pass f32 NCHW cb4 kb4 p8 nw2; ring f32 NCHW cb4 kb4 p4 nw2; dot2 f16 NCHW cb4 kb4 p8 nw2.
- Before: explicit `jitkc.fma` and `llvm.amdgcn.fdot2`, as the original's `__builtin_fmaf` and dot2.
- Change: none.
- After: scalar-FMA equivalents (v_pk_fma_f32 counted as two), HIP / jitkc: pass 1152 / 1152, ring 1728 / 1728,
  dot2 576 / 576 v_dot2c_f32_f16; no v_mul_f32 or v_add_f32 inside either side's loops.
- Decision: keep, because the FMA work matches and no product is left uncontracted.
- Follow-ups: none.
- KB used: none (ad hoc).

### 2026-12-10  occupancy reservation only where the waves stream rows  [open]
- Question: why does the WRW engine run 0.891x of the original on gfx950 (acceptance pilot 261afd1a3fa; matched
  0.55x, worst 0.26x on the bf16 channels-last 3x3 c1k4p2w2 config)?
- Source: the pilot's matched code objects (`matched/co/*`, the run's own) and the descriptor's launch.
  The report's per-config ISA diff for this engine compiles the catalog vector at its knob defaults (vby 0: element
  loads); the code that ran has the planner's vby 8 and the original's loads (2 `buffer_load_dwordx2` + 6
  `buffer_load_ushort` a row step on both sides), the same control flow and a similar epilogue.
- Finding: the difference is the launch. `occupancy_pad` reserved LDS for one wave a SIMD on every wave64 CDNA plan,
  while the original's occupancy follows its registers (67 VGPRs: 7 waves a SIMD on that tile). That layer's plan is
  one pass a wave over a grid of hundreds of thousands of workgroups, so one wave a SIMD leaves every load, butterfly
  and store latency exposed (port 2.09 ms against 0.53 ms; board power 520 W against 1,024 W). Across the pilot's
  layers, speed tracks the rows a wave walks: below 4 rows 0.36-0.89x, 4-7 rows 0.88-1.33x, from 8 on mostly at
  parity. The gfx942 measurements behind the reservation were all on layers whose waves walk 240-1,024 rows.
- Change: the reservation applies when `wave_rows` (passes a wave x the ring's chunk; derived in the descriptor's
  lets from the plan's rows or items a split, nw and the rows a pass) is 8 or more. No knob, no code-object change.
- After: launch dims on gfx950 (C API `jitkcArtifactLaunchDims`, bf16 channels-last c1k4p2w2 on a 2-image 8 x 8 grid
  of 409,600 workgroups): rows a split 16 and 224 give no reservation (1 and 7 rows a wave), 256 and 512 give
  81,408 bytes (8 and 16 rows a wave). Host test `OccupancyReservationOnlyWhereWavesStreamRows`. GPU: staged (the
  original against the port on the worst layers and on layers either side of the boundary).
- Decision: open until measured.

### 2026-12-11  occupancy reservation for channels-last only  [open]
- Question: why do the reserved channels-first plans run 0.52-0.83x of the original on gfx950 (acceptance re-run
  e467033c0cf), while reserved channels-last plans mostly hold parity or better?
- Source: the run's own code objects (`matched/co`, the 1x1 `dot2` c8k8p8w2 pair), the engine records of every
  graph with the planner's lets recomputed (`wave_rows`, splits, workgroups), and `jitkc compile` resources of the
  winning tiles on gfx950 at their planner overlays.
- Finding: the worst layer (f16 channels-first 1x1, 128 images of 64x64, 256 to 256 channels) runs the original's
  tile with the same instruction stream (256 `v_dot2c_f32_f16`, 16 `buffer_load_dwordx4`, 63 `ds_bpermute` on both
  sides) and fewer VGPRs (120 against 136). Its grid is 1,024 workgroups of 2 waves, 2 waves a SIMD. Unreserved
  both sides fit in one round; with the reservation the port ran one wave a SIMD in two rounds: 1.97 ms against
  0.96 ms, at 796 W against the original's 1,288 W. The other reserved channels-first losers have the same shape:
  f32 1x1 c8k16p4 (254 VGPRs, 2 waves) 0.64x / 0.68x; f16 3x3 `dot2` c4k4p8 (229, 2 waves) 0.76x / 0.83x. On gfx942,
  before the reservation, these classes ran 0.83-0.93x or at parity; the reservation's gfx942 wins were all
  channels-last layers.
- Mechanism: a channels-last lane reads one pixel's `cb` channels (4-16 bytes), so other channel tiles (other
  workgroups) read the rest of each line, and co-resident streaming waves evict it before they do (gfx942: 12.6x
  L2 misses). Channels-first lanes read consecutive columns: a wave consumes whole lines, so there is nothing to
  protect and the reservation only removes waves.
- Change: `occupancy_pad` also requires `layout == "nhwc"`. No knob; code objects unchanged (`golden.py check`, five
  targets: 0 changed). Host test `OccupancyReservationOnlyWhereWavesStreamRows` adds the channels-first case.
- After: pending the staged gfx950 run (the reserved channels-first losers, channels-first winners that may lose
  the reservation, and channels-last controls).
- Decision: open until measured.

### 2026-12-14  gfx950 slow shapes: load order in the pass form, reserved rounds  [open]
- Question: why do four gfx950 shapes run below 0.8x of the original (acceptance 4e216bfdee2): a 1x1x1 bf16
  channels-last layer 0.61x, an f32 channels-last 3x3 300^2 layer 0.77x, an f16 depthwise 24^2 layer 0.78x and an
  f16 channels-last 3x3 8x8 layer 0.79x?
- Source: the run's engine records (same tile on both sides on all four), the planner's lets recomputed per graph,
  `jitkc compile` of each winning vector at its planner overlay on gfx950, and the original's object compiled from
  its HIP source (59049d015af, the same defines) for the 8x8 layer; disassembled side by side.
- Findings:
  - f32 3x3 c4k4p8 (300^2) and f16 3x3 c1k8p4 (8x8): the port's machine scheduler sinks each filter row's x loads
    to their first multiply. The f32 tile waits with 1-2 loads in flight (vmcnt(1) / vmcnt(2), 16 waits a row
    step); the gfx942 kernel trace of the same tile (parity-inst 68780851) had 10,482 waits a wave against the
    original's 6,906 with equal loads. The 8x8 layer runs one pass a wave (8192 workgroups, 5 rounds), and its
    pass waits on two memory round trips (dy and row 0, then rows 1-2) where the original's has one (all 16 loads
    out together, then vmcnt(9) ... vmcnt(0)); the rest of the code is equivalent (equal loads, butterfly, LDS sum
    and stores, 141 against 165 VGPRs, 3 waves a SIMD on both).
  - 1x1x1 bf16 c8k16p4w2: 576 tiles, one split, 80 rows a wave: reserved (one wave a SIMD), 512 workgroups resident,
    so two rounds for 1.125 rounds of work; the original holds all 576 in one round.
  - f16 depthwise 24^2 c1k1p2w4: 512 workgroups, 192 rows a wave: reserved, 256 resident, two rounds at one wave a
    SIMD, where the original's 512 fit one round at two waves a SIMD. Same tile, same code; the reservation's trade.
- Change: (1) the pass form's load order on gfx942 / gfx950 (DESIGN.md, Load order), for the channels-last 3x3
  unit-stride tiles of 64 or more accumulators: dy and the first AHEAD filter rows' x behind a scheduling fence,
  converted after it; AHEAD every row where they fit 192 VGPRs (c1k8, 16-bit c2k8p4), two rows for f32 tiles of 4 or
  more input channels (c4k4p8). (2) the planner fills reserved rounds (DESIGN.md, Planner (WRW)).
- Scope by compile sweep (base fa647d95389 against the change, every shipped pass vector at its aligned overlay):
  applied to every vector of 64 or more accumulators, the fence cost a wave on 16 of 83 gfx950 vectors (f32
  channels-first 1x1 c8k16p4 254 -> 260 + 4, 2 -> 1 waves; 5x5 c2k2p8 160-170 -> 187-203, 3 -> 2; f32 channels-last
  c2k8p8 253 -> 278 + 22, 2 -> 1; f16 dot2 1x1 c8k8 4-5 -> 3-4) and on gfx90a c1k8p4 (126 -> 129, 4 -> 3); the
  scoped rule keeps only the classes with no occupancy change on gfx942 / gfx950 / gfx90a.
- After (gfx950 compile): f32 c4k4p8 channels-last 259 + 3 -> 264 + 8 VGPR + AGPR (one wave a SIMD on both), 24
  loads in flight at the first wait; f16 c1k8p4 channels-last 141 -> 141 VGPRs, all 16 loads before the first wait.
  The 1x1x1 layer plans 4 splits (2304 workgroups, 4.5 of 5 rounds, 20 rows a wave, still reserved). Vectors below
  64 accumulators (and every vector on other targets) compile to the same code: 18 sampled gfx950 vectors, dot2
  3x3 included, have equal resources and loop schedules; goldens unchanged on gfx1151, gfx11-generic, gfx942,
  gfx950 and gfx1250. On gfx90a the fence cost the f16 channels-last c1k8p4w2 tile a wave (126 -> 129 VGPRs, 4 -> 3
  waves), so gfx90a keeps the scheduler's order. The depthwise 24^2 layer is unchanged (DESIGN.md Next steps 11).
- Decision: open until the gfx950 A/B (staged: port fa647d95389 against this branch on the affected layers).

### 2026-12-14  gfx950 A/B and profiles: split and lookahead gated on their causes  [open]
- Source: A/B 68863161 (fa647d95389 against a9cf27e8f95), counter profile 68863525 and instruction profile 68863537
  (same commits).
- Findings:
  - Round-filling split: 1.45x (80 rows a wave) and 1.15x (32) but 0.81x (256) and 0.96x (240). On the 256-row
    layer the split's TCC misses rose 45.8M -> 101.0M a dispatch at equal TCP->TCC reads (209.7M) and equal
    instructions: co-resident workgroups of different splits stream different row ranges, so a line leaves L2 before
    its other channel tiles read it. The split now applies to waves of fewer than 128 rows unsplit.
  - f32 two-row lookahead: 1.45x on the 300^2 layer (one row a pass; waits 0.24x, TCC misses equal) but 0.87x on
    the 40^2 layer (8 rows a pass): TCP->TCC reads 320M -> 412M and TCC misses 29.5M -> 101M a dispatch at equal
    load instructions; PC sampling moves 40 % of samples from s_waitcnt to buffer_load stalled at issue
    (ARBITER_WIN_EX_STALL 5 % -> 40 %). Neighbouring rows of a pass read overlapping filter-row lines; issued
    together they miss the L1 side by side. The two-row form now runs only where a pass is one row (a uniform
    branch on rows a pass; the c4k4p8 objects hold both forms at 300 + 44 VGPR + AGPR, one wave a SIMD as before).
- Decision: open until the A/B of the gated forms (staged on the integration head).

### 2026-12-14  the one-row lookahead as a planner-derived knob  [open]
- Source: A/B 68864123 (00bf63beb43 against 5951c83b777, the run-time branch form).
- Finding: wan 1.425x, ssd 1.452x, hrnet 1.090x, sd15 1x1 n1 1.154x kept; the 256- and 240-row split layers back at
  1.008x / 1.010x; controls 0.988-1.006x. The 40^2 layer stayed at 0.900x: its passes took the scheduler's branch,
  but in an object that also held the two-row form (300 + 44 against 291 + 35 VGPR + AGPR, SGPR lane spills 2 -> 7).
- Change: the run-time branch became the bucket knob `onerow` (planner: rows a pass == 1; catalog entries pin it
  false). With `onerow` false the 40^2 vector's code object is byte-identical to 00bf63beb43's on gfx942 and gfx950
  (`cmp` of the objects compiled from both trees with one CLI); with it true (300^2) 264 + 8 VGPR + AGPR. KMD, UED,
  UMD, UHD and UDD from `jitkc hipdnn` are unchanged; the 293 UKD names gain `_onerow=false`, so their ids change.
  Goldens unchanged on five targets. Host test `OneRowFromTheRowsAPass`.
- Decision: open until the staged A/B.
