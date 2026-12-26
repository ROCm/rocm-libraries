# GEMM on gfx11 WMMA (gfx1151 first)

Read `kb/gpu/gfx1151.md` (WMMA lane maps, LDS banks, occupancy) and `optimization-loop.md` first.
Sources: rocKE `platform/dsl_docs/optimization/optimization_runbook.md` and the gfx1151 fused-convolution case study
(rocKE `library/builders/gfx1151/deep_conv_fusion/CASE-STUDY-optimizations.md`). rocKE paths are relative to
`dnn-providers/hip-kernel-provider/rocke/` in the public ROCm/rocm-libraries repository.
Citation: `LP` = Loom KB `device/rdna3/prefill.md`. Lessons measured on CDNA only are marked [CDNA].

## Where jitKC stood (2026-11-17, gfx1151)

The jitKC GEMM kernels measured here are not in jitKC (it ships no production kernel); the numbers remain the reference for a WMMA
GEMM. Baseline: PyTorch `a @ b.t()` (rocBLAS/Tensile `MT128x128x32`, 4 waves of 64x64, double-buffered LDS, buffer
loads) timed in the same process, interleaved, random data.

| Kernel | 2048^3 f16 | 4096^3 f16 | Notes |
|---|---|---|---|
| torch | 0.74-0.80 ms (21.5-23 TFLOP/s) in quiet windows | 7.7-8.9 ms (15.5-18) | absolute times move 2x with machine load (gfx1151.md) |
| `gemm_wmma_lds` defaults: 128x128x64, 2x4 waves (64x32 each), pad 8, 1 stage, `group_m` 8, `gload` 1 | 0.93-0.97 of torch (paired ratio, 6 runs) | 0.94-1.10 of torch | 179-234 VGPRs, 36 KB LDS, occupancy 6 (LDS-bound); loop: 32 WMMA, 48 `ds_load_b128`, 8 `ds_store_b128`, 8 `buffer_load_b128`, 2 barriers |
| `gemm_wmma` (fragments straight from global, no LDS) | 3.1 TFLOP/s | 4.1 | every wave re-reads its A/B rows from memory |
| Ceiling | ~40 TFLOP/s sustained with random data, 59 peak | | power-limited; a WMMA-only proxy of the default reaches ~36 |

## Structure that works

- **Operand layout.** WMMA computes with A rows and B columns per lane, 16 contiguous K values each. Store B as
  `N x K` (C = A·Bᵀ): then A and B fragments are both one contiguous 32-byte load per lane (`vec<f16,16>`).
- **Replicate across half-waves.** Lanes 16-31 load the same rows as lanes 0-15 (`row16 = lane % 16`).
- **Register tile per wave.** `wm x wn` 16x16 accumulators (`vec<f32,8>` each); each A fragment feeds `wn`
  WMMAs, each B fragment `wm`. Larger per-wave tiles cut LDS reads per WMMA: 64x64 per wave gives 0.5 fragment
  reads per WMMA vs 0.75 for 32x64 (LP). Budget: `wm*wn*8` accumulator VGPRs + `(wm+wn)*8` fragment VGPRs + double buffers.
- **LDS staging.** Cooperative 16-byte global loads into an LDS tile shared by all waves; row pad of 8 f16
  (16 B) removes fragment read conflicts (17.2 vs 11.9 TFLOP/s). Re-check the pad whenever `bk` changes: the
  row stride in bytes decides the conflict pattern (128-byte period).
- **Double buffering with one barrier per K step.** Issue the next tile's global loads before this tile's
  WMMAs, write them to the other LDS buffer after, then one `jitkc.barrier("lds")` (+59% [CDNA]).
  Use `"lds"` scope: the default scope adds an L0 invalidate per barrier on gfx11.
- **Keep global→LDS writes after the WMMAs.** A `sched.barrier(0)` intrinsic between the WMMA block and the LDS
  stores stops the scheduler from hoisting the stores (which wait on the global loads) above the math
  (`gemm_wmma_lds`).
- **Workgroup size is a cheap latency lever** while LDS allows: gfx1151 has no async copy, so more waves are
  the main way to hide load latency (4→16 waves +24% in a fused conv).

## Levers to sweep, in order

1. Tile `bm x bn` and waves `waves_m x waves_n` (existing knobs; `jitkc enumerate`).
2. `bk` with the matching `pad`; `stages`.
3. Per-wave tile shape (fewer, larger wave tiles vs more waves).
4. Epilogue: the C fragment gives each lane 8 values in 8 different rows, so the store is 16-bit scattered
   (`global_store_b16` x 64 in `gemm_wmma_lds`). Packing through LDS (or `permlanex16`) into 16-byte row stores
   is untested here; on CDNA vectorized stores were often the largest single win.
5. Workgroup traversal (grouped ordering of tile IDs) for L2/MALL reuse on large problems: same work, different
   cache behavior; compare orientations with everything else fixed.
6. Split-K only for grids that cannot fill 40 CUs (small M·N, large K); it costs a reduction pass.

## What did not help (sources)

- Forcing load/WMMA order with fences in the K loop: 200-208 VGPRs and -15% (LP). Fences around steps: noise.
- A 256x256 tile with 1024 threads: LDS could not hold padded operands; unpadded K-major stages ran 2-way
  conflicts and lost (22.8 vs 30.8 TFLOP/s, LP).
- Occupancy hints (`waves_per_eu`) when occupancy is VGPR-limited: the hint cannot create registers.
- Persistent kernels: the hardware workgroup queue already hides launch latency.
- Cross-lane shuffles instead of an LDS round trip, except for handing a WMMA output to the next WMMA.
- Cutting VALU that is not on the operand path.
- gfx1151, 128x128x64 LDS-staged WMMA GEMM at 2048^3 / 4096^3 (all within noise of the default; kept as
  opt-in knobs, names in parentheses):
  - Buffer loads with the K step in the scalar offset (`gload=1`): loop VALU 48 → 0, but the scheduler spent
    the freed VGPRs on deeper LDS-read hoisting (179 → 234 VGPRs). Removing address VALU does not help when
    the scheduler turns the registers into something else.
  - An LDS-staged epilogue with 16-byte row stores (`epi=1`): the whole epilogue is worth ≤ 5% at 2048 and the
    extra LDS round trip eats it.
  - A 64 KB XOR-swizzled double buffer at bk = 64 (`swz=1,pad=0,stages=2`): one barrier per step, but
    occupancy fell 6 → 4 and LLVM serialized the fragment reads (an `lgkmcnt(0)` after every A fragment). The
    same swizzle single-staged ran at occupancy 8 and lost 10%.
  - Next-slice fragment prefetch (`fpre=1`): the scheduler undoes it unless it is pinned with
    `sched_group_barrier` patterns (`igrp=1`), and pinning costs VGPRs.
  - 64x64 wave tiles with 4 waves: 228-256 VGPRs, 3 waves/SIMD, −10 to −40%. Fewer, larger wave tiles lose
    once registers cut occupancy below the latency the loop needs to hide.
- Proxy split of the 2048^3 default (same harness): cache-resident loads +12%, fragments from
  registers +10%, no epilogue +2-5%, both loads removed +25%, WMMA alone (no LDS, no barriers) 1.8x. No
  single lever owns the gap; at bk=32, stages 2 vs 1 is +18% (the barrier matters there).

## Derived hot-loop schedule

Which scheduling lever to use on each target, including the scheduler strategies and inline assembly:
[scheduling.md](scheduling.md).

`std.block.gemm`'s main loop takes `sched` (`"none"` default, `"auto"`, `"hotloop"`): `std.sched.hotloop` turns
one K tile's instruction counts (MMAs and fragment loads per wave, global loads and LDS stores per thread) and the
atom's `issue_cycles` into a `sched_group_barrier` pattern, one fenced schedule region per pipeline step. `"auto"`
follows `std.target` `sched_hotloop`, which is set from the measurements below only. Test kernels:
`tests/kernels/gemm_sched`.

- **Prefetch depth 2.** With depth 1 the LDS stores write the registers this body loaded, so the pattern can only
  put them after the last MMAs, each behind a `vmcnt` wait: the loop is latency-bound whatever the order (gfx942,
  32x32x8 f16, 128x128x32: loads issued late, `vmcnt(3..0)` before every store). With depth 2 the stores write
  the previous step's registers. VERIFIED(compiler, gfx942 LLVM 24).
- **The reads lead each K step.** CK's comp_v3 MFMAs consume fragments read in the previous iteration;
  `std.block.gemm` reads and consumes a tile's fragments in one body, so the derived pattern issues step 0's reads
  first and the next step's reads in the shadow of the current step's MFMAs.
- **Count reads as the compiler pairs them.** Fragments under 16 bytes pair into `ds_read2_b64`, and LLVM pairs a
  row's fragments of two consecutive K steps (`offset0:160 offset1:164`, 32 bytes apart), so one read serves two
  steps. Counted per single step, half of step 0's reads fell into the next-step slots and every MFMA waited on
  `lgkmcnt(0)` (gfx942 128x128x32 16x16x16: 0.85x of `none`); the pattern now counts reads in units of two K steps.
  VERIFIED(ISA).
- **Fence each step.** Without `sched.barrier(0)` around a region, the second step's groups also claim the first
  step's instructions (both precede them in one scheduling region): with prefetch depth 2 the second step's 15
  MFMAs ended up after its barrier. VERIFIED(compiler, gfx942).
- **Register guard.** Forcing the order keeps two K steps of fragments and the loads in flight live together. On
  gfx1151 at 128x64x64 (gfx11 fragments are 16 values, replicated across the half-waves) the pattern spilled 90
  VGPRs and ran 2.0-2.5x slower than `none`; gfx1201 128x64x64 spilled 7 at an estimate of 256.
  `std.block.gemm` estimates accumulators + 2 steps of fragments + load registers + 48 and gives the loop no hints
  when that reaches the register file (256 VGPRs wave32, 512 CDNA). VERIFIED(timing, compiler).
- **Global loads early, stores right after them.** The step's global loads are spread over its first K step's MMAs;
  the LDS stores (of registers loaded one step earlier) follow over the next half step. CK stores a step's registers
  before the loads that refill them, so the store waits for every load in flight (`s_wait_loadcnt 1-2`): on gfx1201
  128x64x32 at 8192^3 that ran 0.63x of `none` with the same occupancy, spills and instruction count. Storing after
  the new loads waits only for the previous step's (`loadcnt 11..6`, as `none`). VERIFIED(ISA, timing).
- **Orders measured and rejected.** All fragment reads of the tile first (`none`'s memory order, the MMAs
  interleaved with loads and stores only), and the global loads before them: no better than the derived order on
  CDNA (0.86-0.99 minima against 0.92-1.00) and no better on RDNA.
- **A/B** (2048 / 4096 / 8192 cubes, f16, 7 MFMA tiles x 2-4 atoms, 5 WMMA tiles; speedup = `none` time / `hotloop`
  time; cycles = MMA issue cycles per wave and K tile, `issue_cycles` x MMAs):
  | Target | >= 1024 cycles: min / median | below 1024: min | `auto` |
  |---|---|---|---|
  | gfx908 (MI100) | 0.98 / 1.14 (n 18) | 0.94 (64x64x32) | from 1024 |
  | gfx90a (MI210) | 1.00 / 1.13 (n 18) | 0.92 (128x64x32 32x32x8, 8192^3) | from 1024 |
  | gfx942 (MI325X) | 1.00 / 1.04 (n 6) | 0.94 (128x128x32 32x32x8, 2048^3) | from 1024 |
  | gfx950 (MI355X) | 1.00 / 1.06 (n 24) | 0.76 (64x64x32 32x32x16, 2048^3) | from 1024 |
  | gfx1201 | - | 0.69 (64x64x32); ties at best | never |
  | gfx1100, gfx1150, gfx1151 | - | 0.59-0.88; ties at best | never |
  RDNA: no order and no tile class reached >= 0.98 throughout; the hints cannot pin which LDS read fills a group
  (`sched_group_barrier` matches classes, and the solver put a next-step read into the head group, so a WMMA waited
  on `dscnt 0`), and the reads-first orders had nothing to gain over `none`. Identical code objects (tiles under the
  register guard) timed 0.91-1.02x on gfx1151 and 0.97-1.00x on gfx1201: those two are within noise of 1.
- **LDS layout `lds = "auto"`** (the LDS model's pad / XOR swizzle instead of pad 8; no hints, `auto` against pad):
  fewer bank conflicts at bk 32 on every target (model: 112-120 against 144 cycles per K step on CDNA, 68 against
  132 on RDNA; hardware counters agree within 3% on gfx942, gfx950, gfx1151). The XOR layout also drops the pad,
  so a tile can take less LDS and two workgroups fit on a CU where one did: gfx908 128x128x32 1.43-1.80x, gfx90a
  128x128x32 16x16x16 1.35x, but gfx90a 128x128x32 32x32x8 at 8192^3 0.77x (12.9 against 16.8 ms; occupancy 1 -> 2:
  two co-resident 128x128 tiles per CU hurt cache locality at that size, UNVERIFIED by counters), gfx950 256x128x32
  16x16x32 0.86x, gfx1201 128x128x32 at 8192^3 0.73x. Minimum per target 0.69-0.93: `std.block.gemm` keeps pad as its
  default and offers `lds = "auto"` per kernel; a rule that also weighs occupancy is open.
- **Attained, best configuration per target (f16):** gfx950 1030 TFLOP/s (256x128x64 16x16x32, `hotloop`, `auto`
  layout, 8192^3), gfx942 457 (128x128x32 16x16x16, `hotloop`, `auto`), gfx90a 106 (256x128x32 16x16x16, `hotloop`,
  `auto`), gfx908 106 (128x128x32 32x32x8, `hotloop`, `auto`), gfx1201 106 (128x128x32, `auto`, 2048^3), gfx1100 87
  (128x128x32, pad, 4096^3), gfx1151 20 (64x64x64, `auto`). Against the products' dense 16-bit peaks (MI355X ~2.5
  PFLOP/s, MI325X ~1.3, MI210 ~181 TFLOP/s, MI100 ~185, RX 9070 XT ~195, gfx1100 ~123, gfx1151 ~59 from this page):
  roughly 41%, 35%, 58%, 57%, 55%, 71% and 33%. `std.block.gemm` is the portable form, far from the ceiling on
  CDNA3/4 (no direct-to-LDS loads, 4 waves): beating `none` is a low bar. Peaks SOURCED(product specs).

- **128 accumulators a lane (RDNA).** hipBLASLt's best gfx1201 16-bit kernel runs a 128x128x32 tile on 4 waves (64x64
  a wave, 128 accumulators a lane, 256 VGPRs, two LDS buffers, register prefetch 2). `std.block.gemm` builds that
  tile (`gemm_sched_wmma` bm = bn = 128): gfx1151 / gfx1101 251 VGPRs, no spill at prefetch 2; gfx1201 spilled 36
  bytes at prefetch 2 with pad-8 tiles and none at prefetch 1 (248 VGPRs) or with `lds = "auto"` (239). VERIFIED(compiler).
  Timed as square GEMMs against the 128x64 tile at prefetch 2, the 128x128 tile at prefetch 1 ran 1.09-1.10x on gfx1201
  up to 4096 and 0.89x at 8192, 0.66-0.81x on gfx1151 and 0.68-0.99x on gfx1101. On an f16 NCHW pointwise forward
  convolution layer of the large-GEMM class, autotuning with the large tiles in the catalog picked them on all three:
  128x128x16 on gfx1151 (1.14x, 0.81 of the best BLAS library), 256x128x32 on 4x2 waves on gfx1201 (1.16x, 0.85 of
  hipBLASLt's best) and 128x128x16 on gfx1101 (1.02x). So 128-accumulator tiles are catalog candidates for autotuning, not
  the block's default. VERIFIED(timing gfx1151, gfx1201, gfx1101).
- **gfx11 replicated fragments (`replicate`).** gfx11 WMMA takes each A / B fragment in both half-waves, so every lane
  reads the whole 32-byte run (twice gfx12's LDS bytes for the same tile: 32 against 16 b128 reads a K tile at
  128x128). `replicate = "xchg"` reads half a lane and swaps halves with `v_permlanex16`, placing them in K order with
  `v_cndmask`: LDS reads 32 -> 16 a K tile, VALU 46 -> 238 (6 more a WMMA). `"xchg_k"` skips the reorder: VALU 46 ->
  110, because the hardware pairs A and B within a half-wave (VERIFIED(test): `xchg_k` results match the `lds` tile
  within tolerance on gfx1151 and gfx1101). WMMA and VALU share the vector ALU on gfx11, so either pays only where
  LDS bounds the loop. Timed as square GEMMs against `"lds"`: `"xchg"` ran 0.92-0.98x on gfx1151 and gfx1101 (one case
  1.03x) and `"xchg_k"` 0.96-1.06x, so `"lds"` stays the default. VERIFIED(compiler, gfx1151; timing gfx1151, gfx1101).

## VALU (fma) tiles

f32 on gfx11 / gfx12 has no matrix core (no f32 WMMA): an f32 GEMM there runs on the VALU, like the floor-tier fma
tiles of every target. Facts: `kb/gpu/rdna-common.md` §VOPD; code: `std.fma_tile` (`B/std/fma_tile.lua`); test kernel
`B/tests/kernels/valu_gemm`.

- **Structure.** 16 x 16 threads, each a tm x tn register tile (8 x 8 at 128 x 128); per reduction step every thread
  reads its tm A and tn B fragments of 4 elements (one vector LDS read each) and runs `std.fma_tile` `step`.
- **Order (the levers on RDNA).** Per-output loops in reduction order build 4-long FMA chains: about one
  `s_delay_alu` per 7 FMAs, and VOPD pairs only where the scheduler happens to interleave chains. `std.fma_tile`
  keeps each output's reduction order (the same bits) but issues a skewed outer product: no chains, neighbouring FMAs
  of different reduction elements (the only legal VOPD pairs when fragments are vector loads), held by a scheduling
  barrier every 8 FMAs. One fence per step alone does not hold it: the scheduler regroups the FMAs by element.
- **CDNA.** Column pairs issue as `v_pk_fma_f32` (`kb/gpu/cdna-common.md` §Packed f32): half the FMA instructions.
  With fragments read along the reduction, a B pair (two columns, one element) is built per (pair, element): 2
  `v_mov` each, 128 a loop beside 512 `v_pk_fma_f32` at 8 x 8 x 16. A layout that reads two columns' elements side by
  side would drop them (not built).
- **16-bit operands.** Widen once at first use; without packed f32 through `jitkc.opaque`, or LLVM folds the
  conversion into every FMA (`v_fma_mix_f32`, never paired). f16 on RDNA is the exception: the per-output order
  with `v_fma_mix_f32` ran faster (below), so `std.fma_tile` keeps it there.
- **What still limits gfx1201 is open.** conv_gemm's 128 x 128 x 16 f32 fma tile reads a step's fragments, waits
  for them and computes; the std.fma_tile order (91% pairs, no `s_delay_alu`) ran 0.99-1.02x there. Reading step
  s + 1's fragments before step s's FMAs (24 reads in flight, as hipBLASLt's 24-37; +64 VGPRs, occupancy unchanged)
  ran 0.93-0.96x (gfx1151), 0.96-1.00x (gfx1201), ~1.00x (gfx942) on 128 x 128 and ~0.99x on 64 x 64: plain LDS
  latency at this occupancy is not the limit. The open difference is hipBLASLt's register layout: its f32 kernel
  (MT128x128x8, 8 x 8 a thread) reads one k's A rows and B columns with `ds_load_b32` into consecutive registers and
  pairs FMAs of the same k (`v0 += v136 * v153 :: v9 += v137 * v154`): each FMA's two sources in different banks,
  every FMA paired with no barriers. A fragment read along k (`ds_load_b128`) puts both sources of every FMA in one
  bank; whether that costs operand-read cycles is not measured.

Main loop of each code object (compiler, LLVM 24). RDNA columns: FMAs in VOPD pairs / `s_delay_alu` / VGPRs; gfx942:
FMA instructions / VGPRs. "order" = each output's products in a row with one fence a step; "tile" = `std.fma_tile`.

| Code object | gfx1201 | gfx1151 | gfx942 |
|---|---|---|---|
| hipBLASLt's fastest f32 kernel on gfx1201, MT128x128x8, 8 x 8 a thread (library code object; 384 `ds_load_b32` a loop) | 100% / 6 / 256 | | |
| conv_gemm fma 128 x 128 x 16 f32, order | 80% / 234 / 162 | 55% / 82 / 162 | 1024 / 164 |
| conv_gemm fma 128 x 128 x 16 f32, tile | 91% / 0 / 162 | 83% / 2 / 162 | 512 packed + 134 `v_mov` / 176 |
| conv_gemm fma 64 x 64 x 32 f32, order | 76% / 91 / 82 | 55% / 101 / 82 | 512 / 84 |
| conv_gemm fma 64 x 64 x 32 f32, tile | 75% / 0 / 82 | 75% / 1 / 82 | 256 packed + 134 `v_mov` / 88 |
| conv_gemm fma 128 x 128 x 16 f16, order | 0 (1024 `v_fma_mix`) / 1 / 164 | 0 / 3 / 166 | 217 packed + 590 `v_fma_mix` / 254 |
| conv_gemm fma 128 x 128 x 16 f16, tile (RDNA: f16 "tile", not the default) | 95% / 21 / 137 | 61% / 13 / 137 | 512 packed / 150 |
| conv_gemm fma 128 x 128 x 16 bf16, order | 72% / 135 / 223 | 39% / 141 / 223 | 590 + 217 packed / 256 |
| conv_gemm fma 128 x 128 x 16 bf16, tile | 83% / 100 / 137 | 66% / 56 / 137 | 512 packed / 148 |
| valu_gemm 8 x 8 x 16 f32, order | 56% / 152 / 118 | 35% / 80 / 118 | 1024 / 138 |
| valu_gemm 8 x 8 x 16 f32, tile | 91% / 6 / 138 | 85% / 8 / 138 | 512 packed + 128 `v_mov` / 152 |

A 4 x 4 thread tile (64 x 64) stays at 75% paired: with groups of 8 accumulators its 16 accumulators make 2 groups,
so the step's first and last rounds (a quarter of its FMAs) have one element only.

Timing (VERIFIED(timing), interleaved, bit-exact; old time / new time; conv_gemm on three f32 1x1 layers, NCHW):

| | gfx1151 | gfx1201 | gfx942 (MI325X) |
|---|---|---|---|
| conv_gemm fma 128 x 128 x 16 | 1.06-1.09 | 0.99-1.02 | 1.09-1.15 |
| conv_gemm fma 64 x 64 x 32 | 0.99-1.01 | 1.00 | 1.03-1.05 |
| conv_gemm fma 64 x 64 x 16 | 1.00-1.01 | 1.00 | 0.97-1.00 |
| valu_gemm 4096^3 f32 (per-output / tile) | 1.05 | 1.23 | 1.08 |
| valu_gemm 4096^3 f16, tile order widened once | 0.88 | 0.89 | 1.25 (packed) |
| valu_gemm 4096^3 f16, std.fma_tile default (RDNA: the per-output order) | 0.99 | 1.01 | 1.24 |
| valu_gemm 4096^3 bf16 | 1.03 | 1.07 | 1.53 |
| conv_gemm fma tiles, `pack` "auto" against "none" (scalar-FMA time / packed time) | | | 128 x 128: 1.09-1.15; 64 x 64: 0.96-1.02 |

On gfx942 the 4 x 4 thread tile builds 2 B pairs (2 `v_mov` each) for every 4 `v_pk_fma_f32` (147 `v_mov`
beside 256 a loop): the instruction saving is about a fifth, and packed against scalar FMAs ties there (within
noise at bk 16 and bk 32); 128 x 128 tiles gain 9-15%. `pack` "auto" stays the default with no tile-size rule.

## Quantized / dequant GEMM

WMMA runs on the vector ALU, so dequantization serializes with it: measure VALU per WMMA in the inner loop
(`isa_stats.py`, loop `valu` / loop `matrix`). Taller tiles (m256) halve dequant per WMMA (+5-10%, LP).
Ablations on one such kernel: full 32 TFLOP/s; no LDS fragment reads 36; no staging 37-38; WMMA from registers
only 40-41: the overheads are latency, not bandwidth (LP).

## CDNA notes [CDNA]

MFMA wide-K atoms, AGPR accumulators, direct-to-LDS buffer loads, XCD-aware traversal and `iglp_opt`
interleaving apply on gfx942/gfx950 only; see `kb/gpu/gfx942.md`, `kb/gpu/gfx950.md`.

### 16-bit GEMM tiles against hipBLASLt

On 16-bit pointwise-convolution GEMMs (NCHW, the activation as the K-major operand) the explicit-GEMM conv
engine's best `std.block.gemm` tile ran 0.66x (gfx950) and 0.73x (gfx942) of hipBLASLt's heuristic kernel.
The ISA and counters of both sides name the causes, largest first. VERIFIED(ISA, counters, MI355X / MI325X).

| Cause | jitKC tile | hipBLASLt | Fix in `std.block.gemm` |
|---|---|---|---|
| gfx950 ran the CDNA3-rate `v_mfma_f32_32x32x8_f16` | 1.94x the MFMA-busy cycles for the same FLOPs | `16x16x32` / `32x32x16` (double-K) | default atom in its double-K form (below) |
| The K-major operand's fragments gathered with `ds_read_u16` | 64-128 a K loop; `SQ_WAIT_INST_LDS` 36x | gfx942: 16-byte global loads packed with `v_perm` (~1 VALU per 4 MFMAs); gfx950: loaded straight to LDS, read with `ds_read_b128` | gfx950: k-major tile read with `ds_read_b64_tr_b16`; gfx942: the operand loaded into registers (`kmajor = "regs"`, below) |
| VGPR accumulators, 64x64 wave tiles | 221-228 VGPRs, 0 AGPRs | 384 AGPR accumulators, 256x256 and 512x128 workgroup tiles | AGPR accumulators (`acc = "agpr"`, below); tile planner `tools/gemm_tile_plan.py` |
| No direct-to-LDS loads | 12 `ds_write_b128` a loop | gfx950 16-bit: `buffer_load_dwordx4 ... lds`, no LDS writes | open |

**Double-K atom (gfx950 16-bit).** `std.block.gemm` runs an atom made without a shape (`std.mma.atom{ab}`,
`std.mfma.atom{ab}`) as its double-K form, `32x32x16` for `32x32x8` and `16x16x32` for `16x16x16`, when bk >= 32 is a
multiple of its K and the block's own pad layouts keep 16-byte rows ((bk + pad) x 2 bytes a multiple of 16; `lds =
"auto"` and caller layouts always qualify). The pair takes the same matrix-pipe cycles per instruction (CDNA4 ISA,
SOURCED), so a K tile issues half the MFMAs. An explicit `shape` is never changed; `wide_k = false` keeps the atom;
`std.mma.atom{ab, bk}` makes the same choice for a kernel that does not use the block. `gemm_sched_mfma` 128x128x32
f16 (shape `auto`) on gfx950: per K loop (two K tiles) 16 `v_mfma_f32_32x32x16_f16` read through 16 `ds_read_b128`,
in place of 32 `v_mfma_f32_32x32x8_f16` through 16 `ds_read2_b64`, 89 instructions in place of 106; the gfx942 code
object is byte-identical. VERIFIED(compiler). A tile whose rows are 8-byte aligned (pad 4, which
suits 8-byte fragment reads) keeps 32x32x8: move it to pad 8 or `lds = "auto"` to get the double-K atom.

**K-major operands (`a_kmajor` / `b_kmajor`).** An operand stored K-major in memory (the activation of an NCHW
pointwise convolution, the B of an "NN" GEMM) stays k-major in LDS, `[K][rows + pad]`, filled by 16-byte chunks along
its rows. A fragment then needs one lane's K run of one row, which lies `rows + pad` elements apart per K element.
On gfx950 `ds_read_b64_tr_b16` reads it transposed: lane l reads 8 bytes at K row `k0 + 4 r + ((l >> 2) & 3)`, rows
`(idx - l % 16) + 4 (l & 3)` .. + 3, and each 16-lane group gets the 4 x 16 block back transposed, so lane l holds the
4 K elements of its own row (the map of the attention kernel's V reads, VERIFIED(hw) there). A 32x32x16 fragment
takes 2 reads in place of 8 `ds_read_u16`; the LDS model prices the read conflict-free at a pad of 32 elements (8
cycles at pad 0 or 8, 4 at pad 16; 2 cycles against 16 for the gather, SIMULATED), and `kmajor_layout` picks that
pad. `gemm_sched_mfma_kn` (128x128x32 f16, B stored K x N) on gfx950: per K loop (two K tiles) 16
`ds_read_b64_tr_b16` and no `ds_read_u16` (the gather variant: 64 `ds_read_u16`, 194 instructions against 102).
VERIFIED(compiler). On gfx942, which has no transposing read, a k-major operand is gathered (`ds_read_u16`); the
register-transpose / direct-to-VGPR form that hipBLASLt uses there is open.

**AGPR accumulators (`acc = "agpr"`).** On gfx90a / gfx942 LLVM selects the MFMAs' VGPR form, so a block whose
accumulators and operands pass the 256 arch VGPRs has its accumulators copied between VGPRs and AGPRs inside the K
loop (a 128x128 wave tile, 256x256 on 2x2 waves, 32x32x8 on gfx942: 548 instructions, 426 VALU and 336 `v_accvgpr`
moves a K tile of 64 MFMAs; bf16 also spilled and ran 2x the f16 time). No LLVM attribute or option tried changes
that (`gpu/gfx942.md`). `gemm.new{acc = "agpr"}` runs each MFMA as one inline-assembly instruction on an AGPR tuple:
the same tile is 148 instructions and 24 VALU with no moves. With a wait before every MFMA it ran 1.01-2.03x of the
VGPR form on MI325X; on gfx950, where LLVM keeps that tile clean (108 instructions), 0.90-1.15x, so `acc = "auto"` asks for AGPRs on gfx90a /
gfx942 only (register estimate past 256). VERIFIED(compiler; timing MI325X, MI355X). Waits: LLVM does not see into
inline assembly, so the block keeps the ISA's (`gpu/cdna-common.md`): bare MFMAs where both operands are one load's
result each, `s_nop 1` before each MFMA otherwise (gathered or packed operands), 2 waits after accumulators are
zeroed, 24 before they are read; `isa_stats` `hazard.*` counters and the ISA rules of `gemm_sched_mfma*` check them.
Schedule hints keep their memory groups (the MFMA groups cannot match inline assembly). A larger wave tile pays only
where it changes what a CU holds: a 256x256 tile on 4 waves with AGPRs ran 1.06-1.09x slower than the same tile on 8
waves in VGPRs (2 waves a SIMD hide LDS latency that 1 does not).

**Macro tiles that fill the GPU (`tools/gemm_tile_plan.py`).** hipBLASLt's kernels on the f32 and xf32 layers above
use tiles such as 288x128, 144x256 and 160x256: a grid of 288 workgroups on 304 CUs runs in one round. The planner
lists, per GEMM shape, the tiles (any multiple of the atom times the waves) that fill the CUs in the fewest rounds
within the LDS and register budgets of `std.block.gemm`, ranked by fill, then operand reuse. Give it the GEMM the
kernel runs, in its orientation: an NCHW pointwise convolution in the explicit-GEMM engine is one GEMM of output
channels x (positions x images), not the batched GEMM a BLAS call sees. On an f32 pointwise layer, tiles planned on
the batched shape spilled just past 304 workgroups into a second round and ran 1.6-2.0x slower than the engine's pick;
on the layer's own GEMM the planner proposes 256x144 on 4x1 waves (one round). Prefer tiles
that keep 2 waves a SIMD unless the loop hides LDS latency itself. A proposed tile is a candidate to time.

**K-major operand in registers (`kmajor = "regs"`, gfx942).** gfx942 has no transposing LDS read, so a k-major LDS
tile is gathered with `ds_read_u16` (128 a K tile for a 128x256 tile on 2 waves, B K-major). hipBLASLt loads that
operand straight into registers instead. `kmajor = "regs"` does the same: the wave's columns are permuted (lane idx
holds columns tn x idx + j), so every K element of a lane's run is one 16-byte load of 8 columns at tn = 8, and the
MFMA operands are packed with `v_perm` (one per operand dword pair: 64 per K tile of 64 MFMAs, 1 per MFMA at tm = 2;
fewer per MFMA as tm grows). The same tile: 295 instructions a K tile against about 458 with the gather (AGPR accumulators),
no B LDS tile (LDS 20 KB against 52 KB), outputs identical bits. Use register prefetch 1: at depth 2 LLVM copied the
tile's registers each K tile (64 `v_mov_b64`). VERIFIED(compiler). Store the tile's rows as vectors: with one
element store per output the epilogue dominated (a 256x256 conv tile ran 2.2x slower than with vector stores).
Timed on gfx942 (MI325X), f16 and bf16 square GEMMs: 128x256 (2x1 waves) and 256x256 (4x1 waves, one stage) regs
tiles ran 1.17-1.30x the 128x128 K-major gather tile at 4096 and 8192, and 0.36-0.47x at 2048, where 64-128
workgroups leave most of the 304 CUs idle (the same large-tile cost as any big tile, not the register route). On an
f16 NCHW pointwise forward convolution layer of the large-GEMM class, the best regs tile (128x256, 2x2 waves, two
stages) ran 0.90x the engine's 256x256 VGPR gather tile, so it is a catalog candidate, not a default. 256x256 on 4x2
waves (one stage) ran 0.87x the 128x256 2x2 tile although each wave's tile, registers (126 VGPRs + 128 AGPRs),
occupancy (2 waves a SIMD) and LDS (18 KB) are the same. The difference is the workgroup: its 512 threads fill the CU
alone, and its single A stage needs two barriers a K tile across all 8 waves, where two 256-thread double-buffered
workgroups need one each and wait independently (model reasoning from the ISA, not profiled). Prefer two stages and
256-thread workgroups for regs tiles. VERIFIED(compiler; timing MI325X).
