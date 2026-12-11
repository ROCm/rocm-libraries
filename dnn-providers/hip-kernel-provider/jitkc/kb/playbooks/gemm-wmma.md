# GEMM on gfx11 WMMA (gfx1151 first)

Read `kb/gpu/gfx1151.md` (WMMA lane maps, LDS banks, occupancy) and `optimization-loop.md` first.
Sources: internal optimization runbooks and a gfx1151 fused-convolution case study (internal prior art).
Citation: `LP` = Loom KB `device/rdna3/prefill.md`. Lessons measured on CDNA only are marked [CDNA].

## Where jitkc stood (2026-11-17, gfx1151)

The jitkc GEMM kernels measured here are no longer in the kernel trees; the numbers remain the reference for a WMMA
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

## Quantized / dequant GEMM

WMMA runs on the vector ALU, so dequantization serializes with it: measure VALU per WMMA in the inner loop
(`isa_stats.py`, loop `valu` / loop `matrix`). Taller tiles (m256) halve dequant per WMMA (+5-10%, LP).
Ablations on one such kernel: full 32 TFLOP/s; no LDS fragment reads 36; no staging 37-38; WMMA from registers
only 40-41: the overheads are latency, not bandwidth (LP).

## CDNA notes [CDNA]

MFMA wide-K atoms, AGPR accumulators, direct-to-LDS buffer loads, XCD-aware traversal and `iglp_opt`
interleaving apply on gfx942/gfx950 only; see `kb/gpu/gfx942.md`, `kb/gpu/gfx950.md`.
