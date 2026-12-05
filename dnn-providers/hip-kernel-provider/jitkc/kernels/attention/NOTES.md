# Attention family notes

Policy for this file: `kb/policy/notes.md`. Process: `kb/playbooks/optimization-loop.md`. No customer shapes:
shape classes only.

## Scope and members

- Operation: scaled dot-product attention forward (prefill).
- Member kernels:
  - `kernels/attention/fwd_prefill_flydsl/flydsl_sdpa_cdna.jitkcd.json`: FlyDSL's CDNA generic attention forward (prefill), a
    drop-in for FlyDSL's prebuilt objects (gfx90a, gfx942, gfx950). hipDNN engine `jitkc:flydsl_sdpa_cdna`,
    compiled at plan build. Origin and files: `kernels/attention/fwd_prefill_flydsl/README.md`.
- Targets: per kernel descriptor.
- KB pages relied on: `kb/playbooks/attention.md`, `kb/gpu/matrix-instructions.md`, `kb/gpu/<target>.md`,
  `kb/gpu/cdna-common.md`, `kb/gpu/cdna-profiling.md`, `kb/playbooks/optimization-loop.md`.
- Optimization-loop shape sets (gfx950): `kernels/attention/fwd_prefill_flydsl/optloop/gen_shapes.py`.
- Algorithm-level notes: each algorithm directory's `README.md` (origin, files, regeneration).

## Findings

- `flydsl_sdpa_cdna` prefill on gfx950 runs at the 1400 W socket limit with the clock near maximum (2.2-2.3 GHz) and
  the matrix pipe busy only ~30-40% of SIMD cycles: the binding limit is the loop's schedule (two waves per SIMD
  from one workgroup run the softmax in lockstep), not bandwidth or clock. Scope: gfx950, bf16/f16, d64-d256 prefill.
  VERIFIED(counters + power sampling). Evidence: journal 2026-11-28 "baseline against its ceilings", "backend
  interleave hint" (proxies).
- The shipped gfx950 set's block_m 64 was the largest single loss: block_m 128 (256 for non-causal d128) is 1.1-1.6x
  faster on 1k-16k prefill; block_m 64 stays best only for windows of about two key tiles. Scope: gfx950, d64/d128.
  VERIFIED(paired timing). Evidence: journal "Step 0", "Step 0 re-sweep after lpt".
- Causal prefill ends on a tail unless the longest query tiles are dispatched first (1.03-1.22x); under a window the
  reversal does not help. Scope: gfx950, causal, every head size. VERIFIED(paired timing). Evidence: journal "causal
  query tiles longest first".
- The gfx950 transposed V read and the b128 K read each need a layout derived from their lane-to-bank map (V rows an
  odd multiple of 16 dwords apart; K XORed in 16-byte chunks over 16 rows); together they removed nearly all LDS bank
  conflicts and bought 1.01-1.16x. Scope: gfx950, f16/bf16. VERIFIED(counters + paired timing). Evidence: journal
  "V tile laid out for the transposed read", "K tile XOR in 16-byte chunks".
- Lazy rescale with a wave vote is worth ~3% on every gfx950 prefill row (a second kernel after the KB's +2%). Scope:
  gfx950. VERIFIED(paired timing, repeated). Evidence: journal "lazy rescale with a wave vote".
- L2 locality (GQA groups on one XCD) raises the L2 hit rate from 10-63% to ~91% but buys ~1% once the tail is gone.
  Scope: gfx950. VERIFIED(counters + paired timing). Evidence: journal "GQA groups on one XCD". On gfx942 (MI325X)
  the same order raises L2 hit 73% -> 93% over longest-first and buys 1.7% geomean (up to 1.125x on short batched
  causal prefill): the L2 lever grows where L2 per unit of work is smaller. VERIFIED(counters + paired timing).
  Evidence: journal "gfx942: causal query tiles longest first, GQA groups per XCD".
- On gfx942 (MI325X) the d64/d128 objects run at the 1000 W cap (1.52-1.74 GHz) with the matrix pipe 40-51% busy;
  the shipped gfx942 instance set was already at the knob optimum (block_m 256 for d128: the 8-wave workgroup fits
  2 waves/SIMD, the 4-wave one does not). The gfx950 levers transfer where their mechanism exists on gfx942:
  longest-first order (1.07x), lazy rescale with a vote (1.031x, as on gfx950); the gfx950 LDS layouts do not (no
  transpose reads; gfx942's conflicts sit on the transposing V store, fixed by its own XOR, 1.32x at d256).
  VERIFIED(counters + power + paired timing). Evidence: journal gfx942 entries.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| block_m 128/256 (4-8 waves share each K/V tile) | L2 read requests per MFMA 4.0 -> 1.0 (causal d128 8k) | prefill >= 1k tokens, not short windows | `kernels/attention/fwd_prefill_flydsl/gen_catalog.py` `jitkc_extras` | shipped (gfx950 catalog) | `kb/playbooks/optimization-loop.md` §4; `kb/playbooks/attention.md` §2.10 |
| Transposed-read V layout (`v_lds` tr32) | LDS conflict cycles per MFMA 9 -> 3 (non-causal) | gfx950 HW_TR paths | `flydsl_sdpa_cdna.jitkc`, knob `v_lds` | shipped (default) | `kb/playbooks/attention.md` §2.2 |
| Longest query tiles first (`wg_order` lpt) | none; removes the launch tail | causal without a window | knob `wg_order` (auto = lpt on gfx950) | shipped (gfx950 default; gfx942 inside kvlpt) | `kb/playbooks/attention.md` §2.1 |
| GQA group per XCD (`wg_order` kvxcd, kvlpt) | memory read requests per MFMA 1.01 -> 0.07 (gfx950); HBM read requests per MFMA 0.22 -> 0.05 over lpt (gfx942) | GQA; short batched causal prefill (1.14x gfx950, 1.125x gfx942); 8 XCDs | knob `wg_order` (auto = kvlpt on gfx942) | shipped (gfx942 default); opt-in on gfx950 | `kb/playbooks/attention.md` §2.1; `std/grid.lua` |
| Lazy rescale with a wave vote | VALU per MFMA 6.8 -> 5.5 (gfx950), 4.1 -> 3.6 (gfx942), causal d128 | gfx950 HW_TR paths and gfx942 16-bit paths without a bias | knob `lazy_rescale` | shipped (default) | `kb/playbooks/attention.md` §1.6 |
| Transposed V store with a bank XOR (`vt_lds` xor) | conflict cycles per MFMA 7.5 -> 0.5 (d256), 1.75 -> 0.25 (f16 d128); d256 64 b16 stores -> 16 paired b32 per tile | gfx942 16-bit, V width 64-256 | knob `vt_lds` | shipped (gfx942 default) | `kb/gpu/gfx942.md` LDS; `kb/playbooks/attention.md` §2.5 |
| d256 causal at block_m 256 (8 waves, 2 per SIMD) | ~32 VGPRs spilled; 2 waves/SIMD instead of 1 | gfx942 d256 causal without a window | `gen_catalog.py` `jitkc_extras_gfx942` | shipped (gfx942 catalog) | `kb/playbooks/optimization-loop.md` §4 |
| Register prefetch of every K chunk (gfx942 d256) | +32 registers; vmcnt(0) waits 5 -> 3 | - | not implemented (reverted) | rejected (journal "gfx942 d256: register prefetch of every K chunk") | `kb/playbooks/attention.md` §2.5 |
| K XOR in 16-byte chunks (`k_lds` x16) | conflict cycles per MFMA 8 -> 2 (d64), 2 -> 0 (causal d128) | gfx950 power-of-two widths | knob `k_lds` | shipped (default) | `kb/gpu/cdna-common.md` LDS layout |
| Backend interleave hint (iglp) | no ISA change | - | not implemented (removed) | rejected (journal "backend interleave hint") | `kb/playbooks/attention.md` §2.4 |
| Software-pipelined QK(n+1) under softmax(n) | +32 VGPRs for a second score tile; needs K three to four tiles deep | the softmax-free proxy bounds it at <= 1.2x | not implemented | under evaluation (next structural candidate) | `kb/playbooks/attention.md` §2.4 (mechanism); model reasoning |

## Decision journal

### 2026-11-25  flydsl_sdpa_cdna as a hipDNN JIT engine on gfx950                       [keep]
- Hypothesis:   the jitkc build of FlyDSL's generic prefill kernel, compiled at plan build, times the same as
                FlyDSL's prebuilt object on gfx950, because both are the same algorithm, tile and schedule
- Source:       `kernels/attention/fwd_prefill_flydsl/README.md` (the port's ABI and bit-for-bit comparison)
- Bound:        compute (MFMA); the d128 shapes run at 420-680 TFLOP/s
- Scope:        gfx950 (MI355X); bf16; FlyDSL's gfx950 instance set; LLM prefill classes: d128 GQA causal and
                non-causal, 2k-16k tokens; d64 MHA causal sliding window, 4k-16k tokens
- Before:       prebuilt FlyDSL engine `hipkernel:flydsl_sdpa_cdna`, hipDNN autotune with a fresh cache, kernel
                median (dnn-benchmarking), two passes with the engine order reversed
- Change:       the kernel moved from the ported FlyDSL kernels to this family with byte-identical code objects (812 catalog
                variants on gfx90a, gfx942, gfx950); hipDNN serves it as `jitkc:flydsl_sdpa_cdna`
- After:        FlyDSL time / jitkc time per shape 0.975-1.039, geomean 1.013, each shape within 1% between
                the passes. Autotune picks the same instance for both engines (23 of 24 shape runs; the other is a
                tie). Per winning instance the ISA has the same MFMA, LDS, global-load, exp, permlane and barrier
                counts; FlyDSL's objects carry about twice the scalar instructions. The one instance where
                jitkc is 2% slower (d256 Q/K-mask bucket, causal) allocates 322 VGPRs and 66 AGPRs against
                FlyDSL's 355 VGPRs, one wave per SIMD in both. JIT compile at plan build: 96-205 ms per instance
                (median 148 ms); all 248 gfx950 variants compile (median 163 ms, max 529 ms). Correctness on the
                quick and standard SDPA forward bundles: 0 failures on either engine; the jitkc engine
                declines the 193 graphs that need FlyDSL's prebuilt helper kernels (head-dim padding, RNG dump)
- Decision:     keep: timing parity with the prebuilt objects, within the codegen differences above
- Follow-ups:   gfx942 (MI325X) run; ship the engine's descriptors through the provider's packaging, so UHD can
                train it; serve head-dim padding and the RNG dump with jitkc kernels
- KB used:      none

### 2026-11-28  gfx950 flydsl_sdpa_cdna: baseline against its ceilings                  [keep]
- Hypothesis:   (measurement entry) the shipped gfx950 instances of `flydsl_sdpa_cdna` sit far below the matrix
                ceiling on LLM prefill, and the gap is not memory bandwidth
- Source:       `kb/playbooks/optimization-loop.md` §2-§3; `kb/gpu/cdna-profiling.md` "Power and clock"
- Bound:        power-capped. The kernel draws 1380-1400 W (the 1400 W socket limit) at 2.2-2.3 GHz while the
                matrix pipe is busy ~28-36% of SIMD cycles; HBM traffic is <5% of the time
- Scope:        gfx950 (MI355X); bf16 and f16; tuning set: 17 prefill rows from public configs (Llama-3.1 8B/70B,
                Qwen3 8B/32B, Mistral-7B window 4096, gpt-oss d64 full and window 128, Gemma-3-12B d256 full and
                window 1024; 1k-16k tokens, batch 1 and 4, causal and non-causal); held-out: 7 rows of other
                models and lengths (`kernels/attention/fwd_prefill_flydsl/optloop/gen_shapes.py`)
- Before:       baseline = the catalog instance hipDNN autotune picks for the class (block_m 64 for d64/d128, block_m
                128 waves_per_eu 1 for d256). 280-720 effective TFLOP/s (causal pairs counted), geomean ~590.
                Ceilings: nominal bf16 2517 TFLOP/s (256 CUs x 4096 flop/clk x 2.4 GHz); register-only
                `32x32x16` bf16 loop (`kb/gpu/probes/mfma_peak`, 4 waves/SIMD) 1824 TFLOP/s at 1.79 GHz and
                1289 W, 2 waves/SIMD only 1576 at 1.92 GHz (issue-limited with 8 chains); `16x16x32` 2114
                TFLOP/s at 2.09 GHz. The kernel reaches 30-40% of the `32x32x16` loop's rate. Memory floor: Q, K,
                V, O once is 1-3% of the time (8 TB/s).
                Counters (one launch, rocprofv3; Llama-70B-class causal 8k, block_m 64): VALU 7.3 per MFMA, LDS
                1.5 per MFMA with 2.7 bank-conflict cycles per LDS instruction, L2 read requests 4.0 per MFMA at
                26% L2 hit (the DMA K/V loads), wait 17% of wave cycles. Non-causal 8k: VALU 9.8, LDS 2.0 per MFMA
                with 6 conflict cycles each, L2 hit 89%, wait 27%. Resources: d128 causal (DMA path) 256 VGPR,
                d128 non-causal 220 VGPR, both 2 waves/SIMD; d256 329 VGPR + 73 AGPR, 1 wave/SIMD
- Change:       none (A/A: the same object against itself, paired, 0.992-1.005 per row)
- After:        -
- Decision:     keep as the baseline record; the levers are energy per MFMA (VALU, LDS conflicts, L2 misses) and
                latency, not bandwidth
- Follow-ups:   Step 0 sweep; LDS conflict and L2 locality hypotheses
- KB used:      `kb/gpu/gfx950.md` (Power and clocks, MFMA, LDS), `kb/gpu/cdna-profiling.md`, `kb/playbooks/attention.md`
                §1 (regime). KB gaps: no register-only MFMA probe existed (built one); the gfx950 ceiling row covers
                `16x16x32` only, while this kernel uses `32x32x16`, whose loop is power- or di/dt-limited at a lower
                clock and needs 4 waves/SIMD to saturate; the `sdpa_fwd` op's flops formula counts masked pairs
                (causal TFLOP/s reads 2x high); `kb/tools/jitkc_lds.py` has no gfx950 model (64 banks, transpose
                reads); `isa_stats.py` reports `ds_read_b64_tr_b16` as a b16 load

### 2026-11-28  gfx950 Step 0: block_m 128/256 and the staged-path knobs                 [keep]
- Hypothesis:   the shipped gfx950 set (block_m 64 only for d64/d128) leaves the K/V tile shared by 2 waves; 4 or 8
                waves per workgroup share each staged K/V tile, cutting global loads, LDS writes and L2 requests per
                MFMA by 2-4x, which a power-capped kernel turns into clock and time
- Source:       `kb/playbooks/optimization-loop.md` §4 (Step 0: sweep existing knobs); `kb/playbooks/attention.md`
                §2.10 (prefer block_m 256 for long D128 prefill)
- Bound:        power-capped (entry above); L2 read requests 4.0 per MFMA at block_m 64
- Scope:        gfx950; bf16, f16; d64, d128, d256; the tuning set
- Before:       baseline entry above
- Change:       knob sweep on all 17 rows, paired against the shipped object (`tools/jitkc_sweep.py`): block_m
                {128, 256}, waves_per_eu {1, 3}, k_pipe 1, kv_align 64, path n32, then joint block_m x k_pipe x
                kv_align. Kept: `jitkc_extras()` in `gen_catalog.py` adds 30 gfx950 instances (block_m 128/256 for
                d64/d128, k_pipe on the staged paths, kv_align 64 non-causal)
- After:        best variant per row 1.01-1.66x, geomean 1.217x over the shipped object (the per-row best is in
                the catalog now). By class: causal d128 long (Hq 64, 8k-16k) block_m 256, 1.38-1.66x; causal d128
                Hq 32 and windowed block_m 128, 1.17-1.31x; non-causal d128 block_m 256 + k_pipe + kv_align 64,
                1.29-1.40x; d64 block_m 128 + k_pipe 1.11-1.21x; d256 k_pipe 1.17x (block_m 128 kept); gpt-oss
                window 128 stays at block_m 64 (block_m 256 0.52x). Counters (causal 8k, block_m 256): L2 read
                requests 4.0 -> 1.03 per MFMA, MFMA busy ~28% -> ~36% of SIMD cycles. waves_per_eu: no effect
                (f16 d128 causal 0.90x); path n32: 0.87-0.96x; k_pipe and kv_align: no effect on the causal d128
                DMA path (not applied there). Pinning one config (block_m 128 + k_pipe + kv_align) gives 1.188x
                geomean with a 0.89x worst row. Paired-round noise: A/A within +-0.8% in a process; the same
                variant repeated in another process moved up to 3.5% on the 16k row
- Decision:     keep: the largest gap was one wrong knob, as §4 warns. Rule (one arch): short window (<= 2 key
                tiles) block_m 64; causal d128 with Hq x Sq >= 512k rows block_m 256, else 128; non-causal d128 block_m
                256; d64 block_m 128; k_pipe on every staged path
- Follow-ups:   derive block_m in a planner instead of autotune (knob economy); re-sweep after each structural
                change; SGPR spill (10 SGPRs, 36 B scratch) on the kv_align 0 non-causal block_m 128 objects with this
                LLVM (also in the descriptor default: the golden budget fails on the base tree)
- KB used:      `kb/playbooks/optimization-loop.md` §4, "Knob economy"; `kb/playbooks/attention.md` §2.10. KB gap: §2.10's
                rule is for another kernel's block_m semantics (rows per workgroup with a different wave layout); it
                pointed the right way but its thresholds did not transfer

### 2026-11-28  gfx950: V tile laid out for the transposed read (v_lds tr32)             [keep]
- Hypothesis:   the PV operand read (`ds_read_b64_tr_b16`) has 32 lanes cover 4 key rows x 32 columns, 16 dwords per
                row. FlyDSL's staged V rows are D+4 elements apart (2 dwords mod the 64-bank period), so the 4 rows
                overlap on 10 of their 16 banks (up to 4-way); the DMA path XORs 16-element chunks by k_row & 3, so
                rows 0/1 and 2/3 hit the same 16 dwords (2-way). Rows an odd multiple of 16 dwords apart (staged:
                pad 32 elements; DMA: XOR 32-element chunks) make the read conflict-free and cut LDS wait
- Source:       `kb/playbooks/attention.md` §2.2 (pad K and V first; the transposed V read needs its own, larger
                pad); `kb/gpu/gfx950.md` LDS (64 banks, b64/b128 period 64 dwords; 32-element V pad on another
                kernel); model reasoning for the lane-to-bank map (above)
- Bound:        power-capped / LDS: non-causal 8k (block_m 256): 9 conflict cycles per MFMA (4.1 per LDS instruction),
                LDS wait 28% of wave cycles
- Scope:        gfx950; f16, bf16; every HW_TR path (gfx942 and f32 paths unchanged)
- Before:       Step 0 configuration per row (journal entry above)
- Change:       knob `v_lds` (default `tr32`; `flydsl` keeps FlyDSL's layout). Compiler: V store b64 -> b128 on the
                staged path (rows now 16-byte aligned), LDS +3.5 KB; DMA path same instruction counts, XOR shift 4 -> 5
- After:        bit-identical O and LSE to the old layout on all 17 rows; CPU f64 reference passes on 10 class
                shapes (tails, windows, f16). Paired: non-causal d128 1.067x / 1.083x, d256 causal 1.135x and window
                1.162x, every other row 0.997-1.008x; tuning-set geomean 1.028x. Counters: non-causal conflict cycles
                9 -> 3 per MFMA, LDS wait 28% -> 14%; causal DMA path 4 -> 2 per MFMA with LDS wait 5% (no time
                change: not on its critical path); d64 9 -> 8 (its conflicts are on the K reads: rows of 64 elements
                XOR only 4 chunks, 4-way for 16 lanes)
- Decision:     keep, default on: the mechanism is confirmed where LDS wait was large and the change is free elsewhere
- Follow-ups:   d64 K-read swizzle; the d128 K swizzle is 2-way for 16-lane b128 groups (8 chunks of 32 B per row)
- KB used:      `kb/playbooks/attention.md` §2.2; `kb/gpu/gfx950.md` LDS; `kb/gpu/cdna-common.md` (conflict rate vs
                cycles). KB gaps: the KB gives the 32-element pad as another kernel's number, not the lane-to-bank rule
                behind it (rows an odd multiple of 16 dwords apart for a 4-row transposed read), so it does not say
                which XOR a DMA-staged tile needs; no gfx950 LDS predictor (`jitkc_lds.py` covers gfx90a and gfx1151)

### 2026-11-28  gfx950: causal query tiles longest first (wg_order lpt)                  [keep]
- Hypothesis:   FlyDSL's grid runs (batch, query tile, head) with the query tile ascending, so a causal launch
                dispatches its longest tiles last and ends on a tail where most CUs idle; dispatching the longest
                tiles first (longest-processing-time order) shortens the tail
- Source:       `kb/playbooks/attention.md` §2.1 ("causal work is balanced ... by longest-first order"); model
                reasoning: a greedy list-scheduling simulation of the tuning rows' tile costs predicted 1.05-1.15x for
                the full causal rows and nothing for windowed and non-causal rows
- Bound:        launch tail (scheduling), measured as idle CU time; the power-capped body is unchanged
- Scope:        gfx950; causal without a window; every head size and dtype
- Before:       Step 0 + v_lds tr32 configuration per row
- Change:       knob `wg_order` (`auto` default = `lpt` on gfx950, FlyDSL's order elsewhere): reversed query-tile index
                when causal and the launch has no window (a runtime check on window_lo). Compiler: prologue only
                (+16 SALU), loop unchanged
- After:        paired, outputs bit-identical, CPU f64 reference passes: full causal rows 1.026-1.222x (d256 1.22x,
                d128 Hq 32-64 at 8k-16k 1.10-1.12x, batch-4 rows 1.03-1.07x, d64 1.04-1.06x), windowed and non-causal
                rows 1.000-1.010x; tuning-set geomean 1.055x. Counters (Llama-70B-class causal 8k, block_m 256): busy
                active cycles per XCD -8.5%, MFMA busy 36% -> 40%, and L2 hit 10% -> 63% (concurrent workgroups now
                start together on equally long tiles and read the same K/V). Applied under a window the reversal
                measured 0.96-0.99x, which the tail model does not explain (the window equalizes the tiles); hence
                the runtime gate
- Decision:     keep: the tail mechanism is confirmed (gain where the per-tile work varies, none where it does not)
- Follow-ups:   the windowed slowdown under reversal is unexplained; on gfx942 the same tail argument applies (304 CUs)
                but it was not measured, so `auto` keeps FlyDSL's order there
- KB used:      `kb/playbooks/attention.md` §2.1; `kb/gpu/cdna-common.md` (round-robin XCD dealing)

### 2026-11-28  gfx950: GQA groups on one XCD (wg_order kvxcd, kvlpt)                     [park]
- Hypothesis:   FlyDSL's head-innermost grid deals the query heads that share a KV head to 8 different XCDs (round-
                robin by workgroup id), so every XCD's L2 holds every KV head's K/V and misses (L2 hit 10-26% on causal
                rows); dealing each (batch, KV head) group to one XCD lets its query heads share K/V in L2, cutting
                MALL/HBM requests, which a power-capped kernel turns into clock
- Source:       `kb/playbooks/attention.md` §2.1 (KV-head-major order, L2 hit 57% -> 93% on another kernel);
                `kb/gpu/gfx950.md` Memory (remap workgroup ids for L2 reuse); `std/grid.lua` `xcd_remap`
- Bound:        power-capped; L2 read requests 1.03 per MFMA, all but 10% going past L2 (causal 8k, block_m 256)
- Scope:        gfx950; f16, bf16; every head size
- Before:       as the lpt entry
- Change:       `wg_order` values `kvxcd` (chunked XCD remap; work ordered batch, KV head, query tile alternating long/
                short, head in group) and `kvlpt` (lpt's time order with group % 8 picking the XCD; launches whose
                batch x KV heads is not a multiple of 8 fall back to lpt)
- After:        mechanism confirmed in counters: L2 hit 10% -> 91% (kvxcd), memory read requests per MFMA 1.01 -> 0.07;
                d256 23% -> 93%. Time: kvxcd geomean 1.026x over FlyDSL's order (0.85x on d256, whose pairing order
                ends on a long tile; lpt alone was 1.22x there); kvlpt over lpt geomean 1.011x, 0.989-1.136x (the
                batch-4 1k-token causal row 1.136x, gpt-oss window-128 1.03x, everything else within +-2.5%)
- Decision:     park (opt-in values): fewer misses do not buy time once lpt has raised the L2 hit to ~63%; the remaining
                bound is in the loop body, not in memory traffic. Fails the admission gate (<5% on the set)
- Follow-ups:   re-test on gfx942, where the KB measured a GEMM XCD remap at +7-12%; short batched causal prefill (the
                1.14x row) as a dispatcher case
- KB used:      `kb/playbooks/attention.md` §2.1; `kb/gpu/cdna-common.md` Caches; `kb/gpu/gfx950.md` Memory. KB gap: the
                KB states the L2 lever's evidence as hit rates, not as the time it bought on a kernel already at a
                high hit rate; no guidance on combining an L2-locality order with a load-balancing order

### 2026-11-28  gfx950: Step 0 re-sweep after lpt (block_m)                              [keep]
- Hypothesis:   the block_m optimum moves once the tail is gone (runbook: re-sweep after every structural change)
- Source:       `kb/playbooks/optimization-loop.md` §4
- Bound:        as the lpt entry
- Scope:        gfx950; the tuning set
- Before:       the lpt configuration (block_m 256 for long causal d128)
- Change:       block_m {64, 128, 256} on every row, paired
- After:        causal d128: block_m 128 now ties 256 at 8k-16k (0.99-1.01x) and wins at batch 4, 4k by 1.085x; every other
                row keeps its Step 0 value (block_m 64 0.70-0.95x except the window-128 row, 1.007x)
- Decision:     keep: causal d128 rows take block_m 128 (one value for the class; knob economy). Catalog unchanged
                (block_m 256 stays for autotune)
- Follow-ups:   a planner rule instead of autotune for block_m
- KB used:      `kb/playbooks/optimization-loop.md` §4

### 2026-11-28  gfx950: backend interleave hint at the KV loop top (iglp)                 [drop]
- Hypothesis:   `iglp_opt` lets the backend fill the softmax VALU stretch with MFMAs (more MFMA busy)
- Source:       `kb/playbooks/attention.md` §2.4; `kb/gpu/gfx950.md` Compiler notes
- Bound:        schedule: MFMA busy ~40% at 2.2-2.3 GHz (near max clock while at the power cap)
- Scope:        gfx950; causal d128 (DMA path)
- Before:       lpt configuration; loop ISA: per 64-key sub-tile a ~130-instruction softmax stretch (32 v_exp, 32
                v_fma, 16 v_max3 in one chain, 32 adds) with no MFMA, PV MFMAs interleaved with the O-rescale muls
- Change:       knob `iglp` (iglp_opt 0 or 1 at the loop top)
- After:        compiler gate failed: the MFMA gap profile is identical for -1/0/1 (no MFMA is independent of the
                softmax inside one sub-tile, and the loop's barriers, branches and sched fences split the regions).
                Not timed (runbook §6)
- Decision:     drop: no mechanism appears in the ISA
- Follow-ups:   the window can only be filled by independent work: the next sub-tile's QK (software pipelining) or
                another wave's MFMAs (both waves on a SIMD come from the same workgroup at block_m 256 and run the
                softmax in lockstep). Ablation proxies (scratch copy, `probe` knob, all 64 MFMAs kept per the ISA): no
                softmax math 1.21-1.23x, QK K packs not read from LDS 1.05-1.10x, PV V packs not read from LDS
                1.03-1.07x (causal and non-causal d128 8k); the first proxy version lost 16 MFMAs to CSE and read 1.28x
- KB used:      `kb/playbooks/attention.md` §2.4; `kb/playbooks/optimization-loop.md` §3 (proxies), §6. KB gap: the
                proxy recipe names load-free and cache-resident proxies; a softmax-free proxy for attention, and the
                CSE trap when two operands become equal, are not described

### 2026-11-28  gfx950: lazy rescale with a wave vote (lazy_rescale)                      [keep]
- Hypothesis:   the O rescale (64 multiplies per lane per 64-key sub-tile, interleaved with the PV MFMAs) and the
                exponent clamp run every tile though the running max rarely grows after the first tiles; keeping the
                anchor until some lane's max grows by more than 8 (log2 units), decided by a wave vote so the skip is a
                uniform branch, removes that VALU from the MFMA window
- Source:       `kb/playbooks/attention.md` §1.6 (lazy rescale, threshold 8, wave vote; +2% on gfx950 dense prefill,
                one arch) and §2.9
- Bound:        schedule/VALU: the softmax-free proxy (entry above) bounds the whole softmax at 1.21-1.23x; the rescale is
                about a quarter of its VALU
- Scope:        gfx950 transposed-read paths without a bias (f16, bf16; every head size); other paths unchanged
- Before:       lpt + re-sweep configuration
- Change:       knob `lazy_rescale` (default 1). The anchor update `m_new = keep ? m_run : max(...)` with
                `keep = ballot((m_new - m_run) c > 8) == 0` (no fast flags: the first tile has m_run = -inf); P is the
                unclamped exp2 (it reaches 2^8); the O rescale sits in an if with results. Compiler: +2 branches, the
                rescale muls moved into the re-anchor block, 13 more SGPRs, VGPRs unchanged
- After:        CPU f64 reference passes on the 10 class shapes with the same error; paired over the tuning set every row
                1.010-1.059x, geomean 1.031x; repeated in two more processes on 6 rows, each within 0.2% of the first
                (non-causal 1.056x, causal d128 1.02-1.04x, d64 1.033x, d256 1.028x)
- Decision:     keep, default on: a consistent 3% on every row is above the paired noise (A/A +-0.8%); it replicates the
                KB's single-arch number
- Follow-ups:   no test forces a mid-loop re-anchor with a nonzero correction (jitkc-tools run's seeded inputs re-anchor only on
                the first tile); a structured-input case (scores growing along the keys) belongs in the kernel's test
- KB used:      `kb/playbooks/attention.md` §1.6, §2.9; `kb/playbooks/optimization-loop.md` §7 (repeat to confirm a
                small claim). KB gap: §1.8 warns about -inf under fast math; it does not say that a wave-vote anchor test
                must be written without fast flags because its first evaluation is (finite - (-inf))

### 2026-11-28  gfx950: head_dim 64 at 4 waves per SIMD (waves_per_eu 4)                 [drop]
- Hypothesis:   d64 objects run 3 waves/SIMD (133-141 VGPRs); capping registers at 128 gives 4 waves/SIMD, which the
                register-only probe shows lifts `32x32x16` issue from ~78% (2 waves) toward ~99% (4 waves)
- Source:       `kb/playbooks/attention.md` §2.10 (waves_per_eu on a VGPR-limited body); the mfma_peak probe (baseline
                entry)
- Bound:        latency / MFMA issue
- Scope:        gfx950; d64 rows (gpt-oss class)
- Before:       lazy rescale configuration
- Change:       waves_per_eu domain extended to 4 (scratch). Compiler: block_m 128 with k_pipe 0 fits in 125 VGPRs
                (occupancy 4, no spill); with k_pipe 1, 128 VGPRs and one spilled VGPR; block_m 64 spills 19
- After:        d64 rows 0.999-1.006x (k_pipe 0) and 1.016-1.021x (k_pipe 1, one spill); window-128 row 0.57x with the
                spilling block_m 64 object; d128 controls unchanged
- Decision:     drop: occupancy is not the d64 limiter (a third wave already hides what a fourth would); the domain
                change was reverted
- Follow-ups:   none
- KB used:      `kb/playbooks/attention.md` §2.10, §2.11 ("compiler flag and hint sweeps on a structurally limited
                kernel: under 1%", confirmed)

### 2026-11-28  gfx950: K tile XOR in 16-byte chunks (k_lds x16)                         [keep]
- Hypothesis:   the QK K read (`ds_read_b128`, 16 lanes = 16 key rows per 256-byte bank period) meets FlyDSL's XOR in
                32-byte chunks by row & 7 (d128) or row & 3 (d64): only 8 or 4 distinct positions for 16 rows, so 2-way
                (d128) and 4-way (d64) conflicts. XOR in 16-byte chunks by (row / rows-per-256 B) & 15 gives 16
                distinct positions
- Source:       `kb/gpu/cdna-common.md` LDS layout (async-copy source swizzle: "with 16-byte chunks, store chunk c of
                row r at LDS chunk c ^ (r mod chunks_per_row)"); `kb/playbooks/attention.md` §2.2; `kb/gpu/gfx950.md`
                LDS (b128 period 64 dwords); the QK-read-free proxy (iglp entry) bounds K reads at 1.05-1.10x
- Bound:        LDS: after v_lds tr32, conflict cycles per MFMA 2 (causal d128), 3 (non-causal), 8 (d64)
- Scope:        gfx950 power-of-two head sizes, one K chunk, no runtime width (DMA and staged paths)
- Before:       lazy rescale configuration
- Change:       knob `k_lds` (default `x16`; `flydsl` keeps the 32-byte XOR); staged stores split into two 16-byte stores
                at their own XOR positions (the 32-byte store was two b128 writes already). Compiler: instruction counts
                within +-5, VGPRs unchanged (d256 +2 arch VGPRs inside its 256 budget)
- After:        conflict cycles per MFMA 2 -> 0 (causal d128), 3 -> 1 (non-causal), 8 -> 2 (d64); outputs bit-identical,
                CPU f64 reference passes; paired, every row 1.003-1.027x, geomean 1.012x; repeated twice on 4 rows: d64
                1.027-1.031x, non-causal 1.019-1.023x, causal d128 1.009-1.010x
- Decision:     keep, default on: confirmed mechanism and a free change; small outside d64
- Follow-ups:   promote the "16 lanes x 16 B per b128 period" rule to `kb/gpu/gfx950.md` once a second kernel shows it
- KB used:      `kb/gpu/cdna-common.md` LDS layout; `kb/gpu/gfx950.md` LDS; `kb/playbooks/attention.md` §2.2. KB gap: the
                KB has the 16-byte-chunk swizzle rule but no statement of how many lanes a gfx950 b128 read serves per
                bank period, which decides the XOR's period (row & 15 vs row & 7)

### 2026-11-28  gfx950 milestone: tuning and held-out sets against the shipped objects     [keep]
- Hypothesis:   (milestone) the kept rounds (Step 0 instances, v_lds tr32, lpt, lazy rescale, k_lds x16) generalize to
                held-out models and lengths chosen before tuning, with the Step 0 rule picking their knobs
- Source:       `kb/playbooks/optimization-loop.md` §7 (the full cohort), §11 (stop reasons)
- Bound:        power-capped again: the final kernel runs at the 1400 W limit at ~2.03 GHz (2.29 GHz before), MFMA busy
                45% of SIMD cycles, L2 read requests 1.82 per MFMA at block_m 128 (70% hit), no LDS bank conflicts,
                VALU 5.5 per MFMA (Llama-70B-class causal 8k)
- Scope:        gfx950; bf16, f16; 17 tuning rows, 7 held-out rows (Qwen2.5-7B GQA 7, Llama-3.2-3B, Phi-3-medium
                non-causal, gpt-oss-20b f16, Gemma-3-4B d256 batch 4, Mistral-7B window f16, Llama-70B batch 2 2k)
- Before:       the shipped objects (catalog instance per class, FlyDSL's layouts and order)
- Change:       none (measurement): paired rounds in two processes per row, differential check against the shipped
                object, CPU f64 reference on four full-size held-out rows
- After:        tuning set geomean 1.388x (1.024x gpt-oss window 128 to 1.815x Qwen3-32B-class 16k); large-work rows 1.51-
                1.82x; held-out geomean 1.401x (1.210x Mistral window f16 to 1.537x Gemma-3-4B); 520-720 -> 800-1000
                effective TFLOP/s on d128; the two processes agree within 1.4% on every row; differences from the
                shipped object <= 2e-3 (lazy rescale changes rounding; tolerance 2.5e-2); CPU reference passes
- Decision:     keep; stop the loop here. Stop reason: six rounds after Step 0, the last two each recovered 1-3%; the
                remaining gap to the `32x32x16` register-only ceiling (1824 TFLOP/s, ~1.9x) sits in the loop structure
                (two waves per SIMD, softmax serialized with the MFMAs, dependent MFMA chains), which §13 sends to an
                algorithm change, bounded by the softmax-free proxy at <= ~1.2x, plus energy per MFMA now that the clock is
                power-capped
- Follow-ups:   software-pipelined QK(n+1) under softmax(n) on the DMA path (estimate first: VGPRs, K buffers); block_m
                256 again under the new power cap (half the L2 requests per MFMA); non-causal on the DMA path; the
                gfx942 and gfx1151 runs
- KB used:      `kb/playbooks/optimization-loop.md` §7, §11, §13; `kb/gpu/gfx950.md` Power and clocks

### 2026-11-28  gfx942 (MI325X) flydsl_sdpa_cdna: baseline against its ceilings             [keep]
- Hypothesis:   (measurement entry) on gfx942 the shipped objects sit far below the power-capped matrix ceiling on
                LLM prefill, and the gap is not memory bandwidth; the gfx950 leg's levers apply only where their
                mechanism exists on gfx942
- Source:       `kb/playbooks/optimization-loop.md` §2-§3; `kb/gpu/cdna-profiling.md` "Power and clock";
                `kb/gpu/gfx942.md` "Power and clocks"; this file's gfx950 entries
- Bound:        power-capped. The d64/d128 objects draw 1000 W (the MI325X board limit) at 1.52-1.72 GHz with the
                matrix pipe busy 40-48% of SIMD cycles; HBM traffic is a few % of the time. d256 is not capped
                (890 W, 2.0 GHz) and runs the matrix pipe 20% of the time: latency and LDS (below)
- Scope:        gfx942 (MI325X, 304 CUs); bf16 and f16; the gfx950 leg's 17 tuning and 7 held-out rows
                (`kernels/attention/fwd_prefill_flydsl/optloop/gen_shapes.py`; gfx942 specs `optloop/942/`,
                `gen_shapes_942.py`); TheRock nightly 10.3.0a20261127 (LLVM 24)
- Before:       baseline = the shipped objects (the tree before the gfx950 leg) with hipDNN autotune emulated: every
                gfx942 catalog instance of the row's class timed paired against the class's priority-100 instance,
                the fastest kept. Winners: causal d128 block_m 256 (1.10-1.43x over the priority-100 block_m 128
                kv_gpfetch 0 object), non-causal d128 block_m 256 kv_align 64 (1.25-1.36x), d64 block_m 128
                waves_per_eu 3 (block_m 64 for the window-128 row, 1.045x), d256 block_m 128 k_chunk 128
                kv_gpfetch 0 (block_m 64 0.51-0.62x). The branch head with gfx942 defaults builds the same loop
                (per-loop instruction counts identical; prologue scheduling differs) and times 0.997-1.002x.
                Effective TFLOP/s (causal pairs counted): d128 346-516 (geomean ~440), d64 410-425 (window 128:
                132), d256 226-252. Ceilings: nominal 1307 TFLOP/s (304 CUs x 2048 flop/clk x 2.1 GHz); the
                register-only bf16 loop (`kb/gpu/probes/mfma_peak`, 8 chains) at the 1000 W cap: `32x32x8` (this
                kernel's atom) ~900 TFLOP/s at 1.52 GHz, 1 or 2 waves/SIMD alike (95% of peak at that clock);
                `16x16x16` 975-990 TFLOP/s at 1.68 GHz. So d128 runs at ~50% of its power-capped ceiling, d256
                at ~27%. Counters (rocprofv3, one launch): causal d128 8k (block_m 256): VALU 4.1 per MFMA, LDS
                1.09 per MFMA, 1.0 bank-conflict cycles per MFMA, L2 read requests 0.78 per MFMA at 43% L2 hit,
                MFMA busy 45%, wait 34%; non-causal d128: L2 hit 85%, MFMA busy 48%, wait 41%; d64 causal 8k:
                VALU 7.3, L2 requests 1.53 per MFMA, MFMA busy 43%; d256 causal 8k: LDS conflict cycles 7.5 per
                MFMA (3.2 per LDS cycle), L2 hit 18%, MFMA busy 20%; f16 d128: conflict cycles 1.75 per MFMA.
                Resources: d128 block_m 256 237-250 VGPRs, 2 waves/SIMD from one workgroup (the block_m 128
                objects need 257-260 registers: 1 wave/SIMD); d64 146-152 VGPRs, 3 waves/SIMD; d256 256 VGPRs +
                82-147 AGPRs, 1 wave/SIMD
- Change:       none (A/A of the class reference against itself: 0.993-1.003 per row)
- After:        -
- Decision:     keep as the baseline record. The shipped gfx942 set already has the gfx950 leg's Step 0 lesson
                (block_m 256 instances); the levers left are the launch tail (causal), the d256 path's exposed
                K loads and LDS conflicts, energy per MFMA, and the lockstep schedule (two waves per SIMD from one
                workgroup, both hitting the same barriers)
- Follow-ups:   transfer tests of the gfx950 levers; Step 0 re-sweep; d256 latency
- KB used:      `kb/gpu/gfx942.md` (Products, Power and clocks, LDS), `kb/gpu/cdna-profiling.md`,
                `kb/playbooks/attention.md` §1-§2. KB gaps: `gfx942.md` gives the MI325X register-only `16x16x16`
                loop as ~1182 TFLOP/s at ~1.98 GHz and 977 W; on this node and nightly it holds 1.68 GHz at
                1000 W (~985 TFLOP/s), and no `32x32x8` ceiling was recorded; `jitkc_counters.py` defaults to
                MI355X SIMD counts (pass `--simds 1216` on MI325X); the probe's README nwg example oversubscribes
                when VGPRs cap occupancy at 3 (nwg 4 x CUs at 134 VGPRs ran a second wave of workgroups)

### 2026-11-28  gfx942 Step 0: existing knobs on the shipped choices                       [drop]
- Hypothesis:   as on gfx950, one wrong knob may hide a large gap: block_m, kv_gpfetch, k_pipe and waves_per_eu
                re-swept on every tuning row against the shipped choice
- Source:       `kb/playbooks/optimization-loop.md` §4; this file "gfx950 Step 0"
- Bound:        as the baseline entry
- Scope:        gfx942; the 17 tuning rows
- Before:       baseline entry (shipped choice per row)
- Change:       paired variants on the head tree: block_m {64, 128, 256}, kv_gpfetch {0, 1}, kv_gpfetch 0 + k_pipe 1,
                waves_per_eu 1
- After:        geomeans over the 17 rows: block_m 64 0.53x, 128 0.84x, 256 0.96x (d128 rows already 256);
                kv_gpfetch 0 0.99x, with k_pipe 1.005x (d128 causal +1-2%, non-causal 0.96x without k_pipe);
                kv_gpfetch 1 1.004x (d256 1.038-1.044x: only the first K chunk is prefetched); waves_per_eu 1
                1.001x. d256 block_m 256 1.048x on the full-causal row, 0.97x under a window
- Decision:     drop: the shipped choices are within 2% of every knob's best on d64/d128; on gfx942 the gfx950 Step 0
                gap (block_m 64) does not exist because FlyDSL's gfx942 set ships block_m 256. The d256 gains point at
                its K loads (round below), not at a knob value
- Follow-ups:   d256 K prefetch for both chunks
- KB used:      `kb/playbooks/optimization-loop.md` §4, "Knob economy"

### 2026-11-28  gfx942: causal query tiles longest first, GQA groups per XCD (wg_order kvlpt)  [keep]
- Hypothesis:   (transfer of the gfx950 lpt and kvlpt entries) a causal launch on gfx942 also ends on a tail of
                short tiles in FlyDSL's ascending order, so dispatching the longest query tiles first shortens it;
                and on top, dealing each (batch, KV head) group to one XCD lets its query heads share K/V in that
                XCD's 4 MB L2, which the gfx950 leg measured at ~1% there and the KB's GEMM XCD remap measured at
                +7-12% on gfx942
- Source:       this file, "gfx950: causal query tiles longest first" and "gfx950: GQA groups on one XCD";
                `kb/playbooks/attention.md` §2.1; `kb/gpu/gfx942.md` Memory (chunked XCD remap, +7-12% on GEMM)
- Bound:        launch tail, then power-capped: L2 hit 43% and 0.50 HBM read requests per MFMA on causal d128 8k
                (baseline entry), energy that the 1000 W cap turns into clock
- Scope:        gfx942 (MI325X, 8 XCDs); every head size and dtype; lpt reverses only causal launches without a
                window; kvlpt needs batch x KV heads % 8 == 0 (other launches take lpt's mapping)
- Before:       baseline entry (FlyDSL's order on gfx942)
- Change:       `wg_order` `auto` = `kvlpt` on gfx942 (gfx950 keeps lpt; other targets FlyDSL's order). No kernel code
                change: the values exist since the gfx950 leg. Compiler: prologue only
- After:        paired against the shipped objects, 17 tuning rows: lpt geomean 1.071x (full causal 1.04-1.20x: d256
                1.198x, d128 Hq 32-64 8k-16k 1.09-1.19x, batch-4 1.05-1.09x, d64 1.04-1.14x; windowed and non-causal
                0.996-1.004x); kvxcd 1.029x (d256 0.81x: its pairing order ends on a long tile, as on gfx950); kvlpt
                1.089x (1.006-1.205x). kvlpt paired directly against lpt: geomean 1.017x, 0.994-1.125x (short batched
                causal 1.125x, batch-4 and windowed rows 1.007-1.03x, the rest within +-0.7%), A/A 0.996-1.002x;
                outputs bit-identical. Counters (causal d128 8k): L2 hit 43% (FlyDSL's order) -> 73% (lpt) -> 93%
                (kvlpt), HBM read requests per MFMA 0.50 -> 0.22 -> 0.05; short batched causal (1k): L2 hit 71% -> 81%,
                MFMA busy 22% -> 26%
- Decision:     keep, kvlpt as the gfx942 default: the tail mechanism transfers unchanged (gain where per-tile work
                varies, none under a window), and unlike gfx950 the L2 lever adds a measurable 1-12% on gfx942 rows
                whose lpt order still leaves L2 misses (short and batched launches). Transfer: gfx950 lpt -> gfx942
                transfers; gfx950 kvlpt (parked) -> transfers on gfx942 with a larger effect (smaller L2 per XCD per
                CU of work: 4 MB for 38 CUs)
- Follow-ups:   MI300A has 6 XCDs: kvlpt's `& 7` dealing does not co-locate groups there (it degrades to an lpt-like
                order); the XCD count is not known at compile time for gfx942, so an MI300A run is needed before
                relying on it. gfx1151: no XCDs; the order knob does not apply (kernel is CDNA-only)
- KB used:      `kb/playbooks/attention.md` §2.1; `kb/gpu/gfx942.md` Memory, Products; `kb/gpu/cdna-common.md` Caches.
                KB gap: the KB's GEMM remap evidence does not say how much of it is L2 hit rate vs time on an already
                tail-balanced kernel; no statement of which gfx942 products deal workgroups to 8 vs 6 XCDs at run time

### 2026-11-28  gfx942: lazy rescale with a wave vote (lazy_rescale on the gfx942 paths)       [keep]
- Hypothesis:   (transfer of the gfx950 entry) the O rescale (64 multiplies per lane per 64-key tile at d128) and the
                probability clamp run every tile though the running max rarely grows after the first tiles;
                skipping them on a wave-uniform vote removes VALU, which a power-capped kernel turns into clock and
                a lockstep schedule (two waves per SIMD in one workgroup) into shorter softmax phases
- Source:       this file, "gfx950: lazy rescale with a wave vote"; `kb/playbooks/attention.md` §1.6 (+2% on gfx950
                with a vote, flat on gfx942 without one), §2.9
- Bound:        power-capped / schedule: VALU 4.1 per MFMA, MFMA busy 45-48% at the 1000 W cap (baseline entry)
- Scope:        gfx942 16-bit paths without a bias: the staged path (f16) and the fused bf16 product
                (gemm2_gpfetch_fused); every head size; f32 and gfx90a unchanged
- Before:       the kvlpt configuration (entry above), lazy_rescale 0 on gfx942 (the knob had no gfx942 effect)
- Change:       the gfx950 mechanism on the gfx942 paths: the staged path's per-chunk rescales (FlyDSL's mod 10) and
                the fused product's up-front rescale of chunks 1.. move into the re-anchor branch with chunk 0's
                (`rescale_unless`, shared with the gfx950 path). Compiler (bf16 d128 block_m 256): +2 branches,
                VALU -17 static (the clamp), VGPRs unchanged (250, 2 waves/SIMD); lazy_rescale 0 builds the old
                object byte for byte
- After:        paired over the 17 tuning rows: geomean 1.031x, 0.995-1.051x (causal d128 1.04-1.05x, non-causal
                1.01-1.03x, d64 1.034x, d256 1.01-1.03x, f16 1.02x; the window-128 row 0.995x: ~2 tiles per query
                tile leave nothing to skip). Counters (causal d128 8k): VALU per MFMA 4.09 -> 3.57, MFMA busy
                47.7% -> 51.2%, clock 1736 -> 1721 MHz at 1000 W, kernel 2181 -> 2084 us. CPU f64 reference passes on
                28 class shapes (bf16/f16, d64/d128/d256, causal/window/non-causal, tails), also with q and k
                uniform in [-4, 4] so that scores grow past the threshold after the first tile (max error 5.4e-3
                bf16, 6.6e-4 f16 against tolerance); differences from the eager object <= 2e-3
- Decision:     keep, default on: the same +3% the mechanism gave on gfx950 (1.031x there too); the KB's "flat on
                gfx942" was the branch-free form. Transfer: gfx950 -> gfx942 transfers unchanged; gfx1151 has its
                own lazy rescale (knob dead there per §3)
- Follow-ups:   the wide-input check relies on model reasoning that the max grows by > 8 (log2) mid-loop (score sd
                ~7.7 log2 units at d128); a forced re-anchor test belongs in the kernel's GPU test
- KB used:      `kb/playbooks/attention.md` §1.6, §2.9; `kb/playbooks/optimization-loop.md` §7

### 2026-11-28  gfx942 d256: register prefetch of every K chunk (k_pipe with k_chunk)        [drop]
- Hypothesis:   the gfx942 d256 objects (k_chunk 128, kv_gpfetch 0, 1 wave/SIMD) load each K chunk synchronously,
                twice per tile (global load, wait, LDS store, barrier) with no other wave to hide it; MFMA busy 20%
                and the clock near maximum (890 W) say latency, not power. Prefetching both chunks of the next tile
                into registers removes the exposed loads
- Source:       `kb/playbooks/attention.md` §2.5 (gfx942: buffering by occupancy, register prefetch); Step 0 above
                (kv_gpfetch 1, which prefetches only the first chunk, 1.04x); model reasoning: two exposed
                ~1-2k-cycle loads per ~4k MFMA cycles per tile
- Bound:        latency (d256 baseline counters)
- Scope:        gfx942 d256 (k_chunk 128) causal and windowed rows
- Before:       kvlpt + lazy configuration
- Change:       k_pipe extended to K_CHUNKS > 1 on gfx942 (scratch): chunk kc's next-tile loads issued right after its
                current registers are stored. Compiler: +32 AGPR-backed registers (still 1 wave/SIMD), vmcnt(0)
                waits 5 -> 3
- After:        0.973-1.010x on the three d256 rows (geomean 0.990x)
- Decision:     drop (code reverted): the exposed K loads are not what binds d256; its counter outlier is the LDS
                (7.5 bank-conflict cycles per MFMA), taken up in the next entry
- Follow-ups:   the V store layout
- KB used:      `kb/playbooks/attention.md` §2.5; `kb/playbooks/optimization-loop.md` §9 (classify before acting:
                this round acted on reasoning where the counters pointed elsewhere)

### 2026-11-28  gfx942: transposed V tile through the permuting store with a bank XOR (vt_lds xor)  [keep]
- Hypothesis:   on gfx942 (no transpose reads) V is stored transposed. FlyDSL's layout (rows of 64 keys + 2, 33
                dwords apart) puts a store's column groups c on bank 16 (c & 1) + key pair: with TPR_V column
                groups per row the permuting store (bf16, one width class) conflicts TPR_V / 2 ways (4-way at d128),
                and the other widths and f16 store element by element (64 b16 stores per lane per tile at d256, all
                32 lanes of a store on 2 banks). Taking the permuting store at every width 64-256 and XORing row d's
                keys by ((d >> 5) << (log2(32 / TPR_V) + 1)) lifts c >> 1 above the key-pair bits: 32 lanes, 32
                banks. The PV read's XOR is a constant per 32-row chunk, so it folds into the read's offsets
- Source:       counters (gfx942 baseline entry: d256 7.5 conflict cycles per MFMA, f16 d128 1.75, bf16 d128 1.0);
                `kb/gpu/cdna-common.md` LDS layout (XOR at 64 KB; a staging loader permutes on the store);
                `kb/playbooks/attention.md` §2.5 (store-side V transpose on gfx942); `kb/gpu/gfx942.md` LDS (32 banks,
                period 32 dwords); model reasoning for the lane-to-bank map (above)
- Bound:        LDS on d256 (MFMA busy 23%, below the power cap); power-capped elsewhere (conflict cycles are energy
                and LDS-pipe time)
- Scope:        gfx942 16-bit, every V width 64-256 (f16 at width 64 keeps FlyDSL's element store when half the
                threads would store: its conflicts are 2-way there and the idle waves cost balance, 0.98x measured);
                gfx950, f32 and gfx90a unchanged
- Before:       kvlpt + lazy configuration
- Change:       knob `vt_lds` (default `xor`; `flydsl` keeps FlyDSL's layout and stores). Compiler: d256 64 b16 stores
                -> 16 paired b32 stores per lane per tile, f16 d128 32 -> 8; bf16 d128 the same stores at XORed rows
                (+2 VALU); LDS bytes and the PV reads unchanged; VGPRs <= 250 at block_m 256 (2 waves/SIMD kept)
- After:        paired, outputs bit-identical, CPU f64 reference passes on 28 class shapes: d256 1.318-1.329x, bf16
                causal d128 1.020-1.026x, f16 d128 1.021x (two processes), non-causal and d64 0.998-1.008x; tuning-set
                geomean 1.046x. Counters: d256 conflict cycles per MFMA 7.5 -> 0.5, LDS instructions per MFMA 1.55 ->
                1.17, MFMA busy 23.5% -> 31.5%, wait 35% -> 24%; f16 d128 1.75 -> 0.25 conflict cycles, LDS per MFMA
                1.28 -> 1.09; bf16 d128 1.0 -> 0.25
- Decision:     keep, default on: the predicted conflict removal shows in the counters, and the time follows where LDS
                bound (d256) and stays free elsewhere. Transfer: the gfx950 V-layout entry's mechanism-level method
                (derive the layout from the lane-to-bank map of the instruction that touches it) transfers; its layout
                does not (gfx950's conflict sat on the transposed read; gfx942's on the transposing store). gfx1151:
                no V transpose through LDS in this kernel (CDNA-only)
- Follow-ups:   the K tile (pad 4 + XOR by row & 7) measured near conflict-free (0.25 cycles per MFMA left in total);
                promote the 33-dword-stride store rule once a second kernel shows it
- KB used:      `kb/gpu/cdna-common.md` LDS layout; `kb/gpu/gfx942.md` LDS; `kb/playbooks/attention.md` §2.5. KB gap: the
                KB says gfx942's store-side transpose buys "fewer and wider LDS instructions, not fewer bank
                conflicts", but gives no lane-to-bank rule for it; `kb/tools/jitkc_lds.py` has no gfx942 model (gfx90a's
                bank count matches, so the conflict here was derived by hand)

### 2026-11-28  gfx942 Step 0 re-sweep after the structural rounds: d256 at block_m 256        [keep]
- Hypothesis:   knob optima move after structural changes (runbook): with the d256 V store conflict-free and the
                tail gone, d256's block_m 256 (1.048x in Step 0) may now pay more, and other rows' choices may move
- Source:       `kb/playbooks/optimization-loop.md` §4 (re-sweep after every structural change); this file, gfx942
                Step 0 and "gfx950: Step 0 re-sweep after lpt"
- Bound:        d256: LDS/latency after vt_lds xor (MFMA busy 31.5%, 1 wave/SIMD at block_m 128)
- Scope:        gfx942; the 17 tuning rows
- Before:       kvlpt + lazy + vt_lds xor (the defaults), shipped block_m per row
- Change:       the Step 0 variants again: block_m {64, 128, 256}, kv_gpfetch {0, 1}, kv_gpfetch 0 + k_pipe 1,
                waves_per_eu 1
- After:        d256 full causal block_m 256 1.140x (Step 0: 1.048x), under a window 0.88x; every d64/d128/f16 row keeps
                its choice (best alternative <= 1.011x; kv_gpfetch 0 now 0.93-0.98x on d128, where it was 1.01x before
                the defaults changed). The d256 block_m 256 object runs 2 waves/SIMD (8-wave workgroup) with ~32 VGPRs
                spilled (128-144 B scratch) and is still faster: the second wave hides more than the spill costs
- Decision:     keep: gfx942 catalog extras `jitkc_sdpa_cdna_{bf16,f16}_d256_causal1_bm256_gpf0_kc128` (`gen_catalog.py`
                `jitkc_extras_gfx942`); autotune keeps block_m 128 under a window. Rule (one arch): d256 causal without a
                window block_m 256
- Follow-ups:   a d256 block_m 256 build without the spill (Q re-read per K step, as FlyDSL does past 256, frees 64
                VGPRs); d256 non-causal not measured (no tuning row)
- KB used:      `kb/playbooks/optimization-loop.md` §4; `kb/gpu/gfx942.md` Registers and occupancy

### 2026-11-28  gfx942 milestone: tuning and held-out sets against the shipped objects            [keep]
- Hypothesis:   (milestone) the kept gfx942 rounds (kvlpt order, lazy rescale, vt_lds xor, d256 block_m 256)
                generalize to the held-out models and lengths, with the d256 rule picking that row's block_m
- Source:       `kb/playbooks/optimization-loop.md` §7, §11, §13
- Bound:        power-capped everywhere now: d128 1000 W at 1.69-1.72 GHz, MFMA busy 48-53%; d256 1000 W at 1.82 GHz
                (890 W before), MFMA busy 31%; d64 1000 W at 1.54 GHz, MFMA busy 51%. L2 hit 90-97%, HBM read
                requests per MFMA 0.03-0.10, LDS conflict cycles <= 0.25 per MFMA, VALU 3.6 per MFMA (d128)
- Scope:        gfx942 (MI325X); bf16, f16; 17 tuning and 7 held-out rows (`optloop/942/milestone_*.json`,
                `gen_shapes_942.py`)
- Before:       the shipped objects with autotune emulated (baseline entry), compiled from the tree before the
                gfx950 leg
- Change:       none (measurement): paired rounds in two processes per row, differential check against the shipped
                object, CPU f64 reference on four full-size held-out rows
- After:        tuning set geomean 1.190x (1.031x gpt-oss window 128 to 1.829x Gemma-3-12B-class d256 8k); large-work
                rows 1.15-1.28x (Qwen3-32B-class 16k 1.21-1.23x, Llama-3.1-8B-class 16k 1.27-1.28x); held-out geomean
                1.254x (1.023x Phi-3-medium non-causal to 1.771x Gemma-3-4B d256 batch 4); effective TFLOP/s d128
                346-516 -> 410-572, d256 226-252 -> 309-460; the two processes agree within 1.9% on every row;
                differences from the shipped object <= 2e-3 (lazy rescale changes rounding); CPU reference passes
                (max error 3.0e-3)
- Decision:     keep; stop the loop here. Stop reason: six rounds after the baseline (four kept, one dropped, one
                re-sweep), the round budget; the knob re-sweep moved only d256. The remaining gap to the `32x32x8`
                register-only ceiling (~900 TFLOP/s; d128 at ~60%, d256 ~50%) sits in the loop structure: two waves
                per SIMD from one workgroup hit the same barriers, so softmax and MFMA phases run in lockstep (MFMA
                busy ~50% at a clock above the ceiling loop's). Admission estimate for the structural candidate
                (§13): a ping-pong schedule (half the waves a phase behind) or software-pipelined QK(n+1) under
                softmax(n) could lift MFMA busy toward ~65-70%; under the cap ~60% of a cycle reduction becomes time
                (`kb/gpu/gfx942.md`), so ~1.15-1.25x at best, which passes the 5% gate but is an algorithm change:
                ping-pong needs K and V double-buffered (67.6 KB with FlyDSL's pads > 64 KB: pads dropped for XOR
                layouts), pipelining needs 32 more VGPRs (only at 1 wave/SIMD, block_m 128)
- Follow-ups:   the structural candidate above (estimate per candidate first, `kb/playbooks/optimization-loop.md`
                §13); d256 block_m 256 without the spill; MI300A (6 XCDs) check of kvlpt; gfx950 re-check is not
                needed (every gfx950 object is byte-identical to the gfx950 leg's)
- KB used:      `kb/playbooks/optimization-loop.md` §7, §11, §13; `kb/gpu/gfx942.md` Power and clocks. Transfer
                summary (gfx950 leg -> gfx942): Step 0 block_m: the lesson was already in FlyDSL's gfx942 set (no gain);
                lpt: transfers (1.07x); kvlpt (parked on gfx950): transfers with a larger effect (+1.7%, up to 12.5%);
                lazy rescale with a vote: transfers unchanged (1.031x); v_lds tr32 and k_lds x16: do not transfer (no
                transpose read, no b128 K read; ISA unchanged on gfx942), the method does (vt_lds xor, 1.32x on d256);
                iglp, d64 at 4 waves: not re-tested (dropped on gfx950 for mechanisms absent on gfx942 too)

### 2026-12-04  flydsl_sdpa_cdna built in a wrap scope when jitkc made nsw the default         [keep]
- Hypothesis:   jitkc's new default (i32 / i64 add, sub, mul and neg carry LLVM `nsw`, as clang gives C's `int`)
                changes this port's ISA, which FlyDSL's MLIR lowering (arith ops without overflow flags) does not
                produce; building the kernel in `jitkc.ir_flags("wrap", ...)` keeps the port's code objects
- Source:       `kb/language/reference.md` (`jitkc.ir_flags`), `docs/design.md` (IR defaults follow clang's HIP
                compile)
- Bound:        not measured (codegen identity only)
- Scope:        every target and knob vector of the descriptor; checked at the descriptor defaults on gfx90a,
                gfx942 and gfx950
- Before:       under the default nsw the gfx942 object changed: 1847 -> 1831 instructions (-7 VALU, -9 SALU),
                280 -> 282 VGPRs, 24 -> 26 AGPRs (one wave per SIMD either way)
- Change:       the whole kernel is built in a wrap scope (outside the existing nocontract scope)
- After:        the gfx90a, gfx942 and gfx950 code objects are byte-identical to the ones built before nsw became
                the default
- Decision:     keep: FlyDSL parity is this engine's purpose, and the nsw form saved 16 instructions at the cost of
                4 registers with no measurement behind it. Revisit with a matched timing if FlyDSL itself adopts
                overflow flags
- Follow-ups:   none
- KB used:      `kb/language/pitfalls.md` row 39
