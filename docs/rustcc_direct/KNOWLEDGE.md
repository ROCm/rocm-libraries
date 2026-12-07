# Direct code-object compiler on gfx950 conv: what we did, what worked, what did not, and how to continue (2026-12-07)

Audience: Vidya and the agents that will keep working on the `rocke-codeobj` crate. This is the knowledge transfer of about four
weeks of work (rustcc conv plan 12-01, gaps plan 12-03, compiler-edge plans 1-5, 12-04..12-07).
Convention: ratios are direct / COMGR on the same kernel unless stated (< 1 = direct faster). Only relative effects are given: no
absolute times, no kernel/row names. Lever names are code names and are stable. Crate changes are on
`users/jakpiase/rocke/gfx950-rustcc-on-vidya` (one commit on top of the `rust-compiler` tip, 12 files, +593/-38, every lever
env-gated and byte-identical off). The Python side (lift pass, lever plumbing, kernel opt-ins) lives on the long-lived
`gfx950-rustcc-gaps` branch because it needs the conv kernels and IR features that Vidya's tip does not have.

## 0. Summary in ten lines
1. Corpus: ~4100 conv rows (fp16/bf16, fwd/dgrad/wgrad, NHWC, MI355), 1585 distinct winner kernels ("labels"), each originally tuned with COMGR.
2. Coverage: with our DMA lift pass 92 % of labels (3929 of 4141 rows) compile under direct with no COMGR fallback; the rest are refused ops (rowstream, packed-bf16 atomic) or not buildable (winograd).
3. Whole corpus, plain direct, after all levers: gm 1.028 vs COMGR; vs the best shipped kernel per row: 10 % win / 50 % tie / 40 % lose.
4. Real compiler wins: tap1d address CSE (0.94 vs COMGR, the only change that shipped, 30 labels), packed-FMA pairing in depthwise spatial (0.75-0.9), `dmaprov` (flex families from 1.4-1.8x slower to ~1.05), `onetrip` + hoist (82 spillers -> 2, wgrad_tiled 2.8x -> 1.01x), `dsrdwin` (plain compv4 implicit 1.13x -> 1.00x of shipped).
5. Every one of those closes a defect. None makes direct beat COMGR on a big family. Where COMGR's code is already good, instruction-level work does not convert to time.
6. Instruction count is a bad proxy: -16 % static VALU gave GPU parity; hand-reordered or hand-patched streams gave 0 to -3.6 %.
7. What finds real wins: look for something broken (spills, a wait that is too strong, an occupancy cliff, a serialised loop), then confirm with a falsifier on real data before touching the crate.
8. Selection (choosing a different variant per shape) is worth about as much as the compiler work: a held-out-confirmed +2.5 % on wgrad double-buffer tiles, +5.6 % on spatial/smallk rows. Diluted over the families it is ~0.5 %.
9. Open correctness item: plain direct fwd (large tile) and dgrad compv4 kernels fail verify with NaN on ~1 launch in 8, nondeterministically, same binary and input. Not root-caused.
10. Remaining gap everywhere is plain code quality (+25-90 % VALU/SALU, extra waits, 2x live accumulators on flex), not structure. Do not expect another >3 % compiler win without a new idea.

## 1. Chronology of the work and what each step established
### 1.1 Coverage and first timing (rustcc conv plan, 12-01..12-02)
- Acceptance census: 993 of 1585 winner labels compile under strict direct; 511 refused (flex fwd/dgrad, rr, rowstream, pp, parts of tap1d/wgrad_tiled/implicit). Refusal reasons: result-bearing if_else, `ds_bpermute_b64`, global pointer offset, m0 DMA inline asm.
- DMA lift pass (Python): rewrites our inline-asm LDS DMA (m0 + `buffer_load ... lds`) into `tile.buffer_load_lds_async`. Raised compile coverage 993 -> 1460. None of the newly compiling labels beat COMGR; it is enabling work only.
- Cache identity: direct hsacos are stamped `compiler_identity("direct")` and `pinned_backend`; the sweep skips labels pinned to another backend. Needed to avoid mixed caches.
- Compile speed: direct is ~9x faster than COMGR on small kernels (10 ms vs 90 ms median); 129 labels cannot be compiled by COMGR in our tree at all (COMPILE_SOURCE_TO_BC error) but direct compiles them.
- Full timing (one representative per label, 1357 labels, verify on): 78 faster / 494 parity / 630 slower (>= 6 us rows). Flex fwd/dgrad 1.7-1.9x slower, wgrad_tiled 0 of 167 labels faster, depthwise/implicit about parity, fwd_smallk and depthwise_spatial ahead.

### 1.2 What paid off in the first phase
- **tap1d address CSE.** The kernels are straight-line unrolled; our builder rebuilt the lane-address chain before every DMA. Direct CSEs it so DMAs issue back to back: VALU -45 %, code -19 %, ratio ~0.94 over 41 labels. 30 labels switched to direct in our tree, verify 240/240. This is the only change that shipped (locally).
- **Packed FMA in depthwise spatial.** Direct pairs adjacent scalar f32 FMAs into `v_pk_fma_f32` after hoisting converts; COMGR uses `v_fma_mix_f32`. Dynamic VALU -27 %, ratio 0.75 on the 11x11 case. Per-instruction latency is identical, the win is issue-slot halving. About a sixth more VALU is left because pairs break at odd tap counts per row; pairing across taps would take it.
- The 5x5 spatial case also wins from full unroll (4/4 rows 0.88-0.94) at 4.8x code size.

### 1.3 Gaps plan (5 chosen rows where direct lost to MIOpen, 12-03..12-04)
Baseline was MIOpen, not hipconv. The plan took five rows (wgrad_tiled, smallc fwd, implicit wgrad 7x7, implicit dgrad stride 2, implicit wgrad 1x7) and asked whether compiler edits could beat both MIOpen and COMGR. Outcome: no row beat MIOpen from the compiler side. Useful by-products:
- **LDS spill slots above 64 KiB (`ldsspillbase`).** A spill lever for kernels with > 64 KB workgroup LDS: slots live above the LDS the kernel uses. Static: scratch dropped, GPU: a giant wgrad_tiled kernel halved its time with LDS-ordered-by-heat placement, but still 1.35-1.58x COMGR. Kept, default off, no row ships on it.
- **`u24mul`** (unsound measurement lever: divergent i32 multiplies as 24-bit): 100 -> 26 integer mul instructions, 0 time gain. Index-math VALU is not the limiter on those rows.
- **Wait/schedule control (`ldsbarfree`)** lets ALU cross an LDS-only barrier in the list scheduler: no row gained, slightly worse on one. Default off.
- **Depth-D register prefetch for the dgrad uniform-K loop (`ROCKE_DGRAD_PGR_DEPTH`).** Modulo-variable-expanded unroll x D of the pgr loop: stalls disappear (vmcnt(5/4/3)), VGPR 64 -> 76-80, -17 % vs COMGR on the stride-2 dgrad row. It is a per-shape opt-in (regresses neighbouring shapes by 1-3 %). It is env-only and not in the cache key.
- **Intra-workgroup K groups for dgrad (`ROCKE_DGRAD_KSPLIT=G`)**: G warp-grids per WG, fp32 reduction through LDS, no atomics, no extra kernel. -11.5 % vs the D2 loop (1.36x better than COMGR). Still short of MIOpen because of the staged-timing host overhead and a heavy sub-GEMM that sets the critical path.
- **Split-K for dgrad** (existing labels and a new `ROCKE_DGRAD_SK_UKD` twin): did not beat the non-split pgr form; the fp16 atomic dX epilogue eats what the shorter K loop saves.
- **Packed-FMA across taps** is not applicable to MFMA kernels (zero FP VALU FMAs).
- **smallc epilogue guarded stores (`ROCKE_SMALLC_BSTORE`)**: -50 instructions, ~0 time. The cost is the store/gather shape (8 B scattered stores), not the guards.
- **Two-stage (workspace + reduce) wgrad for the 1x7 row**: 2.4x faster than the shipped atomic sk128 path and 1.48x vs MIOpen, but that is a planner/selection pick, not a compiler change. Direct is 2 % slower than COMGR on it (index-math VALU).
- **Bandwidth calibration**: achievable read 6.6-6.8 TB/s, write 6.0-6.5 (needs many waves in flight), copy 6.1-6.3 TB/s; hipMemcpy D2D only 4.6-4.9. Earlier plans assumed 5.5. Roofline claims need the new numbers.
- **Measurement fact**: the staged harness inserts a wait kernel in every iteration; a naive first-start..last-end span is wrong. Staged time minus kernel sum is 0-3.5 us and scales with kernel count. Quote both.

### 1.4 Compiler-edge plans 1-3 (12-04..12-06)
- **Hand-patched waits/barriers on the HBM-bound wgrad row:** every variant (wait placement, barrier removal) was slower or equal and failed verify. That loop is HBM-stream bound (reads X+dY once, ~67 % of achievable bandwidth); wait placement and barrier count are not levers. A 19-knob free sweep (prefetch, q_groups, target_blocks, unfold, tiles) found nothing beyond noise; deeper prefetch was slower.
- **E2.1 register budget** (the biggest crate result before `dsrdwin`): the lift lowers a result-bearing `scf.if_else` as 0/1-trip loops. When the else side yields a constant plus outer values this makes two loops and the accumulators passed through stay live across the first one (≈2x live accumulator dwords); in deeply nested tails a 0/1-trip loop still has a back edge, so everything defined before it stays live around it. Fix, both env-gated: `ROCKE_DIRECT_LIFT_IFELSE_HOIST` (Python, hoists the constants) and lever `onetrip` (isel, an scf.for of at most one trip is a guarded body). Direct-only spillers 82 -> 2; wgrad_tiled 2.81x -> 1.008x COMGR; flex -17 % fwd, -10 % dgrad vs the old direct; depthwise unchanged. The principled fix is a native result-bearing If in the crate.
- **Generic register-prefetch rotation pass (`ROCKE_AUTOPIPE`, Python IR pass)**: rotates the loads of a plain K loop into a depth-D prologue/steady state. Equals the hand-written pgr form (ratio 0.97-1.00, VGPR equal) on dgrad and fwd; does not beat existing pgr labels, so its value is as a general tool. Not in the cache key.
- **`dmaprov`: DMA LDS provenance.** The flex kernels were 1.45-1.8x slower than COMGR with 385 `s_waitcnt` vs 106. Cause: the wait tracker followed the LDS address through trunc/zext/readfirstlane but lost it at an integer add, so the DMA got the "any" tag and every `ds_read` waited `vmcnt(0)` (101 vs 13 in the reference). With provenance kept: fwd_flex 1.80 -> 1.05, dgrad_flex 1.45 -> 1.11, 432/432 verify PASS; byte-identical off; 227 labels change. Follow-ups `dmaprovadd` (provenance through add-with-constant) and `ldsalign1k` (LDS allocations 1 KiB-aligned so neighbouring DMA ranges do not overlap) took fwd_flex cs 1.42 -> 1.045 and sw 1.83 -> 1.04 (263 rows gm 1.051); dgrad_flex stayed 1.07 (gate 1.05 missed).
- **Census of the 683 lever-changed labels** (hoist+onetrip+dmaprov): per-family gate met, 0 verify failures; the levers do nothing on 301 depthwise labels, so they should be scoped (`ROCKE_DIRECT_FAMILY_LEVERS=1` with per-family lever sets: scoped build == all-levers on 436/436, off byte-identical).
- **Whole-corpus join:** gm 1.028 vs COMGR; 10/50/40 % win/tie/lose vs best shipped.
- **Limiter analysis on the flex families:** big rows are MFMA-active 66-78 % (headroom thin, 3-7 % loss); a hand-schedule ceiling of 0 to -3.6 %; LDS reads identical in direct and COMGR; the gap is VALU/SALU/waits. Real-data ablations (zero operands cut MFMA power and give false -8 %!) showed LDS-read-volume bounds of only -2.6 / -5.3 % when done right.
- **wgrad LDS bank conflicts (37.5 % -> 0.3 % of reads):** only 1.4-2.2 % time. Epilogue: write-traffic and store-issue bound; `ds_bpermute` batching 1-3 %, ideal store pattern <= 1.1 %. Tail-bound rows are 3.7 % of the loss; grid-fill knobs were 1.2-4.5x slower; stream-K nets <= 4 %.

### 1.5 Compiler-edge plan 4 (12-06..12-07)
- Selection oracle: choosing the best existing variant per row alone takes direct to gm ~0.99-1.00 vs shipped; flex + wgrad + rr is 93 % of the loss.
- Table-driven taps / SGPR DMA addressing: ≤ 1 %. Flex barrier removal makes 4 of 5 rows slower (barriers order the ping-pong). Wgrad leading-barrier drop is -5 % on the largest wgrad row, but the legal LDS-double-buffered loop (`PGR_DB`) gave only +0.6 %: direct loses the two-atom `ds_read`/MFMA overlap in the unrolled body (and a buffer base above 64 KB adds address v_adds). Smaller wgrad tiles gained 3-10 % with `PGR_DB`.
- The `autopipe` pgr gain on plain implicit fwd/dgrad was real (-6 to -16 %) but equals the existing pgr labels.
- Knob pilot on 100 loss rows (419 variants): +1.3 % gm, below the +2 % gate; flex/tiled/rr (86 % of the loss mass) gain ≤ 0.6 %.

### 1.6 Compiler-edge plan 5 (12-07), the last round
- **E2 plain compv4 gap = occupancy cliff (win).** ISA diff of direct vs COMGR: loop instruction counts differ ~6 %, MFMA count identical, no spills, no LDS > 64 KB. The difference: direct issues all 16-24 `ds_read_b128` of the K tile before the first MFMA (64 distinct destination VGPRs); COMGR issues one K half (32 VGPRs) and reuses the registers. 150/156 VGPR vs 124 means 3 waves/SIMD instead of 4, i.e. one block per CU instead of two with 8-wave blocks and 64 KB LDS. This is the 1.28-1.4x.
  Fix `dsrdwin`: the post-RA list scheduler does not pick an LDS read while the read dwords in flight (not yet consumed by all readers in the block) would exceed a cap (default 32), unless nothing else is ready; tracked per unit through same-width copies. First version won big (VGPR -20..-26 %, 3-round gate rows -20..-27 %, 15-row sample gm -15 %) but regressed one row by 3.6 % where occupancy did not change. The occupancy gate in `schedule_with_facts` fixed that: schedule and allocate with and without the cap, keep the capped one only if it spills less, or the same and runs more waves per SIMD. Result: 28 of the 1357 labels change (not 377), all with fewer VGPRs; census gm -11.5 % vs off, 19/28 ≥ 3 % faster, 0 slower, direct/shipped on those labels 1.133 -> 1.004. Cost: compile time ×2 with the lever on.
- **E1 wgrad double-buffer overlap: no.** ISA hand patches with real data: interleaving global-load address math into the MFMA stream +1 % (slower); dropping all LDS waits -0.2 %; dropping barriers -4.7 %; both -4.9 % (≈ -1.7 % vs shipped). The loop does ~2.3 us per K tile against ~0.9 us of MFMA: memory-system and barrier bound, not schedule bound. A 3 % win over shipped needed ≈ -9 % over the double-buffered kernel.
- **E5 dw_mfma 5x5 tuple copies and in-loop constant remat: no.** Static census of 455 depthwise/wgrad-dw labels: on every dw_mfma label (52/52) 20-30 tuple-forming `v_mov` per iteration (dpp/perm results copied into consecutive VGPRs for MFMA operands, COMGR has 0) and 1.8 re-materialisations of the OOB sentinel with `v_cndmask_e64` on an SGPR pair; together 9-12 % of the loop. The existing single-block `licm` is a no-op because the loop is several blocks. Levers written: `licmx` (multi-block constant hoist), `cpcoal` (post-RA copy propagation into MFMA tuples and dead-copy removal), `cppair` (pre-RA pairing of the two copied taps into one aligned register). All three: -4.4 % and -2.3 % on the two gate rows (COMGR -5.3 / -3.2 %), all copies gone, 138 labels changed, gate (≥ 3 % on both) missed because the second row's whole COMGR gap is ~3 %. The family is ~0.1-0.2 % of corpus gm. Patch exists, not committed.
- **E3 selection rules, held-out confirmed.** Rule picked on round 1 over 115 rows, confirmed on 53 rows not used to pick (rounds 2-3 alternating order): wgrad `PGR_DB` on tiles ≤ 192: +2.5 % (n=33); spatial 11x11 and smallk 3x3 opt-in to direct: +5.6 % (n=17); D2 prefetch depth: +2.4 % (n=2 only). Dropped: fwd and dgrad pgr/PGR_DB rules (with `dsrdwin`, plain is the best direct form and still 1-6 % behind shipped), spatial 5x5 and one wgrad tile that did not hold out, nongrouped/halo opt-in (-2.2 %). 743 verify launches on picks all passed. The `PGR_DB` setting is a keyed spec/identity/label field (`pgrdbN`, in the hash only when non-zero).

## 2. Reusable findings (what to take away)
1. **Check the occupancy cliff first.** Before any instruction-level work compare VGPR count (and LDS/block) with the wave-count thresholds. A burst of reads in the list scheduler costs more than 100 extra instructions. A schedule change that spills the same but runs more waves wins; one that spills more or gains no waves loses, so any scheduler heuristic needs the same gate.
2. **Wait tracking precision matters more than wait placement.** `vmcnt(0)` after every barrier came from lost provenance of an LDS address, not from policy. Fix the analysis (provenance through trunc/zext/readfirstlane/add; aligned LDS allocations so KiB ranges do not overlap) before hand-moving waits.
3. **Live range doubling comes from lowering, not from the allocator.** Result-bearing if_else lowered to loops keeps accumulators live; AGPR banking, spill targets and wave caps were all red herrings (512-lane workgroups cap VGPR+AGPR at 256, and banking leaves no room). Measure pressure per program point (`ROCKE_DIRECT_DEBUG=pressure`).
4. **Instruction count does not predict time.** Static VALU -16 %, table-driven taps, descriptor setup, address math, epilogue length: all ≤ 1-3 %. A kernel that is HBM-stream, barrier or write bound ignores them. Only trust a change after a GPU A/B; only trust an ISA-count argument if the loop is issue bound.
5. **Hand-patch the ISA as a falsifier before writing a pass.** Byte-identical disassemble/reassemble kit + injection as an AOT artifact lets you test an upper bound in a day (it killed E1 and E5's expectation). Timing-only variants that give wrong results are fine as bounds, but never report them as results.
6. **Ablations must keep real data.** Removing MFMAs or loads with zero operands changes power and caching and gave a false -8 %. A stub MFMA of 2 adds was still slower than the MFMA in places; MFMA share on small loops is unmeasurable by ablation.
7. **COMGR is hard to beat where it is already good.** The families where direct wins (tap1d, spatial, smallk) are straight-line or VALU-bound and lose to COMGR's selection only in cheap, local ways. On big MFMA families direct reaches parity at best.
8. **Selection is worth as much as the compiler.** Per-shape-class variant picks (wgrad double-buffer on mid tiles, spatial/smallk to direct) pass held-out; whole-family switches never did. Always keep picks only if they hold on rows not used to pick them.
9. **Scope levers per family.** Most levers are byte-identical or neutral outside two or three families; a global default hides this and risks regressions. `ROCKE_DIRECT_FAMILY_LEVERS=1` plus a per-kernel lever list (`set_family_direct_levers`) is how we scoped them with no crate change.
10. **Everything env-gated, byte-identical off, checked on all 1357 labels** (compile the full label set off vs base, compare blob hashes; `cargo test`; `isa_tables.py check`). It kept every experiment revertible; the rule caught several accidental behaviour changes.

## 3. What is not done / how to continue (ordered by expected value)
1. Native result-bearing `If` in analysis/opt/isel (diamond with phi per result, no false loop edges). It makes `onetrip` and the Python hoist unnecessary and would help the flex families (still 1.1-1.8x COMGR with 385 vs 106 waits on the worst rows).
2. Make `dsrdwin` + its occupancy gate part of the default scheduling pipeline for gfx950 rather than a lever, with the same gate. Candidate generalisation: any list-scheduler heuristic should compare (spills, waves/SIMD) against the uncapped schedule.
3. Two-atom fragment prefetch across an unrolled K loop body in the list scheduler (read-ahead across MFMA groups bounded by VGPR budget) and folding a constant LDS buffer base into the instruction offset. This is what the legal double-buffered wgrad loop lacks (the hand-edited stream beats it by a few percent on the largest tile).
4. Extend packed-FMA pairing across taps in depthwise spatial (~1/6 less VALU), and run `licmx`/`cpcoal`/`cppair` through a census if dw_mfma ever matters (gates -4.4 / -2.3 %).
5. Key the remaining env-only knobs (`ROCKE_DGRAD_PGR_DEPTH`, `ROCKE_AUTOPIPE`, `ROCKE_DGRAD_KSPLIT`) in the cache identity before any of them goes into selection data.
6. Root-cause the NaN flake (see §5).
7. Selection data: wgrad `PGR_DB` for tiles ≤ 192 (except one compv4 tile), spatial 11x11, smallk 3x3 (+15 label entries). Not applied.

## 4. What failed and should not be retried (with the reason)
| idea | result | why |
|---|---|---|
| Instruction-count reductions (address/descriptor setup, table taps, epilogue shape) | ≤ 1-3 % | kernels are wait/memory/barrier bound |
| Hand-reordered schedules, wait/barrier moves | 0..-3.6 %, often wrong results | loop bound by memory system, not schedule |
| Lever sweeps (58 single levers on 24 + 95 labels, greedy combos, per-op scoping, 16 pass switches) | ±2 % | structural gap, not a missed pass |
| AGPR banking / `agpr_alloc` | byte-identical on spillers | 256 VGPR+AGPR cap at 512 lanes, 2x live accumulators |
| Manual DMA sync "skip wait" patch | parity only | superseded by `dmaprov` (the cause was provenance) |
| wgrad LDS bank conflict removal, epilogue bpermute batching | 1-3 % | not on the critical path |
| Stream-K / grid-fill knobs on tail rows | 1.2-4.5x slower | fp32 fixup eats the gain |
| Direct split-K dgrad | no gain over pgr | atomic dX epilogue |
| 19-knob sweep on the HBM-bound wgrad row | noise | HBM stream bound |
| Copy coalescing for dw_mfma | gate missed | family 0.1-0.2 % of corpus |
| `u24mul`, `ldsbarfree`, smallc buffer-store epilogue, dgrad linear-search sub-gemm | ~0 | not on the critical path |

## 5. Correctness warning: intermittent NaN on plain direct kernels
- Seen on plain direct fwd kernels with a large tile (3-4 of ~25 launches) and one plain dgrad compv4 kernel (1 of 10). Same binary, same inputs, nondeterministic: a race or hardware hazard, not a value bug. With `dsrdwin` on the same kernel it failed 0 of ~22 launches (does not prove it is masked; p ≈ 0.02 at the off rate). The shipped kernels never failed.
- One hypothesis rejected: a missing LDS WAR/RAW sync. Static inspection showed every LDS write phase is preceded by `lgkmcnt(0)` + barrier and every read phase follows one.
- Rule: verify every direct pick with ≥ 10 launches before trusting it (we did; 743 launches on picks passed). If direct kernels will be picked in production, spend time here first (repeat-verify on a loop, hazard check / ATT, compare instruction order around the epilogue barriers).

## 6. Method rules (these saved us repeatedly)
- AOT only. Compile on a CPU node into your own cache roots; the GPU only runs prebuilt binaries. Never share or overwrite another experiment's cache (an A/B run once overwrote 60 metas of a shared cache; backup restored).
- Stamp every direct artifact (`compiler_identity("direct")`, `pinned_backend`) and key every behaviour-changing knob in the label/identity hash, or caches silently mix.
- Falsifier first: hand-patch ISA or ablate with real data, get an upper bound in a day, then decide whether to write a pass. Stop an idea after two failed hypotheses.
- Gates: byte identity off over the full label set, `cargo test`, `isa_tables check`, verify on every GPU run (`gfx11.isa` is stale in the base; not ours).
- Timing: staged timing, alternate A/B order, 1 round for screening (rows 0.98-1.02 are parity), 3 rounds for a win claim, repeats on outliers; rows under ~6 us are host-floor dominated: report separately, never target them. Quote staged and kernel-span numbers.
- Selection rules: pick on round 1, confirm on rounds 2-3 on held-out rows; winner's curse is real at 1-3 % effect sizes. Count AOT labels, not the 1 % rule.
- Representative rows per label are extrapolated to the label's other rows only as indicative.
- Compiler version and clocks vary: same-session baselines (MIOpen re-measure moved rows ±5-19 % between sessions).

## 6b. Where things are
- Crate diff vs Vidya: branch `users/jakpiase/rocke/gfx950-rustcc-on-vidya` (compare against `users/vanantha/rocke/rust-compiler`).
- Full stack (crate + Python lift/lever plumbing + kernel opt-ins + selection hooks): branch `users/jakpiase/rocke/gfx950-rustcc-gaps` (local, not pushed).
- Reports and kits (local): `~/workspace/rustcc/gaps/LOG.md` (every experiment: tried / worked / failed / next), `gaps/edge{3,4,5}/*/REPORT.md`, `send_vidya/1_what_we_tested_and_results.md` (the full coverage/timing tables), `sub3/ASKS_for_Vidya_v2.md` (the compiler asks).

## 7. Asks (short form; full text in `ASKS_for_Vidya_v2.md`)
1. Native result-bearing `If` (report unsupported result-bearing if_else as UNSUPPORTED, not MALFORMED).
2. Occupancy-aware list scheduling (in-flight LDS reads gated on spills/waves).
3. Keep DMA LDS provenance through trunc/zext/readfirstlane/add; align LDS allocations for DMA ranges.
4. Read-ahead across MFMA groups in unrolled software-pipelined loops; fold LDS buffer base into the instruction offset.
5. Address-math CSE / strength reduction, but treat as code quality verified by time on a few rows (it has not turned into time for us).
6. Packed-FMA pairing across taps; tuple-copy coalescing and loop-invariant constant hoist.
7. Small ops: pack-of-uniform = uniform; packed-bf16 global atomic add; a "list all unsupported ops" mode.
