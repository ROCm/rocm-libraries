# AICK-2733 spike result: dual wave-group schedule for gfx950 D128 prefill

Result file (qualifying name: carries relative numbers with provenance). Written 2026-12-16 03:38 CET
from a clock read; harness and prototype at branch commit a39321ada54 on top of develop 8ba084824eb.

## 1. Scope and provenance

- Device: gfx950, 256 CUs, one node, one GPU, 0.59 GPU hours (one allocation).
- Compiler: torch-bundled COMGR, LLVM 22, `ROCKE_LLVM_FLAVOR=llvm22`, `ROCKE_BACKEND=python` (recorded in the
  `env` record of every raw file).
- Every rocKE arm is a dispatch-factory spec (`tuning_spec_with_knobs` / `attention_tuning_spec`) launched
  through the production launchers (`run_unified_attention_torch` with an explicit tuning spec,
  `run_attention_dense_torch`, `dispatch_attention(...).bind_torch(...).launch()` for paged dense). Every timed
  launch's output is gated against an fp32 causal reference (max_abs <= 4e-2, rel_l2 <= 1e-2). No arm failed
  the gate in any round.
- Comparators: FlyDSL 0.3.0 (wheel plus `kernels/` at tag v0.3.0) in the same process; FlyDSL 0.4.2 (wheel plus
  `kernels/` at its version-bump commit) in a second process on the same node with the same rocKE arms;
  AOTriton flash SDPA (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`). FlyDSL runs its native paged path at block 64.
- Files: `go_criteria.md`, `static_step0.csv`, `isa_placement.txt`, `step0_raw.jsonl`, `flydsl042_raw.jsonl`,
  `step0_summary.md` (all tables and the mechanical rule outcomes), harness `common.py`, `static_step0.py`,
  `step0_sweep.py`, `isa_placement.py`, `proto_ab.py`, `summarize.py`.

## 2. Go criteria (PROPOSED, not confirmed by the epic owner tonight)

Verbatim in `go_criteria.md`. Pinned point: gfx950, bf16, batch 1, Hq 128, Hkv 8, D 128, Sq = Skv = 8192,
bottom-right causal (the selection-policy mask). GO needs all of: (1) >= 0.90 x FlyDSL at the pinned point,
same process and node (fallback >= 980 TF/s only if FlyDSL cannot run); (2) zero VGPR/AGPR spill and no
scratch; (3) bitwise identical over 20 runs plus the fp32 gate over a KV sweep with odd tile counts and tails;
(4) the dual wave-group change alone >= 5 % faster than the best Step-0 configuration of the same body.

## 3. Step 0 (raw-flag sweep, numeric gate on)

Swept: 157 variants screened at S = 8192 (S0-a one lever at a time around the production 2D pick: 28; S0-b
cartesian product of the D256 knob set on the production geometry: 71; S0-c tile x waves/EU x wave-count pass
around the top 3 knob sets: 45; S0-d dense bodies and their levers: 13). 3 refused at spec build (t1xb with the
K single buffer, t4xb without it, narrow nw8 with interleave: LDS over budget). 28 compile with VGPR spill:
27 are 2D points that stack softmax interleave mode 2 with the phase split and/or `use_q_direct_reg` (4-5
VGPRs), 1 is P without the interleave hint (10 VGPRs). 0 gate failures. Finals: 7 interleaved rounds at
S = 8192, 5 at S = 4096.

Variants are deduplicated by the launcher cache key, not `kernel_name()`: the 2D `kernel_name()` omits
`waves_per_eu` and the K-LDS pad (`kq_lds_pad_halves`), so a name-based dedupe silently dropped the
waves/EU and pad points in a first attempt (caught before any number was kept). The launcher cache key is
field-complete, so launches were never aliased; name-keyed caches outside the launcher would be.

Ceiling table, S = 8192 (median of 7 rounds; spread = (max-min)/median; full table in `step0_summary.md`):

| arm | TF/s | spread | x production 2D | static VGPR spill |
|---|---:|---:|---:|---:|
| FlyDSL 0.3.0 (same process) | 952.9 | 0.014 | 2.19 | - |
| dense persist_widedma, waves_per_eu=1 | 939.0 | 0.005 | 2.16 | 0 |
| dense persist_widedma (dense auto pick) | 937.6 | 0.005 | 2.16 | 0 |
| FlyDSL 0.4.2 (second process) | 928.4 | 0.012 | 2.14 | - |
| dense persist, pv_sched_group_template off | 888.2 | 0.004 | 2.04 | 0 |
| dense grid, paged KV block 64 | 772.2 | 0.100 | 1.78 | 0 |
| **2D ceiling** C2D: P + kq_lds_pad 16 + q_direct_reg + mask phase split + qblock reverse | 709.2 | 0.006 | 1.63 | 0 |
| 2D, D256 knob set transplanted | 646.0 | 0.005 | 1.49 | 5 |
| AOTriton | 473.0 | 0.001 | 1.09 | - |
| 2D production pick P (nw4 mw32 T128 ksb, iglp_opt(1)) | 434.4 | 0.004 | 1.00 | 0 |

S = 4096 (5 rounds): dense persist_widedma 864.8, FlyDSL 0.3.0 775.0, FlyDSL 0.4.2 750.6, 2D ceiling 672.3,
paged dense grid 647.3, P 405.6, AOTriton 362.0.

Decision rules (plan section 5.2), applied mechanically:

- **R0, 2D lever win: YES.** C2D is 1.63x P (max ms 3.109 < P min ms 5.056), and holds at S = 4096 (1.66x).
  The lever is the K-LDS pad: `kq_lds_pad` with `use_q_direct_reg` alone takes P from 434 to about 619 TF/s at
  any pad of 8-32 halves (screening); phase split and qblock reverse add the rest. Interleave mode 2 (any
  group count) does not help on top of mode 1 and spills when stacked. Every other geometry is worse
  (screening, S 8192): waves_per_eu other than 2 drops P to about 251 TF/s, nw2 277, nw1 137, narrow nw8
  mw16 174, t4xb 295, t1xb without the K single buffer 393; around the ceiling knob set the best t1xb point is
  679 and waves_per_eu 3 is 678. This is a selector follow-up, not changed in this spike.
- **R1, vehicle: dense.** CDc = 939.0 >= 1.25 x C2D = 886.4.
- **R2, structural gap survives Step 0: NO.** Best Step-0 arm 939.0 vs 0.90 x FlyDSL = 857.6 (FlyDSL 0.3.0 at
  952.9 in the same process; FlyDSL 0.4.2 at 928.4 on the same node). The dense kernel is at 0.99x FlyDSL 0.3.0
  and 1.01x FlyDSL 0.4.2 at the pinned point, and ahead of both at S = 4096.
- **R3, measure the prototype: skip** ("no structural gap survives Step 0 at the pinned point"). The prototype
  below compiles and passes its CPU checks but was not run on silicon; `proto_ab.py` is ready (canary, KV
  sweep, 20-run bitwise, interleaved A/B, about 15 GPU minutes) if the epic owner wants it anyway.

The recorded figures do not both reproduce: the production 2D pick measures 434 TF/s here against the recorded
443 (`builders/gfx950/attention/README.md:597-615`), but FlyDSL measures 953 (0.3.0) and 928 (0.4.2) against
the recorded about 1090 (same README, `dsl_docs/optimization/arch/gfx950.md`). [INFERENCE] The 1090 figure
comes from a different FlyDSL commit or launch path (its varlen non-paged path was not measured here); the
"structural 443 vs 1090" premise of the ticket was mostly a kernel-choice gap (2D vs dense) plus an unswept
2D lever (the K-LDS pad).

## 4. DSL and IR feasibility of two phase-shifted wave groups

| Need | Exists (both engines) | Missing | Minimal extension cost |
|---|---|---|---|
| Wave-group id | `tid // 64` by hand plus `to_sgpr_u32` (readfirstlane); used by `conv_direct_pp_mfma.py` (rank = wave // 4) | a named helper | small helper in both engines plus a parity case |
| Lockstep barriers | `s_barrier_bare` (`ir.py:7138`); equal-count phase offset with `scf_if` on the group, as in conv pp | named or split barriers on gfx950: refused at lowering (`lower_llvm.py:5640-5642`, gfx12_cdna only) | none: full-workgroup barriers suffice (prototype) |
| s_setprio | `ir.py:7764`, lowered on gfx950; dense PV bracket kept by LLVM (`isa_placement.txt`) | per-group levels need a branch around the bracket | none |
| sched_group_barrier / iglp_opt | `ir.py:7717-7764` (any mask, TRANS included) | nothing; rule: do not mix in one kernel (prototype gate refuses iglp) | none |
| Private K/V LDS per group | LDS memref with a buffer index (the prototype doubles it: 151552 B of 163840 B at D128 BN64) | — | done in the prototype (Python) |
| Shared K/V LDS between phase-shifted groups (CK v3 form) | — | a 4-deep KV ring and asymmetric vmcnt waits, else the leading group overwrites V(j-1) while the lagging group reads it | the main production cost |
| Native mirror | dense persistent C++ instance and its binding | the two fields, the emitter branch, the binding contract vectors (`test_attention_dense_spec_vectors.py` fails on the Python-only fields, as expected on this branch) | mirror of the prototype diff plus binding parity cases |

Prototype (branch only, commit a39321ada54): `dual_wave_groups` / `dual_wave_group_offset2` on the gfx950
dense persistent non-wide body. 86 changed lines in `attention_dense.py` (spec fields, envelope gate, `wave`
split into a query-row index and a 4-wave DMA index, LDS doubled with a per-group buffer offset, one barrier
after the row max, group 1 started 1 or 2 barriers late and paired by group 0 after the loop), 20 changed
lines in the dense spec's default-off list, the field classification in `axes.py` and one test pin, and
7 CPU tests (`spikes/aick-2733/test_dual_wave_groups_spike.py`,
all pass). Off-path invariance: representative IR goldens unchanged at llvm20 and llvm22; dense builder and
tuning-space tests pass except the native contract vectors (expected).

## 5. Compiler question (`isa_placement.txt`, LLVM 22, hottest KV loop of each kernel)

| kernel | VGPR | spill | scratch | LDS | KV-loop MFMA | longest MFMA run | barriers/loop | setprio/loop |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 2D P, iglp_opt(1) | 256 | 0 (21 SGPR spills to VGPR lanes) | none | 65536 | 64 | 1 | 2 | 0 |
| 2D P + mode 2 g4 (sched_group_barrier) | 227 | 0 | none | 65536 | 64 | 2 | 2 | 0 |
| dense persist | 256 | 0 | none | 75776 | 32 | 8 | 2 | 2 |
| dense persist_widedma, iglp_opt(1) | 237 | 0 | none | 68096 | 32 | 3 | 2 | 2 |
| prototype, offset 1 | 256 | 0 | none | 151552 | 32 | 1 | 3 | 2 |
| prototype, offset 2 | 256 | 0 | none | 151552 | 32 | 1 | 3 | 2 |

- LLVM keeps the requested placement at the target tile (8 waves, 32x32x16 MFMA, D128, BN64): the barrier
  count and positions, the PV `s_setprio` bracket, and no VGPR spill or scratch at 256 VGPRs, including the
  dual-group prototype with its extra barrier and doubled LDS. The 8-wave spill recorded in AICK-119 for
  CK-Tile's ping-pong does not reproduce in rocKE's dual-group body at this tile.
- LLVM does not keep MFMAs back to back: every KV loop is a `ds_read -> s_waitcnt lgkmcnt -> v_mfma` chain
  (one MFMA per LDS wait). The prototype loses the one 8-MFMA run the dense persist loop has. A phase offset
  only pays if the other group's MFMAs fill those waits, which a full-workgroup barrier per phase cannot force;
  the schedule inside a phase stays the compiler's.
- Stacking 2D schedule knobs (mode 2 interleave or phase split with `use_q_direct_reg`) spills 4-5 VGPRs
  (`static_step0.csv`); those points also measured slower than their spill-free neighbours.

## 6. Prototype results

Not measured on silicon: R3 = skip (section 3). Static: zero spill, zero scratch, LDS within budget (go
criterion 2 holds for both offsets). Go criteria 1, 3 and 4 are unmeasured for the prototype. No MFMA
utilization counters were taken.

## 7. Relation to AICK-2205

- The vehicle is the dense kernel (R1). At the pinned point dense persist_widedma measures 937.6 TF/s against
  434.4 for the production 2D pick and 709.2 for the swept 2D ceiling.
- Against FlyDSL on the same node and shape the dense kernel is at parity at S = 8192 (0.98x FlyDSL 0.3.0,
  1.01x FlyDSL 0.4.2) and ahead at S = 4096 (1.12x, 1.15x). The roughly 20 % dense-vs-FlyDSL gap AICK-2205 is
  about does not show at this shape with the FlyDSL releases measured here.
- Division of work: AICK-2205 owns dense-body levers; nothing here argues for a dual wave-group dense rewrite.
  The single-batch D128 cohort reads a paged KV cache, and the paged dense grid reaches 772 (S 8192) and 647
  (S 4096) TF/s, above the 2D ceiling at 8192 but not at 4096, and its kernel name bakes the sequence lengths
  (a catalog problem). Routing the paged cohort to a dense body (paged persistent, or the grid with runtime
  shapes) is its own story.

## 8. Recommendation

**Stop the dual wave-group rewrite (NO-GO under the proposed criteria: its premise, a structural gap that
survives Step 0, does not hold at the pinned point).** Do instead, in this order:

1. Selector follow-up for the gfx950 single-batch D128 cohort on the 2D path: P + `use_kq_lds_pad`
   (16 halves) + `use_q_direct_reg` + `use_mask_phase_split` + `use_qblock_reverse`, spill-free, gated on
   silicon here at S 8192 and 4096. Effort: 2-4 days, both engines (confirm the C twin carries these knobs; mode 2 is
   Python-only per the README), goldens, a GPU numeric lane, an interleaved A/B over the cohort.
2. Route the paged single-batch D128 prefill cohort to a dense body (with AICK-2205): a paged dense persistent
   body or a runtime-shape paged grid. Effort: 1-2 engineer-weeks.
3. Make the 2D `kernel_name()` cover `waves_per_eu` and the K-LDS pad (name-keyed caches alias today).
   Effort: 1-2 days plus golden and name churn.
4. Only if a later shape or dtype (fp8, other head sizes, gfx950 shapes where dense trails FlyDSL) shows a
   gap that survives its own Step 0: run `proto_ab.py` (about 15 GPU minutes) first. A production private-LDS
   dual-group dense body in both engines is about 2-3 engineer-weeks; the shared-LDS CK-v3 form about 3-5 more.
