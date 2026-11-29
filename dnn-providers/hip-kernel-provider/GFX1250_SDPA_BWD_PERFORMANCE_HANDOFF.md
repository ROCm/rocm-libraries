# gfx1250 SDPA backward: performance diagnosis and worker handoff

**Decision:** target multi-query prefill, not single-query decode. Develop dK/dV and dQ independently, with different controls for short and long GQA. Recovering a slow default by dispatching to hosted AOTriton is useful, but not the same as developing a pipeline that beats stock. Do not start another corpus-wide tile sweep.

**Current baseline: `9fc2403ee5e`.** The qualified square causal D128 rule is committed locally; the matched 518-graph default is **1.09572×** stock. **Publication is on hold.** The update below supersedes the original work orders where they overlap. Sections 1–4 retain the earlier `346fe569a2b` investigation, including historical corpus numbers and controls; do not report them as measurements of the new default. Goal: **2.24×** stock BWD geomean, not equal FWD/BWD latency. See the [32-experiment status](GFX1250_SDPA_BWD_OPTIMIZATION_STATUS.md) and [artifact recovery guide](GFX1250_SDPA_HANDOFF.md).

## Square residuals: preserve forced Q32 relay; reject no-relay

The clean Q32 C2 install already measured **1.10571× stock on 518/518 graphs**, versus 1.09572× on the previous installed baseline. The four selected originals saved 9.040 ms per replay. See `gpu3-q32-c2-clean-install-source/{corpus-reconciliation.json,smoke/,positive-smoke/,negative-smoke/}` under the results root. Do not widen that rule or rerun its tuning. Publication is still blocked on the standalone descriptor validator.

1. Use `gpu3-square-residual-ranking.json`: ranks by `log(T_provider/T_stock)` and `T_provider−T_stock`, both from the clean GPU3 rerun. The 24 squares account for 12.021 recoverable log units and 213.01 ms per replay if all reached stock parity; neither metric predicts a candidate's gain. Bucket by the complete set of rejected gates, since they overlap. Keep the 19 rectangular IDs separate.
2. Preserve the forced unsplit Q32/BK64 relay control from `gpu3-q32-norelay-square/race/run.json`: `default_a` and `default_b` bind the exact private prefix and prep/dK-dV/dQ stage IDs. The November-built dK/dV and regenerated dQ are not interchangeable with the same nominal geometry from another build. Keep these artifacts and the forced selection recipe; do not select them by default.
3. The completed GPU3 comparison (`gpu3-q32-norelay-square/reconciliation.json`) rejects no-relay: it was 10.3–28.9% slower than relay on all six measurements across `91e58054ab4fcf86`, `24f38a862648911b` and `baed8d6221737edd`. Prep and dQ were unchanged, and the traces place the regression in dK/dV. Both arms reported zero VGPR spills and zero dispatch scratch; occupancy was not measured. No neighbor or tile sweep for this variant.
4. Carry forward relay only as an explicit candidate: it beat stock at both S8192 shapes with 2 MiB (B1) and 4 MiB (B2) workspace, but did not clear the >1.05× stock gate. H64/S4096 still lost to stock. Keep the qualified C2 split, H64/8 exclusion, rectangular dispatch and publication hold unchanged.

## Next worker: clean-install integration of the qualified Q32 C2 rule

**Stop tuning this pair.** The private reusable producer/runtime-length merge passed six fresh GPU3 holdouts: 1.2817× / 1.2844× stock geomean and 1.1903× / 1.1948× minimum (seeds 2 / 3). This qualifies the narrow rule below, not the rejected D128 family rule. Under `~/gpu3-cutover/gfx1250-sdpa-tuning/results/`, use `gpu3-q32-c2-head-cohort/{frozen-rule,plan,qualification}.json` for the pinned objects, predicate, and receipts. Use its private `source/` as the integration reference, not as evidence of default dispatch.

**GPU window:** the reservation owner confirmed physical GPU3 through **06:00 PST on November 29**. This supersedes the older cutoff below. Check `gpu-guard status 3` and the campaign lock before launch. Resume existing checkpoints rather than launching a duplicate, and leave enough time for the next worker's worst-case runtime before cutoff.

1. Package exactly the pinned producer and merge, with unchanged prep/dQ, partial initialization, and fixed-order FP32 addition. Select only packed square top-left causal BF16 D128 at B1, Hkv=Hv=4, Hq in {24,28,32,36,40}, and S2048–4096 inclusive, subject to the frozen scale and layout guards. No batch-two, H64/8, or rectangular expansion. From a clean install with no descriptor overrides, verify unforced stage selection on positives and incumbent selection on all seven negatives. Use a separate clean negative install lacking the split row for the missing-row witness.
2. Enforce the intrinsic 34,603,008 B ceiling independently of the caller limit. Compute `8192*S + 2*align256(4*Hq*S)` from the same layout used to prepare and enqueue. Check odd H32/S3073 at 25,960,960 B and at 25,960,959 B; the latter must retain unsplit Q32 at 786,944 B. Check H40/S4096 with a caller cap of at least 34,865,152 B: its required 33.25 MiB exceeds the intrinsic ceiling, so it must retain the incumbent without allocating partials. Record stage IDs, reported workspace, and allocation evidence; keep gradient and dirty-replay checks.
3. Rerun the exact matched 518 graphs through clean default dispatch on reserved GPU3. Compare per-graph changes and report missing or invalid receipts explicitly. The four selected originals project **1.09572× → about 1.1042×** and **about 9.05 ms saved per corpus replay**, assuming every other graph is unchanged. Keep this projection, the six private holdouts, and the measured installed result separate. Only the clean default rerun can replace the headline.

Keep the 43 below-stock originals outside this rule (**24 square, 19 rectangular**) as a separate assignment. Publication remains blocked on the standalone descriptor validator failure.

## Frozen D128 family rule: do not promote

Receipt directories below are relative to `~/gpu3-cutover/gfx1250-sdpa-tuning/results/`. No proposed rule below has been applied.

**Why this family:** on the committed baseline, dense BF16 top-left D128 GQA with `Sq>1` and `max(Sq,Sk)≥2048` has 52 graphs and a **0.622×** geomean. Bringing only its losses to parity while preserving its winners projects **1.09572→1.14980×** across 518 graphs and saves **266.15 ms** per corpus replay. That is a prioritization metric, not a measured rule. Recovering *all* multi-query losses to parity would reach only **1.38585×**; achieving 2.24× requires above-stock families.

**Starting point, not a selector:** on `84a23b37f923c185`, switching only dK/dV from regenerated to private saves 13.8 ms of the 16.1–16.5 ms whole-BWD gap; the mixed pair reaches 1.130× stock on both seeds. The two backend pipelines reproduce their respective dK/dV binaries byte-for-byte from committed source, with 20 shared lowering dumps matching. The difference is downstream of those dumps; the causal backend pass, instruction schedule or resource effect is not established. Keep regenerated dQ fixed for the first experiment. Pin toolchain, flags, HSACO digest and selected row; do not globally switch compilers or widen H64/8. `gpu3-nov29-d128-codegen-factorial/`, `gpu3-nov29-d128-factorial-trace/`.

**Decision receipt:** `gpu3-nov29-frozen-d128-family/{frozen,qualification}.json`. The existing physical-GPU3 campaign completed on seeds 2/3. The held-out geomean passed (1.0580× / 1.0621× stock), but B2/H24/Hkv4, Sq=Sk=3329 reached **0.9429× stock on both seeds**, despite ~1.70× over incumbent. Control drift was at most 1.8%; saved-buffer gradients, bitwise dirty replay and all five negative routing checks passed. The failure is the predeclared per-shape performance floor, not a correctness or routing failure. Do not repeat this campaign or reinterpret the mean as a pass.

**Original family:** 16/52 selected, all 16 faster than incumbent on both seeds, seven below stock. Counting the 36 fallbacks as zero gain, the private rule reached **1.1884× / 1.1882× over incumbent** and saved **63.73 / 63.44 ms** per family replay. These are not ratios to stock and do not change the installed 518 headline. Of the 36 fallbacks, 19 rectangular and 12 square originals were already below stock; the other five square originals were not. Fixing only the selected misses leaves 31 baseline losses untouched.

**Development traces complete; do not repeat the baseline panel.** `gpu3-nov29-d128-loss-development/stage-summary.json` contains all four stock/frozen comparisons on physical GPU3 at seeds 2 and 3. Saved-buffer gradients and bitwise dirty replay passed. The earlier note that S3328 timing was unavailable is superseded. The table uses the paired trace campaign; do not mix its stage medians with whole-call times from the earlier qualification campaign.

| Development case | Frozen − stock dK/dV, µs (seeds 2 / 3) | Frozen − stock dQ, µs | Whole BWD, stock/frozen |
|---|---:|---:|---:|
| B2/H24/Hkv4 S3328 | +43.4 / +41.9 | +57.4 / +55.5 | 0.9618× / 0.9624× |
| Same, S3329 | +70.4 / +62.1 | +84.5 / +84.4 | 0.9433× / 0.9412× |
| B1/H32/Hkv4 S2048 (`2eeac4681b803f35`) | +293.4 / +293.8 | −48.2 / −49.0 | 0.8184× / 0.8216× |
| Same, S4096 (`c9d46197f78992c4`) | +143.8 / +141.9 | −5.5 / −5.1 | 0.9529× / 0.9515× |

**Fixed-grid Q16 rejected; keep Q32 as the development control.** On physical GPU3, only the dK/dV query reduction tile changed (32→16); output grid, prep, dQ and workspace stayed fixed. Whole backward was 12–14% slower than bracketed Q32 on both aligned B1/H32/Hkv4 originals. Q16 reached 0.714× / 0.717× stock at S2048 and 0.850× / 0.848× at S4096 (seeds 2 / 3). Gradients and bitwise dirty replay passed; stock and Q32 controls stayed within 0.45%. This rejects the smaller tile on these cases, not splitting: no split was tested. Receipts: `gpu3-nov29-d128-aligned-q16-final/race/`.

**Two-way Q32 dK/dV split: private whole-BWD win on two aligned B1/H32/Hkv4 originals, not a dispatch rule.** Physical GPU3, seeds 2/3, prep and dQ binaries unchanged. Times include workspace initialization, FP32 partial writes, fixed-order merge and output stores. Receipts: `gpu3-aligned-q32-c2-pinned/race-causal/`.

| Original | Stock/split, seeds 2 / 3 | Net saving vs unsplit Q32 | Actual retained scratch |
|---|---:|---:|---:|
| S2048 `2eeac4681b803f35` | 1.402× / 1.405× | 564 / 567 µs | 16.5 MiB |
| S4096 `c9d46197f78992c4` | 1.272× / 1.266× | 740 / 737 µs | 33.0 MiB |

All four runs passed stock gradient comparison, the saved-buffer oracle and bitwise dirty replay. dQ was bit-identical to unsplit Q32; bracketed controls drifted by <0.75%. The win survives the merge cost at both lengths. It does not establish a general CTA cutoff, a win at another head grouping, or eligibility under a smaller workspace cap.

**Next worker: establish provider equivalence before testing generalization.** Use a private provider overlay without changing default dispatch. On the two development fixtures, pin the split and merge objects, compare provider vs direct replay at identical inputs and cap, and verify exact workspace reporting, stage selection, gradients and dirty replay. At S4096 the split consumes the full 33 MiB budget: test the exact required byte count and one byte less. Below the requirement, the split must be ineligible and the incumbent must remain available without hidden allocations. Only after that check, use previously seen odd lengths and head groups for development; freeze any revised rule before a genuinely fresh held-out panel. Keep the 31 below-stock fallbacks separate.

**H24 is a different regime.** Crossing S3328→3329 adds one output tile per head and batch (dK/dV 416→424 workgroups, dQ 2,496→2,544). Frozen dQ itself slows by 22–23 µs; frozen dK/dV gets faster, but stock dK/dV improves more. The additional workgroups do not explain a uniform per-stage penalty. Both stages already lose at S3328: matching stock dK/dV alone still leaves the dQ and prep deficit. Use the existing traces as controls for a dQ boundary-path change; retain both lengths as development cases, not a dispatch cutoff or fresh holdout.

**Requalification:** the entire previous held-out panel is now development evidence. No S3329 exception or removal from the denominator. Freeze any revised rule and its eligibility before selecting a fresh, previously unmeasured panel; keep the H64/8 exclusion and release hold.

**Freeze before the held-out run:** record rule, compiler, kernels, layout/workspace contract and hashes. Use at least two previously unmeasured batch/head-group combinations, each with at least three unseen lengths including an odd length; include square and rectangular cases wherever claimed. On **each** of two GPU3 seeds require held-out geomean >1.05× stock, every eligible holdout ≥1× stock, positive aggregate log gain vs incumbent, correct saved-buffer gradients, deterministic dirty replay, and bracketed controls within 5%. Verify default engine and stage selection on width/stride/padding/workspace near-misses and a missing-row install. No post-hoc exclusions; a failed panel becomes development evidence, not a reusable holdout. Only a clean default rerun of the same 518 changes the headline. Gate and inventory: `gpu3-nov29-multiquery-families-v2.json`.

| Secondary decision | Evidence and disposition |
|---|---|
| **D64 GQA — no CTA threshold** | At 8/16/32/64/96 MiB, 6/11/16/16/16 of 20 shapes had a two-seed >1.05× arm when filtered from a shared arena. This is not actual-cap qualification for every shape. Actual-cap trials: B2/S1024, 8 MiB cap, two-way 4.25 MiB and 0.815–0.822×; B8/S1536, 32 MiB cap, two-way 25.5 MiB and 1.069–1.073× at 384 initial CTAs. Smaller-grid losses rule out a monotonic cutoff. Retain fallback; require actual allocation and dirty replay for any proposed cap-aware rule. `gpu3-nov29-d64-crossover-race-v3/`, `gpu3-nov29-d64-actual-cap-{8,32}/`. |
| **Packed plain MHA — policy decision, not another tuning run** | The private unforced default selected the specialized long row on packed positives (1.030–1.039× stock, 1.83–2.05× incumbent). Stride, length, missing-row and nonmatching-row negatives retained split; no generic hosted fallback in 80 runs. Technically qualified for parity-plus-incumbent recovery, not for a >1.05× stock policy. No production change. `gpu3-nov29-mha-actual-default/qualification.json`. |
| **Release owner — diagnose standalone validation independently** | Fresh-install binding covers 82 catalog files and 1,232 referenced archive entries; tuned and fallback BWD smoke passed. The standalone validator still exits 1 on the existing RDNA decode `predict_engine` L1 estimate. Use a minimal bundle and the validator diagnostic to distinguish descriptor error, unsupported validator behavior, and configuration/dependency mismatch. Identical descriptor and validator bytes establish that those files did not change, not that the estimate is valid. Keep publication blocked until resolved. Evidence: `gpu3-nov29-release-binding/release-check.json`. |

**Do not add projections together:** the earlier four-graph counterfactual (`gpu3-nov29-ordered-projections.json`, 1.10262×) overlaps the new family accounting. Keep measured default, per-graph best observed, parity-only recovery, and frozen-rule performance separate.

## 1. Where the gap actually is

All ratios below are stock/provider; larger is better. They are geometric means of **per-graph ratios**, not ratios of aggregate times. Compare each direction to its own stock run. Retained evidence root: `R=$HOME/gpu3-cutover/gfx1250-sdpa-tuning/results`.

| Same source fixtures, paired in both directions on GPU3 | Graphs | FWD | BWD |
|---|---:|---:|---:|
| All matched and comparable | 398 | 2.254× | 1.143× |
| Single query (`Sq=1`) | 112 | 3.277× | 2.314× |
| Multiple queries (`Sq>1`) | 286 | 1.947× | 0.867× |
| Square `Sq=Sk≥1024` (subset) | 176 | 2.497× | 0.882× |
| FWD selected FlyDSL gfx1250 prefill (overlapping subset) | 118 | 3.386× | 0.912× |

**Interpretation:** the gap survives matching the inputs. It is particularly large on graphs where FWD uses its specialized prefill engine. Single-query BWD already exceeds the 2.24× target *on average*, not on every graph. FWD and BWD have different gradient/output contracts, builds and algorithms; these ratios do not establish that 2.24× BWD is attainable.

Method: join `stock-corpus/provider-two-node-sweep/remote/fwd-gpu3-fresh-20261125T180826Z/paired-results.csv` (nonempty ratio, no failed checks) to `gpu3-installed-ranked-ceiling-final.json` (`default_status == comparable`) by graph ID. Verify the FWD hash against `stock-corpus/provider-two-node-sweep/backward/conversion.json` and the BWD hash against the converted fixture. Use the logical BWD shape `[B,Hq,Hkv,Sq,Sk,Dqk,Dv]`. The directions are corresponding fixtures, **not** identical graph bytes. The published 2.243× FWD comparison was a 198-graph same-shard subset, not the 518-graph BWD denominator.

| Frozen installed GPU3 BWD default route | Graphs | Geomean | Median | More than 5% slower¹ |
|---|---:|---:|---:|---:|
| FlyDSL split | 401 | 1.021× | 0.853× | 219 |
| Hosted AOTriton general/shape-specific BWD | 90 | 0.843× | 0.862× | 56 |
| Hosted specialized decode | 27 | 7.092× | 7.747× | 0 |
| **All comparable** | **518** | **1.092×** | **0.902×** | **275** |

¹ Multiplicative band: ratio below `1/1.05`. All 27 specialized decode graphs win; the other 491 together yield **0.986×**. Thus the typical graph loses, despite the positive overall geomean. Over all 518 (not just the FWD intersection), 206 square long graphs account for **0.741 s of 0.867 s** of positive default-minus-stock gaps summed over one replay per graph; this is a latency prioritization metric, not the geomean. GPU1 independently reproduced the *default* at 1.090× on the same 518 hashes. Do not combine seeds across devices for qualification.

**Denominator and provenance:** 586 conversion inputs → 531 BWD graphs (45 sink and 10 paged not converted) → 518 comparable defaults; 12 lack stock mapping and one provider worker timed out. Those 13 are not 1× or zero. The 518 numbers are the frozen baseline, **not a rerun of HEAD**. `final-receipt-provenance.json` reconciles retained binaries/catalogs; runtime catalog attestation was not recorded. See `gpu3-renewed-final-corpus/run.json` for the installed identity. The best correct installed alternative observed per graph gives 1.187× on 518 (only 393/531 complete stable engine inventories; stage combinations not exhaustive). That would be an 8.7% geomean gain over default, still a factor of 1.89 short of the 2.24× target. It is not a ceiling or an implemented routing policy.

## 2. What the newer experiments establish

**Do not confuse three tiers:** (1) normal installed default, (2) a staged provider catalog with explicit selection and provider launch contracts, (3) direct replay of private code objects, sometimes with different tail semantics. A win in (2) or (3) is not a new value for (1).

* `gpu3-nov28-parity-through-d64-stability.json` covers **315** baseline graphs at or below 1.05×, not 315 strict losses. Of these, **191** had a new two-seed provider-overlay comparison. `gpu3-nov28-residual-reconciliation.json` labels the best observed same-arm results: **113** above 1.05× on both seeds, **39** at least 1×, **20** within the band, **18** still below it by the worse seed, **one unstable** on retest, and **124 unmeasured**. Native overlays alone exceeded 1.05× on **100**. Among the 191 measured graphs, **none** of the best observed overlays reached 2.24× on *both* seeds. This is a selected hard cohort, not a statement about all 518 or a future ceiling.
* **All 18 residuals have a direct private replay at or above stock on both seeds.** Example: rectangular BF16 `2b9eab33d4cfce94` (`B1,H9/H9,Sq985,Sk62208,D128`): default **0.531×**, best provider overlay **0.743/0.744×**, dense private source anchor **1.179/1.184×**. This is a valuable A/B: determine what is lost moving from a fixture-specialized object to provider-compatible code. It does **not** prove host dispatch overhead. Compare actual objects, addressing, stage tiles/ABI, saved Stats conversion, precision policy, and timed stages. For padded `c09f4b119ea216e4`, private **1.023/1.035×** vs overlay **0.564/0.571×** also changes the tail contract: direct replay preserving poison is not provider zero-tail qualification.
* The GPU1 installed 12-graph native panel moved from **0.964× stock** (exact dK/dV only) to **1.057× stock** (exact+transpose, different seed). Same-seed raw factorials support the mechanism, but subtracting these installed results does not isolate transpose. The BF16 D64 `block_q=64` search improved its matching S512 fixture and regressed at S2048 and `Sq=1`. A shape-independent priority increase is contradicted by a measured control.
* Dispatch recovery is distinct: substituting observed hosted for split on **31** long top-left BF16 D128 GQA graphs gives a *projection* of **1.092→1.127×**, 0.395 s saved per one replay of each graph. GPU1 held-out positives were roughly at stock despite beating the incumbent by 1.5–2.1×; one of 20 neighboring controls failed the stability gate. Retain default until that gate passes.

## 3. Stage evidence: the bottleneck changes with shape

GPU3 paired profile traces, **mean microseconds per call** from `*_kernel_stats.csv` (`AverageNs/1000`, 17 calls per named stage). Each cell is **profiled native candidate / pinned stock**; lower native time is better. These are stage diagnostics, not the default runs or the fastest later overlays. Do not sum profiler timings to claim an installed speedup.

| Original graph | Geometry (BF16 top-left GQA) | Prep | dK/dV | dQ |
|---|---|---:|---:|---:|
| `98fc0a1b59f6dd43` | B1, H64/8, S2048, D64 | 8 / 9 | **1,155 / 502** | 124 / 151 |
| `a0ca7035dff4f491` | same, S8192 | 24 / 26 | **7,288 / 5,021** | 1,761 / 1,584 |
| `5bd317d5c5ed6f95` | B1, H64/4, S2048, D128 | 14 / 13 | **2,746 / 1,793** | 288 / 354 |
| `6cc3f681f55d7080` | same, Sq2048/Sk16384 | 14 / 12 | **3,306 / 2,213** | 300 / 354 |
| `84a23b37f923c185` | B1, H64/8, S32768, D128 | 147 / 133 | 109,345 / 147,416 | **65,884 / 49,400** |
| `d550fa434356e544` | B1, H64/4, S32768, D128 | 145 / 134 | 113,129 / 148,286 | **59,568 / 49,360** |

Sources under `R`: `gpu3-nov27-d64-stage-profile/` (first two), `gpu3-nov27-residual-traces/` (middle two), `gpu3-nov27-m64n32-profile/` (last two); each contains the graph ID, worker/job, trace and stats. Use kernel IDs/dispatch order when stock and hosted use the same symbol. Do not include input generation, reference GEMMs or validation kernels in BWD stage time.

**Readout:** on D64 S2048, fixing only prep or dQ cannot repair the deficit. On D128 S32768 the profiled native dK/dV is already *faster* than stock; the remaining slower stage is dQ. Even replacing native dQ by the stock time on `84a2…` would imply only about **1.24× stock** on the three stage means, not 2.24×. Further throughput needs a different critical path or less work, not just a different default. The traces identify the expensive stage; they do **not** identify bank conflicts, traffic, occupancy, or issue stalls as its cause.

**What the traces rule out:**

* On the earlier *recompiled* split arm, dQ accounted for **80%** of excess three-stage time on `84a2…` (87.505 vs 49.403 ms) and **67%** on `d550…` (78.654 vs 49.454 ms). On `84a2…`, stock and native dQ had the same 32,768 CTAs, but different axis order and threads/CTA. The native dQ reported fewer VGPRs and less scratch and was still slower. See `gpu3-roofline-trace-{84a23,d550}`. This is not an untouched-default trace: on `84a2…`, the unchanged selection IDs hid **283.976 ms default versus 243.338 ms recompile** (`gpu3-nov27-loss-retest-guarded`).
* On that recompile, later dispatches in `gpu3-roofline-pmc-84a23/pass_1/*/*counter_collection.csv` report about **6.33 vs 1.68 GB HBM reads for dQ**, **9.46–9.60 vs 3.04 GB for dK/dV**. Exclude anomalously low first readings. This supports a reuse/locality investigation, **not** a conclusion that HBM is saturated. Pass 2 reports zero LDS instructions, waits and BF16 WMMA FLOPs even on active matrix kernels: do not use it to attribute stalls. Reported zero fixed LDS does not exclude dynamically supplied LDS.
* `5bd3…` and `6cc3…` have the same 134,283,264 visible query-key pairs: top-left with Sq2048 cannot see keys beyond 2048. Increasing Sk to 16384 leaves dQ almost unchanged but raises native dK/dV by 560 µs and stock dK/dV by 420 µs. Capacity, output writes and scheduling matter even without more visible arithmetic. Compare early inactive-CTA handling and zero-store bandwidth; do not simply delete invisible outputs.
* A **native above-stock recipe already exists** for the 32k square cohort. `gpu3-nov27-q32-race` reports **1.184/1.184×** on `84a2…` and **1.217/1.219×** on `d550…`; synchronized eager reproduces the benefit (`gpu3-nov27-eager-q32`), although host enqueue alone is slower. These are **not** stage timings for the table above. The same schedule wins on derived square holdouts, including odd S16385, but falls to **0.776/0.779×** on rectangular holdout `02f52bd7170cbc0f` (4096×16384). Qualify the square contract before rewriting it; do not broaden it to all long causal GQA.
* Do not use the worst *historical* long-plain losses as current targets. `23cf4bf0a1ec6794`, `221b161ff7ddd6d7` and `16017b5f055fe1ca` already selected hosted at roughly 694/711, 421/434 and 353/363 ms provider/stock in the frozen renewed default. Conversely plain MHA `69b94278823609a9` and `6457193c622bbcbd` still selected split; forced hosted reached about **1.03×** on both. Hosted is an independently built adapter around upstream gradient bodies (see [long-stage adapter](aotriton/backward/bwd_short_dense.py#L108-L127)), not proof of stock image identity. The generic hosted [guarded contraction](aotriton/backward/bwd_kernel.py#L70-L105) can execute a second BF16 dot or a masked FP32 fallback; do not ascribe those costs to all hosted variants or sacrifice numerical behavior for a ratio.

## 4. Work orders (owners can prepare separately; serialize GPU time)

**A. Native dK/dV: distinguish underfill from inner-loop inefficiency.** Start at `98fc0a1b59f6dd43` and `5bd317d5c5ed6f95`; test `6cc3f681f55d7080`, `a0ca7035dff4f491` and the 32k case as controls. [Grid construction](src/engines/kernel_ingestor_engine/packs/FlydslSdpaBwdSplitNative.cpp#L915-L932) assigns `B×Hkv×ceil(Sk/blockKv)` CTAs, each serially traversing query heads/blocks. The [inner loop](flydsl/kernels_src/kernels/attention_bwd_gfx1250/fmha_bwd_dkdv_gfx11.py#L925-L949) recovers head/block by division and rebuilds addresses. Depending on schedule, role waves [exchange scores through LDS](flydsl/kernels_src/kernels/attention_bwd_gfx1250/fmha_bwd_dkdv_gfx11.py#L1169-L1196). These are hypotheses for the loss, not measured stall attribution.

* First record CTA count, useful/live tiles, wave count, LDS, spills and phase time for stock, forced default split and the **best same-contract** overlay. Distinguish `Grid_Size_X` in work-items from CTA count. For `98fc…` the profiled native and stock dK/dV grids are both 256 CTAs, 128 threads/CTA. A smaller native grid alone cannot explain that 2.30× stage loss.
* Hold dQ/prep fixed. For underfilled cases test splitting the query block/head group with deterministic FP32 partials, versus the same tile with no split. For sufficient-grid cases test tile/role ownership and the full-tile mask-free body before increasing grid size. Use issued matrix instructions, memory/LDS traffic and waits **if supported by the profiler**; record unavailable counters rather than inferring them from static counts. Stop a split when partial writes, reads and merge erase its whole-graph gain. `expert-deterministic-partials-race/summary.json` contains both a split win and a split that improves the private incumbent yet stays below stock.
* Two additional discriminators: `b769d3d46af10daf` (B4,H16/2,S512,D64) and `88e71b20906a607b` (B8,H16/2,S2048,D64). GPU1 exact+transpose dK/dV alone still delivers only **0.470×** and **0.739×** stock. GPU3 two-stage Q32 candidates reach **0.519/0.519×** and **0.888/0.891×**. Private source anchors already exceed stock at both seeds on both graphs. At BK64 the original grids have 64 vs 512 CTAs. Same head ratio, very different parallel work. Swap dQ-only, dK/dV-only and both on the *same* GPU3 seed with unchanged prep; attribute the residual before specializing. `gpu1-raw-factorial/qualification.json` is a B1/H2 MHA control, not a GQA phase measurement.

**B. Native dQ: beat the stock stage on long D128 prefill without losing the dK/dV win.** Use `84a23b37f923c185` and `d550fa434356e544` as tuning fixtures and one unseen length and grouping as holdouts. Start from the staged `gpu3-nov27-q32-race` winner, not a reconstructed donor default. The [dQ loop](flydsl/kernels_src/kernels/attention_bwd_gfx1250/fmha_bwd_dq_gfx11.py#L832-L852) barriers, fills LDS, barriers again and then consumes K and V. FWD has [an operand pipeline and wave schedule](flydsl/kernels_src/kernels/attention_gfx1250_prefill/fmha_fwd_prefill_a16w16_m32x8.py#L194-L216); the existing dQ async-only control moved whole BWD by only a few percent.

* First time a **compatible** stock-style dQ with the winning native prep/dK/dV (or use it only as a stage-time reference if ABI is incompatible). Next change just dQ reduction depth or fragment/read schedule. Hold output ownership, dK/dV, workspace, and Stats representation fixed. Check native K32 packing and transposed-load ISA; leave BF16 residual compensation intact. A shorter static instruction stream without lower event time is a negative result. Do not add further async stages unless the profile indicates an exposed wait and spare residency.
* Nearest-term promotion test: use the retained `nov27_both_exact_transpose_m64n32_dkdvq32` native triplet for original `84a2…`, `d550…`, `3145b7467b04c9d3`, `4b04a6caaa4f0252`. It saved **226 ms total vs the paired split control** for one replay of each (seed 2, not the untouched default). Use `gpu3-nov27-long-holdout/plan.json` and `gpu3-nov27-long-holdout-race` for the derived cases. Keep hosted, original split, odd square lengths, rectangular negative, batch/stride/head-group boundaries in the same panel. If the guarded native policy itself is a win, it is separable from the speculative dQ redesign.

**C. Recover private-to-provider losses and make selection generalize.** Two separate deliverables:

1. On `2b9eab33d4cfce94` compare the pinned direct source anchor, the same candidate through a forced provider plan, normal default, and stock. List constants/strides/tile widths, i32 versus i64 intra-slab addressing, code-object hashes, Stats/Delta layout, selected stage symbols and workspace. Inspect `longDenseShape` and [`shouldPreferDenseAotritonBwd`](src/engines/kernel_ingestor_engine/packs/AotritonSdpaBwdGfx1250Native.cpp#L1341-L1376): a square/long whitelist does not cover this rectangular shape. Do not remove extent, signed-offset, workspace or layout proofs. If semantics require a modified object, account for each modification; do not label it a pure enqueue comparison. Repeat on a neighboring rectangular length and a padded case **with zero stores included**.
2. For native exact/transpose+tile wins, turn experiment rows into a small reusable cohort, not per-ID priority overrides. Inspect the [generator’s padded-head filter and width-based geometry](flydsl/generators/_instances.py#L7336-L7395). Pin both selection levels: engine **and** all stage symbols. Race forced padded, exact-only, exact+transpose and incumbent at identical seeds and geometry. Test `Sq=1`, S128/512/2048, D63/64/65 and D127/128/129, unequal widths and stride near-misses. Separately requalify the hosted GQA dispatch rule; an unstable unchanged neighbor invalidates the promotion experiment, not necessarily the kernel. No blanket override.

**D. Change the amount of work only where partial traffic pays.** The split dQ and dK/dV passes both reconstruct `QKᵀ`, `dO·Vᵀ`, P and dS. For equal widths, sharing them gives five logical contractions instead of seven, **not a 2× time bound**. For a candidate region compare: three launches; separate roles in one launch with the same Delta policy; shared intermediates; and a bounded deterministic partial/reduce variant. Interleave arms on the same saved inputs. Include reductions, workspace init and zero tails in time. The short BF16 shared variant was *slower* than the one-launch control (13.70 vs 12.90 µs); do not scale that design up without showing it saves total time. Keep the saved-buffer independent oracle for decode; do not re-open the resolved ideal-autograd mismatch on `87b312544f83a2a0`. Decode and derived short fixtures are controls, not the main geomean campaign.

**E. Qualification and outliers (separate from broad speedup).** Protect the new compact FP32 result, isolate the provider timeout, and gate any precision work separately. The only FP32 source change at `346fe569a2b` is a compact tile retune plus its documentation. In `gpu3-compact-product-seed{2,3}` the original `b25f0a6b870e5d45` is **1.149/1.145×** stock; the deliberately different BHSD-gradient layout exercises a slower fallback. This is not a general FP32 speedup, nor a rerun of the 518. Do not broaden a packed-addressing predicate to capture the fallback. For the FP16 guard, the `(16,64,16)`, eight-repeat overflow control has exact expected FP32 output 32,768 and fails in the baseline too; settle this witness before changing guard policy. When testing intervals or workspace aliasing, include dirty workspace, empty rows, masked nonfinites, both diagonals, and all requested gradient outputs.

**Timeout triage:** `88e6b273c195cd2e` is dense BF16 `[2,128,128,32768,32768,192,128]`. The `gpu3_installed_backward.py` worker gives **both** arms 190 s total. Stock alone has a ~16.7 s median. One eager, two warmups and five timed executions would consume ~133.5 s at that rate, before setup; the `provider` checkpoint is written before plan preparation. Exit 124 supplies **no measured provider latency, engine selection or evidence of a single-launch hang**. If reservation and memory allow, use a bounded provider-first isolated job with checkpoints after plan, workspace, first synchronized eager, capture and each replay. Compare H64/S32768 `73c72ce816dca91d` or S16384 `a197cc97591298e9` as controls. Do not relax watchdogs globally, spend the entire shared slot here, or impute a speedup.

### Shared acceptance and exit gates

1. **Pin before racing.** One integration owner freezes graph IDs/hashes, stock image/library, provider binary, *runtime* catalog and each participating HSACO hash; record physical device/BDF, input seed, repeats, layout/lengths and workspace cap. The GPU3 baseline backend/plugin hashes start `d01ff1bedc5b51ef` / `3d390ccdc05f6972`; do not identify an overlay by version string alone. Preserve all incumbent and failed receipts. Stage offline on CPU with GPU visibility empty.
2. **Correctness before timing.** Independent gradients from the actual forward-produced or explicitly supplied rounded O and natural-log FP32 Stats, plus stock comparison; poisoned outputs, eager and dirty replay, exact dense zero tails, untouched ragged gaps, signed-offset boundaries and deterministic reduction where required. A direct replay with a different output contract is a diagnostic only. Never relax tolerances or disable overflow/nonfinite/rounding handling to obtain a win.
3. **Compare on equal terms.** Interleave stock/incumbent/candidate and verify before/after control stability (existing 5% gate), at least two independent seeds on the **same** GPU. Separate profiled stage timing from unprofiled whole-backward event timing, and host enqueue from synchronized eager and graph replay. Label single-fixture, derived, forced-overlay, and default-installed evidence explicitly.
4. **Use the reservation safely.** For the stated reservation, physical **GPU3 only, until 10:00 PM PST**. Verify reservation and `gpu-guard status 3` before any run. Assign one GPU operator; do not overlap workers, kill an unrelated job, or start work whose worst-case runtime crosses the reservation. Use fresh paths under `$HOME`; stop if the lease expires or controls drift. No GPU time was used to prepare this handoff.
5. **Promotion is an installed result.** Compare a cleanly packaged default build with no descriptor override, confirm stage selection/workspace and fallback on held-out neighbors, then report on the **same 518**. Track exclusions/new coverage separately. Report per-cohort geomean, number outside the 5% band, and total µs saved per replay. Rank proposals by `sum(log(T_old/T_new))/518` for geomean leverage and by `sum(T_old−T_new)` for wall-time savings. Never substitute the best arm per graph for a tested default rule.

**Suggested first GPU slot:** trace the matched D64 and 32k D128 controls, validate the residual direct-vs-provider comparison, then run only the ablation implicated by those traces. Defer broadcast dBias, dropout, new wide-head coverage, decode and host-only tuning unless an installed cohort report puts them on the critical path. A reproducible negative experiment that rules out one cause is a useful worker deliverable.

### CPU-only reproduction of the paired headline

From the evidence host, this reads existing files only. It prints `(graph count, FWD geomean, BWD geomean)` for the four size groups in the first table. Input SHA-256 prefixes: FWD paired CSV `a8dfb4f984ff6452`, installed BWD report `c06bab41f638bf10`, November residual reconciliation `d1d19f9d8c0b35e4`.

```python
import csv, json
from pathlib import Path
from statistics import geometric_mean

r = Path.home() / "gpu3-cutover/gfx1250-sdpa-tuning/results"
corpus = r / "stock-corpus/provider-two-node-sweep"
load = lambda p: json.loads(p.read_text())
with (corpus / "remote/fwd-gpu3-fresh-20261125T180826Z/paired-results.csv").open() as f:
    fwd = {x["graph"]: x for x in csv.DictReader(f) if x["outcome"] == "done"
           and x["stock_over_provider"] and not x["failed_checks"]}
bwd = {x["graph"]: x for x in load(r / "gpu3-installed-ranked-ceiling-final.json")["rows"]
       if x["default_status"] == "comparable"}
conversion = {x["graph"]: x for x in load(corpus / "backward/conversion.json")}
default = load(r / "gpu3-renewed-final-corpus/summary.json")["rows"]
common = sorted(fwd.keys() & bwd.keys())
assert all(fwd[g]["graph_sha256"] == conversion[g]["sha256"]
           and bwd[g]["graph_sha256"] == default[g]["sha256"] for g in common)
for keep in (lambda q,k: True, lambda q,k: q == 1, lambda q,k: q > 1,
             lambda q,k: q == k and q >= 1024):
    ids = [g for g in common if keep(*default[g]["mapping"]["shape"][3:5])]
    print(len(ids), round(geometric_mean(float(fwd[g]["stock_over_provider"]) for g in ids), 3),
          round(geometric_mean(bwd[g]["stock_over_default"] for g in ids), 3))
```
