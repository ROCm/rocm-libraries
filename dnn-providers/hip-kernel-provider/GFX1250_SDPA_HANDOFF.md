# gfx1250 SDPA remote handoff

## Combined GPU3 qualification

Paths in this section are relative to `~/gpu3-cutover/gfx1250-sdpa-tuning/results/sdpa-opportunity-gpu3/` unless noted.

| Phase | Source | Decision |
|---|---|---|
| FP32 D128 backward | `7653029fbc` | Use the measured FlyDSL WMMA pair for packed B64/H8 S512 D128 when hosted AOTriton is unavailable. Keep hosted first when enabled. |
| BF16 D256 dQ | `cc8898fbf4`, `f8a6e4f271` | Reuse the four-wave M32/N16 two-shard object on four additional measured causal GQA contracts. Prep, dK/dV, workspace and hosted preference are unchanged. |
| K32 compiler gap | No product change | The bundled-toolchain IR scheduling experiments did not reproduce the November clang object. Keep the incumbent; do not disable the AMDGPU trackers globally. |
| TDM cluster multicast | No product change | Cluster launch and masked TDM compiled and ran, but the 2×1 and 4×1 arms did not deliver a repeatable ≥5% win. |
| FP8/MXFP8 prefill | No product change | The donor cannot implement the hipDNN scale/amax contract as-is. See [FP8 and MXFP8 prefill review](GFX1250_FLASH_ATTENTION_HANDOFF.md#fp8-and-mxfp8-prefill-review). |
| FP16 D203 direct tail | `a12b6e4ad9` | Add the exact packed H16/Hkv4 Q2048/K579 row in the hosted direct-tail catalog. |
| Paged forward, training pairs and RFC 0021 | `434f264eac` | Extend the native paged matcher and concrete FlyDSL backward catalog. Save and restore ordered split-backward slots with one shared workspace. |

### Targeted evidence

**FP32 D128 (`b25f0a6b870e5d45`).** Mean stage times from `phase1-profile.nOP2mn/` (µs, separate profiler runs; do not sum these to estimate unprofiled replay):

| Route | Prep | dK/dV | dQ |
|---|---:|---:|---:|
| Generic FlyDSL | 35.1 | 12,162 | 11,006 |
| Hosted AOTriton | 89.2 | 2,246 | 1,320 |
| Earlier WMMA | 35.5 | 3,962 | 807 |
| Qualified WMMA producer + N16 dQ | 35.6 | 3,127 | 809 |

Interleaved replay (`phase1-vector.Uv11Jj/`, seeds 2/4): qualified FlyDSL 3.958/3.967 ms (1.056/1.062× stock); hosted 3.660/3.656 ms (1.146/1.152× stock). This closes the AOTriton-OFF 0.18× cliff, not the remaining ~8% latency gap to hosted. The alternate vector producer was slower on both seeds.

`phase6-census-guarded.4an0Fc/qualified.BHV8BR/` records unforced hosted (ON) or WMMA split (OFF). At the 2,097,152-byte boundary the split plan fits exactly. The source-matched C++ frontend automatically chose the native grouped engine at 1,312,255 bytes when the cap was lowered by one byte, in both builds. In the Python probes, applying explicit workspace knobs in ranked order gives the same fallback; the prebuilt Python frontend's unforced cap filter was not used as proof. Both seeds passed poisoned eager and replay on the exact and capped paths against sampled independent FP64 gradients (maximum absolute error across these and layout controls: `1.38e-6`). Packed BHSD and noncontiguous Stats both selected the generic split gradient pair.

**BF16 D256.** `d256-combined-paired.PR0i7Q/` compares unforced standard AOTriton-OFF dispatch with the same install minus only the policy-16 dQ descriptor. Exact prep/dK/dV IDs and workspace match in every bracket. All three gradients and poisoned replay pass; the synthetic top-left controls also pass an independent sampled oracle and exact-zero checks on invisible dK/dV rows.

| Causal BF16 D256 B1/Hkv2 | Whole backward speedup over the faster bracketed split control, seeds 2 / 4 | Decision |
|---|---:|---|
| H32, square S8192 | 1.087× / 1.091× | Four-wave dQ |
| H32, square S32768 | 1.144× / 1.146× | Four-wave dQ |
| H32, bottom-right Q1024/K131072 | 1.190× / 1.189× | Four-wave dQ when split is selected |
| H24, top-left Q6144/K24576 | 1.072× / 1.071× | Four-wave dQ |
| H32, top-left Q4097/K16385 | 1.047× / 1.051× | Retain incumbent; one seed misses 5% |
| H32, top-left Q4096/K32768 | 0.999× / 0.999× | Incumbent ID unchanged |

The square `phase2-gqa-holdouts/` wins used producer IDs from a private catalog and are not standard-install evidence. `combined-final-census.Wg6oqr/d256.log` verifies unforced routing on both seeds in the final standard ON and OFF installs: ON kept hosted on S32768 and Q1024/K131072, both builds used four-wave split on S8192 and Q6144/K24576, and both kept the incumbent dQ on the two rejected top-left rectangles. The four changes improve the split route, not stock parity or hosted replacement. The unforced OFF routes on the retained cases reached 0.549–0.551×, 0.923×, 0.891× and 0.472–0.473× stock, respectively.

**FP16 D203 (`6379d4d01b6cbe81`).** `phase6-d203-grid.aql_0mec/m64n32w4-repeat-{2,4}.jsonl`: default replay 467.26/470.34 µs at zero workspace versus 660.06/663.35 µs and 124,467,200 bytes (118.70 MiB) on the general FlyDSL control. O and Stats passed eager and poisoned replay. The M16/N32 two-wave arm was correct but slower (549.94/553.14 µs). This is an AOTriton-ON direct-tail row, not a new FlyDSL kernel on OFF builds.

**Coverage and serialization.** See [training pairs](flydsl/COVERAGE.md#108-forwardbackward-pairs-on-gfx1250) for the remaining declines. Native paged forward accepts equal Q/K/V widths D64/D128/D256 and up to 64 queries, but is still forward-only. The GPU integration tests cover large finite split-merge outputs, independent K/V head counts and FP32 bias/dBias through real saved forward O/Stats, and a fresh-handle ordered split plan build/save/load/execute with shared scratch and poisoned replay. These are focused witnesses, not exhaustive feature conformance.

### Unforced census

The ON/OFF runs share the pinned AOTriton reference release. The 191-graph gate uses the frozen subset of the 518 backward graphs and the same fresh measurements. Each of its rows must select unforced FlyDSL split or selective backward, pass the gradient checks, and meet or beat stock. Hosted or native selection does not count as a replacement, even when faster. Ratios and prior deltas require an exact graph hash and successful comparisons; failed, unsupported and missing rows remain in the denominator for coverage. Prior timing deltas compare separate runs, not interleaved A/B: backward uses seed 2 here versus seed 4 for the earlier 518-graph baseline.

`combined-standard.ddD0Pb/` contains the final standard runtime pair, with the D256 crossover check and FlyDSL shard verification in both builds. `combined-final-census.Wg6oqr/` holds the unforced route checks, census receipts, and `runtime-sha256.txt` (backend, plugin and gfx1250 kpack for each mode).

#### FlyDSL backward regression and recovery

The earlier 1.529× result was the 518-graph mixed-engine census in `../bwd-tdm-expanded-product/final-518/summary.json`: 180 graphs used FlyDSL split, 310 hosted AOTriton backward, 27 hosted decode, and one native grouped backward. The 180 FlyDSL graphs went from 1.938× to 1.922× on the standard OFF install; 178 kept their selected slots. The separate 191-graph FlyDSL-only qualification recorded 1.246× at 191/191 strict parity, then 1.266× at 190/191 after the scheduling audit. Do not use the mixed-engine 1.529× as the prior FlyDSL-only geomean.

The standard OFF install produced 179 comparable results on the frozen 191 graphs: 20 met stock, 159 fell short, and 12 tight odd-pitch graphs had no plan. Only ten selected the same triplet as the audited qualification. The other 181 require at least one code-object digest absent from the standard install, not just an ID alias. The recovery package extracted 87 distinct digest-verified objects for those routes. `flydsl-recovery.3FPE18/panel/` brackets the four largest latency losses against both qualified installs on GPU3, seeds 2 and 4: the audited install is 1.43–1.80× faster than the standard OFF install, with unforced selection, paired dQ/dK/dV and poisoned replay.

`flydsl-recovery-validated.fjPnTD/proof/` stages those slots on the current OFF provider with exact graph contracts and restores the private odd-pitch pack/unpack path. The first graft dropped its prep pack because the prep schema did not declare `gfx1250_long_causal_bshd`; the validated graft adds it with a default of zero. The four largest losses recover 1.42–1.79× over the bracketed standard OFF controls (1.02–1.55× over stock), with unchanged workspace, paired gradients and poisoned replay on GPU3 seeds 2 and 4. The unchanged route stays within 0.2%. The graft retains the standard backend and incumbent rows: it is a private relink with a recovery kpack, not a source-regenerated standard install or a DVC publication. AOTriton is the standalone reference, not a candidate provider route in these runs.

The odd-pitch witnesses cover BF16 D59, FP16 D111, and causal BF16 D203. All three produced correct gradients on both seeds at exactly 11,919,360, 44,215,296, and 249,982,976 bytes respectively; one byte less left no finalizable plan on this FlyDSL-only install. Two dirty replays per seed reproduced the output bits. See `proof/caps-summary.json` under the validated receipt.

The complete GPU3 seed-2 census (`proof/census-summary.json`) verified all 191 unforced FlyDSL routes: 178 split and 13 selective, with the expected stage IDs and workspace and passing dQ/dK/dV. Geomean was 1.266× stock, with 189/191 at or above strict parity. The two misses were BF16 `2a34cec7c7c5b405` (0.9888×) and `332f1435e46430a4` (0.9993×). All 12 previous no-plan graphs ran and beat stock (1.084–2.979×). On the same 179 comparable graphs, the standard OFF install measured 0.669× stock and the recovery measured 1.231×; that is a 1.841× provider speedup across separate same-GPU runs, not an interleaved A/B. The full 518-graph FlyDSL-only recovery was not established.

`proof/residual-recheck/` repeats the two misses in bracketed GPU3 runs against the prior audited FlyDSL install. Both passed paired gradients and poisoned replay on seeds 2 and 4. Recovered/stock speedups were 0.9995–1.0124× for `2a34cec7c7c5b405` and 1.0021–1.0158× for `332f1435e46430a4`. These are near parity; the original strict census count remains 189/191.

For a standard install, use `proof/recovered-object-inventory.tsv` to reconcile the 87 recovered digests against source generator rows. Start with the BF16/FP16 D128 relay, paired K32 and causal interval variants, then the BF16 D256 dK/dV and dQ variants. Descriptor IDs alone are not provenance: even the ten unchanged triplets can carry different object bytes. Bring the odd-pitch copy through workspace planning and serialized replay before publishing it; the private exact-graph matcher is not a production dispatch rule.

#### Phase 0 source recovery

The previous standard AOTriton-OFF install (`phase0-source-losses.bw0soO/`) completed all 518 graphs unforced on GPU3 seed 2: 473 FlyDSL split, 25 selective, 20 decode, and no hosted or native backward selection. It measured **1.4358× geomean** and **3.2187× aggregate** against the external stock reference (43.936 s stock / 13.650 s candidate summed replay medians), with 110 strict losses and 89 over 5% slower. See `phase0-source-unforced.AV7D5G/seed2/summary.json`. Seed 3 failed to acquire the application lock and produced no timing. This result does not pass the two-seed 1.5147× gate. Dense causal BF16 D128 remains the largest cohort gap versus the private recovery.

The newer source build in `phase0-fresh-off.mIgPHi/` completed a fresh configure, full build and full standard install with AOTriton OFF and strict DVC checks OFF. It passed 51 focused host tests, validated 896 gfx1250 descriptors, and passed `flydsl_shard_check`. `full-install-runtime-sha256.txt` pins the backend, provider and kpack; `full-install-kpack-content.txt` checks the 627 FlyDSL backward objects against 587 descriptor rows, including 20 decode rows, and finds no known hosted keys in the installed archive. These are build and packaging checks, not a clean-clone DVC or GPU performance pass.

On that source catalog, `phase0-source-wide-qualification.Wpu6S2/cases/summary.json` records four causal BF16 D256 witnesses at **1.073–1.180×** stock and four BF16 D128 causal relay witnesses at **1.023–1.103×** over GPU3 seeds 2 and 3. All 16 runs verified the intended stage IDs, independent FP64 and paired gradients, dirty HIP graph replay, exact workspace fit, and rejection one byte below it. These are targeted qualifications, not a replacement for the full unforced census.

The regenerated catalog with FP16 D256 paired relay matches 49 of
87 pinned archive digests: 3 exact and 46 differing only in ELF
`.comment`. Private source rebuilds match another 15: 7 exact and 8
comment-only. This includes the retained FP16 D64 relay and BF16
D64 TDM rebuilds (`phase0-archived-residual.5TPlbi/`) and the plain
BF16 D64 dQ rebuild (`phase0-d64-dq-rebuild.X1xD4O/`). There are 23
unmatched digests. See `phase0-paired-relay-reconciliation.EJnzRd/reconciliation-with-d64-dq.json`.
The comparison preserves executable bytes, launch notes and resource
metadata. A catalog match does not prove selection; a private
rebuild is not a normal-package match.

The fresh unforced GPU3 census (`phase0-fresh-census.142y3H/gate.json`) covered all 518 graphs on both seeds with 473 split, 25 selective and 20 decode selections each. AOTriton was only the stock comparator.

| GPU3 seed | Geomean | Aggregate | Stock / FlyDSL replay medians (s) | Below stock | >5% slower | Frozen 191 at or above stock |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1.4486× | 3.2436× | 43.957 / 13.552 | 104 | 84 | 141/191 |
| 3 | 1.4500× | 3.2451× | 43.942 / 13.541 | 108 | 78 | 142/191 |

This earlier build missed the 1.5147× floor. Of the 645 archived stage uses, 128 selected byte-identical objects on both seeds, 177 selected objects differing only in the linker comment, and 340 selected different objects (`recovered-digests-normalized.json`). Dense causal BF16 and FP16 D128 were the largest remaining cohort gaps to the archived result.

The archived 1.514681× result was a complete seed-2 census of the
private install with the runner's FlyDSL-engine allowlist enabled.
It is not an unfiltered standard-build result. Compared with the
immediately preceding archive, the six new Q1 routes account for
98.8% of the change in summed log-speedup across 518 graphs.
The other 512 moved from 1.4758× to 1.4765×. The six saved 8.62 ms
of summed replay medians; aggregate moved from 3.2798× to 3.2835×.
Read both archives' `census/{run,summary}.json` under
`flydsl-strict-tuned.1S04jv/` and `flydsl-six-recovery.W3EKvk/`.

Against the archived seed 2, the source census used the same 518 fixture
digests, stock pin, GPU and worker. The 473 graphs that remained on
FlyDSL split explain the net gap: the ten that switched from split to
selective made back part of the loss, and the 20 decode routes stayed
essentially flat. Causal BF16/FP16 D128 accounts for 63–64% of the
net log-speedup gap on the two source seeds. Corpus comparisons are
paired-stock gradients after replay; independent FP64, separate eager
output checks and exact cap/fallback are targeted-panel evidence.
The combined seed-2 census selected FlyDSL split for all 49 graphs
recovered from the archived unsupported set: 24 D59, 24 D111 and one
FP32 D203. The largest selected workspace among them was 132,710,400
bytes. This confirms coverage, not direct odd-width execution or a
zero-workspace implementation.

The private archive's decode engine was an unslotted two-launch plan
(`producer`, `merge`). The normal generator now emits one decode slot
with both launches and accounts for the partial dQ plane as slot scratch.
On GPU3, the installed package rejected cap-minus-one and restored a
262,144-byte plan from a graph-plus-plan blob. The first integration
fixture run crashed in CPU forward because it viewed packed BF16 as
FP32 (`phase0-d64-strict.BKi42g/gpu3-decode-gdb.log`). After fixing the
fixture to use typed tensors and a consistent scale, both installed
split and decode save/load/execute cases passed on GPU3
(`phase0-d64-clean-off.KZqoBt/gpu3-typed-roundtrip.log`).

In the archive, the 20 largest FlyDSL cases account for 75.8% of the
summed replay medians. Even bringing all 53 strict losses to parity
at fixed stock times would yield only 1.5631× geomean and 3.2848×
aggregate. To reach 4× aggregate, reduce summed FlyDSL medians by
another 2.396 s from 13.379 s. To raise geomean, favor repeatable
improvements on broad cohorts; bringing the nine Phase 1 MQA
witnesses alone to 1.1–1.5× stock would yield 1.537–1.545× overall.

The next source catalog adds the BF16 D128 causal-interval producer and
the FP16 D128 low-VGPR producer. The normal interval install improved
nine GPU3 witnesses by **1.178–1.900×** over the prior source build across
both seeds, with dQ and prep unchanged. It lost at S32768 (**0.779×**
the incumbent on both seeds), so the source matcher now limits it to
`Sq <= 8192`. The packed BF16 D256 bottom-right `(Sq, Sk)=(1024, 131072)`
producer change measured **1.661×** over the source baseline and
**1.486×** stock on both seeds. The panels verified independent FP64 and
paired gradients, dirty replay, exact cap and rejection one byte below,
and exact zero on invisible keys where applicable. See
`phase0-d128-archive-recompile.lUtirc/interval-race.9dxH2C/` and
`phase0-d256-rect-qualified.LWc5Cw/`.

For FP16 D128, `fp16-stage.4x4UmW/` and `fp16-holdouts.ijXVUy/`
isolated the dK/dV scheduler win with prep and dQ fixed. The qualified
unwindowed long or S2048 MHA cases measured **1.195–1.288×** over the
control; short and windowed controls retained the incumbent. The normal
generator reproduced the tested object byte-for-byte with zero VGPR
spills (`phase0-fp16-source-object.0O2wFA/`). These targeted results do
not establish the combined census or archive parity.

The verified November AMD clang pin regenerated three archived stage
digests exactly from current source, including the BF16 and FP16 D128
dK/dV objects used by 36 and 42 archived graphs, respectively. In the
isolated compiler panel, replacing both stages improved three witnesses
by **1.050–1.378×** over the bundled baseline across two seeds. This
panel does not change the standard build: FlyDSL 0.5.0's external
`mlir-opt` path could not parse the SDK's lowered-MLIR input, and the
private experiment used LLVM IR and clang instead. See
`phase0-external-compiler.CuVcRi/` and `phase0-external-interface.gM7e7A/`.
Generic MLIR text and bytecode also failed to parse on the pinned
November `mlir-opt` (`phase0-external-serde.ZBNrSd/`); this is not
just a custom textual spelling issue in `llvm.load`.

The combined standard AOTriton-OFF install
(`phase0-combined-standard.W0txhG/`) validated 898 gfx1250 descriptors,
passed `flydsl_shard_check` and all three focused matcher tests, and
passed the installed FlyDSL split save/load/execute round-trip on GPU3
(`phase0-combined-census.4dbeL6/roundtrip.log`). The install pins the
provider SHA-256 to
`2194d2594b5ffdc32946ce8e8f6f0cd3722da2c5d540dbe4af9507b748dc2120`
and the product kpack to
`bf91297c2967f2398e3e069637e32cb182df05f318249966ff8310898b245c45`.
The unforced combined seed-2 census completed all 518 graphs at
**1.4678× geomean / 3.2697× aggregate** (43.958 s stock / 13.444 s
FlyDSL). It had 97 strict losses, 83 more than 5% slower, and 148/191
frozen replacement graphs at stock parity or better. The engine counts
were unchanged. Against the prior source build, only dK/dV changed on
65 graphs. The FP16 D128 policy improved its 18 selections by 1.209×
geomean. The BF16 D128 interval policy won on each of the 26 cases that
previously selected generic, transpose, or relay producers, but
regressed on all 16 cases that previously selected a split-KV or
paired-relay schedule (0.564–0.943×). The matcher now preserves those
incumbent regions. This update is not in the combined census package;
restoring the 16 prior timings would project to 1.4799×, still short of
1.5147×. See `phase0-combined-census.4dbeL6/seed2/summary.json`.

Seed 3 stopped at the reservation cutoff with 374 compared and 144
unmeasured. All 15 measured regressions in the two protected incumbent
regions repeated on seed 3; one paired-relay graph was unmeasured.
All 16 measured wins over generic, transpose, or relay producers
repeated. The two-seed gate failed: seed 2 was below 1.5147× and seed 3
was incomplete (`phase0-combined-census.4dbeL6/gate.json`).

The rebuilt OFF package (`phase0-interval-incumbents.RbICI3/`) changed
only the provider hash; the backend and kpack hashes were unchanged.
The focused matcher test passed, and an unforced GPU3 panel verified
the expected stage IDs, workspace and paired gradients on both seeds
for one split-KV graph, one paired-relay graph and one graph that
retained the interval producer. See `panel.PBh7et/qualification.json`
under that package. This verifies the dispatch correction, not its
518-graph performance.

The archived D128 dQ objects for 38 BF16 and 42 FP16 graphs rebuild
byte-for-byte from the retained exact-transpose source with the pinned
November compiler (`phase0-archive-dq.jSMdPY/records.json`). The two
archived prep objects rebuild exactly from the current source with
that compiler (`phase0-d128-current-stages.or3Tyr/records.json`).
The GPU3 stage swaps held stage IDs and workspace fixed, checked
independent FP64 and paired gradients, and bracketed both seeds with the
bundled baseline. Prep alone did not repeat a gain. The table reports
the speedup ranges over those controls, not a source-package result.

| D128 witnesses | dK/dV only | dQ only | All three stages |
|---|---:|---:|---:|
| Two BF16 policy-1 graphs | 1.057–1.061× | 1.006–1.044× | 1.076–1.115× |
| Two FP16 policy-20 graphs | 1.287–1.301× | 1.015–1.033× | 1.334–1.366× |
| One FP16 policy-29 graph | 1.024–1.025× | 1.033–1.041× | 1.064–1.068× |

See `phase0-archive-triplet-panel.85d9PI/gpu3.fVlPM0/` for the BF16
witnesses and `gpu3-window.KQBGLR/` for the FP16 witnesses.
With the same retained dQ source, bundled FlyDSL reproduced the
launch ABI but used 228 BF16 and 223 FP16 VGPRs versus 208 for both
November objects, with no spills in any arm
(`phase0-d128-dq-bundled.XU9r8D/records.json`). No bundled/November
timing is inferred from the register counts.
The normal generator now rebuilds the BF16 policy-1 and FP16 policy-20
dK/dV producers from FlyDSL-emitted IR with pinned AMD clang. The full
regeneration verified the launch ABI and descriptor catalog; the two
dK/dV objects match the archive byte-for-byte and all other object
digests were unchanged relative to the D64 regeneration
(`phase0-d128-codegen-regen.VemI41/`). This is source provenance,
not an installed timing result.

The source-only dQ probe isolated a scheduling difference, not an ABI
change. With the pinned November clang, loading K/V after the LDS reuse
barrier (instead of prefetching before it) reproduced the archived BF16
causal, FP16 causal, and FP16 plain dQ objects byte-for-byte. The same
probe reproduced the FP16 plain dK/dV object without a source change.
See `phase0-d128-barrier-probe.zeNORs/objects.json`. This did not change
the installed package or measure new GPU performance.

The normal source generator reproduced those four additional objects
byte-for-byte (`phase0-d128-transport-generated.n9sUc6/`), without changing
another backward executable, launch ABI, or shared descriptor. The three
changed backward payload directories (including a provenance-only prep
refresh) were staged in local DVC and synced to the standard tree and
recovery mirror (`phase0-provenance-dvc.4T1iYR/`). This is not a census result.

The standard generator also rebuilt four packed BF16 plain transpose
objects (D64 and D128, dK/dV and dQ) byte-for-byte. The new rows preserve
all incumbent executables and launch contracts. Policy 35 matches the
three measured packed MHA geometries; neighboring lengths and strided
gradients retain the ordinary split fallback. See
`phase0-bf16-plain-production.aWpQ9N/` and `phase0-bf16-plain-dvc.eegFgV/`.
The resulting strict AOTriton-OFF build passed descriptor and shard
validation and 56 focused host tests (`phase0-source-clean-off.b0cPjZ/`).
The installed split and decode save/load/execute round-trips both passed
on GPU3 (`phase0-source-clean-gpu3.epTSJx/serialization.log`).
Against the previous strict FlyDSL install, all three plain BF16
witnesses ran **1.585–1.631×** faster across GPU3 seeds 2 and 3
(`phase0-source-clean-gpu3.epTSJx/plain/qualification.json`). The five
D128 transport witnesses improved **1.097–1.380×**; the two D32 witnesses
improved **1.337–1.547×** (`stages/qualification.json` in the same run).
All 20 races verified stage IDs, independent FP64 and paired-stock
gradients, poisoned eager and dirty replay, exact workspace fit, and
rejection one byte below. These are targeted wins, not census results.
The FP64 oracle also verified sampled saved `O` and natural-log `Stats`
before checking backward gradients.

The strict AOTriton-OFF install cleared the **1.5147×** Phase 0
performance floor on both unforced GPU3 seeds, with all 518 graphs
comparable and only FlyDSL backward plans selected. AOTriton was only the
pinned external reference. See `phase0-source-clean-gpu3.epTSJx/gate.json`.

| GPU3 seed | Geomean | Aggregate | Stock / FlyDSL replay medians (s) | Below stock | >5% slower | Frozen 191 at or above stock |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 1.515365× | 3.293379× | 43.926 / 13.338 | 67 | 58 | 176/191 |
| 3 | 1.516032× | 3.291544× | 43.883 / 13.332 | 71 | 56 | 177/191 |

Each seed selected 473 split, 25 selective, and 20 decode plans. The
selection audit confirmed the 23 guarded split cases, 20 Q1 decode
cases at the archived workspace sizes, and 49 odd-pitch repacks in both
runs. The frozen replacement gate matched all 191 fixture digests and
operator mappings but did not pass strict parity. See
`phase0-source-clean-gpu3.epTSJx/selection-reconciliation.json`.
Fourteen of the 191 fixtures trailed stock on both seeds; fifteen
trailed on at least one. Use the installed baseline above for the next
FlyDSL-to-FlyDSL comparison, not the earlier private relink.

The two isolated D128 dispatch recoveries in
`phase0-d128-recovered-gpu3.oHs2yh/` selected the intended archived stages
without changing workspace. Packed BHSD FP16 plain `72e8053375a5fc48`
improved **1.691–1.708×** over the strict FlyDSL install (1.446–1.452×
stock); packed BSHD BF16 causal window `a99e6ad9b4c87601` improved
**1.713–1.715×** (1.157–1.158× stock).
`phase0-d256-owner-gpu3.QLl1Gg/races/qualification.json` isolated the
November D256 producer with prep and dQ held fixed: the six promoted
contracts improved **1.087–1.167×** across both seeds. The two S2048
controls were **0.882–0.888×** and retain bundled codegen; marginal
S4096 controls also retain bundled codegen. These are targeted races, not
a census of the combined dispatch change.

The combined strict AOTriton-OFF build
(`phase0-source-clean-off.JUfPxE/`) passed descriptor validation,
`flydsl_shard_check` and all 59 focused host tests. The ordinary
generator rebuilt the D256 policy-36 producer byte-for-byte and
preserved all 644 existing backward objects. The local descriptor
tree, recovery mirror, and local DVC cache carry the same payloads
(`phase0-d256-guarded-dvc.H7KMtA/`).
The combined GPU3 panel
(`phase0-guarded-gpu3.C0GC2I/panel/qualification.json`) passed paired and
independent FP64 gradients, poisoned eager and dirty replay, and exact
workspace fit and cap-minus-one rejection for 12 fixtures on both
seeds. Against the preceding strict install, both D128 routes improved
**1.698–1.717×**. The six long D256 contracts retained the same
executable under policy 36 and stayed within 3%; the two S2048
fallbacks restored bundled codegen and improved **1.132–1.138×**.
The preceding strict install already used pinned codegen for both
policies 8 and 19, unlike the bundled control in the earlier D256 race.

Both installed saved-plan round-trips passed (`serialization.log`). In
the unforced census (`phase0-guarded-gpu3.C0GC2I/gate.json`), seed 2
selected FlyDSL for **518/518** graphs at **1.521× geomean / 3.323×
aggregate** against external stock. Relative to the preceding standard
install, eight graphs changed dispatch IDs and six changed executable
bytes, all expected. The separate frozen replacement gate reached
**180/191** at strict stock parity on seed 2; it did not pass.

GPU3 seed 3 stopped after 286 validated graphs. The exit-137 setup
receipt is preserved in `seed3/interrupted.2EiUgd/`. GPU1 measured only
the 232 missing graphs on the same pinned AOTriton-OFF install.
`phase0-guarded-gpu1.WS5rJ5/missing-seed3.cdwMLi/reconciliation.json`
records **518/518 comparable, 1.524× geomean, and 180/191 at strict
stock parity**. Each graph was compared with stock on its own device;
this is mixed-device evidence, not a same-device seed-3 pass. The 511
duplicate seed-2 measurements were excluded from this score.

The [upstream FlyDSL search engine](https://github.com/ROCm/FlyDSL/tree/7dd0cc0c869f8356f834c1067c79e4c1fbe7d1b4)
replayed the recorded triplet panel offline. Exhaustive search of seed 2
selected the full archived triplet on all five witnesses; each was also
the measured winner on held-out seed 3, at 1.069–1.367× the FlyDSL
control (`phase0-search-replay.3JUxRR/summary.json`). This confirms the
ranking for the measured arms, not a new kernel search or a corpus win.

The six D128 objects together cover 97 distinct archived graphs.
Substituting the archived whole-graph timings for those 97 into the
1.4799× projection would reach only **1.5007×**. That model includes
other differences in the archive and is not an estimate of any single
stage's gain.

The normal FP16 D256 paired-relay generator rebuilt both archived
dK/dV objects with differences confined to the ELF linker comment
(`phase0-fp16-d256-source.epUHH8/records.json`). Both use 42,240 bytes
of LDS and have zero VGPR spills. Policy 30 is restricted to the
three previously measured dense contracts; the prior private
qualification used GPU1, not the required GPU3 pair. This is
code-object recovery, not a source-package performance result.

The standard AOTriton-OFF D64/D256 build selected all nine recovered
routes unforced on GPU3 seeds 2 and 3. Against the previous FlyDSL build
they ran 1.595–1.992× faster, and 1.002–1.539× versus stock. All 18
races checked the intended stage IDs, paired stock and independent FP64
gradients, poisoned eager and dirty replay, and the exact workspace
boundary (`phase0-d64-strict.BKi42g/qualification.sWpAsB/qualification.json`).
This is targeted installed evidence, not a corpus result.

The normal generator also rebuilt both D32 packed MHA dK/dV variants
with differences confined to the ELF linker comment (BF16 plain and
FP16 top-left causal). Both use 5,376 bytes of LDS with no VGPR spills
and retain the incumbent dQ stage. Policy 34 is limited to the measured
packed B4 H6/H6 Q512 K256 contract.

Reconciliation of all 87 archived digests finds 13 byte-identical,
55 differing only in the ELF linker comment, and 19 without a match
(`phase0-bf16-plain-production.aWpQ9N/archive-reconciliation.json`).
The unmatched objects include two reproducible November prep variants
that did not show repeatable wins in the triplet panel. Matching an
archived object does not prove that normal dispatch selects it.
The policy-36 rebuild raises the current catalog to 14 byte-identical
and 55 linker-comment-only matches; 18 do not have a source-catalog
match.

Offline recovery rebuilt the archived four-wave BF16 D128 ratio-16
head-packed dK/dV producer byte-for-byte from its retained FlyDSL
source and pinned November AMD clang
(`phase0-d128-headpacked-source.5dyP2M/`). The earlier causal BF16 D64
relay dK/dV and dQ rebuilds match their archived objects except for the
ELF linker comment (`phase0-d64-dq-rebuild.X1xD4O/`). The latter two
were not installed. Policy 37 brings the standard catalog to 15 exact
and 55 linker-comment-only matches, with 17 unmatched digests
(`phase0-guarded-gpu1.WS5rJ5/clean-policy37.DPOZ5H/archive-reconciliation.json`).

An isolated policy-37 port also reproduced that D128 object, including
the paired K32 score contractions. Full regeneration preserved all 645
incumbent backward objects and added only the new producer. The host
matcher accepted the measured packed ratio-16 geometry and rejected
neighboring contracts (`phase0-headpacked-current.j9eRlb/`). The isolated
AOTriton-OFF package selected policy 37 unforced on all four affected
graphs on GPU1 seeds 2 and 3, with prep, dQ and workspace unchanged.
All eight comparisons passed paired gradients, sampled FP64 checks,
poisoned eager execution, dirty replay, exact-fit execution and
cap-minus-one rejection. Whole-backward speedup was **1.237–1.272×**
over incumbent FlyDSL and **1.083–1.128×** over external stock
(`phase0-guarded-gpu1.WS5rJ5/policy37-panel/qualification.json`).
This qualifies the four routes in the isolated package, not a new
full-corpus or production parity result.

The clean AOTriton-OFF build (`phase0-source-clean-off.CLaFb3/`) passed
59 focused host tests and matched all 606 backward descriptors and
their executable digests from the qualified package. On GPU1, the
clean install passed all eight targeted comparisons at **1.232–1.269×**
over incumbent FlyDSL and **1.083–1.131×** over pinned stock, plus both
saved-plan round-trips
(`phase0-guarded-gpu1.WS5rJ5/clean-policy37.DPOZ5H/`). No unchanged
corpus graphs were rerun for this install.

Substituting the four clean-install ratios into the unchanged-build
ledgers gives **1.524×** for seed 2 and **1.526×** for seed 3, with
**184/191** at strict parity in either ledger. These are mixed-device
projections, not full-corpus measurements of the clean install. Seven
frozen fixtures would still be below stock.

The remaining seed-3 misses, ranked by stock-relative speed, are
`2a34cec7c7c5b405` (0.679×), `6cc3f681f55d7080` (0.827×),
`fb7f3b11174d2a9d` (0.869×), `2b9eab33d4cfce94` (0.881×),
`e38f149f383cc907` (0.948×), `5b56f1eedf2d0bf8` (0.965×), and
`89f71cab2ee6144c` (0.966×). Start with the rebuilt D64 relay pair for
`2a34cec7c7c5b405`: compare the producer and dQ separately before
testing the pair, so a gain is attributable to the changed stage.
The archived pair reached **1.013×** and **1.018×** over stock in the
prior GPU3 `d64-relay/recheck-gpu3` and `d64-qualified/census-gpu3`
receipts under `flydsl-replace-191/`. Both used the archived triplet;
neither isolates a stage or establishes a repeatable margin on the
current clean install.

The targeted GPU1 triplet comparison against the clean install passed
paired and sampled FP64 gradients, poisoned eager execution, dirty replay,
and exact-fit/cap-minus-one checks on both seeds. The retained relay
triplet was **1.514–1.534×** faster than the clean incumbent, but reached
only **1.0058×** and **0.9984×** versus stock
(`phase0-guarded-gpu1.WS5rJ5/d64-relay-panel/qualification.json`).
It therefore recovers most of this regression but does not close strict
two-seed stock parity. No D64 route was promoted from this comparison.

Independent catalog copies exposed no stage-pair dependency. With the
catalog root pinned, the dK/dV-only swap delivered **1.298–1.301×**
whole-backward speedup over the incumbent; dQ alone delivered
**1.118–1.149×**. Both passed the same correctness, replay and cap checks
but stayed below stock. Section-level ELF comparisons found only the
intended gradient executable differed beyond the linker comment
(`phase0-guarded-gpu1.WS5rJ5/d64-relay-isolated.XjGLMA/`). The earlier
catalog-pruning controls were invalid because their hardlinked descriptor
files were not independent; the archived catalogs were restored to their
pinned SHA-256 digests.

Swapping one TDM stage at a time against the relay triplet favored the
short Q64/BK32 producer: **1.366–1.413×** versus relay, compared with
**1.332–1.343×** for the long Q32/BK64 producer and **1.044–1.102×**
for TDM dQ alone (`phase0-guarded-gpu1.WS5rJ5/d64-tdm-panel.WnFIuo/`).
The production matcher now admits the packed B2 H32/H32 S512 fixture
for policies 22 and 21. In the relinked clean install, both policies
selected unforced at unchanged prep and 262,144 bytes of workspace.
Both GPU1 seeds passed paired gradients, the sampled FP64 oracle,
poisoned eager execution, dirty replay, and exact-fit/cap-minus-one
checks. Replay improved from **115–117 µs to 48–51 µs**:
**2.292–2.422×** over incumbent and **1.572–1.601×** over stock
(`phase0-d64-tdm-dispatch.XWsJOS/panel/qualification.json`). No new
device objects or DVC pointers are needed. The matcher test also checks
that the neighboring H32/H16 geometry falls back.

The packed BF16 D128 H9 Q985/K62208 rectangle now admits the existing
policy-17 paired K32 producer. Unforced dispatch moves from split to
selective; the prep and dQ descriptor IDs change but their executable
digests and 71,168 bytes of workspace do not. On GPU1 the two seeds
passed the same correctness, replay and cap checks, at **1.613–1.614×**
over FlyDSL and **1.423–1.424×** over stock. The two focused host
matcher tests passed, including the neighboring Q984 fallback
(`phase0-d128-q985-relay.QM0VZ2/`).

For the packed B1 H64/Hkv4 or H64/Hkv8 S8192 top-left causal squares,
policy 24 replaces only dQ. All four GPU1 comparisons passed paired
gradients, sampled FP64, poison and replay checks, exact fit and
cap-minus-one rejection, with no workspace change. Whole-backward
speedup was **1.346–1.451×** over FlyDSL and **1.272–1.382×** over
stock. The host matcher accepted both head groups and kept S4096 on
its existing dQ route (`phase0-d128-s8192-tdm-dq.ORDOsy/`).

Policy 38 adds the H64/Hkv8 S512 head-packed producer. Regeneration
preserved all 646 incumbent objects and rebuilt the archived object
byte-for-byte. The standard AOTriton-OFF install selected it unforced
at **1.209–1.216×** over incumbent FlyDSL and **1.062–1.065×** over stock
on GPU1. Prep, dQ and 262,144 bytes of workspace stayed unchanged.
Both comparisons passed the gradient, FP64, poison, replay and cap
checks; the standard build passed the matcher, shard validation and
both saved-plan round-trips (`phase0-d128-ratio8-source.B8oNLZ/`).

Reusing 509 unchanged graph ratios per seed and substituting nine
measured routes projects **1.530×/1.533×** for seeds 2/3 and
**189/191** at strict parity for both. This is not another full
census. `6cc3f681f55d7080` and `89f71cab2ee6144c` remain below stock.
The archive audit accounts for all 87 digests: 16 exact, 55 differing
only in the ELF linker comment, and 16 unmatched in the standard
catalog (`phase0-d128-ratio8-source.B8oNLZ/archive-reconciliation.json`).

Both remaining misses cleared parity in private GPU1 stage swaps with
prep, dQ and workspace held fixed. For `6cc3f681f55d7080`, the archived
interval producer reached **1.441–1.465× stock**; for `89f71cab2ee6144c`,
the byte-identical source rebuild of the archived Q64/BK32 producer
reached **1.030–1.034× stock**. Both passed the paired-gradient, FP64,
poison, replay and workspace checks. The private Q64 binding used its
actual Q64/BK32 launch geometry after the Q32 policy correctly rejected
it. Neither result establishes standard dispatch
(`phase0-guarded-gpu1.WS5rJ5/final-two.c8Y27q/`).

The standard install now recovers both routes without private objects.
The existing policy-18 paired producer serves the packed H64/Hkv4
Q2048/K16384 prefix at **1.455–1.458×** over FlyDSL and **1.207–1.208×**
over stock. The source-generated policy-39 Q64/BK32 object serves the
packed H40/Hkv8 S1024 square at **1.071×** over FlyDSL and **1.035×**
over stock. Both select unforced on both GPU1 seeds, with unchanged
prep, dQ and workspace. The installed panel passed the gradient,
FP64, poison, replay and workspace checks. The standard build passed
the Q64 and prefix matcher tests, shard validation, and both saved-plan
round-trips (`phase0-d128-q64-production.A6QmWB/`).

Reusing 507 unchanged ratios and substituting the 11 targeted results
per seed gives **1.531×/1.534×** geomean and **191/191** strict parity
on both reconciled ledgers. This is not a new full census. The standard
catalog accounts for all 87 archived digests: 17 exact, 55 linker-comment
variants, and 15 without a source-catalog match. The slot audit maps all
645 archived stage uses per seed to their effective standard selection
(269 exact, 185 comment-only, 191 different executables). The two latest
receipts are `scoped-reconciliation.json` and
`archive-selection-reconciliation.json` under `phase0-d128-q64-production.A6QmWB/`.

Phase 0 checkpoints the verified standard baseline. The 15 unmatched
archive digests and a fresh final full-corpus qualification remain
Phase 6 gates; the scoped reconciliation does not pass those gates.

### Phase 1: MQA occupancy and odd-length backward

The installed AOTriton-OFF package cleared 1.10× external stock on
all nine frozen witnesses on both GPU1 seeds. It chooses deterministic
splits only on the measured regions: BF16 D64 uses C8/C4/C2 or unsplit
as the cap and geometry permit; FP16 D256 uses C8/C4/tuned unsplit.
Short BF16 D256 is faster unsplit. Padded D64 short causal and odd
MHA reuse TDM objects. Dense D128 Q256/K4096 clips the dK/dV
launch to visible keys and zeros the packed output suffix; the tuned
dQ is needed to clear the target. Merely clipping K, or splitting the
plain odd-length interior from its tail, did not yield the required
repeatable win.

| Witness | Engine route | vs external stock (seeds 2 / 3) | vs Phase 0 FlyDSL (seeds 2 / 3) | Total workspace |
|---|---|---:|---:|---:|
| `c09f4b11` | D64 plain C4 | 1.850× / 1.901× | 3.091× / 3.134× | 8,650,752 B |
| `e7f5ce77` | D64 causal C4 | 1.690× / 2.617× | 3.263× / 3.533× | 8,650,752 B |
| `c3d9d19f` | D64 causal C8 | 1.763× / 1.547× | 4.660× / 3.212× | 4,255,744 B |
| `9f639b85` | D64 plain C8 + short dQ | 1.825× / 1.252× | 5.336× / 3.107× | 4,259,840 B |
| `527e2225` | FP16 D256 causal C8 + short dQ | 1.530× / 1.125× | 3.823× / 2.577× | 16,842,752 B |
| `9343c65b` | BF16 D256 plain unsplit | 1.188× / 1.202× | 2.664× / 2.700× | 32,768 B |
| `df99c571` | D64 padded causal TDM producer | 1.222× / 1.325× | 2.126× / 1.863× | 16,384 B |
| `b9999781` | D64 odd-length MHA TDM | 1.368× / 1.445× | 2.854× / 2.708× | 65,536 B |
| `0d8eafcb` | D128 visible-prefix producer + TDM dQ | 1.244× / 1.247× | 2.467× / 2.463× | 65,536 B |

All 78 arms passed paired-stock gradients, sampled FP64 O/Stats and
gradients, output-tail checks, poisoned eager execution, and two dirty
HIP graph replays. Exact fits and cap-minus-one fallbacks selected
the expected stages. BF16 D64 C4 and FP16 D256 C8 passed both saved-plan
formats. Four host matcher tests, descriptor generation, and the
packed-shard check passed. The audit preserved all incumbent objects
and matched each newly selected producer and dQ to the measured raw
executables. Receipts and payload digests:
`phase1-final-payload.MCnBBQ/installed-gpu1.oZxXHA/`,
`runtime-sha256.txt`, and `dvc-local.tsv` under the same payload root.

Substituting the nine final ratios while reusing 509 Phase 0 ratios
projects **1.562× / 1.561×** backward geomean (from 1.531× / 1.534×).
This is not another 518-graph census. The 1.75× geomean and 4× aggregate
targets remain open; the nine wins alone cannot close them.

### Phase 2: direct odd-width Q1 backward

The installed AOTriton-OFF package selected direct FlyDSL decode
unforced on all seven padded B4/H9 Q1/K147 D59/D111 witnesses.
Across both GPU1 seeds, the 28 default/exact-cap arms ran
**4.083–9.297×** faster than external stock. FP64 saved-state and
gradient comparisons, zero tails, and poisoned eager/dirty replay passed.
The BF16 D111 round-trip exercised empty query and key batches and
both saved-plan formats; cap minus one rejected the decode plan.

There are no global pack/unpack buffers. Workspace is limited to the
ordered FP32 dQ partials (92,160–681,984 B). The standard build and
packed-shard check passed; the seven source-generated producer/merge
pairs match the raw executable bytes. See `phase2-odd-decode.YL3T1v/`
for the raw guard-band checks, `installed-gpu1.HB4W4X/` for the
installed panel, and `installed-gpu1.22Y9kX/serialization.log` for the
saved-plan test. Substituting only these seven ratios into the
Phase 1 ledgers projects **1.599× / 1.598×** backward geomean.

The decode catalog also supports runtime widths 1–128 on the same
padded packed B4/H9 Q1/K147 MHA contract. Four FP32 partial pitches
cover FP16/BF16, plain and top-left causal. The original 27
producer/merge pairs regenerate byte-for-byte; the exact D59/D111
rows retain precedence. Installed serialization and cap tests
exercise D17, D61, D65 and D128 (`phase2-generic-q1.HvuKAQ/`).
The final install retained the expected exact IDs on all 28 GPU1
default/exact-cap arms, at **3.961–9.172×** external stock.
`complete-q1.OTxseW/panel/results.json` reconciles the completed arms
with the interrupted run. One exact-cap worker exited with SIGSEGV
before writing a receipt; the isolated rerun did not reproduce it.

### Phase 2: zero-workspace multi-query training

The standard AOTriton-OFF install serves tight FP16 D59, causal BF16
D111 and FP16 D203 without global head packing, in forward and
backward. Forward stores physical columns only; backward uses two
gradient launches and recomputes Delta from the actual saved O/dO.
Packed plans remain the default because they are faster. For backward,
the zero-cap route was still faster than external stock on both seeds.

| Width | Default scratch FWD / BWD | Zero-cap FWD replay (µs) | Zero-cap BWD replay (µs) |
|---|---:|---:|---:|
| D59 | 24.0 / 48.4 MiB | 243–244 | 662–666 |
| D111 | 42.0 / 84.4 MiB | 421–423 | 1,386–1,403 |
| D203 | 118.7 / 238.4 MiB | 1,551–1,595 | 6,601–6,614 |

The GPU1 seed-2/3 panel checked sampled FP64 O/Stats and dQ/dK/dV,
paired-stock gradients, guard bands and poisoned replay using the
actual direct forward O/Stats. A C++ zero-cap test chose the fallback
without pinning and restored both saved-plan formats. Its empty-LSE
batch exposed a fast-math issue in the first candidate; the final
objects detect the sentinel by its bits and mask probabilities
explicitly. See `phase2-odd-fwd-paired.TMmP30/installed-gpu1.egDqqu/`
and `phase2-empty-row.7tcDav/installed-gpu1.zHdJcy/`. These fallback
latencies do not replace the unbounded census ratios.

### Phase 3: full-precision WMMA backward

The strict AOTriton-OFF build used the relocated November SDK
(`/data1/sgundabo/rocm-10.3.0a202611277`). Its clang revision and
bitcode/compiler digest match the pinned device-codegen manifest.
GPU1 seeds 2 and 3 used the installed provider, not raw launches.

| Witness | Stock / provider (seeds 2 / 3) | Replay (µs, seeds 2 / 3) | Workspace |
|---|---:|---:|---:|
| `1a25a7a7`, D32 S128 | 1.257× / 1.262× | 49.2 / 50.9 | 262,144 B |
| `012ea342`, D64 S256 B64 | 1.676× / 1.683× | 255.9 / 256.2 | 1,048,576 B |
| `2c924f7f`, D64 S256 B16 | 1.594× / 1.553× | 132.8 / 136.0 | 524,288 B |
| `99186237`, D203 GQA | 1.506× / 1.682× | 973.1 / 871.4 | 18,028,624 B |
| `b25f0a6b`, D128 S512 | 2.288× / 2.289× | 1,821.7 / 1,822.1 | 2,097,152 B |

The D64/D128 producer uses TDM to stage aligned tiles; D128 keeps
the existing prep and dQ. D203 splits dK/dV per query head and merges
five ordered FP32 partials per KV head. One byte below exact fit it
uses the unsplit producer, retaining the tuned dQ at 8,625,664 B.
The installed panel passed paired-stock and sampled FP64 gradients
and poisoned eager/dirty replay. Both saved-plan formats passed for
D203. See `phase3-fp32-wmma.GdhvT0/november-gpu1.WCEs8N/` and
`november-runtime-sha256.txt` in the same campaign root.

The runtime WMMA rows extend dense FP32 coverage to tight pitches
and arbitrary widths through 256, including rectangular plain and
top-left causal graphs. They rank behind compatible incumbent rows.
The four synthetic odd-width fixtures (D29/D59/D111/D219) pass
installed dispatch, paired stock and FP64 gradients, exact cap
and cap-minus-one checks, guard bands and dirty replay on both
seeds. They are coverage, not wins: all four trail stock in the
tested geometries. The causal D256 producer bucket spills; its
latency is not evidence for the planned native long-sequence path.
Final receipts: `phase3-fp32-wmma.GdhvT0/runtime-ranked-gpu1.oKyNMF/`
(10 target arms and 16 runtime coverage arms).

### Phase 4: native gfx1250 backward transport

On packed B2/H64/Hkv8 S32768, separate producer waves prefetch Q and
dO into a three-slot LDS ring in dK/dV and K and V into another ring
in dQ. At plain B1/H40/Hkv40 S75600, only dQ changes; the Q tail is
not a full producer tile. Masked or misaligned tiles use the existing
cooperative loads. Prep, launch ABI, and caller workspace are unchanged.

| Witness | Stock / installed (seeds 2 / 3) | Installed replay (ms, seeds 2 / 3) | Workspace |
|---|---:|---:|---:|
| `7d11c598`, causal S32768 GQA8 | 2.331× / 2.339× | 176.02 / 175.68 | 33,554,432 B |
| `23cf4bf0`, plain S32768 GQA8 | 2.201× / 2.202× | 336.99 / 337.10 | 33,554,432 B |
| `4f50ad43`, plain S75600 MHA | 1.916× / 1.913× | 588.65 / 588.37 | 24,192,000 B |

The installed AOTriton-OFF GPU1 panel selected the expected slots
unforced on both seeds and at exact workspace. Cap minus one rejected
the selected engine. Paired gradients, sampled FP64, poisoned eager
execution, and two bitwise dirty replays passed. The source generator
matched all four measured executables after excluding `.comment`;
all incumbent payloads were preserved. D64 was within 1% of incumbent,
and D256 was slower with the larger ring, so neither changed dispatch.
The existing shared-workspace saved-plan integration test also passed.
Receipts: `phase4-native-tdm.k8i8sa/{source.Efdmp0,installed.6DCgnj}`.

On four BF16 D192 Q/K and D128 V/O B2 MHA witnesses, policy 57 changes
only dQ. It uses narrower V/dO staging and one contraction shard.
Plain H64 uses two TDM slots; causal H128 retains cooperative staging
because the TDM probes spilled. At S16384 and S32768 the matched raw
stage races saved 0.726–0.739 s across the four whole calls.

| Witness | Installed replay (ms, seeds 2 / 3) | Stock / installed (seeds 2 / 3) | Workspace |
|---|---:|---:|---:|
| `0b9b1b8d`, plain S16384 | 285.00 / 285.06 | 8.165× / 8.164× | 16,777,216 B |
| `4a54a723`, causal S16384 | 329.90 / 328.44 | 6.548× / 6.552× | 33,554,432 B |
| `73c72ce8`, plain S32768 | 1,126.40 / 1,124.21 | 7.444× / 7.459× | 33,554,432 B |
| `7f905382`, causal S32768 | 1,284.18 / 1,280.16 | 6.470× / 6.489× | 67,108,864 B |

Both GPU3 seeds passed unforced and exact-cap installed dispatch,
cap-minus-one rejection, paired gradients, sampled FP64, and bitwise
dirty replay. Prep and dK/dV selections did not change. See
`phase4-mixed-dq.ftx5py/{gpu3.T8LfHU,missing-seed.Sea1q8,installed.kZgaGo,formatted.ZJboz9}`.
Phase 4 is `50e00c9bac`. Six local code objects were added across
D128 and D192. No DVC payload was published.

### Phase 5: AOTriton-OFF forward crossovers

The pre-Phase-5 OFF baseline attempted all 586 forward graphs on GPU3.
After retrying only the Llama setup timeout, 399 paired graphs were
comparable: **2.842× geomean**, **13.15097× aggregate** (20.139 s
stock / 1.531 s FlyDSL), 37 below parity and 29 more than 5% slower.
Non-comparable: 120 padded-output mismatches and 67 unsupported stock
mappings. See `phase5-fwd-complete-baseline.xXeMzj/baseline-summary.json`.

The general FlyDSL engine now has a four-wave M64/N64, two-column-split
FP32 WMMA schedule for short unmasked packed BHSD/BSHD GQA near D203.
Both attention products keep FP32 arithmetic. Loads zero missing
columns and stores write only the physical width. No head-padding
launch or workspace is needed; other contracts keep the prior paths.

GPU3 source probes cut D203 from 84.39–84.56 µs to 43.34–43.68 µs
versus the installed OFF incumbent. Three D197/D219/D225 holdouts
improved 1.89–2.02× over the incumbent on both seeds. The installed GPU1
panel selected the new object unforced at zero workspace on all four
shapes. Paired O/Stats checks, sampled FP64, output guard bands and
two bitwise dirty replays passed. These shapes still trail stock;
the D203 installed replay was 43.03–43.20 µs versus 24.20–24.47 µs.
The full forward generator preserved all 239 incumbent executables.
See `phase5-forward-tails.ZlM6dH/{holdouts-gpu3.mpiLq4,installed.nZcpE4}`.

The four new 16-bit transport objects extend K-TDM and V-transpose
to dense top-left causal D64/D64 and mixed D192/D128. The existing
D256 object is selected across its aligned packed region. On six held-out
GPU3 shapes the new unforced routes used zero workspace, selected the
expected object at cap zero, and ran 1.24–2.07× as fast as the previous
default in same-device runs. Independent FP64, dirty replay and all
12 paired-stock O/Stats comparisons passed. The longer D192 Q1536
control retained prefill. See `phase5-forward-transport.Cgnqdg/installed.ivUorb/`.

Short FP16 D64 squares and small causal D59 MHA now prefer the faster
existing general schedule, including the qualified Stats variants.
FP16 D64 Q256/K512 and plain BF16 D59 retain prefill. The new M64/N64
D128 prototypes did not beat the existing general kernel. Bias,
dropout, nonfinite padded and ragged transport probes passed independent
numerical checks, but no default dispatch was changed for those features.
The GPU3 FP32 proof selected at cap zero; K705 kept the padded path
and rejected zero cap (`phase5-forward-tails.ZlM6dH/installed.nZcpE4/gpu3.n0NmQI`).

Do not generalize carry-zero by width and group alone. On six GPU1
BF16/FP16 D128 holdouts with different sequence lengths, GQA ratios,
scale, and Stats, the best carry-zero arm was slower than the installed
default on both seeds. The installed BF16 D111 route was also faster
than the four tested direct-width schedules. Keep those incumbents.
Receipts: `phase5-carry-holdout-gpu1.lZWt6H` and
`phase5-forward-tails.ZlM6dH/screen-gpu3.BsErzN`.

For each passing source census seed the audit attributed all 645
archived stage uses: 257 byte-identical, 189 differing only in the
linker comment, and 199 selecting a different executable. Meeting the
performance floor does not mean every archived stage was reproduced.

Repeated builds exposed nondeterministic merge-object hashes in the
SDK's implicit HIP compilation-unit ID. Pinning one ID per split count
produced byte-identical C2/C3/C4 merges across different source and
output paths, with identical code, constants and launch notes to the
unpinned build from the same SDK (`phase0-merge-cuid.BKamSM/`).

[INFERENCE] Substituting the archived timings for the three FP16 D256
graphs and the six disjoint D64 relay/TDM graphs into the 97-graph D128
projection would reach roughly **1.5157×**. This identifies a recovery
panel, not a measured result or a prediction that all three cohorts
will recover under the standard toolchain.

### Phase 6: clean AOTriton-OFF qualification

| Phase | Local checkpoint |
|---|---|
| 0 — source recovery and serialization | `3d0191189f8` |
| 1 — MQA occupancy and odd sequence lengths | `44f4cae1298` |
| 2 — tight-pitch training and odd-width decode | `a50a757024d` |
| 3 — full-precision WMMA backward | `c4788f1310` |
| 4 — backward tile transport | `50e00c9bac` |
| 5 — forward transport and dispatch crossovers | `bf1d7e6845` |
| 6 — strict-build helper payload pins | `2fa8dd3e95` |

The strict build used the relocated November ROCm 10.3.0 SDK.
`phase6-clean-qualification.Nx5Hr4/release.kXNBra/runtime-sha256.txt`
pins the backend, provider and installed gfx1250 kpack. The initial
changed-file pre-commit gate passed. The full host and GPU gates did not:
the per-object backward tests supplied short, generic graphs to 131
guarded dK/dV and dQ objects and never reached those launches. The shared
forward decode tests also ask the two concrete objects for generic RDNA
features they do not advertise. Neither failure demonstrates a numerical
comparison failure for those objects.

Both corrected decode tests passed on GPU0 (`gpu0-focused-clean.log`):
the two forward BF16 D128/D256 objects matched the reference, and
padded backward selected the native zero-workspace plan and overwrote
the gradients in eager execution and graph replay. The test sources
are pinned in `decode-test-sources.sha256`; neither change modifies
the installed backend, plugin or kpack.

The pinned-backend conformance retry on GPU0 passed 12 selected forward
cases and 15 selected backward cases. The alternate-engine and pair
passes also exited successfully (`conformance-gpu0-clean-{forward,backward}.log`).
This is selected conformance, not the full host/GPU suite gate.

#### Final GPU3 paired censuses

The strict OFF install used external stock AOTriton only as the
comparator. Times are summed replay medians, not test-run wall time.

| Corpus and seed | Comparable / attempted | Geomean | Aggregate | Stock / provider (s) | Below stock | >5% slower |
|---|---:|---:|---:|---:|---:|---:|
| BWD 2 | 518 / 518 | 1.653× | 3.602× | 43.866 / 12.179 | 36 | 30 |
| BWD 3 | 518 / 518 | 1.651× | 3.602× | 43.830 / 12.169 | 38 | 29 |
| FWD 2 | 399 / 586 | 2.851× | 13.152× | 20.123 / 1.530 | 36 | 30 |
| FWD 3 | 399 / 586 | 2.857× | 13.154× | 20.119 / 1.530 | 35 | 32 |

Backward saved 1.373 s per seed against the matching Phase 0 source
census and cleared the frozen 191/191 replacement gate on both seeds.
It missed the 1.75× geomean and 4× aggregate targets. Forward met the
2.3× geomean target on the unchanged 399-graph comparable set. The
other 187 were not counted as passes: 120 padded-output mismatches
and 67 unsupported stock mappings on each seed.
An independent GPU1 audit covered all 120 exclusions on both seeds.
Active outputs and the other compared fields passed; external stock
left all padded O elements at the NaN poison, and FlyDSL wrote zero
(`padded-contract-gpu1.5befs7eh/`). The frozen paired score still
excludes these 120 rows.
Against the pre-Phase-5 OFF baseline, forward saved 1.26/1.83 ms in
summed replay medians (seeds 2/3). The receipt also lists 34/30 paired
provider timings more than 5% slower; those are measured differences,
not individually confirmed regressions.

The final receipts are `combined-census-score.json`,
`backward-loss-slots.json` and `archive-dispositions.json` beside
`resume-forward.sh` in the relocated forward results directory.

`phase6-clean-qualification.Nx5Hr4/archive-delta-final.json` accounts for
all 87 historical backward objects: 17 exact, 55 differing only in the
ELF linker comment and 15 different executables. None of the 15 matched
the current loadable sections. The final GPU3 audit attributed every
use of all 15 to stock-parity standard-package stages on both seeds.
These are performance replacements, not regenerated archive digests.

The donor-plan audit and four offline November-clang prep rebuilds are
in `archive-donor-provenance.json` and `archived-prep-source-rebuild.json`.
The four prep rebuilds match the archived launch signatures and resource
metadata, but not the file digests; they are not replacements.

#### Mixed-width backward after the census

The matcher now also admits the existing policy-57 dQ objects for
packed BF16 B2 MHA D192/D128 at causal H64 S32768 and plain H128
S16384. Only dQ changes. The causal object uses cooperative loads,
and the plain object uses two-slot TDM. No code objects or DVC
pointers changed.

| Witness | Census replay (ms, seeds 2 / 3) | Updated installed replay (ms, seeds 2 / 3) |
|---|---:|---:|
| `f6ab39b2ee1f58d4` | 1205.47 / 1205.94 | 1092.01 / 1093.87 |
| `a197cc97591298e9` | 1140.82 / 1141.67 | 961.94 / 962.16 |

Both GPU3 seeds passed unforced and exact-cap selection, rejection at
33,554,431 bytes, paired-stock gradients, sampled FP64, and two dirty
replays. Workspace remained 33,554,432 bytes. The host matcher keeps
unqualified neighboring shapes on the incumbent. Substituting these
two latencies into each completed census saves 292.34/291.58 ms and
projects 3.690× aggregate on either seed. This is not a new 518-graph
census and does not pass the 4× gate. See `mixed-width-holdout.lktyzcx6/`
and `mixed-width-installed-receipts/` beside `resume-forward.sh`.

Kernel traces in `stage-profile.nQ0b0S/` attributed 72–88% of
backward time on the four largest mixed-width witnesses to dK/dV.
The same two added contracts now also admit the existing policy-5
native K32 producer. The producer and dQ routes use already-shipped
objects; no DVC change is needed. All four installed GPU3 comparisons
passed the same gradient, replay, selection, and cap checks as above.
The causal witness measured 634.72/637.28 ms and the plain witness
574.16/573.45 ms. Substituting these two results into the completed
censuses saves about 1.137 s per seed and projects 3.973× aggregate.
The fresh census is separate from this projection. See
`producer-installed-receipts/` beside `resume-forward.sh`.
Selected forward and backward conformance also passed on GPU1 with
the updated producer install (`producer-conformance-gpu1.2a4jtY/`).

The eight-wave Q32/KV128 producer passed numerical checks on two
GPU0 witnesses but was 18–26% slower on both seeds. The four-wave
incumbents retain their selection (`producer-tile-gpu0.6xt4e_u4/`).

#### Ring transport after the census

The same installed ring objects now cover the measured packed BF16
D128 regimes below. Prep, workspace, launch ABI, objects, and DVC
pointers are unchanged. Focused host matcher checks passed.

| Scope | New slots | Installed qualification |
|---|---|---|
| B2 H64/Hkv8 S16384, plain and top-left causal | dK/dV and dQ | GPU0, both seeds: 87.20–87.24 ms plain and 46.70–46.83 ms causal |
| Dense square top-left causal interval GQA, S2048/4096/8192 | dK/dV and dQ | GPU1, 22 graphs on each seed: 1.924× / 1.928× geomean vs stock |
| Packed plain B16 H64/Hkv8 S8192 | dK/dV and dQ | GPU0, both seeds: 173.62–173.92 ms |
| Packed plain B1 H40 MHA S48360 | dQ only | GPU0, both seeds: 243.40–243.47 ms; the producer retains its tail path |
| Existing packed causal D128 recovered relay regime | dK/dV only | GPU1, 14 graphs on each seed; dQ unchanged |

Each installed panel checked unforced slot IDs, paired-stock and
sampled FP64 gradients, dirty replay, exact fit, and rejection one
byte below. The square interval expansion excludes rectangular and
split-KV cases. See `ring-16k-installed-receipts-gpu0/`,
`interval-ring-installed-receipts/`, `plain-ring-installed-receipts/`
and `relay-ring-installed-receipts/` beside `resume-forward.sh`.

Substituting the qualified mixed-width timings and scaling the GPU3
baseline by same-device ring speedups for the first 28 changed graphs
projects 4.103× aggregate and 1.696–1.698× geomean. This projection
does not include the 14 producer-only routes and is not a measured
census or release-gate pass.

#### Relay-ring install: complete backward census

Both seeds exercised the same pinned installed catalog, backend,
provider, stock release, and 518 graph digests. Each graph was paired
with stock on its own GPU.

| GPU / seed | Comparable | Geomean | Aggregate | Stock / provider (s) | Below stock | >5% slower |
|---|---:|---:|---:|---:|---:|---:|
| GPU0 / 2 | 518 / 518 | 1.706× | 4.118× | 44.198 / 10.733 | 35 | 32 |
| GPU3 / 3 | 518 / 518 | 1.699× | 4.080× | 43.753 / 10.725 | 36 | 29 |

All paired gradients passed. Each seed selected 42 different stage
triplets versus the first strict OFF census, kept 191/191 replacement
graphs at stock parity, and retained parity for all 15 archived-object
replacements. The 4× aggregate target passed on both devices; the
1.75× geomean target did not. See `relay-ring-complete-backward.json`
beside `resume-forward.sh`.

The same relay-ring install ran both complete forward seeds on GPU1
(`relay-forward-gpu1.IK9Kos/`). Across the unchanged 399 comparable
graphs, seed 2 reached 2.859× geomean and 13.166× aggregate; seed 3
reached 2.861× and 13.161×. Neither run added an exclusion.

#### Expanded D128 ring candidate

The next install reused the same ring objects for 24 more aligned
causal MHA, GQA, and one prefix graph, four aligned plain MHA
squares, and three plain prefixes (dQ only). Split-KV producers and
unqualified layouts retain their incumbents. All 62 installed
comparisons across these 31 graphs and two seeds passed unforced
selection, paired gradients, sampled FP64, poisoned eager and dirty
replay, exact-cap selection, and cap-minus-one rejection.

Substituting these measured latencies into the corresponding device's
completed backward census projects 4.237–4.272× aggregate and
1.743–1.751× geomean. The separate pre-FP16 censuses each completed
all 518 graphs: GPU0 seed 2 measured 1.7485× geomean and 4.270×
aggregate; GPU3 seed 3 measured 1.741× and 4.235×. Both retained
191/191 replacement parity and selected 31 changed triplets versus
the relay-ring install. See `release-bwd-gpu0-seed2.fsspTa/` and
`release-bwd-gpu3-seed3.nsWwcu/`, and the targeted panels in
`causal-ring-expanded-receipts/` and `plain-seven-ring-installed-receipts/`.
The native gfx1250 SDPA integration lane passed 21 tests with two
expected zero-workspace serialization skips on GPU1
(`latest-native-integration-gpu1.log`); the full suite remains open.

#### FP16 D128 producer ring candidate

Policies 58 and 59 change only dK/dV on the existing packed FP16
D128 causal GQA transpose regimes. They preserve the incumbent MHA,
padded, rectangular, and nonmatching layout paths. The two source
builds reproduce the successful producer objects byte-for-byte.

The private, same-device races changed only the producer: 21 policy-20
graphs on GPU0 improved 1.145× geomean over their controls; 12 policy-29
graphs on GPU1 improved 1.103×. Every graph passed both seeds, paired
gradients, sampled FP64, and poisoned eager and dirty replay.

The strict package in `f16-release.nxrEK3/` adds exactly two descriptor
rows and preserves all incumbents. `check_shards.py` passed. Its GPU1
installed panel passed 33 graphs × two seeds, including unforced
selection of the two new IDs, unchanged prep/dQ and workspace,
independent FP64, replay, and cap-minus-one rejection.

On the exact FP16 package, both GPU1 forward seeds attempted all 586
graphs. On the same 399 comparable graphs, seeds 2/3 measured
2.862× / 2.863× geomean and 13.177× / 13.153× aggregate. No graph
became newly non-comparable. See `f16-release-forward-gpu1.DS7UVD/`
and `final-f16-forward-scores.json`.

On that same package, both backward censuses completed all 518
matched graphs. Each graph was paired with stock on its own GPU.

| GPU / seed | Comparable | Geomean | Aggregate | Stock / provider (s) | Below stock | >5% slower |
|---|---:|---:|---:|---:|---:|---:|
| GPU0 / 2 | 518 / 518 | 1.7630× | 4.281× | 44.197 / 10.323 | 33 | 31 |
| GPU3 / 3 | 518 / 518 | 1.7535× | 4.243× | 43.793 / 10.320 | 38 | 30 |

Both censuses passed the 1.75× geomean and 4× aggregate goals,
all paired gradients, the frozen 191/191 replacement check, and
15/15 archived executable replacement parity. The 33 changed
selections match the FP16 qualification scope. See
`release-bwd-gpu0-seed2.h516Y4/`, `release-bwd-gpu3-seed3.VICmFw/`,
and `final-f16-backward-scores.json`.

Selected final-package conformance passed on GPU3
(`final-f16-conformance-gpu3.iMjfgl/`). Final native SDPA integration
on GPU1 passed 21 tests with two expected zero-workspace serialization
skips (`final-f16-native-integration-gpu1.log`).

Before the per-object fixture repairs, the packed catalog's provider
unit run passed 3,777 tests, skipped 551 and failed six backward per-object tests
(`final-f16-provider-unit-gpu3.log`). The failures share a fixture
construction gap: 118 distinct objects rejected the generated
graphs before reference execution. The final 518-graph census
selected and gradient-checked 78 of those objects; it did not select
the other 40. See `final-f16-backward-fixture-gap.json` for that
distinction. The corrected catalog's passing rerun is recorded below.

#### Per-object failure tracker

| Fixture batch | Host admission on the final catalog | GPU status |
|---|---|---|
| Runtime FP32 width buckets and causal masks | 14 objects repaired; 104 distinct rejections remained | Repaired objects executed without recorded numerical failures |
| Fixed and alternate-length packed FP32 WMMA | 17 further objects admit valid fixtures | Repaired fixtures ran without reported FP32 failures after the knob fix |
| Tight-pitch FP32 D203 | Both objects now admit the exact D203 fixture; 85 distinct rejections remain | Both objects executed; all 90 remaining assertions were fixture rejections |
| Length-masked D64/D128/D256 | 28 further objects admit valid fixtures; 57 distinct rejections remain | 501 dK/dV and 507 dQ launches completed; all 61 remaining assertions were fixture rejections |
| Packed dense MHA/GQA | 25 further objects admit valid fixtures; 32 distinct rejections remain | 518 dK/dV and 515 dQ launches completed; all 36 remaining assertions were fixture rejections |
| Remaining guarded producer and dQ schedules | All five host admission tests passed | All 302 dK/dV and 282 dQ objects executed: 538 and 526 launches, respectively |

The fixed-shape witnesses keep the real GPU batch, head and sequence
sizes. They bound the CPU oracle by repeating independent batches
and complete KV groups, while comparing every gradient element.
`fixed-fp32-fixture-host.log` and `fixed-fp32-fixture-gpu3.log` record
the results beside `resume-forward.sh`.
The length-masked witnesses keep the qualified storage geometry and
vary the active lengths. They compare active gradients and require
exact zeros in the padded tails. See `length-object-fixtures-host.log`
and `length-object-fixtures-gpu3.log`.
The dense witnesses preserve query-head grouping in the compact
reference, including the reduction over all query heads in a KV
group. See `dense-object-fixtures-host.log` and
`dense-object-fixtures-gpu3.log`.

The final witnesses cover split-KV, long packed sequences, mixed Q/K
and V widths, and exact-width masked schedules. On the longest shapes,
periodic K/V and sparse dO bound the CPU oracle without reducing the
GPU shape or dropping any gradient comparisons. The unfiltered GPU3
provider suite with the corrected policy catalog passed 3,783 tests,
skipped 551, and failed none. See `all-guarded-fixtures-host.log` and
`all-guarded-fixtures-gpu.log` beside `resume-forward.sh`.

The GPU exception names the D128 FP32 S512 producer rows for policies
1001 and 1101. Both admit the same graph and have identical enrolled
knob tuples; their policy metadata differs. Enrolling the policy
field in both backward slots in a disposable catalog removed the
exception. The resulting GPU run completed 481 dK/dV and 496 dQ
launches; its 94 assertions were all remaining fixture rejections.
See `policy-knob-probe-gpu3.log`. The generator now enrolls the
existing policy field in the composite gradient slots; both tracked
UEDs match the regenerated documents. The corrected catalog ran
without the collision and passed 21 native integration tests,
including the nonzero-workspace saved-plan paths
(`policy-schema-verification.EhoOR4/`). The package used for the
performance census was not modified.

### Build and publication gate

The strict AOTriton-OFF checkout at `2fa8dd3e95` built and installed
from committed pointers and 65 checksum-verified local FlyDSL payloads.
The first clean build exposed missing head-pad and dropout-mask pointers;
the fix tracks the existing helpers without changing either executable.
`gen_descriptors.py --arch gfx1250 --check` validated 996 descriptors,
and `flydsl_shard_check` passed. The installed shard contains no AOTriton
descriptors. See `phase6-clean-qualification.Nx5Hr4/release.kXNBra/`
for the build, local DVC inventory and runtime hashes. This verifies
local hydration, not remote DVC availability.

Release builds used the normal descriptor source tree, concrete `gfx1250`, and ingestor, FlyDSL, SDPA and native gfx1250 algorithms enabled explicitly; AOTriton was built both ON and OFF. `phase6-final-census.uOWJHd/combined-build-{ON,OFF}.log` records descriptor validation (842) and verified FlyDSL shards. The pinned FlatBuffers 25.9.23 regenerated the committed serializer header byte-for-byte. The builds used locally provisioned payloads with strict DVC checks OFF; they do not establish clean-clone artifact availability.

The standard AOTriton-ON rebuild in `d256-hosted-standard.8AYZe1/` includes the existing opt-in reusable long-dense backward catalog. `d256-hosted-rebuild.OYPpcs/` records the source regeneration and its separate catalog/ELF check: 167 objects, including all 149 incumbent objects byte-identical. The local descriptor tree and recovery mirror carry the same payload. This does not include private shape-only hosted overlays.

`phase6-final-regeneration.MJ1EZt/bootstrap-regenerate.log` records a source rebuild of 526 backward descriptors. The host-filtered unit runs in `phase6-final-census.uOWJHd/combined-host-{ON,OFF}.log` passed 217/213 tests and skipped 197 in each build. The installed GPU integration runs in `phase6-installed-final.6xJCnb/gpu-{ON,OFF}.log` passed 24/15 tests. The 64 skips per build were 63 shared RDNA/CDNA lane cases that intentionally exclude gfx1250 and one split-plan round-trip instance configured with zero workspace.

`phase6-census-guarded.4an0Fc/gpu-unit-{ON,OFF}.log` passed 339/335 tests with 75 skips per build. Both builds ran the removed-nonfinite-value and keyless-row prefill tests after `6c6c11d6ec` applied product KMD defaults to the staged test candidates. The final `gen_descriptors.py --arch gfx1250 --check` and build-tree shard receipts are `final-descriptor-check.3R5TuL.log` and `final-build-shards.em1yq6.log`.

`phase6-source-hooks.UaVXOa/pre-commit.log` records the changed-source/documentation hooks, including clang-format, Black and cmake-lint. The locally generated code-object payloads are covered by the generator and shard audits rather than source hooks.

Do not publish hosted removal on the strength of a private or forced run.
Before an approved push or PR:

1. Publish the verified local DVC objects after the release gates pass
   and the publication is approved. The current payload receipts are below.
2. From a clean checkout, fetch the published objects, enable
   `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON`, and configure, build,
   install and test the AOTriton-OFF build with native gfx1250 algorithms
   explicitly enabled. Verify runtime package hashes and rerun the focused
   dispatch and numerics witnesses. Use pinned stock AOTriton only as the
   external reference.
3. Attach the complete OFF census metrics, non-comparable rows and selection
   ledgers. Keep `HIPKERNELPROVIDER_ENABLE_GFX1250_SDPA_ALGORITHMS` at its
   current default unless the clean-clone and performance gates pass.

The following eight pointers are the checked-in strict OFF baseline
before the FP16 producer additions. The complete 65-payload hydration
receipt is `release.kXNBra/dvc-local.tsv`.

| DVC target relative to the descriptor root | DVC directory MD5 | HSACOs / payload files |
|---|---|---:|
| `FlyDSL/sdpa_bwd_prep/gfx1250.dvc` | `95779fae39109be17d64841986cccaa4.dir` | 36 / 39 |
| `FlyDSL/sdpa_bwd_dkdv/gfx1250.dvc` | `9c443ab1bc18e8bc1c51460fb83c32c4.dir` | 331 / 339 |
| `FlyDSL/sdpa_bwd_dq/gfx1250.dvc` | `da6782fbe51a857bfc0c1f9000cbb028.dir` | 295 / 301 |
| `FlyDSL/sdpa_bwd_decode/gfx1250.dvc` | `2855314710d77108ac4aa7308350a217.dir` | 86 / 88 |
| `FlyDSL/sdpa_gfx1250/gfx1250.dvc` | `fb4c117a718e2e7554204b911df367b4.dir` | 244 / 246 |
| `FlyDSL/sdpa_gfx1250_prefill/gfx1250.dvc` | `035774c7f7c1b4e80fd9c3daa89ab01d.dir` | 76 / 78 |
| `FlyDSL/sdpa_gfx1250_dropout_mask/gfx1250.dvc` | `951a1b74aeb6323884d6a147972933b5.dir` | 1 / 3 |
| `FlyDSL/sdpa_gfx1250_head_pad/gfx1250.dvc` | `fe2da85ef2fef5cae0ca39c5e6df5eb5.dir` | 1 / 3 |

The separate ON catalog's three AOTriton pointers are unchanged by these
phases and are not part of the OFF publication list.

The four backward pointers and both forward pointers match the verified
local DVC cache and recovery mirror
(`phase4-mixed-dq.ftx5py/formatted.ZJboz9/stage.log` for backward,
`phase5-forward-tails.ZlM6dH/transport-source.ONtqiV/dvc-local.tsv` for
general forward, and `phase3-forward-deps.65NDdQ/dvc-local.tsv` for prefill).
The FP32 TDM dependency rebuild preserved all 239 general forward
objects byte-for-byte. Of the 76 prefill objects, two are byte-identical
and 74 differ only in the ELF linker comment.

The final FP16 candidate's pending backward pointers are staged in
`f16-dvc-final.WZ41LJ/`. The staging check preserved the measured
package's executable hashes and KDP documents, then regenerated and
validated the formatted-source manifests. The four forward pointers
above are unchanged.

| Pending FlyDSL backward `gfx1250.dvc` | DVC directory MD5 | HSACOs / payload files |
|---|---|---:|
| `sdpa_bwd_prep` | `1eb779a0c3e7de6567db7329ed6adc14.dir` | 36 / 39 |
| `sdpa_bwd_dkdv` | `830c92288714e630997bbdfbe7375464.dir` | 333 / 341 |
| `sdpa_bwd_dq` | `38390bb54e0a365baa824432fda34beb.dir` | 295 / 301 |
| `sdpa_bwd_decode` | `d4164add73837e1de48ca597d8a1b7ef.dir` | 86 / 88 |

No DVC objects have been published and no CMake default changed.

## GPU3 landing receipts

- Wave 1: `ecc632f86d8fc4a51783dbb7b35c86c37f898cb0`. Standard provider targets built with AOTriton ON and OFF; both enabled the ingestor, FlyDSL, SDPA, and native gfx1250 algorithms explicitly. The CMake default was not changed.
- Wave 2: `a5456ecf82` (backward routes and split crossovers). Wave 3: `26b154f2f3` (forward transport and carry-zero training prefill). These are source commits; use the matching local descriptor shards and code objects from the recovery mirror.
- `results/sdpa-opportunity-gpu3/landing-{ON,OFF}-wave1-prefill.jsonl`: both standard builds selected zero-workspace FlyDSL prefill unforced on the four long BF16 probes. The short FP16 Stats control selected AOTriton with AOTriton enabled and FlyDSL prefill without it.
- `results/sdpa-opportunity-gpu3/landing-{ON,OFF}-wave1-gpu3.log`: both standard provider builds passed the native D64 exact-cap integration test. These initial builds did not contain the restored FlyDSL backward shard; the conditional cap-minus-one FlyDSL assertion is not established by these receipts.
- After restoring the local FlyDSL backward shard, `landing-boundary-OFF.log` passed exact-fit and cap-minus-one on the standard AOTriton-OFF build. The first ON run selected hosted AOTriton below the cap; after giving FlyDSL split precedence over hosted for the short-MHA cohort, `landing-short-order-ON.log` passed both assertions.
- `landing-descriptor-check.log` validated 776 gfx1250 descriptors. `landing-shard-{ON,OFF}.log` verified the packed shards, including shared kernel names under distinct IDs and the split producer/merge payloads.
- The combined standard builds (`landing-final-build-{ON,OFF}.log`) verified the packed gfx1250 shards; the AOTriton-ON build also validated 784 gfx1250 descriptors. Six focused host matcher tests passed per build (`landing-final-host-{ON,OFF}.log`). The backward and forward code objects are local to the standard descriptor tree and recovery mirror; unchanged DVC pointers do not carry them to clean checkouts.
- Standard unforced runs selected the rebuilt BF16 stage bundles on all five hosted-replacement graphs. On GPU3 the standard route reached 1.66× (`4f50ad43`), 1.68–1.69× (`23cf4bf0`), 1.55× (`c1a38433`), 1.63× (`221b161f`), and 1.90–1.91× (`7d11c598`) pinned stock. See `landing-verified-standard-{ON,OFF}.log` and `landing-finish-standard-ON.log`. The earlier slow D256 run selected the generic producer, not the four-wave dK/dV and M32/N16 dQ pair.
- `landing-finish-saved-{ON,OFF}.log`: both standard builds selected the intended GQA8/GQA16 carry-zero forward objects without forcing the engine. FlyDSL split backward consumed those actual saved tensors and passed eager and poisoned replay on seeds 2 and 4.
- `landing-rank-cap-{ON,OFF}.log`: the aligned D128 witness selected C4 at 34,078,720 bytes, C3 one byte below, C2 one byte below the C3 boundary, and the unsplit row one byte below C2. The cap harness pins the FlyDSL engine, not individual stage IDs. `landing-cap-final-{ON,OFF}.log` records the S2113/H28 and S2593/H36 crossovers and the S3329/H32 non-crossover.
- `landing-rank-transport-{ON,OFF}-{2,4}.log`: both standard builds selected `21b3d32f-1233-545f-85fe-57aacc396087` unforced on both qualified D256 graphs; K3071 retained its incumbent in each build. O and Stats passed eager and poisoned replay.
- `landing-slots-fp32-ON.log` and `landing-finish-standard-OFF.log`: both builds selected the same FP32 WMMA dK/dV and dQ IDs unforced on the packed D32/D64 witnesses, at 4 MiB workspace. D32 reached 1.30–1.31× pinned stock; D64 was at stock parity. The AOTriton-OFF D128 control `b25f0a6b870e5d45` selected generic FlyDSL, not a WMMA row, and reached only 0.18× stock; the narrow WMMA promotion does not close that gap.
- The same D128 control retained hosted AOTriton with AOTriton ON, at 1.15× stock and within the incumbent repeat spread.
- `landing-slots-causal-ON.log`: after the slotted-catalog ranking fix, an unforced seed-2 rerun reached 1.55× stock on `c1a38433` and 1.90× on `7d11c598`. The final AOTriton-ON/OFF builds and focused matcher checks are in `landing-slots-{build,host}-{ON,OFF}.log`.


## Start here

Continue on **reserved remote GPU1** for the current qualification. Confirm the reservation and `gpu-guard status 1` before launching. Keep device receipts separate; never combine seeds across devices. Do not interrupt another user's job or overlap benchmarks. Keep outputs under `$HOME`, not `/tmp`, and use the isolated handoff worktree rather than the main checkout, which has unrelated CK/MIOpen changes.

Branch: `users/sgundabo/gfx1250-flydsl-sdpa-fwd`. This is hipDNN provider work, not MIOpen. The original goal was to import an existing gfx1250-capable kernel and match feature coverage; the local AOTriton gfx1250 forward baseline was Triton, and AITER supplied dedicated FlyDSL prefill sources. Both FWD and BWD are now in scope. The branch contains FlyDSL prefill/decode, AOTriton-derived fallback/direct-tail/decode, and native algorithm paths. Read `README.md`, `flydsl/REGEN.md`, and the corresponding `.SOURCE.md` files before changing generators or rebuilding. A candidate run does not establish production dispatch or feature parity.

## Remote artifacts and recovery

| Remote path (relative to `$HOME`) | Contents |
| --- | --- |
| `gpu3-cutover/gfx1250-sdpa-tuning` | Migrated scripts, full backward corpus/receipts, source-built catalogs, HSACOs, historical local checkpoints and new GPU3 receipts |
| `gpu3-cutover/aotriton/.git` | Pinned AOTriton `0.15b^{}` = `ebcd732348ed216d98e71a18c0ae341c7742a935`; bare object store for `git show` |
| `gpu3-cutover/gfx1250-sdpa-tuning/artifacts/backward-wide-verified` | Existing frozen remote BWD backend/provider prefix (via symlink) |
| `gpu3-cutover/gfx1250-sdpa-tuning/env` | Existing remote runtime (via symlink); Python 3.12 and `parity-msgpack-cp312` are usable for execution |
| `gpu3-cutover/descriptor-recovery` | Snapshot of provider descriptor tree, including locally generated payloads not in Git |
| `stock-corpus/provider-two-node-sweep/remote/fwd-gpu3-fresh-20261125T180826Z` | Actual remote FWD run manifest and all raw receipts, including decode retry |

No DVC push is needed to resume **on this remote host**. For a source rebuild in the handoff worktree, fill missing descriptor payloads without overwriting checked-in metadata:

```bash
cd ~/gfx1250-sdpa-handoff
rsync -a --ignore-existing ~/gpu3-cutover/descriptor-recovery/ \
  dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/
```

Check manifests, ELF ABI, object hashes, and generator input digests before using regenerated packages. A frozen prefix is not proof that the handoff commit builds from scratch. Remote disk is not a durable publication mechanism: DVC or another approved distribution route is still needed if CI or a different host must fetch newly shipped objects. Do not push experimental payloads as release artifacts.

## Resume backward qualification

The migrated GPU3 smoke graph `4f50ad43b5a97791` passed at 1.063× pinned stock. A remote seed-2 campaign was launched, padded first and dense second. Check for a live owned campaign before resuming; existing per-graph `seed2.json` receipts are reused. If interrupted with a partial receipt, inspect it and preserve it under a different filename before an intentional retry. Do not assume moving a checkpoint gives a new measurement or combine GPU0 and GPU3 seeds to claim same-device repeatability.

```bash
r=$HOME/gpu3-cutover/gfx1250-sdpa-tuning
source "$r/environment.sh"
p=$r/artifacts/backward-wide-verified
export ROCR_VISIBLE_DEVICES=3
export PYTHONPATH="$HOME/dnn-benchmarking/src:$SDPA_TUNE_ENV/parity-msgpack-cp312:$PYTHONPATH"
export LD_LIBRARY_PATH="$p/lib:${LD_LIBRARY_PATH#*:}"
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL LD_PRELOAD LD_AUDIT \
  HIPDNN_DESCRIPTOR_DIR HIPDNN_DESCRIPTOR_RUNTIME_DIR HIPDNN_DESCRIPTOR_PATH
"$SDPA_GPU_PYTHON" -B "$r/dense_parity_campaign.py" race --physical-gpu 3 --padded \
  --out "$r/results/padded-parity-campaign" --seed 2 --screened
"$SDPA_GPU_PYTHON" -B "$r/dense_parity_campaign.py" race --physical-gpu 3 \
  --out "$r/results/dense-parity-campaign" --seed 2 --screened
```

The driver guards each graph and stops on a timeout. `--screened` uses the transferred seed-0 results to prioritize cases; it does not cover losses. `backward_parity_ledger.py` reconciles the historical union and separates incumbent versus private results, but its two-seed criterion does not separate devices: use remote seeds 2 and 3 with the same catalog/arm and keep the historical ledger distinct. Stage only on CPU with device visibility empty; the compiler runs used Triton 3.9.0. Verify the compiler and packer paths remotely before compiling new objects; the transferred catalogs do not require recompilation for replay.

## Evidence and remaining work

- **FWD frozen provider**: 586/586 timed; 399 comparable vs pinned stock, 2.271× geomean and 1.698× median; 322 faster, 50 within the multiplicative 5% band, 27 slower. Same GPU/shard comparison: 198 matches, 2.243× fresh versus 2.244× prior. Exclusions: 67 stock unsupported, 120 identical `o_padded` mismatches; don't advertise the 120 as correctness passes. The Llama `0cb51c218fd06f23` setup timeout was recovered with a 360 s worker allowance (30.3 vs 130.6 µs). D512 `407af9a09234c15f` timed on provider only. Use `run.json` to identify the FWD build, rather than assuming it is this branch tip.
- **BWD first pass, local historical evidence**: 231/234 dense and 76/88 padded candidate graphs met parity; all 322 have private timings, not all have repeatable wins. `results/{dense,padded}-parity-campaign/seed0.json` lists misses. `results/backward-parity-checkpoint.csv` separates latest default dispatch from private evidence. Exact fixture IDs and archived results live under the migrated `results/stock-corpus/provider-two-node-sweep/backward`; never substitute another graph with the same nominal shape.
- **Finish BWD losses and repeatability**: review three dense and twelve padded seed-0 misses first, then weak and inconsistent winners. Padded misses concentrate in single-visible-query D59/D111 MHA, plus a few larger odd-pitch cases. Check `local_bwd_mha_decode.py` for scoped decode arms and `padded_backward_source_race.py` for 32-row prep/resource limits. Lower prep spill did not consistently recover parity across seeds. For long causal jobs inspect `dense_causal_backward.py`, `long_plain_backward.py`, and `bwd_br_split_dq.py`; do not retry rejected high-spill variants unchanged. Use GPU3-only pairs vs default stock, eager and graph replay correctness for all active gradients, padded-tail checks, pinned identities, and stable controls. Treat failures, unsupported cases, and noise around parity separately.
- **Promote and verify**: package only reproducible wins behind narrow runtime gates. Verify selected kernel IDs, workspace, descriptor/launch ABI, fallback behavior for rejected contracts, and numerical parity. Preserve incumbents. Reconcile every previously trailing graph on the resulting build; private code-object replay does not replace provider dispatch testing. Include unresolved BWD coverage and the FWD padded-tail contract in the regression plan. Rerun the exact 586-graph paired corpus and representative integration/conformance bundles after implementation confirmation; broader conformance is separate from the 586-graph benchmark. Do not declare exhaustive conformance or publication complete from this handoff.

## Selective causal backward closeout

- The generated selective engine is scoped to packed BF16 D128 B1/Hq28/Hkv4 top-left causal S2048. It shares prep and dQ with the ordinary split engine. Ranked dispatch tries C4, C3, C2, or prefix according to the cap; below 7,798,784 bytes it tries hosted before the unchanged generic split engine.
- The GPU3 packaged smoke exercised the workspace ladder, including exact fit and one byte below, and the H32/4 neighbor. The packaged two-seed GPU0 race checked nonzero gradients, the sampled independent oracle, and dirty replay. The 8 MiB prefix was about 20% faster than hosted. See `results/prefix-closeout-product/{pins.json,smoke.log,race-gpu0/}` relative to the tuning root above.
- The two-device corpus reconciliation accounted for all 586 original graphs: 472 faster than pinned stock by the 5% band, 46 within band, one slower, 12 timed provider-only because stock lacks widths above 256, and 55 excluded at conversion (45 sink, 10 paged). The two long cases completed on recovery. GPU0 also passed all 15 representative backward cases and 41 engine/pair replays. See `results/prefix-closeout-product/{corpus-partition.json,corpus-reconciled.json,conformance-pinned-gpu0/}`.
- The initial S17556 and H32/4 holdouts were experimental; the scoped installed promotion is recorded below. S13376 still used hosted in that round. Do not extend the prefix to S4096.
- First remaining performance target: the FP16 D59 rectangular GQA graph `364cb48377b74558`. It is a pre-existing hosted slowdown, not a selective-engine regression: matched same-device controls selected the same kernel and ran about 439 µs (seed 2) and 426 µs (seed 3) on both installs. Treat the unpaired wide, sink, and paged graphs as coverage work, not throughput losses. See `results/prefix-closeout-product/d59-control-race/`.

## Exact-shape promotion round

- GPU3: H32/4 S2048 selects the 896-key prefix at 7,864,320 bytes and runs 19.4–19.6% faster than hosted at 8 MiB. The first selective C4 clone lost about 14% at high cap; keep H32 in the ordinary split engine instead. The final install retained the incumbent C4 kernel IDs and stayed within 2% on both seeds; one byte below prefix fit retained the old unsplit fallback.
- GPU3: unmasked S17556 uses the source-regenerated relay/single-shard triplet, 9.2–9.3% faster than hosted at 4,494,336 bytes. Below fit the pinned hosted pack ran at 2,247,168 bytes. S13376 and causal S4096 are negative controls. The combined qualification install retains the archived hosted dispatcher that understands its stock-archive rows; a smaller hosted fallback is not guaranteed without that payload.
- GPU0: exact FP16 D59 rectangular GQA uses query-head dK/dV partitions and fixed-order merge. Final installed timing was 122–142 µs versus 425–441 µs for the old default and 247–320 µs for stock. At 4,227,072 bytes the new engine ranked first; one byte below ran the incumbent. Active gradients, exact tails, dirty replay, workspace canaries, and shape/layout/dtype/mask/scale and pointer guards passed.
- `results/selective-final-product/{pins.json,smoke.log,race-gpu3/,conformance-gpu0/}` pins the combined install; GPU0 D59 receipts are in `results/d59-gpu0-private-YsBUjht9/installed-d59/qualification-final/`. The combined install passed 15 representative cases and 41 engine/pair replays. The full 586-graph accounting above is for the preceding install, not this one.

## FlyDSL backward replacement gate

- Close the frozen 191-graph cohort before removing hosted backward from production. A row counts only when the installed provider selects FlyDSL without a forced engine, the paired dQ/dK/dV checks pass, and median time meets or beats pinned stock on the same GPU. A hosted fallback, forced-only win, or no-plan result does not count. Reconfirm changed schedules on two seeds and check workspace and dispatch boundaries before promotion.
- GPU0 and GPU3 were explicitly reserved for this campaign. The 95/96 split, graph hashes, and removed hosted descriptors are in `results/flydsl-replace-191/cohort.json`. The initial stripped install produced 179 comparable FlyDSL results below stock (0.600× geomean) and 12 no-plan results. The twelve are tightly pitched, non-vector-aligned 16-bit D59/D111/D203 layouts; changing a matcher alone cannot make vector accesses safe.
- The worktree extends the source-generated BF16 D128 unmasked relay to ten more MHA shapes and three packed Hq64/Hkv8 GQA shapes. The GQA trial beat stock on both seeds at B2/S16384 (1.19×), B2/S32768 (1.23×), and B16/S8192 (1.23×). The host matcher test covers neighboring lengths, head groups, output strides, and batch pitch. The existing S17556 route is not in the replacement denominator.
- `causal-overlay/` is a private no-hosted install with three isolated triplets: FP16 D128 top-left causal (28 shapes), BF16 D128 H64/8 S32768, and BF16 D256 H16/2 S16384. The GPU0+GPU3 seed-4 census on that install recorded 39 at or above stock, 140 below stock, and 12 no-plan. All 179 timed rows passed paired gradient comparison; the comparable geomean rose from 0.600× to 0.702×. `combined-ledger.json` pins both shards. The retained causal bytes and wire signatures are pinned, but the overlay is not a source-regenerated release catalog. These results are separate from the old 518/586 summaries.
- `integrated-repack/` adds the 47 second-wave retained schedule wins, four unmasked relay wins, and provider-owned pack/unpack for all 12 odd-pitch graphs. Its full two-GPU census (`integrated-ledger.json`) recorded 102 at or above stock and 89 below, with all 191 dispatched through FlyDSL and passing paired gradients. Geomean was 0.868×. The odd-pitch path passed exact fit, rejection at cap minus one, sampled gradient checks and dirty replay on both seeds for each graph; it is qualification code, not an uncapped production fallback.
- The source-built causal relay in `causal-relay/` passed the two-seed checks for B2/Hq64/Hkv8 at S8192, S16384, and S32768 (1.24–1.32× stock). The matching worktree policy 15 regenerated byte-identical dK/dV and dQ objects, left policy 13 object hashes unchanged, and passed the host matcher boundary test. The installed policy-15 smoke selected both intended gradient kernels and passed at 1.26× stock on S16384.
- The two-GPU `third-wave-ledger.json` accounts for all 191 originals: 133 at or above pinned stock, 58 below, 0 no-plan; all dispatched through FlyDSL and passed paired gradients. Geomean was 0.964×. This is a private qualification install, not evidence that the production fallback can be removed.
- `d64-qual-ledger.json` recorded 149/191 at or above stock and 1.033× geomean. Keep the D64 BK64 route for B2/H32/S512 causal MHA (1.013–1.019× in the two-seed screen); the remaining nine D64 trials fell short. A BK32 producer did not bring any of those nine to parity.
- `rect-tdm-ledger.json` recorded 155/191 at or above stock and 1.044× geomean. Single-shard dQ with TDM won on the four exact rectangular cases on both seeds: unmasked H9 D128 Q985/Q1024/Q2048 × KV62208 at 1.13–1.18×, and bottom-right causal Hq8/Hkv1 Q1024 × KV131072 at 1.50–1.51× (paired with the relay dK/dV there and on H9 Q2048). These private candidates are not production routes.
- `rect-tdm-f16-ledger.json` records the full mixed GPU0/GPU3 rerun on the combined private install: 191/191 unforced FlyDSL routes passed paired gradients; 155 met or beat stock, 36 did not; 1.056× geomean. All four FP16 D64 additions selected the intended kernels and beat stock by 1.088–1.260×. Four unchanged selections moved just below 1.0× (0.997–1.000×), so the strict pass count did not rise. The four rectangular TDM cases passed poisoned-workspace replay on GPU3; the three unmasked H9 cases also passed the sampled independent gradient oracle.
- `remaining-d128-qualified-ledger.json`: 157/191 at or above stock on GPU3; all 191 passed paired gradients without hosted dispatch. On the subsequent shared GPU0/GPU1 booking, queued `gpu-guard` replays of `fp32-wmma-both` passed paired gradients with both matrix-gradient kernels selected. FP32 D32 `e68a3a0f8655fdac` reached 1.126× on GPU0 and 1.129× on GPU1; D64 reached 0.860× on GPU0 and D128 reached 0.510× on GPU1. The D32 result is targeted evidence, not a new full-cohort count.
- `fp32-wmma-d32-d64-repaired/install` is the retained private FP32 overlay. On queued shared GPU0/GPU1 replays the repaired install selected both intended gradient kernels and passed paired gradients: D32 at 1.122–1.123× on GPU1 (seeds 2 and 3), padded D64 at 1.007× on GPU0 (seed 3). The padded D64 candidate also passed on GPU0 (seeds 2 and 4) and GPU1 (seed 3) before pruning. The archive repair retained distinct D32 and padded D64 code objects; use the repaired prefix, not the intermediate `fp32-wmma-d32-d64-qualified` prefix.
- FP32 D128 `b25f0a6b870e5d45` remains below stock. Retain the N16 dQ + matrix dK/dV pair as an experiment only: 0.692–0.695× on GPU1 (seeds 2 and 4), versus 0.510× for the first pair. The first-pair trace measured FlyDSL dQ/dK-dV at 4.18/3.95 ms versus stock at 1.08/3.05 ms; prioritize dQ. The swizzle trial regressed to 0.244×.
- Both retained FP32 routes also passed poisoned-workspace replay on shared GPU1: D32 at 1.126× and D64 at 1.009×, with the intended kernels selected. Near-parity rechecks of `838f7b5b19ec94fe` and `94624347a615dd46` remained below stock at 0.981× and 0.988× on GPU1. The full-cohort gate remains open.
- `fp32-wmma-d128-n16-pad` passed paired gradients at 0.865–0.873× on shared GPU1 (seeds 2 and 4). The padded-pair trace (`shared-fp32-padded-trace`, seed 2) measured FlyDSL dQ at 0.802 ms versus stock at 1.079 ms, and FlyDSL dK/dV at 3.937 ms versus stock at 3.046 ms. Keep padded dQ fixed and target dK/dV next; the pair still does not qualify.
- `fp32-wmma-d128-producer-pad` holds padded dQ fixed and uses a 16-row internal query tile with padded LDS in dK/dV. On shared GPU1, `b25f0a6b870e5d45` passed paired gradients at 1.057× (seed 2) and 1.053× (seed 4, poisoned workspace). This is a targeted private win, not a new cohort count.
- The same `fp32-wmma-d128-producer-pad/install` also retains the repaired D32 and D64 routes. Verified the catalog pins and selected gradient IDs, then replayed all three on shared GPU1 (seeds 2 and 4, poisoned workspace): D32 1.126–1.132×, D64 1.000–1.006×, D128 1.055–1.056×. D64 has no meaningful performance margin. These are targeted installed results, not a production promotion.
- `shared-residual-attribution.json` accounts for all 34 misses from the last full census: the three FP32 rechecks above and 31 same-device non-FP32 stage traces on the combined install. dK/dV has the largest kernel-time deficit on 28 of 31 and accounts for 90.5% of the summed net kernel-time gap across the trace panel. For the two largest BF16 D64 GQA losses, identical producer grids take 18.00 vs 9.31 ms and 10.44 vs 5.05 ms; FlyDSL allocates 9,728 bytes of LDS per group and stock allocates none. Neither spills in the trace. This identifies the slow stage and a staging difference, not a measured stall cause. The main dQ exception is BF16 D256 `838f7b5b19ec94fe`: dQ adds 0.824 ms despite dK/dV saving 0.624 ms. The other two dQ-led traces have only microsecond-scale deficits.
- `d64-native-producer` tested a Q32/BK64 producer with unsplit roles and native K32 score contractions while holding prep/dQ fixed. All nine previously trailing BF16 D64 cases selected it and passed paired gradients; none reached parity (0.340–0.679×). Do not merge that overlay. The old BK64/BK32 relay screens and the K32 result rule out these schedules as closure for this family, not producer redesign in general.
- The combined private FP32 install selected the same three optimized pairs and passed paired gradients at exact workspace fit (4 MiB for D32/D64, 2 MiB for D128). The frontend's workspace filter left no finalizable plan at each cap minus one byte. This proves selection and rejection boundaries for this stripped install; it does not establish production fallback behavior below the cap.
- `d256-dq-k32/install` is the combined four-route private qualification install. BF16 D256 `838f7b5b19ec94fe` holds prep and dK/dV fixed and packs two real K16 score slices per K32 WMMA in dQ. GPU1 dQ fell from 8.02 to 6.87 ms (stock 7.18 ms in the new trace). The two poisoned-workspace seeds reached 1.029–1.037× stock, and the sampled independent FP64 gradient oracle passed. At 2 MiB the intended plan ran and passed; at one byte less the stripped install had no finalizable plan. All three FP32 routes kept their selected IDs and passed poisoned replay on the same install. `d256-dq-k32/qualification.json` pins the targeted receipts; a new 191-graph census and production promotion have not been done.
- Post-reboot GPU1 census on the pinned `d64-tdm-final/install` (`d64-tdm-final-ledger.json`): 191/191 selected FlyDSL without forcing and passed paired gradients; 164 met or beat stock, 27 fell short (1.092× geomean). The retained BF16 D64 `4958b1cc4ab7f2c7` reached 1.020× in the census and passed poisoned-workspace and sampled FP64 checks in targeted replays. `e72142a191a788f6` was excluded after repeated sub-parity results. Remaining misses: 15 BF16 D128, seven BF16 D64, three FP16 D256, one BF16 D32, and one FP16 D32. Keep hosted backward enabled.
- GPU1 rescreen of all 15 remaining BF16 D128 graphs with the relay/TDM overlay passed paired gradients but met stock on none (0.717–0.982×). Do not retain this overlay wholesale. For `a50944332f1a6d69`, the separate trace showed dQ at 82 vs 251 µs and dK/dV at 1,105 vs 980 µs (FlyDSL vs stock); optimize dK/dV while preserving TDM dQ for the next trial. The profiled run crossed parity, but the unprofiled replays did not consistently do so.
- On the largest remaining BF16 D64 miss (`a0ca7035dff4f491`), the dual-TDM trial measured 0.752× stock with passing gradients. The trace measured dQ at 0.797 vs 1.591 ms and dK/dV at 8.118 vs 5.117 ms. With dQ and prep fixed, parity requires cutting roughly 2.2 ms (27%) from this producer. Do not promote the trial.
- `paired-parity-final/install` combines the 27 changes for the misses in `d64-tdm-final-ledger.json`. BF16 dK/dV now narrows P/dS once, as AOTriton does, and uses both halves of K32 WMMA for real query rows instead of spending the upper half on a rounding residual. D128 retains the score relay and TDM dQ. Four short D64 shapes also use Q64/BK32; the three FP16 D256 shapes use Q32/BK16 with two contraction shards and keep incumbent dQ. The two D32 shapes use the paired producer and keep incumbent dQ. Each changed graph beat stock on two GPU1 seeds, with paired gradients, poisoned-workspace replay, and sampled independent FP64 checks. These targeted receipts are not a full-census result; `pins.json` records the selected slots and the qualification manifests.
- **Frozen 191-graph gate passed.** `final-paired-census-ledger.json` records one complete, interleaved GPU1 census (seed 4) on `paired-parity-final/install`: 191/191 selected FlyDSL without forcing and passed paired dQ/dK/dV checks; 191/191 met or beat pinned stock, with a 1.246× geometric mean. The 27 changed graphs reached 1.107–1.628×; the narrowest margin across all 191 was 1.0011×. The reconciler verified fixture and install hashes, the absence of the hosted descriptors, and the selected kernel IDs for all changed routes. `paired-parity-final/workspace-qualification.json` records intended dispatch and passing gradients at exact fit and no finalizable plan at cap minus one byte for all 27 changes on GPU0. This closes the frozen-cohort objective on the private install. Production catalog regeneration, below-cap production fallback behavior, and broader conformance were not qualified; no production fallback was removed.

## AOTriton scheduling audit follow-through

The three audit changes are implemented as exact-graph private install variants in `stage_flydsl_191_audit_lessons.py`. `reconcile_audit_lessons.py` pins the stock release, fixture hashes, selected slots and both timing controls. `audit-qualification-final.json` retains the first complete stable bracket per seed (2 and 4); unstable or incomplete brackets are recorded but not used. The numbers below are whole-backward speedups against the indicated FlyDSL control, not ratios against stock.

| Change | Device and control | Retained results |
|---|---|---|
| Long plain BF16 D128: pair real Q16 tiles in dK/dV K32 WMMA, retain prep/dQ and Q32/BK64 | GPU1, prior qualified install | `4f50ad43b5a97791` 1.513–1.517×; `23cf4bf0a1ec6794` 1.401–1.419×; `221b161ff7ddd6d7` 1.498–1.499×. |
| Causal BF16 D128: separate masked edges and unmasked interior per GQA head; bypass operand loads on invisible tiles, keep the original output stores | GPU1, paired causal dK/dV without the interval split | `6cc3f681f55d7080` 1.233–1.235×; `7d11c5987b2b5266` 1.106–1.145×; `e38f149f383cc907` 1.106–1.118×. |
| Wide BF16 D256 dQ: M32/N16, four waves and two contraction shards | GPU0, prior qualified install | `c1a38433d0e757a7` 1.289–1.290×; `960c2ff7243edcb7` 1.203×; `838f7b5b19ec94fe` 1.140–1.151×. The M32/N32 four-wave arm passed, but was slower on all three. On `c1a38433d0e757a7`, the mean profiled dQ stage went from 264.2 ms to 137.5 ms at N16 versus 228.0 ms at N32. |

`audit-qualified/install` combines only those nine measured winners. All nine matched the paired and sampled FP64 gradient oracles and passed poisoned-workspace replay on both seeds. The combined catalog keeps all 1,399 incumbent descriptor rows unchanged. `audit-qualified/boundary-qualification.json` records intended dispatch with passing gradients at exact workspace fit, no finalizable plan at cap minus one byte in the stripped install, and zero across all 7,340,032 invisible elements **per gradient** (dK and dV) on the rectangular graph on both seeds. No production catalog or fallback changed.

The full interleaved GPU1 census (seed 4), `audit-qualified-census-ledger.json`, records 191/191 correct gradients with unforced FlyDSL dispatch and unchanged workspace requirements. Only the nine retained graphs changed selected kernels; all nine beat stock (1.169–2.159×). Against the previous pinned census, summed FlyDSL time fell from 5.672 s to 4.688 s (17.4% less time for one replay of each graph), while the geometric mean against stock rose from 1.246× to 1.266×. These are separate full-census runs; the two-seed brackets above isolate the route gains.

The strict census count is 190/191 at or above stock. The unchanged `16fdf00e2c42ada7` was 4.6 µs below stock on an 11 ms call (0.99958×). `audit-qualified/unchanged-route-recheck.json` records the same selected objects and workspace in both installs, with the new install at 0.99981× and 1.00130× stock on two repeat brackets. Treat that graph as near parity, not as a strict pass or a demonstrated kernel regression. Production catalog regeneration and broader conformance remain separate gates.

## FlashAttention integration checkpoints

See [ordered integration checkpoints](GFX1250_FLASH_ATTENTION_HANDOFF.md#ordered-integration-checkpoints) for the GPU3 receipts. `b9fef96a2c` checkpoints the six-tuple carry-zero prefill rule; its four qualified HSACOs are staged in the standard descriptor tree and the local recovery mirror, with no DVC pointer update. `489c3f6b20` checkpoints the native Q32 split-KV schedule and retains the incumbent under tighter workspace caps. `b8045160e3` checkpoints native KV-owned D64 backward for four plain packed BF16 MHA tuples; all four beat installed FlyDSL and pinned stock on both GPU3 seeds. Exact-fit and cap-minus-one were checked through the provider API. The native phases require no DVC updates. The 191-graph FlyDSL backward replacement gate was neither changed nor rerun by these phases.
