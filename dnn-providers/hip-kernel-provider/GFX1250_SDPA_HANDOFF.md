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

### Build and publication gate

Release builds used the normal descriptor source tree, concrete `gfx1250`, and ingestor, FlyDSL, SDPA and native gfx1250 algorithms enabled explicitly; AOTriton was built both ON and OFF. `phase6-final-census.uOWJHd/combined-build-{ON,OFF}.log` records descriptor validation (842) and verified FlyDSL shards. The pinned FlatBuffers 25.9.23 regenerated the committed serializer header byte-for-byte. The builds used locally provisioned payloads with strict DVC checks OFF; they do not establish clean-clone artifact availability.

The standard AOTriton-ON rebuild in `d256-hosted-standard.8AYZe1/` includes the existing opt-in reusable long-dense backward catalog. `d256-hosted-rebuild.OYPpcs/` records the source regeneration and its separate catalog/ELF check: 167 objects, including all 149 incumbent objects byte-identical. The local descriptor tree and recovery mirror carry the same payload. This does not include private shape-only hosted overlays.

`phase6-final-regeneration.MJ1EZt/bootstrap-regenerate.log` records a source rebuild of 526 backward descriptors. The host-filtered unit runs in `phase6-final-census.uOWJHd/combined-host-{ON,OFF}.log` passed 217/213 tests and skipped 197 in each build. The installed GPU integration runs in `phase6-installed-final.6xJCnb/gpu-{ON,OFF}.log` passed 24/15 tests. The 64 skips per build were 63 shared RDNA/CDNA lane cases that intentionally exclude gfx1250 and one split-plan round-trip instance configured with zero workspace.

`phase6-census-guarded.4an0Fc/gpu-unit-{ON,OFF}.log` passed 339/335 tests with 75 skips per build. Both builds ran the removed-nonfinite-value and keyless-row prefill tests after `6c6c11d6ec` applied product KMD defaults to the staged test candidates. The final `gen_descriptors.py --arch gfx1250 --check` and build-tree shard receipts are `final-descriptor-check.3R5TuL.log` and `final-build-shards.em1yq6.log`.

`phase6-source-hooks.UaVXOa/pre-commit.log` records the changed-source/documentation hooks, including clang-format, Black and cmake-lint. The locally generated code-object payloads are covered by the generator and shard audits rather than source hooks.

Keep hosted backward enabled for the next publication. Before an approved push or PR:

1. Create the ten absent DVC pointers listed below from the verified normal descriptor tree. `combined-dvc-inventory.t1BbEM.tsv` pins the manifest SHA-256 and counts for each local payload in both the normal descriptor tree and the recovery mirror. The two existing FlyDSL decode objects are Git-tracked and are not in this inventory.
2. From a clean checkout, fetch the published objects, enable `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON`, and configure, build, install and test with native gfx1250 algorithms explicitly enabled and AOTriton ON and OFF. Verify runtime package hashes and rerun the focused dispatch and numerics witnesses.
3. Attach the combined census metrics, non-comparable rows and selection ledgers. Keep `HIPKERNELPROVIDER_ENABLE_GFX1250_SDPA_ALGORITHMS` at its current default unless the clean-clone and performance gates independently pass. Do not merge a hosted-removal claim from a private or forced run.

| DVC target relative to the descriptor root | HSACOs / payload files |
|---|---:|
| `FlyDSL/sdpa_bwd_prep/gfx1250.dvc` | 36 / 39 |
| `FlyDSL/sdpa_bwd_dkdv/gfx1250.dvc` | 264 / 271 |
| `FlyDSL/sdpa_bwd_dq/gfx1250.dvc` | 253 / 258 |
| `FlyDSL/sdpa_gfx1250/gfx1250.dvc` | 236 / 238 |
| `FlyDSL/sdpa_gfx1250_prefill/gfx1250.dvc` | 76 / 78 |
| `FlyDSL/sdpa_gfx1250_dropout_mask/gfx1250.dvc` | 1 / 3 |
| `FlyDSL/sdpa_gfx1250_head_pad/gfx1250.dvc` | 1 / 3 |
| `AOTriton/sdpa_gfx1250/gfx1250.dvc` | 251 / 253 |
| `AOTriton/sdpa_gfx1250/direct_tail/gfx1250.dvc` | 20 / 22 |
| `AOTriton/sdpa_bwd_gfx1250/gfx1250.dvc` | 167 / 169 |

No DVC pointer, publication, or CMake default changed.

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

Continue on **remote GPU3 only** (`ctheliosr-rck-g02-e15-03.rck.dcgpu`). The local reservation ended; no local GPU work. Confirm the remote reservation and `gpu-guard status 3` before launching. Do not kill someone else's job or overlap benchmarks. Keep outputs under `$HOME`, not `/tmp`. The remote `~/rocm-libraries` checkout has unrelated CK/MIOpen changes; use the separate `~/gfx1250-sdpa-handoff` worktree.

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
