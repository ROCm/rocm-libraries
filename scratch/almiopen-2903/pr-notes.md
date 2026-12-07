# PR #16638 notes: review round 1 response (ALMIOPEN-2903)

Committed with the PR for review; **remove this file before the branch merges.** Holds what the
reviewer asked to move out of the plan (the questions, the findings and the CI runs), the
follow-ups, and the texts to post. Updated after every run (baseline, claims, failures,
observations; §8). Nothing here is posted until the exact text is approved.

Review source: `/home/hyd-linux-aman/codePublic/review.md` (deep review of head `82213bd0f8b`).

## 1. The six decisions, as implemented

| Review item | Decision | Where |
|---|---|---|
| fp16 one-ulp failures (RUN-1) | Both: default fp16 fills keep \|y\| < 2 (bias ±0.5, inv_variance 0.5–1.25, bound 1.875), and the generator refuses a default fp16 case whose bound reaches 2; the fp16 `large` and `tinyvar` cases (G13 included) get a TOML override `atol` 5e-4, `rtol` 1e-3 (one fp16 step at any magnitude) in both engine TOMLs. m3 and m6 fp16 now use the bounded fill. | plan module `FP16_DEFAULT`, `fill_problem`; `MIOPEN_ENGINE.toml`, `hipkernel_BatchnormInference.toml`; plan §2.4, §6 |
| Quick size (TIER-1) | Quick 55 → 12: S1 fp32 × rank × layout plus the quick golden cases. Every core cell, plain and fused, moves to PR; recorded as deviation D3 from RFC 0022 §8.1. | generator `_quick`, `_core_cells`; plan §4.1, §4.3 D3 |
| §9.2 and the banner (LEAK-1, DOCS-2) | §9 deleted (9.1 findings, 9.2 questions, CI-run table). Banner reworded without review status or CI results. Questions, findings and runs are in this file and the PR description. | plan |
| IDENTITY topology (TESTB-6) | Added as an epilogue of the fused graph (pointwise mode is now a template placeholder), not a separate directory: `identity` claims (S1 2D × 3 dtypes in PR; × rank × 2 pairs nightly). Also probes for sigmoid, tanh, swish, GELU-tanh, and a residual add+ReLU graph in `BatchnormInferencePointwise/Residual`. | plan `ACTS`, generator templates; plan §2.5 F22, §4.3 T9 |
| Canonical PR (DUP-7) | #16638 is canonical. #16110's pytest idea is already covered by `test_generate_batchnorm_inference_bundles.py` (24 tests). Draft comment for #16110 in §6 below. | — |
| `KNOWN_TESTING_GAPS.md` (ROCK-2) | Reverted from this PR (it widens TheRock's CI matrix). A corrected bullet is on a separate local branch, stacked on this one because it links to the plan (§7 below). Alignment and other epilogues are no longer gaps, so the bullet now names three features. | branch `users/amsha-amd/almiopen-2903-bn-gaps-doc` (local) |

Other review items implemented in this round (all in-PR):

- TESTQ-1 relu6 / clamp never reached: clip cases fill x in [−16, 16]; fp16 clip cases use an exact fill (y = 0.5x + 0.25). Generator check: upper clip must be reachable. G8 now reaches its clip.
- TESTQ-7 fused C 1 / 3: scale 1, bias 0.
- TESTQ-3/4: tiny variance per dtype in PR; fused tiny variance (fp32, bf16); mid-variance regime (inv_variance 2–30, x ±4).
- APPL-3: F15 split by tensor group (`_pa`, `_ps`); downcast (fp32→fp16) and cross-type (fp16→bf16) probes.
- 4.5(d) non-packed: `np_batch` (channel slice), `np_overlap` (x only), `np_stats`.
- 4.6 per-activation: F24 probe (`_statact`), R6 sentence citing `KNOWN_DIVERGENCES.md` and ALMIOPEN-3207. The generator lets a probe break R6 only (`BUNDLE_REACHABLE_RULES`).
- 4.5(h): F23 non-virtual BN output probe (`_tap`); R8, R9 added to §2.7.
- CORR-1 / F10: `BatchnormInference/Alignment` with `start_offsets` (format_version 2) and per-tensor `alignment`.
- COVER-1/4/5, TESTB-3/4: M8 (1×16×112²) and M9 in PR; M10–M12 nightly; M13 full; M14 long 1D in PR; H12/H13 vector-width-2 in PR; fused upcast at L1/M1–M4.
- 4.5(g): X5 (3×45×4000², fp16/bf16, runnable above 2³¹) and X6 (1×2×4501², GPU-reference grid) in full.
- DESIGN-5 regressions: #14363 (`relu_slope0`) and #16803 (S5 clamp then `relu_lo0p1`, adjacent) as `regression` cases.
- CORR-2: F7 and F13 derived from case fields (`AXES`); F1/F6 still tag the core cells.
- DUP-1/2/5/6: `bundle_generator_common.py` (placeholders, tensor templates, seeds, recipes, strides, identity, sidecar text). The conv and SDPA generators are not migrated in this PR (follow-up).
- DUP-3: `AXES` table drives plan items and probe reasons; `ACTS` roles derive `CLAIM_ACTS`, `CLIPS`, `PROBE_ACTS`.
- DUP-4: TRADEOFFS strings equal the plan's "Product not run" cells; a test checks the count, M, golden and register tables against the module.
- 4.5(a) epsilon, 4.5(f) int8/fp8 and folding: one sentence each in §1.
- 4.5(c): F1 oracle corrected (GPU reference ranks 3–5 only), gap row added.
- T6 corrected to 104 (13 H × 2 ranks × 4 pairs).

## 2. Questions for review (moved from plan §9.2)

Answered in this round: the fp16 tolerance (question 9: both bounded fills and an override) and
the quick tier (part of question 5: D3).

1. **Coverage dashboard.** How do we view the latest coverage: the existing dashboard, or a new one?
2. **Platforms.** Which platforms does this plan target: TheRock CI, NPI pre-silicon, or both? Which architectures and operating systems on each?
3. **Deadline.** What is the deadline or tapeout date?
4. **Golden references and DVC.** §5 selects G1–G15; no golden data exists yet. Who generates it, on which reference, and is it stored through DVC like the other golden data?
5. **Tier categorization.** Is the split across quick, standard, comprehensive and full right now that quick holds 12 cases and standard every core cell (D3)?
6. **Matrix cases.** Which tensors, shapes, strides and ranks must the matrix cover beyond §2 and §3?
7. **Support claims.** Claims exist for eight Linux architectures from runs 47539328771 and 47647378401 plus gfx1030 local. Windows, gfx1100 and gfx1150 have none. The new case ids of this round are claimed on gfx1030, gfx90a, gfx942, gfx950, gfx1101, gfx1151, gfx1200 and gfx1201; quick and standard are complete except gfx120X hip kernel (§4). Which architectures need complete claims: those TheRock tests on a pull request (gfx942, gfx950, Windows gfx1101), or every target of the support matrix? Should X3/X5 skip on GPUs that share system memory (finding 4)?
8. **Coverage in CI.** PR CI runs quick and standard: 258 cases per architecture and engine. Comprehensive (701) runs in the nightly; full (364) has no lane. Is that enough, and should full get a lane?
9. **Dynamic tolerance.** Should batchnorm inference move to `calculateBatchnormInferenceTolerance` instead of the static tolerance and the fp16 override?

## 3. Findings and CI runs (moved from plan §9 / §9.1)

### Runs

| Item | Value |
|---|---|
| CI runs | TheRock Multi-Arch CI on `ead0c70051d`: [run 46628708933](https://github.com/ROCm/rocm-libraries/actions/runs/46628708933) (PR; Linux gfx94X, Windows gfx110X) and [run 46628927238](https://github.com/ROCm/rocm-libraries/actions/runs/46628927238) (dispatch; Linux gfx94X, gfx950). Both succeeded. |
| Build path | `Linux::release` and `Windows::release`, artifact group `multi-arch-release`; stage `Build Multi-Arch Stages / math-libs` for `gfx94X-dcgpu`, `gfx950-dcgpu`, `gfx110X-all` (runner gfx1101). |
| Test jobs | `Test <family> / Test miopenprovider` (2 shards), `Test <family> / Test hipkernelprovider` (4 shards), each `ctest -L ^standard$ -LE ex_gpu` on `hipdnn_integration_tests` (quick + standard). |
| CI baseline | [Run 45343234841](https://github.com/ROCm/rocm-libraries/actions/runs/45343234841) on `80255e5dda1` (Linux gfx94X, gfx950): 225 cases (quick 30, standard 195). HIP_MLOPS passed 224, skipped 1; MIOpen passed 134, skipped 91. |
| Full-level run | [Run 46904271717](https://github.com/ROCm/rocm-libraries/actions/runs/46904271717) on `82213bd0f8b` (dispatch; Linux gfx94X, gfx950, Windows gfx110X), labels `test:miopenprovider,test:hipkernelprovider,test_filter:full`. |
| Rebased full-level run | [Run 47539328771](https://github.com/ROCm/rocm-libraries/actions/runs/47539328771) on `6c4dd9d4666` (after #16796), every support-matrix family; `MIOPEN_ENGINE` and `hipkernel:BatchnormInference`. |
| Captured-sweep baseline | [rockrel run 44450853090](https://github.com/ROCm/rockrel/actions/runs/44450853090) (TheRock nightly gfx94X, 2026-11-19, quick–comprehensive): 265 of 267 captured cases below full ran; HIP_MLOPS passed 265; MIOpen passed 159, skipped 106; no failure. |
| Local, this round | gfx1030 Linux, all four levels, both engines, on the round-1 bundles: 0 failures; claims harvested and enforced on quick + standard (no claim failure, nothing of ours unclaimed). Plan §4.5. |
| Round-1 full-level run | [Run 47647378401](https://github.com/ROCm/rocm-libraries/actions/runs/47647378401) on `e3205ac0347`, same inputs as 47539328771: one batchnorm failure (X6 on gfx1201, finding 5), no fp16 one-step failure, no claim failure; 2,018 claim cells harvested. §8. |

### Findings (from the pre-round-1 case set, 1,195 cases)

- **Finding 1: fp16 tolerance on gfx90a, gfx942 and gfx950.** Three fp16 claim cases failed on both engines with identical output, each by one fp16 step:
  - `comprehensive` `s1_3d_i8x8x8_n2c16_fp16_cl_large`: 2 of 16,384 elements, −5708 vs −5704.
  - `full` `m3_2d_i7x7_n32c2048_fp16_cl`: 2 of 3,211,264, 2.064453 vs 2.066406.
  - `full` `m6_3d_i8x56x56_n2c64_fp16_cf`: 10 of 3,211,264, −2.052734 vs −2.050781.
  They passed on gfx1101, gfx1151, gfx1200, gfx1201 and gfx1030. Round 1: m3 and m6 fp16 now use the bounded fill (|y| ≤ 1.875); `large` and `tinyvar` fp16 get the override.
- **Finding 2: 64-bit indexing.** MIOpen runs both X3 cases and matches the CPU reference (gfx90a, gfx942, gfx950, gfx1101). `HIP_MLOPS_ENGINE` accepted X3 then failed to finalize (`engine -247`); `hipkernel:BatchnormInference` declines X3 on every architecture.
- **Finding 3: CI cannot run `full` for these providers.** Hip kernel provider jobs hit the 30-minute limit in later suites (flydsl SDPA); MIOpen jobs aborted in a convolution test (memory access fault in conv X3). Batchnorm cases had run or mostly run by then.
- **Finding 4: X3 on gfx1151.** The MIOpen test process was killed twice on `x3_2d_i46341x46341_n1c1_bf16_cf`; gfx1151 shares system memory, so `minimum_vram_mb` does not skip it. X5 has the same exposure.
- Windows in runs 47539328771 and 47647378401 ran no tests: the hipBLASLt client build failed (`matmul_gtest.cpp`, undeclared `RUN_TEST_ON_THREADS_STREAMS`). Linux gfx1150's runner was disabled.
- **Finding 5 (run 47647378401): X6 fails on gfx1201, both engines.** `full` `x6_2d_i4501x4501_n1c2_fp32_cf` (40.5 M elements, rocRAND device fill, CPU reference). The diff reports 0 mismatched and a max abs diff of 0 while the validator fails: `TensorDiff` (`hipdnn_test_sdk/utilities/TensorDiff.hpp`) compares `absDiff > threshold`, which is false for NaN, so a NaN in the expected or the device output fails the validator but shows no mismatch. Identical on both engines, passes on gfx90a, gfx942, gfx950, gfx1101, gfx1151 and gfx1030, so the device fill or the reference path on gfx1201 is the suspect, not an engine. Next: rerun on a gfx1201 host with `HIPDNN_TEST_HOST_INPUT_FILL=1`, as the report suggests, and count NaN in the expected and the actual output. The case is not weakened or skipped.
- Finding 1 is resolved by round 1: run 47647378401 passed every fp16 `large`, `tinyvar`, m3 and m6 case on gfx90a, gfx942 and gfx950.

Per-level results of run 46904271717 (pre-#16796):

| Architecture | Engine | comprehensive | full |
|---|---|---|---|
| gfx942, gfx950 Linux | HIP_MLOPS | 587 passed, 1 failed, 49 probes skipped | 350 passed, 2 failed, X3 failed |
| gfx942, gfx950 Linux | MIOpen | 494 passed, 1 failed, 93 skipped, 49 probes skipped | 302 passed, 2 failed, 48 skipped, X3 passed |
| gfx1101 Windows | HIP_MLOPS | 588 passed, 49 probes skipped | 352 passed, X3 failed |
| gfx1101 Windows | MIOpen | 495 passed, 93 skipped, 49 probes skipped | 304 passed, 48 skipped, X3 passed |

Claims harvested from run 47539328771 (claim cases only):

| Architecture (Linux) | MIOPEN_ENGINE | hipkernel:BatchnormInference | Source |
|---|---|---|---|
| gfx1030 | 942 | 1,120 | Local |
| gfx1101 | 944 | 1,120 | Run 47539328771 |
| gfx1151 | — | 1,120 | Run 47539328771; both MIOpen jobs stopped early |
| gfx1200 | 469 | 278 | Run 47539328771; runners split cases between gfx1200 and gfx1201 |
| gfx1201 | 473 | 560 | Run 47539328771 |
| gfx90a, gfx942, gfx950 | 468 each | 1,117 each | Run 47539328771; one MIOpen job each aborted (convolution) |

Coverage per level, develop vs plan (pre-round-1 numbers, for the record):

| Level | Cases | Shapes | C values | Cells | Ranks | All > 1 | Upcast | Activations | Statistic dtypes | Value regimes | Probes | Plan items |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quick, develop | 27 | 4 | 2 | 8 | 3–5 | 0 | 10 | 5 | 1 | 1 | 0 | 0 |
| standard, develop | 195 | 13 | 5 | 18 | 3–5 | 23 | 79 | 4 | 1 | 1 | 0 | 0 |
| comprehensive, develop | 45 | 6 | 4 | 11 | 3–5 | 12 | 17 | 4 | 1 | 1 | 0 | 0 |
| full, develop | 195 | 7 | 5 | 18 | 3–5 | 165 | 78 | 5 | 1 | 1 | 0 | 0 |
| all levels, develop | 462 | 18 | 7 | 18 | 3–5 | 200 | 184 | 6 | 1 | 1 | 0 | 0 |

After round 1: 1,323 cases (quick 12, standard 246, comprehensive 701, full 364); 1,033 with N, C and spatial all above 1; 104 probes; 4 regression cases; 7 value regimes.

## 4. Follow-ups (outside this PR)

| Item | Owner / where | Note |
|---|---|---|
| GPU reference: decline ranks outside 3–5 in `GpuBatchnormFwdInfPlanBuilder::isApplicable` | integration-tests harness | Review 4.5(c). Today it throws (rank < 3) or divides by zero (rank 6). |
| GPU reference: grid-stride loop on the spatial axis of the launcher | integration-tests harness | Review 4.5(g). X3, X5, X6 then verify on the GPU reference. |
| `hipkernel:BatchnormInference`: move the int-range stride check into applicability | hip kernel provider | `checkedNarrowToInt` throws in `compile()`. |
| VarianceExt plan: epsilon contract (1e-3, 1e-12, runtime epsilon ≠ 1.0) | VarianceExt plan | Review 4.5(a). |
| A CI lane for `full` | TheRock / CI owners | Needs a longer job limit or a per-op filter (finding 3). |
| Claim harvest of the round-1 case ids: remaining gaps | this ticket | Done from runs 47647378401 (2,018 cells) and 47678462486 (448 cells). Quick and standard complete on every Linux arch except gfx1200/gfx1201 hip kernel (a shard hangs in `TestKernel.LaunchesVectorAdd`). Comprehensive and full: gfx1201 and gfx950 hip kernel partial from run 47647378401. Windows: none (hipBLASLt client build fails on develop). |
| Windows hipBLASLt client build (`matmul_gtest.cpp:1573`, `RUN_TEST_ON_THREADS_STREAMS`) | hipBLASLt | Fails on develop too; blocks every Windows test job. |
| gfx120X hip kernel shard hangs in `TestKernel.LaunchesVectorAdd` | hip kernel provider / CI | Runs 47647378401 and 47678462486. |
| X6 on gfx1201 (finding 5) | this ticket, then harness or rocRAND owner | Repro with `HIPDNN_TEST_HOST_INPUT_FILL=1` on gfx1201; locate the NaN (input fill, CPU reference or engine). |
| `TensorDiff` reports 0 mismatches when an element is NaN | hipdnn test_sdk | `absDiff > threshold` is false for NaN; count NaN as a mismatch so the report agrees with the validator (finding 5). |
| Conv X3 memory access fault in `naive_conv_ab_nonpacked_fwd` (MIOpen) | MIOpen / conv owners | Aborts MIOpen shard 1 on every arch, so the batchnorm cases after it in that shard never run. |
| X3 / X5 on shared-memory GPUs (gfx1151) | harness `checkVramRequirement` | Host memory guard, or skip on APUs. |
| Migrate `generate_conv_fwd_bundles.py` and the SDPA generators to `bundle_generator_common.py` | integration-tests | DUP-1/2; one PR per generator, byte-identical output. |
| Golden data G1–G15 (`generate_batchnorm_inference_golden.py`) | this ticket | Plan §5. |
| Retire `BatchnormFwdInference/` once the golden cases pass | this ticket | T8. |
| Harvester purpose filter (I2) | integration-tests scripts | Until then harvest claim and regression cases only. |
| Per-activation statistics (ALMIOPEN-3207) | hipDNN | The F24 probe turns into a claim. |

## 5. Draft PR description (replaces the current one; show before posting)

---

## Summary

Adds the BatchnormInference test plan (RFC 0022, per-op test plans), its plan module and generator, and regenerates the batchnorm inference bundles from them: 1,323 cases (quick 12, standard 246, comprehensive 701, full 364) in `BatchnormInference/{Default,Alignment}` and `BatchnormInferencePointwise/{Default,Residual}`. Each case records the plan items it tests, its purpose (claim, probe or regression), its size class and its seed. The 462 captured cases of the two Default directories are retired; plan §4.6 maps each kind to the plan items that now hold its behaviour. Golden data (G1–G15) follows.

JIRA ID : ALMIOPEN-2903

## Risk Assessment

Risk 1. Test data, docs, offline scripts and two engine-TOML tolerance rows; no product code. Every captured case id in the two Default directories is replaced. Claims: eight Linux architectures from runs 47539328771 and 47647378401 plus gfx1030 local; the ids added in review round 1 are claimed from runs 47647378401 and 47678462486 on every Linux CI architecture; quick and standard are complete except gfx120X hip kernel. An unclaimed case that an engine declines skips; a case that runs and computes wrongly still fails. `BatchnormFwdInference/` is unchanged.

## ASIC Coverage

All four levels ran locally on gfx1030 (Linux) with both engines. TheRock CI ran quick and standard on gfx942, gfx950 and Windows gfx1101 (runs 46628708933, 46628927238) and all four levels on gfx90a, gfx942, gfx950, gfx1101, gfx1151, gfx1200 and gfx1201 (run 47539328771), before review round 1. On the round-1 case set, all four levels on gfx90a, gfx942, gfx950, gfx1101, gfx1151 and gfx1201 (run 47647378401): one failure, X6 on gfx1201 (below). Windows built nothing to test in either run (hipBLASLt client build failure). `full` has no CI lane; the nightly runs `comprehensive`.

## Testing Summary

* Integration bundles, round-1 case set, gfx1030, `MIOPEN_ENGINE` and `hipkernel:BatchnormInference`: 0 failures. Every case except X3 and X5 (which skip on 16 GB cards through `minimum_vram_mb`) runs on at least one engine exactly when its purpose is `claim` or `regression`: 1,004 on both, 209 on the hip kernel engine only (upcast, `identity`, `relu_lo0p1`), 2 on MIOpen only (`relu_slope0`), 104 probes on neither.
* Claims: harvested from that run with `scripts/harvest_support_claims.py --format json`, claim and regression cases only, and enforced on a second run of quick and standard: no claim failure, no BatchnormInference case unclaimed.
* TheRock multi-arch CI, run 47647378401, all four levels: results equal the gfx1030 run on every complete job (plus X5, which runs on cards above 16 GB); the earlier fp16 one-step failures on gfx90a, gfx942 and gfx950 are gone; no claim failure. One failure: `full` `x6_2d_i4501x4501_n1c2_fp32_cf` on gfx1201, both engines, with a NaN in the expected or device output (the diff shows 0 mismatches because it does not count NaN); under investigation. 2,018 claim cells harvested from the run.
* TheRock multi-arch CI, run 47678462486, quick and standard with the new claims enforced: 0 failures, no claim failure on any architecture or engine; 448 more claim cells harvested.
* Generator: deterministic; `--dry-run` changes nothing; it fails on an orphan plan item, an undeclared item, an illegal non-probe case, a fill that never reaches its upper clip, or a default fp16 output that can reach 2.
* `test_generate_batchnorm_inference_bundles.py` (CTest `hipdnn_batchnorm_inference_bundle_generator_python_tests`): 24 tests, including agreement of the plan's tables with the module.
* `verify_support_claims.py integration-test-bundles`, run by hand: the pre-commit hooks exclude `integration-test-bundles/`, so they do not check the sidecars.

## Testing Checklist

* [x] All levels, local gfx1030, both engines - `hipdnn_integration_tests --test-engine <ENGINE> --test-config <ENGINE>.toml --gtest_filter='<level>_BatchnormInference*'` - Status: Passed (0 failed)
  * quick 12: MIOpen 11 ran, 1 skipped; hip kernel 12 ran
  * standard 246: MIOpen 160 ran, 86 skipped; hip kernel 194 ran, 52 skipped
  * comprehensive 701: MIOpen 527 ran, 174 skipped; hip kernel 647 ran, 54 skipped
  * full 364: MIOpen 308 ran, 56 skipped; hip kernel 360 ran, 4 skipped
* [x] Claim enforcement, quick and standard - Status: Passed (`claim_failures` empty, both engines)
* [x] Generator tests (CTest, 24) and the integration-tests python CTests - Status: Passed
* [x] `verify_support_claims.py integration-test-bundles` - Status: Passed
* [x] Generator `--dry-run` - Status: Passed (0 files would change)
* [x] Pre-commit hooks on the changed non-bundle files - Status: Passed
* [x] TheRock multi-arch CI on the round-1 case set, all levels - [run 47647378401](https://github.com/ROCm/rocm-libraries/actions/runs/47647378401) - Status: 1 batchnorm failure (X6, gfx1201); other job failures are conv X3, SDPA timeouts and the Windows build, none in batchnorm
* [x] TheRock multi-arch CI, quick and standard, claims enforced - [run 47678462486](https://github.com/ROCm/rocm-libraries/actions/runs/47678462486) - Status: Passed for batchnorm (0 failed, `claim_failures` empty); job failures are a gfx120X unit-test hang and the Windows hipBLASLt build

## Technical Changes

* `docs/test-plans/batchnorm-inference.md`: the plan in the RFC 0022 template: feature inventory (F1–F24), shape catalog (S, L, M1–M14, H1–H13, X1–X6), level contents and counts, probes and regression pins, products not run (T1–T11), deviations (D1–D3), measured run, captured cases retired, golden reference (G1–G15), pass criteria and exhaustive mode.
* `reference-data-scripts/batchnorm_inference_plan.py`, `generate_batchnorm_inference_bundles.py`, and the shared `bundle_generator_common.py`.
* `integration-test-bundles/{quick,standard,comprehensive,full}/BatchnormInference/{Default,Alignment}` and `BatchnormInferencePointwise/{Default,Residual}`: generated templates, sweeps and sidecars.
* `MIOPEN_ENGINE.toml`, `hipkernel_BatchnormInference.toml`: one fp16 override row each (`*_BatchnormInference_Default.*_fp16_*_large`, `*_fp16_*_tinyvar`: atol 5e-4, rtol 1e-3), from the one-step failure observed on gfx90a, gfx942 and gfx950.
* `tests/test_generate_batchnorm_inference_bundles.py`, registered in CMake and `test_categories_external.yaml`.
* Docs: the plan in the test-plans index; generator section in `reference-data-scripts/README.md`.

## Changes in review round 1

Quick 55 → 12 (D3: standard holds every core cell); fp16 fills bounded below 2 plus the TOML override; clip fills reach the clip; `identity` claims and epilogue probes; residual and alignment directories; split dtype, downcast, non-packed, per-activation and non-virtual-output probes; M8–M14, H12–H13, X5–X6; mid-variance and fused tiny-variance fills; #14363 and #16803 regression pins; F7/F13 derived; shared generator module; §9 removed from the plan; `KNOWN_TESTING_GAPS.md` moved to a separate PR.

## Follow-up work

Golden data for G1–G15; X6 on gfx1201; the remaining claim gaps (MIOpen quick/standard where shard 1 aborted, Windows); GPU-reference rank check and grid-stride fix; `full` CI lane; retire `BatchnormFwdInference/` once the golden cases pass. The open questions are in the first comment below.

## Interaction with other open PRs

* #16110 (draft, same ticket) rewrites the same directories. This PR is proposed as the canonical one; see the comment on #16110.
* The `KNOWN_TESTING_GAPS.md` bullet is a separate doc PR stacked on this one.

---

## 6. Draft comment for #16110 (show before posting)

---

Hi @mjain, thanks for this draft. ALMIOPEN-2903 now has two PRs rewriting the same `BatchnormInference/Default` and `BatchnormInferencePointwise/Default` sweeps, with plan and generator modules at the same paths, so they cannot both merge.

I'd like to propose #16638 as the canonical PR for the ticket. It carries the RFC 0022 plan, per-case `purpose` and `plan_items`, probes for the unsupported features, and claims harvested on eight Linux architectures. Its generator now has its own pytest drift test (`test_generate_batchnorm_inference_bundles.py`), which covers what this PR's test file checks.

The main design difference is that #16110 keeps the captured case ids and their claims, while #16638 retires them. Plan §4.6 of #16638 maps each captured case kind to the cases that now hold it.

If that works for you, could this PR be closed in favour of #16638? If you'd rather keep anything from it, tell me which part and I'll port it into #16638.

---

## 7. Separate doc PR: `KNOWN_TESTING_GAPS.md` (local branch only, not pushed)

Branch `users/amsha-amd/almiopen-2903-bn-gaps-doc`, one commit on top of this PR's branch (it links to the plan). Proposed bullet:

> - **Batchnorm inference bundles leave three features out.** Inferred output shapes, NaN and Inf inputs, and repeat-run determinism have no bundle case ([plan §6](../../../../dnn-providers/integration-tests/docs/test-plans/batchnorm-inference.md#6-pass-criteria-and-reference-prerequisites)).

Why separate: the file is under `projects/hipdnn/docs/`, so editing it widens TheRock's CI matrix for this PR (review ROCK-2).

## 8. Run log (newest first)

Every run of this PR's bundles, with its baseline, claims, failures and observations.

### Code coverage, develop vs branch (gfx1030 local, 2026-12-07)

- Build `build-cov`: the same configuration as `build/` plus `-fprofile-instr-generate -fcoverage-mapping` (host code only; the device kernels are compiled at run time and are not instrumented). The providers' own `*_ENABLE_COVERAGE` options cannot all be on in one superbuild (each defines a `coverage` target).
- Same binaries for both variants; only the bundle root (`HIPDNN_TEST_GOLDEN_DATA_DIR`) and the engine TOML differ. Develop = merge-base `023e6534122`. Filter: our four directories, all four levels.
- Runs: develop 462 cases (MIOpen 252 passed, hip kernel 422); branch 1,323 (MIOpen 1,006, hip kernel 1,213); 0 failures. Scripts: `scratch/almiopen-2903/cov/run_cov.sh`, `func_cov.py`.
- Inference scope = functions of `MiopenBatchnormFwdInferencePlan.cpp`, `MiopenBatchnormPlanBuilder.cpp`, `MiopenBatchnormApplicabilityChecks.cpp` (MIOpen) and `BatchnormFwdInferenceKernel.cpp`, `BatchnormApplicabilityChecks.cpp`, `BatchnormCommon.hpp`, `BatchnormKernelCompileOptions.hpp` (hip kernel), minus training, backward, VarianceExt and training-only helpers.

| Engine | Lines, develop | Lines, branch | Branches, develop | Branches, branch |
|---|---|---|---|---|
| MIOpen, inference scope | 489 / 735 = 66.5% | 533 / 735 = 72.5% | 107 / 298 = 35.9% | 121 / 298 = 40.6% |
| hip kernel, inference scope | 447 / 592 = 75.5% | 484 / 592 = 81.8% | 80 / 128 = 62.5% | 86 / 128 = 67.2% |
| MIOpen, whole files (incl. training/backward) | 41.1% | 46.7% | — | — |
| hip kernel, whole files (incl. training/backward) | 23.6% | 25.5% | — | — |

- Functions the branch reaches further: MIOpen `validateFixedDataType`, `validatePackedTensors`, `validateDimensionCount`, `validateConsistentShapes` (now 100%), `validateConsistentLayouts`, `validateConsistentDimensions`, `isGraphApplicable`; hip kernel `checkTensorShapesSupported`, `checkTensorDataTypesSupported`, `checkInferenceTensorConfigSupported` (now 100%), `checkInferenceActivationTensors`. These are the probe rejection paths (dtype splits, non-packed, rank, shape, alignment, residual, per-activation statistics).
- The execute paths (`BatchnormFwdInferencePlan::execute`, `buildBatchnormFwdInferenceKernel`) were already 100% on develop.

### Claim coverage per family, develop vs branch (sidecars, 2026-12-07)

- Develop claims sit on 462 cases, the branch's on 1,323. Reach = cases the engine runs on a large GPU: develop MIOpen 252, hip kernel 422; branch MIOpen 1,010, hip kernel 1,215.
- Linux, branch vs develop: gfx942 / gfx950 / gfx90a MIOpen 752 (74.5% of reach; comprehensive and full shard-1 cells verified but unclaimed: shard 1 aborted in conv X3 before its claim summary) vs 252; hip kernel 1,198–1,215 (98.6–100%) vs 420–422. gfx1101 MIOpen 1,010 and hip kernel 1,215 (100%). gfx1151 hip kernel 1,215 (100%), MIOpen 171 (16.9%: both full-run shards aborted). gfx1200 + gfx1201 MIOpen 1,005 (99.5%), hip kernel 1,060 (87.2%). gfx1030 1,006 / 1,213 (local).
- **Lost relative to develop:** develop claims Windows (gfx1030 MIOpen, gfx1101 hip kernel, gfx1151 both engines), Linux gfx1100 hip kernel and Linux gfx1150 both engines; the branch has none there (captured ids retired; no CI run reached those targets). An unclaimed case still runs and is verified; only the claim guard is missing.

### Round 1 standard-level run (dispatched 2026-12-06)

- Commit `c287e0e5eb5` (round-1 case set plus the 2,018 cells harvested from run 47647378401), fresh build so the new sidecars are enforced.
- Inputs: same families as run 47647378401, `pr_labels=test:miopenprovider,test:hipkernelprovider,test_filter:standard` (quick + standard).
- Run id: [47678462486](https://github.com/ROCm/rocm-libraries/actions/runs/47678462486). PR CI on the same commit: [run 47678346280](https://github.com/ROCm/rocm-libraries/actions/runs/47678346280).
- Purpose: fill the claim gaps where run 47647378401 stopped early (MIOpen quick/standard on gfx90a, gfx942, gfx950, gfx1151; hip kernel on gfx1201, gfx950). Conv X3, which aborted MIOpen shard 1, runs only at `full`.
- Expect: no claim failure; unclaimed support only for those gaps; X6 does not run (full only).
- Status: completed, failure. **Batchnorm inference: 0 failures; no claim failure** (`claim_failures` and `failed_in_use` empty in all 123 engine summaries, enforcing). Runners: gfx1101, gfx1151, gfx90a, gfx942, gfx950, and gfx1200 plus gfx1201 sharing the gfx120X jobs.

| Arch | Engine | quick (12) | standard (246) |
|---|---|---|---|
| gfx90a, gfx942, gfx950, gfx1101, gfx1151 | MIOpen | 11 / 1 / 0 | 160 / 86 / 0 |
| gfx90a, gfx942, gfx950, gfx1101, gfx1151 | hip kernel | 12 / 0 / 0 | 194 / 52 / 0 |
| gfx1200 + gfx1201 | MIOpen | 11 / 1 / 0 | 160 / 86 / 0 |
| gfx1200 + gfx1201 | hip kernel | 8 / 0 / 0 (partial) | 145 / 38 / 0 (partial) |

- Every complete row equals the gfx1030 local run.
- Job failures, none ours: gfx120X hip kernel shard 2 timed out in `hip_kernel_provider_tests` (`TestKernel.LaunchesVectorAdd`) before any bundle suite, the same hang as run 47647378401; Windows `math-libs` failed for gfx110X, gfx103X and gfx1151 on the hipBLASLt client (`matmul_gtest.cpp:1573`, `RUN_TEST_ON_THREADS_STREAMS`). `origin/develop` has the same line, so this is a develop problem and a rebase does not fix it.
- Unclaimed support in our directories: the gaps listed above only. Harvested with `harvest_support_claims.py --format json` over the 36 job logs, then `write_claims3.py`: **448 cells**, 0 probe cells (gfx1151 MIOpen 171, gfx1200 hip kernel 76, gfx1200 MIOpen 51, gfx90a / gfx942 / gfx950 MIOpen 47 each, gfx950 hip kernel 9). One log had no support block (gfx120X hip kernel shard 2).
- Sidecar totals after the harvest: quick 127 + 47, standard 1,206 + 1,458 (`BatchnormInference/Default` + `BatchnormInferencePointwise/Default`); comprehensive and full unchanged. `verify_support_claims.py` passed; generator `--dry-run` 0 changes; 24 generator tests passed.
- PR CI on the same commit ([run 47678346280](https://github.com/ROCm/rocm-libraries/actions/runs/47678346280)): every gfx94X test shard passed (miopenprovider, hipkernelprovider, hipblasltprovider); Windows gfx110X build failed on the same hipBLASLt error.
- Claim coverage of quick and standard is now complete for both engines on gfx90a, gfx942, gfx950, gfx1101, gfx1151 and gfx1030; gfx1200/gfx1201 hip kernel is partial (the hung shard), Windows has none.

### Round 1 TheRock run (dispatched 2026-12-06)

- Commit: the round-1 head of `users/amsha-amd/almiopen-2903-bn-inference-plan` (case set `e7ce996bdb4`).
- Inputs (same as run 47539328771): `linux_amdgpu_families=gfx94X,gfx950,gfx90a,gfx110X,gfx1150,gfx1151,gfx120X`, `windows_amdgpu_families=gfx110X,gfx1151,gfx103X`, `pr_labels=test:miopenprovider,test:hipkernelprovider,test_filter:full`.
- Run id: [47647378401](https://github.com/ROCm/rocm-libraries/actions/runs/47647378401), on `e3205ac0347`. Runners: gfx1101 (gfx110X), gfx1201 (gfx120X), gfx942 (gfx94X).
- Baseline: run 47539328771 (pre-round-1 case set): three fp16 one-step failures on gfx90a, gfx942, gfx950 (finding 1); X3 killed on gfx1151 (finding 4); hip kernel jobs time out in later suites; MIOpen jobs abort in conv X3.
- Expect: no fp16 one-step failures (bounded fills plus the TOML override); new ids unclaimed on every arch except gfx1030, so they report `unclaimed_support`; probes skip on both engines; X3 and X5 may be killed on gfx1151.
- Status: completed, failure. No batchnorm inference failure except X6 on gfx120X (below); every job failure is outside our suites.

Batchnorm inference results (passed / skipped / failed; `MIOPEN_ENGINE` and `hipkernel:BatchnormInference` streams only; the hip kernel job also runs our bundles under other hip kernel engines, which decline them):

| Arch (runner) | Engine | quick (12) | standard (246) | comprehensive (701) | full (364) |
|---|---|---|---|---|---|
| gfx1101 | MIOpen | 11 / 1 / 0 | 160 / 86 / 0 | 527 / 174 / 0 | 312 / 52 / 0 |
| gfx1101 | hip kernel | 12 / 0 / 0 | 194 / 52 / 0 | 647 / 54 / 0 | 362 / 2 / 0 |
| gfx1151 | MIOpen | not reached | not reached | 527 / 174 / 0 | 312 / 52 / 0 |
| gfx1151 | hip kernel | 12 / 0 / 0 | 194 / 52 / 0 | 647 / 54 / 0 | 362 / 2 / 0 |
| gfx1201 | MIOpen | 11 / 1 / 0 | 160 / 86 / 0 | 527 / 174 / 0 | 307 / 56 / **1** |
| gfx1201 | hip kernel | 11 / 0 / 0 (partial) | 98 / 26 / 0 (partial) | 322 / 28 / 0 (partial) | 179 / 2 / **1** (partial) |
| gfx90a, gfx942, gfx950 | MIOpen | 6 / 0 / 0 (partial) | 82 / 42 / 0 (partial) | 527 / 174 / 0 | 312 / 52 / 0 |
| gfx90a, gfx942 | hip kernel | 12 / 0 / 0 | 194 / 52 / 0 | 647 / 54 / 0 | 362 / 2 / 0 |
| gfx950 | hip kernel | 11 / 0 / 0 (partial) | 145 / 40 / 0 (partial) | 486 / 40 / 0 (partial) | 272 / 1 / 0 (partial) |

- Every complete row equals the gfx1030 local run except full: X5 now runs (cards above 16 GB), so hip kernel 362 / 2 (X3 declined) and MIOpen 312 / 52.
- **fp16 one-step failures (finding 1): gone.** All fp16 `large`, `tinyvar`, m3 and m6 cases passed on gfx90a, gfx942 and gfx950, both engines.
- **Failure: X6 on gfx1201, both engines** (finding 5): `full_BatchnormInference_Default.x6_2d_i4501x4501_n1c2_fp32_cf`. The report reads "Mismatched: 0, Max abs diff: 0" yet the validator fails; NaN on either side makes `TensorDiff` count nothing, so the expected or the device output holds NaN. X6 passed on every other arch, both engines. It is the only batchnorm case with a rocRAND device fill and runs on the CPU reference (GPU reference grid declines it).
- Probes: none ran on either engine. X3: MIOpen ran both X3 cases; hip kernel declines X3.
- Missing coverage, all from jobs that stopped before or during our suites:
  - MIOpen shard 1 on gfx90a, gfx942, gfx950, gfx1151 and both gfx1151 shards: memory access fault in `full_ConvolutionFwd_Default.x3_2d_i46341x46341_n1c1k1_f1x1_*` (`naive_conv_ab_nonpacked_fwd`), finding 3. On gfx1151 this was the conv X3, not our X3 (finding 4 did not recur).
  - gfx1201 hip kernel shards 1 and 2: timed out inside `hip_kernel_provider_tests` (`TestKernel.LaunchesVectorAdd`, `TestHandleDeviceResolver...`), before any bundle suite.
  - gfx950 hip kernel shard 3: no log (the API returns BlobNotFound; the Test step has no conclusion).
  - Every other hip kernel shard timed out at 30 minutes in SDPA suites, after our suites finished (finding 3).
- Other failures, not ours: bf16 convolution cases on gfx1101 and gfx1151 MIOpen (`l10`, `l40`, `r136`, `x2`, `x4`, `ConvolutionFwdPointwise l19`); `TestGpuFlydslSdpaRdnaDispatch.ReadsNothingPastExactBuffersForATrailingEmptySequence` on gfx1201.
- Windows: no tests. `math-libs (gfx1151)` failed building the hipBLASLt client (`matmul_gtest.cpp:1573`, undeclared `RUN_TEST_ON_THREADS_STREAMS`), as in run 47539328771. gfx1150: runner disabled.
- Support claims: `claim_failures` and `failed_in_use` empty in every summary. Unclaimed support in our directories was only the round-1 ids (M8–M14, H12/H13, X5/X6, tinyvar, clamp) plus gfx1201 cells that run 47539328771 had put on gfx1200 runners.
- Claims harvested: `harvest_support_claims.py --format json` over the 36 job logs, then `write_claims3.py` (our four directories, claim and regression cases only): **2,018 cells**, 0 probe cells. Three logs had no support block (gfx950 hip kernel shard 3, gfx1201 hip kernel shards 1 and 2).

| Arch | MIOPEN_ENGINE cells | hipkernel:BatchnormInference cells |
|---|---|---|
| gfx1101 | 66 | 95 |
| gfx1151 | — (not reached) | 95 |
| gfx1201 | 532 | 251 |
| gfx90a | 237 | 98 |
| gfx942 | 237 | 98 |
| gfx950 | 237 | 72 |

- Sidecar totals after the harvest: quick 103 + 38, standard 982 + 1,267, comprehensive 5,307 + 2,225, full 823 + 3,211 (`BatchnormInference/Default` + `BatchnormInferencePointwise/Default`; Alignment and Residual hold probes only). `verify_support_claims.py` passed; generator `--dry-run` 0 changes; 24 generator tests passed.

### Round 1 local run (gfx1030 Linux, 2026-12-06)

- Bundles of `e7ce996bdb4`, both engines, all four levels: 0 failures.

| Level | Cases | MIOPEN_ENGINE ran / skipped | hipkernel:BatchnormInference ran / skipped |
|---|---|---|---|
| quick | 12 | 11 / 1 | 12 / 0 |
| standard | 246 | 160 / 86 | 194 / 52 |
| comprehensive | 701 | 527 / 174 | 647 / 54 |
| full | 364 | 308 / 56 | 360 / 4 |

- 1,004 cases run on both engines, 209 on the hip kernel engine only (upcast, `identity`, `relu_lo0p1`), 2 on MIOpen only (`relu_slope0`), 104 probes on neither; X3 and X5 skip (`minimum_vram_mb` above 16,368 MB).
- No probe ran on either engine (alignment, residual, F23, F24, strides, dtypes all declined).
- Claims: 157 cells added for gfx1030 (claim and regression cases only); enforced rerun of quick and standard: `claim_failures` empty, no BatchnormInference case unclaimed.
