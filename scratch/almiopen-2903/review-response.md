## Review round 1: Adam Dickin's deep review analysis and how it is addressed

Adam Dickin ran a deep review of this PR at head `82213bd0f8b` (base `94a668bfbfd`). He built the head on gfx90a, ran `ctest -L standard` (60/60 passed), ran the comprehensive and full levels on both engines, mutation-tested the plan module and the hip kernel ReLU6 clip, and had a second agent re-check every finding. Thanks, Adam. The full review record is in the internal `rocm-hipdnn-knowledge` repository (`PRs/integration-tests/16638-batchnorm-inference-plan-bundles`).

Below are his findings and the status of each at head `332e7829236`. More detail per item is in [`scratch/almiopen-2903/pr-notes.md`](https://github.com/ROCm/rocm-libraries/blob/332e7829236412306b4789da88bca2496d5e56cc/scratch/almiopen-2903/pr-notes.md), which is removed before merge.

### Must-address findings

| # | Finding | Status |
|---|---|---|
| 1 | Three fp16 cases fail by one ulp on both engines on gfx90a (RUN-1) | Fixed. Default fp16 fills keep \|y\| below 2 and the generator refuses a default fp16 case that can reach 2. The fp16 `large` and `tinyvar` cases get a TOML override (atol 5e-4, rtol 1e-3) in both engine TOMLs. m3 and m6 fp16 use the bounded fill. All of them passed on gfx90a, gfx942 and gfx950 in [run 47647378401](https://github.com/ROCm/rocm-libraries/actions/runs/47647378401). |
| 2 | The two X3 probes fail on `HIP_MLOPS_ENGINE` at plan finalize (RUN-2) | `hipkernel:BatchnormInference` declines X3 on every architecture, and MIOpen runs X3 and matches the CPU reference. Moving the int-range stride check into applicability is a hip kernel provider follow-up. |
| 3 | Claims cover gfx1030 Linux only, so claim enforcement does nothing on the CI architectures (AUTH-2) | Fixed. 2,018 claim cells were harvested from run 47647378401 and 448 more from [run 47678462486](https://github.com/ROCm/rocm-libraries/actions/runs/47678462486). Quick and standard are fully claimed on gfx90a, gfx942, gfx950, gfx1101, gfx1151 and gfx1030. gfx1200/gfx1201 hip kernel is partial because a shard hangs in `TestKernel.LaunchesVectorAdd`. Windows has no claims because the hipBLASLt client build fails on develop. |
| 4 | Comprehensive and full run in no CI lane, and the author's run has no log (AUTH-1) | Every run is now linked with its logs and per-level results (runs 47539328771, 47647378401 and 47678462486, plus gfx1030 locally). The nightly runs comprehensive. Whether `full` gets a CI lane is an open question for the CI owners. |
| 5 | The generator and plan module have no registered test (TESTB-1) | Fixed. `test_generate_batchnorm_inference_bundles.py` (24 tests) is registered as the CTest `hipdnn_batchnorm_inference_bundle_generator_python_tests`. It also checks the plan's tables against the module. |
| 6 | No ReLU6 case reaches the upper clip, so an engine that ignores the clip passes all 133 (TESTQ-1) | Fixed. Clip cases fill x in [-16, 16], and fp16 clip cases use an exact fill. The generator fails if the upper clip is unreachable. |
| 7 | Quick holds 55 GPU cases, against 27 on base (TIER-1) | Fixed. Quick now holds 12 cases, and every core cell moves to standard. This is recorded as deviation D3 from RFC 0022 §8.1. |
| 8 | Plan §9.2 is review chatter in a committed doc (LEAK-1) | Fixed. §9 is deleted and the banner no longer carries review status or CI results. |

### Coverage additions from §4.5 to §4.7

- IDENTITY added as an epilogue of the fused graph. Probes added for sigmoid, tanh, swish and GELU-tanh, and for a residual add + ReLU graph (`BatchnormInferencePointwise/Residual`).
- Alignment directory `BatchnormInference/Alignment`, using `start_offsets` and per-tensor `alignment` (CORR-1, F10).
- Split dtype probes by tensor group, plus downcast and cross-type probes (APPL-3).
- Non-packed probes: `np_batch`, `np_overlap` and `np_stats`.
- A per-activation statistics probe (F24, linked to ALMIOPEN-3207) and a non-virtual batchnorm output probe (F23).
- New shapes: M8–M14, H12–H13, X5 (indices above 2^31) and X6.
- Fused upcast, tiny variance for every dtype and for fused graphs, a mid-variance regime, and fused C = 1 and C = 3.
- Regression pins for #14363 (`relu_slope0`) and #16803 (clamp cache) as `regression` cases.
- Epsilon, int8/fp8 and folding are documented as out of scope. The F1 oracle is corrected (the GPU reference handles ranks 3–5 only).

### Section 6 suggestions

- The shared generator code moved into `bundle_generator_common.py` (DUP-1/2/5/6). The conv and SDPA generators migrate in follow-up PRs.
- An `AXES` table drives plan items and probe reasons, and `ACTS` roles derive the activation lists (DUP-3). F7 and F13 are now derived from case fields (CORR-2).
- The `KNOWN_TESTING_GAPS.md` edit is reverted from this PR and moves to a separate doc PR, because it widens TheRock's CI matrix (ROCK-2).
- #16638 is proposed as the canonical PR for ALMIOPEN-2903 instead of #16110 (DUP-7).

### Still open

- X6 on gfx1201, both engines (`full` `x6_2d_i4501x4501_n1c2_fp32_cf`): the output equals the CPU reference (0 mismatched elements, largest difference 0), yet the host validator returns false without logging an element. It logs every NaN, Inf or out-of-tolerance element, so this is not a NaN: the fault is in the comparison path on gfx1201, not in the engines. A repro on gfx1201 is next. (Corrected after review round 2; this item first said NaN.) The case is not skipped or weakened.
- Golden data G1–G15, the GPU-reference rank check and grid-stride fix, and a CI lane for `full` are follow-ups.
