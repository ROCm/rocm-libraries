# MIOpen Env-Var Usage in Production Frameworks — Audit

Companion to RFC 0001 (`0001_HipdnnForwardingWrapper.md`). This is Phase 3, task 1 (§5.4, §7 Phase 3; backlog item 21, ALMIOPEN-2175). It is the prioritization input for the MIOpen → hipDNN env-var mapping (Phase 3, task 2).

## TL;DR

- Frameworks configure MIOpen through its C API, not through `MIOPEN_*` env vars. Env vars show up only in CI, Docker, tests, and docs.
- Only 9 of MIOpen's 235 env vars matter in practice. The rest are long tail.
- The wrapper has a bug: on forwarded convs it ignores the `DETERMINISTIC` and `FP16_ALT_IMPL` env overrides.
- Most framework conv calls are not forwarded, so the find/tuning vars matter mainly for PyTorch conv today.

## Next steps (ALMIOPEN-2176)

1. **Fix the env-override bug.** Make the wrapper use MIOpen's effective `DETERMINISTIC` / `FP16_ALT_IMPL` value, not the raw attribute (§3).
2. **Honor the tuning policy on forwarded conv and BatchNorm.** Map `FIND_MODE` / `FIND_ENFORCE` to the hipDNN tuning policy, with the API winning over env (§3, §6).
3. **Map the simple vars.** `MIOPEN_LOG_LEVEL` → `HIPDNN_LOG_LEVEL` (the level scales need a translation table); `MIOPEN_CUSTOM_CACHE_DIR` → `HIPDNN_CACHE_DIR`. Decide what `MIOPEN_USER_DB_PATH` maps to, since hipDNN has no perf DB (§6). These apply to every forwarded family, and they are the only vars pooling needs (§4).
4. **Decline or warn on the long tail.** If a per-solver `MIOPEN_DEBUG_*` var is set, keep the call on native MIOpen (§6, §7).
5. **Close the PyTorch Find gap.** The forwarded conv should run the algorithm Find chose (§4).
6. **Document and report.** Write the user-facing mapping doc and note `MIOPEN_NAIVE_DISABLE_IF_ALT` there as not existing. File against MIGraphX for the non-existent `MIOPEN_FIND_DB_PATH` (§5).

The rest of this document is the evidence behind these steps.

## Terms

- **Framework**: a library outside MIOpen and hipDNN that calls the MIOpen C API directly. The audited frameworks are PyTorch, TensorFlow, JAX/XLA, MIGraphX, and ONNX Runtime (through MIGraphX). Neither MIOpen nor hipDNN counts as a framework here.
- **MIOpen**: the library whose `MIOPEN_*` env vars are audited.
- **Wrapper**: the public `libMIOpen.so` from RFC 0001. It forwards a fixed set of MIOpen entry points (`kForwardingEntries`) to hipDNN.
- **hipDNN**: where forwarded calls go. No audited framework calls hipDNN directly, and hipDNN's own env vars are out of scope.

## Findings

- **Frameworks don't set `MIOPEN_*` env vars in their shipped code.** They control MIOpen through its C API instead: conv descriptor attributes, `miopenSetConvolutionFindMode`, the `exhaustiveSearch` argument, and Find 2.0 options. Env vars appear only in CI scripts, Dockerfiles, test harnesses, and docs.
- **9 vars matter.**
  - Tuning/find: `FIND_MODE`, `FIND_ENFORCE`, `USER_DB_PATH`, `CUSTOM_CACHE_DIR`.
  - Logging: three vars.
  - Numerics: `DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL`, `DEBUG_CONVOLUTION_DETERMINISTIC`.
  - The other ~225 declared vars are long tail.
- **Some vars have an API twin, and the winner differs.**
  - Find/tuning: the API wins over the env var.
  - `DETERMINISTIC` and `FP16_ALT_IMPL`: the env var wins over the attribute.
  - The mapping must keep both rules (§3).
- **The wrapper drops the env-wins overrides.** When it forwards a conv to hipDNN, it reads the raw attribute instead of MIOpen's effective value. So `MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC` and `..._ATTRIB_FP16_ALT_IMPL` do nothing on forwarded convs (§3).
- **Most framework conv calls are not forwarded, so they stay on native MIOpen even with forwarding on.**
  - XLA/TF/JAX use `miopenConvolution*Immediate`.
  - MIGraphX (and so ONNX Runtime) uses Find 2.0, Immediate, and fusion plans.
  - Only PyTorch's default conv path, BatchNorm (PyTorch and XLA), and pooling (TensorFlow ops, and MIGraphX when opted in) hit `kForwardingEntries`. Pooling is forwarded once #16945 merges.
  - Find/tuning vars therefore matter today mainly for PyTorch conv (§4).
- **Two vars set by AMD artifacts do not exist in MIOpen:**
  - `MIOPEN_FIND_DB_PATH`, set in the MIGraphX Dockerfiles.
  - `MIOPEN_NAIVE_DISABLE_IF_ALT`, mentioned in the ROCm changelog.

## 1. Method

1. **Get the code.** We took shallow clones of the latest version of each framework repo on 2026-12-17 (exact commits in §8).
2. **Search it.** In each repo, `git grep` looked for three things:
   - any `MIOPEN_*` name (`MIOPEN_[A-Z_]+`);
   - calls into the MIOpen API (`miopen*`);
   - code that reads env vars (`getenv`, `ReadBoolFromEnvVar`, `os.environ`, Bazel `--test_env`, Dockerfile `ENV`).
3. **Label each hit by where it lives.** **lib**, **docker**, and **docs** hits reach end users; **CI** and **test** hits only affect how the framework itself is tested.
   - **lib**: shipped library code
   - **CI**: CI or bench scripts
   - **test**: test harness
   - **docker**: published container
   - **docs**: user-facing documentation or release notes
4. **List MIOpen's own vars.** We counted every `MIOPEN_DECLARE_ENV_VAR*` in `projects/miopen`: 235 vars, 62 of them not `DEBUG`.
   - The user-facing list is [`docs/reference/env_variables.rst`](../docs/reference/env_variables.rst), which documents 141 of them. This audit does not repeat that list. It covers only the vars frameworks actually set; the rest are long tail (§7).
5. **Check who wins.** When a var and its API twin are both set, we read MIOpen source at develop commit `3c93fd0eab2` to see which one takes effect (§3).

## 2. Production-relevant vars, per framework

### PyTorch (upstream `pytorch/pytorch` and `ROCm/pytorch`; identical in substance)

| Var | Value | Context | Evidence |
|---|---|---|---|
| `MIOPEN_FIND_MODE` | `FAST` | CI (benchmark/microbenchmark jobs, `*rocm*` builds) | `.ci/pytorch/test.sh:2776,2811` (fork: `:2744,2779`) |
| `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL` | `0`/`1`, user-set | docs (user override) | `docs/source/notes/numerical_accuracy.md:199` |

API-driven behavior (no env involved):

- `aten/src/ATen/miopen/Descriptors.h:154`: **always** sets `MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC` from `torch.backends.cudnn.deterministic`.
- `Descriptors.h:156`: calls `miopenSetConvolutionFindMode(Normal)` when `torch.backends.cudnn.benchmark` is set.
- `Conv_miopen.cpp`:
  - `miopenFind*Algorithm(exhaustiveSearch = benchmark)`, then takes `perfResults[0]`.
  - When deterministic and not benchmark, the default is the GEMM algorithm.
- `numerical_accuracy.md`: PyTorch relies on MIOpen's default FP16 alt-impl behavior, which uses the alternate implementation for backward only.
- PyTorch never calls `miopenPooling*`.

Framework-level vars that change which MIOpen calls are made: `PYTORCH_MIOPEN_SUGGEST_NHWC` (`ConvUtils.h`) and `PYTORCH_MIOPEN_SUGGEST_NHWC_BATCHNORM` (`Normalization.cpp`). They select layouts and are out of scope for the mapping.

### TensorFlow ROCm / JAX / XLA (shared `xla/stream_executor/rocm/rocm_dnn.cc`)

| Var | Value | Context | Evidence |
|---|---|---|---|
| `MIOPEN_FIND_ENFORCE` | `5` | CI | `ROCm/tensorflow-upstream` `tensorflow/tools/ci_build/linux/rocm/run_xla.sh:136` |
| `MIOPEN_FIND_MODE` | `1` (Normal) | CI | same file, `:137` |
| `MIOPEN_DEBUG_CONV_WINOGRAD` | `0` | CI | `run_gpu_single.sh:118` |
| `MIOPEN_DEBUG_GCN_ASM_KERNELS` | `0` | docs (old release note) | `RELEASE.md:8836` |

API-driven behavior:

- `rocm_dnn.cc:298` / `:680`: sets `ATTRIB_DETERMINISTIC=1` when `tsl::OpDeterminismRequired()` is true (`TF_DETERMINISTIC_OPS`, `enable_op_determinism`, JAX `xla_gpu_deterministic_ops`).
- `:3011, :3138, :3342`: sets `ATTRIB_FP16_ALT_IMPL=1` for FP16 backprop.
- `:3416` (`PopulateMIOpenFindDb`): calls `miopenFind*Algorithm` with `exhaustiveSearch=false`. Algorithms are then enumerated with `GetSolution`.
- Execution:
  - Conv uses `miopenConvolution{Forward,BackwardData,BackwardWeights}Immediate` only (`:2876–2893`; TF fork `:2889–2906`).
  - BN uses `miopenBatchNormalization{ForwardTraining,ForwardInference,Backward}` (`:3582, :3590, :3683`).
  - Pooling uses `miopenPooling{Forward,Backward}` (`:3725, :3820`; TF fork `:3766, :3861`). Backward first reruns the forward with `do_backward=true` to fill the index workspace (`:3807`). Only TensorFlow's own pooling kernels call it (`tensorflow/core/kernels/pooling_ops_common.cc:427,835`); XLA and JAX never do.
  - Fusion plans are also used.

There are no `MIOPEN_*` env reads or writes in XLA, JAX, or TF library code. `TF_USE_ROCM_NHWC` (`:4218`) and `TF_ROCM_*` are framework vars.

### ONNX Runtime

- The ROCm EP has been removed upstream; only `core/providers/migraphx` remains, so ORT reaches MIOpen only through MIGraphX.
- One stale hit: `onnxruntime/test/python/transformers/sharded_moe/run_script.sh:5` runs `mpirun -x MIOPEN_FIND_MODE=1` (test, legacy).

### MIGraphX (ORT's path to MIOpen)

| Var | Value | Context | Evidence |
|---|---|---|---|
| `MIOPEN_USER_DB_PATH` | `/tmp/miopen/user-db` | docker | `Dockerfile:169`, `tools/docker/{legacy.dockerfile:132, ubuntu_2204.dockerfile:114, ubuntu_2404.dockerfile:127}` |
| `MIOPEN_FIND_DB_PATH` | `/tmp/miopen/find-db` | docker | same files, previous line. **Not a MIOpen var: no-op.** |

API-driven behavior:

- Find 2.0: `miopenFindSolutions`, `miopenRunSolution`, `miopenSetFindOptionTuning`, `PreallocatedTensor`, `PreallocatedWorkspace` (`gpu/include/migraphx/gpu/miopen.hpp`).
- Legacy `GetSolution`, `CompileSolution`, and `ConvolutionForwardImmediate` (`convolution.hpp`).
- Fusion plans (`fuse_ops.cpp`), gated by `MIGRAPHX_DISABLE_MIOPEN_FUSION`. Pooling is opt-in via `MIGRAPHX_ENABLE_MIOPEN_POOLING` (`src/targets/gpu/lowering.cpp:358`) and then calls `miopenPoolingForward` only (`src/targets/gpu/pooling.cpp:67`).

### Internal AMD build/CI (TheRock) and ROCm docs

| Var | Value | Context | Evidence |
|---|---|---|---|
| `MIOPEN_CUSTOM_CACHE_DIR` | `tempfile.mkdtemp()` | CI (PyTorch test runner) | TheRock `external-builds/pytorch/run_pytorch_tests.py:108`, `run_pytorch_tests_full.py:171` |
| `MIOPEN_ENABLE_LOGGING` | `1` | docs (debugging guide) | TheRock `docs/development/test_debugging.md:65` |
| `MIOPEN_ENABLE_LOGGING_CMD` | `1` | docs | `:66` |
| `MIOPEN_LOG_LEVEL` | `6` | docs | `:67` |
| `MIOPEN_FIND_MODE` | `3` | docs (MI300 bwd-weights workaround, ROCm#4080) | ROCm `tools/autotag/templates/known_issues/6.3.0.md:20` |
| `MIOPEN_FIND_ENFORCE` | `3` | docs (same workaround) | `:21` |
| `MIOPEN_FIND_MODE` | `NORMAL` | docs | ROCm `CHANGELOG.md:845` |
| `MIOPEN_NAIVE_DISABLE_IF_ALT` | `0` | docs | ROCm `CHANGELOG.md:839`. **Not declared in current MIOpen.** |

Excluded:

- `MIOPEN_DBSYNC_MAX_THREADS` is MIOpen-internal test-only (`test/gtest/db_sync.cpp:84`).
- `MIOPEN_ENGINE_*` strings (TheRock, rocm-examples) are hipDNN engine IDs, not env vars.
- `MIOPEN_ENABLE_HIPDNN_WRAPPER` is a CMake flag (TheRock `FLAGS.cmake:123`).

### Rollup

| Var | PyTorch | TF/JAX/XLA | ORT/MIGraphX | TheRock / ROCm docs | Priority |
|---|---|---|---|---|---|
| `MIOPEN_FIND_MODE` | CI | CI | test (legacy) | docs | **P0** |
| `MIOPEN_FIND_ENFORCE` | — | CI | — | docs | **P0** |
| `MIOPEN_USER_DB_PATH` | — | — | docker | — | **P1** |
| `MIOPEN_CUSTOM_CACHE_DIR` | — | — | — | CI | **P1** |
| `MIOPEN_LOG_LEVEL` | — | — | — | docs | **P1** |
| `MIOPEN_ENABLE_LOGGING` | — | — | — | docs | **P1** |
| `MIOPEN_ENABLE_LOGGING_CMD` | — | — | — | docs | **P1** |
| `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL` | docs | — (uses API) | — | — | **P1** |
| `MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC` | — (uses API) | — (uses API) | — | — | **P1**: env overrides the API that both frameworks use (§3) |
| `MIOPEN_DEBUG_CONV_WINOGRAD` | — | CI | — | — | P2 |
| `MIOPEN_DEBUG_GCN_ASM_KERNELS` | — | docs (old) | — | — | P2 |

## 3. Env ↔ API twins and precedence

Every production var with an API equivalent is listed. "Wins" describes what happens when both the env var and the API are set.

| Env var | API twin(s) | Wins | Source |
|---|---|---|---|
| `MIOPEN_FIND_ENFORCE` | `miopenSetTuningPolicy`; related: `exhaustiveSearch` arg, `miopenSetFindOptionTuning` (Find 2.0) | **API**, if its policy is not `None`; otherwise env | `src/include/miopen/find_solution.hpp:89-93` |
| `MIOPEN_FIND_MODE` | `miopenSetConvolutionFindMode` | **API**. The env var only seeds the per-descriptor default. `MIOPEN_FIND_MODE_FUSION` is separate and defaults to Fast. | `src/find_controls.cpp:252-268` |
| `MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC` | `MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC` | **Env** (`env::value_or`) | `src/include/miopen/convolution.hpp:128` |
| `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL` | `MIOPEN_CONVOLUTION_ATTRIB_FP16_ALT_IMPL` | **Env** (`env::value_or`) | `convolution.hpp:83` |
| `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP8_ROUNDING_MODE` / `_SEED` | `ATTRIB_FP8_ROUNDING_MODE` | **Env** | `convolution.hpp:108,114` |
| `MIOPEN_TF32_OVERRIDE` / `NVIDIA_TF32_OVERRIDE` | `ATTRIB_MATH_TYPE` | **OR**: either one enables TF32 | `src/convolution.cpp:569-572` |
| `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR`, `MIOPEN_LOG_LEVEL`, `MIOPEN_ENABLE_LOGGING*` | none | env only | — |

What this means for the wrapper (`hipdnn_conv.cpp`):

- **Finding: the wrapper ignores the env-wins overrides today.**
  - `ReadConvolution` (`src/private/hipdnn_conv.cpp:85-90`) reads the attributes via `miopenGetConvolutionAttribute_impl`. That returns the stored raw `value` (`src/convolution.cpp:673-680`) and does not apply the `env::value_or` override, which MIOpen applies only inside `Gfx90aFp16alt::Get()` and `Deterministic::Get()`.
  - Consequence 1: `MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC=1` set over PyTorch's always-set `deterministic=0` is dropped on the forwarded path. The forwarded call does not filter out non-deterministic engines, but native MIOpen would.
  - Consequence 2: `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL=0|1` over a default attribute (`-1`) is not declined. The call is forwarded with numerics that differ from native MIOpen.
  - Fix direction: base the decline/honor decisions on the *effective* value. Either read the descriptor's `attribute.deterministic` / `gfx90aFp16alt` through their `Get()`, or apply the same `env::value_or` in the wrapper.
- **Map find/tuning env vars only when no API value is set.** Find/tuning env vars are fallbacks behind the API, so a hipDNN tuning knob derived from `MIOPEN_FIND_*` must lose to an explicit `miopenSetTuningPolicy` or `miopenSetConvolutionFindMode` call.

## 4. Reachability: does the var matter on the forwarded path?

`kForwardingEntries` (`src/private/routing.cpp:65-83`) covers:

- Conv: `miopenConvolution{Forward,BackwardData,BackwardWeights}` and `miopenConvolutionBiasActivationForward`.
- BatchNorm: every forward-training, inference, and backward variant.
- Pooling: `miopenPooling{Forward,Backward}`, added by #16945 (pending merge).

It does **not** cover Immediate, Find (legacy or 2.0), or fusion plans.

| Framework | Conv path | Forwarded? | BN path | Forwarded? |
|---|---|---|---|---|
| PyTorch (default) | `miopenFind*Algorithm`, then `miopenConvolution{Forward,BackwardData,BackwardWeights}` (`Conv_miopen.cpp:914,1212,1389`) | **Exec yes, Find no** | `miopenBatchNormalization*` | **Yes** |
| PyTorch (`torch.backends.miopen.immediate`, or graph capture on a cache miss, `Conv_miopen.cpp:662`) | `GetSolution` + `*Immediate` | No | same | Yes |
| TF / JAX / XLA | `GetSolution` + `*Immediate` | No | `miopenBatchNormalization*`, plus fusion plans | **Yes** (non-fused) |
| MIGraphX / ORT | Find 2.0, `GetSolution` + `ForwardImmediate`, fusion plans | No | via fusion | No |

| Framework | Pooling path | Forwarded? |
|---|---|---|
| PyTorch | none | — |
| TensorFlow | `miopenPooling{Forward,Backward}` from TF's pooling kernels | **Yes** |
| JAX / XLA | none | — |
| MIGraphX / ORT | `miopenPoolingForward`, only with `MIGRAPHX_ENABLE_MIOPEN_POOLING` | **Yes** (opt-in) |

What this means:

- **For conv, find/tuning and DB vars matter to the forwarding mapping only on PyTorch.** For PyTorch, the Find call still runs in MIOpen and the forwarded execution bypasses the tuning DB (§4.8). The 0001 §4.8 gap is real for PyTorch `benchmark=True` and for the PyTorch CI `FIND_MODE=FAST` jobs.
- **For TF/JAX/MIGraphX, these vars keep their current MIOpen meaning.** They will only need mapping once Immediate or Find 2.0 is forwarded.
- **BN-relevant vars are logging and `FIND_ENFORCE`.** `hipdnn_batchnorm.cpp` `FindEnforcePolicy()` already reads `FIND_ENFORCE`. BN is reached by PyTorch and XLA today.
- **Pooling-relevant vars are logging and `CUSTOM_CACHE_DIR` only.** MIOpen pooling declares no env var of its own and has no find or tuning step: it runs the first applicable solver (`ExecutePrimitive`, `src/pooling.cpp:378`). It has no deterministic or FP16-alt attribute, and `hipdnn_pooling.cpp` (#16945) reads no env var. So next step 3 covers pooling. Step 4 reaches it only through generic long-tail knobs (cache, compiler) that affect every kernel. Steps 1, 2, and 5 do not apply.

## 5. Dead / misleading vars in AMD artifacts

| Var | Where | Problem | Suggested action |
|---|---|---|---|
| `MIOPEN_FIND_DB_PATH` | MIGraphX Dockerfiles (4 files) | Not declared in MIOpen; no effect. The find DB location follows `MIOPEN_USER_DB_PATH` / the system DB. | File against MIGraphX: drop it or replace it with `MIOPEN_USER_DB_PATH` only |
| `MIOPEN_NAIVE_DISABLE_IF_ALT` | ROCm `CHANGELOG.md:839` | Not declared in current MIOpen | Note it in the docs; no mapping |

## 6. Preliminary classification for Phase 3, task 2

Classes: (a) direct hipDNN env equivalent; (b) hipDNN concept under another name; (c) no equivalent, so the wrapper declines or warns.

The hipDNN env surface was checked in `projects/hipdnn` library code: `HIPDNN_LOG_LEVEL`, `HIPDNN_LOG_FILE`, `HIPDNN_CACHE_DIR`, `HIPDNN_DISABLE_CACHE`, `HIPDNN_DISABLE_ENGINES`, `HIPDNN_HEUR_POLICY_ORDER`, `HIPDNN_HEUR_RANKING_METRIC`.

| MIOpen var | Class | Candidate mapping |
|---|---|---|
| `MIOPEN_LOG_LEVEL`, `MIOPEN_ENABLE_LOGGING` | (a) | `HIPDNN_LOG_LEVEL`. The level scales differ and need a table. |
| `MIOPEN_ENABLE_LOGGING_CMD` | (c) | No hipDNN driver-command equivalent. Keep it MIOpen-side; consider `HIPDNN_LOG_GRAPH_DIR` as the closest analogue. |
| `MIOPEN_CUSTOM_CACHE_DIR` | (a) | `HIPDNN_CACHE_DIR` (kernel/compile cache root) |
| `MIOPEN_USER_DB_PATH` | (b)/(c) | No perf-DB in hipDNN. The closest analogue is the autotune/heuristic cache under `HIPDNN_CACHE_DIR`. Phase 3, task 2 should decide. |
| `MIOPEN_FIND_MODE`, `MIOPEN_FIND_ENFORCE` | (b) | Tuning policy, i.e. hipDNN heuristic mode / autotune (`HIPDNN_HEUR_POLICY_ORDER`, or the frontend heuristic and autotune API). API-over-env precedence must be preserved (§3). |
| `MIOPEN_DEBUG_CONVOLUTION_DETERMINISTIC` | (b) | Engine numeric-note filter (non-deterministic notes excluded). Must use the effective value (§3). |
| `MIOPEN_DEBUG_CONVOLUTION_ATTRIB_FP16_ALT_IMPL` | (c) | The wrapper declines on a non-default effective value (current behavior). |
| `MIOPEN_TF32_OVERRIDE` | (b) | Math type / compute type on the hipDNN op. Currently ignored by the wrapper (`MATH_TYPE`). |
| `MIOPEN_DEBUG_CONV_WINOGRAD`, `MIOPEN_DEBUG_GCN_ASM_KERNELS`, other per-solver `MIOPEN_DEBUG_*` | (c) | Possibly `HIPDNN_DISABLE_ENGINES` for coarse families. Otherwise the wrapper declines when any is set, so semantics stay MIOpen's. |

## 7. Deprioritized long tail

Not set by any surveyed framework, CI, container, or official doc:

- the remaining ~220 `MIOPEN_DEBUG_*` per-solver, per-kernel, and tuning toggles
- DB internals: `MIOPEN_DISABLE_USERDB`, `MIOPEN_DISABLE_CACHE`, `MIOPEN_SYSTEM_DB_PATH`, `MIOPEN_DEBUG_DISABLE_FIND_DB`
- compiler/codegen knobs: `MIOPEN_DEBUG_COMGR_*`, `MIOPEN_DEBUG_HIP_*`, `MIOPEN_DEBUG_OPENCL_*`
- logging extras: `MIOPEN_LOG_FILE`, `MIOPEN_ENABLE_LOGGING_MPMT`, `MIOPEN_ENABLE_LOGGING_ELAPSED_TIME`, `MIOPEN_ENABLE_SQLITE_*`
- `MIOPEN_FIND_MODE_FUSION` (fusion is not forwarded)
- MIOpen test-only vars

These keep their MIOpen semantics. Under the class (c) default, the wrapper declines whenever any of them changes solver selection.

## 8. Snapshot

| Repo | SHA | Date |
|---|---|---|
| `pytorch/pytorch` | `feb7981` | 2026-12-17 |
| `ROCm/pytorch` | `db10de2` | 2026-12-05 |
| `openxla/xla` | `ffbf7f5` | 2026-12-17 |
| `jax-ml/jax` | `8200b1a` | 2026-12-17 |
| `tensorflow/tensorflow` | `5ebecb96` | 2026-12-17 |
| `ROCm/tensorflow-upstream` | HEAD (`third_party/xla` vendored) | 2026-12-16 |
| `microsoft/onnxruntime` | `7515916` | 2026-12-17 |
| `ROCm/AMDMIGraphX` | `7ad8d66` | 2026-12-17 |
| `ROCm/TheRock` | `fab186e` | 2026-12-17 |
| `ROCm/ROCm` | `63fd839` | 2026-09-01 |

Limits:

- Public repos only. User job scripts, cluster images, and internal customer configs are not visible.
- Shallow clones, so CI env values reflect the current tip only.
