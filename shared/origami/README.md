# Origami: Analytical Solution Selection for GEMM Kernels

Origami predicts GEMM kernel performance and ranks candidate configurations.
The native library builds independently of Python. Its Python bindings live in
[bindings/python/rocm-origami](../../bindings/python/rocm-origami).

Native headers, implementation, and tests remain in `include/`, `src/`, and
`tests/` under this directory.

## Build and test

Use an installed ROCm development environment through `CMAKE_PREFIX_PATH`:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DORIGAMI_BUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
cmake --install build --prefix /path/to/install
```

`ORIGAMI_BUILD_SHARED_LIBS` defaults to `ON`. Explicit static consumers remain
supported. `ORIGAMI_BUILD_TESTING` defaults to `OFF`, and
`ORIGAMI_ENABLE_FETCH` controls dependency fetching. The native build installs
no Python package. Only the optional `origami-score` adapter below needs Python.

### Optional edit scorer

`edit_delta` predicts how the latency of one TensileLite GEMM grid kernel
changes when a parameter of that kernel is edited. `score` compares two
launches of a kernel that differ in `GlobalSplitU` or `WorkGroupMapping`.
`score_kernels` compares a kernel with the same solution after a structural
edit, such as another macro tile. The backends are the analytical estimator
(`origami-analytical`) and the Formocast simulator (`formocast`).

The scorer does not rank or select kernels, and it does not check that an edit
is legal. The analytical backend refuses `GlobalSplitU` edits, and it scores
`WorkGroupMapping` edits only on gfx1250. Structural scoring requires the same
launch and two distinct Origami configs. If the configs differ only in fields
the model leaves unused, the comparison gives a change of zero.

Both parts are off by default. `-DORIGAMI_ENABLE_EDIT_DELTA=ON` adds the C++
API to the library. `origami/edit_delta.hpp` documents it.
`-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON` also builds `origami-score` in the build
tree. It needs Python 3.9 or newer with nanobind and PyYAML, and the
TensileLite sources of this repository for their data type table.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DORIGAMI_BUILD_EDIT_DELTA_CLI=ON
cmake --build build
build/origami-score --repo-root ../.. < edits.json > scores.json
```

`origami-score` reads a document of edits to the kernels of a TensileLite
logic file and writes one score per edit and backend. `origami-score --help`
outlines both documents, and `tests/test_edit_delta_cli.py` builds complete
ones. The command is written for Linux. It builds a config from the tile and
launch fields of a stored solution and does not carry the tensor DMA, temporal
hint and adaptive GEMM fields that the gfx1250 estimator reads.

## API example

NN mode, `rank_options_t`, and the model loader are C++ only for now; the Python `rank_configs` takes only the analytical `model` argument.

### C++ API

```cpp
#include "origami/origami.hpp"
#include "origami/types.hpp"
#include <vector>
#include <iostream>

int main() {
    // Get hardware information for device 0
    auto hardware = origami::hardware_t::get_hardware_for_device(0);
    
    // Create a problem description
    origami::problem_t problem;
    problem.size.m = 2048;  // M dimension
    problem.size.n = 2048;  // N dimension
    problem.size.k = 2048;  // K dimension
    problem.batch = 1;
    problem.a_transpose = origami::transpose_t::T;
    problem.b_transpose = origami::transpose_t::N;
    problem.a_dtype = origami::data_type_t::Half;
    problem.b_dtype = origami::data_type_t::Half;
    problem.c_dtype = origami::data_type_t::Half;
    problem.d_dtype = origami::data_type_t::Half;
    problem.mi_dtype = origami::data_type_t::Half;
    problem.a_mx_block_size = 0;
    problem.b_mx_block_size = 0;
    
    // Create candidate configurations
    std::vector<origami::config_t> configs;
    origami::config_t config;
    config.mt.m = 256;  // Macro tile M
    config.mt.n = 256;  // Macro tile N
    config.mt.k = 64;   // Macro tile K
    config.mi.m = 16;   // Matrix instruction M
    config.mi.n = 16;   // Matrix instruction N
    config.mi.k = 32;   // Matrix instruction K
    config.occupancy = 4;
    configs.push_back(config);
    
    // Select best configuration
    auto best_result = origami::select_config(problem, hardware, configs);
    std::cout << "Best latency: " << best_result.latency << std::endl;
    std::cout << "Best config: MT=(" 
              << best_result.config.mt.m << ", " 
              << best_result.config.mt.n << ", " 
              << best_result.config.mt.k << ")" << std::endl;
    
    // Alternative: Simple selection using just M, N, K
    auto best_result_simple = origami::select_config_mnk(2048, 2048, 2048, hardware, configs);
    
    // Rank all configurations by performance
    auto ranked_configs = origami::rank_configs(problem, hardware, configs);
    std::cout << "Top 5 configs:" << std::endl;
    for (size_t i = 0; i < std::min(ranked_configs.size(), size_t(5)); ++i) {
        const auto& result = ranked_configs[i];
        std::cout << "  Rank " << (i+1) << ": latency=" << result.latency 
                  << ", MT=(" << result.config.mt.m << ", " 
                  << result.config.mt.n << ", " << result.config.mt.k << ")" << std::endl;
    }
    
    // Compute performance in GFLOPS
    double gflops = origami::compute_perf_gflops(hardware, problem, best_result.latency);
    std::cout << "Performance: " << gflops << " GFLOPS" << std::endl;
    
    return 0;
}
```

## Supported GPUs

| LLVM Target | GPUs | Functional | Optimized |
|-------------|------|------------|-----------|
| gfx942 | MI325X, MI300X, MI300A | ✔️ | ✔️ |
| gfx950 | MI355X, MI350X | ✔️ | ✔️ |
| gfx1100 | Radeon RX 7900 XTX/XT/GRE, Radeon PRO W7900 (Dual Slot), Radeon PRO W7800 (48GB) | ✔️ | |
| gfx1150 | Radeon 890M/880M iGPU | ✔️ | |
| gfx1151 | Radeon 8060S/8050S/8040S iGPU | ✔️ | |
| gfx1152 | Radeon 860M/840M iGPU | ✔️ | |
| gfx1153 | TBA | ✔️ | |
| gfx1200 | Radeon RX 9060 (XT) | ✔️ | |
| gfx1201 | Radeon RX 9070 (XT/GRE), Radeon AI PRO R9700 (D/S) | ✔️ | |
| gfx1250 | TBA | ✔️ | |

For more information on GPU hardware specifications, check out [ROCm documentation](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html).

## Neural Network (NN) Backend

Origami can rank GEMM kernel candidates with an optional **neural-network backend** in addition to the default analytical roofline model. NN inference is wired through `origami::rank_configs` via `rank_options_t`: callers choose **analytical**, **NN-only**, or **NN with analytical fallback**.

When `ORIGAMI_ENABLE_NN=OFF`, all NN code is compiled out and `rank_configs` always uses the analytical path (`inference_mode_t::nn` throws at runtime).

### Supported Backends

| Backend | `nn_backend_t` | Status | Weights format |
|---------|----------------|--------|----------------|
| **tilewright** | `tilewright` | Implemented (TWREC loader + in-tree inference) | TWREC YAML manifest (`.tilewright.yaml`) + int4 sidecar (`.tilewright.wts.yaml`) |
| **olc** (Origami Learned Correction) | `olc` | Re-rank only (`analytical_rerank`), `ORIGAMI_ENABLE_OLC` | ORIOLC binary (`.orr`) |

**tilewright** is a split-tree, per-cell two-tower MLP recommender. Models are keyed by Tensile logic-library stem (dtype + transpose) and discovered from `origami_nn_index` colocated with the kernel library.

**gfx950 weights** (downloaded into `data/nn/tilewright/gfx950/`; they are not stored in git, see [Model Weights](#model-weights)):

| Dtype family | Tensile type | Transpose layouts |
|------------|--------------|-------------------|
| bf16 BBS (`bf16_r`) | `BB_BB` | TN, NN, TT, NT (all four) |
| fp8 F8BS (`f8_r` inputs, `bf16_r` output) | `F8F8_BF8` | TN only (`--transA T --transB N`, Tensile `Alik_Bljk`) |
| fp32 with xf32 compute (`f32_r`, `--compute_type xf32_r`) | `SS_SS` (`S_MX_B`) | TN, NN, TT, NT (all four) |

If no model exists for a given logic stem, `load_models_for_logic` returns `invalid_handle` (`-1`) and `rank_configs` falls back to analytical when `ORIGAMI_INFERENCE_MODE=nn_fallback`. The miss is cached for the life of the process, so place the weights before the first lookup.

A model is also declined at rank time when its architecture does not match the hardware being ranked for (for example a gfx950 model on gfx942). `nn_fallback` then uses the analytical path, and `nn` throws.

### Building with NN On or Off

**Default (analytical-only)** — `ORIGAMI_ENABLE_NN` is `OFF` unless explicitly enabled:

```bash
cd shared/origami

cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DORIGAMI_BUILD_TESTING=ON

cmake --build build/ --parallel
```

**NN enabled** — opt in to the TWREC loader, tilewright inference, and filter stack:

```bash
cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DORIGAMI_ENABLE_NN=ON \
  -DORIGAMI_BUILD_TESTING=ON

cmake --build build/ --parallel
```

Download tilewright weights into `shared/origami/data/nn/tilewright/gfx950/`. The download locations are currently only accessible from an AMD-internal S3 bucket. A hipBLASLt build with `ORIGAMI_ENABLE_NN=ON` copies that directory next to each Tensile library, and `PredictionLibrary` loads the copy from the logic-file directory. Callers that do not pass a directory, such as an application calling `load_models_for_logic` directly, can set `ORIGAMI_NN_WEIGHTS_DIR` to the download directory instead (see [Weights directory](#weights-directory)).

**hipBLASLt** uses the same `ORIGAMI_ENABLE_NN` option (default **OFF**). Enable NN when configuring hipBLASLt:

```bash
cmake -S projects/hipblaslt -B build/ -DORIGAMI_ENABLE_NN=ON
```

After a hipBLASLt build, YAML weights are copied next to each arch's Tensile library under `Tensile/library/<arch>/`.

Check whether NN was built:

```bash
grep ORIGAMI_ENABLE_NN build/origami-config.cmake
# or inspect compile definitions on the origami target
```

**Using an installed NN build.** What a consumer needs depends on how `liborigami` got yaml-cpp. A shared `liborigami` built with the fetched yaml-cpp has it built in, because the fetched copy is static, so `find_package(origami)` needs nothing extra. A shared `liborigami` built against an installed yaml-cpp, which is a shared library (a distro package, for example), records it as a run-time dependency (`NEEDED libyaml-cpp.so.0.8`). Its `RUNPATH` is relative to the Origami install and does not reach the yaml-cpp prefix, and `find_package(origami)` does not look for yaml-cpp. A yaml-cpp in a default loader directory such as `/usr/lib` is found. One in another prefix is not, and a program that uses Origami fails at start-up with `libyaml-cpp.so.0.8: cannot open shared object file`. Put that prefix on `LD_LIBRARY_PATH` or the consumer's `RUNPATH`, or configure Origami with `-DCMAKE_DISABLE_FIND_PACKAGE_yaml-cpp=ON` and `ORIGAMI_ENABLE_FETCH=ON` so it embeds its own static copy. A static `liborigami` does not carry yaml-cpp in any case: its consumers link `yaml-cpp::yaml-cpp`, so `find_package(origami)` runs `find_package(yaml-cpp 0.8)` and fails if no yaml-cpp 0.8 or newer is installed. That holds even when Origami fetched yaml-cpp, because a fetched copy is not installed. This applies with or without `ORIGAMI_INSTALL_COMPONENT`.

### Model Weights

Weights live under:

```
shared/origami/data/nn/tilewright/<arch>/
  origami_nn_index          # maps logic_stem → backend → manifest
  *.tilewright.yaml         # TWREC manifest (routing + cell metadata)
  *.tilewright.wts.yaml     # int4_b64 weight sidecar
```

Index format (tab-separated; lines starting with `#` are comments, and the backend is `tilewright`):

```
<logic_stem>  tilewright  <manifest.yaml>
```

Load programmatically:

```cpp
#include "origami/nn/nn.hpp"

auto models = origami::nn::load_models_for_logic(logic_stem, library_dir);
// models.tilewright >= 0 on success; -1 if stem not in index
```

To load a single manifest directly (for example in a test), pass its path to `origami::nn::load_model`.

A manifest is rejected, with a message on stderr, when its `feature_names_hash` does not match the hash compiled into this build. Regenerate or re-download the weights if you see `TWREC manifest rejected: feature_names_hash ...` after updating Origami. A rejected manifest is remembered, so a manifest shared by several stems is parsed only once.

`origami::nn::unload_model(handle)` is safe to call while another thread is still ranking with that model: the model stays alive until the ranking call returns. Unloading drops the cached lookup for that handle, so the next lookup loads the model again. Cached misses are not cleared.

`origami::nn::nn_inference_requested(mode)` returns whether `rank_configs` would use ML for a call that requests `mode`. Only `inference_mode_t::from_env`, the default, reads `ORIGAMI_INFERENCE_MODE`; an explicit mode is taken as given. Callers such as hipBLASLt use it to defer loading weights until a call can use them.


### Runtime Configuration

NN routing is controlled by `rank_options_t` fields and environment variables. Explicit `rank_options_t` values take precedence over environment defaults. `rank_options_t::inference` defaults to `inference_mode_t::from_env`, which means the caller did not choose a mode. Only that value reads `ORIGAMI_INFERENCE_MODE`. An explicit `analytical`, `nn` or `nn_fallback` is never overridden.

#### Inference mode

| `ORIGAMI_INFERENCE_MODE` | Behavior |
|--------------------------|----------|
| *(unset)*, `analytical`, empty or unrecognized | Analytical roofline model (default) |
| `nn` | ML ranking only; throws if no model resolves or inference fails |
| `nn_fallback` | ML when a model is available; otherwise analytical |

#### Result fields

Each `prediction_result_t` returned by `rank_configs` carries the ranking in one of two fields, and results are always ordered best first:

| Ranked by | `latency` | `score` |
|-----------|-----------|---------|
| Analytical model | Estimated time, lower is better | NaN |
| NN model | NaN | Model score, higher is better; unitless and may be negative |

An entry the NN model did not score has both fields NaN and is listed after the scored ones, in input order. Do not pass a score to `compute_perf_gflops`. `ORIGAMI_INFERENCE_MODE` affects only a call that did not choose a mode, that is, one that passes a default-constructed `rank_options_t` or `inference_mode_t::from_env`. Such a call gets NaN `latency` when the variable is `nn` or `nn_fallback` and a model resolves, so check `score` as well. A call that passes `inference_mode_t::analytical`, and the `model_t` overload of `rank_configs` together with `select_config`, `select_topk_configs` and `compute_perf_gflops`, always use the analytical model and always return a latency, whatever the variable says.

#### Backend selection

| `ORIGAMI_NN_BACKEND` | Behavior |
|----------------------|----------|
| *(unset)* or `auto` | Prefer tilewright handle from `library_models`, then session default |
| `tilewright` | Force tilewright backend |

#### Weights directory

| Source | Behavior |
|--------|----------|
| `hint_dir` passed to `load_models_for_logic` / `load_model_by_index` | Used first. hipBLASLt passes the directory of the logic file |
| `ORIGAMI_NN_WEIGHTS_DIR` | Used when no hint directory is given |

Only one directory is searched. When a hint directory is given, `ORIGAMI_NN_WEIGHTS_DIR` is not consulted, even if the hint directory has no entry for the stem; hipBLASLt always passes one, so it ignores the variable. The directory must contain `origami_nn_index` and the manifests it lists. Both sources name a directory, so the old `ORIGAMI_NN_WEIGHTS` override, which replaced the path of every manifest, is no longer read.

#### Diagnostics

| Variable | Description |
|----------|-------------|
| `ORIGAMI_NN_DIAG` | Print NN diagnostics on stderr. Any value other than empty or `0` turns it on, in Origami and in hipBLASLt alike, and it is read once per process. Lines: model-load info when a TWREC manifest is loaded (`arch`, feature dims, cell/split counts); a model declined because its architecture does not match the hardware; in hipBLASLt, one `PredictionLibrary stem=... dir=... tilewright_handle=...` line per logic library when its model is loaded; and a `[TW_PICK]` line with the top-1 tilewright pick for each `rank_configs` call the model scored. To force a TWREC cell, use `rank_options.nn.force_cell`. |

### hipBLASLt Integration

hipBLASLt passes a default-constructed `rank_options_t`, so its mode comes from `ORIGAMI_INFERENCE_MODE` and is analytical when the variable is unset. It reaches the tilewright path only when the variable is `nn` or `nn_fallback`. `PredictionLibrary` does not parse any weights while a logic file loads. It records the logic stem and directory, and loads the model on the first ranking call whose resolved inference mode is `nn` or `nn_fallback`. A missing manifest is cached as a failed lookup for the life of the process, so place the weights before the first lookup. `PredictionLibrary` skips results that have neither a latency nor a score, and if no scored result gives a supported solution it falls back to the unscored ones in input order, as the analytical path does when it rejects every candidate.

Example: run hipblaslt-bench with tilewright NN fallback on gfx950 bf16 TN layout:

```bash
export TENSILE_PREDICTION_LIB=1
export ORIGAMI_INFERENCE_MODE=nn_fallback
export ORIGAMI_NN_BACKEND=tilewright
export HIPBLASLT_TENSILE_LIBPATH=/path/to/build/Tensile/library/gfx950

hipblaslt-bench -m 3405 -n 4000 -k 5000 -r bf16_r \
  --transA T --transB N --bias_vector
```

Use `ORIGAMI_INFERENCE_MODE=nn` to require ML ranking (no silent analytical fallback). Set `ORIGAMI_NN_DIAG=1` to verify model load for the active logic stem.

| Variable | Description |
|----------|-------------|
| `TENSILE_PREDICTION_LIB=1` | Use `PredictionMatching` rows in `ExactLogicLibrary`, so tuned Equality and Range rows do not pre-empt ranking |

Developer tooling, off unless the variable names a file (read once, at the first re-rank):

| Variable | Description |
|----------|-------------|
| `ORIGAMI_OLC_DUMP_FEATURES=<file>` | Training-data capture: every re-rank appends one `F` row per candidate (problem, Origami latency, all feature columns) after a single `H` header row, followed by one `C` row per candidate with what the caller calls it (hipBLASLt: the kernel's library index and name) |

The NN path is reached through the `PredictionMatching` rows, so a shape that matches an Equality or Range row is not ranked by NN unless this variable is set. Shapes that match no such row reach NN without it. `TENSILE_PREDICTION_LIB=1` makes hipBLASLt skip every `EqualityMatching` and `RangeMatching` logic row. Hand-written kernels that only appear in those rows, such as the gfx950 skinny `n == 1` TN kernel, are then never candidates. Set it only for the process under test. Exporting it globally makes tests that expect those kernels, such as `HandwrittenAlgoReuse_smoke`, fail.

### NN Tests

Build with `ORIGAMI_ENABLE_NN=ON` and testing enabled, then run NN-specific Catch2 tags:

```bash
cd shared/origami

cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DORIGAMI_ENABLE_NN=ON \
  -DORIGAMI_BUILD_TESTING=ON

cmake --build build/ --parallel
./build/tests/origami-tests "[nn]"
```

When `ORIGAMI_ENABLE_NN=OFF` (the default), `[nn]` filter tests are compiled out.

Most `[nn][tilewright]` tests use a small model that is checked in under `tests/fixtures/tilewright/`, so they run on any checkout. It has three cells and two routing splits, a smart-K whitelist on one cell, and weights chosen so that a config's score is `log2(mt[axis]) / max(|temperature|, 0.1) + offset`. The tests check the loader, routing, the smart-K tiers, `force_cell`, sort order and the architecture check against that formula. `tests/fixtures/gen_tiny_twrec.py` writes the fixture. Run it only to change the model, and commit the regenerated files.

The remaining `[nn][tilewright]` tests load the real gfx950 weights. The tests read them from `shared/origami/data/nn/tilewright/gfx950/` (set at configure time) and call `SKIP()` when they are missing, so a checkout without weights reports those tests as skipped rather than failed. `SKIP()` needs Catch2 3.3 or newer. Tests that do not load weights, such as the `rank_options_t` defaults and the `nn_inference_requested` check, always run.

#### Golden-vector tests

Two tests compare Origami with the training code in `gemmaiperf/ml_recommender`, using the golden values in `tests/include/golden_tw_bf16_tn.hpp` for a gfx950 bf16 TN problem:

- `NN golden: bf16 TN features match lib/features.py` checks the query, item and interaction features. It does not need weights, so it always runs.
- `NN golden: bf16 TN model scores match lib/model.py` checks the scores and the rank order of the real model. It needs the weights and is skipped without them.

The header is generated by `tests/fixtures/gen_golden_tw_bf16_tn.py`, which needs numpy, PyYAML and torch. Do not edit the header by hand. Its `kManifest` and `sidecar sha256` lines record which weights it was generated from. The sha256 is informational; the tests do not check it.

#### When the model changes

Some test failures are expected after a model or feature change, and the fix is usually to regenerate a file, not to change the code.

| Change | Tests that fail | What to do |
|---|---|---|
| Retrained weights, feature catalog unchanged | `NN golden: bf16 TN model scores match lib/model.py` fails with a score or rank mismatch. `NN: rank_configs inference=nn ranks with loaded tilewright model` fails if the new smart-K whitelist no longer scores its two configs | Regenerate `golden_tw_bf16_tn.hpp` with `gen_golden_tw_bf16_tn.py`. If the second test fails, pick configs from the new whitelist in that test |
| Feature catalog changed in `lib/features.py` (new, removed or reordered features, or a changed formula) | `NN golden: bf16 TN features match lib/features.py`. Every real-weight test fails at load, because the manifest's `feature_names_hash` or dimensions no longer match the build. All fixture-based tests fail too, because the fixture carries the old hash and dimensions | Update `features/gemm_tilewright.cpp` and `.hpp` (dimensions, `feature_names_hash`). Retrain and re-export the weights. Regenerate the fixture with `gen_tiny_twrec.py` and the golden header with `gen_golden_tw_bf16_tn.py` |
| Hardware constants in `make_hardware(950)` (`tests/include/common.hpp`) | Both golden tests | Regenerate the golden header. The generator pins the same constants |
| Routing: splits or cell labels | `NN golden: bf16 TN model scores match lib/model.py`, when the routed cell or the chosen tiles change. Fixture routing tests are not affected | Regenerate the golden header |
| Manifest format: weight dtype, tier sizes (`embed_dim`, `hidden_dim`, `inter_hidden`), or the sidecar layout | Real-weight loads are rejected. The fixture stops loading too if the loader's expected layout changes | Update the loader and the fixture generator together, and regenerate the fixture |

Without weights, the score test and the real-weight tests are skipped, so a retrained model is only checked where the weights are present. Run the `[nn][tilewright]` tests on a machine that has them before you publish new weights.

### Origami Learned Correction (OLC)

`ORIGAMI_ENABLE_OLC` (`ON` by default; no yaml-cpp) builds the `olc` re-rank backend
(`nn_backend_t::olc`, `backend_id_t::olc_v1`, `inference_mode_t::analytical_rerank`) and the
`origami::nn` registry and dispatch it uses, with or without `ORIGAMI_ENABLE_NN`. Models are ORIOLC
binaries (`.orr`).

**olc** (OLC) is a gradient-boosted tree ensemble that predicts each candidate's `log(measured / origami_latency)`. With `inference_mode_t::analytical_rerank`, `rank_configs` ranks analytically and hands the results to the caller's `rerank_source_t::prepare` (its own adjustment of the order, if any); the backend then takes the first `top_n` results the caller accepts (the model's own count, 10 by default), orders them by `origami_latency * exp(yhat)` (the prepared order on ties) and moves them to the front; every other result keeps its prepared order. It never adds a candidate and never ranks by the correction alone. Its 163 features (`features/gemm_olc`, schema c6-5.1: schema c6-5's 159 plus the problem's K modulo 2 and 4 and the kernel's multicast cluster dimensions) are a name mapping of Origami's own intermediates (`compute_gemm_intermediates` in `origami/gemm_intermediates.hpp`, also in the Python bindings), including the Stream-K launch the candidate's context models (`gemm_intermediates_t::launch_terms`), plus the coalesced-load counts the caller supplies per candidate (`nn/olc/types.hpp`: `rerank_source_t`, `kernel_fields_t`). One model serves a dtype class on one arch, shared by the class's logic stems: bf16 (A/B BFloat16), tf32 (A/B/C/D f32 with xf32 math) or fp8 (F8BS: A/B Float8 into Float8 math, C/D BFloat16, no MX blocks).

An OLC model is checked when it loads (`nn/olc/load_validate.hpp`) and refused unless it matches: arch, dtype class and feature-schema hash, and the kernel library by manifest diff (`nn/olc/library_stamp.hpp`): kernels may be removed, and added when their gated structural values (DTL, MFMA, LDS mode, one LDS buffer, MT_K) were seen in training. Every call it declines (problem of another dtype class or outside the training M/N/K/batch ranges, fewer than two candidates, a feature it cannot compute) leaves the prepared order unchanged and reports why to the caller (`rerank_source_t::outcome`). A CU budget (`problem_t::num_cus`) is not a range: the features see it. A model's RNGE section holds exactly M, N, K and batch, each once; a file with any other range (for example `num_cus`) is refused at load.

OLC models live under `shared/origami/data/nn/olc/<arch>/` (`origami_nn_index` tracked, the `origami_olc_<arch>_<dtype>.orr` models, all tracked) with index lines

```
<logic_stem>  olc  origami_olc_<arch>_<dtype>.orr
```

An OLC model is loaded for the library it serves, since its checks need that library's manifest:

```cpp
#include "origami/nn/nn.hpp"

const std::string path =
    origami::nn::index_weights_path(logic_stem, origami::nn::backend_id_t::olc_v1, library_dir);
origami::nn::olc::deployment_t target{"gfx950", "bf16", &library_manifest};
origami::nn::olc::status_t status;
std::string detail;
auto handle = origami::nn::load_olc_model(path, target, &status, &detail);
// handle >= 0 on success; -1 with status / detail saying why the model was refused
```

#### Shipped OLC models

`data/nn/olc/gfx950/` ships one model per dtype class (`origami_olc_gfx950_{bf16,tf32,fp8}.orr`, 2.3–2.7 MB each). hipBLASLt colocates them next to the gfx950 kernel library and installs them with it; they are used only with `HIPBLASLT_ORIGAMI_OLC=1` (off by default). They were trained on hipBLASLt's default uniform summation order (on), on the general training set plus a workload-like round (3,742 shapes: test-workload shapes with one dimension scaled by 0.7 or 1.4, the other two kept).

Measured on MI350X (gfx950) on the test set (plain shapes), OLC off vs on with the same build, library and card at 256 CUs; speedup is time off / time on, the per-shape geometric mean with a 95% bootstrap interval; slower beyond noise counts shapes more than max(5%, 0.5 µs) slower:

| dtype | shapes | speedup | slower beyond noise | worst shape | strict holdout (shapes): speedup |
|-------|-------:|---------|--------------------:|------------:|---------------------------------|
| BF16 | 715 | 1.0314 [1.0255, 1.0376] | 3.2% | 0.84× | (143) 1.0152 [1.0032, 1.0315] |
| TF32 | 573 | 1.0382 [1.0314, 1.0452] | 3.0% | 0.81× | (137) 1.0253 [1.0133, 1.0381] |
| FP8 | 713 | 1.0573 [1.0491, 1.0659] | 2.1% | 0.79× | (143) 1.0761 [1.0590, 1.0947] |

No training shape matches a test shape in M, N, K and batch, or comes within 5% of it in all of M, N and K. The workload-like round was derived from about 80% of the test shapes, so on those the table measures this workload rather than unseen shapes. The other ~20%, the strict holdout (whole clusters of test shapes; no training shape within distance 1 in log2(M, N, K, batch)), measures generalization: there the models are as fast as the previous ones (trained without the workload-like round), 1.0018 [0.9953, 1.0085] (BF16), 1.0043 [0.9977, 1.0121] (TF32) and 0.9973 [0.9903, 1.0037] (FP8), against 1.0108, 1.0112 and 1.0081 on the whole test set. The models were trained at 256 CUs; a CU budget (`--sm_count_target`) reaches them through their features.

OLC adds about +117 µs (BF16), +115 µs (TF32) and +145 µs (FP8) to a warm `hipblasLtMatmulAlgoGetHeuristic` call (hipblaslt-bench "Solution selection time", uniform summation order on, the default), and +0.12–0.27 s once, to a process's first call, which loads the model and checks it against the kernel library. That is a few µs more than the previous models in the same session (+6, +8 and +14 µs warm): the trees have 6–10% more leaves. Host-only on one core, the previous models' warm extra was +96 / +86 / +111 µs with uniform summation order on and +63 / +55 / +58 µs with it off.

Most of the difference comes from develop's uniform-summation-order predicate, which OLC evaluates on about 10 candidates per call (stock stops at the first valid one). Its ResolvedStaggerU clause (`uniformSummationOrderLaunchObstacle` in `ContractionSolution.cpp`) recomputes AutoWGM and AutoStaggerU, two Origami predictions, for every candidate, although under uniform summation order `calculateAutoStaggerU()` leaves only mapping 1 or StaggerU 0, so the clause cannot refuse. Fixing that clause in develop will remove most of the extra.

A model reads Origami's values through its features, so a change to the Origami sources matters to it only if it changes those. Nothing is checked against the sources at load: the Origami commit and source hash a model carries (`origami_commit`, `origami_source_hash`) are provenance, reported when the model loads. These checks keep a model, its inputs and its kernel library together:

* `origami-tests "[shipped]"` (`OLC: shipped models load in this build`): every shipped model must be readable and match this build's arch, dtype and feature schema, and the model features on the feature-parity samples (`tests/data/olc/parity_reference_v5*.csv`) must equal, bit for bit, the ones the models were validated with (`tests/data/olc/feature_digests.txt`). A source change that leaves the features alone passes with nothing to do; one that changes them fails, names the changed columns, and the models must be retrained. The bit-for-bit comparison fails on Linux x86-64, where the digests were recorded, and warns elsewhere (another platform's libm may differ in the last bit).
* The hipBLASLt build, target `origami-olc-library-check-<arch>` (`origami-olc-library-check <library arch directory> <arch>`, on the host, no device): right after the kernel library of an arch with models is built, every model is checked against it. A library change the model was not trained for is reported as a warning, because OLC is off unless `HIPBLASLT_ORIGAMI_OLC=1` and hipBLASLt keeps Origami's order for a model it refuses; configure with `-DHIPBLASLT_OLC_LIBRARY_CHECK_STRICT=ON` (the tool's `--strict`) to fail the build instead, which is the setting to use once OLC is on by default. The library is read in the format the build wrote (`.dat`, `.dat.zlib`, or `.yaml` with `HIPBLASLT_ENABLE_YAML`); a filtered or custom library (`TENSILELITE_LOGIC_FILTER`, `HIPBLASLT_LIBLOGIC_PATH`) is not checked. Two things decide (`origami::nn::olc::check_library`):
  * the manifest diff hipBLASLt runs at load: an added kernel with a gated structural value the model never saw is `RETRAIN-REQUIRED`;
  * the coverage of what the model would be given. Over a fixed grid of 64 problem sizes inside the model's training ranges, on every PredictionMatching row whose logic file resolves to the model (its `origami_nn_index` entry, the base model of a variant, or a variant fine-tune), Origami ranks the row's kernels on a nominal device of the arch; the model's candidates are the first `top_n` of distinct names. Training kernels must be at least 95% of those candidates, and at least 95% of Origami's first picks. A training kernel is one whose name and gated structural values are in the model's manifest: ungated values that moved are reported (`present with other ungated values`) and do not count against a library, and neither do removed kernels or kernels that never reach the candidates.
* `tensilelite-tests` `OrigamiOLCLibrary.ShippedModelsAcceptBuiltLibrary`: every shipped model is loaded against the kernel library the build made, and the library directory's copies must be the shipped files. A model the library refuses is a warning, and a failure with `HIPBLASLT_OLC_LIBRARY_CHECK_STRICT`. It reads `<HIPBLASLT_TENSILE_LIBPATH>/library` (or the installed `lib/hipblaslt/library`, or `HIPBLASLT_ORIGAMI_OLC_TEST_LIBRARY`) and skips where no library of a model's arch is at hand.

The feature extractor itself (`src/nn/features/gemm_olc.cpp`) is also covered on every run by `OLC: features match the training feature builder`, which compares the 159 columns of schema c6-5 with the training pipeline's values on the parity samples (integer-valued columns exactly, the others to a relative 1e-6).

When the features changed, or the kernel library check asks for a retrain, the models must be retrained. Training and export live outside this repository (OrigamiML and its ORIOLC exporter); contact the OLC owners (@ROCm/origami-reviewers; models: @aliry95amd). A retrained model replaces the file here, and the digests are recorded at the same time:

```bash
ORIGAMI_OLC_RECORD_FEATURE_DIGESTS=$PWD/shared/origami/tests/data/olc/feature_digests.txt \
    ./build/tests/origami-tests "[shipped]"
```

| Variable | Description |
|----------|-------------|
| `ORIGAMI_NN_DIAG` | Also print a line when an OLC model loads (`arch`, dtype, schema, columns, trees) |
| `HIPBLASLT_ORIGAMI_OLC=1` | hipBLASLt: load OLC models with the prediction rows that use them and re-rank their candidates (default off) |
| `TENSILE_PREDICTION_LIB=1` | hipBLASLt: skip the tuned `Equality`/`Range` rows so the `PredictionMatching` row decides (how the re-rank is measured) |

Example: hipblaslt-bench on gfx950, bf16 TN, with the OLC re-rank:

```bash
export TENSILE_PREDICTION_LIB=1
export HIPBLASLT_ORIGAMI_OLC=1

hipblaslt-bench -m 3405 -n 4000 -k 5000 -r bf16_r \
  --transA T --transB N --bias_vector
```

The models must sit next to the kernel library hipBLASLt loads (its build or install directory, or `HIPBLASLT_TENSILE_LIBPATH` if set); with the variable pointing at a copy of the library without them, every call keeps Origami's order.

hipBLASLt loads a prediction row's OLC model when it deserializes the row (`OrigamiOLC::loadForLogic`: once per model file, against the build and the library directory's prediction-row manifest) and passes `analytical_rerank` with a `rerank_source_t`: the re-rank sees Origami's order as is, and its candidates are the configs that pass the row's predicates, one per kernel name; their kernel fields are the solution's `NumLoadsCoalesced`. The Stream-K launch features come from Origami's own launch model, which matches the launch `ContractionSolution::computeStreamKDecisions` takes with the prediction row's inputs (the kernel's per-element workspace and per-tile-extras capability, the call's CU budget and uniform summation order); hipBLASLt's `TENSILE_STREAMK_*` and persistent-grid overrides, a workspace smaller than a launch's partial tiles need, and the dynamic sub-mode of StreamK=5 under a CU budget are not in that model. FP8 re-ranks plain F8BS calls (Float8 compute input, A/B scales unset or scalar); vector-scaled (A/B or alpha), MX and swizzled calls keep Origami's order. Tuned `Equality`/`Range` rows still take precedence: only the `PredictionMatching` row's candidates are re-ranked. With `HIPBLASLT_LOG_MASK` including info, each call logs `OLC ok ...` or `OLC fallback (<reason>) ...`.

`./build/tests/origami-tests "[nn][olc]"` runs the OLC tests; their models and feature-parity
samples (bf16, tf32, fp8) are the small fixtures in `tests/data/olc/`; `[shipped]` checks the shipped models in `data/nn/olc/` (see "Shipped OLC models"). Both are installed with the tests (`<bindir>/origami/test-data/`), where an installed `origami-tests` finds them next to itself; a missing data directory fails these tests instead of skipping them.


## Debug Logging

Origami includes built-in debug logging that exposes internal latency model values (cache hit rates, memory/compute latencies, tile parameters, etc.). Debug output requires the `ANALYTICAL_GEMM_DEBUG=1` environment variable to activate the debug code paths.

### Text Log

Write human-readable debug output to a file by setting `ORIGAMI_LOG_FILE`:

```bash
export ANALYTICAL_GEMM_DEBUG=1
export ORIGAMI_LOG_FILE=/tmp/origami.log
```

Each GEMM evaluation produces a block of key-value lines in the log file, e.g.:

```
[DEBUG] gemm.cpp:99 - ======== Origami Debug Info ========
[DEBUG] gemm.cpp:100 - M: 2048
[DEBUG] gemm.cpp:101 - N: 2048
...
[DEBUG] gemm.cpp:116 - total_latency: 45678.9
[DEBUG] gemm.cpp:117 - =================================
```

### CSV Log

Write structured CSV output (one row per GEMM evaluation) by using a `.csv` file extension:

```bash
export ANALYTICAL_GEMM_DEBUG=1
export ORIGAMI_LOG_FILE=/tmp/origami_debug.csv
```

The log format is inferred from the file extension: `.csv` selects CSV mode, anything else selects human-readable text mode.

The CSV file contains columns for every value logged with `OLOG_DEBUG`, such as `M`, `N`, `K`, `L_mem`, `L_compute`, `H_mem_l2_A`, `total_latency`, etc. This is useful for bulk analysis of the latency model across many GEMM problems.

Accumulated rows are flushed to disk in two situations:

1. **At process exit** — the logger destructor writes any remaining rows.
2. **On explicit flush or reconfiguration** — calling `Logger::flush()` writes buffered rows. Calling `Logger::update_from_env()` also flushes before applying the new configuration. Subsequent rows are appended incrementally.

### Environment Variables

| Variable | Description |
|----------|-------------|
| `ANALYTICAL_GEMM_DEBUG` | Set to `1` to enable debug code paths in the latency model |
| `ORIGAMI_LOG_FILE` | Path for log output; `.csv` extension selects CSV format, any other extension selects text |

## Contribute

If you want to submit an issue, you can do so on
[GitHub](https://github.com/ROCm/rocm-libraries/issues). To contribute to our repository, you can create a GitHub pull request.

## How to Cite

If you use Origami or reference it in your research, please cite our work:

```bibtex
@misc{Swann:2025:TTB,
  title={{tritonBLAS}: Triton-based Analytical Approach for GEMM Kernel Parameter Selection}, 
  author={Ryan Swann and Muhammad Osama and Xiaohu Guo and Bryant Nelson and Lixun Zhang and Alex Brown and Yen Ong and Ali Yazdani and Sean Siddens and Ganesh Dasika and Alex Underwood},
  year={2025},
  eprint={2512.04226},
  archivePrefix={arXiv},
  primaryClass={cs.DC},
  url={https://arxiv.org/abs/2512.04226},
}
```
