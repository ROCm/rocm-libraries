# rocBLAS Testing 

## Component Overview

rocBLAS is AMD's ROCm implementation of the BLAS API (Levels 1–3 and extensions). It sits in the
math-libraries layer above HIP and the ROCr runtime, and is consumed directly and through hipBLAS,
rocSOLVER, and other libraries and frameworks.

Two architectural facts shape testing:

**GEMM performance paths are largely generated.** When `BUILD_WITH_TENSILE=ON`, Level-3 GEMM kernels
and solution libraries come from a separate library hipBLASLt (TensileLite) or the embedded Tensile (under `shared/tensile/` in the monorepo).
Correctness and performance of those paths depend on both the C++ dispatch layer in this repository and generated
kernel logic maintained separately from hand-written BLAS routines.

**Most validation requires a GPU.** Numerical correctness means agreement with a host reference BLAS
on real hardware across precisions, transposes, batching, and pointer modes. The client suite is
integration-heavy by design; only a small fraction of behavior is exercised without dispatching device
work.

Major dependencies: HIP, ROCr, host reference BLAS (OpenBLAS or AOCL-BLAS with ILP64 for clients), 
Depends on hipBLASLt and Tensile GEMM backends, unless custom build uses `BUILD_WITH_HIPBLASLT_ONLY=ON` it consumes shared monorepo infrastructure `shared/tensile` as child build step.  Other dependencies: `shared/ctest`, TheRock, Math CI.

## Development Workflow

What a developer typically does between a change and merge:

**1. Build** with clients enabled (`BUILD_CLIENTS_TESTS=ON`). Staged binaries land under
`build/release/clients/staging/`.

**2. Run tests matched to the change.**

| You changed | Run this | Needs a GPU |
| --- | --- | --- |
| Any BLAS routine or client harness | `rocblas-test --gtest_filter=*quick*-*known_bug*` or `--yaml rocblas_smoke.yaml` | Yes |
| CTest category (monorepo + `shared/ctest`) | `ctest -L quick` from build tree or `bin/rocblas/` after install | Yes |
| Broad pre-submit scope | `rocblas_rtest.py -t psdb` or `ctest -L standard` | Yes |
| Tensile / logic YAML (GEMM) | Rebuild with Tensile; run affected `*gemm*` / `*_tensile` gtest filters | Yes |
| Performance-sensitive GEMM | `rocblas-bench` on representative sizes; compare to baseline manually | Yes |
| Format / hooks only | `pre-commit run --all-files` | No |

**3. Add the right validation** — see [Coverage Expectations by Change Type](#coverage-expectations-by-change-type) and [Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open a PR** targeting `develop`, following [`.github/CONTRIBUTING.rst`](.github/CONTRIBUTING.rst).

**5. Watch CI** — build plus client tests on GPU runners; see [Pre-submit / CI Gates](#pre-submit--ci-gates).

---

This remainder of this document has two layers:

1. **Testing mechanics** — how `rocblas-test`, YAML, CTest, and `rocblas_rtest.py` are wired (below).
2. **Testing strategy** — what we validate, how CI gates merge, known gaps, and what contributors should run ([strategy sections](#component-overview)).

For step-by-step instructions to add client tests, see [`clients/gtest/README.md`](clients/gtest/README.md). For client CLI and environment variables, see the [Programmer's Guide](docs/how-to/Programmers_Guide.rst) (benchmarking and testing section).



## Testing mechanics

High-level overview of how rocBLAS tests are built and executed.

## Client executables

After building with clients enabled, binaries are staged under `build/release/clients/staging/`:

| Client | Role |
|--------|------|
| `rocblas-test` | Correctness and API validation via Google Test; primary regression suite |
| `rocblas-bench` | Performance measurement and optional correctness checks; CLI and YAML driven |
| `rocblas-gemm-tune` | GEMM kernel tuning and solution selection experiments |

Both `rocblas-test` and `rocblas-bench` compare GPU results against a host reference BLAS (e.g. AOCL-BLAS with ILP64 on supported platforms). Limit host thread count with `OMP_NUM_THREADS` to avoid AOCL oversubscription hangs.

## Architecture overview

```
YAML test definitions (*.yaml)
        │
        ▼
rocblas_gentest.py  ──►  rocblas_gtest.data  (generated test parameter list)
        │
        ▼
rocblas-test  ◄──  *_gtest.cpp  (Google Test registration, type dispatch)
        │
        ▼
testing_*.hpp  (per-routine harness: setup, API call, verify)
        │
        ├── rocBLAS API under test
        └── Host reference BLAS (CBLAS / AOCL)
```

**Data-driven core.** Tests are defined as combinations of parameters in YAML, compiled into a binary data file at build time, and instantiated as parameterized Google Tests. C++ code provides typed harness logic; YAML provides coverage breadth (sizes, precisions, transposes, batching, categories).

**Shared infrastructure.** `clients/include/` holds templated harness functions (`testing_<routine>.hpp`), argument parsing (`Arguments`), memory helpers, initialization, and verification utilities. `clients/common/` is shared by `rocblas-test` and `rocblas-bench`.

## Directory layout

| Path | Purpose |
|------|---------|
| `clients/gtest/` | Google Test entry points (`*_gtest.cpp`), YAML suites (`*_gtest.yaml`), category config |
| `clients/include/` | Templated test harness headers (`blas1/`, `blas2/`, `blas3/`, `blas_ex/`), `type_dispatch.hpp`, verification helpers |
| `clients/common/` | `Arguments`, `rocblas_gentest.py`, shared client utilities |
| `clients/benchmarks/` | `rocblas-bench` source |
| `rtest.py` / `rtest.xml` | Source test orchestration scripts (copied at build/install to `rocblas_rtest.py` / `rocblas_rtest.xml`) |
| `clients/gtest/test_categories.yaml` | CTest category definitions (labels, timeouts, filters) |
| `../../shared/ctest/` | Shared monorepo CTest framework (`TestCategories.cmake`, parsers) |
| `scripts/utilities/run_tests/` | Parallel `rocblas-test` runner for long/simulation runs |
| `scripts/performance/` | YAML inputs for performance sweeps via `rocblas-bench` |

Harness headers are organized by BLAS level and variant: non-batched, `_batched`, and `_strided_batched`. ILP64 and Fortran API forms are selected via the `Arguments::api` field in the same templates.

## Test patterns

### Harness function (`testing_*.hpp`)

Each routine has a templated function taking `const Arguments&`. Typical flow:

1. Validate or handle invalid sizes (`rocblas_status_invalid_size`).
2. Allocate and initialize host/device data (`rocblas_init_*`, `device_vector`, `host_matrix`).
3. Run host reference BLAS.
4. Call rocBLAS in host and device pointer modes (`ROCBLAS_CHECK_ERROR`, `DAPI_CHECK` for C/Fortran/ILP64).
5. Compare when `arg.unit_check` is set (`UNIT_CHECK`, `NEAR_CHECK`).

Bad-argument tests use separate `testing_*_bad_arg` templates, often with programmatic setup and YAML in combination.

### Google Test glue (`*_gtest.cpp`)

Each operation suite follows a consistent pattern:

- **`rocblas_*_testing` functor** — partial specializations on supported type combinations; invalid combos derive from `rocblas_test_invalid`.
- **`type_dispatch.hpp`** — maps runtime `Arguments` types to template instantiations.
- **`RocBLAS_Test<>` (CRTP)** — provides `type_filter_functor`, `function_filter`, and `name_suffix` for parameterized test names.
- **`TEST_P` + `INSTANTIATE_TEST_CATEGORIES`** — registers tests across YAML categories.
- **Dispatch macro in `TEST_P`** — choose `RUN_TEST_ON_THREADS_STREAMS` vs `CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES` based on YAML (see [Test dispatch](#test-dispatch-threads-streams-multi-gpu-hmm) below). YAML `threads` / `streams` / `devices` / `HMM` do **not** fan out from `testing_*.hpp` itself.

**YAML global filters (`gpu_arch`, `os_flags`).** Optional per-test fields in `*_gtest.yaml` restrict which GPU architectures and host OSes instantiate a case. They are **not** interpreted by `rocblas_gentest.py`; they are applied at gtest instantiation through `rocblas_client_global_filters()` in `rocblas_test.cpp`.

For these fields to take effect, the suite must follow the standard `RocBLAS_Test<>` pattern:

1. Derive the test struct from `RocBLAS_Test<YourSuite, YourFilterTemplate>`.
2. Define a `YourFilterTemplate` with `rocblas_test_invalid` as the default and `rocblas_test_valid` only for supported type combinations (see `atomics_mode_gtest.cpp`, `logging_mode_gtest.cpp`, or `syrk_herk_workspace_gtest.cpp`).
3. Implement `type_filter()` by calling `rocblas_simple_dispatch<type_filter_functor>(arg)` (or the appropriate `rocblas_*_dispatch` helper), **not** by returning a constant or calling the harness directly.

`type_filter_functor` (defined on `RocBLAS_Test<>`) runs `rocblas_client_global_filters()` first, then checks whether the FILTER template is valid for `arg.a_type` (and related types). If `type_filter()` bypasses that path — for example `return true` — YAML `gpu_arch` / `os_flags` are stored in `Arguments` but never consulted; the case still appears in the gtest list (and may `GTEST_SKIP()` later for other reasons).

`gpu_arch` values are suffix patterns matched against `rocblas_internal_get_arch_name()` (for example `gfx942` matches pattern `942`; `gfx1201` does not match `90a` or `942`). An empty `gpu_arch` default means all architectures. A non-empty value is an **allowlist**, not a denylist.

Test names encode category, function, precision, and parameters so `--gtest_filter` can target subsets (for example `*quick*gemm*f32_r*`).

### Standalone tests (no `Arguments`)

Some tests check client or library behavior directly instead of through a YAML parameter matrix. Register them as standalone suites:

```cpp
#include "rocblas_test.hpp"

namespace
{
    struct quick_my_check : testing::TestWithParam<int>
    {
    };

    TEST_P(quick_my_check, does_something)
    {
        // ...
    }

    INSTANTIATE_STANDALONE_TEST_SUITE(quick_my_check);
}
```

Then list the suite name as a `function` in `clients/gtest/standalone_gtest.yaml`. To also run it in smoke runs, list it in the standalone block of `clients/include/rocblas_smoke.yaml`.

- **Use `TEST_P` with a dummy `int` parameter, not `TEST` or `TEST_F`.** googletest runs plain `TEST` suites before any `TEST_P` suite, which would put them ahead of the `multiheaded` test. `multiheaded` must be the first test to initialize rocBLAS.
- **Use `INSTANTIATE_STANDALONE_TEST_SUITE`, not `INSTANTIATE_TEST_SUITE_P(..., testing::Values(0))`.** The macro instantiates the suite only when the loaded test data has an entry whose `function` is the suite name. A suite instantiated with a fixed `testing::Values(0)` runs on every invocation, including `--yaml <file>` runs whose YAML does not list it.
- Test names are `quick/<suite>.<test>/0`, so default `*quick*` filters pick them up. Put `quick` in the suite name (or in each test name) so `--gtest_filter` can select them.
- `--yaml` runs resolve `include:` only from the YAML's own directory (the staging directory), and `clients/gtest/*.yaml` are not copied there. That is why `rocblas_smoke.yaml` lists the standalone suites inline instead of including `standalone_gtest.yaml`.

### Test dispatch (threads, streams, multi-GPU, HMM)

YAML can request extra devices, host threads, extra streams, or HMM allocations. Those fields are only acted on if the **`TEST_P` in `*_gtest.cpp`** wraps the harness with `RUN_TEST_ON_THREADS_STREAMS` (`rocblas_test.hpp`). The `testing_*.hpp` function still runs **once per launch** (allocate, call rocBLAS, verify). It does not iterate GPUs or threads.

| `TEST_P` wrapper | What YAML can do | Typical use |
|------------------|------------------|-------------|
| `CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(...)` | Single current HIP device, one invocation. Asserts unless `threads <= 1`, (`devices <= 1` or harness-owned GPU loop: `repeatability_check` / `multiheaded`), and `HMM` is false. | Default for most BLAS2/3 suites |
| `RUN_TEST_ON_THREADS_STREAMS(...)` | Honors `devices` (multi-GPU loop + skip if too few GPUs), `streams` (stream pool), `threads` (host thread pool + OpenMP manager), and `HMM` (skip if `hipDeviceAttributeManagedMemory` is false on those devices). | BLAS1 suites (`axpy_gtest.cpp` and friends), GEMM, and any suite with `category: multi_gpu`, `threads:`, or `HMM: true` |

Defaults in `rocblas_common.yaml` are `threads: 0`, `streams: 0`, `devices: 0`. `RUN_TEST_ON_THREADS_STREAMS` treats `0` as `1` (one device / one stream / one thread). Set `devices: 4` or `devices: [0, 2, 4]` only when that `TEST_P` uses `RUN_TEST_ON_THREADS_STREAMS`; otherwise the extra YAML cases still instantiate as Google Tests but never switch devices.

**Do not add `category: multi_gpu`, `HMM: true`, or non-zero `threads` / `devices` YAML to a function whose `TEST_P` still uses `CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES`.** That wrapper now asserts on those fields. Change the matching `TEST_P` first (see `tpmv` vs `tpmv_batched` in `clients/gtest/blas2/tpmv_gtest.cpp`: only the non-batched suite was switched). Batched and strided-batched variants need the same change if those YAML entries should fan out or skip unsupported HMM devices.

`testing_*.hpp` still must pass `arg.HMM` into `device_vector` / `device_matrix` constructors if the YAML sets `HMM: true`; the dispatch macro only skips unsupported GPUs.

### Graph-capture tests (`graph_test`)

With `graph_test: true`, `rocblas_local_handle::pre_test()` / `post_test()` capture the rocBLAS calls between them into a HIP graph on a new stream, then instantiate, launch and synchronize it, so the regular result checks validate the graph replay. The `testing_*.hpp` harness must wrap its calls with `handle.pre_test(arg)` / `handle.post_test(arg)`.

- By default `graph_test` sets `ROCBLAS_STREAM_ORDER_ALLOC=1` for the handle, so rocBLAS-managed workspace is allocated with `hipMallocAsync` and captured as graph memory nodes.
- Combined with `user_allocated_workspace: <bytes>` (workspace set with `rocblas_set_workspace`), stream-ordered allocation is not enabled and `post_test()` fails the test if the captured graph contains any `mem_alloc` / `mem_free` node: with a user-owned workspace, rocBLAS must take all device memory from it. Memory nodes make every `hipGraphLaunch` synchronize on the host side for the stream-ordered allocations. See `gemm_ex_graph_user_workspace` in `gemm_gtest.yaml`.

### YAML categories

Each test entry includes a `category`:

| Category | Typical use |
|----------|-------------|
| `quick` | Fast checks and quick return unit testing |
| `pre_checkin` | PR validation breadth |
| `nightly` | Extended breadth to larger problems |
| `HMM` | Heterogeneous / managed-memory cases (`HMM: true`); requires `RUN_TEST_ON_THREADS_STREAMS` plus HMM constructors in `testing_*.hpp`; not in default PR filters |
| `stress` | Large allocations / edge cases; may need `ROCBLAS_CLIENT_RAM_GB_LIMIT` |
| `multi_gpu` | Repeat the case across `devices`; requires `RUN_TEST_ON_THREADS_STREAMS` |
| `known_bug` | Tracked failures; excluded from normal runs via `-*known_bug*` |

Entries matching `known_bugs.yaml` are automatically reclassified. Suite YAML files `include` each other and `rocblas_common.yaml`; the root `rocblas_gtest.yaml` aggregates all suites for code generation.

### Verification macros

| Macro / helper | Use |
|----------------|-----|
| `HIP_CHECK_ERROR` | HIP API success |
| `ROCBLAS_CHECK_ERROR` | rocBLAS success |
| `EXPECT_ROCBLAS_STATUS` | Expected error status |
| `UNIT_CHECK` / `NEAR_CHECK` | Numerical comparison vs reference |
| `CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES` | Single-device run; catch SIGSEGV as a gtest failure |
| `RUN_TEST_ON_THREADS_STREAMS` | Same signal catch, plus YAML `threads` / `streams` / `devices` / `HMM` skip |

## Running tests

### Direct `rocblas-test`

```bash
./build/release/clients/staging/rocblas-test --gtest_filter=*quick*-*known_bug*
./build/release/clients/staging/rocblas-test --yaml rocblas_smoke.yaml
./build/release/clients/staging/rocblas-test --gtest_filter=*quick*axpy*f32_r*
```

Filter syntax: `--gtest_filter=POSITIVE[-NEGATIVE]`.

### CTest (`shared/ctest`)

rocBLAS registers labeled CTest suites at configure time using the shared framework in [`shared/ctest/`](../../shared/ctest/). This sits above individual Google Tests: one CTest entry runs a whole category (smoke, pre-checkin, nightly, etc.) rather than each parameterized test case.

**Enablement.** `ROCBLAS_ENABLE_CTEST` (in `cmake/build-options.cmake`) defaults to **ON** when `${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake` exists. Sparse checkouts without `shared/ctest` default it **OFF**. When ON, configure requires both the shared module and `clients/gtest/test_categories.yaml`; set `-DROCBLAS_ENABLE_CTEST=OFF` to skip categorization.

**Configure-time flow:**

```
clients/gtest/test_categories.yaml
        │
        ▼
apply_test_category_labels()     ← shared/ctest/TestCategories.cmake
        │
        ▼
parse_test_categories.py         ← shared/ctest/parse_test_categories.py
        │
        ▼
build/.../test_categories.cmake  (generated add_test + set_tests_properties)
        │
        ▼
ctest -L <label>                 (build tree or install tree)
```

**rocBLAS category suites** (`clients/gtest/test_categories.yaml`):

| CTest label | Jenkins / intent | Typical driver (`rtest.xml` set) |
|-------------|-------------------|----------------------------------|
| `quick` | Smoke (~30 min) | `ctest_quick` → `rocblas_smoke.yaml` |
| `standard` | Pre-checkin / PR (~2 hr) | `ctest_standard` → `*quick*:*pre_checkin*-*known_bug*` |
| `comprehensive` | Extended / nightly (~2 hr) | `ctest_comprehensive` → `*nightly*-*known_bug*` |
| `full` | Stress / weekly (~8 hr) | `ctest_full` → quick + pre_checkin + nightly |
| `ffm-quick` | FFM PR simulation (< 2 hr) | `ctest_ffm-quick` → `rocblas_smoke.yaml` |
| `ffm-full` | FFM nightly simulation (2 hr) | `ctest_ffm-full` → `rocblas_smoke.yaml` plus `rocblas_extras.yaml` `*regression*` |

Each category carries CTest **labels** (for `-L` filtering), a **timeout** from `execution_settings.category_timeouts`, and optional **exclude** patterns (always including `*known_bug*`).

**rtest driver (rocBLAS-specific).** Unlike most libraries, rocBLAS passes `USE_RTEST_DRIVER` to `apply_test_category_labels()`. Category suites invoke the installed driver `rocblas_rtest.py -t ctest_<category>` instead of calling `rocblas-test` directly. The source file is `rtest.py` at the project root; CMake copies it to `build/.../staging/rocblas_rtest.py` and installs it as `bin/rocblas_rtest.py` alongside `bin/rocblas_rtest.xml` (from `rtest.xml`). The matching commands live in `rtest.xml` (`ctest_quick`, `ctest_standard`, etc.). PR labels are used by Math CI to control runners; TheRock CI runs need further modification to set the `GITHUB_PR_LABELS` environment variable for use at rtest execution time.

**Generated test names:** `rocblas-test_<category>_suite` (for example `rocblas-test_quick_suite`). List them after configure:

```bash
cd build/release
ctest -N -L quick
ctest -L standard -V
```

`/usr/bin/ctest -N -L ffm-full` (CMake 3.30.2), after configuring `test_categories.yaml` with the rtest driver, lists one suite:

```
Test #2: rocblas-test_ffm-full_suite
Test command: /usr/bin/python3 "rocblas_rtest.py" "-t" "ctest_ffm-full"
Labels: ffm-full
TIMEOUT "7200"
```

That set is `ctest_ffm-full` in `rtest.xml`: `FFM-full-smoke` (`rocblas_smoke.yaml`), then `FFM-full-regression` (`rocblas_extras.yaml` `*regression*`).

**Install-tree CTest (TheRock / packaged builds).** An install-time `CTestTestfile.cmake` is generated with relative paths to the staged binary. Layout after install:

- `bin/rocblas-test` — test executable
- `bin/rocblas_rtest.py`, `bin/rocblas_rtest.xml`, smoke/extras YAML
- `bin/rocblas/CTestTestfile.cmake` — run CTest from this directory

```bash
cd /opt/rocm/bin/rocblas
ctest -L quick -N
ctest -L quick
```

**GPU exclusion variants.** The `exclude_gpu` system from `shared/ctest` is not used by rocBLAS. Per-case GPU and OS scoping is defined in YAML via `gpu_arch` and `os_flags`, but only when the gtest suite wires `type_filter()` through `RocBLAS_Test<>::type_filter_functor` (see [Google Test glue](#google-test-glue-_gtestcpp)).

Full framework documentation: [`shared/ctest/README.md`](../../shared/ctest/README.md).

### Orchestrated runs (`rtest.py` → `rocblas_rtest.py`)

The orchestration script lives in source as `rtest.py` (with `rtest.xml`). When clients are built, CMake copies both into the staging directory and the install prefix as **`rocblas_rtest.py`** and **`rocblas_rtest.xml`** so they sit next to `rocblas-test` on `PATH`.

From the **source tree** (development):

```bash
cd projects/rocblas
python3 rtest.py -t smoke
python3 rtest.py -t psdb
python3 rtest.py -t osdb
```

From the **build staging** or **install** tree:

```bash
python3 build/release/clients/staging/rocblas_rtest.py -t smoke
# or, after install:
rocblas_rtest.py -t smoke
```

The driver reads `rocblas_rtest.xml` (same content as `rtest.xml`) and selects test sets by name:

| `-t` set | Scope (from `rtest.xml`) |
|----------|--------------------------|
| `smoke` | `rocblas_smoke.yaml` (~minutes) |
| `psdb` | `*quick*:*pre_checkin*-*known_bug*` |
| `osdb` | `*nightly*-*known_bug*` |
| `cqe` | pre-checkin + nightly |

Legacy `-t` sets (`smoke`, `psdb`, `osdb`, `cqe`) remain available for ad hoc runs. CTest category suites use the parallel `ctest_*` sets in the same XML file, wired through `test_categories.yaml` and `shared/ctest` as described above.

### Parallel runner (simulation / long runs)

`scripts/utilities/run_tests/run_tests.py` splits work into BLAS level job groups with resume support and partial re-run of failed tests. See [`scripts/utilities/run_tests/run_tests.md`](scripts/utilities/run_tests/run_tests.md).

### Benchmarking

```bash
./build/release/clients/staging/rocblas-bench -f gemm -r f32_r -m 4096 -n 4096 -k 4096
./build/release/clients/staging/rocblas-bench --yaml scripts/performance/<suite>.yaml
```

Performance YAML lives under `scripts/performance/`. HPA and mixed-precision GEMM must use `gemm_ex` forms in bench, not legacy `gemm`.

## Useful environment variables

| Variable | Effect |
|----------|--------|
| `ROCBLAS_CLIENT_RAM_GB_LIMIT` | Cap host allocation for stress tests |
| `ROCBLAS_TEST_TIMEOUT` | Per-test timeout (seconds; default 600) |
| `ROCBLAS_TEST_NO_SIGACTION` | Easier debugging under `rocgdb` |
| `ROCBLAS_LAYER` / `ROCBLAS_CHECK_NUMERICS` | Logging and internal numerics checks |
| `GTEST_LISTENER=PASS_LINE_IN_LOG` | Log each passing test |
| `OMP_NUM_THREADS` | Host reference thread count |
| `ROCBLAS_RTEST_OUTPUT_FAIL_PATTERN` | Case-insensitive regex. When set, `rtest.py` fails if an output line matches. |

## CI integration

- **CTest labels** align with Jenkins job types (precheckin, extended, weekly) via `test_categories.yaml` and `shared/ctest`.
- **Jenkins / multi-OS** jobs may invoke `rocblas_rtest.py` (installed name of `rtest.py`) directly or `ctest -L <label>` on build or install trees.
- **PR labels** (`--ci_labels`, `GITHUB_PR_LABELS`) are read by `rocblas_rtest.py` when CTest suites use the rtest driver.
- **Monorepo checkout:** include `shared/ctest` in sparse checkout (or use a full clone) when building with `ROCBLAS_ENABLE_CTEST=ON`.

## Adding tests (summary)

1. Add `clients/include/.../testing_<fn>.hpp` harness.
2. Add `clients/gtest/<fn>_gtest.cpp` with `RocBLAS_Test<>` dispatch, `type_filter()` via `type_filter_functor`, and `INSTANTIATE_TEST_CATEGORIES`. Use `RUN_TEST_ON_THREADS_STREAMS` in `TEST_P` if the YAML will set `threads`, `streams`, `devices`, `category: multi_gpu`, or `HMM: true`; otherwise `CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES` is enough.
3. Add `clients/gtest/<fn>_gtest.yaml` parameter matrix.
4. Include YAML in `rocblas_gtest.yaml` and list it in `clients/gtest/CMakeLists.txt` dependencies for `rocblas_gtest.data`.
5. Add the `.cpp` to the `rocblas-test` source list in CMake.

For a test that does not use `Arguments`, follow [Standalone tests](#standalone-tests-no-arguments) instead of steps 1–4.

Full walkthrough: [`clients/gtest/README.md`](clients/gtest/README.md). Contributing notes: [`.github/CONTRIBUTING.rst`](.github/CONTRIBUTING.rst).

---



## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose.** Validate logic that can run without launching BLAS kernels on a device: argument
validation, handle and mode APIs, logging configuration, and other host-side paths.

**Framework and location.**

| Item | Detail |
| --- | --- |
| Framework | Google Test (`rocblas-test` binary) |
| Location | `clients/gtest/*_gtest.cpp` and `clients/include/testing_*.hpp` |
| How to run | `./rocblas-test --gtest_filter=*set_get*` (examples); most suites still require a GPU for memory setup |
| Naming | Parameterized tests encode category, function, and precision in the gtest name suffix |

**What is explicitly not unit-tested in isolation.** BLAS numerical results, Tensile kernel selection
on hardware, batched GEMM at scale, and most pointer-mode/device-memory paths are covered only
through full client integration tests. There is no separate host-only unit binary today.

**Coverage expectation.** There is no enforced unit-coverage floor on the C++ library in this
repository. The practical target for new host-reachable logic is a focused gtest (or bad-arg test)
that fails without the change. Document gaps in [Known Risks and Gaps](#known-risks-and-gaps) rather
than implying coverage that CI does not measure.

### Integration Testing Strategy

**Purpose.** Validate numerical correctness, API behavior, Fortran/ILP64 bindings, and error handling
on GPU hardware — the primary confidence signal for rocBLAS.

**What is covered.** `rocblas-test` driven by YAML (`*_gtest.yaml` → `rocblas_gentest.py` →
`rocblas_gtest.data`). Includes Level 1–3, extensions, batched and strided-batched variants, auxiliary
APIs, logging, and bad-argument cases. Results are compared to host reference BLAS when
`unit_check` is enabled.

**Tiers** (gtest name / YAML `category` and CTest — see [CTest (`shared/ctest`)](#ctest-sharedctest)):

| Tier / label | Typical contents | Duration (order of magnitude) |
| --- | --- | --- |
| `quick` / smoke | `rocblas_smoke.yaml` or `*quick*` | Minutes |
| `standard` / pre-checkin | `*quick*:*pre_checkin*` | Up to ~2 hours |
| `comprehensive` / nightly | `*quick*:*pre_checkin*:*nightly*` | TBD Hours |
| `full` / stress | Includes stress and large-memory cases | Up to ~8 hours (CTest timeout) |
| `ffm-quick` | `rocblas_smoke.yaml` | CTest timeout 2 hours |
| `ffm-full` | `rocblas_smoke.yaml` plus `rocblas_extras.yaml` `*regression*` | CTest timeout 2 hours |
| `known_bug` | Quarantined failures | Excluded via `-*known_bug*` |

`rocblas_rtest.py` offers more test set flexibility as defined in `rocblas_rtest.xml`.

**What requires GPU hardware.** Essentially all client integration tests.

**What runs on PRs.** PR pipelines run standard pre-checkin-class sets (via Math CI, or
TheRock using `rocblas_rtest.py` / CTest). TheRock invokes the generic
[`test/therock/test_runner.py`](../../test/therock/test_runner.py), which runs `ctest -L $TEST_TYPE`
from the install tree; `TEST_TYPE` defaults to `quick` (smoke), and the value each TheRock lane
uses is configured in TheRock, not in this repository. HMM and stress suites are outside that
default set — apply the GitHub labels in [CI Label Suggestions](#ci-label-suggestions).
Math CI currently exceeds most capabilities and flexibility of that offered by TheRock CI runners.

**Parallel runner.** `scripts/utilities/run_tests/run_tests.py` splits long runs for simulation or
recovery scenarios; see [Parallel runner](#parallel-runner-simulation--long-runs).

### Performance and Benchmarking Testing

**Purpose.** Detect throughput and latency regressions on GEMM and other hot paths; validate tuning
changes.

| Item | Detail |
| --- | --- |
| Stack layer | Core SDK (math library) |
| Tool | `rocblas-bench` (CLI and `--yaml` batches under `scripts/performance/`) |
| Metrics | GFLOP/s, problem timing via HIP events; optional correctness flags (`-t`, `-v`) |
| Baseline | Per-architecture; not centrally gated in this repository |
| Regression threshold | **Not automated** in rocBLAS CI — manual review of benchmark campaigns |
| Gating | Informational / manual unless a specific CI job is configured for your branch |

**Known gaps.** No repo-wide automated performance gate on PR merge; large YAML sweeps are used for
release and tuning workflows rather than blocking checks.

### Build-Time Validation

When Tensile is enabled, kernel library generation is part of the build. Invalid logic or YAML can
surface as runtime selection failures. Developers rely on successful Tensile codegen plus targeted
`*_tensile` gtest filters after logic changes. There is no separate named CI check in this tree for
“logic-only” validation equivalent to hipBLASLt’s `TensileLogic --check-all`; treat GEMM logic edits
as high-risk and expand integration coverage accordingly. Tensile component validation is handled by the
separate folder in the monorepo `shared/tensile/`, which will contain its own `TESTING.md`.

## Pre-submit / CI Gates

rocBLAS is exercised through monorepo CI (TheRock, GitHub Actions component jobs) and Math CI
(Jenkins), which post checks on the same pull request. Exact required checks depend on branch
protection and may not be fully documented in this repository.

### Validation Gates and Ownership

| Validation area | Required before merge | Owner | Notes |
| --- | --- | --- | --- |
| Build (Linux / Windows) | Yes | CI / DevOps | Client and library targets |
| Integration tests (`rocblas-test`) | Yes | Component team | Smoke / pre-checkin class on GPU runners |
| CTest categories (`shared/ctest`) | When enabled | Component team + DevOps | Requires `shared/ctest` in checkout |
| Formatting / pre-commit | Yes | CI / DevOps | |
| Code coverage floor | No | — | Optional `BUILD_CODE_COVERAGE`; not a documented merge gate |
| Address sanitizer | Varies | Component team | Build option exists; lane-dependent |
| Performance benchmarks | No | Component team | `rocblas-bench` campaigns manual |
| Release qualification | N/A | Component team + QA | Extended tiers and hardware matrix |

### PR Test Classification

| Status | Applies to |
| --- | --- |
| **Trusted gate** | Build; standard/pre-checkin client tests on supported PR hardware; formatting |
| **Quality gate** | Longer comprehensive and stress tiers require Math CI label |
| **Unstable / flaky** | Should be quarantined in `known_bugs.yaml` or fixed — not an accepted end state |

### CI Label Suggestions

Default PR jobs do not run HMM or stress client tests. Add GitHub PR labels so Math CI
schedules the matching longer job. Reviewers (including Copilot) should comment when a
change of this kind lands without the label.

**Table: `CI Label Suggestions`**

| If these tests change | Add this PR label |
| --- | --- |
| HMM (`category: HMM`, `HMM: true`, or `*HMM*` filters) | `ci:extended` |
| Stress (`category: stress` or `*stress*` filters) | `ci:weekly` |

If both HMM and stress tests change, apply both labels. These labels are Math CI
controls; TheRock PR lanes do not currently substitute for them.

### Flaky Test Policy

Flaky tests must not be treated as permanent gates. Quarantine via `known_bugs.yaml` (reclassified to
`known_bug` category) only with a tracking ticket and intent to fix or remove the quarantine when
resolved. Prefer fixing root cause over widening filters.

### Known Bugs and Expected Failures

`clients/gtest/known_bugs.yaml` matches test parameters and forces `known_bug` category so normal tiers
exclude them. Review quarantined cases before release — each entry is a known defect shipping until
removed.

## Sanitizer Coverage

| Sanitizer | Build flag / notes | CI |
| --- | --- | --- |
| ASAN | `BUILD_ADDRESS_SANITIZER` in `cmake/build-options.cmake` | Lane-dependent; not documented as universal PR gate here |
| TSAN / UBSAN | Not documented as standard rocBLAS CI lanes | Gap if needed for concurrency / UB |

GPU-side sanitizer behavior has platform limits; host client paths benefit most from ASAN builds.

## Static Analysis

Clang format is performed.
Contributors may run `cppcheck` as described in [`.github/CONTRIBUTING.rst`](.github/CONTRIBUTING.rst).
There is no single documented mandatory clang-tidy gate for all rocBLAS PRs in this file — treat static
analysis as recommended local validation unless a specific CI job applies to your change.

## Why We Test This Way

rocBLAS correctness is inherently device-backed BLAS math. The YAML-driven gtest suite maximizes
coverage breadth (precisions, batching, API variants) with one binary and filterable tiers. CTest
integration (`shared/ctest`) aligns those tiers with monorepo automation and install-tree testing
(TheRock). Heavy integration coverage compensates for limited host-only unit testing; performance
relies on bench workflows and external CI rather than in-repo thresholds.

## Key Quality Concerns

1. **Numerical correctness** — Wrong BLAS results silently break downstream math. Validated by
   reference comparison in `rocblas-test`.
2. **API and ABI stability** — Fortran, ILP64, and pointer modes must remain consistent. Validated by
   DAPI/Fortran test paths and downstream consumers.
3. **GEMM performance and kernel selection** — Primary user-visible value for Level 3. Validated by
   Tensile rebuild + gemm gtests and manual/automated bench campaigns.
4. **Memory safety** — Workspace and buffer sizing. Partially validated by stress category and
   sanitizers when enabled.
5. **Packaging / install layout** — Installed `rocblas-test`, YAML, and `CTestTestfile.cmake` must
   remain relocatable for TheRock.

## Release Validation

Before release sign-off, expect at minimum:

- Extended client tiers (`comprehensive` / `full`) on the release hardware matrix done by QA
- Review of `known_bugs.yaml` entries done by rocBLAS team
- Performance spot-checks on representative problem sizes for architectures supported by PTS system
- QA system validation outside this repository

## Dependencies and Validation Handoffs

| Dependency | Owning team | How validated | Known gap |
| --- | --- | --- | --- |
| TheRock / shared CI | TheRock | PR and nightly lanes | Runner capacity limits architectures per PR |
| Math CI | DevOps | Multi-arch client tests | Job definitions not in this tree |
| Tensile / shared/tensile | Component + generator | Build + gemm integration tests | Logic validation not a separate named gate |
| Host reference BLAS (AOCL) | External | Linked into clients | Thread oversubscription can hang tests — use `OMP_NUM_THREADS` |
| hipBLAS / frameworks | Downstream | External integration | Pre-merge signal limited |

## Supported Configurations

| Configuration | Validation level | Frequency | Notes |
| --- | --- | --- | --- |
| Linux + AMD GPU | Full client suite | PR / nightly | Primary development platform |
| Windows | Client build + tests | PR / release | Sparse checkout needs `shared/ctest` for CTest labels |
| Specific GFX | Partial on PR | PR subset; broader nightly | YAML `gpu_arch` allowlists; requires `type_filter_functor` wiring in `*_gtest.cpp` |

Document unsupported combinations explicitly during release planning rather than assuming CI covered them.

## Coverage Expectations by Change Type

**Table: `Coverage Expectations by Change Type`**

| Change type | Expected validation |
| --- | --- |
| New BLAS routine | `testing_*.hpp`, `*_gtest.cpp`, `*_gtest.yaml`, CMake registration |
| Bug fix | Regression gtest that fails without the fix |
| New public API / handle mode | Auxiliary gtest + YAML case |
| GEMM / Tensile logic | Rebuild Tensile; gemm / `*_tensile` filters; bench spot-check if performance-related |
| CI / CTest only | Update `test_categories.yaml` and `rtest.xml`; verify `ctest -N` |
| Packaging | Install-tree `ctest` from `bin/rocblas/` |

## Known Risks and Gaps

| Gap | Regression risk | Mitigation today |
| --- | --- | --- |
| No automated PR performance threshold | High for perf work | Manual `rocblas-bench` and external perf CI in PTS |
| Math CI job list not in this repo | Medium | Institutional knowledge; ask before assuming coverage |
| `known_bugs.yaml` quarantine without ticket discipline | Medium | Review before release |
| Sparse checkout without `shared/ctest` | Low | `ROCBLAS_ENABLE_CTEST=OFF`; no install CTest labels |
| Stress tests and OOM on small hosts | Medium | `ROCBLAS_CLIENT_RAM_GB_LIMIT`; exclude `*stress*` |

Tracked CI/CD infrastructure Gaps are the most significant known risks and live under [AIDEVOPS-392].  These lead to product regressions:

**Table: `AIDEVOPS-392 tasks`**

| Task | Summary | Priority | Status |
| --- | --- | --- | --- |
| [AIDEVOPS-393] | Expand GPU architecture coverage across CI runners on PRs | P1: High | Open |
| [AIDEVOPS-394] | Add control opt in/out for downstream integration tests for rocBLAS consumers on PRs | P1: High | Open |
| [AIDEVOPS-395] | Provide for dbgsym to be loaded for CI testing | P2: Medium | Open |
| [AIDEVOPS-396] | Add stress test pipeline options to CI on PRs | P1: High | Open |
| [AIDEVOPS-397] | Add multi-gpu test pipeline option to CI on PRs | P2: Medium | Open |
| [AIDEVOPS-398] | Add comprehensive test pipeline option to CI on PRs | P1: High | Open |
| [AIDEVOPS-399] | Add ASAN test pipeline option to CI on PRs | P2: Medium | Open |

## Improvement Roadmap

Near term:

1. PTS support for performance regression detection and automated comparisons.
2. Extend TheRock CI test system to run stress test sets on demand.
3. Extend TheRock CI test system to include HMM XNACK tests where applicable.
4. Extend TheRock CI test system to perform multi-GPU tests.
...

Medium term:

1. Keep `test_categories.yaml`, `rtest.xml`, and `shared/ctest` in sync for tier names and timeouts or delete all comments and duplication of timeout information.
2. Document required GitHub checks alongside this file once TheRock CI achieves Math CI parity with branch protection.
3. Keep managing quarantine debt in `known_bugs.yaml` with tickets and removal dates.
4. Review TODO comments for ticket generation
5. Evaluate if there is added value in host-reachable unit tests for auxiliary APIs without full device.
6. Add stochastic problem-size testing.

## Owners and Review Cadence

Update this document when test tiers, CTest layout, or CI gates change. Review [Known Risks and Gaps](#known-risks-and-gaps) at least quarterly and after significant post-merge regressions.

## For New Contributors

When changing rocBLAS:

1. Read [Key Quality Concerns](#key-quality-concerns) for your area.
2. Add or extend YAML + harness tests per [`clients/gtest/README.md`](clients/gtest/README.md).
3. Run smoke/quick locally before pushing.
4. Update this document if you change tiers, CTest, or quarantine policy.

### Choosing the Right Test Type

**List: `Choosing the Right Test Type`**

- **Bug fix** — regression test failing before the fix.
- **GPU numerical BLAS behavior** — integration case in `*_gtest.yaml` + `testing_*.hpp`.
- **Invalid arguments / status codes** — `testing_*_bad_arg` or dedicated small gtest.  These include unit tests.
- **Handle / logging / stride APIs** — auxiliary gtest pattern (see existing `set_get_*` tests).
- **Performance** — `rocblas-bench` with sizes representative of the kernel path; note results in PR. 
- **CTest / CI tier change** — `test_categories.yaml`, `rtest.xml`, and verify `ctest -L`.

## How This Document Is Used

Living strategy artifact for onboarding, PR review, release readiness, and CI improvement planning.
Accurate gaps are preferable to aspirational claims — record what is not gated so “we assumed CI
covered it” happens less often at release time.

## Further reading

- [hipBLASLt testing strategy (sibling example)](../../hipblaslt-TESTING.md) 
- [shared/ctest README — CTest framework architecture and integration guide](../../shared/ctest/README.md)
- [Programmer's Guide — clients layout and testing](docs/how-to/Programmers_Guide.rst)
- [Linux install — building clients, CTest, and sparse checkout](docs/install/Linux_Install_Guide.rst)
- [Windows install — CTest and reference BLAS notes](docs/install/Windows_Install_Guide.rst)
- [Contributing to rocBLAS](.github/CONTRIBUTING.rst)
