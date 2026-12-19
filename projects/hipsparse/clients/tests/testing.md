# hipSPARSE Testing Strategy

**Status:** Draft
**Owner:** @doctorcolinsmith
**Technical Lead:** @ntrost57
**Last Updated:** 2026-12-16

This document describes how hipSPARSE is tested today, which signals actually gate a merge, and where
the gaps are. It follows the ROCm-wide TESTING.md template and is written as a description of the
current state rather than an aspirational one. A gap that is written down is one that can be argued
about and closed.

---

## Component Overview

hipSPARSE is a **SPARSE marshalling library**. It sits between an application and a "worker" sparse
library, marshalling inputs to the backend and results back to the application, and exports a stable
interface that does not change regardless of the chosen backend. It currently supports two backends:

* **HIP backend** → [rocSPARSE](https://github.com/ROCm/rocm-libraries/tree/develop/projects/rocsparse)
  on AMD GPUs (`library/src/amd_detail/`, package `hipsparse`).
* **CUDA backend** → NVIDIA cuSPARSE (`library/src/nvidia_detail/`, package `hipsparse-alt`).

**Where it sits in the ROCm stack:** portability layer above rocSPARSE (and cuSPARSE). It is API-
compatible with cuSPARSE v2, allowing CUDA applications to be ported with minimal code changes.

**Key architectural constraint that shapes testing:** hipSPARSE is thin.
Its job is to translate the hipSPARSE API to the backend correctly, so testing is dominated by
integration tests that call real backend routines on a GPU and validate the marshalled result. The
tested surface differs by backend: the HIP backend compiles and runs additional legacy routines that
the CUDA backend does not, and the CUDA YAML set is versioned per CUDA toolkit (`cuda/12.8/`,
`cuda/13/`).

---

## Development Workflow

What a developer does between making a change and getting it merged.

**1. Build the library with test/benchmark/sample clients (HIP backend, typical):**

```bash
cd projects/hipsparse
# Test matrices (see step 2); in a sparse checkout, run `git sparse-checkout add .dvc` first
dvc pull -R clients/matrices
# -c → BUILD_CLIENTS_TESTS + samples + benchmarks; -d installs distro packages but not googletest
# (install libgtest-dev or gtest-devel first)
./install.sh -dc
# equivalently, modern CMake:
cmake -B build -DHIPSPARSE_BUILD_TESTING=ON -DHIPSPARSE_ENABLE_HIP=ON
cmake --build build --parallel
```

Presets are also available: `cmake --preset default:release`, `debug`, `coverage`, `asan`.
Test binaries land in `build/<release|debug|release-debug>/clients/staging/`.

**2. Provision the test matrices** (functional suites read `.bin` matrices): The 19 SuiteSparse
archives are stored with DVC in `clients/matrices/`, and the `dvc pull` in step 1 fetches them. The
configure step converts them to `.bin`. Without the archives, configure stops with an error unless
`-DALLOW_FETCH_DEPS=ON` is set, which downloads them from SuiteSparse instead. The scripts set it
only for their matrix step: `install.sh` with `--matrices-dir` or `--matrices-dir-install`, and
`rmake.py` with `--matrices-dir`.

> **Note:** If you already have the converted matrices in a folder, pass `--matrices-dir <path_to_matrices>`
> to the install script to reuse them; missing ones are extracted from the pulled archives or downloaded:
>
> ```bash
> ./install.sh -dc --matrices-dir <path_to_matrices>/hipsparse_matrices
> ```
>
> To populate such a folder once (e.g. a shared location outside the build tree), use `--matrices-dir-install`:
>
> ```bash
> ./install.sh --matrices-dir-install <path_to_matrices>/hipsparse_matrices
> ```

**3. Run the tests that match what you touched:**

```bash
cd build/release/clients/staging
# PR scope, exclude known bugs:
HIP_VISIBLE_DEVICES=0 gpu-run ./hipsparse-test --gtest_filter='*checkin*-*known_bug*'
# a single routine:
./hipsparse-test --gtest_filter='*csrmv*-*known_bug*'
```

**4. Add the right kind of test:** See [Choosing the Right Test Type](#choosing-the-right-test-type).

**5. Open the PR targeting `develop`:** The merge gate on the HIP backend is the TheRock CTest
`standard` category (`quick` + `pre_checkin`, excluding `*known_bug*`). Internal Jenkins
`precheckin` still uses the narrower `*checkin*` filter. The CUDA backend has its own Jenkins lane
(`precheckin-cuda.groovy`), not part of TheRock. Until #16158 (2026-12-09) its filter was
`*checkin*csrmv*`, which selects no tests on CUDA (see the note under [Pre-submit / CI
Gates](#pre-submit--ci-gates)).

---

## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose:** validate hardware-independent logic that can be checked without dispatching a compute kernel, e.g., descriptor/handle construction, enum/type
marshalling, and argument validation.

hipSPARSE does not maintain a separate host-only unit-test binary (`clients/unittests/` is a
rocSPARSE-only layout). Kernel and internal-primitive coverage belongs in rocSPARSE's
`rocsparse-unit-test` / `rocsparse-unit-test-device`; hipSPARSE should not copy that compile-in
pattern. Hardware-independent checks live inside the single `hipsparse-test` GoogleTest binary as:

* **Descriptor / bad-argument tests** — plain `TEST()` cases such as
  `clients/tests/test_dnmat_descr.cpp` (`dnmat_descr_bad_arg.*`) validate descriptor create/destroy
  and argument handling without a kernel.
* **`<routine>_bad_arg` cases** — YAML `function: <routine>_bad_arg` dispatches to
  `testing_<routine>_bad_arg`, checking status-code marshalling for invalid inputs.

**Framework:** GoogleTest (an installed copy if `find_package(GTest)` finds one, otherwise a fetched
v1.15.2 or a source tree, per `cmake/hipsparse_gtest.cmake`); `main` at
`clients/tests/hipsparse_gtest_main.cpp`, which defines `GOOGLE_TEST`.

**Location / structure:** per-routine `clients/tests/test_<routine>.cpp` (registration via
`TEST_ROUTINE` / `TEST_ROUTINE_WITH_CONFIG` in `clients/tests/test.hpp`) +
`clients/include/testing_<routine>.hpp` (implementation) + backend-specific YAML under
`clients/tests/rocm/` or `clients/tests/cuda/<ver>/`. At build time
`clients/common/hipsparse_gentest.py` expands the backend's `hipsparse_test.yaml` into
`hipsparse_test.data`, consumed at runtime.

**How to run:** `./hipsparse-test --gtest_filter='*bad_arg*'` runs the argument-validation surface.

**What is NOT covered by unit tests:** numerical correctness of marshalled routines (requires the
backend on a GPU) and anything below the hipSPARSE API in rocSPARSE/cuSPARSE (those libraries own
their own suites; rocSPARSE internals are covered by `projects/rocsparse/clients/unittests/`).

**Coverage expectation:** the long-term ROCm-wide goal is >95% line coverage of hardware-independent
paths, pursued in phases. Because hipSPARSE is a thin marshalling layer, most of its lines are
exercised only when the backend routine actually runs, so measured coverage is dominated by
integration tests. Repo Codecov target is 80% (`codecov.yml`, flag `hipSPARSE`).

---

### Integration Testing Strategy

**Purpose:** validate that the hipSPARSE API correctly marshals to the backend and returns correct
results for ~110 routines across sparse level 1/2/3, conversions, preconditioners, reordering, and
the generic API, by running on a GPU and comparing against a host reference.

Integration tests are overwhelmingly `TEST_P` / `INSTANTIATE_TEST_SUITE_P`, parameterized from the
binary `hipsparse_test.data`. Type dispatch uses `TEST_ROUTINE_WITH_CONFIG`. A few suites use other
GoogleTest styles: a matrix-file `TestWithParam` in `test_csrilusv.cpp`, and a typed suite
`test_spmv_csr_pytorch_compat.cpp` (**HIP backend only**).

**Runtime tiers (YAML `category:` field → GTest suite prefix):**

| Tier | Meaning | Typical use |
|---|---|---|
| `quick` | small, fast cases | local smoke |
| `pre_checkin` | PR / checkin scope | PR merge gate (Jenkins filter `*checkin*`) |
| `nightly` | extended coverage | TheRock nightly `comprehensive` (Linux gfx94X, Windows gfx1151); Math CI (the internal AMD Jenkins) does not schedule `extended.groovy` (`*nightly*`) for hipSPARSE |
| `stress` | instantiated in code but no `stress` cases in YAML today | — |
| `known_bug` | auto-promoted by gentest from a YAML `Known bugs:` rule | excluded from all gating runs |

**Per-routine time budgets (rough guidelines):** each tier has a target maximum wall-clock time for
a *single routine's* cases in that tier. The budget applies to the total time of one routine's cases
at one tier — e.g., `./hipsparse-test --gtest_filter=*quick*csrmv*` should finish in under 1000 ms.

| Tier | Target max time per routine | Example filter |
|---|---|---|
| `quick` | < 1000 ms (1 s) | `--gtest_filter=*quick*csrmv*` |
| `pre_checkin` | < 10000 ms (10 s) | `--gtest_filter=*pre_checkin*csrmv*` |
| `nightly` | < 100000 ms (100 s) | `--gtest_filter=*nightly*csrmv*` |

> These budgets are rough guidelines, not hard limits: actual run time depends on the hardware. They
> exist to keep any one routine from dominating a tier's total run time; when a routine consistently
> and substantially exceeds its budget, that is a signal to trim redundant cases (see the test-size guidance
> below).

> Note: the Jenkins `*checkin*` filter matches the `pre_checkin` tier only; the `quick` tier is
> picked up by TheRock's CTest `standard` category (`quick` + `pre_checkin`), which is the actual PR
> scope. See [Pre-submit / CI Gates](#pre-submit--ci-gates).

**Backend effect on the tested surface:**

| Aspect | HIP / ROCm | CUDA |
|---|---|---|
| YAML root | `clients/tests/rocm/hipsparse_test.yaml` | `cuda/12.8/` (CUDA 12.8) or `cuda/13/` (CUDA 13.x) |
| Extra HIP-only C++ sources | `test_doti`, `test_dotci`, `test_csr2csc`, `test_csrgemm`, `test_csrgeam`, `test_csrmv`, `test_csrmm`, `test_hybmv`, `test_csr2hyb`, `test_hyb2csr`, `test_spmv_csr_pytorch_compat`, … | not compiled |
| CUDA version gate | n/a | 12.8 → `cuda/12.8/`; 13.x → `cuda/13/`; otherwise no test data is generated |
| Jenkins lane | `precheckin.groovy` (`*checkin*`) | `precheckin-cuda.groovy` (`./install.sh -c --cuda`, filter `*checkin*` since #16158; before it, `*checkin*csrmv*` selected no tests) |

**Test data / matrices:** `cmake/ClientMatrices.cmake` converts **19 SuiteSparse** matrices (e.g.
`scircuit`, `nos1`–`nos7`, `amazon0312`, `webbase-1M`) to `.bin`. The `.tar.gz` archives are stored
with DVC in `clients/matrices/` (remote `sparse-matrices`; run
`dvc pull -R projects/hipsparse/clients/matrices`). Only with `ALLOW_FETCH_DEPS=ON` are missing
archives downloaded from SuiteSparse (mirror overridable via `HIPSPARSE_TEST_MIRROR`). Runtime resolution: installed data path `../share/hipsparse/test/` or the
executable directory, and matrices via `--matrices-dir` or `HIPSPARSE_CLIENTS_MATRICES_DIR`.

**What requires GPU hardware:** all numerical-correctness cases.

**What runs without a compute
kernel:** descriptor and `*bad_arg*` cases.

**What runs on PRs:** the CTest `standard` category (`quick` + `pre_checkin`, excluding
`*known_bug*`) on the HIP backend, via TheRock CI (default `standard` test level); the CUDA backend
has a Jenkins `precheckin-cuda.groovy` lane (`*checkin*`). Its earlier `*checkin*csrmv*` filter
selected no tests in the CI records sampled in December 2026; #16158 (2026-12-09) changed it, and
the build for that change ran 33,284 tests with no failures. Which GPUs the HIP-backend run reaches
is in [Supported Configurations](#supported-configurations).

**What runs nightly:** the `comprehensive`
category (adds the `nightly` tier).

**Test-size / coverage guidance:** since hipSPARSE mostly forwards to the backend, exhaustive
numerical sweeps add little over the backend's own suite — prefer marshalling-focused cases (type/
enum coverage, descriptor variants, transpose/index-base combinations) over large size matrices.

---

### Performance and Benchmarking Testing

**Purpose:** detect throughput regressions per routine on a given architecture. Absolute numbers are
not comparable across GFX targets.

| Item | Detail |
|---|---|
| Stack layer | Portability layer above the Core SDK |
| Metrics measured | Time / GFLOP/s / bandwidth per routine (as forwarded to the backend) |
| How benchmarks are run | `hipsparse-bench` from `clients/staging/`, e.g. `./hipsparse-bench -f csrmv --bench-x -M 10 20 30 40` |
| Baseline — stored per architecture | Not stored/aggregated in this repo; comparison is manual. Backend perf regression is tracked outside this repo. Must not be aggregated across GFX |
| Where results are stored | Benchmark output files; no centralized DB in this repo |
| Regression threshold | Not automated in this repo; the backend (rocSPARSE) perf regression is tracked outside this repo |
| Gating approach | Manual in-repo; backend perf regression tracked outside this repo |
| GPU profiling | Not integrated |

**Gating:**

| Gating Level | Status | Notes |
|---|---|---|
| Public CI (TheRock) automated gate | No | No perf gate in this repo's PR or nightly CI |
| Regression tracked outside this repo | Yes (backend) | The HIP backend (rocSPARSE) perf regression is tracked outside this repo |
| Manual review (in-repo) | Yes | `hipsparse-bench` on request |
| Release qualification | Partial | Reviewed before release; not an automated sign-off in this repo |

Because hipSPARSE is a thin marshalling layer, performance is effectively that of the backend;
component-level perf tracking is intentionally light. Backend performance is owned by rocSPARSE /
cuSPARSE, whose perf regression is tracked outside this repo.

---

## Why hipSPARSE is Tested This Way

hipSPARSE owns almost no compute — it marshals to rocSPARSE or cuSPARSE. The failure modes that
matter are marshalling mistakes: wrong enum/type translation, mishandled descriptors, incorrect
status propagation, and API-compatibility drift from cuSPARSE. Those are best caught by running the
real backend routine on a GPU and comparing against a host reference, which is why the strategy is
integration-dominant and the hardware-independent surface is validated by descriptor and `*bad_arg*`
cases inside the same binary.

The backend split is deliberate: the HIP and CUDA backends expose different routine sets, so the YAML
suites are maintained per backend (and per CUDA toolkit version). This keeps each lane honest about
what its backend actually supports rather than pretending to a single unified matrix.

---

## What Good Means for hipSPARSE

This is a proposed bar, not an agreed one. The owners confirm or change it. Until then it records
what this document grades hipSPARSE's testing against. "Where it stands" is the state described in
the rest of this document.

| Row | Proposed bar | Where it stands |
|---|---|---|
| Marshalling correctness | Every routine hipSPARSE exposes runs through the real backend on a GPU and is compared with a host reference; descriptor, enum and type translation and status propagation have `*bad_arg*` and descriptor cases | Partly met: on HIP, the `enum_validation`, `datatype_validation` and `status_handling` pre_checkin suites (#16158) check translation and run in TheRock; they are built only when `HIPSPARSE_ENABLE_HIP` is set, so CUDA checks translation only through YAML `*bad_arg*` cases. The descriptor `TEST()` cases, such as `dnmat_descr_bad_arg.dnmat_descr_float`, match no gating filter and run only in the HIP coverage job |
| Backend parity | Each backend is tested on the routines it supports: HIP on the GPU lanes, CUDA in its own lane for each toolkit version | Partly met: HIP is gated in TheRock; CUDA 12.8 runs only in the Math CI `precheckin-cuda` lane; no CUDA 13.x lane is confirmed |
| CUDA lane integrity | The CUDA lane runs a non-empty selection and fails when a filter selects no tests | Partly met: the lane has selected tests since #16158; nothing fails it when a filter selects none |
| GPU lanes | Every GPU family that ships hipSPARSE has a named lane and tier in [Supported Configurations](#supported-configurations), and each entry is checked against CI job records | Partly met: MI300 and Windows RDNA3 before merge in TheRock; MI100, MI200 and MI350 / MI355 before merge in Math CI only; no RDNA4 lane in Math CI for hipSPARSE |
| Host coverage | Marshalling-layer coverage reported to Codecov under the `hipSPARSE` flag at or above the project target in `codecov.yml` (80%) | Partly met: reported by the Jenkins `codecov.groovy` job only; the number does not measure the rocSPARSE code behind it |
| Sanitizers | A sanitizer lane that completes and can gate a merge | Not met: sampled ASAN nightlies did not finish (runners lost communication, and a 30-minute step budget stopped two hipSPARSE gfx950 shards); no test failure or sanitizer report was recorded, and nothing gates a merge |
| This document | Matches what CI runs, and is refreshed when the lanes change | Partly met: checked against CI job records on 2026-12-16; no refresh cadence is set, and the prose under each table names the sampled runs |

---

## Pre-submit / CI Gates

The presubmit gate is the monorepo **TheRock CI** GitHub Actions workflow
(`.github/workflows/therock-multi-arch-ci.yml`), which runs on every pull request and push to
`develop`. It calls TheRock's reusable multi-arch workflows, which resolve the changed projects
against `.github/repos-config.json` (see
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md)). It builds and
tests the changed projects, plus their direct consumers, and, by default, runs the CTest
**`standard`** category — `quick` + `pre_checkin`, excluding `*known_bug*`
(`clients/tests/test_categories.yaml`) — on the HIP backend. Labels widen the scope per PR:
`test_filter:comprehensive` / `test_filter:full` select a broader level, and `ci:gfx<family>` adds a
GPU family. Since the TheRock bump in #17694, `test:hipsparse` adds this project's tests to a scoped
run. On an unscoped run, where no project scope was computed, those labels are the whole selection.
`ci:no-downstream-test` narrows the run by skipping the direct consumers' tests. See
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md) for the other
labels. Doc-only changes (`*.md`, `docs/*`) skip CI. hipSPARSE consumes rocSPARSE, so a PR that
changes rocSPARSE also tests hipSPARSE.

The default PR run reaches MI300 on Linux and RDNA3 on Windows only. Which GPU families each CI
system reaches is in [Supported Configurations](#supported-configurations).

Internal AMD **Jenkins** (Math CI) pipelines (`.jenkins/`) also exist. The GPUs they cover are set
by Math CI, which replaces the node lists in the `.jenkins/` files. `precheckin.groovy` builds the
HIP backend (`./install.sh -c`) and runs GTest filter `*checkin*` (the `pre_checkin` tier),
`precheckin-cuda.groovy` builds `--cuda` (cuSPARSE) and runs `*checkin*`, `extended.groovy` exists
with filter `*nightly*`, but Math CI does not schedule it for hipSPARSE, and `codecov.groovy` /
`staticanalysis.groovy` cover coverage and format/static analysis. Build dependencies pulled include
`rocSPARSE`, `rocPRIM`, `rocBLAS`, `hipBLASLt`, `hipBLAS-common`. Repo-wide `pre-commit`,
`clang-tidy`, `codeql` apply to all components.

> The CUDA/cuSPARSE backend is validated in its own Jenkins lane (`precheckin-cuda.groovy`); it is
> not part of the default TheRock HIP-backend gate. **Until #16158 its test step passed while
> running zero tests.** Its filter was `*checkin*csrmv*`, which matches nothing on CUDA because the
> `csrmv` test sources are HIP-only, and develop `precheckin-cuda` build #188 selected zero tests.
> #16158 (2026-12-09) changed the filter to `*checkin*`. The Math CI build for that change
> (`precheckin-cuda`, CUDA 12.8) ran 33,284 tests from 72 suites with `*checkin*-*known_bug*`, and
> all passed. Nothing fails the lane when a filter selects no tests, so a wrong filter would again
> pass silently.

### Validation Gates and Ownership

| Validation Area | Required Before Merge | Owner | Notes |
|---|---|---|---|
| Build (HIP backend) | Yes | CI / DevOps | TheRock CI; Jenkins `precheckin` (Math CI) and legacy `static` |
| Build (CUDA backend) | Separate lane | CI / DevOps | Jenkins `precheckin-cuda.groovy` (Math CI); not in the default TheRock gate |
| Unit / descriptor / bad-arg tests | Yes | Component team | YAML `*bad_arg*` cases and the HIP `pre_checkin` translation suites are in CTest `standard`. The descriptor `TEST()` cases match no gating filter and run only in the HIP coverage job |
| Integration tests | Yes | Component team | HIP: `standard` (`quick`+`pre_checkin`); CUDA: the Jenkins lane selected no tests until its filter changed on 2026-12-09, and has run `*checkin*` since; both exclude `*known_bug*` |
| Formatting | Yes | CI / DevOps | Repo-wide `pre-commit` |
| Static analysis | No (informational) | CI / DevOps | `clang-tidy`, `codeql`, Jenkins `staticanalysis.groovy` |
| Code coverage | Codecov status | Component team / CI | The `hipSPARSE` project status in `codecov.yml` fails under the 80% target. Jenkins `codecov.groovy` uploads it. TheRock does not run this status, and `develop` branch protection has not been confirmed to require it. |
| ASAN | Separate lane | CI / DevOps | `asan` preset build + TheRock ASAN workflows; no sanitizer result can gate a merge |
| Shared validation infra | N/A | TheRock team | Shared build/validation infrastructure |
| Release qualification | N/A | Component team + QA + TPM | Readiness and known-gap review |

### PR Test Classification

| Status | Applies to |
|---|---|
| Trusted gate | TheRock CI `standard` category on the HIP backend (changed projects), excluding `*known_bug*` |
| Codecov project status | `hipSPARSE` fails when coverage is under the 80% target in `codecov.yml`. TheRock does not run this status, and `develop` branch protection has not been confirmed to require it. |
| Informational | Nightly `*nightly*` / comprehensive results; the Jenkins CUDA lane (it selected no tests until its filter changed on 2026-12-09) |
| Unstable / flaky | `known_bug`-tagged cases (excluded from gating) |

**Flaky / known-bug policy:** hipSPARSE has no `known_bugs.yaml`. A known bug is declared in the
`Known bugs:` section inside a routine's YAML — a small number of routines carry such rules — and
`hipsparse_gentest.py` moves matching cases into the `known_bug` category. Every gating run excludes
`*known_bug*`. A known-bug tag is not an acceptable permanent state; the absence of per-case ownership and ticket tracking is a process
gap.

---

## Coverage

**Tool:** `lcov` (`-DHIPSPARSE_ENABLE_COVERAGE=ON`, or legacy `-DBUILD_CODE_COVERAGE=ON` /
`install.sh --codecoverage`; requires a Debug or RelWithDebInfo build).

**How to build and run:**

```bash
./install.sh -kc --codecoverage        # RelWithDebInfo + clients + coverage
cd build/release-debug
make coverage_cleanup coverage GTEST_FILTER='*-*known_bug*'
# targets: coverage_analysis -> coverage_output (lcov --capture, strip /opt,/usr, genhtml) -> coverage
```

Output lands in `build/.../lcoverage/` (`main_coverage.info` + HTML). Jenkins `codecov.groovy`
uploads `lcoverage/main_coverage.info` to Codecov with flag `hipSPARSE`.

> Preset caveat: the `coverage` CMake preset sets `HIPSPARSE_BUILD_COVERAGE`, which the build does not
> define. Use `HIPSPARSE_ENABLE_COVERAGE` (or the `install.sh` flag) instead.

**Code coverage vs. test coverage**:
* *Code coverage* = fraction of lines executed by the suite.
* *Test coverage* = fraction of intended functionality exercised (backends, routines, types, enums,
  platforms). A high line-coverage number on the marshalling layer can still leave backend-specific
  behavior and the CUDA lane under-tested. The hipSPARSE number covers only the marshalling layer;
  the rocSPARSE code behind it is measured by rocSPARSE's own flags, so a high hipSPARSE number says
  little about the backend routines.

**Scope:** measured on Linux; Windows coverage is not tracked separately.

**Where the number comes from:** only the Jenkins `codecov.groovy` job (Math CI) produces and
uploads the `hipSPARSE` report, with `lcov` rather than the LLVM source-based coverage that
rocSPARSE and rocALUTION use. No TheRock job uploads this report today.

---

## Nightly Validation

Beyond the PR `standard` category, the nightly validation runs the `comprehensive` category (adds
the `nightly` tier) on the HIP backend via the TheRock nightly workflow
(`therock-multi-arch-ci-nightly.yml`), which lists Linux gfx94X and gfx950 and Windows gfx1151 and
builds gfx125X without testing it. In the nightlies sampled on 2026-12-10, 2026-12-12, 2026-12-14
and 2026-12-15, hipSPARSE ran on Linux gfx94X and Windows gfx1151, not on gfx950. Math CI has no
`extended` job for hipSPARSE, so `extended.groovy` (`*nightly*`) is not run there. Broader CUDA
validation is not part of the per-PR gate (see [Known Gaps Summary](#known-gaps-summary)).

---

## Supported Configurations

**Backends.**

| Configuration | Validation Level | Notes |
|---|---|---|
| Linux + HIP backend (rocSPARSE) | Full | Primary platform, package `hipsparse`; runs on the GPU lanes below |
| Linux + CUDA 12.8 backend (cuSPARSE) | Partial | Package `hipsparse-alt`. Before merge, in Math CI only. The `precheckin-cuda` lane selected no tests until its filter changed on 2026-12-09; the build for that change ran 33,284 tests and all passed |
| Linux + CUDA 13.x backend | None | `cuda/13/` YAML set exists; no CI lane is confirmed |
| Windows + HIP backend | Partial | RDNA3 before merge, Strix Halo after merge; Fortran clients off on Windows |

**GPU lanes (HIP backend).** The table shows the **earliest tier** at which a GPU family runs
hipSPARSE tests in each CI system. Before merge and After merge count only jobs that reached a GPU
and ran the test step, as seen in CI job records sampled in December 2026. The other tiers come from
workflow configuration, and the text below names a sampled run where one exists.

* **Before merge:** this CI system runs it on pull requests by default.
* **After merge:** this CI system runs it on push or in its nightly.
* **Downstream only:** ROCm/TheRock's own CI or the `rockrel` release nightly is configured to run
  it (TheRock's `amdgpu_family_matrix.py` gives the family a nightly test runner); this document
  cites no run record for it. It does not run on this CI system's pull requests or nightly.
* **Only on some PRs:** it runs when a pull-request label selects it, or when a gfx950 presubmit
  run's project scope already includes it. None of the pull requests sampled for these libraries
  (merged 2026-11-25 to 2026-12-15) used the `ci:gfx90a`, `ci:gfx950` or `ci:test:gfx950` label. The
  path override described under gfx950 below turns those presubmit tests on and names hipBLASLt and
  hipSPARSELt, not this project.
* **Never:** this CI system does not run hipSPARSE tests on it. A family that is Never in every
  column is not tested anywhere. A cell marked — means that column runs the family, but not at an
  earlier tier. Where the column does not run the family, the cell says Never.

| Lane | GPU | TheRock CI | Earlier tier from Math CI | Notes |
|---|---|---|---|---|
| Linux gfx94X | MI300 | Before merge | — | The default PR lane |
| Linux gfx950 | MI350 / MI355 | Only on some PRs | Before merge | Needs `ci:gfx950` (or `ci:test:gfx950`), or a gfx950 presubmit run whose project scope already includes this project when the temporary hipBLASLt / hipSPARSELt override is on; the TheRock nightly does not run this project there |
| Linux gfx90a | MI200 | Only on some PRs | Before merge | Needs `ci:gfx90a` in TheRock CI |
| Linux gfx908 | MI100 | Never | Before merge | No GitHub runner exists; Math CI is the only coverage |
| Linux gfx120X | RDNA4 | Downstream only | Never | |
| Linux gfx110X, gfx1151 | RDNA3, Strix Halo | Downstream only | Never | |
| Linux gfx1150 | Strix Point | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1153 | | Downstream only | Never | TheRock's family matrix sets a nightly test runner; no product name recorded here |
| Linux gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Linux gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Windows gfx110X | RDNA3 | Before merge | Never | The only Windows PR lane |
| Windows gfx1151 | Strix Halo | After merge (nightly) | Never | `f64_r` / `f64_c` cases excluded (`exclude_gpu_gfx1151`) |
| Windows gfx120X | RDNA4 | Downstream only | Never | |
| Windows gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Windows gfx1150 | Strix Point | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1153 | | Never | Never | TheRock's family matrix sets no Windows test runner (build only); no product name recorded here |
| Windows gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| gfx117X (Linux and Windows) | | Downstream only | Never | TheRock's own family matrix runs it on TheRock's nightly at the quick level, because of limited resources, and its release builds bypass tests. This repository's nightly does not list it |
| gfx125X (gfx1250) | MI455 | Never | Never | Built on pull requests and in the nightly, not tested: this repository's nightly sets no test runner for it, and TheRock's test configuration excludes gfx125X-dcgpu for these projects (known failures and hangs) |
| ASAN, full (Linux) | MI300 (gfx94X); MI350 / MI355 (gfx950) built only | After merge (nightly) | Never | Instruments host code and the rocSPARSE device code that hipSPARSE calls (`xnack+` objects, run with `HSA_XNACK=1`). Since #17737 the nightly builds the `asan-debug` variant (full ASAN with debug info) for gfx94X and gfx950 only, and runs no gfx950 GPU tests: TheRock's family matrix tests gfx950 only on submodule bumps. Math CI has no ASAN lane (`.jenkins/` has no `asan.groovy`). See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| ASAN, host-only (Linux) | MI200 (gfx90a); other families built only | Only on some PRs | Never | Needs `ci:host-asan` on the pull request. gfx90a is built and tested by default, with no `ci:gfx90a` label. Any other `ci:gfx<family>` label adds that family to the host-ASAN build without testing it. gfx94X and gfx950 list a host-ASAN variant. gfx125X has one too, but TheRock excludes these projects' tests on gfx125X-dcgpu (see the gfx125X row). It does not instrument device kernels. Math CI has no host-only ASAN lane. See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| gfx900 / gfx906 | | Never | Never | Older GCN/CDNA |

The "Earlier tier from Math CI" column comes from Math CI. Its `precheckin(hipsparse)` job ran Test
stages on gfx908, gfx90a, gfx942 and gfx950 for #16158 (merged 2026-12-09), and none on RDNA4; the
rocSPARSE job adds RDNA4. The CUDA lane is a separate job, `precheckin-cuda(hipsparse)`. The node
lists in the `.jenkins/` files are older; Math CI replaces them with its own machine configuration.
A tier that comes only from Math CI would disappear if Math CI stopped running this project. Math CI
has no `extended` job for hipSPARSE, so its Jenkins coverage stops at the precheckin tier.

**gfx950.** TheRock's pull-request CI builds gfx950. A pull request runs hipSPARSE tests there when
it carries `ci:gfx950` or `ci:test:gfx950`; none of the sampled pull requests did. A temporary
override in `.github/workflows/therock-multi-arch-ci.yml` also turns gfx950 Linux presubmit tests on
when a pull request changes `projects/hipblaslt`, `projects/hipsparselt`, `shared/origami` or
`shared/stinkytofu`, and it adds `test:hipblaslt` and/or `test:hipsparselt`. It is the hipBLASLt and
hipSPARSELt trial, to be removed once
[ROCm/TheRock#8985](https://github.com/ROCm/TheRock/issues/8985) lands. Those labels do not name
rocSPARSE, hipSPARSE or rocALUTION, so this project is included only when the run's project scope
already contains it. #17712 (run 49327534542 on 2026-12-14, without `ci:gfx950` or `ci:test:gfx950`)
included it because the diff touched a path that is not a `.github/repos-config.json` prefix, and
the scope fell back to the whole repository. A change limited to `projects/hipblaslt` stays scoped
to hipBLASLt, those labels and their consumers. The code pull requests that changed rocSPARSE,
hipSPARSE or rocALUTION between 2026-11-25 and 2026-12-15 (by UTC merge date) are #16111, #17549,
#16054, #16059, #17395, #17401, #16183, #16158, #17192 and #16658; in the final TheRock run of each,
none ran these tests on gfx950. Docs-only pull requests #17595 and #16712 skip CI, and staging pull
request #16733 is not part of this check. The TheRock nightlies of 2026-12-10, 2026-12-12,
2026-12-14 and 2026-12-15 ran other projects on gfx950. Math CI is what runs hipSPARSE on gfx950
before merge. In the ASAN nightlies before #17737 stopped their gfx950 tests, the hipSPARSE
gfx950 jobs lost the runner during the Test step on 2026-12-15. On 2026-12-12, gfx950 shards 1 and
2 ran `comprehensive` with `HSA_XNACK=1` and passed 9,492 and 10,212
cases with no failure and no AddressSanitizer report, then the 30-minute step timeout stopped them.
The other hipSPARSE jobs that night lost the runner.

**Explicitly not tested / guaranteed:**

- Enabling HIP and CUDA backends simultaneously is unsupported (mutually exclusive)
- CUDA toolkit versions other than 12.8 / 13.x generate no test data
- Multi-GPU validation
- Any family that is Never in every column above, and non-listed gfx targets.

---

## ASAN / TSAN / Sanitizer Coverage

**AddressSanitizer:** `-DHIPSPARSE_ENABLE_ASAN=ON` (legacy `-DBUILD_ADDRESS_SANITIZER=ON`,
`install.sh --address-sanitizer`, or the `asan` preset) builds `hipsparse` and the client libraries
with `-fsanitize=address -shared-libasan`, linking with `lld`. The `asan` preset also enables testing
and forces Fortran off — **ASAN and the Fortran clients are mutually exclusive**. Matrix conversion
(`mtx2csr.exe`) is built with ASAN flags when enabled.

**Status:** the TheRock ASAN workflows are opt-in on PRs (`ci:host-asan`; gfx90a builds and runs its tests by default,
and another family needs its `ci:gfx<family>` label and builds without tests) and run nightly. In
the nightlies of 2026-12-12 and 2026-12-15 the sampled jobs for these libraries did not finish:
runners lost communication during the Test step, and two hipSPARSE gfx950 shards on 2026-12-12 hit
the 30-minute step timeout after passing cases. No test failure or sanitizer report was recorded, so
no sanitizer result can gate a merge yet.

**Lanes:** hipSPARSE has no Jenkins ASAN lane (`.jenkins/` has none). Its ASAN coverage is the two
TheRock workflows in the table above: the host-only presubmit opt-in and the full-ASAN nightly.
hipSPARSE has no kernels; the `xnack+` objects of the full-ASAN nightly are rocSPARSE's, because the
nightly builds the whole stack with ASAN. Device instrumentation applies only to those objects, and
it runs only where XNACK is enabled. A local hipSPARSE ASAN build checks only hipSPARSE's host
code, unless it links a rocSPARSE built with `--address-sanitizer` for an `xnack+` target (for MI350,
`-a gfx950:xnack+`).

**What is explicitly not covered:** TSAN, UBSAN, and MSAN are not wired into hipSPARSE. Device
instrumentation of the rocSPARSE kernels that hipSPARSE calls has the same constraint as in
rocSPARSE: an `xnack+` object run with XNACK enabled (`HSA_XNACK=1`; gfx908 also needs
`amdgpu.noretry=0`). Since #17737 the full-ASAN nightly builds the `asan-debug` variant for gfx94X
and gfx950 only, and runs no gfx950 GPU tests. Before that change, the hipSPARSE gfx950 jobs lost
the runner during the Test step on 2026-12-15. On 2026-12-12, gfx950 shards 1 and 2 ran
`comprehensive` with `HSA_XNACK=1` and passed 9,492 and 10,212 cases with no failure and no AddressSanitizer report, then
the 30-minute step timeout stopped them. The other hipSPARSE jobs that night lost the runner.

---

## Fortran Client Testing

Fortran is **sample-only** — there is no Fortran path in `hipsparse-test`. `HIPSPARSE_ENABLE_FORTRAN`
(default ON on non-Windows, OFF on Windows) builds the `hipsparse_fortran` object library from
`library/src/hipsparse.f90` / `hipsparse_enums.f90` and Fortran example binaries under
`clients/samples/` and `documentation_examples/` (e.g., `example_fortran_csrsv2`,
`example_fortran_spmv`). Fortran samples require the HIP backend and are disabled under ASAN. This is
a build/compile check of the Fortran bindings rather than a correctness test suite.

---

## Choosing the Right Test Type

| Scenario | What to add |
|---|---|
| New descriptor/enum/type marshalling or status path | A `pre_checkin` instantiation, as `test_check_error.cpp` and `test_enum_validation.cpp` have, or a `<routine>_bad_arg` case. A plain descriptor `TEST()` is not selected by the TheRock or Jenkins `*checkin*` filters |
| New or changed marshalled routine | A YAML case in the appropriate backend directory (`rocm/` and/or `cuda/<ver>/`), validated against the host reference |
| cuSPARSE API-compatibility change | Ensure the CUDA-backend YAML covers it; keep parity with the HIP set where the routine exists on both |
| Bug fix | A regression case that fails before the fix; if the defect stays open, add a YAML `Known bugs:` rule |
| New data type / index base / transpose combination | Extend the routine's YAML / config; the parameterized suite picks it up |
| Performance-sensitive change | Run `hipsparse-bench` before/after; note the delta in the PR (backend perf is owned upstream) |

---

## Known Gaps Summary

| Gap | Regression risk | Impact | Mitigation today |
|---|---|---|---|
| No public/TheRock perf regression gate (PR or nightly) in this repo | Low | Low | Backend (rocSPARSE) perf regression is tracked outside this repo; in-repo `hipsparse-bench` for manual checks |
| The CUDA-backend Jenkins lane's test step passed while selecting zero tests (`*checkin*csrmv*` filter; develop `precheckin-cuda` build #188). #16158 changed the filter on 2026-12-09 and the build for that change ran 33,284 tests, but nothing fails the lane when a filter selects none | Medium | High | None. Proposed: fail the step when the GoogleTest XML report has `tests="0"`. Do not rely on `--gtest_fail_if_no_test_selected`, which exists only in GoogleTest 1.17 and later. The CUDA lane links the GoogleTest installed in its image, because `find_package(GTest)` is tried first and the 1.15.2 pin in `cmake/hipsparse_gtest.cmake` is only the fetch fallback. The same guard would fit the HIP-backend `precheckin` lane |
| CUDA-backend coverage beyond that lane is not part of the per-PR gate | Medium | Medium | None. Proposed: a scheduled CUDA lane for the wider suites |
| Several GPU families that ship have no pre-merge lane in TheRock CI: MI355 (a label, or a gfx950 presubmit run whose scope already includes this project), MI200, MI100, Radeon on Linux | High | High | MI300 and Windows RDNA3 are the pre-merge lanes; Math CI adds MI355, MI200 and MI100 (see [Supported Configurations](#supported-configurations)) |
| MI355, MI200 and MI100 pre-merge coverage depends on Math CI; the coverage upload is Jenkins-only too | High | High | None in TheRock CI today; update this document if the Math CI lanes change |
| RDNA2 (gfx103X) and Strix Point (gfx1150) have a nightly test runner in TheRock's own family matrix, and this document cites no run record. Krackan (gfx1152) and RDNA1 (gfx101X) have no test runner. MI455 (gfx1250) has no test lane although the nightly builds it | Medium | High | Compile-only for gfx1250; no test plan yet for a new gfx target |
| Descriptor `TEST()` cases are outside every gating filter | Medium | Medium | They run only in the HIP coverage job, and the translation suites are HIP-only. Proposed: a `pre_checkin` instantiation, as `test_check_error.cpp` has |
| No tracked quarantine list (owner + ticket + expiry) for `known_bug` cases | Low | Low | `*known_bug*` excluded from gating; linkage is ad-hoc |
| `stress` tier instantiated but empty in YAML | Low | Low | No stress cases today |
| Coverage preset flag mismatch (`HIPSPARSE_BUILD_COVERAGE` vs `HIPSPARSE_ENABLE_COVERAGE`) | Low | Low | Use the enable flag / `install.sh` |
| Fortran bindings are compile-checked only, not correctness-tested | Low | Medium | Samples build; no assertion suite |
| The ASAN lane does not run reliably, so no sanitizer result gates a merge | High | High | Nightly ASAN runs are advisory. Sampled jobs ended when the runner lost communication, or, for hipSPARSE gfx950 on 2026-12-12, when a 30-minute step budget stopped a passing `comprehensive` run. The lane has to finish reliably before merges can block on it |
| No TSAN/UBSAN/MSAN | Low | Medium | ASAN only; ASAN excludes Fortran |

---

## Owners and Review Cadence

**Review this document and the described testing strategy when:**
* A new backend, CUDA toolkit version, test tier, or CI lane is added.
* A cuSPARSE API-compatibility change lands.
* A regression escapes to an application consumer or is traced to a marshalling error.
* Before a major release, alongside the known-gap review.

The effectiveness of this testing strategy is measured by the reduction of entries in the Known Gaps Summary table over time.
