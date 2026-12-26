# rocSPARSE Testing Strategy

**Status:** Draft
**Owner:** @doctorcolinsmith
**Technical Lead:** @ntrost57
**Last Updated:** 2026-12-16

This document describes how rocSPARSE is tested today, which signals actually gate a merge, and
where the gaps are. It follows the ROCm-wide TESTING.md template and is written as a description of
the current state rather than an aspirational one. A gap that is written down is one that can be
argued about and closed.

---

## Component Overview

rocSPARSE is the ROCm library of Basic Linear Algebra Subroutines (BLAS) for **sparse** computation,
implemented in HIP and optimized for AMD GPUs. It provides sparse level 1/2/3 routines, sparse
format conversions, preconditioner building blocks, and a set of generic API entry points, and it is
the AMD backend for the portable [hipSPARSE](https://github.com/ROCm/rocm-libraries/tree/develop/projects/hipsparse)
marshalling library.

**Where it sits in the ROCm stack:** Core math SDK. rocSPARSE sits directly on top of the HIP
runtime and toolchain. It optionally depends on **rocBLAS** (`BUILD_WITH_ROCBLAS`, default ON) and
**rocPRIM**, and optionally uses rocTX for tracing (`BUILD_WITH_ROCTX`).

**Key architectural constraint that shapes testing:** almost every rocSPARSE routine dispatches a
GPU kernel and its result is only meaningful on real AMD hardware, so numerical confidence still
comes from device-executed integration tests that compare against a host reference. Internal
building blocks (hidden-visibility primitives, info structs, host-pure utilities) are now also
exercised in isolation by a dedicated unit-test layer under `clients/unittests/`, which compiles
selected library translation units directly into the test binaries.

---

## Development Workflow

What a developer does between making a change and getting it merged.

**1. Build the library with test and benchmark clients:**

```bash
cd projects/rocsparse
# Test matrices; in a sparse checkout, run `git sparse-checkout add .dvc` first
dvc pull -R clients/matrices
# -c builds samples + tests + benchmarks; -d installs distro packages but not googletest
# (install libgtest-dev or gtest-devel first)
./install.sh -dc -a gfx942
# equivalently, out-of-source from this directory:
cmake -B build/release -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DBUILD_CLIENTS_TESTS=ON -DBUILD_CLIENTS_BENCHMARKS=ON
cmake --build build/release --parallel
```

Out-of-source builds land in `build/<release|debug|release-debug>/clients/staging/`.

The functional suites that read `.csr` inputs need the SuiteSparse test matrices. The `.tar.gz` archives are stored with DVC in `clients/matrices/` (remote `sparse-matrices`); after the `dvc pull` above, the build converts them into `build/<release|debug|release-debug>/clients/matrices`. If they're missing, configuration fails unless you configure with `-DALLOW_FETCH_DEPS=ON`, which downloads them from SuiteSparse.

> **Note:** If you already have the converted matrices in a folder, pass `--matrices-dir <path_to_matrix_folder>` to the install script to reuse them on a rebuild. `--matrices-dir` and `--matrices-dir-install` download any missing matrices that aren't pulled with DVC:
>
> ```bash
> ./install.sh -c -a gfx942 --matrices-dir <path_to_matrix_folder>
> ```
>
> To populate such a folder once (e.g., a shared location outside the build tree), use `--matrices-dir-install`:
>
> ```bash
> ./install.sh --matrices-dir-install <path_to_matrix_folder>
> ```

**2. Run the tests that match what you touched:**

| You changed | Run this | Needs a GPU |
|---|---|---|
| Any routine | `./clients/staging/rocsparse-test --gtest_filter='*quick*-*known_bug*'` | Yes |
| A specific routine | `./clients/staging/rocsparse-test --gtest_filter='*csrmv*'` | Yes |
| Something PR-scoped | `./clients/staging/rocsparse-test --gtest_filter='*quick*:*pre_checkin*-*known_bug*'` | Yes |
| Host-pure util / enum / type helper | `ctest -R '^rocsparse-unit-test$'` (or `./clients/staging/rocsparse-unit-test`) | No |
| Internal primitive / kernel / info struct | `ctest -R '^rocsparse-unit-test-device$'`, or `HIP_VISIBLE_DEVICES=0 gpu-run ./clients/staging/rocsparse-unit-test-device` | Yes |
| The PR tier, including both unit binaries | `ctest -L standard` | Yes (the device unit binary needs a GPU; the CPU binary does not) |
| Argument/format validation only | `./clients/staging/rocsparse-test --gtest_filter='*bad_arg*'` | No (bad-arg cases are host-side) |

On the single-GPU container, run through the serializer pinned to device 0:

```bash
HIP_VISIBLE_DEVICES=0 gpu-run ./clients/staging/rocsparse-test --gtest_filter='*quick*-*known_bug*'
```

> rocSPARSE auto-skips large configs with "Insufficient memory" on memory-constrained cards. That is
> the suite's memory guard, not a failure.

**3. Add the right kind of test:** See [Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open the PR targeting `develop`:** The merge gate is the TheRock CTest `standard` category.
That is `quick` + `pre_checkin` on `rocsparse-test` (excluding `*known_bug*`), plus both unit-test
binaries, which are CTest tests labeled `standard`. Internal Jenkins `precheckin` launches both
binaries directly inside `runTestCommand` before the integration filter. Another rocSPARSE team
member reviews and approves.

---

## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose:** validate individual library components in isolation — host-pure utilities, internal
building blocks (primitives, algorithm-selection logic, info structs), and hardware-independent logic
such as argument validation, error-code propagation, and type/format bookkeeping.

rocSPARSE has a dedicated unit-test layer under `clients/unittests/`, kept
deliberately separate from the YAML/Arguments-driven integration suite (`rocsparse-test`). It does
**not** use the `gentest` data pipeline, and it compiles selected library translation units
directly into the test binaries — because `librocsparse` is built with hidden symbol visibility, the
internal (non-exported) symbols under test are not reachable by linking `roc::rocsparse`, so the
`.cpp` files are compiled in without any library source changes. Because it reaches into private
headers/sources under `library/src`, this layer only builds **in-tree** (it is skipped under
`BUILD_CLIENTS_ONLY`). `./install.sh -c` (i.e. `BUILD_CLIENTS_TESTS=ON`) builds both binaries. It is
split into two binaries:

* **`rocsparse-unit-test`** — fast, **GPU-independent** (CPU-only) unit tests with a minimal gtest
  main. Exercises host-pure components (e.g., enum-trait, index-type and data-type utilities, the
  csrmv-adaptive analysis logic). Registered with CTest as `rocsparse-unit-test` and labeled
  `quick`, `standard`, `comprehensive`, and `full`. Run it alone with
  `ctest -R '^rocsparse-unit-test$'` (a bare `-R rocsparse-unit-test` also matches
  `rocsparse-unit-test-device`). `ctest -L <tier>` includes it in that tier. TheRock selects the
  installed entry the same way (`-L <tier>` from `bin/rocsparse/CTestTestfile.cmake`).
* **`rocsparse-unit-test-device`** — **GPU** unit tests that link `hip::device` and launch individual
  library kernels/primitives in isolation, or drive public C-API host paths that need a device
  (e.g., internal scan/find/sort/RLE primitives, collectives, info structs, conversion, preconditioner,
  reordering, generic paths, and host-path level-1/2/3 extras). It must run on a GPU through the
  serializer. Registered with CTest as `rocsparse-unit-test-device` with the `gpu` label plus
  `quick`, `standard`, `comprehensive`, and `full`, so the same `ctest -L <tier>` run includes it.
  gfx1151 uses twin entries (`rocsparse-unit-test_gfx1151`,
  `rocsparse-unit-test-device_gfx1151`) that also carry `ex_gpu_gfx1151`.

In addition, the integration binary `rocsparse-test` carries the hardware-independent cases that are
naturally expressed through its YAML pipeline rather than as standalone units:

* **Bad-argument tests:** routines in the YAML suite have a `testing_<routine>_bad_arg`
  implementation (`clients/testings/testing_<routine>.cpp`) exercised through YAML
  `function: <routine>_bad_arg` entries. These validate null-pointer handling, invalid sizes,
  unsupported types, and status-code propagation, and do not require a kernel launch.
* **Auxiliary API tests:** `clients/tests/test_auxiliary.cpp` (`TEST(auxiliary_pre_checkin, ...)`)
  covers handle create/destroy and descriptor management directly. These are plain `TEST()` cases,
  named `auxiliary_pre_checkin.<name>`. TheRock's `pre_checkin/*` filter matches a `TEST_P` prefix
  and does not match that name, so the TheRock lanes do not run them. Jenkins `*pre_checkin*` does.

**Framework:** GoogleTest (1.11.0 or later, found with `find_package(GTest)` in
`cmake/rocsparse_gtest.cmake`; otherwise built from `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`, or `v1.15.2`
is downloaded with `-DALLOW_FETCH_DEPS=ON`).

**Location / structure:** unit tests live in `clients/unittests/` (`unit_test_*.cpp` +
`rocsparse_unit_test_main.cpp`), with the internal library `.cpp` files under test compiled directly
into the two binaries. This is distinct from the integration suite's three-layer per-routine pattern
(`clients/tests/test_<routine>.yaml` → `test_<routine>.cpp` → `clients/testings/testing_<routine>.cpp`,
expanded by `clients/common/rocsparse_gentest.py` into `rocsparse_test.data`), which drives the
`_bad_arg` and numerical cases.

**How to run:** `ctest -L standard` runs both unit binaries together with the `standard`
integration category (the device binary still needs a GPU). To run one binary,
`ctest -R '^rocsparse-unit-test$'` (or `./clients/staging/rocsparse-unit-test`) is the CPU-only
unit binary, and `ctest -R '^rocsparse-unit-test-device$'` (or
`HIP_VISIBLE_DEVICES=0 gpu-run ./clients/staging/rocsparse-unit-test-device`) is the device unit
binary. The same labels exist for `quick`, `comprehensive`, and `full`. The integration binary's
host-side subset runs via `./clients/staging/rocsparse-test --gtest_filter='*bad_arg*'` (a
device/driver may be initialized, but no compute kernel is launched).

**What is NOT covered by the CPU-only unit binary:** numerical correctness of routines, kernel
selection, and device-side conversions — these require a GPU and are exercised by
`rocsparse-unit-test-device` (unit level) and by the integration suite (end-to-end).

**Coverage expectation:** the long-term ROCm-wide goal is >95% line coverage of hardware-independent
paths; this is not mandated initially and will be pursued in phases. The Codecov `rocSPARSE-unit`
flag is held to 80% (see [Coverage](#coverage)). A useful property of the unit
layer is that library sources compiled into the two binaries are instrumented under
`BUILD_CODE_COVERAGE` (`-Xarch_host -fprofile-instr-generate -fcoverage-mapping`). That instruments
host code only, including internal primitives and the host side of the translation units compiled
into `rocsparse-unit-test-device`. The device kernels themselves are not instrumented. See
[Coverage](#coverage).

---

### Integration Testing Strategy

**Purpose:** validate behavior that requires a real GPU — numerical correctness of every sparse
routine against a host reference, format conversions, and kernel selection across data types, index
types, matrix formats, and problem sizes.

Integration tests are the bulk of rocSPARSE testing: roughly **150+ routines**, each with a
parameterized/typed GoogleTest suite driven by YAML. Cases are typed via
`clients/tests/rocsparse_test_config.hpp` (real/complex, mixed index types) and parameterized with
`TEST_P` + `INSTANTIATE_TEST_CATEGORIES`, so a new data type or index combination inherits the
standard case matrix rather than requiring hand-written variants.

**Runtime tiers (YAML `category:` field → GTest suite prefix):**

| Tier | Meaning | Typical use |
|---|---|---|
| `quick` | small, fast cases | local smoke, PR |
| `pre_checkin` | PR / checkin scope | PR merge gate |
| `nightly` | larger shapes and broader type coverage | nightly |
| `stress` | largest / longest cases | weekly / release |
| `known_bug` | cases exposing a tracked defect | excluded from all gating runs |

**Per-routine time budgets (rough guidelines):** each tier has a target maximum wall-clock time for
a *single routine's* cases in that tier. The budget applies to the total time of one routine's cases
at one tier — e.g., `./rocsparse-test --gtest_filter=*quick/csrmv*` should finish in under 1000 ms.

| Tier | Target max time per routine | Example filter |
|---|---|---|
| `quick` | < 1000 ms (1 s) | `--gtest_filter=*quick/csrmv*` |
| `pre_checkin` | < 10000 ms (10 s) | `--gtest_filter=*pre_checkin/csrmv*` |
| `nightly` | < 100000 ms (100 s) | `--gtest_filter=*nightly/csrmv*` |

> These budgets are rough guidelines, not hard limits: actual runtime depends on the hardware. They
> exist to keep any one routine from dominating a tier's total runtime; when a routine consistently
> and substantially exceeds its budget, that is a signal to trim redundant cases (see the test-size guidance
> below).

**Known gap — no independent third-party reference:** numerical results are checked against an
in-tree host implementation of the same routine, and the unit-test layer exercises components in
isolation. rocSPARSE is not checked against an independent third-party sparse library (for example
cuSPARSE or SciPy) at any tier. A host implementation can be wrong in the same way as the device
kernel, so host/device agreement does not by itself establish numerical correctness. Closing this
gap needs an external reference wired into the YAML pipeline or a dedicated comparison suite.

**Test data / matrices:** functional suites read `.csr` matrices converted from **24 SuiteSparse**
matrices (e.g. `nos1`–`nos7`, `amazon0312`, `webbase-1M`), MD5-verified and converted by
`cmake/ClientMatrices.cmake`. The `.tar.gz` archives are stored with DVC in `clients/matrices/`
(remote `sparse-matrices`; run `dvc pull -R projects/rocsparse/clients/matrices` from the repository
root). Only with
`ALLOW_FETCH_DEPS=ON` are missing archives downloaded from SuiteSparse (mirror overridable via
`ROCSPARSE_TEST_MIRROR`). The runtime matrix
directory is set with `--matrices-dir` or `ROCSPARSE_CLIENTS_MATRICES_DIR`.

**What requires GPU hardware:** all numerical-correctness and conversion cases.

**What runs without a compute kernel:** YAML `*bad_arg*` cases, and the `TEST()` / `TEST_F()` suites
in `test_bfloat16.cpp`, `test_complex_types.cpp` and, except `HandleCreateComputeReady`,
`test_auxiliary.cpp`. `test_atomic_add.cpp` launches a kernel: it is the `_Float16` / `bfloat16`
atomic-add regression test, instantiated as `Float16/` and `BFloat16/`. TheRock's filter selects
none of these suites. Jenkins `precheckin`, `codecov`, `static` and `asan` select them with
`*quick*:*pre_checkin*`.

**Managed-memory (HMM) coverage:** the `csrmv_managed` cases are in `quick` and `pre_checkin`, so
every lane selects them (they skip on a device without managed memory). TheRock's pull-request and
regular nightly lanes set no `HSA_XNACK`, and their gfx94X runners report `xnack-`. The full-ASAN
nightly runs with `HSA_XNACK=1`, but none of its sampled jobs finished. On gfx90a and gfx942, Math CI
(the internal AMD Jenkins) reruns the whole pre-checkin filter with `HSA_XNACK=0` and `HSA_XNACK=1`;
the `HSA_XNACK=1` run is the only finished CI run in which GPU page faults bring managed pages in on
demand. `rtest.xml` also defines a dedicated `hmm` set
(`--gtest_filter=*csrmv_managed*`, run with `HSA_XNACK=1`).

**What runs on PRs:** the CTest `standard` category on changed projects, via TheRock CI (default
`standard` test level; see [Pre-submit / CI Gates](#pre-submit--ci-gates) for the labels). Which
GPUs that runs on is in [Supported Configurations](#supported-configurations). For `rocsparse-test`
that is `quick` + `pre_checkin`, excluding `*known_bug*`. `rocsparse-unit-test` and
`rocsparse-unit-test-device` are included because those CTest tests are labeled `standard`.

**What runs nightly:** the `comprehensive` category (adds the `nightly` tier) via the TheRock
nightly workflows; the Jenkins `extended.groovy` mirrors this with `*nightly*` (timeout ~600 min),
but it does not complete in practice (see below).

**What runs at release / on demand:** `full` category (adds the `stress` tier), and the emulation
`smoke`/`regression`/`extended` YAML subsets driven through `rtest.py`.

**Test-size / coverage guidance:** choose a small set of representative sizes over exhaustive
numerical variants — the typed/parameterized suites already sweep type and index combinations, so
adding many near-duplicate sizes increases run time without adding meaningful coverage. Large configurations
are intentionally guarded and skipped with "Insufficient memory" on small cards.

---

### Performance and Benchmarking Testing

**Purpose:** detect throughput/bandwidth regressions per routine on a given architecture. Absolute
numbers are not comparable across GFX targets.

| Item | Detail |
|---|---|
| Stack layer | Core SDK (sparse BLAS primitive) |
| Metrics measured | Time, GFLOP/s, and memory bandwidth per routine |
| How benchmarks are run | `rocsparse-bench` from `clients/staging/`, e.g. `./rocsparse-bench -f csrmv --bench-x -M 10 20 30 40` (command-line expansion sweeps option lists) |
| Baseline — stored per architecture | Not stored/aggregated in this repo (manual comparison); perf regression is tracked outside this repo. Results must not be aggregated across GFX |
| Where results are stored | JSON by default (`a.json`); optional YAML export; optional `rocsparse_bench_memstat.json` with memstat |
| Regression threshold | In-repo: `scripts/rocsparse-bench-regression.py` compares JSON runs with a `--tol` (default 2%); not wired into public CI. Perf regression is tracked outside this repo |
| Gating approach | Manual in-repo; perf regression tracked outside this repo |
| GPU profiling | Not integrated into the benchmark flow |

**Gating:**

| Gating Level | Status | Notes |
|---|---|---|
| Public CI (TheRock) automated gate | No | No perf gate in this repo's PR or nightly CI |
| Regression tracked outside this repo | Yes | Perf regression is tracked outside this repo |
| Manual review (in-repo) | Yes | `rocsparse-bench-regression.py` compares runs on request |
| Release qualification | Partial | Performance reviewed before release; not an automated sign-off in this repo |

**Known gaps:** no per-architecture baseline or automated regression threshold in this repo /
TheRock CI. Perf regression is tracked outside this repo; the gap here is that this coverage is not
visible or reproducible from this repository.

---

## Why rocSPARSE is Tested This Way

rocSPARSE owns its kernels, but nearly all numerical behavior is only observable on real AMD
hardware, so the strategy is still integration-dominant: a large YAML-driven GoogleTest suite runs
each routine on-device and validates against a host reference. The hardware-independent surface
(argument validation, handle/descriptor lifecycle, auxiliary API) is exercised by the `*bad_arg*`
and auxiliary cases inside that integration binary. Alongside this, a dedicated unit-test layer
(`clients/unittests/`) tests individual components in isolation: a fast CPU-only
`rocsparse-unit-test` for host-pure logic and a `rocsparse-unit-test-device` that launches
single kernels/primitives (or public C-API host paths) on the GPU, reaching internal code that the
end-to-end suite exercises only indirectly.

The tier system (`quick` → `stress`) is a sampling strategy over a large combinatorial space (routine
× data type × index type × matrix format × size); exhaustive coverage is not achievable, so the tiers
trade breadth for time-to-signal. Typed/parameterized suites keep the matrix maintainable: adding a
type or index combination extends coverage without new hand-written cases.

---

## What Good Means for rocSPARSE

This is a proposed bar, not an agreed one. The owners confirm or change it. Until then it records
what this document grades rocSPARSE's testing against, so that "how good is it" has an answer in
this file. "Where it stands" is the state described in the rest of this document.

| Row | Proposed bar | Where it stands |
|---|---|---|
| Correctness oracle | Every public routine's result is checked on the device against a reference, and the reference is independent of the code under test where one exists | Partly met: device results are checked against an in-tree host reference; no independent third-party reference (see [Known Gaps Summary](#known-gaps-summary)) |
| Problem space | Each tier documents the slice of the problem space it samples, and a new combination is added by extending the typed or YAML suite at the tier that should own it | Not assessed: this document does not check what each tier samples |
| GPU lanes | Every GPU family that ships rocSPARSE has a named lane and tier in [Supported Configurations](#supported-configurations), and each entry is checked against CI job records | Partly met: MI300 and Windows RDNA3 before merge in TheRock; MI100, MI200, MI350 / MI355 and RDNA4 before merge in Math CI only; some families have no lane |
| Host coverage | Two numbers reported to Codecov, each at or above the project target in `codecov.yml` (80%): the unit tests alone (flag `rocSPARSE-unit`) and the union of the unit and integration tests (flag `rocSPARSE`) | Partly met: both numbers are reported, but only by the Jenkins `codecov.groovy` job; no TheRock job uploads them |
| Sanitizers | A sanitizer lane that completes and can gate a merge | Not met: sampled ASAN nightlies did not finish (runners lost communication, and a 30-minute step budget stopped two hipSPARSE gfx950 shards); no test failure or sanitizer report was recorded, and nothing gates a merge |
| This document | Matches what CI runs, and is refreshed when the lanes change | Partly met: checked against CI job records on 2026-12-16; no refresh cadence is set, and the prose under each table names the sampled runs |

---

## Pre-submit / CI Gates

The presubmit gate is the monorepo **TheRock CI** GitHub Actions workflow
(`.github/workflows/therock-multi-arch-ci.yml`), which runs on every pull request and push to
`develop`. It calls TheRock's reusable multi-arch workflows, which resolve the changed projects
against `.github/repos-config.json` (see
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md)). It builds and
tests the projects whose files changed, plus their direct consumers, and, by default, runs the CTest
**`standard`** category. For `rocsparse-test` that is `quick` + `pre_checkin`, excluding
`*known_bug*` (see `clients/tests/test_categories.yaml`). Those GTest patterns apply only to
`rocsparse-test`. `rocsparse-unit-test` and `rocsparse-unit-test-device` are separate CTest tests
labeled `quick`, `standard`, `comprehensive`, and `full` (`clients/unittests/CMakeLists.txt`), so
`ctest -L standard` runs them with that category. TheRock selects them from the installed
`bin/rocsparse/CTestTestfile.cmake` with `-L <tier>`; gfx1151 also selects the `*_gfx1151` entries
with `-L ex_gpu_gfx1151`. Labels widen the scope per PR: `test_filter:comprehensive` /
`test_filter:full` select a broader level, and `ci:gfx<family>` adds a GPU family. Since the TheRock
bump in #17694, `test:rocsparse` adds this project's tests to a scoped run. On an unscoped run,
where no project scope was computed, those labels are the whole selection. `ci:no-downstream-test`
narrows the run by skipping the direct consumers' tests. See
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md) for the other
labels. Doc-only changes (`*.md`, `docs/*`) skip CI. A rocSPARSE change also tests its direct
consumers, for example hipSPARSE. Broader tiers run in the TheRock nightly workflow
(`therock-multi-arch-ci-nightly.yml`) and the dedicated ASAN workflows
(`therock-multi-arch-ci-asan*.yml`). Repo-wide quality workflows (`pre-commit`, `clang-tidy`,
`codeql`) apply to all components.

Which GPU families each of these runs reaches is in [Supported
Configurations](#supported-configurations). The default PR run reaches MI300 on Linux and RDNA3 on
Windows only.

Internal AMD **Jenkins** (Math CI) pipelines (`.jenkins/`) also exist. The GPUs they cover are set
by the Math CI machine configuration, not by this repository. The pipelines mirror the same GTest
filters: `precheckin.groovy` calls `runTestCommand`, which launches `rocsparse-unit-test` and
`rocsparse-unit-test-device` directly (not via `ctest -L`) and then runs `*quick*:*pre_checkin*` on
`rocsparse-test`. `extended.groovy` runs `*nightly*`. `asan.groovy` runs `*quick*:*pre_checkin*`
under AddressSanitizer on the integration binary only; it does not run the unit-test binaries.
`codecov.groovy` launches both unit binaries before `make coverage`, then uploads coverage. All
Jenkins `rocsparse-test` filters exclude `*known_bug*`. The device unit binary is part of
`precheckin`'s `runTestCommand`. It is not invoked by `asan`.

### Validation Gates and Ownership

| Validation Area | Required Before Merge | Owner | Notes |
|---|---|---|---|
| Build (Linux; changed projects) | Yes | CI / DevOps | TheRock CI; Jenkins `precheckin` (Math CI) and legacy `static`/`debug` |
| Dedicated unit tests (`rocsparse-unit-test*`) | Yes | Component team | Both binaries are CTest tests labeled `quick` / `standard` / `comprehensive` / `full`, so TheRock `ctest -L standard` runs them. Jenkins `precheckin` also launches both inside `runTestCommand`. |
| Bad-arg / auxiliary tests | Yes | Component team | YAML `*bad_arg*` cases are in CTest `standard`. The suites in `test_auxiliary.cpp`, `test_bfloat16.cpp`, `test_complex_types.cpp` and `test_atomic_add.cpp` have no `pre_checkin/` prefix, so TheRock's filter selects none of them. Jenkins `precheckin`, `codecov`, `static` and `asan` select them with `*quick*:*pre_checkin*` |
| Integration tests | Yes | Component team | `standard` category, excluding `*known_bug*` |
| Formatting | Yes | CI / DevOps | Repo-wide `pre-commit` |
| Static analysis | Yes | CI / DevOps | `clang-format`, `clang-tidy`, `codeql`, Jenkins `staticanalysis.groovy` |
| ASAN | Separate lane | CI / DevOps | Dedicated TheRock ASAN workflows (multi-arch / nightly) + Jenkins `asan.groovy`; no sanitizer result can gate a merge |
| Code coverage | Codecov status | Component team / CI | `rocSPARSE` and `rocSPARSE-unit` project statuses fail under the 80% target in `codecov.yml`. Jenkins `codecov.groovy`. TheRock does not run this status. |
| Shared validation infra | N/A | TheRock team | Shared build/validation infrastructure |
| Release qualification | N/A | Component team + QA + TPM | Readiness and known-gap review |

**Build command pattern (Jenkins pre-checkin):** unless the node's matrices cache is complete,
Jenkins first runs `dvc pull -R projects/rocsparse/clients/matrices` (`pullMatricesCommand` in
`.jenkins/common.groovy`).

```bash
./install.sh --matrices-dir-install ${JENKINS_HOME_DIR}/rocsparse_matrices \
  && ./install.sh -c -a $gfx_arch --matrices-dir ${JENKINS_HOME_DIR}/rocsparse_matrices
```

### PR Test Classification

| Status | Applies to |
|---|---|
| Trusted gate | TheRock CI `standard` category on changed projects: `quick`+`pre_checkin` on `rocsparse-test` (excluding `*known_bug*`) and both unit-test binaries via their `standard` CTest label. Jenkins `precheckin` launches both unit binaries directly |
| Codecov project status | `rocSPARSE` and `rocSPARSE-unit` fail when coverage is under the 80% target in `codecov.yml`. TheRock does not run this status. It is not a required check on PRs today. This is a known gap; making it required would apply to all libraries. |
| Informational | Unit-test failures inside `coverage_analysis` (ignored so the upload continues); nightly `*nightly*` / comprehensive results; ASAN lane |
| Unstable / flaky | `known_bug`-tagged cases (excluded from gating) |

**Flaky / known-bug policy:** rocSPARSE has no `known_bugs.yaml`. A case that exposes a tracked
defect is tagged `category: known_bug` (either directly in the routine's YAML or reassigned by
`rocsparse_gentest.py` from a `Known bugs` note in `rocsparse_common.yaml`), and every gating run
excludes `*known_bug*`. This keeps known failures out of blocking runs but does not create an
owner or ticket per case — a tracked quarantine list with expiry remains a gap (see
[Known Gaps](#known-gaps-summary)). A known-bug tag is not an acceptable permanent state.

---

## Coverage

**Tool:** LLVM source-based coverage on host code (`-Xarch_host -fprofile-instr-generate -fcoverage-mapping`), enabled with
`-DBUILD_CODE_COVERAGE=ON` (via `install.sh --codecoverage`, which requires a Debug `-g` or
RelWithDebInfo `-k` build). `lcov`/`gcovr` are explicitly not used because they do not work with LLVM
coverage.

**How to build and run:**

```bash
./install.sh -kc --codecoverage -a gfx942
cd build/release-debug
make coverage_cleanup coverage GTEST_FILTER='*quick*:*pre_checkin*-*known_bug*'
# targets: coverage_analysis -> coverage (llvm-profdata merge -> llvm-cov export lcov -> filter -> normalize SF paths -> genhtml)
```

The report is generated under `coverage-report/`, with exclusions applied by
`scripts/filter_lcov_exclusions.py`. The `coverage_analysis` target also runs
`rocsparse-unit-test` and `rocsparse-unit-test-device` on a best-effort basis; test failures are ignored (`|| true`) so they
do not abort the coverage run. Both binaries are passed as extra `llvm-cov` `-object`s, to
attribute coverage to library translation units compiled into the test executables. `make coverage`
also writes `coverage-report/coverage-upload.info`. It has the same records as `coverage.info`,
with each `SF:` path rewritten by `scripts/merge_coverage_info.py` so it starts at
`projects/rocsparse/`. Summaries are recomputed from those records, and `TN:` lines are dropped.
`coverage.info` keeps absolute paths so `genhtml` can still open the sources.

`make coverage_split` (run after `make coverage`) does not rerun any test. It merges the unit-test
profiles (`rocsparse-unit-test` and `rocsparse-unit-test-device`) and the `rocsparse-test` profiles
separately and writes `coverage-report/coverage-unit.info` and
`coverage-report/coverage-integration.info`, plus path-normalized
`coverage-unit-upload.info` and `coverage-integration-upload.info`.
`coverage-integration.info` keeps absolute paths for a local look and is not uploaded.
`coverage-integration-upload.info` is the path-normalized copy.
`make coverage_cleanup` deletes the profiles of a previous run.

Each coverage node archives `coverage-upload.info` and `coverage-unit-upload.info` and does not
upload them. The rocJenkins postprocess stage runs `merge_coverage_info.py` on the archived copies
and uploads one report per flag. The `rocSPARSE` flag is the union of the full reports. The
`rocSPARSE-unit` flag is the union of the unit reports, and it is sent only when every node
produced one. The stage fails when fewer full reports arrive than nodes were scheduled, so one
arch cannot stand in for the union. `codecov.groovy` pins `@Library('rocJenkins@pong')`, and the
upload requires that library's `rocProject.postprocess`. Which arches run is set in rocJenkins
(PR 122 schedules gfx950 and gfx1201), not in this repository. If that stage does not upload,
the carried-forward number stays.

The flag rules are in the root [`codecov.yml`](../../../../codecov.yml). `rocSPARSE` and
`rocSPARSE-unit` carry forward, and each has a project status with an 80% target. Codecov reports a
failure when either flag is under 80%. TheRock does not run these statuses. Branch protection on
`develop` has not been confirmed to require them.

**Code coverage vs. test coverage**:
* *Code coverage* = fraction of lines executed (e.g. 700 of 1,000 → 70%).
* *Test coverage* = fraction of intended functionality exercised (types, index types, formats, sizes,
  platforms). Host-side instrumentation of `rocsparse-test` still misses most device kernels.
  `rocsparse-unit-test-device` is instrumented under `BUILD_CODE_COVERAGE` with `-Xarch_host` and
  compiles library device sources directly in. Host code in those translation units emits LLVM
  profile data; the device kernels do not. Inventory is incomplete
  (not every kernel is unit-tested) and a coverage run still sees only one wavefront size (see
  below).

**Wavefront-size gap:** host code that branches on the wavefront size (32 or 64) only records the
side that machine executed, and many routines dispatch to different kernels on that branch.
`llvm-cov export` needs the binaries from the machine that produced the profiles, so the exported
lcov is what can be combined. The CI upload is that union. From `projects/rocsparse/`, the same
merge can be run locally, with `wave64/` and `wave32/` standing for two `coverage-report/`
directories:

```bash
python3 scripts/merge_coverage_info.py \
  -o coverage-merged.info \
  wave64/coverage-upload.info wave32/coverage-upload.info
```

A line counts as hit when any input report hit it. `BRDA` ids are positional. They match when both
reports come from the same sources and the same build configuration; when the ids on a line differ,
that line's branch records are dropped and the script warns. Line records are kept. The drop
applies to later inputs in that same run. The written file does not record it, so running the
merge again on the output can add branch records for that line. `--strict` exits non-zero when any
line was dropped, and the Jenkins upload uses it, so a mismatch fails the job instead of counting
the line as a full hit. Use the same command on `coverage-unit-upload.info` for the
`rocSPARSE-unit` flag. `python3 -m unittest discover -s projects/rocsparse/scripts -p test_merge_coverage_info.py`
runs the script tests, and pre-commit runs them when the script changes. Two Codecov uploads of the same flag are not this merge. Codecov would pair `BRDA` ids
across uploads, and those ids are positions, not stable branch names. The rewritten `SF:` paths
are what the union keys on, and they give the upload a repo-relative path. The 80% targets on
`rocSPARSE` and `rocSPARSE-unit` apply to the uploaded union.

**Scope:** measured on Linux; Windows coverage is not tracked separately.

**Where the number comes from:** only the Jenkins `codecov.groovy` job (Math CI) produces and
uploads the `rocSPARSE` and `rocSPARSE-unit` reports. No TheRock job uploads this report today.

---

## Nightly Validation

Beyond PR validation (the `standard` category), the TheRock nightly workflow
(`therock-multi-arch-ci-nightly.yml`) runs the `comprehensive` category; the Jenkins
`extended.groovy` mirrors this, but it does not complete (see below). The nightly workflow adds:

* The `nightly` tier — larger shapes and broader type/format coverage (Jenkins `extended.groovy`
  timeout ~600 min).
* Architectures beyond the PR runners: Windows gfx1151. In the TheRock nightlies sampled on
  2026-12-10, 2026-12-12, 2026-12-14 and 2026-12-15, rocSPARSE ran on Linux gfx94X (the default PR
  lane) and Windows gfx1151. The workflow also lists gfx950, but those runs tested other projects.
  gfx125X (MI455) is built but not tested, because the nightly sets no test runner for it. A
  dedicated ASAN lane runs in `therock-multi-arch-ci-asan-nightly.yml`.
* Emulation subsets (`smoke`, `regression`, `extended`) via `rtest.py --emulation`, reading
  `rocsparse_smoke.yaml`, `rocsparse_regression.yaml`, and `rocsparse_extended.yaml`.

**Jenkins `extended.groovy` does not complete.** Math CI runs it for rocSPARSE on `develop`;
hipSPARSE and rocALUTION have no such job. Six builds ran, on 2026-11-25, 2026-12-09, 2026-12-10,
2026-12-11, 2026-12-12 and 2026-12-14 (none from 2026-11-26 to 2026-12-08). The Test stages on
gfx942, gfx950 and gfx12 (RDNA4) passed every time. Every build still ended ABORTED, because the
gfx90a or gfx908 compile stage was aborted after about 12,000 s (once the gfx908 Docker stage
failed). gfx90a reached its Test stage in one build (2026-12-10) and gfx908 in one (2026-12-11).
This job is the only nightly run of these tests on gfx950 and RDNA4 in the records sampled (the
ASAN nightly runs no gfx950 tests since #17737); the TheRock nightly runs gfx94X and Windows gfx1151 (see [Known Gaps
Summary](#known-gaps-summary)).

---

## Supported Configurations

`DEFAULT_GPU_TARGETS` in the root `CMakeLists.txt` is the **compile** list (when
`rocm_check_target_ids` succeeds, it includes gfx803 through gfx1250, including the gfx1030, gfx110x, and
gfx1200 families). The table below is about **CI validation** — it is not the compile list.

The table shows where the tests run, by the **earliest tier** at which a GPU family runs rocSPARSE
tests in each CI system. Before merge and After merge count only jobs that reached a GPU and ran the
test step, as seen in CI job records sampled in December 2026. The other tiers come from workflow
configuration, and the text below names a sampled run where one exists.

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
* **Never:** this CI system does not run rocSPARSE tests on it. A family that is Never in every
  column is not tested anywhere. A cell marked — means that column runs the family, but not at an
  earlier tier. Where the column does not run the family, the cell says Never.

| Lane | GPU | TheRock CI | Earlier tier from Math CI | Notes |
|---|---|---|---|---|
| Linux gfx94X | MI300 | Before merge | — | The default PR lane |
| Linux gfx950 | MI350 / MI355 | Only on some PRs | Before merge | Needs `ci:gfx950` (or `ci:test:gfx950`), or a gfx950 presubmit run whose project scope already includes this project when the temporary hipBLASLt / hipSPARSELt override is on; the TheRock nightly does not run this project there |
| Linux gfx90a | MI200 | Only on some PRs | Before merge | Needs `ci:gfx90a` in TheRock CI |
| Linux gfx908 | MI100 | Never | Before merge | No GitHub runner exists; Math CI is the only coverage |
| Linux gfx120X (gfx1201) | RDNA4 | Downstream only | Before merge | |
| Linux gfx110X, gfx1151 | RDNA3, Strix Halo | Downstream only | Never | |
| Linux gfx1150 | Strix Point | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1153 | | Downstream only | Never | TheRock's family matrix sets a nightly test runner; no product name recorded here |
| Linux gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Linux gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Windows gfx110X | RDNA3 | Before merge | Never | The only Windows PR lane |
| Windows gfx1151 | Strix Halo | After merge (nightly) | Never | `f64_r` / `f64_c` cases excluded (`exclude_gpu_gfx1151`). Thirteen YAML groups set `skip_hardware: gfx1151` across the suite. Ten are `nightly` and drop cases from this `comprehensive` lane; the two SpSM groups are `stress` only, and the `pre_checkin` group in `test_spgemm_bsr.yaml` is `f64_c` only, which `exclude_gpu_gfx1151` already removes. The APU reports shared system memory as device memory, so the memory guard passes cases that `hipMalloc` cannot reliably allocate |
| Windows gfx120X | RDNA4 | Downstream only | Never | |
| Windows gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Windows gfx1150 | Strix Point | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1153 | | Never | Never | TheRock's family matrix sets no Windows test runner (build only); no product name recorded here |
| Windows gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| gfx117X (Linux and Windows) | | Downstream only | Never | TheRock's own family matrix runs it on TheRock's nightly at the quick level, because of limited resources, and its release builds bypass tests. This repository's nightly does not list it |
| gfx125X (gfx1250) | MI455 | Never | Never | Built on pull requests and in the nightly, not tested: this repository's nightly sets no test runner for it, and TheRock's test configuration excludes gfx125X-dcgpu for these projects (known failures and hangs) |
| ASAN, full (Linux) | MI300 (gfx94X); MI350 / MI355 (gfx950) built only | After merge (nightly) | Never | Instruments host and device code (`xnack+` objects, run with `HSA_XNACK=1`). Since #17737 the nightly builds the `asan-debug` variant (full ASAN with debug info) for gfx94X and gfx950 only, and runs no gfx950 GPU tests: TheRock's family matrix tests gfx950 only on submodule bumps. `.jenkins/asan.groovy` runs `*quick*:*pre_checkin*`, and this table cites no Math CI ASAN job that reached Test. See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| ASAN, host-only (Linux) | MI200 (gfx90a); other families built only | Only on some PRs | Never | Needs `ci:host-asan` on the pull request. gfx90a is built and tested by default, with no `ci:gfx90a` label. Any other `ci:gfx<family>` label adds that family to the host-ASAN build without testing it. gfx94X and gfx950 list a host-ASAN variant. gfx125X has one too, but TheRock excludes these projects' tests on gfx125X-dcgpu (see the gfx125X row). It does not instrument device kernels. Math CI has no host-only ASAN lane. See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| gfx900 / gfx906 | | Never | Never | Older GCN/CDNA |

The "Earlier tier from Math CI" column comes from Math CI. Its `precheckin(rocsparse)` job ran Test
stages on gfx908, gfx90a, gfx942, gfx950 and gfx12 (RDNA4) for #17401 (merged 2026-12-09). The node
lists in the `.jenkins/` files are older; Math CI replaces them with its own machine configuration.
A tier that comes only from Math CI would disappear if Math CI stopped running this project.

**gfx950.** TheRock's pull-request CI builds gfx950. A pull request runs rocSPARSE tests there when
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
2026-12-14 and 2026-12-15 ran other projects on gfx950. Math CI is what runs rocSPARSE on gfx950
before merge, and its `extended` job reaches the Test stage there. In the ASAN nightlies of
2026-12-12 and 2026-12-15, before #17737 stopped their gfx950 tests, no rocSPARSE job finished: each ended when the self-hosted runner lost
communication during the Test step. No test failure or sanitizer report was recorded.

**Explicitly not tested / guaranteed:**

- Non-listed gfx targets
- Any family that is Never in every column above.
- gfx1250: it is in `DEFAULT_GPU_TARGETS` and the nightly builds it, but no CI system runs rocSPARSE
  tests on it.

Note that Linux and Windows cover different sets of GPUs. Windows RDNA3 (gfx110X) is the only
pre-merge Windows lane, and Linux has no pre-merge Radeon lane in TheRock CI (RDNA4 runs before
merge only in Math CI). Configurations are guarded at runtime by the "Insufficient memory" skip on
small cards.

---

## ASAN / TSAN / Sanitizer Coverage

**AddressSanitizer:** `-DBUILD_ADDRESS_SANITIZER=ON` (`install.sh --address-sanitizer`) builds with
`-fsanitize=address -shared-libasan`, links with `lld`, defines `ROCSPARSE_WITH_ASAN`, and depends
on `hip-runtime-amd-asan`. With no `-a` / `GPU_TARGETS`, the ASAN build defaults to `gfx908:xnack+`,
`gfx90a:xnack+` and `gfx942:xnack+`; an explicit `GPU_TARGETS` replaces that list. Device
instrumentation needs an `xnack+` target and XNACK enabled at run time (`HSA_XNACK=1`; on gfx908 /
MI100 the node also needs the `amdgpu.noretry=0` kernel parameter, which `HSA_XNACK=1` alone does
not replace), so a target without `xnack+` (for example `-a gfx950`) builds uninstrumented device
code. To build what the nightly builds for MI350, use `-a gfx950:xnack+`. The Fortran clients are forced off.
Since #17737 the nightly builds the `asan-debug` variant (full ASAN with debug info) for gfx94X and
gfx950 only, and runs no gfx950 GPU tests: TheRock's family matrix tests gfx950 only on submodule
bumps. In the ASAN nightlies of 2026-12-12 and 2026-12-15, no rocSPARSE job finished: each ended
when the self-hosted runner lost communication during the Test step. No test failure or sanitizer
report was recorded. A finished run would catch host and (xnack+) device memory errors:
out-of-bounds and use-after-free. The PR opt-in (`ci:host-asan`) covers host code only, per the
repo's `docs/ci_behavior_manipulation.md`.

**Runtime (Jenkins `asan.groovy`):** `ASAN_OPTIONS=detect_leaks=1`,
`LSAN_OPTIONS=suppressions=suppr.txt` (suppresses leaks in `libhsa-runtime64`, `libamd_comgr`,
`libamdhip64`, and `libhsakmt`), and `ASAN_SYMBOLIZER_PATH=/opt/rocm/llvm/bin/llvm-symbolizer`. The
ASAN lane runs `*quick*:*pre_checkin*`. `asan.groovy` calls `./install.sh -c --address-sanitizer`
with no `-a`, so the build is the `xnack+` default list above, and `runTestWithSanitizerCommand`
does not set `HSA_XNACK=1`. Those objects load only with XNACK enabled, so this lane runs GPU tests
only on nodes where XNACK is on by default. Setting `HSA_XNACK=1` there is the fix on gfx90a and
gfx942. gfx908 (MI100) needs more: `HSA_XNACK=1` alone does not enable XNACK there, and the node's
kernel also needs `amdgpu.noretry=0`.

**Status:** the TheRock ASAN workflows are opt-in on PRs (`ci:host-asan`; gfx90a builds and runs its tests by default,
and another family needs its `ci:gfx<family>` label and builds without tests) and run nightly. In
the nightlies of 2026-12-12 and 2026-12-15 the sampled jobs for these libraries did not finish:
runners lost communication during the Test step, and two hipSPARSE gfx950 shards on 2026-12-12 hit
the 30-minute step timeout after passing cases. No test failure or sanitizer report was recorded, so
no sanitizer result can gate a merge yet. Making one ASAN lane run reliably is the precondition for
blocking merges on it (see [Known Gaps Summary](#known-gaps-summary)).

**What is explicitly not covered:** TSAN, UBSAN, and MSAN are not wired into rocSPARSE; non-xnack
device configurations are not ASAN-covered.

---

## Choosing the Right Test Type

| Scenario | What to add |
|---|---|
| New host-pure utility or internal building block (no GPU) | A unit test in `clients/unittests/` built into `rocsparse-unit-test`; compile the internal `.cpp` under test directly into the binary |
| New internal kernel/primitive / info struct to test in isolation | A unit test built into `rocsparse-unit-test-device` (runs on GPU via the serializer) |
| New public C-API host-path coverage that needs a device but not a YAML matrix | A unit test in `rocsparse-unit-test-device` that links `roc::rocsparse` (no compile-in TU) |
| New argument/format validation or status-code path | A `testing_<routine>_bad_arg` case (host-side, no kernel) |
| New or changed on-device routine behavior | A YAML case in `test_<routine>.yaml` at the appropriate tier, validated against the host reference |
| New data type or index type | Extend the typed config (`rocsparse_test_config*`); the parameterized suite picks up the combinations |
| Bug fix | A regression case that fails before the fix; if it exposes a still-open defect, tag `category: known_bug` with a tracking issue |
| Performance-sensitive change | Run `rocsparse-bench` before/after and compare with `scripts/rocsparse-bench-regression.py`; include the delta in the PR |
| New GPU architecture | Validate on that target and update Supported Configurations |

---

## Known Gaps Summary

| Gap | Regression risk | Impact | Mitigation today |
|---|---|---|---|
| No public/TheRock perf regression gate (PR or nightly) in this repo | Medium | Medium | Perf regression is tracked outside this repo; in-repo `rocsparse-bench-regression.py` for manual checks |
| No per-architecture perf baseline reproducible from this repo | Medium | Medium | Perf regression is tracked outside this repo; in-repo JSON logs only |
| Device coverage still incomplete (kernel inventory + wavefront 32 vs 64) | High | High | host-only profiles; kernel bodies are not instrumented. The coverage job unions the archived lcov reports across the arches rocJenkins schedules |
| Coverage `coverage_analysis` ignores unit-test failures | Low | Medium | Failures do not block the Codecov upload |
| No tracked quarantine list (owner + ticket + expiry) for `known_bug` cases | Low | Low | `*known_bug*` excluded from gating; linkage is ad-hoc |
| The ASAN lane does not run reliably, so no sanitizer result gates a merge | High | High | Nightly ASAN runs are advisory. Sampled jobs ended when the runner lost communication, or, for hipSPARSE gfx950 on 2026-12-12, when a 30-minute step budget stopped a passing `comprehensive` run. The lane has to finish reliably before merges can block on it |
| No TSAN/UBSAN/MSAN | High | High | ASAN only |
| Several GPU families that ship have no pre-merge lane in TheRock CI: MI355 (a label, or a gfx950 presubmit run whose scope already includes this project), MI200, MI100, Radeon on Linux | High | High | MI300 and Windows RDNA3 are the pre-merge lanes; Math CI adds MI355, MI200, MI100 and RDNA4 before merge (see [Supported Configurations](#supported-configurations)) |
| MI355, MI200, MI100 and Linux RDNA4 pre-merge coverage depends on Math CI | High | High | None in TheRock CI today; update this document if the Math CI lanes change |
| Managed memory with XNACK on is tested only by the Math CI `HSA_XNACK=1` rerun on gfx90a and gfx942, the only finished run with XNACK on | Medium | Medium | TheRock's pull-request and regular nightly lanes run the `csrmv_managed` cases with XNACK off; the full-ASAN nightly sets `HSA_XNACK=1` but has not finished |
| RDNA2 (gfx103X) and Strix Point (gfx1150) have a nightly test runner in TheRock's own family matrix, and this document cites no run record. Krackan (gfx1152) and RDNA1 (gfx101X) have no test runner. MI455 (gfx1250) has no test lane although the nightly builds it | Medium | High | Compile-only for gfx1250; no test plan yet for a new gfx target |
| Jenkins `extended.groovy` (nightly tier) never completes: in six sampled builds (2026-11-25 to 2026-12-14) the gfx90a or gfx908 compile stage was aborted after about 12,000 s | Medium | Medium | Its gfx942, gfx950 and RDNA4 Test stages pass; the TheRock nightly runs the `comprehensive` category on gfx94X and Windows gfx1151 |
| Suites without a `pre_checkin/` prefix are not in the TheRock filter | High | Medium | `test_auxiliary.cpp` (`TEST()`), `test_bfloat16.cpp` and `test_complex_types.cpp` (`TEST_F()`), and `test_atomic_add.cpp` (`TEST_P`, instantiated as `Float16/` and `BFloat16/`, and it launches a kernel) are selected by Jenkins `precheckin`, `codecov`, `static` and `asan` (`*quick*:*pre_checkin*`) and by no TheRock tier. Proposed: rename the two `INSTANTIATE_TEST_SUITE_P` prefixes in `test_atomic_add.cpp` to `pre_checkin`, and add `*_pre_checkin.*` to the `standard`, `comprehensive` and `full` patterns in `test_categories.yaml` for the `TEST()` and `TEST_F()` suites |
| No independent third-party numerical reference (only in-tree host reference and unit tests) | Medium | High | Device results are compared with an in-tree host implementation; a bug shared with that host reference is not caught by any suite |

---

## Testing Effectiveness Since This Document

This section records what happened to coverage and to library bug fixes after this document
merged on 2026-09-23. The unit-test layer landed earlier, on 2026-08-12. The numbers are
measurements.

### Coverage history

The blue line is the develop coverage job, the `rocSPARSE` Codecov flag. The green line is the
`rocSPARSE-unit` flag, which has no reading before 2026-10-14. The two flags do not measure the same
files, so they cannot be added, averaged, or subtracted. The dashed horizontal line is the 80%
project target in [`codecov.yml`](../../../../codecov.yml). Codecov reports a failing status below it,
but that status is not a required check on PRs today. This is a known gap. Making it required would
apply to all libraries, not only rocSPARSE.

Each point is the upload that the `codecov/rocsparse/develop` Jenkins job made for the latest
develop commit of that day that has a qualifying upload for both flags. Carried-forward Codecov
readings are not points. When a build uploaded two reports of a flag, the chart keeps the higher one.
An upload that covers fewer than 100 files is skipped, because Codecov sometimes processes only part of a report. Builds from 380 (2026-11-18)
upload the union of the reports from two wavefront sizes (see [Coverage](#coverage)), so the step
on that date is a change of measurement as well as a change in tests.

The vertical lines mark 2026-08-12 (the unit-test layer merged), 2026-09-23 (this document
merged), 2026-11-12 (#15395: unit tests that were behind macros nothing defined now compile and
run), and 2026-11-18 (#15569, the union above).

<!-- metrics:start -->
_Measured on 2026-11-23._

**Latest develop coverage reading** (2026-11-23, build 384): `rocSPARSE` flag
85.88%, `rocSPARSE-unit` flag 82.73%,
against an 80% target.

![Line chart of rocSPARSE develop coverage by day: combined (blue) and unit-only (green) against the 80% target, with vertical markers for the unit-test layer, this document, #15395, and #15569.](testing_coverage_history.svg)

**Library fixes and whether they added tests:**

| Period | Library fixes | Added a unit test | Added any new test |
|---|---:|---:|---:|
| Before the unit-test layer, 2025-07-01 to 2026-08-11 | 41 | 0 of 41 (0%) | 15 of 41 (37%) |
| Unit tests existed, 2026-08-12 to 2026-09-22 | 20 | 4 of 20 (20%) | 11 of 20 (55%) |
| Since this document, 2026-09-23 to 2026-11-06 | 15 | 9 of 15 (60%) | 12 of 15 (80%) |
| Since this document, 2026-11-07 to 2026-11-23 | 22 | 20 of 22 (91%) | 21 of 22 (95%) |
| **Since this document, 2026-09-23 to 2026-11-23** | 37 | 29 of 37 (78%) | 33 of 37 (89%) |
| &nbsp;&nbsp;of which fix a bug the unit tests found | 14 | 14 of 14 (100%) | 14 of 14 (100%) |
| &nbsp;&nbsp;all other fixes | 23 | 15 of 23 (65%) | 19 of 23 (83%) |

29 unit-tested fixes since this document were opened by 4 different authors; the most active opened 24 of them.

**Fixes for bugs the unit tests found:** 18 pull requests, 14 merged.

| PR | Ticket | Status | Bug |
|---|---|---|---|
| #14429 | AISPARSE-900 | Merged | csric0_set_tolerance dereferences a null info |
| #14430 | AISPARSE-901 | Merged | CSC check_matrix applies the fill mode to the transpose |
| #14461 | AISPARSE-897 | Merged | spgeam uses the scalar type instead of the compute type |
| #14462 | AISPARSE-898 | Merged | csritilu0 async_split faults on a null residual norm |
| #14477 | AISPARSE-904 | Merged | three headers document a status the function does not return |
| #14478 | AISPARSE-905 | Merged | sptrsv ignores a device alpha when the types differ |
| #14480 | AISPARSE-906 | Merged | csxsldu_preprocess leaves the column-direction base unset |
| #14481 | AISPARSE-907 | Merged | spgemm ignores transposed operands |
| #14482 | AISPARSE-908 | Merged | spgeam ignores transposed operands |
| #14487 | AISPARSE-910 | Merged | convert_array returns success for pairs it does not convert |
| #14488 | AISPARSE-911 | Merged | ell2csr_nnz writes nothing on an empty matrix |
| #14490 | AISPARSE-909 | Merged | spildlt0 ignores the descriptor boost |
| #15497 | AISPARSE-926 | Merged | empty spgeam analysis writes through a null C |
| #15814 | AISPARSE-903 | Merged | csric0 conjugates the wrong operand in the inner sum |
| #14427 | AISPARSE-896 | Open | csric0 / csrildlt0 hash lookup hangs when the table is exactly full |
| #14428 | AISPARSE-899 | Open | empty csritsv reads a null tolerance |
| #14431 | AISPARSE-902 | Open | BSR-to-BSR sparse_to_sparse does not convert direction or block size |
| #15566 | AISPARSE-924 | Open | blocked ELL SpMM scales the wrong rows of C |
<!-- metrics:end -->

### How to read the fix table

A fix is a merged pull request whose title contains the word `fix`, `fixes` or `fixed`, and whose
diff touches `projects/rocsparse/library/`. The title does not have to name rocSPARSE.
It counts as adding a unit test when it adds lines to a C or C++ file under `clients/unittests/`,
and as adding any new test when it also adds YAML or C/C++ lines under `clients/tests/`,
`clients/testings/`, or `clients/include/testing_*`.

* Every fix for a bug the unit tests found that is merged so far added a unit test, so the "all other
  fixes" row is the fairer measure of whether fixes now come with tests.
* The first period since this document has 15 fixes, so one pull request moves its rate by about
  seven points.
* The periods differ in length, so compare rates and not counts.
* A library change whose title does not contain one of those words is not counted as a fix.

---

## Owners and Review Cadence

**Review this document and the described testing strategy when:**
* A new test tier, CTest category, or CI lane is added.
* Unit-test CTest labels or TheRock wiring for `rocsparse-unit-test*` change.
* A regression escapes to a downstream consumer (e.g. hipSPARSE) — direct evidence of a gap here.
* Before a major release, alongside the known-gap review.

The effectiveness of this testing strategy is measured by the reduction of entries in the Known Gaps Summary table over time.
The measured coverage and fix history is in [Testing Effectiveness Since This Document](#testing-effectiveness-since-this-document).
