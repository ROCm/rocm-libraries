# rocSPARSE Testing Strategy

**Status:** Draft
**Owner:** @doctorcolinsmith
**Technical Lead:** @ntrost57
**Last Updated:** 2026-11-17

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
| The PR tier, including the three unit binaries | `ctest -L standard` | Yes (the device and bad-args unit binaries need a GPU; the CPU binary does not) |
| Argument/format validation only | `ctest -R '^rocsparse-unit-test-bad-args$'`, or `./clients/staging/rocsparse-unit-test-bad-args` | Yes (every test creates a rocSPARSE handle, so all of them fail when no GPU is visible, although most cases launch no kernel) |

On the single-GPU container, run through the serializer pinned to device 0:

```bash
HIP_VISIBLE_DEVICES=0 gpu-run ./clients/staging/rocsparse-test --gtest_filter='*quick*-*known_bug*'
```

> rocSPARSE auto-skips large configs with "Insufficient memory" on memory-constrained cards. That is
> the suite's memory guard, not a failure.

**3. Add the right kind of test:** See [Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open the PR targeting `develop`:** The merge gate is the TheRock CTest `standard` category.
That is `quick` + `pre_checkin` on `rocsparse-test` (excluding `*known_bug*`), plus the three unit-test
binaries, which are CTest tests labeled `standard`. Internal Jenkins `precheckin` launches all three
binaries directly inside `runTestCommand` before the integration filter. Another rocSPARSE team
member reviews and approves.

---

## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose:** validate individual library components in isolation — host-pure utilities, internal
building blocks (primitives, algorithm-selection logic, info structs), and logic that does not depend
on a computed result, such as argument validation, error-code propagation, and type/format
bookkeeping. Only the host-pure `rocsparse-unit-test` runs without a GPU: the argument-validation tests
still create a rocSPARSE handle, which needs a device.

rocSPARSE has a dedicated unit-test layer under `clients/unittests/`, kept
deliberately separate from the YAML/Arguments-driven integration suite (`rocsparse-test`). It does
**not** use the `gentest` data pipeline, and it compiles selected library translation units
directly into the test binaries — because `librocsparse` is built with hidden symbol visibility, the
internal (non-exported) symbols under test are not reachable by linking `roc::rocsparse`, so the
`.cpp` files are compiled in without any library source changes. Because it reaches into private
headers/sources under `library/src`, this layer only builds **in-tree** (it is skipped under
`BUILD_CLIENTS_ONLY`). `./install.sh -c` (i.e. `BUILD_CLIENTS_TESTS=ON`) builds all three binaries. It is
split into three binaries:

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
* **`rocsparse-unit-test-bad-args`** — bad-argument tests of the public API: plain GoogleTest typed
  tests in `clients/unittests/bad_args/` (`unit_test_device_<category>_<routine>_bad_arg.cpp`, listed
  by category in `clients/unittests/cmake/unit_tests_bad_args.cmake`), registered as `<Routine>BadArg`
  suites. They are not driven by YAML. Each test corrupts one argument and checks the status and,
  through `bad_arg_ut::bad_arg_recorder`, the argument name and 0-based index the library blames. They
  validate null-pointer handling, invalid sizes, unsupported types, and status-code propagation.
  **They need a GPU.** Every test creates a rocSPARSE handle, so with no visible GPU all of them fail
  (the CPU-only `rocsparse-unit-test` does not need one). Most cases are rejected during argument
  validation, before any kernel launch, and pass fake addresses. Not all of them: 21 of the files pass
  real device arrays (`hipMalloc`), and some tests run real library work that can launch kernels, such
  as the `rocsparse_spsort` analysis and compute stages and `copy_info`, which runs
  `rocsparse_csrmv_analysis` and `rocsparse_csr2hyb`.
  Every check is fatal (`ASSERT_*`), so the first failure ends that test, and a HIP error in a helper
  throws, which gtest also reports as a failed, stopped test (see
  [ROCm/rocm-libraries#4633](https://github.com/ROCm/rocm-libraries/issues/4633)). Descriptors and
  device buffers are RAII objects, so a test that stops early does not leak them.
  It is a separate binary because it links only `roc::rocsparse` and compiles no library sources. The
  device unit binary compiles `rocsparse_argdescr.cpp` in, so it holds its own copy of the
  argument-record state, and the name/index check would read that copy instead of the one in
  `librocsparse`. The files keep the `unit_test_device_` prefix, but they are **not** part of
  `rocsparse-unit-test-device`: that target never builds `bad_args/`. A new bad-arg test is added to
  `unit_tests_bad_args.cmake`. The suites are instantiated with the `pre_checkin` prefix, kept from when
  they were part of `rocsparse-test`, so `--gtest_filter='*pre_checkin*'` still selects them in this
  binary, but the `rocsparse-test` filters no longer include them. Registered with CTest as
  `rocsparse-unit-test-bad-args` with the `gpu` label plus `quick`, `standard`, `comprehensive`, and
  `full`; gfx1151 uses the `rocsparse-unit-test-bad-args_gfx1151` twin. Like the device binary it is
  not registered on Windows. It is built only in-tree, not with `BUILD_CLIENTS_ONLY`, so a
  clients-only build has no bad-arg coverage. `ctest -L <tier>` selects it by label; note that
  `ctest -R quick` matches test names, not labels, and does not select it. Run one routine with
  `./clients/staging/rocsparse-unit-test-bad-args --gtest_filter='*CsrmvBadArg*'`.

In addition, the integration binary `rocsparse-test` carries a case that launches no kernel and is
naturally expressed as a plain GoogleTest rather than a standalone unit:

* **Auxiliary API tests:** `clients/tests/test_auxiliary.cpp` (`TEST(auxiliary_pre_checkin, ...)`)
  covers handle create/destroy and descriptor management directly (it creates a handle, so it needs a GPU).

**Framework:** GoogleTest (1.11.0 or later, found with `find_package(GTest)` in
`cmake/rocsparse_gtest.cmake`; otherwise built from `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`, or `v1.15.2`
is downloaded with `-DALLOW_FETCH_DEPS=ON`).

**Location / structure:** unit tests live in `clients/unittests/` (`unit_test_*.cpp` +
`rocsparse_unit_test_main.cpp`), with the internal library `.cpp` files under test compiled directly
into the CPU and device binaries (`rocsparse-unit-test-bad-args` compiles no library sources and links
`roc::rocsparse`; its sources are in `clients/unittests/bad_args/`). This is distinct from the integration suite's three-layer per-routine pattern
(`clients/tests/test_<routine>.yaml` → `test_<routine>.cpp` → `clients/testings/testing_<routine>.cpp`,
expanded by `clients/common/rocsparse_gentest.py` into `rocsparse_test.data`), which drives the
numerical cases. The bad-argument tests are not part of this pipeline.

**How to run:** `ctest -L standard` runs all three unit binaries together with the `standard`
integration category (the device and bad-args binaries still need a GPU). To run one binary,
`ctest -R '^rocsparse-unit-test$'` (or `./clients/staging/rocsparse-unit-test`) is the CPU-only
unit binary, and `ctest -R '^rocsparse-unit-test-device$'` (or
`HIP_VISIBLE_DEVICES=0 gpu-run ./clients/staging/rocsparse-unit-test-device`) is the device unit
binary, and `ctest -R '^rocsparse-unit-test-bad-args$'` (or
`./clients/staging/rocsparse-unit-test-bad-args`) is the bad-argument binary. The same labels exist
for `quick`, `comprehensive`, and `full`.

**What is NOT covered by the CPU-only unit binary:** numerical correctness of routines, kernel
selection, and device-side conversions — these require a GPU and are exercised by
`rocsparse-unit-test-device` (unit level) and by the integration suite (end-to-end).

**Coverage expectation:** the long-term ROCm-wide goal is >95% line coverage of hardware-independent
paths; this is not mandated initially and will be pursued in phases. The Codecov `rocSPARSE-unit`
flag is held to 80% (see [Coverage](#coverage)). A useful property of the unit
layer is that library sources compiled into the unit binaries are instrumented under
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

**What runs without a compute kernel:** most `rocsparse-unit-test-bad-args` cases (the library rejects the call
during argument validation) and the auxiliary API cases. Both still need a GPU, because every test creates a
handle, and some bad-arg tests do run real library work (see the `rocsparse-unit-test-bad-args` bullet above).

**Managed-memory (HMM) coverage:** on gfx90a/gfx942 the legacy Jenkins lane executes the entire
pre-checkin filter twice — once with `HSA_XNACK=0` and once with `HSA_XNACK=1` — to cover managed
memory. `rtest.xml` also defines a dedicated `hmm` set (`--gtest_filter=*csrmv_managed*`, run with
`HSA_XNACK=1`).

**What runs on PRs:** the CTest `standard` category on changed projects, via TheRock CI (default
`test_type: standard`). For `rocsparse-test` that is `quick` + `pre_checkin`, excluding
`*known_bug*`. `rocsparse-unit-test`, `rocsparse-unit-test-device` and `rocsparse-unit-test-bad-args` are included
because those CTest tests are labeled `standard`.

**What runs nightly:** the `comprehensive` category (adds the `nightly` tier) via the TheRock nightly
workflows; the legacy Jenkins `extended.groovy` mirrors this with `*nightly*` (timeout ~600 min).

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
each routine on-device and validates against a host reference. The surface that does not
depend on a computed result (argument validation, handle/descriptor lifecycle, auxiliary API) is exercised by
the `rocsparse-unit-test-bad-args` binary and the auxiliary cases inside the integration binary; both need a
GPU to create a handle. Alongside this, a dedicated unit-test layer
(`clients/unittests/`) tests individual components in isolation: a fast CPU-only
`rocsparse-unit-test` for host-pure logic and a `rocsparse-unit-test-device` that launches
single kernels/primitives (or public C-API host paths) on the GPU, reaching internal code that the
end-to-end suite exercises only indirectly.

The tier system (`quick` → `stress`) is a sampling strategy over a large combinatorial space (routine
× data type × index type × matrix format × size); exhaustive coverage is not achievable, so the tiers
trade breadth for time-to-signal. Typed/parameterized suites keep the matrix maintainable: adding a
type or index combination extends coverage without new hand-written cases.

---

## Pre-submit / CI Gates

The presubmit gate is the monorepo **TheRock CI** GitHub Actions workflow
(`.github/workflows/therock-ci*.yml`), which runs on every pull request and push to `develop`
(`.github/scripts/therock_configure_ci.py`). It builds and tests only the projects whose files
changed and, by default, runs the CTest **`standard`** category. For `rocsparse-test` that is
`quick` + `pre_checkin`, excluding `*known_bug*` (see `clients/tests/test_categories.yaml`). Those
GTest patterns apply only to `rocsparse-test`. `rocsparse-unit-test`,
`rocsparse-unit-test-device` and `rocsparse-unit-test-bad-args` are separate CTest tests labeled `quick`, `standard`,
`comprehensive`, and `full` (`clients/unittests/CMakeLists.txt`), so `ctest -L standard` runs them
with that category. TheRock selects them from the installed `bin/rocsparse/CTestTestfile.cmake`
with `-L <tier>`; gfx1151 also selects the `*_gfx1151` entries with `-L ex_gpu_gfx1151`. The scope
can be widened per PR with labels (`test:rocsparse`, `test_type:comprehensive` /
`test_type:full`); doc-only changes
(`*.md`, `docs/*`) skip CI. rocSPARSE and hipSPARSE share TheRock's `sparse` component
(`projects_to_test: [rocsparse, hipsparse]` in `.github/scripts/therock_matrix.py`), so a PR touching
either one builds and tests both. Broader tiers run in the TheRock nightly workflows
(`therock-ci-nightly.yml` and `therock-multi-arch-ci-nightly.yml`) and dedicated ASAN workflows
(`therock-multi-arch-ci-asan*.yml`). Repo-wide quality workflows (`pre-commit`, `clang-tidy`,
`codeql`) apply to all components.

Internal AMD **Jenkins** pipelines (`.jenkins/`) also exist but are legacy: they run across a range
of GPUs (gfx908 / gfx90a / gfx942 / gfx950 / gfx1201) on cron/nightly triggers and mirror the same GTest filters —
`precheckin.groovy` calls `runTestCommand`, which launches `rocsparse-unit-test`,
`rocsparse-unit-test-device` and `rocsparse-unit-test-bad-args` directly (not via `ctest -L`) and then runs `*quick*:*pre_checkin*`
on `rocsparse-test`. `extended.groovy` runs `*nightly*`. `asan.groovy` runs `*quick*:*pre_checkin*`
under AddressSanitizer on the integration binary only; it does not run the unit-test binaries.
`codecov.groovy` launches the unit binaries before `make coverage`, then uploads coverage. All
Jenkins `rocsparse-test` filters exclude `*known_bug*`. The device unit binary is part of
`precheckin`'s `runTestCommand`. It is not invoked by `asan`.

### Validation Gates and Ownership

| Validation Area | Required Before Merge | Owner | Notes |
|---|---|---|---|
| Build (Linux; changed projects) | Yes | CI / DevOps | TheRock CI; Jenkins `precheckin`/`static`/`debug` (legacy) |
| Dedicated unit tests (`rocsparse-unit-test*`) | Yes | Component team | All three binaries are CTest tests labeled `quick` / `standard` / `comprehensive` / `full`, so TheRock `ctest -L standard` runs them. Jenkins `precheckin` also launches all three inside `runTestCommand`. |
| Bad-arg / auxiliary tests | Yes | Component team | Bad-arg tests in `rocsparse-unit-test-bad-args` (CTest `standard`); auxiliary tests inside `rocsparse-test`, CTest `standard` (`quick`+`pre_checkin`) |
| Integration tests | Yes | Component team | `standard` category, excluding `*known_bug*` |
| Formatting | Yes | CI / DevOps | Repo-wide `pre-commit` |
| Static analysis | Yes | CI / DevOps | `clang-format`, `clang-tidy`, `codeql`, Jenkins `staticanalysis.groovy` |
| ASAN | Separate lane | CI / DevOps | Dedicated TheRock ASAN workflows (multi-arch / nightly) + Jenkins `asan.groovy`; not a confirmed per-PR blocking gate |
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
| Trusted gate | TheRock CI `standard` category on changed projects: `quick`+`pre_checkin` on `rocsparse-test` (excluding `*known_bug*`) and the three unit-test binaries via their `standard` CTest label. Jenkins `precheckin` launches the unit binaries directly |
| Codecov project status | `rocSPARSE` and `rocSPARSE-unit` fail when coverage is under the 80% target in `codecov.yml`. TheRock does not run this status, and `develop` branch protection has not been confirmed to require it. |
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
`rocsparse-unit-test`, `rocsparse-unit-test-device` and `rocsparse-unit-test-bad-args` on a best-effort basis; test failures are ignored (`|| true`) so they
do not abort the coverage run. The unit binaries are passed as extra `llvm-cov` `-object`s, to
attribute coverage to library translation units compiled into the test executables. `make coverage`
also writes `coverage-report/coverage-upload.info`. It has the same records as `coverage.info`,
with each `SF:` path rewritten by `scripts/merge_coverage_info.py` so it starts at
`projects/rocsparse/`. Summaries are recomputed from those records, and `TN:` lines are dropped.
`coverage.info` keeps absolute paths so `genhtml` can still open the sources.

`make coverage_split` (run after `make coverage`) does not rerun any test. It merges the unit-test
profiles (`rocsparse-unit-test`, `rocsparse-unit-test-device` and `rocsparse-unit-test-bad-args`) and the `rocsparse-test` profiles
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

---

## Nightly Validation

Beyond PR validation (the `standard` category), the TheRock nightly workflows run the
`comprehensive` category and additional GPU families; the legacy Jenkins `extended.groovy` mirrors
this. The nightly workflow adds:

* The `nightly` tier — larger shapes and broader type/format coverage (Jenkins `extended.groovy`
  timeout ~600 min).
* Additional GPU architectures beyond the PR runners, plus a dedicated ASAN lane
  (`therock-multi-arch-ci-asan-nightly.yml`).
* Emulation subsets (`smoke`, `regression`, `extended`) via `rtest.py --emulation`, reading
  `rocsparse_smoke.yaml`, `rocsparse_regression.yaml`, and `rocsparse_extended.yaml`.

---

## Supported Configurations

`DEFAULT_GPU_TARGETS` in the root `CMakeLists.txt` is the **compile** list (when
`rocm_check_target_ids` succeeds, it includes gfx803 through gfx1250, including the gfx1030, gfx110x, and
gfx1200 families). The table below is about **CI validation** — it is not the compile list.

| Configuration | Linux | Windows | Notes |
|---|---|---|---|
| gfx908 / gfx90a / gfx942 / gfx950 | Full — PR / Nightly / Release | Not tested | Core CDNA targets |
| gfx1201 | Full — PR / Nightly / Release | Not tested | RDNA |
| gfx1151 (Strix Halo) | Not tested | Full — PR / Nightly / Release | `f64_r` / `f64_c` cases excluded (`exclude_gpu_gfx1151`) |
| ASAN (gfx908 / gfx90a / gfx942 `xnack+`) | Partial — Dedicated lane / Nightly | Not tested | AddressSanitizer build, xnack+ only |
| gfx900 / gfx906 | Not tested | Not tested | Older CDNA/GCN |
| gfx1030 / gfx110x / gfx1200 / gfx1250 | Not tested | Not tested | In `DEFAULT_GPU_TARGETS`; no dedicated validation lane |

**Explicitly not tested / guaranteed:**

- Non-listed gfx targets
- Any configuration marked "Not tested" above (including gfx900 / gfx906, gfx1250, and most RDNA parts).

Note that
Linux and Windows validation cover disjoint sets of targets — the CDNA parts and gfx1201 are validated
on Linux only, while gfx1151 is validated on Windows only. Configurations are guarded at runtime by the
"Insufficient memory" skip on small cards.

---

## ASAN / TSAN / Sanitizer Coverage

**AddressSanitizer:** `-DBUILD_ADDRESS_SANITIZER=ON` (`install.sh --address-sanitizer`) builds with
`-fsanitize=address -shared-libasan`, links with `lld`, defines `ROCSPARSE_WITH_ASAN`, and depends on
`hip-runtime-amd-asan`. Under ASAN, GPU targets are restricted to `gfx908:xnack+`, `gfx90a:xnack+`,
`gfx942:xnack+`, and the Fortran clients are forced off. It catches host and (xnack+) device memory
errors: out-of-bounds and use-after-free.

**Runtime (Jenkins `asan.groovy`):** `ASAN_OPTIONS=detect_leaks=1`,
`LSAN_OPTIONS=suppressions=suppr.txt` (suppresses leaks in `libhsa-runtime64`, `libamd_comgr`,
`libamdhip64`, and `libhsakmt`), and `ASAN_SYMBOLIZER_PATH=/opt/rocm/llvm/bin/llvm-symbolizer`. The ASAN lane
runs `*quick*:*pre_checkin*`.

**What is explicitly not covered:** TSAN, UBSAN, and MSAN are not wired into rocSPARSE; non-xnack
device configurations are not ASAN-covered.

---

## Choosing the Right Test Type

| Scenario | What to add |
|---|---|
| New host-pure utility or internal building block (no GPU) | A unit test in `clients/unittests/` built into `rocsparse-unit-test`; compile the internal `.cpp` under test directly into the binary |
| New internal kernel/primitive / info struct to test in isolation | A unit test built into `rocsparse-unit-test-device` (runs on GPU via the serializer) |
| New public C-API host-path coverage that needs a device but not a YAML matrix | A unit test in `rocsparse-unit-test-device` that links `roc::rocsparse` (no compile-in TU) |
| New argument/format validation or status-code path | A bad-arg unit test in `clients/unittests/bad_args/`, listed in `clients/unittests/cmake/unit_tests_bad_args.cmake` and built into `rocsparse-unit-test-bad-args` (needs a GPU for the handle; most cases launch no kernel) |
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
| No TSAN/UBSAN/MSAN | High | High | ASAN only |
| No independent third-party numerical reference (only in-tree host reference and unit tests) | Medium | High | Device results are compared with an in-tree host implementation; a bug shared with that host reference is not caught by any suite |

---

## Owners and Review Cadence

**Review this document and the described testing strategy when:**
* A new test tier, CTest category, or CI lane is added.
* Unit-test CTest labels or TheRock wiring for `rocsparse-unit-test*` change.
* A regression escapes to a downstream consumer (e.g. hipSPARSE) — direct evidence of a gap here.
* Before a major release, alongside the known-gap review.

The effectiveness of this testing strategy is measured by the reduction of entries in the Known Gaps Summary table over time.
