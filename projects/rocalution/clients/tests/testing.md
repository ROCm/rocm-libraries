# rocALUTION Testing Strategy

**Status:** Draft
**Owner:** @doctorcolinsmith
**Technical Lead:** @ntrost57
**Last Updated:** 2026-12-16

This document describes how rocALUTION is tested today, which signals actually gate a merge, and where
the gaps are. It follows the ROCm-wide TESTING.md template and is written as a description of the
current state rather than an aspirational one. A gap that is written down is one that can be argued
about and closed.

---

## Component Overview

rocALUTION is a sparse linear algebra library for **iterative solvers and preconditioners**, built in
C++ and HIP with a portable, backend-agnostic design. It provides Krylov solvers,
direct solvers, algebraic multigrid, and a large family of preconditioners on top of the ROCm mathematics
stack.

**Where it sits in the ROCm stack:** it is an Expansion-SDK-level solver library. When GPU support is
enabled it links against **rocSPARSE**, **rocBLAS**, **rocPRIM**, and **rocRAND**
(package minimums: `rocsparse >= 1.12.10`, `rocblas >= 2.22.0`, `rocrand >= 2.1.0`,
`hip-runtime-amd >= 4.5.0`).

**Backends (selectable at configuration time):**

| Backend | Flag | Notes |
|---|---|---|
| Host | Always built | `src/base/host/` |
| OpenMP | `SUPPORT_OMP` (default ON if found) | Multi-threaded host |
| HIP / GPU | `SUPPORT_HIP` (default ON if found) | `src/base/hip/`; initializes rocBLAS/rocSPARSE |
| MPI / multi-node | `SUPPORT_MPI` (default OFF) | Compiles def `SUPPORT_MULTINODE`, links `MPI::MPI_CXX` |

**Key architectural constraint that shapes testing:** rocALUTION runs the *same* solver/preconditioner
algorithms across host, OpenMP, and HIP backends. Correctness is therefore validated by running each
algorithm on each available backend and cross-checking, which makes the suite backend-parameterized
rather than GPU-specific. Much of the solver logic *can* run on the host backend without a GPU, but the
GPU paths, including those of the low-level `LocalMatrix` and `LocalVector` structures, require real
hardware.

---

## Development Workflow

What a developer does between making a change and getting it merged.

**1. Build the library with test/benchmark/sample clients:**

```bash
cd projects/rocalution
# -c → BUILD_CLIENTS_SAMPLES + TESTS + BENCHMARKS; -d installs distro packages (GoogleTest must already be installed)
./install.sh -dc
# host-only (no GPU), OpenMP on:            ./install.sh -c --host
# MPI multi-node build:                     ./install.sh -c --host --mpi=on --no-openmp
```

Test binaries in `build/release/clients/staging/`: `rocalution-test` (the solver, preconditioner and
structure suites) and the unit tests `rocalution-unit-test` and `rocalution-unit-test-lifecycle`
(see [Unit Testing Strategy](#unit-testing-strategy)).

**2. Run the tier that matches what you touched** (tiering is driven by environment variables, not
GTest name filters):

```bash
cd build/release/clients/staging
# smoke / quick:
ROCALUTION_EMULATION_SMOKE=1      HIP_VISIBLE_DEVICES=0 gpu-run ./rocalution-test
# pre-checkin / standard:
ROCALUTION_EMULATION_REGRESSION=1 HIP_VISIBLE_DEVICES=0 gpu-run ./rocalution-test
# a single solver:
./rocalution-test --gtest_filter='cg/parameterized_cg.cg_float/*'
# full sweep (no emulation var set):
./rocalution-test
# unit tests (the emulation variables do not apply to them):
HIP_VISIBLE_DEVICES=0 gpu-run ./rocalution-unit-test
```

> When any `ROCALUTION_EMULATION_*` var is set, GPU-heavy infrastructure suites (`backend` except
> its two OpenMP tests, `preconditioner` except its repeated-move test, MPI infra) call `GTEST_SKIP()`, and
> solver suites shrink their parameter lists. If no emulation variables are set, the full set of parameter combinations is exercised.

**3. Add the right kind of test:** see [Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open the PR** targeting `develop`. A team member reviews and approves.

---

## Testing Strategy and Layers

### Unit Testing Strategy

**Purpose:** test each layer of the library on its own, against references that are written
independently of the library. The layers are the backend objects of the host and HIP backends
(matrix formats, vectors, conversions, kernels), the `LocalMatrix` / `LocalVector` front end, the
solvers, preconditioners and multigrid hierarchies, and the initialization and shutdown of the
platform. A unit test fails at the operation that is wrong. A solver test in `rocalution-test` can
only show that some operation on the way to convergence went wrong, and a wrong operation can even
let a solver converge to the right answer more slowly.

**Location and build:** the unit tests live in `clients/unittests/` and are built together with the
other tests (`BUILD_CLIENTS_TESTS`, for example `./install.sh -c`). All test binaries use GoogleTest
(`find_package(GTest)`; if it isn't installed, it is built from `FETCHCONTENT_SOURCE_DIR_GOOGLETEST`
or, with `-DALLOW_FETCH_DEPS=ON`, downloaded). They link the object files of the
library (the `rocalution_objects` target) instead of the library itself, so that they can test the
internal backend classes directly. As a consequence they can only be built in the same build as the
library, not against an installed rocALUTION. They never link `roc::rocalution` as well, because
that would put a second copy of the library's global state into the process. A host-only build
(`./install.sh -c --host`) builds both binaries without the HIP-specific test files. The unit tests
are not built on Windows yet.

**Binaries:**

| Binary | Contents | CTest |
|---|---|---|
| `rocalution-unit-test` | All unit-test suites. A global environment initializes the platform once, on the device given by `--device <id>` (default 0), and stops it at the end. | One test, `rocalution-unit-test`, labels `quick`, `standard`, `comprehensive` and `full` |
| `rocalution-unit-test-lifecycle` | `init_rocalution` and `stop_rocalution`, device selection, thread affinity, and the host fallback without an accelerator. On Linux with HIP it also tests the error paths of the HIP backend initialization through fault injection: `hip_fault_injection.cpp` overrides the HIP, rocBLAS and rocSPARSE calls that `librocalution_hip` makes. There is no global environment, so every test starts and ends with an uninitialized platform. | In a build tree, one test per GoogleTest case (`lifecycle.*`, `lifecycle_hip_fault.*`), each in its own process. In the install tree, one test, `rocalution-unit-test-lifecycle`, that runs the whole binary. Labels `quick`, `standard`, `comprehensive` and `full` |

**How to run:**

```bash
cd build/release/clients/staging
# all unit tests, the host and the GPU cases
HIP_VISIBLE_DEVICES=0 gpu-run ./rocalution-unit-test
# one suite
./rocalution-unit-test --gtest_filter='host_matrix_csr*'
# the lifecycle tests, one process per test
cd ../.. && gpu-run ctest -R '^lifecycle'
# also run the cases that known bugs break, to check whether a bug is fixed
ROCALUTION_UNIT_TEST_RUN_KNOWN_BUGS=1 gpu-run ./rocalution-unit-test
```

Without a HIP build or without a device, the accelerator cases skip. If a device is present but the
accelerator was not initialized, they fail instead, so that a broken initialization cannot pass as a
skip.

**Test structure:**

* **Typed tests** (`TYPED_TEST`) over value type and backend. The parameter is `Typed<T, Backend>`,
  and the lists are built with `WithBackends<...>`, `HostOnly<...>` and `AcceleratorOnly<...>` from
  the value-type lists `AllValueTypes`, `NumericTypes`, `FloatingTypes`, `RealTypes`,
  `ComplexTypes` and `IntegerTypes` (`unit_test_types.hpp`). The complex types are part of the
  lists only with `BUILD_SUPPORT_COMPLEX`, because the library instantiates them only then, so
  `ComplexTypes` is empty without it. Test names look like `cfloat_Accelerator`.
* **Value-parameterized tests** (`TEST_P`) over backend and matrix format (`BackendFormat`, names
  like `Accelerator_BCSR2`). GoogleTest has no typed value-parameterized tests, so these run their
  body once per value type with `for_each_type`.
* **Fixture and plain tests** (`TEST_F`, `TEST`) for everything with a single configuration, and
  death tests in suites ending in `_DeathTest`.
* The test files are named `unit_test_<area>.cpp`, after the part of the library they test. The
  shared helpers are in `unit_test_common.hpp` (backends, formats, death-test and known-bug macros),
  `unit_test_types.hpp` (typed tests, tolerances, comparisons), `unit_test_reference.hpp` and
  `unit_test_amg_reference.hpp` (the references) and `unit_test_local.hpp` (`LocalMatrix` and
  `LocalVector` objects built from the references).

**Conventions:**

* **References are independent of the library.** Expected results come from the reference
  implementations in `unit_test_reference.hpp` (dense and CSR products, ILU(0) and IC(0)
  factorizations, triangular solves) and `unit_test_amg_reference.hpp` (grids, strength of
  connection, prolongation of smoothed aggregation), or from values worked out by hand. They never come
  from another rocALUTION function or from another backend: agreement between the HIP and the host
  backend shows only that both compute the same, not that either is right. Where the result is not
  unique, as for aggregations, coarse/fine splittings and colorings, the test checks the properties
  that make a result valid instead of one particular answer.
* **Tests assert the intended behaviour, never the behaviour of a bug.** A case that a bug breaks
  uses `KNOWN_BUG` (below), so that it fails once known bugs are enabled and passes once the bug is
  fixed. Behaviour that is surprising but intended is asserted, with a comment that says why it is
  intended.
* **Inputs are small and chosen to reach every path.** The matrices are a few rows large and built in
  the test, for example `Tridiagonal`, a variant whose DIA storage holds zeros and whose ELL storage
  pads every other row, and an arrow matrix whose long rows go into the COO part of HYB. Complex
  values come from `from_int<T>(k)`, which gives every value a nonzero imaginary part, so that a
  missing or extra conjugation changes the result.
* **Tolerances.** `tol<T>()` is the relative tolerance of a computation in `T`: 1e-5 for `float`,
  1e-12 for `double`, and exact for integer types and `bool`. `is_near` and `expect_near` compare
  within `tol * max(1, |ref|)`, using the modulus of the difference for complex values.
  `scaled_tol<T>(t)` scales a `double` tolerance to the same number of roundings in `T`, and
  `loose_tol<T>(t)` is for tolerances with slack above the rounding. A tolerance is never widened to
  make a test pass.
* **Operations that a backend does not implement.** Several backend operations are implemented only
  for some formats or only on the host. Elsewhere they return `false` and leave their outputs
  untouched, so that `LocalMatrix` can convert to CSR or move to the host and retry. The function
  `implements(backend, format, operation)` in `unit_test_common.hpp` is the single table of which
  operations are native where. Tests of an operation's behaviour start with
  `REQUIRE_NATIVE(backend, format, operation)`, which skips where it is not native. The fallback
  tests (`unimplemented_operations_return_false_and_change_nothing`) check the other combinations.
  If a backend gains an implementation, its fallback test fails until the table is updated.
* **Known bugs.** `KNOWN_BUG(reason)` skips the rest of a case with the reason, unless
  `ROCALUTION_UNIT_TEST_RUN_KNOWN_BUGS=1` is set. It returns from the enclosing function. Inside a
  lambda, for example one value type of `for_each_type`, it ends only that call of the lambda. So
  it goes after the checks that the bug does not affect, directly before the checks that it does. A
  bug that ends the process (an illegal memory access, an abort, a hang) puts its checks into
  `expect_in_child(checks, timeout_s)` after the `KNOWN_BUG`. With known bugs enabled, the bug then
  fails one test instead of ending the run, and the child prints the failed checks. The checks build
  all their objects inside the child, and checks that can hang get a timeout. Once the bug is fixed,
  the `KNOWN_BUG` and the `expect_in_child` wrapper are removed.
* **Preconditions and fatal errors.** Library preconditions are asserts, and they are tested with
  `EXPECT_ASSERT_DEATH(statement, regex)`. `utils/def.hpp` keeps them enabled in Release builds of
  the host sources. The HIP sources include ROCm headers after it that disable them again, so the
  death tests of HIP asserts are known bugs in Release builds. An
  exit with a logged message is tested with `EXPECT_LOGGED_EXIT(statement, regex)`, and a
  `FATAL_ERROR` with `EXPECT_FATAL_ERROR(statement, file)`. Death tests use the `threadsafe` style,
  which re-executes the binary instead of forking the initialized process. All three macros start a
  watchdog in the child: a statement that hangs for more than 120 seconds ends the child with exit
  code 124, so the death test fails instead of hanging the suite.
* **Global state.** A test that changes the backend descriptor, the OpenMP thread count or the CPU
  affinity creates a `DescriptorGuard`, which restores them on destruction, also after a fatal
  failure or an exception. A file is named with `temp_file(extension)`, which is unique per test and
  parameter, so that test processes can run in parallel.
* **Table-driven loops.** A failed precondition of one case of a loop uses `ASSERT_IN_LOOP(condition)`.
  It fails the test but ends only the current case, so that the remaining cases still run.
* **Log output.** `logged(f)` returns what `f` writes to the log, for tests of warnings and of the
  fallback messages.

**Host-backend runs of `rocalution-test`:** besides the unit tests, the solver and preconditioner
suites of `rocalution-test` also run on the host backend, so their algorithms can be validated on a
machine without a GPU (`./install.sh -c --host`). These suites are parameterized
(`INSTANTIATE_TEST_CASE_P` with `TestWithParam<tuple>`, with float and double as separate `TEST_P`
cases such as `cg_float` and `cg_double`), with fixture tests (`TEST_F`) for the structures and
plain tests (`TEST`) such as `backend_init_order.backend`. Their `main` is
`clients/tests/rocalution_host_gtest_main.cpp`, which calls `init_rocalution()` before
`RUN_ALL_TESTS()` and accepts `--device <id>` and `--version`. The sources are
`clients/tests/test_<component>.cpp`, with implementation headers in
`clients/include/testing_<component>.hpp` and shared helpers in `clients/include/` (`utility.hpp`,
`random.*`, `common.hpp`).

**What is not covered by the unit tests:** the multi-process paths of `GlobalMatrix`, `GlobalVector`
and `ParallelManager`, which the MPI suites of `rocalution-test` are meant to cover; those suites
skip in every sampled CI lane (see the MPI note under CI Gates). The deprecated AMG interface,
`src/utils/` and `src/base/host/host_io.*` are tested only where other tests reach them, and they
are excluded from all coverage reports (see [Coverage](#coverage)).

**Coverage expectation:** the long-term ROCm-wide goal is >95% line coverage of hardware-independent
paths, pursued in phases. The Codecov `rocALUTION-unit` flag is held to 80%. rocALUTION's host-code
coverage is meaningful because a large share of the algorithm code runs on the CPU. The GPU backend
duplicates those algorithms in device code, which host-side instrumentation does not capture. See
[Coverage](#coverage).

---

### Integration Testing Strategy

**Purpose:** validate the HIP (and MPI) backends against the host reference — that each solver,
preconditioner, and structure operation produces correct results on-device, and that host–device
transfers and multi-node communication behave as expected.

**What is covered** (all as parameterized/fixture GoogleTest cases, per backend and per precision):

| Group | Examples |
|---|---|
| Krylov solvers | CG, CR, BiCGStab, BiCGStab(l), GMRES, FGMRES, FCG, IDR, QMRCGSTAB |
| Direct solvers | LU, QR, inversion |
| Algebraic multigrid | pairwise AMG, Ruge–Stüben AMG, smoothed-aggregation (SA-AMG), unsmoothed-aggregation (UA-AMG) |
| Preconditioners | Jacobi, GS/SGS, ILU/ILUT/IC, ItILU0, (AI)Chebyshev, FSAI, SPAI, TNS, AS/RAS, multi-colored GS/SGS/ILU, multi-elimination, variable |
| Other | Chebyshev iteration (`test_chebyshev`), mixed precision (`test_mixed_precision`) and iterative-solver integration (`test_itersolver`). All three skip unless `ROCALUTION_CODE_COVERAGE` is set, so they run only in the Jenkins `codecov` lane |
| MPI (`SUPPORT_MPI`) | `global_matrix`, `global_vector`, `parallel_manager`, `global_amg` (multi-rank AMG setup, and `ReBuildNumeric()` with host levels) |

**Tiers (environment-variable driven, mapped to CTest categories when built inside the monorepo with
`shared/ctest/`):**

| CTest category | Env var set | Labels | Timeout |
|---|---|---|---|
| `quick` | `ROCALUTION_EMULATION_SMOKE=1` | quick, pre-commit | 300 s |
| `standard` | `ROCALUTION_EMULATION_REGRESSION=1` | standard, pr | 1800 s |
| `comprehensive` | `ROCALUTION_EMULATION_EXTENDED=1` | comprehensive, nightly | 14400 s |
| `full` | *(none — full parameter sweep)* | full, weekly | 28800 s |
| `ffm-quick` / `ffm-full` | explicit filter `cg/parameterized_cg.cg_float/0` | ffm | 7200 s |

Unlike rocSPARSE/hipSPARSE, rocALUTION does **not** encode the tier in the GTest suite name — most
CTest suites use `test_patterns: ["*"]` and the subset is selected inside the binary by the emulation
env vars. The legacy `*checkin*` / `*nightly*` filters in `rtest.xml` and Jenkins do not match any
current test names. The unit-test binaries are in every category and run whole; the emulation
variables do not apply to them.

**What requires GPU hardware:** the HIP-backend runs of every suite and of the unit tests.

**What runs on CPU-only:** the host-backend runs (build `--host`).

**What requires MPI:** the
`global_*` and `parallel_manager` suites (`SUPPORT_MPI`).

**What requires an MPI launcher:** the `global_matrix/*` and `global_amg/*` parameterized cases call
MPI and skip themselves unless `mpirun` started the process; `global_amg/*` and the `ghost_order`
cases of `global_matrix/*` also skip unless they run on exactly 2 ranks. All ranks must run the same
tests in the same order, so start them with a filter. CTest registers this run as
`rocalution-test-mpi-np2`, with the `standard`, `comprehensive` and `full` labels, but only when the
build has `SUPPORT_MPI=ON` (default OFF) and CMake finds `mpiexec`. No sampled CI job ran it. The
TheRock nightly of 2026-12-15 ran exactly the three entries that a `SUPPORT_MPI=OFF` build installs;
TheRock's rocALUTION build at `ed701ce` sets `-DSUPPORT_MPI=OFF`
([math-libs/CMakeLists.txt](https://github.com/ROCm/TheRock/blob/ed701ce717a48a1cadf67d6af0f3df270babbd0d/math-libs/CMakeLists.txt#L752-L765)).
The nightly of 2026-12-15 (run 49485562417) used that revision, so CMake never registered
`rocalution-test-mpi-np2`. The Jenkins MPI variant builds with `SUPPORT_MPI=ON`, but
`runTestCommand` in `.jenkins/common.groovy` starts the binaries directly and never calls `ctest`.
Run it by hand:

```bash
mpirun -np 2 ./rocalution-test --gtest_filter='global_amg/*:global_matrix/*'
```

**XNACK code objects:** on gfx90a, Jenkins reruns the three binaries with `HSA_XNACK=0` and
`HSA_XNACK=1`. rocALUTION allocates with `hipMalloc` and `hipHostMalloc` and has no
`hipMallocManaged` call. The `HSA_XNACK=1` run is the one that loads the `gfx90a:xnack+` code
object.

**Test-size / coverage guidance:** solvers are validated on small representative systems (e.g.
Laplacian) across backends and both precisions; the emulation tiers shrink parameter lists rather than
running exhaustive size sweeps. The strategy prefers cross-backend correctness over large problem sizes.

**Overlap with the unit tests:** the `backend` suites skip in the `quick`, `standard` and
`comprehensive` categories and run in `full`, except
`backend_omp_parallel_region` and `backend_omp_restore_state`, which run in every category. They
test operations that the unit tests now check against independent references. They are kept until
a review of each suite confirms that the unit tests cover all of its checks, on every platform and
in every CI job that runs the suite. A suite that is covered is then deleted, not maintained next to
the unit tests. The `local_matrix_allocations`, `local_matrix_zero`, `local_matrix_set_data_ptr`,
`local_matrix_multicoloring`, `local_matrix_itsolve`, `local_matrix_solve`, `local_stencil_bad_args`,
`local_matrix_bad_args`, `local_matrix_test`,
`local_matrix_conversions/parameterized_local_matrix_conversions`,
`local_matrix_test/parameterized_local_matrix_test`, `local_vector_bad_args`, `local_vector_test`
and `local_vector/parameterized_local_vector_test` suites have been deleted on that basis. The
Jenkins test command runs both unit-test binaries before `rocalution-test`, so the Jenkins lanes
still run these checks. Clients-only builds and `rtest.xml` runs no longer run them (see
[Known Gaps Summary](#known-gaps-summary)).
`local_vector_amax_ties` is kept for that reason: it runs in every category and in the `smoke`,
`regression`, `extended` and `custom` `rtest.xml` sets. The solver, preconditioner and AMG suites
stay as the integration layer.

---

### Performance and Benchmarking Testing

**Purpose:** detect regressions in solver/preconditioner performance on a given architecture. Absolute
numbers are not comparable across GFX targets.

| Item | Detail |
|---|---|
| Stack layer | Expansion SDK (solver library) |
| Metrics measured | Solver iteration/solve time and convergence per solver × preconditioner × format |
| How benchmarks are run | `rocalution-bench` from `clients/staging/`; single-run by default, batch/sweep mode when `--bench-x` / `--bench-o` / `--bench-n` / `--bench-std` are given |
| Solvers / preconditioners | selectable via CLI (`--iterative_solver`, `--preconditioner`, `--direct_solver`, `--format`, tolerances, `--ndim`, `--matrix_filename`, …) |
| Baseline — stored per architecture | Not stored/aggregated in this repo (manual comparison); perf regression is tracked outside this repo. Must not be aggregated across GFX |
| Where results are stored | Benchmark output files (JSON/XML); `scripts/rocalution_bench_gnuplot_helper.py` renders histograms |
| Regression threshold | Not automated in this repo; perf regression is tracked outside this repo |
| Gating approach | Manual in-repo; perf regression tracked outside this repo |
| GPU profiling | Not integrated |

**Gating:**

| Gating Level | Status | Notes |
|---|---|---|
| Public CI (TheRock) automated gate | No | No perf gate in this repo's PR or nightly CI |
| Regression tracked outside this repo | Yes | Perf regression is tracked outside this repo |
| Manual review (in-repo) | Yes | On request via the bench + gnuplot helper |
| Release qualification | Partial | Reviewed before release; not an automated sign-off in this repo |

---

## Why rocALUTION is Tested This Way

rocALUTION implements the same solver and preconditioner algorithms across host, OpenMP, and HIP
backends. The primary signal is a check against an independent reference: the unit tests compare each
operation with a reference that is written separately from the library, so they show that the result
is right, not only that two implementations agree. Cross-backend agreement, running an algorithm on
the host and on the GPU and requiring the same answer, is the secondary signal. It is cheap and
catches bugs of one backend, but not a design error that both backends share, and a disagreement does
not say which backend is wrong. A large share of the suite is host-testable (build `--host`), while
the GPU paths need hardware.

Tiering is driven by environment variables (`ROCALUTION_EMULATION_*`) rather than GTest name prefixes
because the same test bodies serve every tier — the tier just shrinks parameter lists and skips the
GPU-heavy infrastructure suites. This keeps one set of test definitions honest across quick, standard,
and comprehensive runs, although the selected tier is not reflected in the test name (thus a readability gap).

---

## What Good Means for rocALUTION

This is a proposed bar, not an agreed one. The owners confirm or change it. Until then it records
what this document grades rocALUTION's testing against. "Where it stands" is the state described in
the rest of this document.

| Row | Proposed bar | Where it stands |
|---|---|---|
| Correctness oracle | Each operation is checked against a reference written separately from the library; agreement between the host and GPU backends is the secondary signal | Partly met: the unit tests compare with an independent reference on Linux, and they are not built on Windows. Windows runs `rocalution-test`, whose CG check compares the solution with the all-ones vector used to form the right-hand side (`testing_cg.hpp`), not with a host solve, so a faulty preconditioner can still let CG converge. `parameterized_preconditioner` instantiates device cases only. `parameterized_preconditioner` and `parameterized_itilu0_history` skip under every `ROCALUTION_EMULATION_*` variable, so TheRock's pull-request and nightly runs never execute them. They run in `full` and in the Jenkins `precheckin` and `codecov` lanes, on Linux only. The multi-process paths have no oracle in CI because the MPI cases skip |
| Problem space | Each supported combination of solver, preconditioner, matrix format, backend and precision is exercised by some tier, and a new combination is added by extending a parameterized or typed suite | Partly met: Jenkins `precheckin` runs `rocalution-test` with the name filter commented out and no emulation variable, so it is the unreduced sweep for most suites. `chebyshev`, `itsolver` and `mixed_precision` skip unless `ROCALUTION_CODE_COVERAGE` is set, so they run only in `codecov`, which also reduces the CG sizes. Those two Linux lanes together cover the real-type combinations the suite instantiates. Complex coverage lives in the unit tests. A combination the suite never instantiates is absent. Windows runs only the reduced tiers |
| MPI | The MPI cases run and pass in a CI lane | Not met: all 44 MPI cases skipped in the sampled Jenkins run; no sampled CI lane runs `rocalution-test-mpi-np2` |
| GPU lanes | Every GPU family that ships rocALUTION has a named lane and tier in [Supported Configurations](#supported-configurations), and each entry is checked against CI job records | Partly met: MI300 and Windows RDNA3 before merge in TheRock; MI200 and MI350 / MI355 before merge in Math CI (the internal AMD Jenkins) only; no CI lane for gfx908 |
| Host coverage | Two numbers reported to Codecov, each at or above the project target in `codecov.yml` (80%): the unit tests alone (flag `rocALUTION-unit`) and the union of the unit and integration tests (flag `rocALUTION`) | Partly met: both numbers are reported, but only by the Jenkins `codecov.groovy` job; no TheRock job uploads them |
| Sanitizers | A sanitizer lane that completes and can gate a merge | Not met: sampled ASAN nightlies did not finish (runners lost communication, and a 30-minute step budget stopped two hipSPARSE gfx950 shards); no test failure or sanitizer report was recorded, and nothing gates a merge |
| This document | Matches what CI runs, and is refreshed when the lanes change | Partly met: checked against CI job records on 2026-12-16; no refresh cadence is set, and the prose under each table names the sampled runs |

---

## Pre-submit / CI Gates

The presubmit gate is the monorepo **TheRock CI** GitHub Actions workflow
(`.github/workflows/therock-multi-arch-ci.yml`), which runs on every pull request and push to
`develop`. It calls TheRock's reusable multi-arch workflows, which resolve the changed projects
against `.github/repos-config.json` (see
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md)) and test only
those projects and their direct consumers (`-DTHEROCK_ENABLE_ROCALUTION=ON` + sparse + rand). By
default it runs the CTest **`standard`** category, which sets `ROCALUTION_EMULATION_REGRESSION=1` —
the regression subset in which GPU-heavy infrastructure suites (`backend`, MPI infra) skip
themselves and solver suites use reduced parameter sets. The other categories map to the emulation
vars: `quick` → `ROCALUTION_EMULATION_SMOKE=1`, `comprehensive` → `ROCALUTION_EMULATION_EXTENDED=1`,
`full` → complete parameter sweep (no emulation var). Labels widen the scope per PR:
`test_filter:comprehensive` / `test_filter:full` select a broader level, and `ci:gfx<family>` adds a
GPU family. rocALUTION has no `test:<project>` label yet, so a pull request that does not change
rocALUTION cannot add its tests that way. See
[`docs/ci_behavior_manipulation.md`](../../../../docs/ci_behavior_manipulation.md) for the other
labels. Doc-only changes (`*.md`, `docs/*`) skip CI.

The default PR run reaches MI300 on Linux and RDNA3 on Windows only. Which GPU families each CI
system reaches is in [Supported Configurations](#supported-configurations).

Internal AMD **Jenkins** pipelines (`.jenkins/`) run on Math CI, which reports
`mci/rocm-libraries/precheckin(rocalution)` and `mci/rocm-libraries/codecov(rocalution)` on pull
requests. Math CI replaces the node lists of the `.jenkins/` files with the architectures of its
machine config; for rocALUTION it is currently gfx90a, gfx942 and gfx950 on `ubuntu24-therock`. Each
pipeline runs three build variants one after another: default (`./install.sh -c`, HIP+OpenMP) on
every architecture, and host (`--host`) and MPI (`--host --mpi=on --no-openmp`), which are CPU-only,
once each on whichever of those agents is free. The host build keeps OpenMP with
`omp_get_max_threads()` threads, so its thread count depends on the agent it lands on, and a failure
that depends on the thread count can look intermittent.

> **Important nuance:** the Jenkins `runTestCommand` GTest filter is commented out, so those
> lanes run the **full** `rocalution-test` suite (no emulation subset), after
> `rocalution-unit-test` and `rocalution-unit-test-lifecycle`, which run unfiltered. The intended
> `*checkin*` / `*nightly*` filters match no current test names. The modern TheRock gate, by
> contrast, selects the subset through the `ROCALUTION_EMULATION_*` env var of the CTest category.

> **The Jenkins MPI variant does not run the MPI tests.** Its test step starts `rocalution-test`
> directly, not through `mpirun`. The `global_matrix/*` and `global_amg/*` cases skip themselves
> unless `mpirun` started the process, and `global_amg/*` and the `ghost_order` cases also need
> exactly two ranks. Only the CTest entry `rocalution-test-mpi-np2` starts two ranks. The Jenkins
> `precheckin(rocalution)` build #10 for #16733 skipped all 44 MPI cases, 40 of them because they
> need two ranks and 4 because they need an MPI launcher, and only three argument checks passed; the
> job was green. No sampled CI lane runs `rocalution-test-mpi-np2`: the TheRock nightly of
> 2026-12-15 ran three CTest entries on Linux gfx94X (`rocalution-test_comprehensive_suite`,
> `rocalution-unit-test` and `rocalution-unit-test-lifecycle`), and the Jenkins MPI variant does not
> use `mpirun`.

### Validation Gates and Ownership

| Validation Area | Required Before Merge | Owner | Notes |
|---|---|---|---|
| Build (HIP, host, static; MPI variant) | Yes | CI / DevOps | TheRock CI; Jenkins `precheckin` (Math CI) and legacy `debug`/`staticlibrary` |
| Unit / host-backend tests | Yes | Component team | The host-backend runs of `rocalution-test` are in the CTest `standard` category (regression subset). Both unit-test binaries are installed next to the installed `CTestTestfile.cmake` in `bin/rocalution`, which runs them in every category; the emulation variables do not apply to them |
| Integration tests | Yes | Component team | TheRock `standard` = regression subset (`ROCALUTION_EMULATION_REGRESSION=1`); Jenkins runs the full suite (filter commented out) |
| Formatting | Yes | CI / DevOps | Repo-wide `pre-commit` |
| Static analysis | No (informational) | CI / DevOps | `clang-tidy`, `codeql`, Jenkins `staticanalysis.groovy` |
| Code coverage | Codecov status | Component team / CI | `rocALUTION` and `rocALUTION-unit` project statuses fail under the 80% target in `codecov.yml`. Jenkins `codecov.groovy`. TheRock does not run this status. |
| ASAN | Separate lane | CI / DevOps | TheRock ASAN workflows + `BUILD_ADDRESS_SANITIZER`; no sanitizer result can gate a merge |
| Shared validation infra | N/A | TheRock team | Shared build/validation infrastructure |
| Release qualification | N/A | Component team + QA + TPM | Readiness and known-gap review |

**Jenkins build variants:** default `./install.sh -c` (HIP + OpenMP); host `./install.sh -c --host`;
MPI `./install.sh -c --host --mpi=on --no-openmp`. The test step runs `rocalution-unit-test`,
`rocalution-unit-test-lifecycle` and `rocalution-test`, in that order, from
`build/release/clients/staging` and stops at the first binary that fails. In the default build on
gfx90a, it then reruns all three with `HSA_XNACK=0` and `HSA_XNACK=1`. The `HSA_XNACK=1` run is the
only one that loads the `gfx90a:xnack+` code object. The host and MPI builds skip those runs.

### PR Test Classification

| Status | Applies to |
|---|---|
| Trusted gate | TheRock CI `standard` category (regression subset) on changed projects |
| Codecov project status | `rocALUTION` and `rocALUTION-unit` fail when coverage is under the 80% target in `codecov.yml`. TheRock does not run this status, and `develop` branch protection has not been confirmed to require it. |
| Informational | TheRock nightly / comprehensive results; Jenkins full-suite lanes |
| Unstable / flaky | No quarantine mechanism for `rocalution-test`; the unit tests skip known bugs with `KNOWN_BUG` |

**Flaky / known-bug policy:** in `rocalution-test`, there is **no `known_bugs.yaml`** and no test
uses a `known_bug` name. The `-*known_bug*` filter of the Jenkins coverage job matches nothing, and
there is no tracked quarantine list. This is a gap. The unit tests mark a case that a known bug breaks
with `KNOWN_BUG(reason)`. It skips the case with the reason in the normal run, and
`ROCALUTION_UNIT_TEST_RUN_KNOWN_BUGS=1` runs it, so whether a bug is fixed can be checked at any time
(see [Unit Testing Strategy](#unit-testing-strategy)). A `KNOWN_BUG` is for a bug of rocALUTION or of
a library it calls, never for a flaky test. A flaky test is not an acceptable permanent state; when
one appears it should be tagged and ticketed.

---

## Coverage

**Tool:** LLVM source-based coverage, as in rocSPARSE. `-DBUILD_CODE_COVERAGE=ON` requires a clang
compiler and instruments the host code of the library (the `rocalution_objects` that
`librocalution` and the unit tests are built from) and of `librocalution_hip` with
`-fprofile-instr-generate -fcoverage-mapping`; the device code and the tests themselves are not
instrumented. `install.sh
--codecoverage` selects `amdclang++` and requires a Debug or RelWithDebInfo build. Coverage
needs the shared library: CMake stops with `BUILD_SHARED_LIBS=OFF`, and `install.sh` rejects
`--static --codecoverage`. Complex
support stays on, so the unit tests cover the complex instantiations; `rocalution-test` tests
the real types only.

**How to build and run:**

```bash
./install.sh -cg --codecoverage
cd build/debug
make coverage_cleanup coverage GTEST_FILTER='*'
make coverage_split
# targets: coverage_analysis (profraw) -> coverage (llvm-profdata merge, llvm-cov export,
#          scripts/filter_lcov_exclusions.py, genhtml -> coverage-report/)
#          coverage_split writes coverage-unit.info and coverage-integration.info
```

`coverage_analysis` runs `rocalution-test` with `GTEST_FILTER`, then `rocalution-unit-test`
unfiltered, and the lifecycle tests through CTest, one process per test. The report combines all
of them. `ROCALUTION_CODE_COVERAGE=1` is set for the coverage run; it enables coverage-specific
parameter sets and is **required for `test_itersolver`** (skipped otherwise).

`scripts/filter_lcov_exclusions.py` drops `src/utils/*`, `src/base/host/host_io.*`, `clients/*`,
`/opt/*` and `/usr/*`, and applies the exclusion markers of the library sources:

* `LCOV_EXCL_START` / `LCOV_EXCL_STOP` and `LCOV_EXCL_LINE` exclude code that cannot run, such as
  the deprecated AMG interface and unreachable error branches.
* `LCOV_EXCL_BR_LINE` and `LCOV_EXCL_BR_START` / `LCOV_EXCL_BR_STOP` exclude only the branches of
  code that runs. The branches of the logging macros, whose MPI rank check is a branch at every
  call site, are excluded by default.
* Code that only runs with more than one process (the global matrix and vector, the parallel
  manager and their backend helpers) is marked with `COVERAGE_EXCL_NO_MPI_START` /
  `COVERAGE_EXCL_NO_MPI_STOP` and only excluded in builds without MPI.

The script also drops the line records of lines without code (blank lines, comments, braces and
preprocessor directives), which `llvm-cov` can report as missed. It fails, and removes the report,
when a source file cannot be read or its markers do not pair up: a START that is never closed, a
START inside an open block of the same kind, a STOP without a START, or a misspelled marker. Its
self-tests, `scripts/test_filter_lcov_exclusions.py`, run as part of `make coverage`. Jenkins
`codecov.groovy` uploads `coverage-report/coverage.info` as the Codecov flag `rocALUTION`.

`make coverage_split` (run after `make coverage`) does not rerun any test. It merges the unit-test
profiles (`rocalution-unit-test` and the lifecycle tests) and the `rocalution-test` profiles
separately and writes `coverage-report/coverage-unit.info` and
`coverage-report/coverage-integration.info`. Jenkins uploads `coverage-unit.info` as the Codecov
flag `rocALUTION-unit`. A failed `coverage_split`, or a missing `coverage-unit.info`, fails the
coverage job, and so does a lifecycle CTest run that finds no test. `coverage-integration.info` is
left for a local look and is not uploaded. The combined `rocALUTION` flag is `coverage.info`, which
includes both runs. `make coverage_cleanup` deletes `coverage-report/`, including the profiles and
reports of a previous run.

The flag rules are in the root [`codecov.yml`](../../../../codecov.yml). `rocALUTION` and
`rocALUTION-unit` carry forward, and each has a project status with an 80% target. Codecov reports a
failure when either flag is under 80%. A failed upload of the unit report does not fail the job.
`rocALUTION-unit` is then built from the nodes whose upload succeeded; if none did, Codecov posts no
`rocALUTION-unit` status for that commit and the carried-forward number stays. TheRock does not run
these statuses. Branch protection on `develop` has not been confirmed to require them.

**Code coverage vs. test coverage**:
* *Code coverage* = fraction of lines executed by the suite.
* *Test coverage* = fraction of intended functionality exercised (solvers × preconditioners × formats
  × backends × precisions × MPI). Host-only instrumentation does not capture the HIP device kernels, so measured
  code coverage understates GPU-path work.

**Scope:** measured on Linux only. Windows runs the tests (see [Supported
Configurations](#supported-configurations)) but produces no coverage report.

**Where the number comes from:** only the Jenkins `codecov.groovy` job (Math CI) produces and
uploads the `rocALUTION` and `rocALUTION-unit` reports. No TheRock job uploads this report today.

---

## Nightly Validation

The TheRock nightly (`therock-multi-arch-ci-nightly.yml`) runs the `comprehensive` category
(`ROCALUTION_EMULATION_EXTENDED=1`, timeout 4 h). The workflow lists Linux gfx94X and gfx950 and
Windows gfx1151 and builds gfx125X without testing it. In the nightlies sampled on 2026-12-10,
2026-12-12, 2026-12-14 and 2026-12-15, rocALUTION ran on Linux gfx94X and Windows gfx1151, not on
gfx950. No scheduled TheRock run selects the `full` sweep; the nightly runs `comprehensive`. A pull
request gets `full` only with `test_filter:full`.

Math CI has no `extended` job for rocALUTION (checked on 2026-12-15), so `extended.groovy` does not
run there. The Jenkins `precheckin` lane runs the full `rocalution-test` sweep: the name filter is
commented out and no `ROCALUTION_EMULATION_*` variable is set. The `codecov` lane uses the same
broad filter, but `runCoverageCommand` sets `ROCALUTION_CODE_COVERAGE=1`, so `test_cg.cpp`
instantiates size 7, omits size 63 and adds the host cases. Both lanes also run the two unit-test
binaries.

---

## Supported Configurations

Default GPU targets come from `GPU_TARGETS` in the root `CMakeLists.txt`.

**Backends.**

| Configuration | Validation Level | Notes |
|---|---|---|
| Linux + HIP backend | Full | Primary platform; runs on the GPU lanes below |
| Linux host / OpenMP backend | Full | `--host`; CPU-only, no GPU required; Jenkins runs it once per pipeline |
| Linux + MPI multi-node | Build only | Built in the Jenkins MPI variant (`--mpi=on`). `global_matrix/*` and `global_amg/*` cases need `mpirun`, and `global_amg/*` and `ghost_order` need exactly 2 ranks; the Jenkins test step does not use `mpirun`, so they skip. No sampled CI lane runs it (see [Known Gaps Summary](#known-gaps-summary)) |
| Windows + HIP backend | Partial | `rocalution-test` runs on RDNA3 before merge and on Strix Halo after merge, and runs solver checks against known solutions: CG compares the solution with the all-ones vector used to form the right-hand side. A faulty preconditioner can still let CG converge. `parameterized_preconditioner` and `parameterized_itilu0_history` skip under every `ROCALUTION_EMULATION_*` variable, so no scheduled TheRock run executes them. They run in `full` and in the Jenkins `precheckin` and `codecov` lanes, which are Linux only. The unit tests are not built on Windows, and MPI is not run |

**GPU lanes (HIP backend).** The table shows the **earliest tier** at which a GPU family runs
rocALUTION tests in each CI system. Before merge and After merge count only jobs that reached a GPU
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
* **Never:** this CI system does not run rocALUTION tests on it. A family that is Never in every
  column is not tested anywhere. A cell marked — means that column runs the family, but not at an
  earlier tier. Where the column does not run the family, the cell says Never.

| Lane | GPU | TheRock CI | Earlier tier from Math CI | Notes |
|---|---|---|---|---|
| Linux gfx94X | MI300 | Before merge | — | The default PR lane |
| Linux gfx950 | MI350 / MI355 | Only on some PRs | Before merge | Needs `ci:gfx950` (or `ci:test:gfx950`), or a gfx950 presubmit run whose project scope already includes this project when the temporary hipBLASLt / hipSPARSELt override is on; the TheRock nightly does not run this project there |
| Linux gfx90a | MI200 | Only on some PRs | Before merge | Needs `ci:gfx90a` in TheRock CI. Jenkins reruns the three binaries with `HSA_XNACK=0` and `HSA_XNACK=1`; the `HSA_XNACK=1` run loads the `gfx90a:xnack+` code object |
| Linux gfx908 | MI100 | Never | Never | The Jenkins pipelines do not run it either, so no CI system tests it |
| Linux gfx120X | RDNA4 | Downstream only | Never | |
| Linux gfx110X, gfx1151 | RDNA3, Strix Halo | Downstream only | Never | |
| Linux gfx1150 | Strix Point | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1153 | | Downstream only | Never | TheRock's family matrix sets a nightly test runner; no product name recorded here |
| Linux gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Linux gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Linux gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no test runner (build only) |
| Windows gfx110X | RDNA3 | Before merge | Never | The only Windows PR lane |
| Windows gfx1151 | Strix Halo | After merge (nightly) | Never | |
| Windows gfx120X | RDNA4 | Downstream only | Never | |
| Windows gfx103X | RDNA2 | Downstream only | Never | TheRock's family matrix sets a nightly test runner |
| Windows gfx1150 | Strix Point | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1152 | Krackan | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| Windows gfx1153 | | Never | Never | TheRock's family matrix sets no Windows test runner (build only); no product name recorded here |
| Windows gfx101X | RDNA1 | Never | Never | TheRock's family matrix sets no Windows test runner (build only) |
| gfx117X (Linux and Windows) | | Downstream only | Never | TheRock's own family matrix runs it on TheRock's nightly at the quick level, because of limited resources, and its release builds bypass tests. This repository's nightly does not list it |
| gfx125X (gfx1250) | MI455 | Never | Never | Built on pull requests and in the nightly, not tested: this repository's nightly sets no test runner for it, and TheRock's test configuration excludes gfx125X-dcgpu for these projects (known failures and hangs) |
| ASAN, full (Linux) | MI300 (gfx94X); MI350 / MI355 (gfx950) built only | After merge (nightly) | Never | Instruments host and device code (`xnack+` objects, run with `HSA_XNACK=1`). Since #17737 the nightly builds the `asan-debug` variant (full ASAN with debug info) for gfx94X and gfx950 only, and runs no gfx950 GPU tests: TheRock's family matrix tests gfx950 only on submodule bumps. Math CI has no ASAN lane (`.jenkins/` has no `asan.groovy`). See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| ASAN, host-only (Linux) | MI200 (gfx90a); other families built only | Only on some PRs | Never | Needs `ci:host-asan` on the pull request. gfx90a is built and tested by default, with no `ci:gfx90a` label. Any other `ci:gfx<family>` label adds that family to the host-ASAN build without testing it. gfx94X and gfx950 list a host-ASAN variant. gfx125X has one too, but TheRock excludes these projects' tests on gfx125X-dcgpu (see the gfx125X row). It does not instrument device kernels. Math CI has no host-only ASAN lane. See [ASAN / TSAN / Sanitizer Coverage](#asan--tsan--sanitizer-coverage) |
| gfx900 / gfx906 | | Never | Never | Older GCN/CDNA |

The "Earlier tier from Math CI" column comes from Math CI. Its `precheckin(rocalution)` job ran Test
stages on gfx90a, gfx942 and gfx950 for #16733 (merged 2026-12-09), plus the host and MPI variants
once each on one of those agents; there is no gfx908 and no RDNA stage. Its `codecov(rocalution)`
job ran its Test stage on gfx950 (#17192). The node lists in the `.jenkins/` files are older; Math
CI replaces them with its own machine configuration. A tier that comes only from Math CI would
disappear if Math CI stopped running this project.

**gfx950.** TheRock's pull-request CI builds gfx950. A pull request runs rocALUTION tests there when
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
2026-12-14 and 2026-12-15 ran other projects on gfx950. Math CI is what runs rocALUTION on gfx950
before merge. In the ASAN nightlies of 2026-12-12 and 2026-12-15, before #17737 stopped their gfx950
tests, no rocALUTION job finished: each
ended when the self-hosted runner lost communication during the Test step. No test failure or
sanitizer report was recorded.

**Explicitly not tested / guaranteed:**

- Non-listed gfx targets
- Any family that is Never in every column above.
- Windows coverage reports, the Windows unit tests, and Windows MPI (the `rocalution-test` suite
  itself does run on Windows: RDNA3 before merge, Strix Halo after merge)
- Global (MPI) stencil tests (`test_global_stencil.cpp` is commented out).

---

## ASAN / TSAN / Sanitizer Coverage

**AddressSanitizer:** `-DBUILD_ADDRESS_SANITIZER=ON` (`install.sh --address-sanitizer`, forces
`amdclang++`) builds with `-fsanitize=address -shared-libasan`, links with `lld`, defaults GPU
targets to `amdgcnspirv`, `gfx908:xnack+`, `gfx90a:xnack+` and `gfx942:xnack+` (an explicit
`GPU_TARGETS` replaces that list), and depends on `hip-runtime-amd-asan`. Device instrumentation
needs an `xnack+` target and XNACK enabled at run time (`HSA_XNACK=1`; on gfx908 / MI100 the node
also needs the `amdgpu.noretry=0` kernel parameter, which `HSA_XNACK=1` alone does not replace), so
a target without `xnack+` builds uninstrumented device code. So does the `amdgcnspirv` object: it
has no device instrumentation, and unlike rocSPARSE, rocALUTION does not reject that combination at
configure time. To build what the nightly builds for MI350, configure with
`CXX=/opt/rocm/bin/amdclang++ cmake -DBUILD_ADDRESS_SANITIZER=ON -DBUILD_CLIENTS_TESTS=ON -DGPU_TARGETS=gfx950:xnack+`,
which replaces the default list. `install.sh --address-sanitizer` sets that compiler and turns the
tests on; a plain CMake run does neither, and `-shared-libasan` is a clang driver option. Passing
`--toolchain toolchain-linux.cmake` also works, because it defaults `CXX` to `amdclang++`. Do not
append `gfx950:xnack+` to the default list, because that keeps `amdgcnspirv`. Since #17737 the
nightly builds the `asan-debug` variant (full ASAN with debug info) for gfx94X and gfx950 only, and
runs no gfx950 GPU tests: TheRock's family matrix tests gfx950 only on submodule bumps. In the ASAN
nightlies of 2026-12-12 and 2026-12-15, no rocALUTION job finished: each ended when the
self-hosted runner lost communication during the Test step. No test failure or sanitizer report was
recorded. A finished run would catch host and (xnack+) device memory errors. The PR opt-in
(`ci:host-asan`) covers host code only, per the repo's `docs/ci_behavior_manipulation.md`.

**Status:** the TheRock ASAN workflows are opt-in on PRs (`ci:host-asan`; gfx90a builds and runs its tests by default,
and another family needs its `ci:gfx<family>` label and builds without tests) and run nightly. In
the nightlies of 2026-12-12 and 2026-12-15 the sampled jobs for these libraries did not finish:
runners lost communication during the Test step, and two hipSPARSE gfx950 shards on 2026-12-12 hit
the 30-minute step timeout after passing cases. No test failure or sanitizer report was recorded, so
no sanitizer result can gate a merge yet.

**What is explicitly not covered:** TSAN, UBSAN, and MSAN are not wired into rocALUTION; non-xnack
device configurations are not ASAN-covered.

---

## Choosing the Right Test Type

| Scenario | What to add |
|---|---|
| New or changed backend operation (matrix format, vector, conversion, kernel) | A typed or backend × format case in the matching `clients/unittests/unit_test_<area>.cpp`, checked against an independent reference; add the operation to `implements()` if it is not native everywhere |
| New or changed `LocalMatrix` / `LocalVector` behaviour, including moves and fallbacks | A case in `unit_test_local_matrix.cpp` or `unit_test_local_vector.cpp` |
| New or changed precondition or fatal error | An `EXPECT_ASSERT_DEATH`, `EXPECT_LOGGED_EXIT` or `EXPECT_FATAL_ERROR` case in the unit tests |
| Change to initialization, shutdown or device selection | A case in `rocalution_unit_test_lifecycle.cpp`; a HIP failure path uses `ScopedHipFault` |
| Bug found but not fixed yet | A unit-test case of the intended behaviour, behind `KNOWN_BUG(reason)` after the checks it does not affect |
| New host-backend algorithm or fix (solver/preconditioner logic) | A parameterized host-backend case in `test_<component>.cpp`; runnable with `--host`, no GPU |
| New or changed GPU-backend behavior | A parameterized case exercised on the HIP backend, cross-checked against the host reference |
| New solver / preconditioner / AMG variant | A `test_<name>.cpp` with float and double `TEST_P` cases across backends; add matching sample if useful. A type added only to `preconditioner_type[]` reaches TheRock only through `test_filter:full`; to be tested before merge it also needs an entry in a solver's emulation list, for example `cg_precond` under `ROCALUTION_EMULATION_REGRESSION` in `test_cg.cpp` |
| MPI / multi-node change | A `global_*` or `parallel_manager` case (guarded by `SUPPORT_MPI`) |
| Bug fix | A regression case that fails before the fix |
| Performance-sensitive change | Run `rocalution-bench` before/after; render with `scripts/rocalution_bench_gnuplot_helper.py`; note the delta in the PR |

---

## Known Gaps Summary

| Gap | Regression risk | Impact | Mitigation today |
|---|---|---|---|
| No public/TheRock perf regression gate (PR or nightly) in this repo | Medium | Medium | Perf regression is tracked outside this repo; in-repo `rocalution-bench` + gnuplot for manual checks |
| No per-architecture perf baseline reproducible from this repo | Medium | Medium | Perf regression is tracked outside this repo; in-repo output files only |
| Tier not encoded in test names; legacy `*checkin*`/`*nightly*` filters match nothing | Medium | Medium | Tiering works via `ROCALUTION_EMULATION_*`; Jenkins runs full suite |
| No `known_bugs.yaml` / quarantine mechanism for `rocalution-test` | Medium | Medium | The unit tests skip known bugs with `KNOWN_BUG`; flaky tests handled ad-hoc |
| `rocalution-test` structure suites duplicate unit tests (see Integration Testing Strategy) | Low | Low | Both run; each suite is deleted once a review confirms that the unit tests cover it, after which only the unit tests check it |
| A clients-only build (`install.sh --clients-only`) cannot build the unit tests; the `rtest.xml` sets run only `rocalution-test` | Low | Medium | Neither runs in CI; the checks of the deleted structure suites run only through the unit-test binaries |
| Unit tests not built on Windows (they use POSIX calls such as `alarm`, and some helpers do not compile there) | Medium | Medium | Windows runs `rocalution-test` only |
| Device-code coverage not captured | Medium | Medium | Host-only LLVM coverage |
| The MPI cases skip unless `mpirun` starts two ranks, and the Jenkins MPI variant does not use `mpirun`: a CI run skipped all 44 cases and stayed green; the global stencil test is commented out | High | High | None today. Proposed: enable `SUPPORT_MPI` in one TheRock lane, and run `ctest -R rocalution-test-mpi-np2` (or `mpirun -np 2 ./rocalution-test` with the MPI filter) in the Jenkins MPI variant. |
| Several GPU families that ship have no pre-merge lane in TheRock CI: MI355 (a label, or a gfx950 presubmit run whose scope already includes this project), MI200, Radeon on Linux | High | High | MI300 and Windows RDNA3 are the pre-merge lanes; Math CI adds MI200 and MI355 (see [Supported Configurations](#supported-configurations)) |
| MI200 pre-merge coverage and the coverage upload depend on Math CI | High | High | None in TheRock CI today; update this document if the Math CI lanes change |
| MI100 has no lane. RDNA2 (gfx103X) and Strix Point (gfx1150) have a nightly test runner in TheRock's own family matrix, and this document cites no run record. Krackan (gfx1152) and RDNA1 (gfx101X) have no test runner. MI455 (gfx1250) has no test lane although the nightly builds it | Medium | High | Compile-only for gfx1250; no test plan yet for a new gfx target |
| The preconditioner suites skip in every scheduled TheRock tier, and the Chebyshev, mixed-precision and itersolver suites run only with `ROCALUTION_CODE_COVERAGE`. Windows runs none of them | High | High | The preconditioner suites run in `full` (`test_filter:full`) and in the Jenkins `precheckin` and `codecov` lanes on Linux. The other three run only in the Jenkins `codecov` lane |
| Windows runs only `rocalution-test`; the unit tests, MPI and coverage are Linux-only | Medium | Medium | Windows RDNA3 runs before merge; the unit tests are not built there |
| The ASAN lane does not run reliably, so no sanitizer result gates a merge | High | High | Nightly ASAN runs are advisory. Sampled jobs ended when the runner lost communication, or, for hipSPARSE gfx950 on 2026-12-12, when a 30-minute step budget stopped a passing `comprehensive` run. The lane has to finish reliably before merges can block on it |
| No TSAN/UBSAN/MSAN | Low | Medium | ASAN only |

---

## Owners and Review Cadence

**Review this document and the described testing strategy when:**
* A new solver, preconditioner, backend, or CI lane is added.
* The emulation-tier or CTest-category wiring changes.
* A regression escapes to a downstream consumer or a release.
* Before a major release, alongside the known-gap review.

The effectiveness of this testing strategy is measured by the reduction of entries in the Known Gaps Summary table over time.
