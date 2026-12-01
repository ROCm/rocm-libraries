# rocSOLVER Testing

This document describes how rocSOLVER is tested today, which signals gate a
merge, and how to run each part of the suite yourself. It follows the ROCm-wide
TESTING.md template and is written as a description of the current state rather
than an aspirational one.

## Component Overview

rocSOLVER is AMD's ROCm implementation of LAPACK. It sits in the math-libraries
layer above HIP and rocBLAS, and is consumed directly and through hipSOLVER.

Three architectural facts shape how it is tested:

**Correctness means agreement with a host LAPACK, on a GPU.** Each routine is
run on the device and compared against the same operation computed on the CPU,
or validated through the residual of the problem it solves. Almost nothing can
be verified without dispatching device work, so the suite is integration-heavy
by design and nearly every test needs a GPU.

**The test surface is combinatorial, and it is generated at compile time.**
Every routine exists across data layouts (single matrix, batched, strided
batched), precisions (real and complex, single and double) and, where
available, 32- and 64-bit index types. The cases are produced by C++ template
instantiation over size ranges declared in each test file. The complete suite
is far too large to run per change, so selecting tests by tier is not an
optimization but the normal way anything is run.

**Several routines have more than one implementation.** Some offer a GPU-only
and a hybrid CPU/GPU algorithm, the symmetric eigensolvers offer one- and
two-stage tridiagonalization, and a few features are compiled in only when a
`ROCSOLVER_ENABLE_*` flag is set (returning `rocblas_status_not_implemented`
otherwise). A single change can therefore touch several code paths, and the
tests instantiate each path explicitly rather than relying on a default.

Dependencies: HIP, rocBLAS and rocPRIM are required; rocSPARSE is optional
(`BUILD_WITH_SPARSE`) and enables the sparse re-factorization routines. The
clients additionally need a host LAPACK (reference LAPACK or OpenBLAS),
googletest, fmt and a Fortran compiler. CI infrastructure: `shared/ctest` and TheRock in the monorepo, and
Math CI, which consumes the Jenkins pipelines under `.jenkins/`.

## Development Workflow

What a developer typically does between a change and merge:

**1. Build** with clients enabled: `./install.sh -c` (add `-d` to build the
dependencies first). Binaries land under `build/release/clients/staging/`.
Build types, dependencies, GPU targets and the flags that change what the
tests exercise are under [Building the clients](#building-the-clients).

**2. Run the tests matched to the change.**

| You changed | Run this | Needs a GPU |
| --- | --- | --- |
| One routine | `rocsolver-test --gtest_filter='checkin*<ROUTINE>*'` | Yes |
| Shared internals under `library/src/include/` | `rocsolver-test --gtest_filter='checkin*'` | Yes |
| Sparse re-factorization | `rocsolver-test --gtest_filter='checkin*CSRRF*'` | Yes |
| A whole tier, as CI runs it | `ctest -L '^standard$'` from the build root | Yes |
| `rocsolver-bench` options or output | `ctest -R '^test-rocsolver-bench'` | Yes |
| Public headers | `test-header`, `test-rocsolver-dlopen` | No / Yes |
| Formatting only | `scripts/reformat-files <files>` | No |

**3. Add the right validation** -- see [Adding tests](#adding-tests) and
[Choosing the Right Test Type](#choosing-the-right-test-type).

**4. Open a PR** targeting `develop`, following [CONTRIBUTING.md](CONTRIBUTING.md).
Format first with `scripts/reformat-files <files>`, or install the git hooks
once with `scripts/install-hooks --get-clang-format` and let them format each
commit; both use the clang-format version that CI checks against. The
monorepo's `pre-commit` configuration excludes `projects/rocsolver/`.

**5. Watch CI** -- see [Pre-submit / CI Gates](#pre-submit--ci-gates).

---

The rest of this document has two layers: **testing mechanics** -- how the
clients, test patterns, categories and runners are wired -- and **testing
strategy** -- what is validated, what gates a merge, and what a contributor is
expected to add.

## Testing mechanics

How the rocSOLVER test clients are built and executed.

### Building the clients

`install.sh` is the Linux entry point and drives CMake; `rmake.py` is the
Windows equivalent. These notes cover what differs from a plain CMake build.

#### Enabling the test targets

Nothing test-related is built by default: `BUILD_TESTING` is `OFF`,
`BUILD_CLIENTS_TESTS` inherits it, and `BUILD_CLIENTS_EXTRA_TESTS` depends on
it. `./install.sh -c` turns all of them on, together with
`BUILD_CLIENTS_BENCHMARKS` and `BUILD_CLIENTS_SAMPLES`; `--clients-only` builds
the clients against an already installed library. Flags that change what the
tests exercise:

| Flag | Effect |
| --- | --- |
| `--no-sparse` | No rocSPARSE. The `refact` tests then `GTEST_SKIP()`; a clean run means skipped coverage, not validated behaviour. |
| `--address-sanitizer` | ASAN build; see [Sanitizer Coverage](#sanitizer-coverage). |
| `--codecoverage` | llvm-cov instrumentation; refused in Release. See [Coverage](#coverage). |
| `--cmake-arg` | Pass an argument to CMake, e.g. `-DWERROR=ON` as the Jenkins jobs do. |

#### Build types and output directories

| Flag | Build type | Directory |
| --- | --- | --- |
| (none) | Release | `build/release/` |
| `-g` | Debug; `ARMOR_LEVEL` defaults to 1 | `build/debug/` |
| `-k` | RelWithDebInfo | `build/release-debug/` |

Clients are staged under `<build dir>/clients/staging/`; CTest runs from
`<build dir>` itself.

#### Dependencies, and finding LAPACK

The library needs HIP, rocBLAS and rocPRIM, plus rocSPARSE unless built with
`--no-sparse` (`BUILD_WITH_SPARSE=OFF`). The clients additionally need a host
LAPACK, googletest, fmt and a Fortran compiler (`gfortran` by default).
`./install.sh -d` downloads and builds reference LAPACK, fmt and googletest
from source and installs them under `/usr/local`, elevating with `sudo` when
not run as root.

LAPACK is looked up in CMake config mode by default
(`ROCSOLVER_FIND_PACKAGE_LAPACK_CONFIG=ON`), which needs a `LAPACKConfig.cmake`.
Most distribution packages, Ubuntu's `liblapack-dev` included, do not ship one,
so configure fails even though a usable LAPACK is installed. Either switch to
module mode, which also finds an OpenBLAS-provided `liblapack.so`:

```bash
./install.sh -c --cmake-arg="-DROCSOLVER_FIND_PACKAGE_LAPACK_CONFIG=OFF"
```

or build reference LAPACK from source with `./install.sh -d -c`.

#### GPU targets and build time

Without `-a`, CMake builds for `gfx900`, `gfx906` and `gfx908` plus every
optional target the compiler supports -- gfx90a, gfx942, gfx950 and the gfx10,
gfx11 and gfx12 families -- which makes a full build slow. Restrict it to the
hardware you have, e.g. `-a gfx950`. `-n` additionally skips the small-size
optimized kernels, which cuts compile time further but is not representative
for performance. With `--address-sanitizer` the default list switches to the
`xnack+` targets (`gfx90a`, `gfx908`, `gfx942`, `gfx950`).

#### Monorepo checkout and CTest tiers

The tier entries are generated by `shared/ctest/TestCategories.cmake` in the
monorepo, which also needs Python3. From a checkout of `projects/rocsolver/`
alone the step is skipped silently: configure does not print
`-- rocSOLVER: YAML-based test categorization`, `ctest -N` lists 3 tests
instead of 9, and `ctest -L` matches nothing.

```bash
git sparse-checkout set projects/rocsolver shared
# reconfigure from a clean CMakeCache.txt, then:
ctest -N                 # expect 9 tests
```

### Client executables

Building with clients enabled stages these under `build/release/clients/staging/`:

| Client | Role |
| --- | --- |
| `rocsolver-test` | Correctness and argument validation via Google Test; the primary regression suite |
| `rocsolver-bench` | Performance measurement, with optional correctness checking, driven from the command line |
| `test-header` | Compiles the public headers standalone (C99 and self-containment) |
| `test-rocsolver-dlopen` | Loads the shared library through `dlopen` and resolves its symbols |
| `test-rocsolver-bench` | A Python `unittest` suite, registered with CTest, that checks `rocsolver-bench`'s own argument handling and output |
| `example-*` | Sample programs from `clients/samples/`; built, not run as tests |

`rocsolver-test` and `rocsolver-bench` share one body of test code and both
compare GPU results against a host LAPACK.

### Architecture overview

```
clients/gtest/<group>/<routine>_gtest.cpp     Google Test registration: size ranges,
        |                                     TEST_P cases, INSTANTIATE_TEST_SUITE_P tiers
        v
clients/common/<group>/testing_<routine>.hpp  per-routine harness: arguments, data,
        |                                     API call, host reference, verification
        |-- rocSOLVER API under test (GPU)
        `-- host LAPACK via lapack_host_reference.hpp (CPU)

clients/common/<group>/testing_<routine>.cpp  explicit template instantiation over
                                              layouts x precisions x index types

clients/gtest/test_categories.yaml  -->  shared/ctest  -->  one CTest entry per tier
```

**Compile-time expansion.** Coverage breadth is declared in C++: each
`*_gtest.cpp` lists its own size ranges per tier, and each `testing_<routine>.cpp`
instantiates the harness over the layouts, precisions and index types that
routine supports, through the `INSTANTIATE` / `FOREACH_*` macros in
`clients/common/misc/client_util.hpp`. There is no generated data file.

**Shared infrastructure.** `clients/common/misc/` holds the `Arguments` class,
the host-reference wrappers, the norm and verification helpers and the benchmark
dispatch table; `containers/` and `matrix_utils/` hold host/device vector and
matrix helpers. All of it is shared by both clients.

### Directory layout

| Path | Purpose |
| --- | --- |
| `clients/gtest/{auxiliary,lapack,refact}/` | Google Test entry points, one `<routine>_gtest.cpp` per routine |
| `clients/gtest/unit/` | Micro-tests of the clients' own helpers |
| `clients/gtest/*_gtest.cpp` | Standalone tests: logging, memory model, ASAN helpers, managed memory |
| `clients/gtest/test_categories.yaml` | CTest tier definitions (filters, labels, timeouts) |
| `clients/common/<group>/` | Harness bodies `testing_<routine>.hpp` and their instantiation `.cpp` files |
| `clients/common/misc/` | `Arguments`, `lapack_host_reference`, `norm.hpp`, `rocsolver_test.hpp`, `rocsolver_dispatcher.hpp`, `client_util.hpp` |
| `clients/common/containers/`, `matrix_utils/` | Host/device data containers and matrix utilities |
| `clients/benchmarks/` | `rocsolver-bench` source |
| `clients/extras/` | `test-header`, `test-rocsolver-dlopen`, `test_rocsolver_bench.py` |
| `clients/sparsedata/` | CSR matrices for the sparse re-factorization tests (`mat_*`, `posmat_*`) |
| `clients/samples/` | Example programs |
| `rtest.py` / `rtest.xml` | Legacy test-set driver |
| `scripts/perf/` | `perfoptim-suite` benchmark sweeps |
| `scripts/spdata/` | MATLAB/Octave generators for the sparse test data |
| `../../shared/ctest/` | Shared monorepo CTest framework (`TestCategories.cmake`) |
| `.jenkins/` | Math CI pipeline definitions (rocJenkins shared library) |

**Test data.** The sparse re-factorization tests locate their matrices through
`get_sparse_data_dir()`, which searches `$ROCSOLVER_TEST_DATA`, then
`<exe>/../share/rocsolver/test`, then `<exe>/sparsedata`, then the current
directory. The data is copied to the staging directory at build time and
installed under `<datadir>/rocsolver/test`.

### Test patterns

#### Harness function

Each routine has a templated `testing_<routine>(Arguments&)` in
`testing_<routine>.hpp`, plus helpers (`<routine>_checkBadArgs`, `_initData`,
`_getError`, `_getPerfData`). Typical flow:

1. If `m = n = 0`, run the bad-argument path instead: null handle, null
   pointers, invalid enum values and invalid sizes, each expected to return the
   matching `rocblas_status_*`.
2. Reject invalid sizes with `rocblas_status_invalid_size`; negative sizes
   exercise this.
3. Allocate host and device data and initialize it (singular inputs when
   `arg.singular` is set).
4. Call rocSOLVER on the GPU.
5. Compute the host reference with the same inputs, or form the residual of
   the solved problem.
6. When `arg.unit_check` is set, compare with a norm-based relative error and
   assert it against the tolerance (see [Verification](#verification)); when
   timing, report GPU and CPU times instead.

The same body is compiled into `rocsolver-bench`, where the assertion macros
expand to nothing, so one harness serves both clients.

#### Google Test glue

Each `<routine>_gtest.cpp` follows the same pattern:

- Size ranges are declared per tier: `matrix_size_range` for `checkin`,
  `large_matrix_size_range` for `daily`, `large_batch_size_range` for `weekly`.
- A setup function turns a parameter tuple into an `Arguments` object.
- `TEST_P` cases are named by precision and layout: `__float`, `__double`,
  `__float_complex`, `__double_complex`, with `batched__*` and
  `strided_batched__*` variants.
- Every fixture's `TearDown()` asserts `hipGetLastError() == hipSuccess`, so a
  test cannot pass with an error pending on the device.
- `INSTANTIATE_TEST_SUITE_P` names the tier: its first argument is
  `checkin_lapack`, `daily_lapack`, `weekly_lapack` or `known_bug`, giving full
  names like `checkin_lapack/SYGVDX.batched__float/30`.

Standalone tests not tied to a routine (logging, memory model, handle-level
argument validation) are plain `TEST_F`/`TEST` fixtures. They carry the tier
prefix in the class name instead -- `checkin_misc_LOGGING`, for example. A
fixture with no `checkin_`/`daily_`/`weekly_` prefix compiles and runs, but no
CI tier selects it.

#### Algorithm variants and feature flags

Where a routine has more than one implementation, each is instantiated as its
own suite rather than left to a default:

- Routines with a hybrid CPU/GPU path (`gesvd`, `bdsqr`, `syev`/`heev`,
  `steqr`) define a GPU-only fixture and a parallel `*_HYBRID` fixture from the
  same `alg_mode`-templated base.
- The symmetric eigensolvers `syevd`/`heevd` and `sygvd`/`hegvd` add the one-
  versus two-stage tridiagonalization choice (`hetrd_alg_mode`) as a parameter
  axis.
- Features behind `ROCSOLVER_ENABLE_*` flags (`CHOLQR`, `EIGENSOLVERS_64`,
  `HESSENBERG`, `EIG_2STAGE`) are mirrored into the clients; when a flag is off,
  the harness asserts that the routine returns `rocblas_status_not_implemented`.

#### Verification

The reference is whatever host LAPACK CMake found (reference LAPACK or
OpenBLAS), wrapped by `clients/common/misc/lapack_host_reference.hpp`
(`cpu_getrf`, `cpu_lange`, `cpu_gemm`, ...); helpers with no LAPACK equivalent
live in `cpu_blas.hpp`. Not every routine is compared entry by entry; some are
validated by the residual of the problem they solve.

The error metric is relative and norm-based: `norm_error()` in `norm.hpp`
promotes both matrices to double precision and returns
`||gold - computed|| / ||gold||` in the one, infinity or Frobenius norm
(`'O'`, `'I'`, `'F'`; Frobenius is usual). `norm_error_upperTr` / `_lowerTr`
zero the opposite triangle first.

Tolerances are multiples of machine epsilon (`rocsolver_test.hpp`):

```cpp
#define ROCSOLVER_TEST_CHECK(T, max_error, tol) EXPECT_LE((max_error), (tol)*get_epsilon<T>())
#define ROCSOLVER_TEST_CHECK2(err2, err1)       EXPECT_LE((err2), (err1))
```

By convention `tol` is a problem dimension, so the check reads "error at most
n epsilons", e.g. `ROCSOLVER_TEST_CHECK(T, max_error, min(m, n))`. Both macros
are empty under `ROCSOLVER_CLIENTS_BENCH`.

Behaviour is controlled by flags on `Arguments` (`rocsolver_arguments.hpp`):

| Flag | Default in tests | Effect |
| --- | --- | --- |
| `unit_check` | 1 | Performs the tolerance assertion. |
| `norm_check` | 0 | Computes and prints the error without asserting. Set by `rocsolver-bench -v`. |
| `hash_check` | 0 | Prints deterministic hashes of inputs/outputs for reproducibility comparisons. |
| `singular` | 0 | Feeds degenerate/singular matrices. |
| `perf` | 0 | GPU timing only; skips the host reference. |

`Arguments` also checks that every command-line argument was consumed, so a
misspelled benchmark option is an error rather than a silent no-op.

#### Test categories

`clients/gtest/test_categories.yaml` groups gtest name patterns into tiers
(`quick`, `standard`, `comprehensive`, `full`, and the `ffm-*` variants), each
with labels and a timeout. At configure time the monorepo's
`shared/ctest/TestCategories.cmake` turns each tier into its own CTest entry,
`rocsolver-test_<tier>_suite`, with that tier's `--gtest_filter` baked in. This
is what CI selects by label, and what `ctest -L` selects locally.

The YAML is the contract and changes to meet CI needs; the tier table in
[PR Test Classification](#pr-test-classification) is a snapshot. `standard`,
`comprehensive` and `full` are prefix matches (`checkin_*`, `daily_*`,
`weekly_*`), so a correctly named test joins them automatically; `quick` and
`ffm-*` are hand-curated allowlists and need an explicit entry.

### Running tests

#### Direct `rocsolver-test`

```bash
cd build/release/clients/staging
./rocsolver-test --gtest_filter='checkin*GETRF*'      # one routine
./rocsolver-test --gtest_filter='checkin*'            # the checkin tier
./rocsolver-test --gtest_filter='daily*GEQRF*'        # large sizes, one routine
./rocsolver-test --help
```

Filters are case-sensitive and routine names are upper case.

Note: every invocation, including `--gtest_list_tests`, queries the device and
initializes rocBLAS before printing anything past the version banner. On a
heavily loaded machine this can take minutes; it is not a hang.

#### CTest (`shared/ctest`)

```bash
cd build/release                       # the build root, not clients/staging
ctest -N                               # list what is registered
ctest -L '^standard$'                  # one tier, by label
ctest -R rocsolver-test_quick_suite    # one tier, by name
ctest -R '^test-rocsolver-bench'       # the bench self-test
```

Run from the build root (or pass `--test-dir build/release`); from `staging`
CTest finds no tests and reports no error. Anchor label patterns: `-L` is a
regular expression, so a bare `quick` also selects `ffm-quick` and `full`
selects `ffm-full`. The tier entries exist only when the monorepo's `shared/`
is present -- see [Monorepo checkout and CTest tiers](#monorepo-checkout-and-ctest-tiers).
After install the same selection works from `bin/rocsolver/`.

#### `rtest.py`

A driver that predates the CTest tiers and remains in use:

```bash
./rtest.py -t psdb                    # checkin*-*known_bug*
./rtest.py -t osdb                    # daily*-*known_bug*
./rtest.py -t hmm                     # *MANAGED_MALLOC*-*known_bug*
./rtest.py --emulation smoke          # also: regression, extended
```

#### Benchmarking

`rocsolver-bench` runs any routine in the dispatch table and reports timing:

| Option | Meaning |
| --- | --- |
| `-f`, `--function` | Routine to run |
| `-r`, `--precision` | `s`, `d`, `c`, `z` |
| `--batch_count`, `-i`/`--iters` | Batch size; timed iterations |
| `--perf 1` | GPU timing only, no host reference (much faster) |
| `-v`, `--verify 1` | Compare against the host reference and print the error |
| `--mem_query 1` | Report the required device workspace instead of running |
| `--profile N`, `--profile_kernels` | Per-kernel profile logging to depth N |
| `--alg_mode`, `--hetrd_alg_mode` | Select the GPU-only/hybrid or one-/two-stage algorithm |
| `--hash 1` | Print deterministic hashes instead of errors |

```bash
./rocsolver-bench -f geqrf_strided_batched -r d -m 30 -n 30 --lda 30 \
                  --strideA 900 --strideP 30 --batch_count 100 --perf 1
```

Output is a two-row `Arguments:` / `Results:` table; `gpu_time_us` is a time in
microseconds, lower is better. For sweeps, `scripts/perf/perfoptim-suite` runs
sets of routines across precisions and size classes and writes one CSV per
routine and precision (`./perfoptim-suite -h`).

### Useful environment variables

| Variable | Purpose |
| --- | --- |
| `ROCSOLVER_TEST_DATA` | Directory holding the sparse CSR test matrices. |
| `ROCSOLVER_TEST_DEBUG` | Keep temporary log files when a logging test fails. |
| `HSA_XNACK=1` | Required for the managed-memory (HMM) tests. |
| `ROCSOLVER_LOG_PATH`, `ROCSOLVER_LOG_TRACE_PATH`, `ROCSOLVER_LOG_BENCH_PATH`, `ROCSOLVER_LOG_PROFILE_PATH` | Logging destinations; see `docs/howto/logging.rst`. |
| `LLVM_PROFILE_FILE`, `GTEST_LISTENER` | Used by the coverage targets. |

### Adding tests

**A new routine** needs four things: `clients/common/<group>/testing_<r>.hpp`
(harness) and `testing_<r>.cpp` (instantiation); `clients/gtest/<group>/<r>_gtest.cpp`
(size ranges and `INSTANTIATE_TEST_SUITE_P` for `checkin_lapack` and
`daily_lapack`); and an entry in `clients/common/misc/rocsolver_dispatcher.hpp`
so `rocsolver-bench` can run it. Two CMake lists must be updated by hand: the
`testing_<r>.cpp` source in `clients/CMakeLists.txt`, and the `<r>_gtest.cpp`
source in `clients/gtest/CMakeLists.txt`. Missing the second compiles cleanly
and silently leaves the tests out of `rocsolver-test`.

**A standalone test** (not tied to a routine) is a plain `TEST_F`/`TEST`
fixture added to the `others_test_source` list in `clients/gtest/CMakeLists.txt`.
Name the fixture `checkin_misc_<Name>` so a tier selects it, and check
`test_categories.yaml` if it must also appear in a hand-curated tier such as
`quick`.

**Formatting.** The format check in Math CI uses clang-format 13; a newer
system version formats some constructs differently and the check rejects the
result. `scripts/install-hooks --get-clang-format` downloads that version into
the git hooks directory and installs a post-commit hook that reformats each
commit (`scripts/uninstall-hooks` removes it). `scripts/reformat-files <files>`
runs the same steps on demand, preferring the downloaded binary: clang-format on
C/C++ sources, plus trailing-whitespace, final-newline, copyright-year and
non-ASCII fixes on all text files. Avoid a bare `clang-format` from `PATH`.
The monorepo's `pre-commit` configuration excludes `projects/rocsolver/`.

## Testing Strategy and Layers

### Unit Testing Strategy

rocSOLVER's unit-scoped tests cover library mechanics and the clients' own
infrastructure rather than numerics, and are a small fraction of the suite:

| Test | Location | What it covers |
| --- | --- | --- |
| Infrastructure micro-tests | `clients/gtest/unit/` | The clients' own helpers: `gemm`, `gerand`, `herand`, `syrand`, `hbrand`. |
| Device memory model | `clients/gtest/memory_model_gtest.cpp` | The rocBLAS device-memory model: size queries, user-owned workspaces. |
| Logging | `clients/gtest/logging_gtest.cpp` | Trace/bench/profile logging output, driven through `ROCSOLVER_LOG_*` env vars. |
| ASAN helpers | `clients/gtest/asan_helpers_gtest.cpp` | The `ROCSOLVER_ASAN_VALUE` block-size substitution used under ASAN. |
| Managed memory (HMM) | `clients/gtest/managed_malloc_gtest.cpp` | Unified/managed allocations. Requires an XNACK-capable device and `HSA_XNACK=1`. |

Argument validation is covered per routine by the bad-argument path of each
harness (see [Harness function](#harness-function)).

### Integration Testing Strategy

The bulk of the suite. Each routine is run end to end on the GPU, across every
layout, precision, index type and algorithm it supports, and compared against
the host reference or validated through a residual, as described under
[Test patterns](#test-patterns). The tiers exist because this is far too much
to run per change: `checkin` sizes are chosen to finish within the pre-submit
budget, `daily` sizes exercise the blocked and multi-kernel paths that only
appear at scale, and `weekly` covers very large matrices and batch counts.

### Build-Time Validation

Some correctness is enforced before anything runs:

- **`-DWERROR=ON`** -- used by the Jenkins precheckin and static jobs, so new
  compiler warnings fail the build there.
- **`ARMOR_LEVEL`** (`cmake/armor-config.cmake`) -- defaults to 1 in Debug and 0
  otherwise. Level >= 1 adds `_FORTIFY_SOURCE=1` (unless ASAN is on),
  `_GLIBCXX_ASSERTIONS` and `ROCSOLVER_VERIFY_ASSUMPTIONS`; level >= 2 adds
  `_GLIBCXX_DEBUG`. Applied to `rocsolver`, `rocsolver-test` and
  `rocsolver-bench`.
- **`test-header`** -- compiles the public headers standalone to catch C99 and
  self-containment regressions.
- **`test-rocsolver-dlopen`** -- confirms the shared library loads and resolves
  its symbols via `dlopen`.

The last two are built only with `-DBUILD_CLIENTS_EXTRA_TESTS=ON`, which
`install.sh -c` sets.

### Performance and Benchmarking Testing

Performance is measured with `rocsolver-bench` and the `perfoptim-suite` sweeps
(see [Benchmarking](#benchmarking)). Measurement is on demand: there is no
automated performance comparison on pull requests or on a nightly cadence, and
no baseline is stored in the repository. The benchmark client's own argument
handling and output are tested by `test-rocsolver-bench`.

## Pre-submit / CI Gates

rocSOLVER is validated by two systems: the GitHub checks driven by TheRock, and
the Math CI jobs defined under `.jenkins/`. They run different filters on
different hardware.

### Validation Gates and Ownership

| Validation | Blocking on GitHub? | Where it runs | Owner |
| --- | --- | --- | --- |
| Build (Linux, Windows) | Yes | TheRock Multi-Arch CI | TheRock |
| `checkin` test subset | Yes | TheRock Multi-Arch CI | rocSOLVER |
| ASAN build and test | Yes | TheRock Multi-Arch CI ASAN | TheRock / rocSOLVER |
| PR description policy | Yes | Libraries PR Bot | ROCm repo policy |
| `pre-commit` | Yes (but a no-op for rocSOLVER paths) | GitHub Actions | ROCm repo policy |
| Precheckin (`checkin*`) | No -- internal | Jenkins | rocSOLVER |
| Extended (`daily*`) | No -- internal, nightly | Jenkins | rocSOLVER |
| Static build + format check | No -- internal | Jenkins | rocSOLVER |
| Static analysis | No -- internal, weekly | Jenkins | rocSOLVER |
| Code coverage | No -- reported, not blocking | Codecov | rocSOLVER |
| Performance | No -- not automated | local only | rocSOLVER |

**1. TheRock Multi-Arch CI (GitHub).** There is no rocSOLVER-specific workflow
or path filter. rocSOLVER is picked up by the generic "Configure Changed
Projects" job in `.github/workflows/therock-multi-arch-ci.yml` (at the
super-repo root), which maps changed paths to projects via
`.github/repos-config.json`. The aggregated gating check is
**"Multi-Arch CI Summary"**.

The test commands live in TheRock, not here. TheRock selects which tests to run
by **CTest label** -- `quick`, `standard`, `comprehensive` or `full` -- against
the `CTestTestfile.cmake` installed to `bin/rocsolver/`. You can run exactly
what CI runs:

```bash
ctest -L '^standard$'    # the checkin tier; also quick, comprehensive, full
```

A pull request touching `projects/rocsolver/**` runs **`standard`** -- that is,
`checkin_*`. Nightly and other scheduled runs select their tier in the workflow
definition.

rocSOLVER's side of the contract is `clients/gtest/CMakeLists.txt`, which
generates one labelled `rocsolver-test_<category>_suite` entry per category in
`clients/gtest/test_categories.yaml`. It needs the super-repo's `shared/` -- see
[Monorepo checkout and CTest tiers](#monorepo-checkout-and-ctest-tiers).

The installed file holds those six suites only, so `test-rocsolver-dlopen` and
`test-rocsolver-bench` are not run this way.

A companion workflow, `therock-multi-arch-ci-asan.yml`, runs on every pull
request as well; see [Sanitizer Coverage](#sanitizer-coverage).

**2. Jenkins (internal).** Defined by `.jenkins/*.groovy` in this project:

| Job | Build | Filter | Timeout |
| --- | --- | --- | --- |
| `precheckin.groovy` | `./install.sh -c --cmake-arg -DWERROR=ON` | `checkin*` | 45 min |
| `extended.groovy` | same | `daily*` | 420 min |
| `static.groovy` | `VERBOSE=1 ./install.sh -c --cmake-arg -DWERROR=ON --static` | `checkin*` | -- |
| `debug.groovy` | `./install.sh -c -g` | build only | -- |
| `staticanalysis.groovy` | -- | format check + static analysis, weekly (`0 1 * * 0`) | -- |

The shared test step (`.jenkins/common.groovy`) is:

```bash
./rocsolver-test --gtest_output=xml --gtest_color=yes --gtest_filter=${gfilter}
if [ -f ./test-rocsolver-dlopen ]; then ./test-rocsolver-dlopen --gtest_color=yes; fi
HSA_XNACK=1 ./rocsolver-test --gtest_filter=*MANAGED_MALLOC* || true   # gfx90a only
CTEST_OUTPUT_ON_FAILURE=1 ctest -R '^test-rocsolver-bench'
```

These jobs honour pull request labels: `noOptimizations` adds `-n`,
`ci:no-sparse` adds `--no-sparse`, and `gfxall` builds every architecture.

**3. Libraries PR Bot.** A deterministic, rule-based policy checker -- no LLM
involved -- documented in the super-repo's
[docs/LIBRARIES_PR_BOT_FAQ.md](../../docs/LIBRARIES_PR_BOT_FAQ.md). For
rocSOLVER the relevant rules are:

- **PR description (blocking).** The body must be at least 30 characters and
  contain a tracking reference (`JIRA ID : X`, `Closes #123`, a bare `#123`, or
  an issue URL). Failing this adds a `Not ready to Review` label.
- **Unit test (warning only).** A pull request touching code is expected to
  touch a test file. rocSOLVER's tests satisfy this via the `*_gtest.*` and
  `testing_*` filename patterns, even though they live in `clients/gtest/`
  rather than `test/gtest/`.
- **Forbidden files (warning only)** -- keys, certificates, binaries.

**4. Other GitHub automation.** `.github/labeler.yml` applies the
`project: rocsolver` label to any change under `projects/rocsolver/**`.
`.github/skip-ci-config.toml` means documentation-only changes (`*.md`, `*.rst`,
`projects/*/docs/*`) do not trigger a build.

### PR Test Classification

Test suites are named by cadence tier. For a parameterized LAPACK test the
prefix is the first argument to `INSTANTIATE_TEST_SUITE_P`, so a full test name
looks like `checkin_lapack/SYGVDX.batched__float/30`. A plain `TEST_F`/`TEST`
fixture (argument-validation and infrastructure tests) carries the same prefix
directly in the class name instead, e.g. `checkin_misc_LOGGING` in
`logging_gtest.cpp`. Either way, the category patterns below match the
resulting gtest name -- a fixture with no `checkin_`/`daily_`/`weekly_` prefix
compiles and runs, but never in CI.

| Prefix | Meaning |
| --- | --- |
| `checkin_lapack` | Small sizes. Fast enough to gate a pull request. |
| `daily_lapack` | Larger sizes, from `large_matrix_size_range`. Nightly. |
| `weekly_lapack` | Very large matrices and batch counts. |
| `known_bug` | Reproducers for accepted, open defects. Excluded from most runs. |

`clients/gtest/test_categories.yaml` maps those prefixes onto the CTest
categories that CI selects:

| Category | Patterns | Labels | Timeout |
| --- | --- | --- | --- |
| `quick` | A hand-curated list of `checkin*` patterns, excluding `*LARFB*` and `*known_bug*` | `quick`, `pre-commit`, `smoke` | 300 s |
| `standard` | `checkin_*` | `standard`, `pr`, `precheckin` | 2700 s |
| `comprehensive` | `daily_*` | `comprehensive`, `nightly`, `extended` | 25200 s |
| `full` | `checkin_*`, `daily_*`, `weekly_*` | `full`, `weekly`, `all` | 28800 s |
| `ffm-quick` / `ffm-full` | 4 patterns -- `STEDC` float, `GETF2` float-complex, `POTF2` double-complex, `GEQR2` double | `ffm-quick` / `ffm-full` | 7200 s |

All categories exclude `*DISABLED*`. `standard`, `comprehensive` and `full`
are prefix matches, so a correctly named test joins them automatically;
`quick` and the `ffm-*` tiers are hand-curated allowlists. This table is a
snapshot -- `test_categories.yaml` is the contract and changes to meet CI
needs. How the tiers become CTest entries, and how to run one, is under
[Test categories](#test-categories) and [Running tests](#running-tests).

### Flaky Tests and Known Bugs

The `known_bug` suite prefix is the quarantine mechanism. A test that reproduces
an accepted, open defect is instantiated under that prefix instead of
`checkin_lapack`, which keeps the reproducer in the tree and runnable while
excluding it from gating runs.

`*known_bug*` is excluded by `rtest.xml` and by the `quick` and `ffm-*`
categories. The `standard` and `comprehensive` categories exclude only
`*DISABLED*`; the `known_bug` prefix does not match their `checkin_*` / `daily_*`
patterns, so those suites are not selected there either.

There is no retry-on-failure mechanism, no automatic quarantine, and no
flakiness dashboard.

### Coverage

Coverage instrumentation exists and is llvm-cov based, but is run manually:

```bash
./install.sh -c -g --codecoverage
cd build/debug
make coverage GTEST_FILTER='checkin*'     # also: coverage_cleanup, coverage_analysis, coverage_output
```

This produces `coverage-report/coverage.info` in lcov format, via
`LLVM_PROFILE_FILE` -> `llvm-profdata merge -sparse` -> `llvm-cov export`
It requires `llvm-profdata` and `llvm-cov`.

A coverage build runs in CI, and Codecov posts a `project/rocSOLVER` check on
every pull request against the 80% target declared in the super-repo's
`codecov.yml`. **Currently, this check is informational and does not gate a
merge** -- it is not in the required-checks list, so a PR can land below
target. Gating may be enforced in the future.

Two constraints apply ROCm-wide and would shape any number that is produced:

- CI cannot yet merge coverage results across multiple GPU runs, so a figure
  gathered from a single runner understates architecture-specific paths.
- Host-side coverage tooling does not accurately capture device code. Device
  coverage via `--offload-new-driver` is being prototyped under RFC0013.

### Nightly and Extended Validation

| Cadence | What runs | Where |
| --- | --- | --- |
| Per pull request | `checkin`-tier tests, ASAN build/test | GitHub |
| Per pull request | `checkin*` on the Jenkins node set | Jenkins |
| Nightly | `daily*` (`extended.groovy`, 7 h budget) | Jenkins |
| Nightly | `therock-multi-arch-ci-nightly.yml`, ASAN nightly | GitHub |
| Weekly (Sun 01:00) | Format check and static analysis | Jenkins |
| Ad hoc | `weekly_lapack` tier, performance sweeps | Manual |

### Supported Configurations

| Where | Architectures | Tested or build-only |
| --- | --- | --- |
| GitHub, Linux | `gfx94X`, `gfx950` | Built and tested |
| GitHub, Linux | `gfx125X` | Build only -- no test hardware available |
| GitHub, Windows | `gfx110X` | Built and tested |
| Jenkins | gfx900, gfx906, gfx908, gfx90a | Built and tested |

The managed-memory tests additionally require a device supporting HMM and
`HSA_XNACK=1`; Jenkins runs them on gfx90a only, and tolerates their failure.

## Sanitizer Coverage

**AddressSanitizer** is supported and gated. `-DBUILD_ADDRESS_SANITIZER=ON`
(`install.sh --address-sanitizer`) switches the GPU target list to xnack-enabled
targets -- `gfx90a:xnack+`, `gfx908:xnack+`, `gfx942:xnack+`, `gfx950:xnack+` -- and suppresses `_FORTIFY_SOURCE`
(`cmake/armor-config.cmake`).

ASAN materially changes the library's resource budget, so rocSOLVER adapts to it
rather than just tolerating it. `library/src/include/asan_helpers.hpp` defines
`rocsolver_enable_asan` and `ROCSOLVER_ASAN_VALUE(asan_val, normal_val)`, which
substitutes smaller block sizes and thread counts under instrumentation (for
example `IAMAX_THDS`, `ROCSOLVER_TRSM_MAX_THREADS`, `GETF2_SSKER_MAX_M`). That
substitution is itself tested by `clients/gtest/asan_helpers_gtest.cpp`. Both
clients print a kernel warning at startup when built with ASAN
(`print_asan_kernel_warning()`).

ASAN runs on GitHub via `therock-multi-arch-ci-asan.yml`, which triggers on every
pull request; TheRock selects a faster host-only ASAN configuration for pull
request events and the full device-side instrumentation for manual dispatch.
`therock-multi-arch-ci-asan-nightly.yml` covers the scheduled run. The Jenkins
ASAN job remains a commented-out TODO (`.jenkins/common.groovy`).

**ThreadSanitizer, UBSan and MemorySanitizer are not configured** for rocSOLVER
in either CI system or in the build.

## Static Analysis

| Tool | Status |
| --- | --- |
| `clang-format` | Configured (`.clang-format`). Enforced by the Math CI `static` and `staticanalysis` jobs (`formatCheck = true`), which use clang-format 13; `scripts/get-clang-format` fetches the same version for local use. **Not** enforced by GitHub CI. |
| Jenkins static analysis | Weekly (`staticanalysis.groovy`, Sundays 01:00). The analyzer itself lives in the external rocJenkins shared library. |
| `pre-commit` | The GitHub `pre-commit` check runs on every pull request, but rocSOLVER paths are listed in the top-level `exclude:` block of the super-repo `.pre-commit-config.yaml`. No hook -- including `clang-format` -- inspects rocSOLVER files, and the check reports success. The opt-in procedure is in the super-repo `CONTRIBUTING.md`. |
| `clang-tidy` | No `.clang-tidy` in this project, and rocSOLVER is not in the opted-in library list of `.github/workflows/clang-tidy.yml`. |
| CodeQL | Scheduled weekly, and configured for Python and GitHub Actions only -- it does not analyze rocSOLVER C++. |

## For New Contributors

Build with `./install.sh -c`, then run
`./build/release/clients/staging/rocsolver-test --gtest_filter='checkin*'`
before opening a pull request. The full suite is large; filter aggressively
while developing.

### Choosing the Right Test Type

| You are... | Do this |
| --- | --- |
| Adding a routine | See [Adding tests](#adding-tests): harness, instantiation, gtest file, dispatcher entry, and both CMake lists. |
| Adding a standalone test | See [Adding tests](#adding-tests): a `checkin_misc_<Name>` fixture in `others_test_source`. |
| Fixing a numerical bug | Add the failing dimensions to that routine's `matrix_size_range` so the reproducer runs in the `checkin` tier. |
| Fixing an argument-handling bug | Extend the routine's `<r>_checkBadArgs()`. |
| Changing algorithm selection | Confirm both the GPU-only and hybrid (or one- and two-stage) suites cover the change. |
| Making a performance change | Run `rocsolver-bench --perf 1` before and after. |
| Adding a routine behind a feature flag | Confirm the harness asserts `rocblas_status_not_implemented` when the flag is off. |
| Hitting an accepted open defect | Move the reproducer to a `known_bug` suite and link the tracking issue. |

New test cases should be small enough for the `checkin` tier unless they
genuinely need size -- the `checkin` budget is 45 minutes for the whole suite.

## Owners and Review Cadence

rocSOLVER paths are owned by `@ROCm/solvers-reviewers`, with
`@ROCm/solvers-docs-reviewers` added for documentation and the public headers
(see the root `.github/CODEOWNERS`). Update this document when test tiers, the
CTest categories or CI gates change.

## Further Reading

- [CONTRIBUTING.md](CONTRIBUTING.md) -- pull request process, style, test basics
- [docs/howto/clients.rst](docs/howto/clients.rst) -- testing and benchmarking clients
- [docs/installation/build.rst](docs/installation/build.rst) -- build options
- [docs/reference/env_variables.rst](docs/reference/env_variables.rst) -- environment variables
- [docs/howto/logging.rst](docs/howto/logging.rst) -- logging
- [scripts/perf/README.md](scripts/perf/README.md) -- performance scripts
- [Libraries PR Bot FAQ](../../docs/LIBRARIES_PR_BOT_FAQ.md) -- super-repo pull request policy
- [rocBLAS TESTING.md](../rocblas/TESTING.md) -- sibling component, same template
