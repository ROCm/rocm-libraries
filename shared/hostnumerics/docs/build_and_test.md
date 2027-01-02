# Building and using HostNumerics

## Build and test

The standalone build requires CMake 3.25.2 or newer and a C++20 compiler with
OpenMP. With Clang on Linux, install the matching LLVM OpenMP runtime, such as
Ubuntu's `libomp-18-dev` for Clang 18. The commands below use Ninja.
The Python module also needs Python 3.10 or newer with development headers and
nanobind. The Python test suite also requires NumPy and `ml_dtypes`. From the
repository root, the following creates a virtual environment and build directory
outside the source tree:

```shell
hostnumerics_venv="$PWD/../venvs/hostnumerics"
hostnumerics_build="$PWD/../builds/hostnumerics"
python3 -m venv "$hostnumerics_venv"
"$hostnumerics_venv/bin/python" -m pip install nanobind==3.0.1 numpy ml_dtypes

cmake -S shared/hostnumerics -B "$hostnumerics_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$hostnumerics_venv/bin/python" \
  -DHOSTNUMERICS_BUILD_TESTING=ON \
  -DHOSTNUMERICS_BUILD_PYTHON=ON
cmake --build "$hostnumerics_build" --parallel 4
ctest --test-dir "$hostnumerics_build" --output-on-failure
```

For a C++-only build, set `HOSTNUMERICS_BUILD_PYTHON=OFF`; Python and nanobind
are then unnecessary.

`HOSTNUMERICS_BUILD_TESTING` and `HOSTNUMERICS_BUILD_PYTHON` both default to `ON`
when building HostNumerics standalone and `OFF` when another project includes it
with `add_subdirectory`. CI covers ON/ON with Ninja Multi-Config and OFF/OFF with
Ninja, including installation and an external C++ consumer for both. It also
checks the embedded defaults.

CI also builds and tests native C++ on Windows with MSVC and Ninja, installs
HostNumerics, and builds and tests an external consumer of the installed package.
Python bindings are disabled in this Windows job; Linux covers binding builds
and installed imports, with Windows Python coverage left for a follow-up.

Install into a local prefix with:

```shell
cmake --install "$hostnumerics_build" --prefix "$hostnumerics_build/install"
```

## CMake integration

Installed consumers normally request the operations component:

```cmake
find_package(HostNumerics CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE roc::hostnumerics)
```

`roc::hostnumerics-core` is a static library containing scalar types and
conversions, plus the tensor model (shape, layout, and storage) and generic
reshape/permutation copies. It can be used
independently of numerical operations. `roc::hostnumerics` is a static library
that adds generation, reference operations, comparison, and two-of-four
metadata encoding, and links core
transitively. The single Python `hostnumerics` package exposes both layers.
`roc::hostnumerics-blas` adds the optional CBLAS GEMM backend, and
`roc::hostnumerics-amd-gpu-layout` uses core's reshape/permutation descriptors
to copy MX scales into the global-memory layouts expected by GPU kernels.
All four libraries need OpenMP at link time and keep OpenMP compiler flags private.
LLVM's `libomp` implements GCC's `libgomp` interface, so a Clang consumer can
use a GCC-built package. CMake warns when a GNU C++ consumer selects `libgomp`
for a package built with Clang and `libomp`. Use a GCC-built package or select
`libomp` in the consumer.

C++ tests use GoogleTest 1.12.1 or newer, retaining the repository's older compatibility baseline because these assertions need no newer API. Top-level test builds default to fetching 1.17.0, matching the shared superbuild, when no compatible installed package is available; set `HOSTNUMERICS_ENABLE_FETCH=OFF` to require an existing package. When a parent enables HostNumerics tests through `add_subdirectory`, fetching defaults to `OFF`: provide a compatible GoogleTest package or target, or explicitly set `HOSTNUMERICS_ENABLE_FETCH=ON`. Existing `GTest::gtest_main` targets must expose their version through the target's `VERSION` property or `GTest_VERSION`. GoogleTest is not installed or exported with HostNumerics. When configuring a package or embedded test project directly, pass `-DHOSTNUMERICS_SOURCE_DIR=/path/to/hostnumerics` so it can locate the shared test sources and CMake helper.

Test numerical behavior primarily through the Python API, using independent
expected results. Native tests cover contracts that Python cannot exercise,
such as C++ construction, ownership, and integer conversion templates.

## Layout copy threading

Rearranging copies can use OpenMP when there are enough elements for at least
two chunks of 4096. A call from an active OpenMP parallel region runs on the
calling thread. The result is independent of the number of threads.

By default, the copy requests at most eight threads, even when a caller raises
the runtime maximum with `omp_set_num_threads`. Set `OMP_NUM_THREADS` before
starting the process to use the runtime maximum without that cap. OpenMP may
still supply fewer threads than requested.
