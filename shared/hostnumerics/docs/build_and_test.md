# Building and testing HostNumerics

## Requirements

The standalone build requires CMake 3.25.2 or newer, a C++20 compiler and
OpenMP for C++; HostNumerics has no serial-only build. With Clang on Linux,
install the LLVM OpenMP runtime, such as Ubuntu's `libomp-18-dev` for Clang 18.
Installed-package consumers need CMake to find OpenMP at link time. The
exported targets keep OpenMP compile flags private. LLVM's `libomp` implements
GCC's `libgomp` interface, so a Clang consumer can use a GCC-built package.
CMake warns when a GNU C++ consumer selects `libgomp` for a package built with
Clang and `libomp`. Use a GCC-built package or select `libomp` in the consumer.

The commands below use Ninja. The Python module requires Python 3.10 or newer
with development headers and nanobind. CI uses nanobind 3.0.1. The Python test
suite uses NumPy and `ml_dtypes` to check numerical results. C++ tests require
GoogleTest 1.12.1 or newer. See
[test dependencies](#test-dependencies) for installed and fetched dependency
options.

Test numerical behavior primarily through the Python API, using independent
expected results. Native tests cover contracts that Python cannot exercise,
such as C++ construction, ownership, and integer conversion templates.

## Standalone build

From the repository root, create a virtual environment and build directory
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
ctest --test-dir "$hostnumerics_build" --no-tests=error --output-on-failure
```

For a C++-only build, set `HOSTNUMERICS_BUILD_PYTHON=OFF`; Python and nanobind
are then unnecessary. `HOSTNUMERICS_BUILD_TESTING` and
`HOSTNUMERICS_BUILD_PYTHON` default to `ON` for a standalone build and `OFF`
when a parent includes HostNumerics with `add_subdirectory`. For a multi-config
generator such as Ninja Multi-Config, select the same configuration with
`--config Release` when building or installing and `-C Release` with CTest.

## Test dependencies

When no compatible installed GoogleTest package or existing target is
available, standalone test builds fetch GoogleTest 1.17.0. Set
`HOSTNUMERICS_ENABLE_FETCH=OFF` to require an existing dependency instead.
Fetching defaults to `OFF` when HostNumerics is embedded in another project;
provide a compatible package or target, or explicitly enable fetching.

An existing `GTest::gtest_main` target must expose its version through its
`VERSION` property or `GTest_VERSION`. GoogleTest is a test dependency and is
not installed or exported with HostNumerics. The dependency lookup and version
checks are defined in
[HostNumericsTestDependencies.cmake](../cmake/HostNumericsTestDependencies.cmake).

## Installation and CMake integration

Install into a local prefix:

```shell
cmake --install "$hostnumerics_build" --prefix "$hostnumerics_build/install"
```

Add the install prefix to the consuming project's `CMAKE_PREFIX_PATH`, then
load and link the package:

```cmake
find_package(HostNumerics CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE roc::hostnumerics)
```

The installed package exports `roc::hostnumerics-core`, `roc::hostnumerics`
and `roc::hostnumerics-amd-gpu-layout`. Core is a static library containing the
generic reshape/permutation API. It also exposes the scalar and logical layout
headers. The operations target is a static library that provides scalar ULP
comparison, MX operand allocation, block dequantization, storage guard checks,
two-of-four metadata encoding, softmax and LayerNorm. It links Core
transitively. The targets have these responsibilities:

| Target | Responsibility |
| --- | --- |
| `roc::hostnumerics-core` | Scalar types and conversions, shape, logical layouts, generic tiling and reshape/permutation copies, and tensor storage. |
| `roc::hostnumerics` | MX operand storage, input generation, reference operations, and numerical comparison. |
| `roc::hostnumerics-amd-gpu-layout` | CPU conversions of MX scales to the physical storage orders AMD GPU kernels read. |

The AMD GPU layout target is a static library with a public dependency on Core.
Linking it also provides the descriptor API exposed by an MX storage plan; an
installed consumer needs only `roc::hostnumerics-amd-gpu-layout` in its link
list. The [descriptor](../include/roc/hostnumerics/reshape_permutation.hpp) and
[MX scale header](../include/roc/hostnumerics/amd_gpu_layout/mx.hpp) explain the
generic transform and kernel presets, with examples.

The Python package installs under the prefix's library directory in
`python<major>.<minor>/site-packages`. Add that directory to `PYTHONPATH` to
import the installed module with the Python interpreter used for the build.

## Threading

Rearranging copies can use OpenMP when there are enough elements for at least
two chunks of 4096. Block dequantization uses the same threshold and assigns
whole blocks to workers. A call from an active OpenMP parallel region runs on
the calling thread. The result is independent of the number of threads.

By default, these operations request at most eight threads, even when a caller raises
the runtime maximum with `omp_set_num_threads`. Set `OMP_NUM_THREADS` before
starting the process to use the runtime maximum without that cap. OpenMP may
still supply fewer threads than requested.

## CI and package validation

The [standalone workflow](../../../.github/workflows/hostnumerics-ci.yml) covers
Python/tests ON with Ninja Multi-Config and OFF with Ninja, installation,
external C++ consumers, installed Python imports, embedded defaults,
ASan/UBSan, and clang-tidy. These jobs run on Ubuntu.

CI also builds and tests native C++ on Windows with MSVC and Ninja, installs
HostNumerics, and builds and tests an external consumer of the installed package.
Python bindings are disabled in this Windows job; Linux covers binding builds
and installed imports, with Windows Python coverage left for a follow-up.

The [package test project](../tests/package/CMakeLists.txt) and
[embedded test project](../tests/embedded/CMakeLists.txt) can also be configured
directly. Pass `-DHOSTNUMERICS_SOURCE_DIR=/path/to/hostnumerics` so they can find
the shared test source and dependency helper. The package test project also
needs the install prefix in `CMAKE_PREFIX_PATH`.
