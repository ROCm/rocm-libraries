# Origami: Analytical Solution Selection for GEMM Kernels

**Origami** provides a fast, analytical, deterministic methodology to select optimal GEMM configuration (such as tile size) for out-of-the-box GEMM performance. Origami estimates performance by sweeping over candidate configs (tile sizes and mapping) to select the optimal configuration based on **compute** and **memory latencies**.

## Documentation

- [Quick Start Guide](#quick-start-guide)
  - [Prerequisites](#prerequisites)
  - [Install](#install)
- [API Example](#api-example)
  - [Python API](#python-api)
  - [C++ API](#c-api)
- [Supported GPUs](#supported-gpus)
- [Build and Install](#build-and-install)
  - [Python](#build-and-install-origami-python)
  - [C++](#build-and-install-origami-c)
  - [CMake Options](#cmake-options)
  - [Origami Tests](#origami-tests)
- [Neural Network (NN) Backend](#neural-network-nn-backend)
  - [Supported Backends](#supported-backends)
  - [Building with NN On or Off](#building-with-nn-on-or-off)
  - [Model Weights](#model-weights)
  - [Runtime Configuration](#runtime-configuration)
  - [hipBLASLt Integration](#hipblaslt-integration)
  - [NN Tests](#nn-tests)
- [Debug Logging](#debug-logging)
  - [Text Log](#text-log)
  - [CSV Log](#csv-log)
  - [Environment Variables](#environment-variables)
- [Contribute](#contribute)
- [How to Cite](#how-to-cite)

## Quick Start Guide

### Prerequisites

**ROCm/HIP**: This package requires a ROCm install. The native Origami library (`liborigami` and its CMake package) is first-class in ROCm, so a ROCm install provides it. See the [ROCm Quick Start Guide](https://rocm.docs.amd.com/en/latest/deploy/linux/quick_start.html) for installation instructions.

By default the Python extension links the installed shared `liborigami` (`find_package(origami)`) rather than building it from source. The supplied presets use the coherent ROCm toolchain and SDK installed under `/opt/rocm`, which must contain:

```text
lib/cmake/origami/origami-config.cmake
lib/liborigami.so
include/origami/...
```

To build the native library from this source tree instead, pass `-DORIGAMI_BUILD_FROM_SOURCE=ON` (via `CMAKE_ARGS`). That is a development path, not a self-contained one: the wheel never bundles `liborigami`, so the extension still resolves `liborigami.so.1` through the loader at import time and you must install the library you built and put it on the loader path yourself.

#### Static and shared linkage

The release-wheel workflow expects the installed shared Origami package supplied
by ROCm. The `python` preset selects `ORIGAMI_BUILD_FROM_SOURCE=OFF`, and CMake
links `_pyorigami` to the `roc::origami` target exported by that package. The
release-wheel test verifies that the extension records `NEEDED liborigami.so.1`
and that the wheel contains no native Origami library.

For source builds, `ORIGAMI_BUILD_SHARED_LIBS` chooses the native target type.
It defaults to `ON`, including in the Libraries superbuild. Explicit static
consumers, such as hipBLASLt's bundled C++ build, select `OFF`. Enabling Python
does not override that selection.

| Configuration | Native library selection |
| --- | --- |
| C++ source build with `ORIGAMI_BUILD_SHARED_LIBS=ON` | Build shared Origami |
| C++ source build with `ORIGAMI_BUILD_SHARED_LIBS=OFF` | Build static Origami |
| Combined source development build with Python and shared Origami enabled | Link the extension to the source-built shared library |
| Installed-library build with `ORIGAMI_BUILD_FROM_SOURCE=OFF` | Link the target type exported by the installed package |

`ORIGAMI_BUILD_SHARED_LIBS` does not change an imported target's type. If the
installed package exports a static target, CMake links it statically into the
extension; this does not satisfy the shared release-wheel contract. Configuration
does not reject that target or force a source build to use shared linkage. The
shared release workflow is validated through its selected package and the
resulting wheel's native dependency.

#### Finding the native runtime

The wheel contains the bindings, while the native Origami and HIP libraries are
installed separately. Origami follows [TheRock's Python initialization pattern](https://github.com/ROCm/TheRock/blob/0705bfa248b5fb4994de624f9554059fecc686ec/docs/packaging/python_packaging.md#performing-initialization):
when `rocm_sdk` is installed, it initializes the SDK and preloads `amdhip64` and
`origami` before importing the compiled extension. The SDK resolves these names
to libraries inside the ROCm Python packages. Origami does not change
`LD_LIBRARY_PATH` or request preloads from `ROCM_SDK_PRELOAD_LIBRARIES`.

Install the `rocm` extra to request the ROCm Python runtime packages:

```bash
python -m pip install 'rocm-origami[rocm]'
```

Use a package index and ROCm package version appropriate for your platform and
the native package used to build the wheel. The extra requests `rocm[libraries]`;
it does not enforce an exact wheel/native build pairing or replace the native
SONAME compatibility policy.

| Installation | Runtime discovery |
| --- | --- |
| Venv with ROCm Python packages | SDK preloads HIP and Origami from those packages |
| Extension under a ROCm prefix | Relative runtime paths reach the prefix's native library directory |
| Venv using system ROCm, without `rocm_sdk` | System loader configuration must make native Origami and HIP discoverable |

Plain CMake installs place the extension and all Python package files under
`<prefix>/<libdir>/pythonX.Y/site-packages/origami`, using `CMAKE_INSTALL_LIBDIR`
and the selected Python version. This follows TheRock's native-prefix discovery
and preserves installation relocation through `cmake --install --prefix`.
Wheel builds install `origami/` relative to the wheel root instead, letting pip
place it in the environment's site-packages. For a separate native prefix, select
its site-packages through Python's search path, as TheRock's test runner does;
that prefix is not automatically on an unrelated interpreter's `sys.path`.

If `rocm_sdk` is absent, Origami uses the existing system-loader behavior. If it
is installed, its runtime takes precedence; SDK import or loading failures are
reported rather than falling back to a different system library. Keep source
development environments free of ROCm Python packages when testing a separately
built system runtime. Windows uses the SDK's DLL loading support; Origami-specific
Windows validation is still required before claiming that delivery is supported.

The release-wheel script tests import without `LD_LIBRARY_PATH` or `LD_PRELOAD`.
Set `ORIGAMI_ROCM_SDK_REQUIREMENT` to the desired pip requirement, for example
`rocm[libraries]==<release-version>`, to install the SDK into its test venv. Without
that setting, the test requires an already configured system runtime. Pip index
and local-wheel settings use the usual pip environment variables. The old
`ORIGAMI_RUNTIME_LIB_DIR` loader override is no longer used by this test.

#### Toolchain, package prefix, and sysroot

The supplied presets select `cmake/toolchains/rocm-clang.cmake`. On Linux, that
file intentionally describes one coherent toolchain and SDK installation under
`/opt/rocm`, including the AMD Clang binaries and the system package prefix.

These CMake concepts serve different purposes:

- [`CMAKE_TOOLCHAIN_FILE`](https://cmake.org/cmake/help/latest/variable/CMAKE_TOOLCHAIN_FILE.html)
  selects the compiler and other build tools. To use a different compiler
  installation, select or provide a different toolchain file.
- [`CMAKE_PREFIX_PATH`](https://cmake.org/cmake/help/latest/variable/CMAKE_PREFIX_PATH.html)
  adds package-search prefixes for `find_package()` and the other `find_*()`
  commands. It is not a way to relocate a toolchain. Pointing it at a different
  ROCm SDK while using the supplied `/opt/rocm` toolchain can mix incompatible
  compiler, runtime, and library artifacts.
- [`CMAKE_SYSROOT`](https://cmake.org/cmake/help/latest/variable/CMAKE_SYSROOT.html)
  identifies a complete target root filesystem for cross-compilation. CMake
  passes it to supported compilers as `--sysroot` and uses it to prefix
  `find_*()` searches. A cross-compiling toolchain should set this standard
  variable rather than introducing a project-specific SDK-root variable.

An ordinary `/opt/rocm` installation is an SDK and compiler prefix, not a
complete sysroot. Setting `CMAKE_SYSROOT=/opt/rocm` hides the host system headers,
C runtime, and startup objects from the compiler. A cross-compilation invocation
instead points `CMAKE_SYSROOT` at a target filesystem that contains those
components. A cross-compiling toolchain normally defines the sysroot together
with its matching compiler and search policy:

```cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSROOT "/path/to/target-rootfs")
set(CMAKE_C_COMPILER "/path/to/cross-compiler")
set(CMAKE_CXX_COMPILER "/path/to/cross-compiler++")
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
```

### Install

Run the Python packaging workflows from `shared/origami`, where the project's
`pyproject.toml` lives. Use `python -m build` to create a distributable wheel,
or `pip install -e .` to create a local development installation.

#### Build a wheel

The wheel workflow selects the `python` CMake preset. It builds the extension
against an installed shared `liborigami` and does not bundle that library in the
wheel:

```bash
cd shared/origami
python -m pip install build

python -m build --wheel --outdir dist
```

Install the built artifact:

```bash
python -m pip install dist/*.whl
```

The wheel links the installed shared `liborigami`. At import, an installed ROCm
Python SDK preloads the native libraries; otherwise the system loader must find
them. See [Finding the native runtime](#finding-the-native-runtime) for the
installation layouts and test setup.

#### Create an editable development install

The editable workflow selects the `dev` CMake preset, which builds `liborigami`
from this checkout and links the extension to that build-tree library:

```bash
cd shared/origami
pip install -e .
```

Python source edits are visible through the editable installation immediately.
The native library and extension are built once during installation, so rerun
`pip install -e .` after changing C++ or binding sources. See
[Iterative development](#iterative-development) for the CMake-only edit-build-test
loop.

Alternatively, build and install the bindings directly from the repository
against an already installed native Origami package:

```bash
python -m pip install 'git+https://github.com/ROCm/rocm-libraries.git#subdirectory=shared/origami'
```

For native source development, use the editable workflow above. A regular pip
wheel build with `ORIGAMI_BUILD_FROM_SOURCE=ON` does not install the shared native
runtime, because that library is excluded from the wheel. It therefore does not
provide a self-contained native installation.

## API Example

### Python API

The compiled extension is a private submodule, `origami._pyorigami`; every public
name is re-exported from the `origami` package, so import from `origami` directly.
`origami.origami` still resolves, but it is deprecated, emits a `DeprecationWarning`,
and will be removed in the next minor release. One consequence of the rename is
visible in reprs, error messages, and pickle paths: types now report
`origami._pyorigami` as their module instead of `origami.origami`.

```python
import origami

# Get hardware information for device 0
hardware = origami.get_hardware_for_device(0)

# Create a problem description
problem = origami.problem_t()
problem.size = origami.dim3_t(2048, 2048, 2048)  # M, N, K dimensions
problem.batch = 1
problem.a_transpose = origami.transpose_t.T
problem.b_transpose = origami.transpose_t.N
problem.a_dtype = origami.data_type_t.Half
problem.b_dtype = origami.data_type_t.Half
problem.c_dtype = origami.data_type_t.Half
problem.d_dtype = origami.data_type_t.Half
problem.mi_dtype = origami.data_type_t.Half
problem.a_mx_block_size = 0
problem.b_mx_block_size = 0

# Create candidate configurations
configs = []
config = origami.config_t()
config.mt = origami.dim3_t(256, 256, 64)  # Macro tile dimensions
config.mi = origami.dim3_t(16, 16, 32)    # Matrix instruction dimensions
config.occupancy = 4
configs.append(config)

# Select best configuration
best_result = origami.select_config(problem, hardware, configs)
print(f"Best latency: {best_result.latency}")
print(f"Best config: MT=({best_result.config.mt.m}, {best_result.config.mt.n}, {best_result.config.mt.k})")
```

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

## Build and Install

### Build and Install Origami (Python)

Origami provides Python bindings that allow you to use Origami's functionality directly from Python.

#### Installation

The build system uses `pyproject.toml` with scikit-build-core, which integrates with CMake for building the Python bindings. Use `python -m build --wheel` for a distributable artifact or `pip install -e .` for local development, as described in [Install](#install). The repository installation workflows below are alternatives to building from an existing checkout.

Install directly from the rocm-libraries repository (this could take some time due to the size of the rocm-libraries repo):

```bash
pip install git+https://github.com/ROCm/rocm-libraries.git#subdirectory=shared/origami
```

To efficiently install directly from the rocm-libraries repository use do the following:

```bash
TEMP_DIR=$(mktemp -d)
git clone --no-checkout --filter=blob:none --sparse https://github.com/ROCm/rocm-libraries.git $TEMP_DIR
git -C $TEMP_DIR sparse-checkout set shared/origami cmake/modules
git -C $TEMP_DIR checkout develop
pip install $TEMP_DIR/shared/origami -v
rm -rf $TEMP_DIR
```

#### Iterative development

Both development workflows below build `liborigami` from this source tree, driven from `shared/origami`. Neither needs an installed Origami or installs the native library system-wide. The editable workflow does install the Python package. Pick a workflow based on whether you want `import origami` to work without setting `PYTHONPATH`.

CMake, no pip. The build tree holds a ready-to-import package:

```bash
cd shared/origami
cmake --preset dev
cmake --build --preset dev
PYTHONPATH=build/dev/python python -m pytest python/tests -v
```

Editing a C++ source and re-running `cmake --build --preset dev` relinks `liborigami` and the extension. The extension picks up the build-tree `liborigami` through its build RPATH, so there is nothing to install between the edit and the test run.

The `dev` preset builds `RelWithDebInfo` with `-Wall` on the extension, so a stack trace names lines and warnings are visible. `dev:debug` is the same loop at `-O0 -g`.

Editable install:

```bash
cd shared/origami
pip install -e .
python -m pytest python/tests -v
```

The install builds `liborigami` and the extension once. Python source edits are visible immediately, but a later C++ or binding edit does not reach the installed package on its own. Rerun `pip install -e .` to rebuild it, or use the preset loop above, which needs no install at all.

`scikit-build-core` can rebuild on every `import origami` (`editable.rebuild`), and this project deliberately leaves it off. Rebuild-on-import runs outside the ephemeral build environment, so it only works when every install also passes `--no-build-isolation` and the build requirements are present in the environment itself. An install that omits the flag records pip's temporary overlay in `CMakeCache.txt`; pip deletes that overlay afterwards, and the next import fails in `cmake --build` on a path that no longer exists. The preset loop gives the same edit-test cycle without that coupling.

Both suites in one tree. The `dev:tests` preset is `dev` with `ORIGAMI_BUILD_TESTING=ON`, which adds the Catch2 C++ binary and registers it alongside the Python tests so a single `ctest` covers both:

```bash
cd shared/origami
cmake --preset dev:tests
cmake --build --preset dev:tests
ctest --preset dev:tests
```

The C++ tests need Catch2 3. If CMake cannot find one, the build fetches it from GitHub, so the first `dev:tests` configure needs network access; `dev` does not.

The `ORIGAMI_BUILD_FROM_SOURCE=ON` define is what makes either loop build the native library rather than look for an installed one. Wheel builds leave it off and link the Origami that ROCm provides.

#### Plain CMake build

`shared/origami/CMakeLists.txt` is the only entry point: it either adds `origami-cpp/` or calls `find_package(origami)`, then adds `python/`. The presets above drive it; the invocation below is the same build spelled out. You'll need to manually install the Python dependencies listed in `shared/origami/python/requirements.txt`:

```bash
pip install -r shared/origami/python/requirements.txt
```

Build Python bindings using CMake from the `shared/origami` directory:

```bash
cd shared/origami

# configure with python bindings and tests enabled 
cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_INSTALL_PREFIX=/opt/rocm \
  -DORIGAMI_ENABLE_PYTHON=ON \
  -DORIGAMI_BUILD_TESTING=ON

# build 
cmake --build build/ --parallel

# run tests
cd build/
ctest --output-on-failure
```

### Build and Install Origami (C++)

Build the C++ library from the `shared/origami` directory:

```bash
cd shared/origami

# configure
cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DCMAKE_INSTALL_PREFIX=/opt/rocm

# build
cmake --build build/ --parallel
```

After configuring and building, run the following command to install:

```bash
# install
cmake --install build/
```

### CMake Options

| Option | Description | Default |
|--------|-------------|---------|
| `ORIGAMI_BUILD_SHARED_LIBS` | Build `liborigami` shared instead of static; static consumers explicitly select `OFF` | `ON` |
| `ORIGAMI_BUILD_FROM_SOURCE` | Add `origami-cpp/` and build liborigami from this tree instead of calling `find_package(origami)` | `ON` (the wheel sets it `OFF`) |
| `ORIGAMI_ENABLE_PYTHON` | Enable Python bindings | `OFF` |
| `ORIGAMI_BUILD_TESTING` | Build the C++ tests (and the Python binding tests when `ORIGAMI_ENABLE_PYTHON=ON`) | `OFF` |
| `ORIGAMI_ENABLE_NN` | Build NN inference stack (`origami::nn`, TWREC loader, tilewright ranking in `rank_configs`). | `OFF` |
| `ORIGAMI_ENABLE_FETCH` | Auto-fetch dependencies with FetchContent | `ON` |


## Origami Tests

### Build and Run All Tests

Build with both C++ and Python tests enabled:

```bash
cd shared/origami

cmake -S . -B build/ \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++ \
  -DORIGAMI_BUILD_TESTING=ON \
  -DORIGAMI_ENABLE_PYTHON=ON

cmake --build build/ --parallel

cd build/
ctest --output-on-failure
```

> [!NOTE]
> Python tests are automatically added when `ORIGAMI_BUILD_TESTING=ON` and `ORIGAMI_ENABLE_PYTHON=ON`.

### Running Specific Tests

Run only C++ tests:

```bash
./build/origami-cpp/tests/origami-tests
```

Run a specific C++ test by name:

```bash
./build/origami-cpp/tests/origami-tests "Origami: select_config_mnk unit test"
```

Run only Python tests (from `shared/origami`), against a build tree produced by the `dev` preset:

```bash
PYTHONPATH=build/dev/python python -m pytest python/tests -v
```

Run Python tests excluding slow tests:

```bash
python -m pytest python/tests -m "not slow"
```

Run selector tests (requires torch):

```bash
python -m pytest python/tests/test_selector.py -v
```
## Neural Network (NN) Backend

Origami can rank GEMM kernel candidates with an optional **neural-network backend** in addition to the default analytical roofline model. NN inference is wired through `origami::rank_configs` via `rank_options_t`: callers choose **analytical**, **NN-only**, or **NN with analytical fallback**.

When `ORIGAMI_ENABLE_NN=OFF`, all NN code is compiled out and `rank_configs` always uses the analytical path (`inference_mode_t::nn` throws at runtime).

### Supported Backends

| Backend | `nn_backend_t` | Status | Weights format |
|---------|----------------|--------|----------------|
| **tilewright** | `tilewright` | Implemented (TWREC loader + in-tree inference) | TWREC YAML manifest (`.tilewright.yaml`) + int4 sidecar (`.tilewright.wts.yaml`) |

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
