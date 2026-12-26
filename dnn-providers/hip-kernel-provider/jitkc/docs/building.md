# Building and testing jitKC

This page covers what jitKC needs, how to build and test it on Linux and Windows, and how to fix the
common build problems.

## What you need

| Requirement | Notes |
|---|---|
| A ROCm SDK | A TheRock SDK or an equivalent installation; the ROCm Python wheels (`rocm[devel]`, after `rocm-sdk init`) also work, on Linux and on Windows ([below](#what-you-need-on-windows)). It must provide the items in the rows below. Point `ROCM_PATH` at its root (for the wheels, `rocm-sdk path --root`): LLVM and comgr then come from it only. With an empty `ROCM_PATH` (`-DROCM_PATH=`, as TheRock configures its projects), CMake's own search finds them: `<prefix>/lib/llvm` under `CMAKE_PREFIX_PATH` (or `LLVM_DIR`) and comgr's CMake package. |
| LLVM 23 or 24, with the C API headers | Linux: the shared library `lib/llvm/lib/libLLVM.so`. Windows: LLVM's C API library `lib/llvm/bin/LLVM-C.dll` with its import library `lib/llvm/lib/LLVM-C.lib`, which TheRock's Windows SDKs ship from 10.x (LLVM 24); 7.x Windows SDKs have none and are not supported. Headers: `lib/llvm/include/llvm-c/`. jitKC uses only LLVM's C API. See [Supported LLVM versions](#supported-llvm-versions). |
| comgr | `amd_comgr`, with its CMake package (`lib/cmake/amd_comgr`), from the same SDK as LLVM. Used only for the final link of each code object. |
| nlohmann/json | The SDK usually ships it (`include/nlohmann/json.hpp`, `share/cmake/nlohmann_json`). Otherwise install it (for example `nlohmann-json3-dev`) or pass `-DJITKC_NLOHMANN_INCLUDE_DIR=<directory containing nlohmann/>`. |
| CMake 3.25 or later, and Ninja | |
| A C++20 compiler | GCC 13 or Clang on Linux. Windows: the ROCm SDK's `clang++` (what the superbuild and TheRock use), its `clang-cl`, or MSVC 2022, as for hipDNN. |
| Python 3.10 or later | For most of the tests and for the developer tools under `tools/`. `jitkc-tools run` also needs NumPy. |
| The HIP runtime and an AMD GPU | Only for the GPU tests (`-DJITKC_BUILD_TESTS=OFF` skips them). Compiling kernels never needs a GPU or the HIP runtime. |

## Supported LLVM versions

jitKC builds and runs against LLVM 23 and LLVM 24: TheRock 7.13 SDKs ship LLVM 23, TheRock nightlies
(10.x) ship LLVM 24. One build uses the LLVM it was built against. The compiler adapts at run time to the
differences between the two:

| | LLVM 23 | LLVM 24 |
|---|---|---|
| Target triple | `amdgcn-amd-amdhsa` | the processor's versioned triple, as clang uses it: `amdgpu9.42-amd-amdhsa` for gfx942, `amdgpu11-amd-amdhsa` for gfx11-generic |
| `xnack` / `sramecc` target-ID features (`gfx942:xnack+`) | target-machine features | module flags `amdgpu.xnack` / `amdgpu.sramecc` |
| Float atomic denormal metadata (`md = {"ignore_denormal"}`) | `!amdgpu.ignore.denormal.mode` | `!atomic.ignore.denormal.mode` |
| Intrinsics whose signature changed (`asyncmark` gained an operand, gfx1250 16x16x32 f16/bf16 WMMA lost its two negate operands) | the LLVM 23 form | the LLVM 23 form still works: LLVM upgrades it in the bitcode round trip after emission |
| comgr | uses the SDK's `libLLVM.so` (Linux) | carries its own LLVM (Linux and Windows) |

The LLVM 24 adaptations apply only when the loaded LLVM is 24: on LLVM 23 every code object is the one LLVM 23
produces without them. Between LLVM 23 and LLVM 24 the generated code differs, as it does between any two compiler
releases. Resource budgets apply on both ([testing policy](../kb/policy/testing.md)).

## Linux

```bash
export ROCM_PATH=/path/to/rocm-sdk          # the SDK root
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DROCM_PATH=$ROCM_PATH
ninja -C build
ctest --test-dir build -L nogpu             # no GPU needed; add -LE slow for a quicker run
ctest --test-dir build -L '^gpu$'           # GPU tests on your GPU
```

- **GPU target.** GPU tests compile for and run on `JITKC_TEST_TARGET` (default `gfx1151`). Set it to your GPU,
  for example `-DJITKC_TEST_TARGET=gfx942`.
- **`-L` is a regular expression.** Plain `gpu` also matches `nogpu`, so use `'^gpu$'`.
- **The GPU lock.** GPU tests take a machine-wide lock so GPU jobs do not overlap. Do not wrap `ctest` itself
  in a lock.
- **Environment for the GPU tests.** The HIP runtime must be found by the tests and by `jitkc-tools run`: keep
  `ROCM_PATH` set when running `ctest`. Under WSL, also set `HSA_ENABLE_DXG_DETECTION=1`.
- **Installed binaries.** `cmake --install build --prefix <dir>` installs `jitkc`, `jitkc-worker`, the library,
  its header, the standard library and the CMake package (below). On Linux the installed binaries' run path
  (`RUNPATH`) holds `$ORIGIN`-relative directories only, so installed into the SDK's own prefix they run without
  `LD_LIBRARY_PATH`. Installed outside the SDK prefix: set `LD_LIBRARY_PATH`; it is forwarded to the worker
  except under secure execution.

## Kernel trees

jitKC holds no kernel tree: kernels live with the libraries that ship them, each in a kernel tree built through the
jitKC CMake package. `tests/kernel_tree/` is the example: its own CMake project on the package interface alone, built
from jitKC's test kernels. With `JITKC_BUILD_TESTS` on, the jitKC build adds it; its tests carry the label
`kernel_tree`:

```bash
ctest --test-dir build -L kernel_tree                    # the kernel tree example
```

A kernel tree also builds on its own against an installed jitKC, as a tree in another library does:

```bash
cmake --install build --prefix /path/to/jitkc-install
cmake -S tests/kernel_tree -B build-tree -G Ninja -DCMAKE_PREFIX_PATH=/path/to/jitkc-install
ninja -C build-tree && ctest --test-dir build-tree
```

`find_package(jitkc)` provides the imported targets `jitkc::jitkc`, `jitkc::jitkc-worker`,
`jitkc::jitkc_cli` and `jitkc::test_support`, the variables `JITKC_STD_DIR`, `JITKC_TOOLS_DIR`,
`JITKC_KB_DIR` (the knowledge base, installed at `<prefix>/share/jitkc/kb`), `JITKC_ROOT` and `JITKC_ROCM_PATH`, and the functions `jitkc_add_aot_catalog`, `jitkc_add_kernel_tests`,
`jitkc_gpu_test` and `jitkc_linux_only_test` (see `cmake/jitkcConfig.cmake.in` and `cmake/JitkcTesting.cmake`).

## Windows

> **Status.** The hipDNN superbuild CI's Windows job builds jitKC and runs its `nogpu` tests. The `gpu` tests run
> by hand only: with MSVC 14.44, against the TheRock 10.3 Windows Python wheels (`rocm-sdk-devel`, nothing else)
> on a gfx1151 machine, the build is clean and `-L nogpu` and `-L "^gpu$"` pass, except the tests that report
> themselves Linux-only.

### What you need on Windows

- **A host compiler.** The SDK's own `clang++` (`lib\llvm\bin\clang++.exe`), which the superbuild and TheRock
  use; its `clang-cl`; or Visual Studio 2022 Build Tools (MSVC v143 with a Windows 11 SDK). All three need the
  Windows SDK and MSVC libraries on the environment (an "x64 Native Tools" prompt).
- **CMake, Ninja and Python** on `PATH`. Install NumPy into that Python for the `jitkc_run_unit` test.
- **A TheRock SDK, 10.x or later**: a tarball (`therock-dist-windows-<gfx>-<version>.tar.gz`, extracted) or the
  ROCm Python wheels (`pip install rocm[libraries,devel]`, then `rocm-sdk init`; the root is
  `rocm-sdk path --root`). It needs, under the SDK root:
  - `bin`: `amdhip64_7.dll` and comgr (`amd_comgr<version>.dll`);
  - `lib\llvm\bin\LLVM-C.dll` and its import library `lib\llvm\lib\LLVM-C.lib`: LLVM's C API as one DLL. The rest
    of the Windows SDK's LLVM is static, and jitKC links none of it;
  - `lib\llvm\include\llvm-c`: the C API headers; `lib\llvm\bin\llvm-readobj.exe` for the linkage tests;
  - `lib\cmake\amd_comgr`: comgr's CMake package.

  Point `ROCM_PATH` at the SDK root.
- **nlohmann/json.** Use the SDK's copy, or pass `-DJITKC_NLOHMANN_INCLUDE_DIR=<directory containing nlohmann\>`.

### Build and test

1. Open an "x64 Native Tools" prompt.
2. Configure and build, with the SDK's `clang++` (or leave the compilers out to use MSVC):

   ```bat
   set ROCM_PATH=C:\path\to\rocm-sdk
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DROCM_PATH=%ROCM_PATH% ^
         -DCMAKE_C_COMPILER=%ROCM_PATH%\lib\llvm\bin\clang.exe -DCMAKE_CXX_COMPILER=%ROCM_PATH%\lib\llvm\bin\clang++.exe
   ninja -C build
   ```

3. Put the SDK's `bin` directory and the build directory on `PATH`, so the tests find the HIP runtime:

   ```bat
   set PATH=%ROCM_PATH%\bin;%CD%\build;%PATH%
   ```

4. Run the tests, quickest first:

   ```bat
   ctest --test-dir build -L nogpu -LE slow --output-on-failure
   ctest --test-dir build -L worker --output-on-failure
   ctest --test-dir build -L nogpu --output-on-failure
   ctest --test-dir build -L "^gpu$" --output-on-failure
   ```

### Windows notes and pitfalls

- **LLVM is a DLL.** `jitkc.exe` and `jitkc-worker.exe` call `LLVM-C.dll`, the SDK's LLVM C API library, as
  `libLLVM.so` on Linux; comgr keeps its own separate copy of LLVM inside `amd_comgr<version>.dll`. The content
  key names the LLVM by the loaded `LLVM-C.dll`'s PE time stamp and image size.
- **DLLs.** `jitkc-worker.exe` and `jitkc.exe` delay-load comgr and `LLVM-C.dll` and load them first thing, by
  absolute path, from their own directory, executable-relative SDK directories for relocated installs
  (`..\lib\llvm\bin`, and from the hipDNN plugin directory `..\..` and `..\..\..\lib\llvm\bin`), the SDK root of
  an already-loaded `amdhip64*.dll` in the host process (split Python wheels, forwarded via
  `JITKC_HOST_ROCM_PATH`), `<SDK>\bin` and `<SDK>\lib\llvm\bin` for `JITKC_ROCM_PATH` / `ROCM_PATH` / `HIP_PATH`
  (absolute paths only; a relative one is ignored), and finally the build-time SDK DLL directories. The
  installed and host-resolved directories come first, so a variable cannot replace the DLLs an install ships.
  They do not search `PATH` or the current directory, so an older comgr, or
  another LLVM install's `LLVM-C.dll`, cannot be picked up. If one reports a missing DLL, check that it is in
  one of those directories.
- **The driver's comgr.** The AMD driver installs an older `amd_comgr.dll` in `System32`, which Windows searches
  before `PATH`. Executables that compile in process (`jitkc_test_worker`) therefore get the SDK's comgr and
  `LLVM-C.dll` beside them: both copied in a standalone build; inside the hip kernel provider comgr is staged by
  `stage_shadowed_rocm_dlls` and `LLVM-C.dll` copied.
- **nlohmann/json from the SDK.** The Windows SDK's `nlohmann_json` package names a `nlohmann_json.natvis`
  (a debugger visualizer) it does not ship. jitKC drops interface sources that do not exist, so generation does
  not stop on it.
- **The C API example needs clang.** HIP's headers do not compile as C under `cl.exe`, so with MSVC the
  example `jitkc_example_c_api_vecadd` is not built; with the SDK's `clang` or `clang-cl` it is.
- **The GPU lock.** Windows has no `flock`, so each GPU test takes the lock through `tools\gpu_lock.py`, on
  `JITKC_GPU_LOCK` (default `%TEMP%\jitkc-gpu.lock`). Do not wrap `ctest` itself in a lock.
- **Line endings.** Kernel sources, descriptors, catalogs and standard-library modules are part of the content
  key. `.gitattributes` checks them out with LF line endings whatever `core.autocrlf` says, and jitKC reads a
  CRLF kernel file, module or descriptor as its LF form (`src/core/line_endings.h`), so a CRLF copy compiles to
  the same key, code object and diagnostic lines; `jitkc hipdnn` ships LF copies.
- **No `_Float16` in MSVC.** The client library avoids compiler extensions; `test_portable_math` checks exact
  reference values instead of comparing against `_Float16`.
- **Linux-only tests.** A few tests need Linux: the fuzzing harness, checks that read `/proc`, and the ELF
  run-path check. On Windows they report `skipped: Linux-only (<reason>)`.
- **hipDNN on Windows.** When running hipDNN's tests against a build that includes jitKC, put that build's own
  `bin` and `lib` directories first on `PATH`, so an older `hipdnn_backend` from the SDK does not shadow it.

### Writing code that also runs on Windows

jitKC's C++, CMake, Python tools and tests run on Windows as well as Linux, built with MSVC, `clang-cl` and the
ROCm SDK's `clang++` (whose GNU-style driver leaves CMake's `MSVC` unset), and produce the same output on both.
Each item below broke a Windows build or test once, or made its output differ. The items marked *(checked)* are
checked on every platform by `jitkc_portable` (`tests/portability/check_portable.py`), which scans all of jitKC's
C and C++ and the standard library's jkl; a use that is right for its file is listed there with the reason.

- **Toolchain checks.** Test `WIN32`, not `MSVC`, for anything every Windows toolchain needs (delay-loading,
  linker options, runtime libraries); pass linker options as `LINKER:` so both drivers accept them. Linux GCC
  accepts code MSVC rejects (an iterator used as a pointer, compiler extensions); build with MSVC too.
- **Compiler extensions** *(checked)*. No `__builtin_*`, `__int128`, `_Float16`, `typeof`, statement expressions
  or compound literals: use `src/core/portable_math.h`, `<bit>` or standard C++. `__builtin_*` and `__attribute__`
  appear only in a `#define` under a compiler or platform `#if`.
- **Platform code** *(checked)*. POSIX and Windows headers and APIs (`unistd.h`, `fork`, `dlopen`, `/proc`,
  `windows.h`, `CreateProcess`, `HANDLE`, ...) appear only in the platform layer (the process layer, toolchain
  and HIP runtime loading, the worker and CLI entry points, and the tests' platform helpers), inside an `#if` on
  that platform. Other code calls the process layer (`proc::currentPid()`, not `getpid()`).
- **Environment and locale** *(checked)*. Read the environment with `jitkc::getEnv` (`src/core/env.h`; `getenv`
  is deprecated under the MSVC runtime); tests set it with `setEnv` (`tests/worker/test_platform.h`). Never set a
  locale: jitKC's text does not depend on one.
- **Stack.** Windows gives each thread 1 MiB, Linux 8 MiB. Recursive code (jkl walks the syntax tree) must fit
  its limits in 8 MiB, which CMake sets for every executable that links `jitkc_jkl` (`/STACK`). A new thread
  that runs jkl must not ask for a smaller stack.
- **Text of numbers** *(checked)*. The MSVC runtime's `printf` and iostreams print doubles differently from
  glibc's: NaN as `-nan(ind)`, `%a` with 13 fraction digits, and before Windows 10 2004 exact decimal ties
  rounded away from zero. Code whose text reaches a kernel, a content key, BIR, metadata or a recording compared
  byte for byte formats doubles with `src/core/float_text.h` (`jitkc::formatFloat`, `jitkc::floatG`), never with
  a `printf` float conversion or `<<` (and no `%a` anywhere). jkl's `tostring` and `string.format`, BIR text and
  code-object metadata use it; glibc's output is the reference.
- **Generation-time math** *(checked)*. jkl's `math.exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan` and
  `^` call the C library, whose results differ in the last bit between platforms, so a constant computed with
  them could change the code object. Kernel and std code uses literals and exact operations instead, and `^`
  only for an exact power of two ([portability policy](../kb/policy/portability.md)).
- **Paths** *(checked)*. Accept both `/` and `\`: `find_last_of("/\\")` or `std::filesystem`, never
  `find_last_of('/')`. In Python, `os.path.relpath` fails across drives (`C:` and `D:`); fall back to the
  absolute path.
- **Line endings.** Python's text mode writes CRLF on Windows: write files jitKC parses or compares with
  `newline="\n"`. A C or C++ program whose stdout a harness compares byte for byte sets it to binary
  (`_setmode(_fileno(stdout), _O_BINARY)`).
- **DLLs.** System32 comes before `PATH`, and the AMD driver keeps an older `amd_comgr.dll` there: the worker
  delay-loads comgr and loads it by absolute path, and in-process executables get the SDK's copy beside them.
  Identify a delay-loaded library by the module that exports a symbol, not by the address of an imported one
  (that can be the executable's own delay-load stub).
- **Process exit.** `abort()` exits with 3 under the runtime's default handler and with `STATUS_BREAKPOINT`
  under LLVM's; `raise(SIGSEGV)` does not fault (it exits with 3). Only a real access violation gives
  `0xc0000005`. The host reads exit code 3 as an abort, so no jitKC process exits with 3 on purpose:
  `jitkc-worker` ends with 70 after a failure it cannot recover from, which the host reads as a crash on
  every OS (the `quit` case of `jitkc_worker_faults`).
- **Windows-only APIs.** Some have no import library in the Windows SDK (`CompareObjectHandles`): resolve them
  with `GetProcAddress`. Include `windows.h` before headers that need its types (`tlhelp32.h`, `psapi.h`).

## Inside hipDNN

The hip kernel provider builds jitKC when configured with `-DHIPKERNELPROVIDER_ENABLE_JITKC=ON`
(which needs `-DHIPDNN_ENABLE_KERNEL_INGESTOR=ON`), with `JITKC_BUILD_TESTS` off, so neither kernel tree is built.
The provider ships `jitkc-worker` beside its plugin. See [hipDNN integration](hipdnn-integration.md).

In CI, the hipDNN superbuild's Linux and Windows jobs build the provider with jitKC on and run jitKC's `nogpu`
tests. jitKC is OFF in every TheRock build. A jitKC-on TheRock run uses a throwaway test branch whose only extra commit adds `"extra_cmake_options": "-DTHEROCK_FLAG_HIPKERNELPROVIDER_ENABLE_JITKC=ON"` to the `external_repo` config in `therock-multi-arch-ci.yml`, then dispatches that branch. The recipe
lives outside the repository.

## Build id

Every artifact key and the worker handshake carry the compiler's build id. Configure prints it
(`-- jitkc build id: ...`) and picks the first of these that applies:

1. `-DJITKC_BUILD_ID=<id>`: packagers, for example a release version or the commit a source archive was made from.
2. A git checkout: the last commit that touched the jitKC tree (12 hex digits). The id gets `-dirty` when tracked
   files under it differ from that commit. Commits elsewhere in the repository do not change the id.
3. No git, or a tree outside a checkout (a source archive): `src-` and 12 hex digits of a SHA-256 over the
   compiler's sources. Those are every file under `src/`, `std/`, `include/` and `cmake/`, plus `CMakeLists.txt`
   and `tools/*.cpp`. Two archives of the same tree get the same id, and any edit to those files changes it.

A tree with none of those sources fails at configure and names `-DJITKC_BUILD_ID` as the fix. It never gets a
shared id like `unknown`, so two different compilers cannot hand out each other's artifact keys.

## Common problems

| Message | Cause and fix |
|---|---|
| `nlohmann/json.hpp not found` | The SDK has no nlohmann/json. Install it, or pass `-DJITKC_NLOHMANN_INCLUDE_DIR`. |
| `Could not find JITKC_LLVM_LIB` | `ROCM_PATH` does not point at an SDK with the LLVM shared library: Linux `lib/llvm/lib/libLLVM.so`; Windows `lib/llvm/lib/LLVM-C.lib` (with `lib/llvm/bin/LLVM-C.dll`), which TheRock Windows SDKs before 10.x lack. |
| `jitkc: ...LLVM-C.lib found, but not the DLL it imports` | Windows: the SDK has the import library but no `lib\llvm\bin\LLVM-C.dll`. Use a complete SDK. |
| `Could not find a package configuration file provided by "amd_comgr"` | The SDK has no comgr CMake package under `lib/cmake/amd_comgr`. |
| Results or failures that look like the wrong LLVM version (for example an LLVM 24 build behaving like LLVM 23) | `LD_LIBRARY_PATH` points at a different SDK than the one the build used, and overrides the binaries' run path, so `jitkc` or the worker loads that SDK's LLVM or comgr. Unset `LD_LIBRARY_PATH`, or point it at the same SDK as `ROCM_PATH`, when building or running against a second SDK. |
| `no compile worker could be started` | `jitkc-worker` is missing beside `jitkc` or the library, or cannot load its libraries. Run it directly to see the loader error; set `JITKC_WORKER_PATH` to point at it explicitly. |
| `protocol: frame version N, expected M` | The worker and the library come from different builds. Rebuild both (`ninja -C build`). |
| GPU tests fail to load HIP | Set `ROCM_PATH` for `ctest`; under WSL also set `HSA_ENABLE_DXG_DETECTION=1`. |
