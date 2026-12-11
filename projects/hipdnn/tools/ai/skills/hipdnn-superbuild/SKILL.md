---
name: hipdnn-superbuild
description: Build hipDNN with providers via the repository superbuild. Faster than standalone since providers build alongside hipDNN in a single CMake invocation. On Windows, auto-runs the wheel-based ROCm setup if not already prepared.
argument-hint: "[preset] [clean] [ROCM_PATH=<path>] [CLANG_PATH=<path>] [GPU_TARGETS=<arch>] [SHA=<commit>]"
allowed-tools: Bash, Read, Grep, Glob
---

# hipDNN Superbuild

Use this skill when the user asks to configure or build hipDNN through the rocm-libraries repository superbuild. It builds only; use `hipdnn-superbuild-test` for tests after a successful build.

## Inputs

Infer options from the user request:

- **Preset**: default `hipdnn-providers`
- **Clean rebuild**: remove the build directory before configuring only when the user asks for a clean build and the active host policy permits deletion
- **ROCm path**: optional `ROCM_PATH=<path>` override; Linux defaults to `/opt/rocm`. On Windows, when omitted it is derived from the wheel venv (`<venv>/Lib/site-packages/_rocm_sdk_devel`, venv default `D:/develop/latest_wheels`)
- **Clang path**: optional Windows `CLANG_PATH=<path>` override; default `D:/develop/dist/clang/bin`. Clang is a prerequisite and is not provisioned; install it via `projects/hipdnn/scripts/windows/windows_build_setup.ps1` (repo-relative) if missing
- **GPU targets**: optional `GPU_TARGETS=<arch>` override; Windows wheel setup defaults to `gfx1151`
- **ROCm version / Wheel SHA**: optional Windows `--rocm-version quartz|latest|<version>` (default `quartz` selects the newest nightly with a passing ROCm build via Quartz), or `SHA=<commit>` to install pinned S3 staging wheels instead of nightlies
- **Provision mode**: Windows `--provision auto|always|never`; default `auto` provisions (creates the venv and pip-installs the ROCm SDK wheels) only when the SDK is missing, `always` forces a fresh wheel pull, `never` validates existing paths only
- **Jobs**: optional explicit parallelism only when the user requests it and active workspace instructions permit it; otherwise let Ninja auto-detect

## Presets

Read `CMakePresets.json` from the repository root if exact preset contents matter. Common hipDNN presets:

| Preset | Components |
|--------|------------|
| `hipdnn` | hipDNN only |
| `hipdnn-integration-tests` | hipDNN, hipdnn-integration-tests |
| `hipdnn-providers` *(default)* | hipDNN, miopen-provider, hipblaslt-provider, hipdnn-integration-tests (omits hip-kernel-provider and FlyDSL) |
| `hipdnn-providers-all` | hipDNN, miopen-provider, hipblaslt-provider, hip-kernel-provider (FlyDSL/ASM SDPA/HIP MLops), hipdnn-integration-tests |
| `miopen-provider` | hipDNN, miopen-provider, hipdnn-integration-tests |
| `hipblaslt-provider` | hipDNN, hipblaslt-provider, hipdnn-integration-tests |
| `hip-kernel-provider` | hipDNN, hip-kernel-provider, hipdnn-integration-tests |
| `hipdnn-python` | hipDNN, hipdnn-python |
| `hipdnn-samples` | hipDNN, miopen-provider, hipblaslt-provider, hipdnn-integration-tests, hipdnn-samples |
| `hipdnn-dev-all` | hipDNN, miopen-provider, hipblaslt-provider, hip-kernel-provider, hipdnn-integration-tests, hipdnn-samples, hipdnn-python |
| `miopen-with-provider` | miopen (in-tree), hipDNN, miopen-provider, hipdnn-integration-tests |
| `miopen-hipdnn-dev-all` | miopen (in-tree), hipDNN, miopen-provider, hipblaslt-provider, hip-kernel-provider, hipdnn-integration-tests, hipdnn-samples, hipdnn-python |

Presets containing `hipdnn-python` (`hipdnn-python`, `hipdnn-dev-all`, `miopen-hipdnn-dev-all`) require Python 3.12+ with `Development.Module` and `Development.SABIModule` dev headers. To override the Python interpreter for `hipdnn-python` presets, pass `-DPython_EXECUTABLE=<path>` (`projects/hipdnn/python/frontend_bindings/CMakeLists.txt` uses `FindPython`, not `FindPython3`; pass both `-DPython_EXECUTABLE` and `-DPython3_EXECUTABLE` when also building `hip-kernel-provider`).

## Workflow

Placeholder used in the command blocks below: `<rocm-bin>` — the ROCm `bin` directory,
on Windows the wheel venv's `_rocm_sdk_devel/bin`.

1. Determine the repository root:
   ```bash
   git rev-parse --show-toplevel
   ```

2. Choose the build and log locations:
   - First honor any active workspace or repository instructions for artifact directories and build output safety.
   - If no such instructions exist, use `BUILD_DIR=<repo-root>/build`.
   - Keep full configure/build output in a log file and show only a short tail on failure.

3. Locate this skill's helper directory. Skills are host-level, not tied to a repo checkout — **default to the scripts bundled with the skill you were invoked from** (`<skill-directory>/scripts`), even when you are working inside a repo or worktree. Do NOT run the `<repo-root>/projects/hipdnn/tools/ai/skills/hipdnn-superbuild/scripts` copy just because a checkout is present: that copy can be a stale stub (on `develop`) or an unmerged in-progress version (on a feature branch). Use the source-checkout copy only when you are actively developing this skill itself and intend to exercise your in-progress edits, or when the invoked skill has no bundled `scripts/` directory.

4. Resolve ROCm and Clang paths (Windows also provisions the ROCm SDK wheels when missing):
   ```bash
   python3 <scripts>/windows_rocm_setup.py --repo-root <repo-root> [--venv-path <path>] [--rocm-path <path>] [--clang-path <path>] [--gpu-targets <arch>] [--rocm-version quartz|latest|<version>] [--sha <commit>] [--provision auto|always|never]
   ```
   On Linux this echoes only provided overrides. On Windows it validates the wheel-based ROCm install and, when the SDK is absent (or `--provision always`), creates the venv and pip-installs the ROCm SDK wheels before printing `KEY=VALUE` lines on stdout. Progress goes to stderr, so stdout carries only the `ROCM_PATH=`/`CLANG_PATH=`/`GPU_TARGETS=` lines. Clang is a prerequisite and is not provisioned; a missing clang is reported as an error.

5. If a clean rebuild was requested, remove the selected build directory using the active host's normal approval/safety flow.

6. Derive active TheRock feature flags for the chosen `<preset>`'s components:

   a. Read `outputs.therock-ref.value` by key from `.github/actions/ci-env/action.yml` (`<therock-ref>`).

   b. Fetch `FLAGS.cmake` at exact `<therock-ref>` (never fall back to `main`):
      1. When a local TheRock checkout path (`<local-therock>`) is already known or provided (never scan the filesystem or read its checked-out working tree):
         ```bash
         git -C <local-therock> show <therock-ref>:FLAGS.cmake
         ```
      2. If no local checkout is known, or if `git show` fails because `<therock-ref>` is not present in that clone, fetch from GitHub (pin `--hostname github.com` so `GH_HOST` does not redirect to Enterprise GitHub), falling back to unauthenticated `curl` when `gh` is unauthenticated:
         ```bash
         gh api --hostname github.com -H "Accept: application/vnd.github.raw" "repos/ROCm/TheRock/contents/FLAGS.cmake?ref=<therock-ref>"
         ```
         ```bash
         curl -fsSL "https://raw.githubusercontent.com/ROCm/TheRock/<therock-ref>/FLAGS.cmake"
         ```
      3. **Offline fallback**: If all fetches fail, use the dated snapshot below (`655669244193`, verified `2026-12-04`) and emit a visible warning in `## Report` recording both the checkout's `<therock-ref>` and snapshot SHA `655669244193`:
         - `HIPDNN_ENABLE_SDPA=ON` (`hipDNN`, `hipkernelprovider`)
         - `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` (`hipDNN`, `hipkernelprovider`)
         - `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` (`hipkernelprovider`)
         - `HIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON` (`hipDNN`)

   c. Extract flags without a parser script:
      - Inspect `therock_declare_flag(...)` entries (plus `BRANCH_CONFIG.json` or legacy `BRANCH_FLAGS.cmake` overrides at `<therock-ref>` on integration or release branches).
      - Treat `DEFAULT_VALUE` truthy spellings (`ON`, `TRUE`, `YES`, `Y`, `1`, case-insensitive) as enabled; skip `OFF` flags (e.g., `HIPKERNELPROVIDER_ENABLE_JITKC`, `HIPKERNELPROVIDER_ENABLE_ROCKE`, `HIPBLASLTPROVIDER_ENABLE_MX_GEMM`).
      - Map `SUB_PROJECTS` across the six hipDNN/provider components: `hipDNN` ↔ `hipdnn`, `hipkernelprovider` ↔ `hip-kernel-provider`, `hipblasltprovider` ↔ `hipblaslt-provider`, `miopenprovider` ↔ `miopen-provider`, `hipdnn_integration_tests` ↔ `hipdnn-integration-tests`, `hipDNN_samples` ↔ `hipdnn-samples`.
      - Emit `-DVAR=VALUE` from `CMAKE_VARS` for each enabled flag whose `SUB_PROJECTS` intersects the preset's components, and from `GLOBAL_CMAKE_VARS` (which applies regardless of `SUB_PROJECTS`, restricted to hipDNN/provider-owned options `HIPDNN_*`, `HIPKERNELPROVIDER_*`, `HIPBLASLTPROVIDER_*`, `MIOPENPROVIDER_*` so generic variables like `BUILD_TESTING` or `ENABLE_CLANG_TIDY` are never pulled in), when `VAR` exists in the component's CMake files (`projects/hipdnn/` for `hipdnn`/`hipdnn-python`, `projects/hipdnn/samples/` for `hipdnn-samples`, `dnn-providers/integration-tests/` for `hipdnn-integration-tests`, and `dnn-providers/<provider>/` for providers, verified via grep).
      - Pass `-DHIPDNN_ENABLE_KERNEL_INGESTOR=ON` explicitly when enabled to protect warm build caches.
      - Read only `FLAGS.cmake`—do not copy `CMAKE_ARGS` plumbing from `ml-libs/CMakeLists.txt` (`-DROCM_PATH=`, `-DROCM_DIR=`, `-DHIP_DNN_BUILD_PLUGINS=OFF`, `-DHIP_DNN_GENERATE_SDK_HEADERS=OFF`, `-DROCKE_KPACK_PYTHON_DIR=...`).
      - `MIOPEN_ENABLE_HIPDNN_WRAPPER=ON` is opt-in only for `miopen` presets (`miopen-with-provider`, `miopen-hipdnn-dev-all`).
      - Optional: pass `-DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=OFF` for faster non-shim local iteration (cuDNN compatibility adds tests across hipDNN presets and sample targets when `hipdnn-samples` is enabled).

7. For `hip-kernel-provider` presets with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` and (`HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` or `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`) (`HIPDNN_ENABLE_KERNEL_INGESTOR=OFF` disables ingestor/DVC checks; both FlyDSL and rocKE `OFF` need no DVC pull), pull DVC descriptors from `<repo-root>`:
   - On Linux, ensure `LOGNAME` is non-empty; in enroot with read-only `/var/tmp`, configure a writable cache directory `<writable-dir>` first:
     ```bash
     dvc config --local core.site_cache_dir <writable-dir>
     ```
   - Pull enabled families (full family required, not single-arch):
     ```bash
     dvc pull -r ingestor --recursive dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/FlyDSL
     ```
     - `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/FlyDSL` (~278 MiB, when `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` and using the default in-tree `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT`).
     - `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/rocKE` (~37 MiB, when `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` and using the default in-tree `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT`).
     - `dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/test_descriptors/integration/rocKE` whenever `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` (regardless of `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` or `HIPKERNELPROVIDER_ENABLE_TESTS`).
   - Pass `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` whenever all required `dvc pull` commands succeeded (catches silent exit-0 empty pulls).
   - **Two-level opt-out / non-interactive fallback**:
     1. **Skip DVC downloads only** (missing or unreachable `dvc` in non-interactive runs, offline C++ dev, or user DVC opt-out): keep `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` / `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, omit `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON`, and emit a warning in `## Report`. C++ compilation and unpulled rocKE bundle exclusion stay green, while **both** FlyDSL host unit tests (`flydslShipsAnywhere`) and FlyDSL GPU tests (`reportUnstaged`) fail on FlyDSL-supported target archs unless DVC is pulled or `-DHIPKERNELPROVIDER_ENABLE_FLYDSL=OFF` is passed.
     2. **Disable feature entirely**: pass `-DHIPKERNELPROVIDER_ENABLE_FLYDSL=OFF` and/or `-DHIPKERNELPROVIDER_ENABLE_ROCKE=OFF` on explicit user request (or when running FlyDSL host or GPU tests without FlyDSL DVC shards).
   - Note: `dnn-providers/integration-tests/integration-test-bundles/` uses a separate `golden-data` remote copied at configure time.

8. Configure from `<repo-root>`. Always bind the preset configure to the selected `<build-dir>` so configure and build operate on the same tree:
   ```bash
   cmake --preset <preset> -B <build-dir> [extra -D options]
   ```
   Example (`hipdnn-providers-all` with derived TheRock flags and DVC enforcement):
   ```bash
   cmake --preset hipdnn-providers-all -B <build-dir> -DHIPDNN_ENABLE_SDPA=ON -DHIPDNN_ENABLE_KERNEL_INGESTOR=ON -DHIPKERNELPROVIDER_ENABLE_FLYDSL=ON -DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON -DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON
   ```
   Add `-DROCM_PATH=<path>` when a ROCm path is resolved or provided, `-DGPU_TARGETS=<arch>` whenever provided or required on GPU-less `hip-kernel-provider` builds (and always on Windows), and `-DCMAKE_PROGRAM_PATH=<clang-path>` on Windows. GPU-less or bare-metal hosts may also need `-DGPU_TARGETS=<arch>` and `-DHIPKERNELPROVIDER_KPACK_PYTHON_DIR` / `-DHIPKERNELPROVIDER_KPACK_ALLOW_FETCH=ON` on the example above.

   **`hip-kernel-provider` (`HIPDNN_ENABLE_KERNEL_INGESTOR=ON`) & rocKE Prerequisites**:
   - `HIPDNN_ENABLE_KERNEL_INGESTOR` gates `hipdnn_validate_descriptors` across presets (`OFF` skips HIP MLops).
   - On `hip-kernel-provider` builds with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`:
     - A HIP compiler (`CMAKE_HIP_COMPILER` or `CMAKE_CXX_COMPILER`, supplied by the preset toolchain) and concrete `GPU_TARGETS` on GPU-less nodes.
     - `rocm-kpack` CMake package plus Python package via `HIPKERNELPROVIDER_KPACK_PYTHON_DIR` (or `/opt/rocm-kpack/python` when present) or `-DHIPKERNELPROVIDER_KPACK_ALLOW_FETCH=ON`.
     - `msgpack` and `zstandard` in `Python3_EXECUTABLE`, plus `pytest` when `HIPKERNELPROVIDER_ENABLE_TESTS=ON` or `HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES=ON`.
     - `dvc` when `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON` or `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` (see step 7).
   - Additional `HIPKERNELPROVIDER_ENABLE_ROCKE=ON` gates: `pip`, `setuptools>=64.0`, `wheel` (only when `setuptools < 70.1`), and resolvable `libamd_comgr` (see `HIPKERNELPROVIDER_ROCKE_COMGR_LIB` below).
   - `HIPDNN_ENABLE_SDPA=OFF` `#ifdef`-compiles out the frontend SDPA API and plans silently decline; keep `ON` in both SDK and provider for attention graphs.
   - `windows_rocm_setup.py` provisions ROCm wheels only (none of the Python/DVC packages above).

   **Superbuild-Only Flags** (beyond the TheRock feature flags derived in step 6):

   | Flag | Default | Needed when |
   |---|---|---|
   | `HIPKERNELPROVIDER_KPACK_PYTHON_DIR` | unset | Directory **containing** `rocm_kpack/`; locates the Python package, not an interpreter (`/opt/rocm-kpack/python` is auto-searched when present in dev containers). |
   | `HIPKERNELPROVIDER_KPACK_ALLOW_FETCH` | OFF | Fetch pinned `rocm_kpack` Python sources when `HIPKERNELPROVIDER_KPACK_PYTHON_DIR` is unset (network required; Python sources only). |
   | `Python3_EXECUTABLE` | system | Explicit interpreter carrying `msgpack`, `zstandard`, and `pytest` (used directly by HKP packaging; rocKE prepends its private `hkp-rocke-python` wheel import directory to `PYTHONPATH`). |
   | `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` | in-tree `.../kernel_ingestor_engine/descriptors` | `CACHE PATH` naming the authored descriptor root (`HipMlops`, `hip`, `rocKE`, `FlyDSL`). Empty or arch-pruned roots are dormant; set to a non-directory is fatal. |
   | `HIPKERNELPROVIDER_ROCKE_COMGR_LIB` | unset | Explicit `libamd_comgr` path when Windows `System32` shadows `amd_comgr.dll` or wheel-only Linux places `libamd_comgr.so.*` in `_rocm_sdk_core/lib/` instead of `_rocm_sdk_devel/lib/` (invisible to rocKE's `ctypes` search); standard `/opt/rocm` Linux builds auto-derive it from `amd_comgr`. |
   | `ENABLE_ASM_SDPA_ENGINE` | ON | Controls the incumbent ASM SDPA engine; disabling it is not proof that a new engine serves a graph. |
   | `HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES` | OFF | Packaging probes (`hkp_add_packaging_probe`, target `hkp_packaging_probes`, ctests `hkp-probe-<arch>`, `hkp-probe-<NAME>`, and `hkp-probe-tools`; requires `pytest`); ON in superbuild CI lanes. |
   | `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS` | OFF | Fail configure instead of warning when an enabled DVC-stored rocKE or FlyDSL descriptor is unpulled; pass `ON` whenever all required `dvc pull` commands succeeded. |
   | `HIPKERNELPROVIDER_ENABLE_TESTS` | ON | Controls `hip-kernel-provider` tests (and `pytest` requirement alongside `HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES`). |
   | `ROCM_LIBS_ENABLE_ROOT_CTEST` | env / OFF | Enables root superbuild CTest aggregation across enabled components. |
   | `ENABLE_CLANG_TIDY` | ON on Linux, OFF on Windows | Runs clang-tidy on every `clang_tidy_check()` C++ compile across hipDNN and providers. `-DENABLE_CLANG_TIDY=OFF` is fine for local iteration; run `hipdnn-tidy` on changed files before a PR. |

   These `hip-kernel-provider` flags only take effect on presets that build `hip-kernel-provider`: `hipdnn-providers-all`, `hip-kernel-provider`, `hipdnn-dev-all`, and `miopen-hipdnn-dev-all` (not the default `hipdnn-providers` preset).

   **There is no per-producer production switch.** Producer selection is per-UKD on `kernel_source.kind`, so one source root feeds every producer and the descriptors under the root decide what gets built. With `HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, rocKE is resolved once for *every* root, test roots included, so an unresolvable comgr is fatal at configure even in a hip-only build (`HIPKERNELPROVIDER_ROCKE_COMGR_LIB` names an explicit `libamd_comgr` when needed). With it OFF, no root resolves comgr or runs the rocKE producer.

   For an ingestor create/extend task, [the ingestor RUNBOOK](../hipdnn-ingestor-engine/RUNBOOK.md) owns the full sequence. Early device/workspace feasibility has no installation requirement; installed probing follows build and installation. Build production packaging as well as provider, validator and applicable tests; a plugin build alone does not show that current descriptors were packed.

   Declarations travel in UKD `provenance.specialization_contract`. Only the producing compiler writes `provenance.effective_spec`, distinct from authored `provenance.spec`; generic generation is toolchain-free. No packaging `--profile`, CMake `PROFILES` or external root manifest is part of this interface. Read the packaging reference at `dnn-providers/hip-kernel-provider/descriptor-packaging/README.md`, resolved against the `<repo-root>` from step 1 rather than this skill's own directory — an installed skill is copied without the tree above it. A build is not compiler-agreement, native-registration or numerical evidence by itself; the RUNBOOK requires those observations against the final installation.

9. Build with output redirected to a log file (`<log>`):
   ```bash
   cmake --build <build-dir> > <log> 2>&1
   ```
   If explicit jobs are allowed and requested, pass them through to CMake/Ninja. On failure, report the log path and tail the last relevant lines.

10. If the build fails with a stale CMake cache error such as `does not match the source`, clean the selected `<build-dir>` once, reconfigure with the same `-B <build-dir>` command, and retry once. Do not loop.

11. On Windows, always stage the wheel's System32-shadowed DLLs (`amd_comgr.dll` and the HIP runtime `amdhip64_<N>.dll`) app-local into `<build-dir>/bin` after a successful build:
    ```bash
    python3 <scripts>/stage_shadowed_dlls.py --rocm-bin <rocm-bin> --build-dir <build-dir> --verbose
    ```
    The AMD driver leaves old copies of `amd_comgr.dll` and `amdhip64_<N>.dll` in `C:\Windows\System32` that outrank the wheel's copies on PATH. Stale comgr makes MIOpen fail to JIT-build kernels at runtime (GCN-assembly Winograd solvers are the common example, but the mismatch is not limited to them); a stale HIP runtime makes the wheel's rocBLAS fault with an access violation (`SEH exception with code 0xc0000005`) in MIOpen's GEMM conv solvers, after which the test process can hang. Do this on every Windows build rather than only when a specific kernel path is expected. The Win32 loader checks the executable's own directory before System32, so an app-local copy in `<build-dir>/bin` wins; PATH manipulation alone cannot. The helper compares each wheel DLL's PE version against any already-staged copy and **skips the copy when the versions match** (content-hash fallback when version metadata is absent), so it is cheap to re-run. This step is a no-op on Linux. The build's `stage_shadowed_rocm_dlls` target and the test runner (`cmake_run.py`) stage the same DLLs on their own as well, so this build step is belt-and-suspenders that makes the app-local copies present immediately after build.

## Report

Summarize:

- Preset used and components expected from that preset
- Resolved TheRock `therock-ref`, `FLAGS.cmake` source (local git, GitHub API/raw, or offline snapshot — recording both checkout `therock-ref` and snapshot SHA `655669244193` when offline), and applied feature flags
- DVC pull status, opt-out mode, or warnings (including FlyDSL host/GPU test impact if DVC was skipped)
- Build result, build directory, and log path
- Windows ROCm, Clang, and GPU target values when applicable
- Next step: run `hipdnn-superbuild-test` if tests are needed

## Notes

- `scripts/windows_rocm_setup.py` and `scripts/stage_shadowed_dlls.py` are bundled in this skill so linked and copied installs work independently. `windows_rocm_setup.py`'s Windows wheel-provisioning logic is a Python port of `projects/hipdnn/scripts/windows/wheel_build_setup.ps1`; that PowerShell script is available for interactive users.
- `stage_shadowed_dlls.py` only does work on Windows; it stages the wheel's `amd_comgr.dll` and `amdhip64_<N>.dll` app-local and emits a diagnostic for each one also present in `C:\Windows\System32` (those copies shadow PATH and are why the app-local copies are needed).
- The build's `stage_shadowed_rocm_dlls` target (`projects/hipdnn/cmake/WindowsDllStaging.cmake` and `dnn-providers/cmake/WindowsDllStaging.cmake`) is the primary mechanism for app-local staging. `stage_shadowed_dlls.py` is kept on purpose rather than as a leftover: it covers build trees configured before that target existed, and a newly discovered System32-shadowed DLL can be added to the script right away, ahead of the matching CMake change. When you add a DLL to one, add it to the other.
- Missing provider dependencies such as MIOpen or hipBLASLt still need to be installed or available through the selected ROCm environment.
- Product test execution is intentionally out of scope for this skill.
