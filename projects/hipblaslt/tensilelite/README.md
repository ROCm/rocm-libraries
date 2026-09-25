# TensileLite

TensileLite is hipBLASLt's Python generator, logic validator, and tuning
workflow. Released Python wheels are part of a matched ROCm SDK. The intended
final runtime contract has two installation models:

- **Python SDK packages:** the active `rocm-sdk-core.__version__` is the full
  ROCm publication identity. Core tool trampolines from that Python
  environment run the compiler and toolchain commands. The final client model
  uses a `rocm-sdk-libraries` trampoline for its library-owned native payload.
  Until that payload ships, a client request reports that it is unavailable.
- **Conventional prefix:** an explicitly selected prefix from `ROCM_PATH`,
  `/opt/rocm`, or a ROCm tool discovered on `PATH` supplies root-relative
  tools and the native client. Its `.info/version` is authoritative only for
  the base `A.B.C` compatibility line, so it cannot distinguish nightly, RC,
  or CI publications on that line.

The two models do not borrow paths from each other. `rocisa` is a
separately prepared Python dependency; TensileLite requires it to be importable
but does not prescribe its ABI or native-artifact layout.

At present, the Python-SDK path and strict wheel/ROCm version comparison are
implemented but deliberately gated off until TheRock forwards the required
package identity and SDK payload. Production uses conventional-prefix discovery
and bypasses the version comparison during that transition.


## Supported interface

```bash
tensilelite benchmark-cluster --help
tensilelite create-library --help
tensilelite generate-summations --help
tensilelite logic --help
tensilelite logic-to-yaml --help
tensilelite merge-library --help
tensilelite retune-library --help
tensilelite run --help
tensilelite update-library --help

# Equivalent module form
python -m tensilelite --help
```

The default wheel exposes `import tensilelite`; it does not provide the legacy
`Tensile` namespace or `Tensile/bin` launchers. An optional
`tensilelite-tensile-compat` wheel supplies deprecated command aliases only.


## Benchmark results files

Benchmark-only configurations omit results CSVs unless LibraryLogic or the Ductile
backend consumes them. To keep CSVs for manual inspection or external scripts, add
this setting to the benchmark YAML:

```yaml
GlobalParameters:
  ForceResultsFile: true
```

`ForceResultsFile` defaults to `false`. Required CSVs are always written for
LibraryLogic and Ductile. The opt-in also applies to `--use-cache` reruns and
tile-selection results. With `ForceRedoBenchmarkProblems: false`, a retained CSV
allows completed benchmarks to be skipped on a rerun.


## Released installation

For a conventional ROCm prefix, use the wheel index delivered with the target
release and select that same prefix:

```bash
export ROCM_PATH=/opt/rocm
python -m pip install --index-url <rocm-wheel-index> tensilelite
python -c 'import tensilelite, rocisa; print(tensilelite.__version__)'
```

With TheRock's Python SDK, install the matching core, libraries, and device
payload in the same Python environment before installing TensileLite. TensileLite
uses the core package's full Python distribution version and its interpreter's
tool trampolines; it does not require `rocm[devel]` or a synthetic ROCm prefix:

```bash
python -m pip install --index-url <rocm-wheel-index> \
  'rocm[libraries,device-<target>]'
python -m pip install --index-url <rocm-wheel-index> tensilelite
```

When the strict validation gate is enabled, import fails when the wheel and ROCm
release differ or when rocisa cannot be imported. The client is resolved and
validated only when a
benchmark/validation workflow requests its path. A configured client binding
always wins for a conventional-prefix installation. The Python SDK model
currently reports that the client is unavailable because `rocm-sdk-libraries`
does not yet ship it; its final state uses that package's exact
`tensilelite-client` console script from the active Python environment. The
conventional-prefix model uses
`$ROCM_PATH/libexec/hipblaslt/tensilelite/tensilelite-client` (with `.exe` on
Windows). Neither model performs a broad client search on `PATH`.

Optional runtime capabilities remain available as extras:

```bash
python -m pip install 'tensilelite[profile]'     # yappi profiling
python -m pip install 'tensilelite[hip-query]'   # hip-python GPU queries
python -m pip install 'tensilelite[orjson]'      # preferred JSON accelerator
python -m pip install 'tensilelite[ujson]'
python -m pip install 'tensilelite[simplejson]'
```

Only one JSON extra is needed. If multiple backends are installed, TensileLite
prefers orjson, then ujson, then simplejson, and finally the Python standard
library.


## Source development

From a Linux ROCm development environment, the one-command setup installs the
shared development requirements and editable rocisa, builds/stages
`tensilelite-client`, and installs TensileLite editably into the active Python
environment:

```bash
cd rocm-libraries/projects/hipblaslt/tensilelite
invoke install --gpu-targets gfx942
```

The editable installation records the built client's absolute path in the
current user's keyed `~/.tensilelite/bindings/` registry. Python source edits
are immediately visible; rerun `invoke build-client` after client source or
CMake changes.

`invoke install` also installs the standalone stinkytofu binding used by the
gfx1250 backend when a gfx1250 GPU is detected. Pass `--stinkytofu on|off` to
force the decision, or `--rebuild-stinkytofu` to rebuild an already-installed
binding. After changing rocisa or stinkytofu C++ sources, rerun `invoke rocisa`
(or `invoke install`).

Each step remains available independently. A manual source install may bind any
existing client executable:

```bash
python -m pip install -r requirements-dev-common.txt
invoke build-client --gpu-targets gfx942

TENSILELITE_ROCM_VERSION="$(<"${ROCM_PATH:-/opt/rocm}/.info/version")" \
  python -m pip install --no-build-isolation --no-deps -e .
python -m tensilelite_configure_client \
  --client "$PWD/build_tmp/tensilelite/client/tensilelite-client"


# Remove only this installation's development binding.
python -m tensilelite_configure_client --reset
```

The client value must be an absolute executable whose exact `--version`
matches the installed distribution. A configured binding is exclusive: a
broken configured path never falls back to the production client. Configuration
does not alter the wheel, and the client selection is frozen after its first
request in a process. Use a fresh process after changing or resetting a binding.


### Updating Python dependencies

By default, `uv lock` keeps existing pins and locks any new or upgraded package
to its newest compatible version. This applies to direct and transitive
dependencies alike. To make sure our tests cover compatibility with the minimum
versions declared in `pyproject.toml`, prefer locking direct dependencies to
their declared minimum when adding or upgrading them.

After updating `pyproject.toml`, run from this directory:

```bash
uv lock --upgrade-package '<package>==<minimum>'
python scripts/generate_requirements.py
python scripts/generate_requirements.py --check
```

Review the version changes in `uv.lock` and the generated requirements. See uv's
[lock update rules](https://docs.astral.sh/uv/concepts/projects/sync/#upgrading-locked-package-versions).


## Tests

Tox builds the client, configures the active editable installation, and uses the
selected real ROCm SDK before importing either Python package:

```bash
tox -e unit -- tensilelite/Tests/unit
tox -e py3 -- tensilelite/Tests -m common
tox -e coverage-unit
tox -e coverage
```

Useful variables:

- `TENSILELITE_TEST_ARCH`: architecture used for unit-test staging (default
  `gfx942`).
- `TENSILE_NUM_PYTEST_WORKERS`: pytest worker count (default `4`).
- `TENSILELITE_CLIENT_ARGS`: extra arguments forwarded to `invoke build-client`
  by full/coverage tox environments.

The optional affected-tests hook is installed with:

```bash
TENSILELITE_ROCM_VERSION="$(<"${ROCM_PATH:-/opt/rocm}/.info/version")" uv sync
invoke build-client --gpu-targets gfx942
invoke configure-client --build-dir build_tmp
uv run invoke precommit-install
```

`VERSION` and `tensilelite.GENERATOR_VERSION` identify the generator format and
must remain equal. A build from a checkout is a development build versioned
`5.0.0+g<commit>` (`.dirty` when the checkout has uncommitted changes). Only
TheRock's build stamps a ROCm identity: `+rocm<identity>` for releases, release
candidates and nightlies, `+devrocm<identity>` for its development builds.

`git commit` from inside the container then runs the affected tests. Bypass once
with `git commit --no-verify`. On a snapshot mismatch the hook prints a
`--snapshot-update` command scoped to the failing file(s).

### Build client with invoke and Run a Test (Default Path)

This workflow uses `invoke` to build the C++ client into the default `build_tmp`
directory and bind it to the active editable installation.

```
cd rocm-libraries/projects/hipblaslt/tensilelite

# install build prerequisites and TensileLite in the active environment
python -m pip install -r requirements.txt
python -m pip install -e .

# install rocisa as an editable package (once after cloning, or after pyproject.toml changes)
invoke rocisa

# build the C++ client to the default location
invoke build-client
invoke configure-client --build-dir build_tmp

# run a YAML for your GPU; this example is for gfx942
python -m tensilelite run tensilelite/Tests/common/exception/f16_cf32_nan.yaml tensile-out
```

To use another ROCm installation, set `ROCM_PATH` before building and binding
the client, and keep it set when running TensileLite.

### Rebuilding after C++ changes

`invoke build-client` builds the tensilelite-client executable only — it does
**not** rebuild the rocisa Python module (`_rocisa.so`).  If you edit rocisa or
stinkytofu C++ sources you must re-run `invoke rocisa` for those changes to
take effect in Python:

| What you changed | Command to rebuild |
|---|---|
| rocisa C++ sources | `invoke rocisa` |
| stinkytofu C++ sources | `invoke rocisa` |
| tensilelite-client C++ sources | `invoke build-client` |
| rocisa `pyproject.toml` or `CMakeLists.txt` | `invoke rocisa` |

Example workflow after editing stinkytofu or rocisa code:

```bash
# 1. Rebuild the rocisa Python module (includes stinkytofu)
invoke rocisa

# 2. Rebuild the C++ client (if needed)
invoke build-client
```

If you forget to rebuild, importing rocisa will raise an `ImportError` listing
the stale source files:

```
ImportError: rocisa C++ sources are newer than the built _rocisa.so — bindings are stale.
  Modified: .../shared/stinkytofu/src/ir/asm/Function.cpp
  Rebuild:  cmake --build <build_dir> --target _rocisa
```

**3. Build with CMake (Custom Location) and Bind the Client**

This workflow is for when you need to build the client outside the default
`build_tmp` directory. Bind that executable to the active installation before
running a test. Be sure to pass the hipBLASLt project root when configuring.

```
cd rocm-libraries/projects/hipblaslt/tensilelite

# install TensileLite and rocisa (once after cloning)
python -m pip install -r requirements.txt
python -m pip install -e .
invoke rocisa

# configure in a custom directory (e.g., my-custom-build)
cmake --preset tensilelite -S .. -B my-custom-build

# build
cmake --build my-custom-build --parallel

# bind the custom client and run a test
python -m tensilelite_configure_client \
  --client "$PWD/my-custom-build/tensilelite/client/tensilelite-client"
# use a YAML for your GPU; this example is for gfx942
python -m tensilelite run tensilelite/Tests/common/exception/f16_cf32_nan.yaml tensile-out
```
## CMake integration

Device generation builds the canonical controlled-artifact wheel, installs it
into the single CMake-selected Python with `--force-reinstall --no-deps`, and
uses only the in-tree raw rocisa package through a command-scoped `PYTHONPATH`.
It does not resolve or bind `tensilelite-client`. Do not run two configurations
concurrently against one Python environment.

Device-generation builds require Python 3.10 and Python development headers;
stable-ABI rocisa builds require Python 3.12. A true host-only build does not
require TensileLite Python. Standalone Windows builds must set `ROCM_PATH` to
the SDK used for the build.

Relevant options:

- `TENSILELITE_ENABLE_HOST`
- `TENSILELITE_ENABLE_CLIENT`
- `TENSILELITE_BUILD_TESTING`
- `TENSILELITE_CLIENT_FORCE_RPATH`: retain the client build installation's library
  search paths with `DT_RPATH` (default `ON`). Requires `patchelf`; without it,
  configure warns and retains `DT_RUNPATH`.
- `ROCISA_BUILD_PYTHON` (rocisa-only root configuration)
- `GPU_TARGETS`


## Migrate from the legacy TensileLite commands

The source launchers under `tensilelite/bin/` and the installed `Tensile*`
console scripts have been retired. Install TensileLite in your active Python
environment (use `python -m pip install -e .` from this directory for a
checkout), then replace the old command, keeping its arguments:

- `Tensile` → `tensilelite run`
- `TensileBenchmarkCluster` → `tensilelite benchmark-cluster`
- `TensileCreateLibrary` → `tensilelite create-library`
- `TensileGenerateSummations` → `tensilelite generate-summations`
- `TensileLibLogicToYaml` → `tensilelite logic-to-yaml`
- `TensileLogic` → `tensilelite logic`
- `TensileMergeLibrary` → `tensilelite merge-library`
- `TensileRetuneLibrary` → `tensilelite retune-library`
- `TensileUpdateLibrary` → `tensilelite update-library`
- `TensileVerifyStinkyElfText` → `tensilelite verify-stinky-elf-text`

`TensileGetPath` has no replacement. For bundled resources in Python, use
`importlib.resources` instead of depending on the package's filesystem layout.
These changes do not affect the separate ROCm/Tensile package.

For a new Slurm deployment, supply your cluster's Dockerfile with
`--benchmark-parameters 'SLURM.DOCKER.DockerBuildFile="/path/to/Dockerfile"'`.
The installed package does not ship a Dockerfile.

For generator commands, `python -m tensilelite <command>` is equivalent to the
installed launcher. If you used `--prebuilt-client`, bind the executable with
`tensilelite-configure-client --client <path>` before running.

For a single invocation, set `TENSILELITE_CLIENT` to an absolute executable
path. It takes precedence over the saved binding and the ROCm default without
changing either. TensileLite still validates the client's source and build ROCm.

## Verify Stinky instruction bytes in an ELF object

The installed `tensilelite verify-stinky-elf-text kernel.s kernel.o` command
replaces `TensileVerifyStinkyElfText`. It compares the
`STINKY_TOTAL_INST_BYTES` marker in the assembly with the ELF `.text` size.
It needs `llvm-readelf` or `readelf` on `PATH`, but does not require ROCm. Use
the installed command on a host without ROCm: `python -m tensilelite` loads
the generator package and validates ROCm before it dispatches any command.

## How to Rebuild Object Codes Directly from Assembly

During the tuning process, it is of interest to modify an assembly file/s and rebuild the corresponding object file/s and then relink the corresponding co file. Currently, we generate additional source files and a script to provide this workflow.

A new `Makefile` is added that manages rebuilding a co file during iterative development when tuning. One modifies an assembly file of interest, then runs `make` and make will detect what file/s changed and rebuild accordingly.

Assumptions:

- Each problem directory contains a library directory with one co file corresponding to one architecture

Install TensileLite and rocisa as above, then run the package entry point:

```
python -m tensilelite run \
  <abs-path>/tensilelite/Tests/common/gemm/fp16_use_e.yaml tensile-out
```

To build asm only:

```
# modify an assembly file in
# tensile-out/1_BenchmarkProblems/Cijk_Ailk_Bjlk_DB_UserArgs_00/00_Final/caches/<key>/source/build_tmp/SOURCE/assembly
# The scratch directory is SOURCE, except when a silicon stepping was asked for.
# A stepping shares its ISA with the architecture it steps, so both would otherwise
# claim the same directory; it gets SOURCE-<stepping> instead, and only it does
# (gfx1250 -> SOURCE, gfx1250-strict -> SOURCE-gfx1250-strict).
make co TENSILE_OUT=tensile-out
# re-run the client
```

The Makefile will set the target based on the name of the co file and sets a default wavefront flag but each of these can be customized as follows:

For 64 wavefront size systems,

```
make co TENSILE_OUT=tensile-out ARCH="gfx942" WAVE=64
```

For 32 wavefront size systems,

```
make co TENSILE_OUT=tensile-out ARCH="gfx1100" WAVE=32
```

In addition, we provide `ASM_ARGS` and `LINK_ARGS` as additional customization points for the assemble and link step respectively. If the architecture cannot be detect corectly, you may need to manually add ``ARCH="gfx942:xnack-"`` to the ``make`` command.


## Design records

- `docs/Public.md`: original proposal.
- `docs/PackagingDecisions.md`: accepted choices and rationale.
- `docs/PackagingPlan.md`: implementation and acceptance plan.
- `PythonBuildGrillingDecisions.md`: current canonical Python-build decisions.

<!-- Copyright Advanced Micro Devices, Inc., or its affiliates. -->
<!-- SPDX-License-Identifier: MIT -->
