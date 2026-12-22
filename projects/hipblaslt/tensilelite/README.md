# TensileLite

## Building and Running Tests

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

While full test suites can be run with a single `tox` command, developers may wish to
build the hipBLASLt tensilelite client executable (`tensilelite-client`) and run individual tests separately.
This is useful for debugging specific problems or isolating issues in a specific test.

### Run Test Suite with Tox

The standard workflow for running the entire test suite is to use `tox`. This command will build
`tensilelite-client` and execute all tests.

```
cd rocm-libraries/projects/hipblaslt/tensilelite
tox -e py3 -- tensilelite/Tests -m common
```

Subsequently, you can run just the TensileLite unit tests via:

```
tox -e unit -- tensilelite/Tests/unit
```

### Generate coverage report with Tox

```
cd rocm-libraries/projects/hipblaslt/tensilelite
tox -e coverage
```

This will:
- Run all unit tests with coverage
- Run all common tests with coverage
- Generate HTML, XML, and JSON reports
- Display a summary in the terminal

```
cd rocm-libraries/projects/hipblaslt/tensilelite
tox -e coverage-unit
```

Runs only Python unit tests.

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

### Pre-commit hook (affected tests)

An opt-in git pre-commit hook runs the unit + characterization tests affected by
your staged TensileLite changes and blocks the commit on real failures (it falls
back to the full unit + characterization suite when it cannot narrow the set). It
runs `uv run pytest`, which imports rocisa (a HIP native extension), so install and
commit from inside a ROCm dev container (HIP at `/opt/rocm`, a Python with dev
headers). Run `invoke rocisa` explicitly after native rocisa changes. Mount the
repo at the same absolute path inside the container as on the host — git
worktrees use an absolute gitdir pointer, so a different mount breaks git.

```
cd rocm-libraries/projects/hipblaslt/tensilelite
uv sync                          # provisions deps, rocisa, and the pre-commit app
uv run invoke precommit-install  # writes the git hook (once per clone)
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

**4. Build with tox (Custom Build Args)**

This workflow uses `tox` with custom CMake arguments, which is useful for creating
specialized builds (e.g., Debug builds) and setting the architecture.

```
# build the client using tox with custom CMake flags
cd rocm-libraries/projects/hipblaslt/tensilelite
TENSILELITE_CLIENT_ARGS="--build-type Debug --gpu-targets gfx90a --clean" tox -e py3 -- tensilelite/Tests -m common

# run tests with a single pytest worker (useful for debugging)
TENSILE_NUM_PYTEST_WORKERS=1 tox -e py3 -- tensilelite/Tests -m common
```

`invoke build-client` follows the existing `tensilelite` CMake preset by default.
In this repo, `/opt/rocm` compiler settings come from the preset and
`CMAKE_EXPORT_COMPILE_COMMANDS` is enabled by default.

Use these flags when you want to override or make that behavior explicit:

* `--rocm-path <path>`: Override the compiler toolchain to use `<path>/bin/amdclang` and `<path>/bin/amdclang++`
* `--export-compile-commands`: Explicitly force `CMAKE_EXPORT_COMPILE_COMMANDS=ON`
* `--enable-rocprof`: Sets `TENSILELITE_CLIENT_ENABLE_ROCPROFSDK=ON`

### Speeding Up Builds with ccache

Install ccache to cache compiled objects across rebuilds:

```bash
sudo apt install ccache    # Ubuntu/Debian
```

`invoke rocisa` and `invoke build-client` will detect ccache automatically
and use it as the compiler launcher. No additional configuration is needed.

### Environment Variables

* `TENSILE_NUM_PYTEST_WORKERS`: Number of parallel pytest workers used by tox (default: `4`)
* `TENSILELITE_CLIENT_ARGS`: Additional arguments passed to `invoke build-client` during tox runs

### Options

* `TENSILELITE_ENABLE_HOST`: Enables generation of tensilelite host (default: `ON`)
* `TENSILELITE_ENABLE_CLIENT`: Enables generation of tensilelite client application (default: `ON`)
* `TENSILELITE_BUILD_TESTING`: Build tensilelite host library tests (default: `OFF`)
* `TENSILELITE_CLIENT_FORCE_RPATH`: Tags the client's library search path as DT_RPATH, so `LD_LIBRARY_PATH` cannot replace the libraries it was built against, HIP and HSA included. Needs `patchelf`; without it, configure warns and the client keeps DT_RUNPATH (default: `ON`)
* `GPU_TARGETS:` Semicolon separated list of gfx targets to build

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
