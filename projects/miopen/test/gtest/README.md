# gtest conventions

Full test-naming rules live on the wiki: https://github.com/ROCm/MIOpen/wiki/GTest-development#naming
(tier prefix, `CPU`/`GPU` hardware token, datatype suffix). `check_names.py` enforces that
schema against `miopen_gtest --gtest_list_tests` (`miopen_gtest_check`) and, when
`MIOPEN_ENABLE_HIPDNN_WRAPPER=ON`, `miopen_wrapper_gtest --gtest_list_tests`
(`miopen_wrapper_gtest_check`).

The prefix of a parameterized instantiation names the `test_categories.yaml` tier that first
selects it: `Quick` (quick), `Standard` (standard), `Comprehensive` (comprehensive) or `Full`
(full, or excluded from every tier). A variant instantiation of the same fixture keeps a suffix
after the tier word, e.g. `StandardNhwc`. The tiers select by prefix (`Quick*/*`,
`Standard*/*`, ...), so a new test needs only the right prefix; to move it to another tier,
rename the prefix. A test with no parameters is still a `TEST_P`: use a fixture on
`::testing::TestWithParam<int>` (or a `using Suite = ::testing::TestWithParam<int>;` alias) and
`INSTANTIATE_TEST_SUITE_P(<Tier>, Suite, ::testing::Values(0))`, so its full name is
`<Tier>/Suite.Test/0`. A plain `TEST`/`TEST_F` has no prefix and runs in no tier, so
`test/utils/gtest_formating_checks.py` rejects it except for the hipDNN shim surface below.
`-DMIOPEN_TEST_ALL=Off` builds run only the `Quick*` instantiations.

## rocjitsu quick category

`test_categories.yaml` owns the `rocjitsu-quick` selection. It starts from the
current hardware quick tier, which includes the FFM positive patterns, and
declares its own exclusions and representative cases. It does not change hardware tiers.

The category excludes expensive fusion/forward/loss/FindDb/BN parameter stress
while retaining smaller cases and applicable directions, datatypes and layouts.
Find2 keeps no-tuning, unlimited-workspace representatives in each direction.
TensorReorder keeps singleton, nondegenerate, per-axis tail, all-large and plane
shapes for every permutation/datatype. Reference kernels retain semantic classes
and interactions per fixture; the FFM FP32/FP16 NCDHW forward fixtures stay complete.
These are representative paths, not numerical coverage of every hardware-quick
parameter. The detailed exclusions and their rationale live in the YAML policy.

GPU HipConv suites are temporarily ignored because gfx1250 kernel-image loading
fails in both rocjitsu and native B0 hardware. Remove that YAML exclusion once the
HipConv image-loading fix lands. HipConv host checks remain selected.

### PR CI and ownership

The installed runner is usable before CI rollout. The companion TheRock
component, `miopen-rocjitsu`, is intended to run it from the current PR build.
MIOpen owns the category, target/profile map, runtime discovery, execution and
validation. The companion uses `base_project=miopen` for MIOpen and CK downstream
selection, without per-architecture component names or a generic CI registry.

TheRock's normal emulation **build** stage supplies rocjitsu. Artifact installation
uses `--rocjitsu`, providing `bin/rocjitsu`, `lib/librocjitsu.so`, its memory helper
and `share/rocjitsu/configs`. No source checkout, dependency installation or compiler
invocation occurs in the numerical test job. MIOpen/CK and all runtime artifacts
come from the build under test.
The component is omitted when `compiler-runtime`, `math-libs`, `ml-libs` or
`emulation` is excluded from the build. Reused stages still provide artifacts.

The companion's quick-tier component runs `--smoke`: the CPU inliner and three
CK FP16 grouped-convolution directions must pass on gfx1250. Once the build
includes the installed runner, select it with `test:miopen-rocjitsu` instead of
`test:miopen`. There is no separate standard or higher-tier numerical CI job;
the broader category remains available on demand without `--smoke`.
`miopen-dbsync` is separate and does not run on quick.

### Adding and testing an architecture

Target selection is declared alongside the category in
`test_categories.yaml:test_categories.rocjitsu-quick.targets`. An additional entry
after qualification can look like:

```yaml
gfx950:
  family: gfx950-dcgpu
  profile: gfx950_mi355x_kmd.json
```

The installed runner selects exactly one supported `AMDGPU_TARGETS` entry, or maps
`AMDGPU_FAMILIES` when targets are unset. An explicit `--arch` disambiguates local
execution. Profiles come from the built rocjitsu artifact; their version and the
actual HSA target must match. Strict variants are not silently collapsed into base
targets. The runner normalizes one emulated GPU while preserving SKU CU topology.

To enable a qualified target in PR CI, also add its architecture to the thin
TheRock component's `include_family` allowlist and select that family for building.
No additional runner script or workflow is needed. gfx950 remains deferred after
numerical failures and a runtime-budget overrun during its initial experiment.

With complete current artifacts installed under `./build`:

```sh
export OUTPUT_ARTIFACTS_DIR=./build
export THEROCK_BIN_DIR="${OUTPUT_ARTIFACTS_DIR}/bin"
export AMDGPU_FAMILIES=gfx125X-dcgpu
export AMDGPU_TARGETS=gfx1250
python "${OUTPUT_ARTIFACTS_DIR}/share/miopen/rocjitsu/run_rocjitsu.py"
```

Without CI environment inputs, pass `--arch gfx1250`. The launcher and registered
profile must come from the installed prefix; there is no source-build fallback.
Missing installed category, exported policy, matching CK plugin, runtime or profile
fails rather than selecting an older artifact's ordinary quick category.
Inherited architecture/strict overrides are removed; memory-wait diagnostics remain
enabled and distinct from numerical-test success.

### Execution and reports

CPU checks run first in up to eight isolated GTest shards, each with up to four
simulator dispatch workers and a disjoint CPU mask. GPU execution defaults to up
to sixteen dispatch workers. The on-demand defaults are 600 seconds per CPU shard
and 2400 seconds for the GPU phase. The CI smoke uses one simulator dispatch
worker and a five-minute job limit. Writable DBs and caches
are isolated outside the artifact prefix. `addkernels` ships beside `miopen_gtest`
for CPU inliner checks.

Reports live under `rocjitsu-work/ARCH/reports/` (`reports-smoke/` for smoke):
`selection.json`, `gtest-filter.txt`, per-phase logs/XML, and the merged verdict.
The runner passes phase filters through native GoogleTest flag files to avoid Linux
argument-size limits. Reports remain local with console/step summaries; richer
generic S3 report publishing is separate infrastructure work, not a new GitHub
artifact-storage path in this integration.
For an exact CLI/CI target, a prior merged verdict is removed before loading the
exported policy, so a failed configuration attempt cannot leave a stale pass.
Every selected identity must be accounted for; missing/duplicate executions and
failed tests fail the job. Discovery listings are not verdicts, and skips/disabled
cases are not numerical coverage. Emulator warnings remain visible and are distinct
from GTest/process failure.

## GPU-free database synchronization

TheRock's `miopen-dbsync` component runs the packaged
`share/miopen/bin/run_dbsync_rocjitsu.py` on a CPU runner. It launches tests with
`mirage --in-process`, using the interposer and configs supplied by TheRock's
`--rocjitsu --mirage` artifacts. It does not build rocjitsu or install packages.

With matching non-ASAN artifacts unpacked into `build`, run once per family:

```sh
AMDGPU_FAMILIES=gfx94X-dcgpu TEST_TYPE=standard \
  python3 build/share/miopen/bin/run_dbsync_rocjitsu.py
```

The artifact tree of a family must contain `miopen_gtest`, the SystemDBs, and the CK
grouped-convolution plugin (`libMIOpenCKGroupedConv_<arch>.so`) of every target in its
rows below. The runner stops if a plugin is missing. It emulates each target under
rocjitsu at the CU count in the table. Before each run it checks that the compiled
`miopen_gtest` lists the named param in `--gtest_list_tests`, then it requires that
exactly that `StaticFDBSync` param ran and opened the named SystemDB:

| `AMDGPU_FAMILIES` | CK plugin | CU | `StaticFDBSync` param | SystemDB |
| --- | --- | --- | --- | --- |
| `gfx94X-dcgpu` | `gfx942` | 304 | `gfx942_304` | `gfx942130` |
| `gfx94X-dcgpu` | `gfx942` | 228 | `gfx942_228` | `gfx942e4` |
| `gfx950-dcgpu` | `gfx950` | 256 | `gfx950_256` | `gfx950100` |
| `gfx90a` | `gfx90a` | 104 | `gfx90a_104` | `gfx90a68` |
| `gfx110X-all` | `gfx1100` | 96 | `gfx1100_48` | `gfx110060` |
| `gfx110X-all` | `gfx1101` | 54 | `gfx1101_27` | `gfx110136` |
| `gfx110X-all` | `gfx1102` | 32 | `gfx1102_0` | `gfx110220` |
| `gfx1150` | `gfx1150` | 16 | `gfx1150_8` | `gfx115010` |
| `gfx120X-all` | `gfx1200` | 32 | `gfx1200_0` | `gfx120020` |
| `gfx120X-all` | `gfx1201` | 64 | `gfx1201_32` | `gfx120140` |
| `gfx125X-dcgpu` | `gfx1250` | 256 | `gfx1250_256` | `gfx1250100` |

The CU column is the physical CU count that the SystemDB name encodes. HIP reports
WGPs on gfx11 and gfx12, so the gfx1100, gfx1101, gfx1150 and gfx1201 params carry half of it. The
`gfx1102_0` and `gfx1200_0` params do not identify a SystemDB at all, which is
why the runner also compares the basename of the find-db that `db_sync.cpp` prints for the run.

One shipped Navi SystemDB is left out on purpose, and the runner prints
`Not validating gfx1151` for it:

- `gfx1151` (`gfx115128`, family `gfx1151`): `StaticFDBSync` still reports wrong
  workspace sizes for `GemmWrwUniversal` and `ConvWinoFuryRxS<2-3>`. The `gfx1151`
  family therefore validates nothing and exits 0.

Exit status zero alone does not prove coverage. The runner also exits 0 for a family
that has no target and for the `quick` tier, which intentionally skips it. The JSON
check only runs after the runner has selected a target, so look for one line per row
of the family in the log:

```
StaticFDBSync gfx942 @ 228 CU: checked StaticFDBSync/gfx942_228 ("gfx942", 228) on gfx942e4.HIP.fdb.txt
```

A job whose `TEST_TYPE` is `quick` skips the runner and prints
`TEST_TYPE=quick: skipping GPU-free dbsync`. Do not count such a job as coverage.

The runner's own checks are tested without rocjitsu or a GPU by
`dbsync/test_run_dbsync_rocjitsu.py`, which pre-commit runs when the runner or
`db_sync.cpp` changes. That test reads `db_sync.cpp` as text. Which params the build
registers is checked by the runner against the binary itself.

## hipDNN shim surface

A test belongs to the hipDNN backend-swap surface if its full gtest name contains the
token `HipdnnShim`. Every shim test carries it in its suite name, e.g.
`INSTANTIATE_TEST_SUITE_P(Standard, GPU_HipdnnShimBNFwdTrain_FP32, ...)` or
`TEST_F(GPU_HipdnnShimConvFwdApi_FP32, ...)`. It cannot go in an instantiation's prefix, because
`check_names.py` requires that prefix to be one of `Quick`/`Standard`/`Comprehensive`/`Full`.

In combined builds (`MIOPEN_TEST_DISCRETE=OFF`) with `MIOPEN_ENABLE_HIPDNN_WRAPPER=ON`, all
wrapper tests (every `hipdnn_*.cpp`, auto-collected into `MIOPEN_WRAPPER_TESTS`, plus
`version_api.cpp` and `wrapper_routing.cpp`) are compiled into their own lightweight binary,
`miopen_wrapper_gtest`, instead of `miopen_gtest`. Keeping them out of `miopen_gtest` avoids
monolithic startup overhead on parity replays and keeps `miopen_gtest` and `test_categories.yaml`
free of `*HipdnnShim*` exclusions.

The token is deliberately specific: it is a filter, so a generic word like `Forwarding`
would sooner or later pull in an unrelated test and silently double its runtime.

`wrapper_test_categories.yaml` defines the four forwarding-parity tiers (`quick`, `standard`,
`comprehensive`, `full`) for `miopen_wrapper_gtest`: `quick` runs `Quick*/*HipdnnShim*`,
`standard` adds `Standard*/*HipdnnShim*` and plain `GPU_HipdnnShim*` suites, `comprehensive`
adds `Comprehensive*/*HipdnnShim*`, and `full` runs `*HipdnnShim*` (and carries the
`forwarding_parity` label so `ctest -L forwarding_parity` replays the full surface once).
New parameterized `GPU_HipdnnShim*` suites intended for PR presubmit must use the `Quick` or
`Standard` prefix rather than `Full`.
Per-GPU (or per-GPU, per-OS) shim exclusions belong under `exclude_gpu` in
`wrapper_test_categories.yaml`, and OS-wide exclusions belong in each tier's
`exclude_windows`/`exclude_linux` list — not `add_gtest_negative_filter` or
`test_categories.yaml`.

`GPU_HipdnnShimConvDevice_FP32` needs two GPUs. With fewer it skips in both replays, and the
comparison counts that as agreement, so a green parity entry on a one-GPU runner says nothing
about it. No CI job runs it today: TheRock's two-GPU runner pool is not enabled for MIOpen, so
the `ci:run-multi-gpu` label alone does not run it. Run it by hand after changing how a forwarded
call picks its device.

To run it by hand:
1. Use a machine with at least two GPUs and a build made with `MIOPEN_ENABLE_HIPDNN_WRAPPER=ON`,
   `MIOPEN_TEST_DISCRETE=OFF` and `BUILD_DEV=OFF`. With `BUILD_DEV=ON` the provider's inner
   MIOpen handle can be created on a different GPU than the caller's (it picks one from the
   process id), so the test can fail for a reason that has nothing to do with the change.
2. Make exactly two GPUs visible, for example `export ROCR_VISIBLE_DEVICES=0,1`.
3. Run the cases once with forwarding enabled and once disabled:
   ```sh
   MIOPEN_HIPDNN_FORWARDING=enabled ./bin/miopen_wrapper_gtest --gtest_filter='GPU_HipdnnShimConvDevice_FP32.*'
   MIOPEN_HIPDNN_FORWARDING=disabled ./bin/miopen_wrapper_gtest --gtest_filter='GPU_HipdnnShimConvDevice_FP32.*'
   ```
4. Check that both runs end with `[  PASSED  ] 2 tests.` and no `SKIPPED`. A skip means fewer
   than two GPUs were visible, and it proves nothing.

To qualify, a shim-surface test must:
1. Reach compute only through a public `miopen.h` entry point — never through
   `miopen::solver::` or `ProblemDescription` directly.
2. Validate against an independent CPU or analytically-known reference, not a
   self-comparison.
3. Use a tolerance appropriate for cross-implementation comparison, not
   bit-reproducibility.

See `hipdnn_shim_conv.cpp` and `hipdnn_shim_batchnorm.cpp` for worked examples.

### Tolerances

Every shim test that checks a floating-point result does it through `CheckWithinTolerance` in
`hipdnn_shim_helpers.hpp`, which fails when `miopen::rms_range(reference, result)` reaches
`Tolerance<T>()`. `rms_range` is the root-mean-square difference divided by the largest
magnitude in the reference, so the threshold is relative to the size of the output. `T` is
the tensor's element type, so the threshold depends on the data type, not on the operation:

| Type | Threshold |
|---|---|
| `float` | `80 * epsilon`, about 9.5e-6 |
| `half` | `80 * epsilon`, about 7.8e-2 |
| `bfloat16` | `4 * epsilon`, about 3.1e-2 |

These are the values `ConvFwdSolverTestBase::ThresholdChecks()` uses for MIOpen against the
CPU reference. They have not been re-derived for MIOpen against hipDNN. The tests do not rely
on the threshold being generous: inputs are whole numbers small enough that the exact result
is representable, so the threshold only has to cover rounding the kernel adds. Per operation
family:

- **Convolution forward, backward data and backward weights, `float`.** Inputs are whole numbers
  below 17 (below 13 for `dy`), and every sum is at most about 4e4, far below 2^24. A kernel
  that adds the products directly is therefore exact. Winograd and FFT algorithms round in
  their transforms, and `EveryFoundAlgorithmMatchesCpuReference` runs every algorithm Find
  returns, so that test is where the `float` threshold is exercised.
- **Convolution in `half` and `bfloat16`** (`hipdnn_shim_conv_translation.cpp`). Inputs are
  whole numbers below 5, so that a backward-weights sum cannot pass `half`'s maximum of 65504.
  Forward sums reach 2304. `half` holds every whole number to 2048, so only the top of that
  range is rounded. `bfloat16` holds whole numbers only to 256, so most outputs are rounded
  once when stored (at most about 2^-8 relative), which the `bfloat16` threshold absorbs.
- **Fused convolution, bias and ReLU, `half`.** Inputs are whole numbers in [-4, 4] and every
  product and partial sum is at most 2048, so the expected result is exact in `half`. A
  disagreement beyond the threshold is a real one, not accumulated rounding.
- **Grouped, transposed and rank-varied convolution, scaled convolution.** `float` data, whole
  numbers below 17, checked with the `float` threshold.
- **`int8` input.** There is no tolerance: the result is integer-valued and compared for
  equality.
- **FP8 and BFP8 convolution** (`hipdnn_shim_conv_settings.cpp`). Inputs are exact powers of two in
  `{0, 0.25, 0.5, 1}`, and the host exponent bias is matched to the device. Served outputs are
  checked within `1 * epsilon` (0.125 for FP8, 0.25 for BFP8) rather than `Tolerance<T>()`, which
  multiplies by 80.

If a new shim test needs a different threshold, add it next to the case that needs it with
the reason, rather than raising `Tolerance<T>()` for every test.

## Forwarding parity harness

With `MIOPEN_ENABLE_HIPDNN_WRAPPER=ON`, each `*_forwarding_parity*` ctest entry runs
`script/run_forwarding_parity.py`. It replays the shim surface twice, once with
`MIOPEN_HIPDNN_FORWARDING=disabled` and once with `=enabled`, and requires the two runs to
agree test for test. The runs can differ only for entry points listed in
`kForwardingEntries` in `src/private/routing.cpp`, so a shim test that reaches an entry point
outside that list runs the same code twice and checks nothing.

"Agree" means the same set of tests with the same outcome in both runs. It does not mean
the two runs produced bit-identical output. Each test judges its own result against a CPU
reference within the tolerance above, so parity is "no regression under tolerance". Where
one run serves a call and the other declines it (or the reverse), the test records that with
a `parity_*` property, and `known_forwarding_divergences.txt` lists the gaps that are
accepted for now (see "Known divergences" below).

### Adding an entry point to the forwarding set

A change that adds an entry point to `kForwardingEntries` needs all of these, and reviewers
should check each one:

1. A hipDNN implementation of the entry point. Until it has one, its generated stub in
   `wrapper_passthrough.cpp` sends a forwarded call to `hipdnn::ForwardingNotImplemented`, which
   fails with `miopenStatusNotImplemented` instead of running MIOpen. To add the implementation,
   move the stub into `wrapper.cpp`, replace its dispatch line with a `MIOPEN_WRAPPER_FORWARD`
   call to the new function (as the convolution stubs do), and rerun the generator (see
   "Wrapper sources are generated" below).
2. A test in the shim surface (suite name contains `HipdnnShim`) that reaches the entry point
   through the public `miopen.h` API, checks against a CPU or analytically-known reference
   within tolerance, and checks that the call was actually served. See "hipDNN shim surface"
   above for what qualifies.
3. A tolerance note for the new operation family in "Tolerances" above, if its data or
   accumulation differs from the families listed there.
4. An update to `DefaultSetIsConvolutionAndBatchnorm` in `wrapper_routing.cpp`. It makes the
   addition deliberate; it does not check that item 2 exists.
5. A `known_forwarding_divergences.txt` line for any case where forwarding serves a call that
   MIOpen declines, or the reverse.

Why it is set up this way:

- **Only the shim surface is replayed.** The rest of the suite reaches compute through
  internal headers that bypass the wrapper, so replaying it would cost two full runs to prove
  nothing, and any flaky test in it would look like a real divergence.
- **One ctest entry, not three tied together by a fixture.** A sharded ctest run hands out
  whole entries, so the members of a fixture can land in different shards and fail there as
  unsatisfied. The script runs the two replays and the comparison itself, and stops before the
  comparison if a replay fails.
- **Dedicated CTest directory (`bin/MIOpenWrapper/CTestTestfile.cmake`).** Combined flag-ON
  builds install the wrapper's own CTest file under `bin/MIOpenWrapper/` for TheRock's
  `miopen-wrapper` job, populated from `wrapper_test_categories.yaml` (four tier parity
  suites `miopen_wrapper_gtest_forwarding_parity_{quick,standard,comprehensive,full}_suite`)
  plus the five fast wrapper checks (`wrapper_unit_tests`, `wrapper_abi_check`,
  `wrapper_bare_link_check`, `forwarding_failure_modes`, `wrapper_reentry_macro`), all
  carrying the `wrapper` label. Because `wrapper_test_categories.yaml` owns its own
  `exclude_gpu` map (empty unless a shim test needs a per-GPU exclusion), none of the
  checks need duplicated `_ex_gpu_*` entries from `test_categories.yaml`; if a partial-tier
  exclusion is later added to `wrapper_test_categories.yaml`, CMake emits fallback per-arch
  parity suites for the unaffected tiers so every tier keeps parity coverage. In a combined
  build tree, run wrapper tests separately from `test_categories.yaml`'s `ex_gpu_*`
  selectors with `ctest --output-on-failure --no-tests=error -L '^standard$' -L '^wrapper$' -LE ex_gpu`.
  A temporary legacy bridge in `bin/MIOpen/CTestTestfile.cmake` keeps pointing at
  `../miopen_wrapper_gtest` during the cross-repo rollout until TheRock's `miopen-wrapper`
  job is live.
- **Shard-aware parity harness with lazy probing.** `run_forwarding_parity.py` honours
  `GTEST_TOTAL_SHARDS`/`GTEST_SHARD_INDEX` (defaulting to 1 shard) without running an upfront
  `--gtest_list_tests` pass. Only when a sharded `disabled` replay produces 0 tests does it
  probe `--gtest_list_tests` unsharded to distinguish an excess shard (`SKIP_RETURN_CODE 77`)
  from a broken filter (failure). When every test assigned to a shard skips identically in
  both modes, `compare_forwarding_runs.py --allow-all-skipped` exits `77` instead of failing.
  If `MIOPEN_CUSTOM_CACHE_DIR` is already set in the environment, the harness preserves that
  warmed kernel cache while isolating `MIOPEN_USER_DB_PATH` per mode.
- **In a discrete build, only the `test_hipdnn_shim_*` binaries get entries.** Any other
  binary would replay a filter that matches nothing, and the comparison rejects two empty runs.
- **No build-tree parity entry without a GPU.** The shim tests are all `GPU_` tests. A CPU test
  for the harness's own helpers goes in a file outside `hipdnn_shim_*.cpp` with no `HipdnnShim`
  in its name, as `hipdnn_output_hash.cpp` does, and runs in `wrapper_unit_tests`.

With the flag on, the packaged tests' scripts, data files, `forwarding_failure_probe` and the
fake hipDNN backend install under `bin/miopen_wrapper_tests/`, and the test list refers to
them as `../miopen_wrapper_tests/…`. `miopen_gtest` and `miopen_wrapper_gtest` both install in
`bin/`. The files under `bin/miopen_wrapper_tests/` share one folder so that packagers can keep
the fake backend, which has the real backend's file name, out of runtime packages with a single
pattern. TheRock's `ml-libs/artifact-miopen.toml` names these paths; change both together.

The packaged scripts find the two libraries from their own location
(`script/miopen_wrapper_libs.py`). On Linux they look in the prefix's `lib*/` for one
versioned `libMIOpen.so.*` and one `libMIOpen_private.so.*`. On Windows they look in `bin/`
for `MIOpen.dll` and `MIOpen_private.dll`, since Windows installs DLLs beside the programs
that load them. The parity harness puts that directory first on `LD_LIBRARY_PATH` on Linux
and on `PATH` on Windows.

`wrapper_abi_check` (`script/check_wrapper_abi.py`) checks the wrapper's exported ABI from the
two built libraries and any CK plugins beside them. It also checks the wrapper's list of
required shared libraries (`DT_NEEDED`): `libMIOpen_private` must be on it and `libhipdnn_backend` must not, so the
hipDNN backend is opened on first use rather than required at load time. It also fails if a
`libMIOpenCKGroupedConv_*.so` beside the libraries references a MIOpen entry point by its plain
name instead of its `_impl` name. This part is skipped when no plugin sits beside the libraries
(a build without CK, or an installed layout with none) and always on Windows. The build-tree
entry passes `--require-plugins` when plugin targets exist, so there a missing plugin fails
instead of skipping; the usual cause is building only `MIOpen` and `MIOpen_private`. The full
list is also committed as `test/public_abi/wrapper_needed.baseline` (Linux only), but the ctest entry
does not compare against it, because it names ROCm soversions and the x86-64 loader and would
fail on every ROCm update. To compare it by hand, pass `--needed-baseline
test/public_abi/wrapper_needed.baseline` to `script/check_wrapper_abi.py`. On Windows it reads
the DLLs instead: their export tables, their import tables (`MIOpen_private.dll` must be
imported and `hipdnn_backend.dll` must not), and their version resources, which must record
the same file version because a DLL name carries none. It loads neither library, so it needs
no GPU and is registered whenever the flag is on. The packaged copy leaves out
`--public-header`, which compares two source files that the build-tree entry already checks.

`wrapper_bare_link_check` (`script/check_bare_link.py`) links a program that takes the address
of every symbol in `public_symbols.baseline` against `-L<lib dir> -lMIOpen` alone, the way a
pkg-config user or a configure-time `check_library_exists(MIOpen <symbol> ...)` probe does,
and fails if any is unresolved. `wrapper_abi_check` says the wrapper exports a symbol; this
says a consumer that does not name `libMIOpen_private` can use it. It never runs the program.
The build-tree entry names the CMake C++ compiler. The packaged entry names none, so the
script looks for `$CXX`, `c++`, `clang++` or `g++`, and skips (exit 77, which ctest reports as
skipped) if there is none. It skips on Windows too, where an import library already fails the
link for a symbol the DLL does not export. `test_check_bare_link` builds two small libraries
shaped like a wrapper build and covers the check itself.

`test_forwarding_parity_scripts` tests the harness scripts themselves. It needs no GPU or
build output, so it carries only the tier labels. The component CI runs it in its
configure-only wrapper-on tree. It uses `unittest` rather than `pytest`, because nothing
installs `pytest` on a machine that builds MIOpen.

Two cache variables tune the non-tiered parity entries (`miopen_wrapper_gtest_forwarding_parity`
for `miopen-check` in a combined build tree, discrete `test_hipdnn_shim_*_forwarding_parity`
entries, and the temporary legacy bridge in `bin/MIOpen/CTestTestfile.cmake`):

- `MIOPEN_FORWARDING_PARITY_FILTER` (default `*HipdnnShim*`): the gtest filter replayed.
- `MIOPEN_FORWARDING_PARITY_TIMEOUT` (default `3600`): seconds per entry, covering both
  replays and the comparison.

The four tiered `miopen_wrapper_gtest_forwarding_parity_<tier>_suite` entries take their
filters and timeouts from `wrapper_test_categories.yaml` instead. In a combined build tree,
`miopen_wrapper_gtest_forwarding_parity` carries no tier or `forwarding_parity` label so
`miopen-check` (`ctest --exclude-regex ".*_suite"`) runs forwarding parity while
`ctest -L <tier>` and `ctest -L forwarding_parity` still select only the matching suite.

### Saying more than pass or fail

A test that reaches an ending the gtest verdict does not distinguish should record it with
`RecordProperty("parity_<something>", ...)`. gtest writes the property into the `<testcase>`
element, and `compare_forwarding_runs.py` folds every `parity_*` property into the outcome it
compares. The fused convolution test uses this: it passes whether the library
computed a result or declined the problem, and without the property the two replays look like
they agreed when one of them did no work.

Record a property from within the test's own execution, keyed so that two cases in one test
cannot overwrite each other — gtest replaces a property recorded twice under the same key.

`parity_output_hash` (`hipdnn_shim_test::RecordOutputHash`) records a hash of the bytes a test
read back, so it requires the two replays to agree bit for bit, not just within the test's
tolerance. A test that records it must get the same inputs in both replays whatever ran before
it: the batchnorm hash wrappers in `hipdnn_shim_batchnorm.cpp` call `prng::reset_seed()` in
`SetUp` for that reason.

### Known divergences

`known_forwarding_divergences.txt` lists divergences that are accepted for now. Each line names
a test, the devices the gap is open on (`all`, or a comma-separated list of gfx names such as
`gfx90a,gfx942`), the outcome expected from each replay, and why the gap exists. A matching
divergence is printed and tolerated; anything else still fails.

The device a run used comes from the test binary itself: a shim test binary records MIOpen's
device name as the `forwarding_parity_device` property of its report. The comparison stops if the
two reports name different devices. It also stops if neither report names a device and the list
has entries. In that case no line can match the run.

Three rules make the list safe to have:

- A line applies only to runs on a device it lists. On any other device it tolerates nothing, so
  a gap that shows up on a new device fails until someone checks it there.
- A line that applies to the run but whose test no longer produces exactly those outcomes fails
  the comparison, which asks for it to be updated or deleted. The list therefore describes gaps
  that are open today rather than accumulating history. A line whose test is not in the run at
  all is ignored, because several test binaries share the list.
- A run that tolerates a line says so in its output and does not print the ordinary success
  line, so a known divergence never reads as a clean pass.

A divergence that depends on the build as well as the device, such as one that exists only when
the Composable Kernel (CK) plugin is loaded, is listed with the token `optional` in the devices
field (`all,optional`, or `gfx942,optional`). Such a line is tolerated when it diverges. When the
two replays agree it is not an error, because the gap is not open on that build. The output
names each optional line that did not occur, with the outcome both replays reported, and the
final line ends with the count, so a log never hides which of the two happened. Use it only when
the reason is a build option; a gap that depends on the device alone is listed by device.

One test can have several lines, each checked on its own devices. List the devices where the gap
does not depend on the build without `optional`, so it fails if it closes, and add an
`all,optional` line for the rest. `GPU_HipdnnShimConvBiasActiv2d_FP16` is listed that way: a
Winograd solver serves it on gfx942, gfx950 and gfx1200 with no CK plugin, but on gfx1151 and
gfx110x only a CK solver does. `test_compare_forwarding_runs` also checks that every line names
a test that exists.

To add one, run the harness, copy the failing line's test name, the device it ran on, and both
outcomes into the file, and write down the reason. The list's own rules are covered by
`test_forwarding_parity_scripts`, or by hand with
`python3 -m unittest test_compare_forwarding_runs` from `script/`; neither needs a build or GPU.

## Wrapper sources are generated

`include/miopen/miopen.h` is the only place a public entry point is written by hand. Four files
copy its list of entry points, and `script/generate_wrapper_sources.py` writes them:
`src/private/miopen_private_rename.h`, `src/private/miopen_impl.h`,
`src/private/wrapper_passthrough.cpp`, and the provider's `MiopenApiPrivateRename.hpp`. They are
committed, so a change to the public API shows up in the PR diff. Do not edit them by hand.

After you change `miopen.h`, run this from the repository root and commit the files it changes:

```shell
python3 projects/miopen/script/generate_wrapper_sources.py
```

If the pinned `clang-format` release is not installed, run
`pre-commit run --hook-stage manual miopen-wrapper-sources-regenerate --all-files` instead. It
installs that release for you.

- `generate_wrapper_sources.py --check` (a pre-commit hook, and a step in MIOpen's component CI)
  fails when a generated file was edited by hand or is out of date.
- `check_public_abi.py check-headers` covers the parts that are still written by hand: the stubs in
  `wrapper.cpp`, the wrapper's own functions in `include_wrapper/miopen/hipdnn_forwarding.h`, and
  the provider's declarations of the three `miopenConvolution*GetWorkSpaceSizeRange` functions.
- The generator exits with an error naming the line instead of skipping a declaration it cannot
  read exactly, such as an entry point inside an `#if`, or an unnamed or array parameter.
- `wrapper.cpp` holds the stubs that do more than pass a call through. The generator skips every
  entry point defined there, and refuses one whose signature differs from `miopen.h`.

## Forwarding failure modes

`forwarding_failure_modes` checks what a flag-ON build does when forwarding is turned on but
hipDNN cannot be used: the status each call returns, the lines printed to stderr, and what
`miopenGetLastForwardedError` and `miopenGetErrorString` report. It also checks the routing trace
and that `MIOPEN_DISABLE_HIPDNN_FOR` keeps calls off a broken hipDNN. The switches involved are
read once per process, so each case runs a fresh process:

- `forwarding_failure_probe` links only the public `libMIOpen.so`, as an application would. It
  runs the steps named on its command line, such as `conv_forward` or `last_forwarded`, and prints
  one result line per step.
- A fake hipDNN backend stands in for a broken installation. It has the real backend's file name
  but no version, so hipDNN loads it and then refuses it. Every case points
  `HIPDNN_BACKEND_LIBRARY_PATH` at it, so no case can reach a real backend. It prints a marker
  line to stderr when it is loaded, which shows whether a case loaded it at all.
- A second backend, `reentrant_hipdnn_backend`, is one hipDNN accepts. Like a plugin built on
  MIOpen, it creates an MIOpen handle with each hipDNN handle and destroys it in `hipdnnDestroy`.
  One case uses it to check that `miopenDestroy` returns when destroying its hipDNN handle calls
  `miopenDestroy` again.
- `script/test_forwarding_failure_modes.py` is the `unittest` module that runs the probe under
  each environment and checks its output.

Run it from the build directory with `ctest -R '^forwarding_failure_modes$'`. It needs no GPU,
except for the cases that use `reentrant_hipdnn_backend`, which are skipped without one.

A missing backend cannot be tested directly. When `HIPDNN_BACKEND_LIBRARY_PATH` names a directory
without the backend, hipDNN moves on to its next search location and may find the real backend
there. The fake is the closest stand-in: hipDNN refuses it, which takes MIOpen down the same path
as a missing backend.

The fake is built as a CMake `MODULE` library, not `SHARED`. On Windows a `SHARED` library's DLL
is written next to `MIOpen.dll`, where hipDNN looks for its backend, so every other test would
load the fake. A `MODULE` library goes to its own directory on every platform.

## Re-entry from a hipDNN plugin

A hipDNN MIOpen plugin built against the public `libMIOpen.so` calls the wrapper from inside
hipDNN. The wrapper fails that call with `miopenStatusInternalError` instead of forwarding it
again (`ScopedHipdnnCall` and `RejectReentrantCall` in `src/private/hipdnn_graph.cpp`, checked in
`MIOPEN_WRAPPER_FORWARD`); the full account is in RFC 0001 section 4.7. These tests cover it:

- `Quick/CPU_WrapperRoutingReentry_NONE.*` in `wrapper_routing.cpp` test the per-thread guard,
  the failure it records, the trace line, and the build and run steps (`AcquireGraphWith`,
  `RunGraphWith`) against a stand-in for hipDNN. A re-entry fails the call even when hipDNN
  succeeded, outranks hipDNN's own failure, and is never cached. Like every `CPU_` test in
  `miopen_wrapper_gtest`, they need a visible device.
- `Quick/CPU_HipdnnEraseOutsideLock_NONE.*` test the two helpers that create and release a
  handle's hipDNN state without holding the map lock. The plugin's handle destructor takes that
  lock again (when the plugin is built against the public library), which would deadlock
  `miopenDestroy`.
- `Quick/CPU_WrapperRoutingReentryMacro_NONE.*` run the dispatch macro itself, through a stub
  named like an entry point. The route is read from `MIOPEN_HIPDNN_FORWARDING` once per process,
  so the tests skip unless it enables forwarding. The `wrapper_reentry_macro` ctest entry sets it
  (and pins `GTEST_TOTAL_SHARDS=1;GTEST_SHARD_INDEX=0`) and fails when a test skips: gtest exits
  0 for a skip, and a stray `MIOPEN_DISABLE_HIPDNN_FOR` would otherwise leave an entry that
  checks nothing. It needs a visible device (without one, `miopen_wrapper_gtest` aborts at
  start-up) but no compute, and no hipDNN install: with hipDNN missing the route is still
  hipDNN, so the tests do not skip. It is registered for the build tree and, in a combined build,
  `bin/MIOpenWrapper/CTestTestfile.cmake` (with per-architecture entries only when
  `wrapper_test_categories.yaml` declares `exclude_gpu` entries, plus in the temporary
  `bin/MIOpen/` bridge), all validated by `check_wrapper_registration.py`.
  The flag-on workflow does not run it because its runner has no device.
- `miopen-provider-plugin-reentry-guard` (registered by `dnn-providers/miopen-provider` in a
  superbuild that has both) runs `script/check_plugin_reentry.py`, which runs
  `Full/GPU_HipdnnReentry_FP32.RejectedCallThenDestroyReturns/0` (`hipdnn_reentry.cpp`): one
  forwarded convolution on a fresh handle, then `miopenDestroy`. The script makes a stand-in
  plugin (the provider's own sources built against the public library) the only engine through
  `HIPDNN_PLUGIN_DIR` and sets `MIOPEN_TEST_EXPECT_REENTRY_REJECTION=1`. The test then passes only
  if the convolution failed with `miopenStatusInternalError`, `miopenGetLastForwardedError` agrees,
  the error string has the `[hipDNN-forwarded]` prefix and `miopenDestroy` returned within 30 s.
  The script also requires MIOpen's message in the output. Without the guard the process recurses
  until `hipblasLtCreate` fails and exits without a message.

  The entry needs a built test binary, a GPU the test supports and a usable hipDNN. It is
  **skipped** (exit 77, `SKIP_RETURN_CODE`) when the machine lacks any of them: a run that did not
  pass is repeated with hipDNN's default plugins, and if that control run fails too, the machine
  cannot run the test. Only a machine that passes the control and still fails with the stand-in has
  a real failure. A binary without the test is a failure, not a skip. The script drops the caller's
  shard, filter, deny-list, plugin-directory and log-level settings, which would hide a failure or
  the message.

`script/check_public_abi.py check-plugin` checks a plugin binary without running it. The provider
registers it for the plugin it builds (must pass) and for the stand-in (must fail), and the flag-on
workflow's provider job runs both. It is never given a plugin built elsewhere.

No pull-request lane builds the wrapper, so none of these run automatically. The flag-on workflow
(`miopen-wrapper-flag-on.yml`, manual dispatch) builds the wrapper and runs the two plugin ABI
entries in its provider job. The routing and macro entries run where MIOpen's ctest suite runs on
a machine with a device and the wrapper flag on. The re-entry entry is registered only by the
provider's CMake, in a build tree of a superbuild that has both, so it is not in the installed test
list.

In a combined build, `wrapper_unit_tests` runs `Quick/CPU_WrapperRoutingReentry_NONE.*` and
`Quick/CPU_HipdnnEraseOutsideLock_NONE.*` across all four tiers; in a discrete build,
`test_wrapper_routing` and `test_hipdnn_erase_outside_lock` are registered directly via
`gtest_discover_tests` (or run `bin/test_wrapper_routing` and
`bin/test_hipdnn_erase_outside_lock`).
