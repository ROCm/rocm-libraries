# gtest conventions

Full test-naming rules live on the wiki: https://github.com/ROCm/MIOpen/wiki/GTest-development#naming
(`Smoke`/`Standard`/`Full`/`Perf`/`Unit` prefixes, `CPU`/`GPU` hardware token, datatype
suffix). `check_names.py` enforces that schema against `miopen_gtest --gtest_list_tests`.

## rocjitsu quick category

`test_categories.yaml` owns the `rocjitsu-quick` selection. It shares the FFM
positive-pattern baseline, adds ordinary Smoke/CPU coverage, and declares both
static exclusions and `representative_cases`. The installed MIOpen selector applies
the inventory-derived reorder/reference reductions; generated parameter names are
not pinned in YAML. Ordinary hardware quick and FFM categories remain unchanged.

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

The single TheRock component `miopen-rocjitsu` invokes the installed MIOpen runner
from the current PR build. MIOpen owns the category, target/profile map, runtime
discovery, execution and validation. Existing MIOpen and CK downstream selection
schedule this CPU-only component through `base_project=miopen`; no per-architecture
component names, labels or generic CI registry imports are required.

TheRock's normal emulation **build** stage supplies rocjitsu. Artifact installation
uses `--rocjitsu`, providing `bin/rocjitsu`, `lib/librocjitsu.so`, its memory helper
and `share/rocjitsu/configs`. No source checkout, dependency installation or compiler
invocation occurs in the numerical test job. MIOpen/CK and all runtime artifacts
come from the build under test.
The component is omitted when `compiler-runtime`, `math-libs`, `ml-libs` or
`emulation` is excluded from the build. Reused stages still provide artifacts.

Only gfx1250 is enabled for PR execution. The component uses the validated medium
CPU pool, not a GPU runner, and excludes unqualified sanitizer variants.
Use the existing `test:miopen` selection; there are no new rocjitsu-specific labels.
Parent tiers do not widen `rocjitsu-quick`. Existing dbsync behavior is unchanged.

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

Without CI environment inputs, pass `--arch gfx1250`. Paired `--rocjitsu-bin PATH`
and `--rocjitsu-config PATH` remain available for experiments with another real
prebuilt runtime/profile. There is no source-build or obsolete prepared-tree fallback.
Missing installed category, exported policy, matching CK plugin, runtime or profile
fails rather than selecting an older artifact's ordinary quick category.
Inherited architecture/strict overrides are removed; memory-wait diagnostics remain
enabled and distinct from numerical-test success.

### Execution and reports

CPU checks run first in up to eight isolated GTest shards, each with up to four
simulator dispatch workers and a disjoint CPU mask. GPU execution defaults to up
to sixteen dispatch workers. Defaults are 600 seconds per CPU shard and 2400 seconds
for the GPU phase; the workflow Test step allows 55 minutes. Writable DBs/caches
are isolated outside the artifact prefix. `addkernels` ships beside `miopen_gtest`
for CPU inliner checks.

Reports live under `rocjitsu-work/ARCH/reports/`: `selection.json`,
`gtest-filter.txt`, per-phase logs/XML, and `miopen_gtest_rocjitsu-quick.xml`.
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

## hipDNN shim surface

A test belongs to the hipDNN backend-swap surface if its full gtest name contains the
token `HipdnnShim`. Parameterized tests get it from the instantiation prefix, e.g.
`INSTANTIATE_TEST_SUITE_P(HipdnnShim, GPU_ConvFwdApi_FP32, ...)`. Non-parameterized tests
carry it directly in the suite name instead, e.g. `TEST_F(GPU_HipdnnShimConvFwdApi_FP32, ...)`,
since `check_names.py`'s prefix check only applies to the `Smoke`/`Standard`/`Full`/`Perf`/
`Unit` token used by parameterized instantiations.

The token is deliberately specific: it is a filter, so a generic word like `Forwarding`
would sooner or later pull in an unrelated test and silently double its runtime.

Select the surface with `--gtest_filter='*HipdnnShim*'`. That filter is what the
`forwarding_parity` ctest entries replay under `MIOPEN_HIPDNN_FORWARDING=disabled` and
`=enabled`; a test outside the surface is never replayed, and a test inside it that is not
reachable through public entry points makes the comparison meaningless.

Two consequences of that being the only entry path, both easy to "fix" in the wrong
direction:

- **Shim-surface tests stay out of `test_categories.yaml` on purpose.** The categorized
  smoke/standard/full entries turn those patterns into a `--gtest_filter`, so a matching
  pattern would register a third run of tests the parity entries already run twice. Absence
  from that file is the design, not a gap.
- **Excluding a shim-surface test means narrowing the parity filter,** not calling
  `add_gtest_negative_filter`. That function feeds the shard filter, which the parity entries
  do not use, so disabling a shim test through it looks like it worked and changes nothing.

To qualify, a shim-surface test must:
1. Reach compute only through a public `miopen.h` entry point — never through
   `miopen::solver::` or `ProblemDescription` directly.
2. Validate against an independent CPU or analytically-known reference, not a
   self-comparison.
3. Use a tolerance appropriate for cross-implementation comparison, not
   bit-reproducibility.

See `hipdnn_shim_conv.cpp` for worked examples.

## Forwarding parity harness

With `MIOPEN_ENABLE_HIPDNN_WRAPPER=ON`, each `*_forwarding_parity` ctest entry runs
`script/run_forwarding_parity.py`. It replays the shim surface twice, once with
`MIOPEN_HIPDNN_FORWARDING=disabled` and once with `=enabled`, and requires the two runs to
agree test for test. The runs can differ only for entry points listed in
`kForwardingEntries` in `src/private/routing.cpp`, so a shim test that reaches an entry point
outside that list runs the same code twice and checks nothing.

Why it is set up this way:

- **Only the shim surface is replayed.** The rest of the suite reaches compute through
  internal headers that bypass the wrapper, so replaying it would cost two full runs to prove
  nothing, and any flaky test in it would look like a real divergence.
- **One ctest entry, not three tied together by a fixture.** A sharded ctest run hands out
  whole entries, so the members of a fixture can land in different shards and fail there as
  unsatisfied. The script runs the two replays and the comparison itself, and stops before the
  comparison if a replay fails.
- **The gtest shard variables are pinned to one shard.** A sharded CI run exports
  `GTEST_TOTAL_SHARDS`/`GTEST_SHARD_INDEX`, and a replay that honoured them would compare only
  one shard's slice of the shim surface, with no other entry covering the rest.
- **One bare entry plus one per `ex_gpu_*` label.** CI selects tests by a tier label combined
  with an architecture filter, either `-L ^ex_gpu_<arch>$` on an architecture that
  `test_categories.yaml` declares or `-LE ex_gpu` elsewhere. No single entry survives both, so
  exactly one of these is selected under each. `ForwardingParityGpuLabels.cmake` takes the
  labels from the shared parser's output, so an architecture gets a parity entry exactly when
  the parser registers an enabled test for it, and stops the configure if the parser fails.
  `forwarding_parity` goes on the bare entry only, so `ctest -L forwarding_parity` replays the
  surface once.
- **Tier labels are `quick`, `standard`, `comprehensive` and `full`,** so the harness runs in
  every tier lane. Not `ffm-quick`/`ffm-full`: those run a fixed list of patterns on a tight
  time budget.
- **`wrapper_abi_check` and `forwarding_failure_modes` get the same split.** They need no GPU,
  but on an architecture that `test_categories.yaml` declares, the runner selects
  `-L ^<tier>$ -L ^ex_gpu_<arch>$`, which an entry with only tier labels does not match. Each
  therefore also has one entry per `ex_gpu_*` label, such as
  `wrapper_abi_check_ex_gpu_gfx110X`, so TheRock's GPU jobs run them. `miopen_add_wrapper_check`
  registers the build-tree entries and `miopen_append_installed_wrapper_check` the packaged ones.
  Select the bare entry by name with `ctest -R '^wrapper_abi_check$'`.
  The per-architecture entries use the same label list as the parity entries, so an architecture
  gets them only while it has an enabled suite.
  `check_wrapper_registration.py` fails CI when an entry is missing, mislabelled, unexpected or
  added twice, in the build tree and the packaged list. It compares against the labels of the
  architectures with an enabled suite, so a label whose suites are all `DISABLED` is not
  checked. It needs the bare parity entry, so it runs only on a `MIOPEN_TEST_DISCRETE=OFF`
  configure (a build tree also needs a GPU or a `MIOPEN_TEST_GFX*` option).
  `test_check_wrapper_registration` covers the check itself.
- **In a discrete build, only the `test_hipdnn_shim_conv*` binaries get entries.** Any other binary would
  replay a filter that matches nothing, and the comparison rejects two empty runs.
- **No build-tree entry without a GPU.** The shim tests are all `GPU_` tests.

The packaged test list (`bin/MIOpen/CTestTestfile.cmake`) is generated from
`test_categories.yaml` and does not see `add_test()` calls, so the harness entries and
`wrapper_abi_check` are written into it separately. Without that, `ctest -L forwarding_parity`
on a packaged build would select nothing and pass. The packaged entries are not tied to
`MIOPEN_NO_GPU`, which describes the build machine; packages are often built without a GPU and
tested elsewhere. Only the single-binary build (`MIOPEN_TEST_DISCRETE=OFF`) ships them.

With the flag on, the packaged tests' scripts, data files, `forwarding_failure_probe` and the
fake hipDNN backend install under `bin/miopen_wrapper_tests/`, and the test list refers to
them as `../miopen_wrapper_tests/…`. `miopen_gtest` stays in `bin/`. The files share one
folder so that packagers can keep the fake backend, which has the real backend's file name,
out of runtime packages with a single pattern. TheRock's `ml-libs/artifact-miopen.toml` names
the folder; change both together.

The packaged scripts find the two libraries from their own location
(`script/miopen_wrapper_libs.py`). On Linux they look in the prefix's `lib*/` for one
versioned `libMIOpen.so.*` and one `libMIOpen_private.so.*`. On Windows they look in `bin/`
for `MIOpen.dll` and `MIOpen_private.dll`, since Windows installs DLLs beside the programs
that load them. The parity harness puts that directory first on `LD_LIBRARY_PATH` on Linux
and on `PATH` on Windows.

`wrapper_abi_check` (`script/check_wrapper_abi.py`) checks the wrapper's exported ABI from the
two built libraries. It also checks the wrapper's list of required shared libraries
(`DT_NEEDED`): `libMIOpen_private` must be on it and `libhipdnn_backend` must not, so the
hipDNN backend is opened on first use rather than required at load time. The full list is
also committed as `test/public_abi/wrapper_needed.baseline` (Linux only), but the ctest entry
does not compare against it, because it names ROCm soversions and the x86-64 loader and would
fail on every ROCm update. To compare it by hand, pass `--needed-baseline
test/public_abi/wrapper_needed.baseline` to `script/check_wrapper_abi.py`. On Windows it reads
the DLLs instead: their export tables, their import tables (`MIOpen_private.dll` must be
imported and `hipdnn_backend.dll` must not), and their version resources, which must record
the same file version because a DLL name carries none. It loads neither library, so it needs
no GPU and is registered whenever the flag is on. The packaged copy leaves out
`--public-header`, which compares two source files that the build-tree entry already checks.

`test_forwarding_parity_scripts` tests the harness scripts themselves. It needs no GPU or
build output, so it carries only the tier labels. The component CI runs it in its
configure-only wrapper-on tree. It uses `unittest` rather than `pytest`, because nothing
installs `pytest` on a machine that builds MIOpen.

Two cache variables tune the harness:

- `MIOPEN_FORWARDING_PARITY_FILTER` (default `*HipdnnShim*`): the gtest filter replayed.
- `MIOPEN_FORWARDING_PARITY_TIMEOUT` (default `3600`): seconds per entry, covering both
  replays and the comparison.

### Saying more than pass or fail

A test that reaches an ending the gtest verdict does not distinguish should record it with
`RecordProperty("parity_<something>", ...)`. gtest writes the property into the `<testcase>`
element, and `compare_forwarding_runs.py` folds every `parity_*` property into the outcome it
compares. The fused convolution test uses this: it passes whether the library
computed a result or declined the problem, and without the property the two replays look like
they agreed when one of them did no work.

Record a property from within the test's own execution, keyed so that two cases in one test
cannot overwrite each other — gtest replaces a property recorded twice under the same key.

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
- `script/test_forwarding_failure_modes.py` is the `unittest` module that runs the probe under
  each environment and checks its output.

Run it from the build directory with `ctest -R '^forwarding_failure_modes$'`. It needs no GPU.

A missing backend cannot be tested directly. When `HIPDNN_BACKEND_LIBRARY_PATH` names a directory
without the backend, hipDNN moves on to its next search location and may find the real backend
there. The fake is the closest stand-in: hipDNN refuses it, which takes MIOpen down the same path
as a missing backend.

The fake is built as a CMake `MODULE` library, not `SHARED`. On Windows a `SHARED` library's DLL
is written next to `MIOpen.dll`, where hipDNN looks for its backend, so every other test would
load the fake. A `MODULE` library goes to its own directory on every platform.
