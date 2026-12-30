# TensileLite Testing Strategy

- **Owner:** T.J. Alumbaugh (@talumbau)
- **Technical Lead:** Tony Davis (@tony-davis)

> TensileLite is the Python code generator that emits hipBLASLt's GEMM kernels and the
> solution-selection library the C++ runtime loads at dispatch time. It lives inside hipBLASLt's
> directory tree, but it is consumed by more than one component today (hipSPARSELt links it
> directly, per that project's own CI configuration), and the intent is for more consumers to follow.
> That is why its testing strategy is documented separately from hipBLASLt's C++ client and library.
>
> This document covers TensileLite's Python unit and characterization suites, the `rocisa` extension
> that backs its instruction generation, the build-time validation of the logic data it produces, and
> the CI lanes specific to all of that. For hipBLASLt's own GTest client suite, sanitizer lane, static
> analysis, and the overall two-CI-system gating picture (of which TensileLite is one large part), see
> [../TESTING.md](../TESTING.md).

## Contents

- Incident write-ups, headed *How this one was learned*:
  - [Why the net came before the tests](#how-this-one-was-learned-why-the-net-came-before-the-tests)
  - [One number and three months](#how-this-one-was-learned-one-number-and-three-months)
  - [A naming drift silently dropped a working kernel](#how-this-one-was-learned-a-naming-drift-silently-dropped-a-working-kernel)
- [Unit Testing Strategy](#unit-testing-strategy)
  - [Logic-corpus consistency regression tests](#logic-corpus-consistency-regression-tests)
- [rocisa](#rocisa)
- [Build-Time Validation of Library Logic](#build-time-validation-of-library-logic)
- [Pre-submit / CI Gates](#pre-submit--ci-gates)
  - [How Multi-Arch CI decides whether TensileLite runs at all](#how-multi-arch-ci-decides-whether-tensilelite-runs-at-all)
  - [Where these tests actually run](#where-these-tests-actually-run)
- [Coverage](#coverage)
- [Improvement Roadmap](#improvement-roadmap), shared with hipBLASLt
- [Known Risks and Gaps](#known-risks-and-gaps)

## Unit Testing Strategy

**Purpose.** Validate logic that can be exercised without dispatching a kernel to a physical device:
kernel and solution selection, code generation, and the library logic data that drives them. This is
where most of hipBLASLt's hardware-independent testing lives overall — see
[../TESTING.md#unit-testing-strategy](../TESTING.md#unit-testing-strategy) for how this compares to
the C++ client's much thinner unit-test story.

The code generator is pure Python producing text, so essentially all of it is testable with no GPU.
How much of that testing is *unit* testing, as opposed to characterization scaffolding, is a separate
question that this section returns to below. It matters more than the headline coverage number does.

| Item | Detail |
| --- | --- |
| Framework | pytest, orchestrated by `tox` |
| Location | [`tensilelite/Tests/unit/`](tensilelite/Tests/unit/) |
| Golden snapshots | [syrupy](https://github.com/syrupy-project/syrupy), `.ambr` files in per-module `__snapshots__/` directories |
| How to run | `cd tensilelite && tox -e unit` (skips the client build), or `tox -e rocisa` for the extension only |
| Coverage | `tox -e coverage-unit` measures; `tox -e coverage-gate` enforces the floors against what it wrote |

**Arch gating.** Unit tests: `@pytest.mark.gpu` (any GPU) or `@pytest.mark.gpu("gfx950")`; the
[conftest](tensilelite/Tests/unit/conftest.py) skips what HIP's device can't run. `gfx1250` covers
`gfx1250-strict`, not the reverse. `TENSILE_GPU_TARGET` overrides the device, written as `gfx942` or
`gfx942:sramecc+:xnack-`; a value that is not an arch fails every `gpu` test. This covers
`Tests/unit` only: elsewhere (e.g. `rocisa/test`) `gpu` just selects, and its arch arguments do
nothing. Before collection, [`Tests/conftest.py`](tensilelite/Tests/conftest.py)'s
`pytest_sessionstart` pins each pytest-xdist worker to one GPU, round-robin over the GPUs allowed
(workers share one when there are more workers than GPUs), or gives it its own emulator memfile.
A `HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES` that is set but lists no GPU, such as `""`,
hides every GPU, so no worker gets one. The device is read in a short-lived child process, so a
hung or crashing driver fails the probe, not the run. When HIP reports no device
(`hipErrorNoDevice`), the `gpu` tests skip; any other error while reading the device fails each of
them with the error. One `gpu` mark per test, counting its param, function, class and module, with
positional arch strings only, like `gfx950` or `gfx1250-strict` (no `:sramecc+` features); anything
else fails that test with its node id.

`--require-gpu` fails the run up front when hip-python or a GPU is missing, instead of skipping
every `gpu` test. With `TENSILE_GPU_TARGET` set it does not ask HIP, so it passes without a GPU. TheRock's `standard`, `comprehensive` and `full` tiers set it, and any run under
`Tests` accepts it. It is also the only check that catches a GPU that cannot be opened (a broken
`/dev/kfd`, for example), because HIP reports that as `hipErrorNoDevice` too. It checks that a GPU
is there, not that any `gpu` test ran: a tier whose GPU matches none of the selected tests' arches
still ends green.

[`test_gpu_marker_guard.py`](tensilelite/Tests/unit/test_gpu_marker_guard.py) runs on the CPU lanes
too and checks the unit tree statically. No test may decide from which GPU or HIP is present
whether it runs: a `skipif`, an `xfail(run=False)`, an `if` that skips or returns early, or a `try`
that imports `hip` and skips in its `except` is an error when it reads `hip`, `gpu_is`,
`detect_gpu_target`, `GFX_TARGET`, `/dev/kfd` or a similar value, and so is `importorskip("hip")`.
Names are followed through the file's functions and the assignments a test can see: module and
class level, inside `try`, and the test's own locals, which its parameters shadow. Each test has at
most one well-formed `gpu` mark. A module that fails to import, or skips itself while importing (a
module-level `importorskip`), fails the guard because its marks would go unchecked; skip inside a
test instead. A test without a `gpu` mark may not call `run_on_gpu` or the HIP runtime, or branch
on those values: on a pull request the CPU lanes run it without a GPU and TheRock's `standard` tier
does not select it, so its GPU branch would run only in Math CI's `preliminary` and the nightly
tiers. A launch inside a helper is not followed, but an unmarked test that launches through one fails
on the CPU lane, where HIP has no device. The guard also does not follow names imported from other
modules, a skip inside a function of a module outside `Tests/unit`, a return or branch inside a
function defined in a test, or `getattr` and `eval`. A test that skips itself
in one of those ways still runs wherever the whole unit tree runs on GPUs: Math CI's `preliminary`
(gfx12, gfx90a, gfx942 and gfx950) and TheRock's nightly tiers. Code that needs the arch, for
example a marked test picking its expected value, calls `gpu_is(...)`. `Tests/common` configs use
`skip-gfxNNNN`.

**Worker pools are not exercised here.** The unit suite pins `CpuThreads` to 1 (a session fixture in
[`Tests/unit/conftest.py`](tensilelite/Tests/unit/conftest.py)), so its `ParallelMap` and `ParallelMap2`
calls run in the test process and nothing is pickled or sent to a worker. The real pool path is
covered by the device-library builds (`TensileCreateLibrary` with the default `CpuThreads` of -1), by
the subprocess-based `Tests/common/test_config.py` runs, and by one small test in
[`characterization/Parallel`](tensilelite/Tests/unit/characterization/Parallel/test_parallel_char.py)
that runs both helpers with `CpuThreads=2`.

A significant part of that suite is a **characterization suite** under
[`tensilelite/Tests/unit/characterization/`](tensilelite/Tests/unit/characterization/), established in
[PR #7989](https://github.com/ROCm/rocm-libraries/pull/7989) and grown considerably since. It now
spans dozens of characterized module directories, each backed by one or more `.ambr` golden files
in its own `__snapshots__/` directory, plus a separate codegen harness that characterizes generated
assembly per architecture. These
are explicitly *not* specification tests: they pin down what the code does today, including latent
bugs, so that the ongoing consolidation refactor shows any unintended behavior change as a reviewable
diff rather than a silent downstream regression. Latent bugs found while characterizing are flagged in
that directory's `DECISIONS.md` rather than silently fixed, so a golden that encodes wrong behavior is
documented as such.

**Characterization coverage is not unit coverage, and the coverage numbers do not distinguish them.**
This is the most important caveat on every percentage in this document. A characterization golden
proves that behavior did not change. It does not prove the behavior is correct, and by design some
goldens pin behavior that is known to be wrong. A unit test asserts what the code *should* do. So a
line reached only by a characterization test is protected against accidental change but unverified,
and it still owes a real test.

### How this one was learned: why the net came before the tests

> [!IMPORTANT]
>
> **The generator that emits every GEMM kernel takes a bug fix every four days on median, and those
> fixes keep landing on the same few concepts; that is what code with no testable seam does to the
> people maintaining it, and the goldens exist to create the seam, as scaffolding with a demolition
> date rather than a destination.**
>
> <details>
> <summary>The full account: the churn, the deadlock, and the plan that makes the net unnecessary</summary>
>
> [`KernelWriterAssembly.py`](tensilelite/KernelWriterAssembly.py) is where a GEMM kernel is turned into
> assembly, which makes it one of the highest-consequence files in the repository. It is 20,259 lines.
> Since the monorepo reorganization in April 2025 it has taken 303 commits from 78 authors, adding
> 13,810 lines and removing 7,277. That window undercounts the file, which is years older than this
> repository. Roughly one commit in four is a fix, 74 of them, and the median gap between one fix and
> the next is four days.
>
> The fixes are not scattered. They cluster on a few ideas that keep coming back. Register lifetime is
> the worst by a distance, with 16 separate fixes to SGPR and VGPR allocation, release, alignment and
> overlap. Four of those land in a single nine-week run: not releasing certain SGPRs in one TDM kernel
> variant, then releasing them correctly in another, then releasing them before a StaggerU boundary,
> then a fourth on instantiation failures in a third variant. After that come tail-loop handling,
> StreamK and StaggerU work distribution, and sparse metadata at seven fixes each, then LDS layout,
> addressing and descriptors, and prefetch scheduling at six each. There are seven reverts. One had to
> be done by hand, deleting 472 lines, because the change had drifted too far to revert mechanically.
> Another was reverted the same day it landed and reapplied five days later.
>
> It is worth being careful about what that history means, because the obvious reading is the wrong
> one. Read the fix list and what you actually see is people repeatedly getting hard things right in a
> file where the language offers them no help: registers allocated by hand with no type to check the
> arithmetic, assembly built up as text, and correctness observable only on hardware.
> `KernelWriterAssembly.py` holds a single class with 287 methods and 290 distinct instance
> attributes. `KernelWriter.py` has one method 3,284 lines long. `mfmaIter` contains a single
> 34-branch `if`/`elif` chain. Landing a correct change in that requires holding more state in your
> head than anyone should be asked to hold, and that 78 people have moved it forward with no more
> breakage than this is the impressive part. The churn is a property of the code's shape. Change the
> shape and the churn goes with it.
>
> That is the case for refactoring, and it runs straight into a deadlock. The campaign's own
> assessment (AIHPBLAS-3865) states it plainly: the codegen path is simultaneously the least tested,
> at about 22.5 percent line and branch coverage under unit, and the most complex, with a file-average
> cyclomatic complexity of 16 to 27 and a worst function at 815 by that assessment's tooling. You
> cannot safely unit-test or refactor code in that shape without first recording what it does. The two
> halves hold each other in place: there is no seam to write a unit test against, and no safe way to
> create the seam without tests.
>
> The characterization suite is how that deadlock breaks. Photograph the behavior first, including the
> bugs, which are flagged in `DECISIONS.md` rather than quietly corrected. Reshape the code behind the
> photograph, so that any unintended change shows up as a reviewable diff. Then replace the
> photographs with real unit tests as each piece finally becomes testable. Every step of that order is
> forced by the situation rather than chosen.
>
> (One thing the history shows in passing: most of those 74 fixes carry no tracker reference, so the
> defect record for this file has largely lived in commit subject lines. That is actively being
> improved by the PR description and traceability hygiene now applied at review time and by the PR
> bot. It is a repository-wide practice rather than a testing question, so this document does not
> pursue it.)
>
> Two things have to stay true for any of this to be worth the trouble. The net has to stay honest,
> which is why blanket regeneration of the goldens is forbidden rather than merely discouraged. And
> something has to show that the net would actually notice a change, which today is mutation testing
> and nothing else. The plan then runs in phases: land the net, lock it with the coverage floor and
> snapshot governance, widen mutation beyond the pilot, make the codegen goldens portable across
> architectures, and finally refactor, each function graduating to real unit tests and losing its pins
> as it goes. Until that last phase lands, every coverage percentage in this document describes how
> much code is protected from change, not how much is known to be right.
>
> </details>

How that migration gets measured, and why no enforced number can see it, is covered under
[Coverage](#coverage).

The discipline that goes with goldens is documented in the suite's
[README.md](tensilelite/Tests/unit/characterization/README.md) and is worth stating here because it is
easy to get wrong: **never run a blanket `pytest --snapshot-update`.** It rewrites every golden at
once and produces a green run that proves nothing. Update the smallest node id you intend to change,
read the resulting diff, and explain the behavior change in your PR description.

**The goldens are enforced, and they do gate a merge.** Which lanes assert them, and the one lane
that skips them, is covered under
[Where these tests actually run](#where-these-tests-actually-run).

The suite also carries two enforced coverage floors: a whole-project floor and a per-file ratchet
with a one percentage point tolerance, so per-file coverage can only move up over time. Both are
enforced in CI (see [Coverage](#coverage)).

A GPU-less seam, the `--cpu-only` switch, lets the client and device-probe paths of the benchmark
flow be exercised without hardware, via an architecture spoof and a client-launch stub. Its
performance output is synthetic and fixed, so it is useful for testing the plumbing and useless for
anything performance-related. The switch is covered by
[`tensilelite/Tests/unit/test_cpu_only_switch.py`](tensilelite/Tests/unit/test_cpu_only_switch.py) and
documented, with that caveat, at
[`_codegen/GPU-MOCK.md`](tensilelite/Tests/unit/characterization/_codegen/GPU-MOCK.md).

**Mutation testing** is how the scaffolding earns its keep. Coverage only says a line was executed;
a surviving mutant says the suite did not notice when that line's behavior changed, which is exactly
the failure mode a golden-based suite is prone to. It is the only signal available today that
distinguishes a characterization test that would catch a regression from one that merely runs the
code, so widening it is what makes the scaffolding trustworthy while the unit tests are still being
written.

Today it is a report-only pilot on a ten-file slice, run through `tox -e mutation-unit` and
configured in `pyproject.toml`. It started at five files in
[PR #7989](https://github.com/ROCm/rocm-libraries/pull/7989), grew by three in
[PR #9337](https://github.com/ROCm/rocm-libraries/pull/9337), and by two more in
[PR #10021](https://github.com/ROCm/rocm-libraries/pull/10021).
It is not a gate and does not run in CI. Accepted equivalent mutants
and every `# pragma: no mutate` are justified in `DECISIONS.md`. A series of PRs that would have
widened the slice, starting at [PR #10133](https://github.com/ROCm/rocm-libraries/pull/10133), was
closed in August 2026. Widening now goes through a manual, agent-assisted workflow instead: a
safety core in [PR #10685](https://github.com/ROCm/rocm-libraries/pull/10685) plus the skill and
guidance documents that followed it.

**Suite size.** The characterization half and the pure-unit half are roughly comparable in size, and
together they run into the thousands of tests; a small minority are GPU-guarded and skip on a
CPU-only runner. All of them run in five separate CI lanes (see
[Where these tests actually run](#where-these-tests-actually-run)).

**Coverage expectation.** The enforced whole-project floor is `fail_under = 82` in
[`pyproject.toml`](pyproject.toml), which is deliberately the only place that number lives. The
comment beside it records the intent: the GPU-less run is stable at about 84%, and the floor sits two
percentage points below that on purpose so that ordinary run-to-run noise cannot trip an exact
cutoff. Per-file floors ratchet separately.

Read that number with the caveat above firmly in mind: it is union coverage across the unit and
characterization suites, so it describes how much code is *protected*, not how much is *verified*.
There is no enforced target on the unit-only share, which is the number that actually tracks the
migration. See [Coverage](#coverage) for the full breakdown.

### Logic-corpus consistency regression tests

A third category sits outside the unit/characterization split: checks that validate the *entire
production logic YAML corpus* for cross-file naming and metadata invariants, rather than exercising a
fixture or pinning current behavior. In spirit this is closer to
[`TensileLogic --check-all`](#build-time-validation-of-library-logic) than to a unit test: both
validate tuning data rather than code, and where each one lives follows from that.

**The rule: a unit test does not read the corpus.** The corpus
(`library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full`, relative to the hipBLASLt root) lives
outside `tensilelite/`, so a unit test that reads it fails on tuning PRs whose diff it cannot see,
runs only when `tensilelite/` changes, and skips in every lane that installs TensileLite rather than
checking it out. A check about code uses a fixture; a cross-file fact about the shipped data goes in
`tensilelite.logic.valid_corpus_consistency`, whose `check_corpus_invariants` runs inside
`TensileLogic --check-all` in every kernel-generating build (see
[Build-Time Validation of Library Logic](#build-time-validation-of-library-logic)).
[`test_no_logic_corpus_paths.py`](tensilelite/Tests/unit/test_no_logic_corpus_paths.py) fails any test
that builds its own path into the corpus from `__file__`. The one exception is
[`logic_corpus.py`](tensilelite/Tests/unit/logic_corpus.py), the shared resolver for the few tests that
still need the corpus. Those tests carry `@needs_logic_corpus`, and every run prints a
`needs_logic_corpus: N ran, M skipped` line so a lane without the corpus says so. Setting
`HIPBLASLT_REQUIRE_LOGIC_CORPUS=1` turns those skips into failures; `HIPBLASLT_LOGIC_ROOT` points them
at a corpus elsewhere. ([#14887](https://github.com/ROCm/rocm-libraries/issues/14887) is the incident
that set the rule: regenerating one Equality file with explicit defaults failed an unrelated unit test
that compared it to a Range file.)

Where each corpus check lives:

| Check | Lives in | Runs |
| --- | --- | --- |
| Sibling logic files declare the same `DeviceNames` | `valid_corpus_consistency.find_sibling_device_names_violations` | `TensileLogic --check-all`: every kernel-generating build, and the logic-corpus lane for every architecture a change touches |
| A Range file matches its same-basename Equality sibling's header and effective `ProblemType` (same placeholder) | `valid_corpus_consistency.find_range_sibling_violations` | `TensileLogic --check-all`: every kernel-generating build, and the logic-corpus lane for every architecture a change touches |
| `SolutionUID` is unique across the corpus, and every solution has one | [`test_solution_uid_uniqueness.py`](tensilelite/Tests/unit/test_solution_uid_uniqueness.py), `@needs_logic_corpus` | The logic-corpus lane, with the corpus and a UID on every solution required (`HIPBLASLT_REQUIRE_SOLUTION_UID=1`); unit lanes that have the corpus, which only warn about a missing UID |
| A new logic file is dict format, and an edited file keeps the format it had or moves from list to dict (never dict to list) | `valid_logic_change.format_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the added or modified files only |
| The keys follow the order `LibraryIO.writeLogicYAML` writes, in dict and list format. A file already out of order in `HEAD^` is not reported | `valid_logic_change.layout_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the added or modified files only |
| Every solution has `SolutionIndex`, `SolutionUID`, `KernelNameMin` and `SolutionNameMin`, and `DefaultSolution` has no `SolutionUID`. A gap already in `HEAD^` is not reported | `valid_logic_change.solution_key_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the added or modified files only |
| A solution that did not change keeps its `SolutionUID`; a modified or new one may take another | `valid_logic_change.solution_uid_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the added or modified files only |
| An added or modified `ExactLogic` row has performance 0.0 or inf. Rows already in `HEAD^` are not reported | `valid_logic_change.performance_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the added or modified files only |
| An edited file keeps its `ProblemType`; the `ProblemType` names the file and selects the library | `valid_logic_change.problem_type_errors`, from `scripts/run_tensile_logic_check.py --changed-files` | The logic-corpus lane, against `HEAD^`, for the modified files only |
| A dict library has the root keys `parseLibraryLogicData` reads: `MinimumRequiredVersion`, `ScheduleName`, `ArchitectureName`, `ProblemType`, `Solutions`, `LibraryType`, and for Equality, GridBased and Range also `IndexOrder` and `ExactLogic` | `valid_library_shape.dict_structure_errors`, from `valid_logic_change.library_shape_errors` | The logic-corpus lane, for the added or modified files only. An edited file reports only errors that `HEAD^` did not have |
| `LibraryType` matches the folder: `Equality` under `Equality`, `GridBased` under `GridBased`, `Prediction` under `Origami*` (or `StreamK`), and an `Origami*` folder holds only `Prediction`. Equality and GridBased use `merge_library.compareDestFolderToYaml`, the check the merge tool makes | `valid_library_shape.library_type_folder_errors`, from `valid_logic_change.library_shape_errors` | The logic-corpus lane, for the added or modified files only. An edited file reports only errors that `HEAD^` did not have |
| `LibraryType` is one the library builder knows (`Equality`, `FreeSize`, `GridBased`, `MeshBased`, `MLPClassification`, `Prediction`, `Range`), and an `Equality` or `GridBased` library has at least one `ExactLogic` row | `valid_library_shape.library_type_errors` and `size_table_errors`, from `valid_logic_change.logic_change_errors` | The logic-corpus lane, against `HEAD^`, for the added or modified files only. Errors already in `HEAD^` are not reported |
| Each `SolutionIndex` is unique, and each `ExactLogic` row names an existing one ([#15517](https://github.com/ROCm/rocm-libraries/issues/15517)). `TensileCreateLibrary` repairs neither with a message | `valid_library_shape.solution_index_errors`, from `valid_logic_change.library_shape_errors` | The logic-corpus lane, for the added or modified files only. An edited file reports only errors that `HEAD^` did not have |
| Logic for an architecture without chip-ID predicates (gfx942) keeps its `DeviceNames`: a removed ID is an error, and an ID that is new must be in `GFX_CHIP_IDS` or `GFX_LOGIC_DEVICE_IDS` (`0049`, `0050`) | `valid_chip_id.logicDeviceNamesErrors`, from `valid_logic_change.logic_change_errors` | The logic-corpus lane, against `HEAD^`, for the added or modified files only. An ID already in `HEAD^` is not checked again |
| The skinny TN Range files wire the right kernels, without overlap, inside their predicates | `test_CustomKernelMetadata.py::test_skinny_tn_range_logic`, `@needs_logic_corpus` | The logic-corpus lane, with the corpus required; unit lanes that have the corpus |
| Shipped gfx1250 device-scalar-alpha logic advertises the capability through `UseScaleAlphaVec` | `test_DeviceScalarAlpha.py::test_shipped_scalar_logic_explicitly_advertises_capability_gfx1250`, `@needs_logic_corpus` | The logic-corpus lane, with the corpus required; unit lanes that have the corpus |
| Only gfx950 is chip-ID-aware | `test_PlaceholderMerge.py::test_supports_chip_id_predicate_only_gfx950` | Everywhere; it walks the architecture registry (`SUPPORTED_GFX`), not the corpus |
| Generated kernels unpack the clamped `StaggerU` | `test_custom_kernel_staggeru_metadata.py`, against copies under `Tests/unit/logic_yaml/staggeru/` | Everywhere |

The Range check is deliberately narrow. Same-basename Equality, GridBased and Origami siblings already
disagree on `CUCount` or `ProblemType` in the shipped corpus, so a general sibling rule would fail
builds over files no one meant to compare. (A check on the shape of the gfx1250v0 logic overlay was
retired together with that overlay in [PR #11777](https://github.com/ROCm/rocm-libraries/pull/11777).)
The hermetic suite
[`test_valid_corpus_consistency.py`](tensilelite/Tests/unit/test_valid_corpus_consistency.py) tests the
`valid_corpus_consistency` checks themselves against synthetic corpora.

**The logic-corpus lane.** The corpus is tuning data outside `tensilelite/`, so a pull request that
changes only logic YAML triggers no TensileLite lane, and the build-wired `--check-all` is scoped to
the architectures that pull-request builds target. `Component CI: hipBLASLt Logic Corpus`
([`component-ci-logic-corpus.yml`](../../../.github/workflows/component-ci-logic-corpus.yml)) closes
both gaps. It runs on any change under `Tensile/Logic/`, the `TensileLogic` validators, every
module outside `logic/` that they import (listed in `hipblaslt_logic_corpus` in
[`component_ci.py`](../../../.github/scripts/component_ci.py), plus rocisa's `hardware_caps.hpp`
and `instruction/mfma.hpp`; `test_run_tensile_logic_check.py` fails when an import is missing from
that list or from the check script's), the corpus test plumbing, or the SolutionUID codec
(`tensilelite/SolutionIdGen.py`), and runs
`tox -e logic-corpus`: `TensileLogic --check-all --strict-known-bugs`, then
every `@needs_logic_corpus` test with `HIPBLASLT_REQUIRE_LOGIC_CORPUS=1` and
`HIPBLASLT_REQUIRE_SOLUTION_UID=1`. The lane therefore fails when any solution in the corpus has no
`SolutionUID`; `python3 -m tensilelite.TensileGenerateUID --fill-missing` adds the missing ones
without touching any other line (see [SolutionUID](../docs/solution-uid.md)). The check covers the
architectures whose logic the change touched, whether or not a pull-request build targets them, and
the whole corpus when a validator, the code it decides with, or `known_bugs.yaml` changed, or on a
manual run. It also runs daily on `develop` over the whole corpus, which catches a change further
down `--check-all`'s imports than the trigger list goes within a day rather than before merge
([ROCM-33914](https://amd.atlassian.net/browse/ROCM-33914)). (The whole corpus
takes about half an hour on the lane's four-core runner, which is why it is not the default.) It is CPU-only, on a
GitHub-hosted runner, and rolls up to the required `Component CI Summary`, so a failure blocks the
merge ([ROCM-33834](https://amd-hub.atlassian.net/browse/ROCM-33834)).

### How this one was learned: a naming drift silently dropped a working kernel

> [!IMPORTANT]
>
> **A naming rule that quietly fell out of step with a runtime hardware check made the library
> throw away a working kernel with no error at all, and gfx942 users found out only when real GEMM
> calls stopped finding any kernel to run.**
>
> <details>
> <summary>The full account: how a filename drift turned into a missing kernel</summary>
>
> In February 2026 ([PR #6946](https://github.com/ROCm/rocm-libraries/pull/6946), ROCM-23637), GEMM
> calls on gfx942 started failing outright with "no solution found," for problem sizes that had
> worked before. Nothing crashed and no test caught it in advance.
>
> hipBLASLt decides which compiled kernel to run in two places that are supposed to always agree
> with each other: a runtime check of which GPU chip is actually in front of it, and a naming
> convention baked into the kernel files when the library is built. A recent change had let those two
> drift apart for one family of kernels. The runtime check still considered two kernel files
> identical, but the build now gave them different names. The step that assembles the final library
> trusted the names over the runtime check, treated the two as unrelated, and quietly kept only one
> of them. No error, no log line, just a kernel that had existed a moment before and no longer did.
>
> The fix closed both ends: it put the naming rule back in step with the runtime check, and it
> straightened out the affected kernels' metadata so that files describing the same kernel agreed
> with each other again. It also added `test_PlaceholderMerge.py`, so that a naming/runtime
> disagreement like this one gets caught immediately instead of surfacing as a mysterious missing
> kernel later.
>
> </details>

## rocisa

`rocisa` is the Python/C++ extension backing TensileLite's instruction generation. It lives at
[`rocisa/`](rocisa/), inside TensileLite rather than as a separate Math CI project — there is no
dedicated CODEOWNERS team or monorepo CI "project" entry for it, so it is documented here rather than
split out further.

| Item | Detail |
| --- | --- |
| Run it | `cd tensilelite && tox -e rocisa` |
| Location | [`rocisa/test/`](rocisa/test/) |
| Framework | pytest |

**StinkyTofu coupling.** `_rocisa`'s native extension links directly against `stinkytofu::stinkytofu`
(see [`rocisa/CMakeLists.txt`](rocisa/CMakeLists.txt)), and the rocisa↔StinkyTofu conversion glue
(`AllHwMappings.cpp`, `ToStinkyTofuUtils.cpp`) is compiled straight into `_rocisa` rather than into
StinkyTofu's own library. This is a deep build-time coupling, not an incidental one, and the CI
triggers reflect it. Math CI schedules a pull request by its `project:` label, and the labeler in
`.github/labeler.yml` applies `project: hipblaslt` to `shared/stinkytofu/**` (and to
`shared/origami/**`), so a StinkyTofu-only change (nothing under `projects/hipblaslt/**` touched)
still retriggers hipBLASLt's own `precheckin` and `preliminary`. StinkyTofu and Origami are also the
two names `preliminary`'s own diff check looks for internally, so its tests actually run rather than
no-op. The labeler does not apply that label to `shared/rocroller/**` or
`shared/mxdatagenerator/**`, so a pull request touching only those gets no hipBLASLt Math CI jobs at
all (see [Dependencies and Validation Handoffs](../TESTING.md#dependencies-and-validation-handoffs)
in the hipBLASLt doc for the full comparison). StinkyTofu is still a separately owned, separately gated
component (`@ROCm/stinkytofu-reviewers`), so its own dedicated suite runs in its own CI project
independent of this; the two runs are not linked to each other.

**Component CI: rocISA** runs these tests. It is defined in
[`component-ci-rocisa.yml`](../../../.github/workflows/component-ci-rocisa.yml) and has four jobs:
Linux, Linux with StinkyTofu built shared, Linux with StinkyTofu built static, and Windows. Each job
uses the [`pip-install-test`](../../../.github/actions/pip-install-test/action.yml) action, which
does a `pip install` of the rocisa package into a fresh virtual environment and then runs `pytest`
on [`rocisa/test/`](rocisa/test/). The two StinkyTofu jobs set `ROCISA_PLUGIN_TEST_MODE`, so a plugin
test whose prerequisite was not built fails instead of skipping. The static job still skips the two
tests that load the example plugin with `dlopen`, by design: a static StinkyTofu build produces no
such plugin. The lane runs on changes under
`rocisa/**` and `shared/stinkytofu/**` (see
[`component_ci.py`](../../../.github/scripts/component_ci.py)).

Two things to keep in mind when reading its result:

- `pytest` runs without `-v`, so the log prints one progress line per test file (a `.` per pass, an
  `s` per skip), not test names. That line shows whether a file had any skips, not which tests
  skipped. To see the skipped tests by name, run the suite with `pytest -v`, which
  `cd tensilelite && tox -e rocisa` does locally.
- Tests that hand generated text to the ROCm assembler (the `assemble` fixture in
  [`rocisa/test/conftest.py`](rocisa/test/conftest.py)) skip when ROCm clang is not found, so a green
  job alone does not show that they ran.

Math CI also runs the tests in this directory, on a coverage-instrumented build, through
`tox -e coverage-cpp` (see [Coverage](#coverage)). It runs the same set, with nothing deselected.
The lane does not run the TensileLite Python suite under `tensilelite/Tests`; for that, see
[Where these tests actually run](#where-these-tests-actually-run).

## Build-Time Validation of Library Logic

**What it does.** `TensileLogic --check-all` validates the library logic YAML before any of it is
compiled. It checks chip IDs, matrix instructions, work-group shapes, the XCC work-group mapping, and
custom kernel declarations, one file at a time. It reads YAML only, so it needs no GPU and no compiled
kernels, and it is fast. A failure stops the build. It is the only mechanism in the component that
validates tuning data rather than code, it does not look or report like a test, and it exists because
of one specific incident.

### How this one was learned: one number and three months

> [!IMPORTANT]
>
> **One retuned number in a YAML file silently disqualified every kernel candidate on a 38-CU
> partition, the fallback path hid that as a 3x slowdown rather than a failure, and it cost the better
> part of three months; the validator that would have caught it in seconds was already sitting in this
> repository, wired to nothing.**
>
> <details>
> <summary>The full account: how it was found, why nobody caught it, and what the fix actually took</summary>
>
> In February 2026, someone investigating a slow inference workload on an MI300X found that ROCm 7.2
> took three times as long as ROCm 7.0 to do the same work. Nothing crashed. No answer was wrong. It
> was just slow. They minimized it to three back-to-back matmul calls, and the numbers were stark: 2.6
> seconds became 8.5, and the count of `hipGetDeviceProperties` calls went from 2,594 to 66,189.
> Twenty-five times the driver traffic for three matrix multiplications. Swapping the caller's BLAS
> backend made it vanish, which is what turned it into a hipBLASLt ticket, ROCM-2963.
>
> The cause was one number in a YAML file. The GPU was in CPX mode, which partitions it into eight
> units of 38 compute units each. Kernel selection has a predicate, `WorkgroupMappingXCCCheck`, that
> requires the CU count to divide evenly by a solution's `WorkGroupMappingXCC`. Somewhere between 7.0
> and 7.2, that value was retuned from 1 to 4 in the 38-CU library. 38 is not divisible by 4. Every
> solution failed the predicate, the heuristic returned zero candidates, and the library fell back to
> `getAllSolutions`, an exhaustive scan of roughly 2,680 candidates, on every single call.
>
> Notice that the fallback worked. It did exactly what it was designed to do, and that is precisely why
> nobody caught this: the safety net converted a total kernel-selection failure into a performance
> problem, and performance has no gate in this component (see
> [Performance and Benchmarking Testing](../TESTING.md#performance-and-benchmarking-testing) in the
> hipBLASLt doc). So it shipped.
>
> Then there is the scale. The fix, [PR #5009](https://github.com/ROCm/rocm-libraries/pull/5009),
> changed 15,841 lines across 21 YAML files, and every one of those lines was the same edit:
> `WorkGroupMappingXCC: 4` back to `1`. Nearly sixteen thousand solutions, every one syntactically
> valid, every one reviewed and merged, every one silently unusable on the hardware that library exists
> to serve. Nothing in the component could have caught it, because nothing in the component was looking
> at the data at all.
>
> The fix then had a rough month. It merged, was cherry-picked into the 7.2 release branch, was
> reverted, was proposed for revert again, and was reverted a second time when the 7.2.1 release team
> decided not to take it. That part never shows up in a root-cause summary. One retuned parameter
> produced the better part of three months of tickets, cherry-picks, reverts and meetings between the
> first symptom and a guardrail that would have caught it in seconds.
>
> Here is the part that should change how you read the rest of this document: most of what the fix
> needed already existed. `TensileLogic` had been in the tree for over a year, with validators for
> work-group shapes and matrix instructions already written. Somebody had been bitten by bad logic data
> before and had built a tool to catch it. But nothing ran that tool. It was wired into neither the
> build nor CI, and it had drifted out of step with the data it was meant to check.
>
> So [PR #5039](https://github.com/ROCm/rocm-libraries/pull/5039) was less about writing a checker than
> about making the existing one bite: clean it up, add a `WorkGroupMappingXCC`-versus-CU validator for
> the rule that had actually been violated, and wire the whole thing into the build ahead of codegen so
> invalid logic cannot reach a `.dat` file. It also added a validation API in TensileLite encoding the
> rules a solution must satisfy to be selectable, with unit tests that inject a CU count of 38 directly
> and assert that `WorkGroupMappingXCC: 4` fails and `1` passes. That is the original three-month bug,
> reproduced in milliseconds on a CPU, with no CPX-mode hardware anywhere in the loop.
>
> The uncomfortable implication is that ROCM-2963 was probably not the first time this class of defect
> cost somebody weeks. It is the first time it was well enough documented to point at. A validator
> nobody runs is indistinguishable from no validator at all, and this document names three more of
> them: `tox -e lint`, configured and invoked by no CI job; a CodeQL workflow that never sees C++ and
> never runs on a pull request; and TSAN build options that exist while no lane uses them. Each one is
> a tool somebody wrote because they had been burned, sitting where it cannot burn anything back.
>
> </details>

### Why it runs in the build

Relative to the build, the logic YAML is compiler input rather than build output:
`TensileCreateLibrary` consumes it and emits kernels from it. Validating it is front-end analysis
rather than testing, and running codegen over input already known to be invalid produces output nobody
should trust. So the check is wired in as a CMake custom command in
[`hipblaslt_codegen.cmake`](../cmake/hipblaslt_codegen.cmake) that runs ahead of
`TensileCreateLibrary` and writes a stamp file. A failure stops the build.

That placement buys good reach. It runs on every build that generates kernels, including every
developer's local one, so a bad entry surfaces in the edit-build loop instead of a CI round trip
later. It cannot be skipped by a path filter and it cannot be dropped by a gating rule, neither of
which is true of the gating `preliminary` job.

That reach used to extend past the build's own target architectures. From when this gate was wired
into the build ([PR #5039](https://github.com/ROCm/rocm-libraries/pull/5039), 2026-05-05) until
2026-08-13, the build-wired invocation validated every logic file in the corpus regardless of which
`GPU_TARGETS` were being compiled, so a developer building only gfx1151 would still notice a broken
gfx942 entry.
[PR #9218](https://github.com/ROCm/rocm-libraries/pull/9218) (merged 2026-08-13) removed that:
whole-corpus validation was dominating incremental build time on single-arch builds (roughly ten
minutes locally for a gfx1151 build, validating the full multi-arch logic set when only a few dozen
files were relevant), so the CMake step now passes `--architecture "${GPU_TARGETS}"` to
`TensileLogic`, and only logic files matching the build's own target architectures are checked.
`TensileLogic --check-all` still defaults to validating the whole
corpus when a developer runs it by hand with no `--architecture` argument; it is only the build-wired
invocation that is now scoped down. The trade was deliberate and reasonable for build time, but it is
worth naming plainly: a single-architecture CI build no longer catches a broken entry in an
architecture it does not target, which narrows this gate's reach to exactly the union of architectures
across whatever set of builds happen to run on a given pull request.

What the placement costs is visibility and strictness. There is no check name in the pull request, no
test report, and no way for CI to run it in isolation. It also cannot be tightened in place, because
`--strict-known-bugs` would fail local developer builds over a stale entry someone else owns, which is
not a reasonable thing to do to a person trying to build.

**So the same check runs in two places, on purpose.** The
[logic-corpus lane](#logic-corpus-consistency-regression-tests) runs `TensileLogic --check-all` on
pull requests that touch the logic or its validators: strict, under its own check name, and on the
architectures the change touched whether or not any build targets them. The build keeps its copy
because it covers what the lane cannot. hipSPARSELt's logic goes through the same
`create_device_library()` and is checked only here. So is every build that never becomes a pull
request in this repository: a tuning engineer's local edits, TheRock and downstream source builds,
Math CI, release branches. The build step also checks the files actually being compiled, after any
`--logic-filter` or architecture selection. Scoped to the build's architectures and cached by its
stamp file, it costs seconds. Removing it would trade that for code generation over unchecked input.

The cross-file checks named in
[Logic-corpus consistency regression tests](#logic-corpus-consistency-regression-tests)
(sibling-`DeviceNames` consistency, and Range files matching their Equality sibling's placeholder) live
here rather than in unit tests for exactly this reason: this gate cannot be skipped by a path filter
or by a lane that lacks the corpus, and those checks need that reach. The chip-ID-arch lock is not
here; it is a fact about the architecture registry, so a unit test checks it without the corpus.

### What it found once it existed

The first thing a new gate does is argue with itself, and this one was no exception. Pointed at the
full library it reported `Total 552358 solutions / Keep 552345 / Reject 13`. Thirteen gfx950 solutions
failing matrix instruction validation, quarantined rather than fixed and still open under ROCM-7144.
Shortly after, it failed a TheRock CI build on a gfx942 fp8 configuration, and that one turned out to
be the validator's fault rather than the data's: its MFMA tables were missing the fnuz key variants
(ROCM-24036, fixed in the same PR that added the gate).

Since then it has been quiet, which is the outcome you want and the hardest one to take credit for. A
retuning that breaks a CU-variant library the way ROCM-2963 did now fails a build in seconds instead
of reaching a customer's model three months earlier in the story. There is no way to know how many
times that has already happened, because a build that fails on line one of a bad YAML file does not
generate a ticket, a meeting, or a revert. That absence is the whole return on the investment.

Its known-bug list, [`tensilelite/logic/known_bugs.yaml`](tensilelite/logic/known_bugs.yaml), is
the best-structured quarantine in the component (see
[Known Bugs and Expected Failures](../TESTING.md#known-bugs-and-expected-failures) in the hipBLASLt
doc). Entries are keyed on the logic file path plus the solution's `SolutionNameMin`, a
content-derived name adopted in [PR #9355](https://github.com/ROCm/rocm-libraries/pull/9355) so that
keys survive library re-tuning instead of drifting with a positional index, and each entry carries a
`ticket:` field. The checker re-validates every entry and reports the ones that no longer reproduce, so
a fixed bug is detected rather than skipped forever. The list is currently empty because those gfx950
validation-drift entries were removed after becoming stale.

`--strict-known-bugs` turns that detection into a failure. The build-wired call leaves it off, for
the reason above, so a stale entry only warns there. The logic-corpus lane passes it through
[`run_tensile_logic_check.py`](../scripts/run_tensile_logic_check.py), so a stale entry fails the
pull request whose logic fixed the bug (AIHPBLAS-4196). One hole remains: an orphaned entry whose
`solution_name` resolves to nothing currently matches nothing and is silently ignored, so strict mode
is not yet a complete dead-entry detector. Extending the gate to cover derived-parameter
assignment is tracked in AIHPBLAS-3575.

## Pre-submit / CI Gates

TensileLite is exercised by both of hipBLASLt's CI systems (see
[Pre-submit / CI Gates](../TESTING.md#pre-submit--ci-gates) in the hipBLASLt doc for the two-system
overview). The Math CI job that matters most for TensileLite is **`preliminary`**, the functional gate
for TensileLite, which runs two stages on gfx12, gfx90a and gfx950. (gfx942 left its pull-request
legs by December 2026; Math CI still runs it there in the non-gating `preliminary-screening` job,
on `develop` only. Since September 2026 it
also has a gfx950 node with two HIP devices, which skips both stages and runs only the multi-GPU
`tox -e comm` tests: the fused GEMM plus all-to-all configs and the `--split-devices` configs,
both under `Tests/common/comm/gfx950/`.)

As of the Aug-26 2026 `rocJenkins` reorder (`bc21df82`, AIHPBLAS-4431), the single-GPU legs run
`tox -e unit -- tensilelite/Tests/unit` first. The tox environment runs two pytest passes: `-m 'not gpu'`
for host-only unit and characterization tests, then `-m gpu` for roundtrips on supported hardware.
Both passes occupy the GPU runner, but only the second needs the device. Then, *only if `unit` passed*,
Jenkins runs `tox -e py3 -- tensilelite/Tests -m common` for the hardware GEMM integration suite.
The `py3` environment also runs rocISA tests before the GEMM pass and kills a client run that takes
longer than an hour (`--client-timeout`, ROCM-33651), so a hung kernel fails its own test instead of
holding the GPU and stalling the stage. `TENSILE_CLIENT_TIMEOUT` changes the limit, and 0 turns it off.

Two conditions narrow when any of this happens, and both are easy to miss:

1. The job diffs the change against `develop` and skips entirely when nothing under
   `tensilelite/`, `shared/stinkytofu/`, or `shared/origami/` has changed. A pull request touching
   none of those passes it without running anything. That includes a change only to the library
   logic YAML, which lives outside `tensilelite/`. `shared/rocroller/**` and
   `shared/mxdatagenerator/**` are not in this list either, and a pull request touching only those
   does not get hipBLASLt's Math CI jobs at all, because the labeler does not give it the
   `project: hipblaslt` label that Math CI schedules by (see
   [Dependencies and Validation Handoffs](../TESTING.md#dependencies-and-validation-handoffs) in the
   hipBLASLt doc).
2. The gate itself can be dropped, on top of condition 1 above. Math CI's `statusGate` carries a rule
   that removes `preliminary` from hipBLASLt's *required* gating list whenever the same pull request
   also touches rocroller specifically (no equivalent rule exists for mxdatagenerator), so a
   rocroller-touching change loses this gate silently even if it also happened to touch tensilelite,
   stinkytofu, or origami and would otherwise have run for real.

**A short-circuit from this reorder has already had a real consequence.** Two days after the Aug-26
reorder landed, an unrelated gfx1250 unit-test failure caused the `unit` stage to fail first, so the
`common`/GEMM stage — the one that would have directly exercised a StreamK register-pool regression
(the bug behind [#11335](https://github.com/ROCm/rocm-libraries/pull/11335), fixed in
[#11471](https://github.com/ROCm/rocm-libraries/pull/11471)) — never ran at all. Under the pre-Aug-26
order, `common` ran unconditionally and would have caught it directly. See the corresponding row under
[Known Risks and Gaps](#known-risks-and-gaps) below.

**TheRock runs `Tests/common` (real codegen, build, and execution against a CPU reference) on real
hardware through the `hw-common` category in [`test_categories.yaml`](test_categories.yaml).**
TheRock's `tensilelite-common` job pins that category and runs it against the installed artifact with
the prebuilt `tensilelite-client`. It is a separate job from the unit-tree `tensilelite` job, so a unit
failure cannot hide a GEMM result the way it can in `preliminary`. Selection is `-m common` plus each
config's own `skip-gfxNNNN` marks for the arch `rocm_agent_enumerator` reports, the same mechanism
`preliminary` uses.
A config that fails on one product of an architecture (MI300A and MI300X are both gfx942) can carry a
device-tag mark instead, `skip-mi300a` today (gfx942 with 228 CUs, found from `rocminfo`). It skips the
config on that product only. `TENSILE_TEST_DEVICE_TAGS` (semicolon-separated, empty for none) replaces the
detection. Put the ROCM ticket for the bug in a comment beside the mark.

The job is opt-in per family because a family without `skip-` marks (such as gfx1103 or gfx115X)
would try to run every config. A build for a GPU family does not imply a test job for that family.
On the regular rocm-libraries PR path, `tensilelite-common` runs on gfx942 when selected. The
[gfx950 presubmit override](../../../.github/workflows/therock-multi-arch-ci.yml) only allows
`test:hipblaslt` and `test:hipsparselt`, not `tensilelite` or `tensilelite-common`. Neither the
nightly nor `develop` postsubmit adds a gfx950 runner for these jobs. gfx90a runs `tensilelite-common`
in TheRock's daily compiler bump; no regular lane runs it on gfx120X. TheRock runs it unsharded.

Selected common configs enable both CPU reference-reuse and GPU upload-skip verification:
`reuse_verification.yaml` on gfx942 and gfx950, and `streamk/sk_mx32f4_quick.yaml` plus
`ductile/gfx950/f8_tn_mx_subtile.yaml` on gfx950. Their `TestParameters` set
`verify_reference_reuse: true` and `verify_upload_skip: true`; the artifact runner scopes
both environment flags to each config and requires positive reference, input-upload, and
batched-pointer verification counts. A successful client exit with no verified reuse fails
these configs. The same checks run in local build/run and shared cached-artifact lanes.

The regular rocm-libraries Multi-Arch matrix builds gfx125X without running these tests. The
separate [gfx1250-strict hardware workflow](../../../.github/workflows/gfx1250_hipblaslt_tensilelite_test.yml)
runs TensileLite `common` on real hardware for eligible PRs and on its nightly schedule. It does
not replace the TensileLite Python unit lane.

The exception is `rocjitsu-standard`, which runs the gfx1250 `Tests/common` configs on a CPU runner under
rocjitsu, AMD's open-source GPU emulator, so a pull request gets gfx1250 coverage without gfx1250
hardware. TheRock's `tensilelite-rocjitsu` job (ROCm/TheRock#10154) runs it through
`tensilelite/Tests/emulation/run_rocjitsu.py`. That launcher sizes the emulator for the runner: it
splits the CPU cores and memory the job may use (its cgroup limits) between pytest-xdist workers and
each worker's emulator threads, and kills every client process left over when the job's time runs out.
Configs that take more than 45 minutes each under the emulator (7 today) carry the `rocjitsu_full`
marker, which leaves them to the `rocjitsu-full` category, the same 45-minute limit the FFM emulator
lane uses. `rocjitsu-full` is meant for a nightly job that is not scheduled yet (tracked in
AIHPBLAS-5692), so those 7 configs run nowhere in CI for now. The remaining 279 configs take about
8.5 hours of test time, split across shards. The recorded times live in
`tensilelite/Tests/emulation/rocjitsu_tensilelite_durations.json`, from one local run of the whole
gfx1250 set: rocjitsu from rocm-systems 25004c63f4, 16 pytest-xdist workers of 6 emulator threads
each, 1 engine thread per emulator, on a 96-core host, with a 4-hour per-test limit and a 6-hour
suite limit. Which configs cross 45 minutes depends on that rocjitsu revision and host shape, so
re-measure before moving the marker. An entry of 14400 seconds means the config was stopped at 4
hours, not that it took exactly 4 hours: `decouple_pgr_tdm_fuse` hit the per-test limit, and
`bf16_CLS` was still running when the 6-hour suite limit ended the run. The job runs only
once the TheRock commit this repository pins includes it, and starts as advisory (an expected failure),
so it does not gate a merge yet.

Other Math CI jobs post checks without gating. The one worth knowing is
`tensilelite-unit-codecov`, which runs the TensileLite Python and C++ coverage environments on gfx950
and uploads to codecov under the `TensileLite-Unit` and `TensileLite-CPP` flags. It is two jobs in
one, a Python coverage run and a C++ coverage run sharing a single script, which is why it needs
gfx950 and why it takes hours rather than minutes. It reports a check, but that check is not
required, and a failure anywhere in it skips the codecov uploads, so a codecov number can be older
than the commit you are looking at.

**The C++ gtest suite has a CPU-only lane.** `Component CI: TensileLite gtest`
([`component-ci-tensilelite-gtest.yml`](../../../.github/workflows/component-ci-tensilelite-gtest.yml))
builds `tensilelite-tests` ([`tests/`](tests/)) and runs `ctest --no-tests=error`, gating through the
required `Component CI Summary`. Tests that need a HIP device call `SKIP_IF_NO_DEVICE()`
([`tests/include/DeviceTestUtils.hpp`](tests/include/DeviceTestUtils.hpp)): they skip in this lane,
which sets `TENSILE_SKIP_IF_NO_DEVICE=1`, and fail anywhere else that has no device, so a
broken driver on a GPU runner is not reported as skips. They run on a GPU in TheRock's `standard` tier.

### How Multi-Arch CI decides whether TensileLite runs at all

The narrowing conditions above are specific to Math CI's `preliminary`. TheRock/GitHub Actions'
side has its own, separate selection step: rocm-libraries' Multi-Arch CI workflow
(`therock-multi-arch-ci.yml`) passes every changed path, including the monorepo's five `shared/*`
subtrees, straight into TheRock's own native selector
(`test_tools/determine_rocm_test_dependencies.py`), the same one every `projects/*` path uses
([PR #11901](https://github.com/ROCm/rocm-libraries/pull/11901)).

Two things make TensileLite specifically visible to that selector:

- **`projects/hipblaslt/tensilelite` has its own identity in change detection**, registered as a
  nested subtree distinct from `projects/hipblaslt` ([PR #11785](https://github.com/ROCm/rocm-libraries/pull/11785)),
  so a TensileLite-only change is distinguishable from a hipBLASLt-proper one.
- **TensileLite has a node in TheRock's consumer graph**, even though it has no CMake target of its
  own for `test_tools/therock_consumer_graph.json` to walk. TheRock's `test_policies.toml` declares it
  as a `[synthetic.tensilelite]` subproject with `hipblaslt` and `hipsparselt` as its consumers at an
  unbounded walk level, so a TensileLite change retests both and everything downstream of them exactly
  as if TensileLite were a real graph node (ROCm/TheRock#7998, ROCm/TheRock#7999).

The other `shared/*` paths reach TensileLite only by way of a dependency rather than a direct edit.
Their current selection outcome, verified against the pinned TheRock commit:

| Changed path | Selects the `tensilelite` job? | Notes |
| --- | --- | --- |
| `shared/origami`, `shared/stinkytofu`, `shared/mxdatagenerator` | Yes | |
| `shared/rocroller` | **No** | See below |
| `shared/tensile` | No — correctly | Not TensileLite. See below |

**`shared/tensile` is not TensileLite.** It is the legacy standalone `ROCm/Tensile` repository,
subtree-synced at `shared/tensile` and consumed only by rocBLAS's own kernel generator; nothing under
`projects/hipblaslt/tensilelite` depends on it. Worth stating plainly here given how easy the two names
are to conflate — a change there has no reason to retest hipBLASLt or TensileLite, and the selector
does not.

**A `shared/rocroller`-only change does not run TensileLite's own suite in Multi-Arch CI.** The
selector does resolve it to `hipblaslt` (among others), so hipBLASLt's own C++ client suite exercises
rocRoller-backed kernel dispatch at runtime. But it does not resolve to `tensilelite`: rocRoller has no
declared edge onto TensileLite's synthetic consumer-graph node, and
[`projects/hipblaslt/CMakeLists.txt`](../CMakeLists.txt) confirms why — rocRoller is a separate C++
kernel source linked directly into hipBLASLt (`HIPBLASLT_ENABLE_ROCROLLER`), not a dependency of
TensileLite's Python code generator. That is very likely the architecturally correct answer, but it
means TensileLite's own Python unit/characterization suite has no coverage at all for a rocRoller-only
change; see the corrected rows in Known Risks and Gaps below.

### CPU reference GEMM tests

The C++ reference has two numerical suites: gtests in `tensilelite-tests` and
the `CPUGemm.*` cases registered for `cpu-gemm-driver`. The driver validates D
and AMAX-D against its own scalar GEMM. Its cases cover fast and slow paths,
data types, transposes, scaling, bias, activation and batching.

Both executables and their CTest registrations install under
`bin/hipblaslt-tensilelite/`. TheRock's TensileLite job runs that installed suite
in the standard tier and reports through the required `Multi-Arch CI Summary`.
The driver tiers are defined in
[`tests/cpu_gemm_test_categories.yaml`](tests/cpu_gemm_test_categories.yaml).
The pinned TheRock selector omits the C++ stage for quick-tier runs.

Run the driver cases from either the build tree or an installed test package:

```bash
ctest --test-dir <build>/tensilelite/tests -L '^standard$' -R '^CPUGemm\.' \
    --parallel 1 --output-on-failure --no-tests=error
ctest --test-dir <install>/bin/hipblaslt-tensilelite -L '^standard$' -R '^CPUGemm\.' \
    --parallel 1 --output-on-failure --no-tests=error
```

Each ordinary driver case has one registration, with an OpenMP thread limit of
8. Each AMAX-D case has three configurations: the original name uses limit 8,
and `_Threads1` and `_Threads3` select limits 1 and 3. CTest sets both
`OMP_THREAD_LIMIT` and `OMP_NUM_THREADS`, disables dynamic teams, and accounts
for the requested processors when scheduling tests. The reference uses the
OpenMP runtime's thread setting. These are numerical test settings, not
measurements of the team used by every reference call. Both requested paths
validate D and AMAX-D; direct-reference gtests also check the maximum's
epilogue stage and output-narrowing behavior against independent expected values.

The Int8 option-rejection cases require exit code 1 and their expected diagnostic
through [`CheckCpuGemmFailure.cmake`](tests/cmake/CheckCpuGemmFailure.cmake).
The checker installs alongside the suite, so unrelated argument or runtime errors
fail these cases in both the build tree and installed package.

Math CI's `coverage-cpp` environment continues running the build-tree cases
with coverage instrumentation. That overlap already exists for the gtests:
Math CI collects coverage while TheRock validates the installed artifact and
supplies the required gate. Multiple category labels on a driver registration
do not cause repeated execution within one CTest invocation.

### Where these tests actually run

Five CI lanes exercise the TensileLite Python tree under `tensilelite/Tests/unit`, including
characterization. They overlap on host tests, but do not select the same tests or use the same
build.

| Lane | Runner | What runs | Gates? |
| --- | --- | --- | --- |
| [`Component CI: TensileLite coverage`](../../../.github/workflows/component-ci-tensilelite-coverage.yml) | Linux CPU runner | `coverage-unit`: source-tree characterization, host units and extras. GPU roundtrips are collected separately and skip without supported hardware. | **Yes**, via `Component CI Summary` |
| [`Component CI: TensileLite unit`](../../../.github/workflows/component-ci-tensilelite-unit.yml) | Linux CPU runner | `unit-host`: every source-tree test not marked `gpu`, host units and characterization, in one pass with up to 8 pytest-xdist workers. | **Yes**, via `Component CI Summary` |
| Math CI `preliminary` | gfx12, gfx90a, gfx950 | Source-tree host units and characterization, then supported GPU roundtrips, then `common` if the unit stage passes. The separate `2gfx950` leg runs `comm` only. | **Yes**, via `Math CI Summary` when required |
| TheRock `Test tensilelite` | Linux GPU runner | Installed test tree and `rocisa_tests`. In [`test_categories.yaml`](test_categories.yaml), `quick` excludes `gpu`; `standard`, the pull-request tier, runs only `gpu`-marked tests, and the host-only rest runs in `Component CI: TensileLite unit`; `comprehensive`/`full` run the whole tree. `Test tensilelite-common` is a separate job. | **Yes**, via `Multi-Arch CI Summary` when selected |
| Math CI `tensilelite-unit-codecov` | gfx950 | `coverage-unit` runs host Python tests and supported GPU roundtrips; `coverage-cpp` measures C++ coverage separately. | No |

A sixth lane, `Component CI: hipBLASLt Logic Corpus`, runs only the `@needs_logic_corpus` subset, on
logic-only changes that trigger none of the five above (see
[Logic-corpus consistency regression tests](#logic-corpus-consistency-regression-tests)). It gates
through the required `Component CI Summary`.

Three observations follow from that table, and they are the ones that most often get stated
backwards in review:

**The tests gate, and so does the coverage floor.** On a pull request, every host-only unit and
characterization test runs under two required checks: `Math CI Summary` through `preliminary`, and
`Component CI Summary` through the coverage and unit lanes. The third, `Multi-Arch CI Summary`,
runs only the `gpu`-marked unit tests, through TheRock's `standard` tier; TheRock's nightly
`comprehensive` and `full` tiers run the whole tree. So a broken host-only test blocks a merge, and
so does a broken `gpu` test for an arch that a required lane has: `preliminary` runs them on gfx12,
gfx90a and gfx950, and `standard` on gfx94X and, for any change under `projects/hipblaslt/`, gfx950.
No required lane has a gfx1250 or gfx908 GPU, so a broken `gpu` test for those archs does not block
a merge. The coverage lane also runs the whole-project floor and the per-file ratchet, so a coverage regression in a pull request that
touches `tensilelite/` blocks a merge too. What stays advisory is the characterization-versus-unit
split card and the codecov numbers.

**The host pass does not need a GPU.** It runs on CPU in Component CI and shares a GPU runner with
the roundtrips and GEMM tests in `preliminary`. TheRock's installed `quick` Python pass
also occupies a GPU runner without executing the `gpu` tests. Moving or removing duplicate
`-m 'not gpu'` work in Jenkins can free GPU time without dropping the host suite from CI. Removing
all of `tox -e unit` would also remove the gated GPU roundtrips; Component CI does not replace
them, and TheRock's `standard` tier, which runs only the `gpu` tests, does so only on gfx94X and
gfx950, not on gfx12 or gfx90a.

**A `preliminary` unit failure can hide the GEMM result.** A host-unit failure stops the later
GPU roundtrip pass in `tox -e unit`, and Jenkins starts `common` only after `unit` passes.
TheRock runs installed `common` separately, so a failure in `Test tensilelite` does not stop it
when both jobs are selected.

**The goldens are asserted on every pull request that changes TensileLite, but not in
TheRock's pull-request tier.** Every tox environment involved inherits syrupy from the base
`[testenv]` dependency list, and TheRock's installed-artifact lane installs it from
[`requirements-test.txt`](requirements-test.txt)
([PR #11396](https://github.com/ROCm/rocm-libraries/pull/11396),
[TheRock#8492](https://github.com/ROCm/TheRock/pull/8492)). The goldens live in the
characterization tests, which carry no `gpu` mark. So on a pull request they run in Component CI's
coverage and unit lanes and in Math CI's `preliminary` and `tensilelite-unit-codecov`, and TheRock's
`standard` tier does not select them; TheRock asserts them nightly in `comprehensive` and `full`.
Of the pull-request lanes, all but `tensilelite-unit-codecov` gate, so a stale golden fails a
required check. The CPU-only GitHub Actions lanes (TensileLite unit and TensileLite coverage) are
fast enough that they are usually where a stale golden surfaces first.

The installed-artifact lane used to skip the snapshot tests, because it had no syrupy. The suite's
`conftest.py` still detects a missing plugin and skips those tests cleanly rather than erroring the
whole run, so if a lane ever drops syrupy again, its log will show skips rather than failures.

Partial TheRock categories pass `--snapshot-warn-unused`, so every selected snapshot is asserted
while snapshots outside that category are reported as warnings instead of failures.

Three adjacent lanes run none of these tests, despite their names:
`Component CI: rocISA` installs the rocisa package and runs rocisa's own suite, `rocisa/test` (see
[rocisa](#rocisa)), not this one; Math CI's `codecov` job is
C++ hipBLASLt coverage and is one character away from `tensilelite-unit-codecov`; and `precheckin` is
hipBLASLt's own client-suite job, unrelated to any of this despite building TensileLite as a
dependency.

## Coverage

Code coverage (how much code the tests execute) and test coverage (how much of the intended
functionality and scenarios are tested) are different things, and TensileLite is a good illustration
of the difference: it could reach high line coverage while leaving whole categories of
kernel-generation behavior unexercised.

TensileLite has a third distinction on top of those two, and it is the one most likely to mislead: a
covered line may be covered by a *unit test* that asserts intended behavior or by a *characterization
golden* that merely pins current behavior, bugs included. Every enforced number here is the union of
the two and cannot tell them apart. See [Unit Testing Strategy](#unit-testing-strategy) for why that
matters; the short version is that characterization coverage is scaffolding to be repaid, not testing
that is finished.

### The characterization-versus-unit split

The enforced floors cannot see that migration at all. Coverage is measured on the union of the two
suites, so converting a line from characterization protection to a genuine unit test leaves every
enforced number identical. A file can sit at 80% while almost all of that 80% is scaffolding, and no
gate will say a word.

What shows the migration is the split summary card, rendered into the GitHub Actions run summary
by the coverage lane. It splits every measurable statement into four buckets that sum to 100%:
reached by both suites, by characterization only, by unit only, and by no test at all. The
characterization-only count is the migration debt, and the goal is for it to fall toward zero.

The card also ranks the largest files by statement count with each file's unit-suite and
characterization-suite percentages side by side, which is how the next refactor target gets picked: a
high characterization percentage next to a low unit percentage is a file still leaning on scaffolding.
The two suites are kept disjoint in the coverage lane specifically so this attribution means
something.

Worth being blunt about the consequence. The one number that measures real progress is the one number
nothing enforces. Reading a file's coverage without reading its split is how a team convinces itself
it is further along than it is.

### What is measured today

| Scope | Tool | Measured in | Enforced |
| --- | --- | --- | --- |
| TensileLite Python, unit and characterization combined | `coverage.py` via `tox -e coverage-unit` | GitHub Actions, on any change under `tensilelite/**`; Math CI measures it again for codecov | Floor plus per-file ratchet, 1 pp tolerance. The lane rolls up to the required `Component CI Summary`, so a regression blocks a merge |
| TensileLite Python, unit-only share | Same lane, reported in the split summary card | GitHub Actions | **No.** Informational only, and it is the number that tracks real progress |
| TensileLite Python, mutation score | `tox -e mutation-unit` | Nowhere; run by hand | No. Report-only pilot on ten files |
| TensileLite C++: `tensilelite-host`, the client and rocisa, `.cpp` files only | `llvm-cov` via `tox -e coverage-cpp` | Math CI | Reported to codecov as `TensileLite-CPP`, not enforced |

The GitHub Actions coverage lane uses a CPU runner. It runs the characterization suite and the
pure unit suite once each under coverage, keeping the two selections
disjoint so each line can be attributed to one or both, unions the results, and renders the
non-gating split summary card. That lane is deliberately scoped and is expected to retire once the
characterization-to-unit conversion finishes, which makes the card's characterization-only count a
rough progress bar for the lane's own retirement.

### Measuring and enforcing are separate tox environments

This is worth knowing before you try to reproduce a coverage failure. `coverage-unit` runs the suites
and writes the reports, reporting with `--fail-under=0` so it never gates. `coverage-gate` reads those
artifacts and applies both floors. The GitHub Actions lane runs them as two named steps and owns the
floors; Math CI's `tensilelite-unit-codecov` runs only the first, so it cannot be failed by a gate it
does not own.

The practical benefit is local reproduction. `coverage-gate` sets `skip_install = true` and depends
only on `coverage[toml]`, so it builds no rocisa, needs no ROCm, and runs no tests. Run
`coverage-unit` once, then re-run `coverage-gate` as often as you like against the `coverage.json`
you already have. Chasing a floor failure costs seconds rather than another pass over the full test
suite.

### Targets

Two different mechanisms carry a number, and they are easy to confuse:

- The **enforced floor** is `fail_under = 82` in [`pyproject.toml`](pyproject.toml), checked on the
  combined characterization-plus-unit dataset, alongside the per-file floors in
  `coverage-baseline.json`. This is what actually fails a run.
- The **codecov target** is 80% project coverage per flag, set in the monorepo's
  [`../../../codecov.yml`](../../../codecov.yml) for `TensileLite-Unit` and `TensileLite-CPP` along
  with every other library. No patch-coverage target is configured. Codecov's report is advisory here
  because the job that uploads it is not a required check.

The enforced floor has already passed codecov's 80%, and the per-file ratchet keeps it moving up.

Neither mechanism sets a target on the unit-only share, and neither one would notice if the
characterization-only count stopped falling. Both numbers can be fully satisfied by a codebase whose
Python is entirely pinned and barely verified. Setting an explicit target on the unit-only share, so
the migration has a gate and not just a dashboard, is on the [roadmap](#improvement-roadmap).

### Scope and exclusions

Coverage measurement is Python-focused, and measured on Linux only; Linux
and Windows are not tracked separately. The exclusions in
[`pyproject.toml`](pyproject.toml) cover test, build and packaging paths
rather than product modules. The kernel writers are sometimes described as uncovered exceptions, but
they are not: `KernelWriter.py`, `KernelWriterAssembly.py` and `SolutionStructs/Solution.py` all
carry active per-file floors in the seventies. The genuinely uncovered modules are elsewhere,
including `ExperimentalLibrary.py` at zero and much of `tensilelite/Components/`.

**C++ coverage** (`coverage-cpp`) counts `.cpp` files from three places: `tensilelite-host`
(`src/`, exported from `libtensilelite-host.so`), the client (`client/src/`, including the CPU
reference in `Reference.cpp`) and rocisa (`rocisa/rocisa/src/`, exported from `_rocisa.so`). Test
sources and `.hpp` headers are excluded, so templates and inline functions in headers are not
counted. The job log also prints a per-directory table with headers included; that table is
advisory and is not uploaded. The counts come from `tensilelite-tests` (`ctest`) and `rocisa/test`
(`pytest`). The GPU `-m common` suite is what drives most of the client, and it does not run under
coverage, which is why most of `client/src/` reads low.

**No enforced C++ coverage floor exists.** `codecov.yml` sets the same 80% target for
`TensileLite-CPP` as for the other flags (see [Targets](#targets)), but the job that uploads it is
not a required check. Enforcing it before the host-side code is linkable in isolation would produce a
number nobody could act on, for the reasons given under
[../TESTING.md#unit-testing-strategy](../TESTING.md#unit-testing-strategy) (the C++ client's own
structural blockers).

## Improvement Roadmap

TensileLite and hipBLASLt share one testing plan, because they are tightly coupled: TensileLite
generates the kernels hipBLASLt ships, and most of hipBLASLt's correctness signal exercises them. The
plan, including its testing philosophy, target test kinds, cadence contract, and workstreams, is in
[../TESTING.md#improvement-roadmap](../TESTING.md#improvement-roadmap).

The TensileLite items this section used to list are there now, each with its ticket and under the
workstream it serves: toolchain resolution and the move to TheRock CI under *Consolidate*, sharding
`tensilelite-common` under *Cadence*, and the `--strict-known-bugs` lane, the characterization-to-unit
migration, mutation testing, the linter, and type checking under *Keep it honest*.

The shared plan also proposes how kernel testing is divided across StinkyTofu, TensileLite, a kernel
corpus layer, and hipBLASLt; see
[Who tests what](../TESTING.md#who-tests-what). For TensileLite, the proposal narrows what its
hardware tests are for. TensileLite would own one question: given solution parameters, does it emit
the kernel those parameters describe? That is answered by its Python unit tests and by one small
hardware test per code-generation feature. Sweeps over the shapes of shipped kernels, which
`Tests/common` does in part today, would move to the corpus layer, which tests every shipped kernel
however it was generated.

## Known Risks and Gaps

Stated plainly, so none of these are a surprise at release time. This section covers TensileLite,
rocisa, and library-logic validation; hipBLASLt's own C++/client gaps are in
[../TESTING.md#known-risks-and-gaps](../TESTING.md#known-risks-and-gaps). On the Tracking column, see
the note there. As of October 2026 every row has a ticket. Each ticket tracks one shortcoming rather
than a strategy, and each one belongs to exactly one workstream in the shared plan at
[../TESTING.md#improvement-roadmap](../TESTING.md#improvement-roadmap). Math CI is being retired in favor of
TheRock CI, so the rows about Math CI's `preliminary` job point at the work to move TensileLite's
testing there (AIHPBLAS-3354) rather than at changes to Math CI itself.

### Coverage and verification

| Gap | Regression risk | Impact | Mitigation today | Tracking |
| --- | --- | --- | --- | --- |
| Enforced coverage counts characterization scaffolding as unit testing, overstating how much is verified | High | Medium | The split summary card reports the characterization-only share, but it gates nothing | AIHPBLAS-5041 |
| Mutation testing, the only evidence a golden would catch a regression, covers ten files and runs nowhere in CI | Medium | Medium | Manual `tox -e mutation-unit`, with an agent-assisted workflow for widening it. Treated as report-only | AIHPBLAS-3868 |

### CI visibility and gating

| Gap | Regression risk | Impact | Mitigation today | Tracking |
| --- | --- | --- | --- | --- |
| A pull request that touches only `shared/mxdatagenerator` gets no hipBLASLt Math CI jobs, so it never gets `preliminary`'s three-architecture GPU stage | Medium | Medium | Multi-Arch CI's native selector resolves `shared/mxdatagenerator` to `tensilelite` among others, so the unit/characterization tree runs there | AIHPBLAS-3354 |
| `preliminary` is dropped from hipBLASLt's gating list whenever a PR also touches rocroller, and a rocroller-only PR gets no hipBLASLt Math CI jobs at all, so a rocroller change gets no TensileLite functional testing from Math CI | High | High if hit | Multi-Arch CI's native selector selects hipBLASLt's own client suite for a rocroller-only change, exercising rocRoller-backed dispatch at runtime (see [How Multi-Arch CI decides whether TensileLite runs at all](#how-multi-arch-ci-decides-whether-tensilelite-runs-at-all)), but it does not select the `tensilelite` job. TensileLite's own Python unit/characterization suite has no coverage for this path | AIHPBLAS-3354 |
| As of the Aug-26 2026 reorder, `unit` runs before `common` in `preliminary`, so an unrelated unit-test failure prevents `common` from running on that PR leg. This already let a StreamK register-pool bug ([#11335](https://github.com/ROCm/rocm-libraries/pull/11335), fixed in [#11471](https://github.com/ROCm/rocm-libraries/pull/11471)) merge with no `common`-stage signal, two days after the reorder landed | High | High if hit | TheRock's separate gfx942 `tensilelite-common` job is independent of the unit job when selected. The gfx90a, gfx950 and gfx12 PR legs still depend on `preliminary`'s ordering | AIHPBLAS-3354 |
| Building a GPU family does not guarantee `Tests/common` coverage; the regular rocm-libraries presubmit does not select TheRock's `tensilelite-common` on gfx950 | Medium | High if hit | Jenkins runs `common` on gfx90a, gfx950 and gfx12 for relevant PRs, TheRock adds installed-artifact coverage on gfx942 when selected, and the separate gfx1250-strict workflow runs `common` on eligible changes | [#12491](https://github.com/ROCm/rocm-libraries/issues/12491) |
| Five lanes overlap on host tests, and three of them occupy a GPU runner even during those tests | Low | Low | Component CI gates the host suite on CPU. Keep the gated GPU roundtrips and `common` coverage separate from any decision to reduce host duplication | AIHPBLAS-3354 |
| A change only to the library logic YAML runs nothing in Math CI's `preliminary`, since the logic lives outside `tensilelite/`, and Math CI is configured outside this repository | Low | Medium | The logic-corpus component lane runs `TensileLogic --check-all` on the changed architectures and every `@needs_logic_corpus` test on any change under `Tensile/Logic/`, and gates through `Component CI Summary` | [ROCM-33834](https://amd-hub.atlassian.net/browse/ROCM-33834) |
| The `@needs_logic_corpus` tests (see [Logic-corpus consistency regression tests](#logic-corpus-consistency-regression-tests)) always skip in TheRock CI, because the installed tree does not ship the corpus | Low | Low | Every run prints `needs_logic_corpus: N ran, M skipped`, so the skip is visible; the cross-file checks run in `TensileLogic --check-all` and the chip-ID-arch lock walks the architecture registry, so neither depends on the corpus being present | [#14887](https://github.com/ROCm/rocm-libraries/issues/14887) |
| The regular Multi-Arch matrix builds gfx125X without running `Test tensilelite`; it therefore does not provide installed unit coverage there | Medium | Medium | The separate gfx1250-strict workflow runs `common`, and both the logic-corpus lane and the build-time `TensileLogic --check-all` still validate library logic | [#7481](https://github.com/ROCm/rocm-libraries/issues/7481) |
| The `--split-devices` configs under `Tests/common/dpx/gfx1250/`, including the only `OutputPeerD` one, run in no CI lane: they need a GPU in DPX mode, no CI runner has one, and the `dpx` hook skips them everywhere else | Medium | Medium | The configs under `Tests/common/comm/gfx950/` run the same client on two gfx950 HIP devices in Math CI's `preliminary` `comm` stage, covering the join, the shared placements and the MX scale redirect. gfx950 has no `OutputPeerD` kernels, so the peer-D store and its validation run only by hand on a DPX gfx1250 | AIHPBLAS-4625 |
| TheRock's `Test tensilelite` job runs a different part of the unit tree in each tier (the whole tree only in `comprehensive` and `full`): `quick` runs the host-only tests in [`test_categories.yaml`](test_categories.yaml) on eight pytest-xdist workers with `--dist=worksteal`, under a 15-minute step cap. `standard` runs only the GPU unit tests (marker `gpu`), and it, `comprehensive` and `full` stay on one worker, because those tests take no per-GPU lock. Several unit tests read the embedded metadata of every shipped custom kernel, some at collection time, so the job's wall time grows with each custom kernel added. The gfx950 rocRoller kernels carry about 13k lines of metadata each, and adding 69 of them took the job from 11 to 14 minutes to 17 to 21 minutes | Medium | Medium | Metadata is parsed with libyaml (`CSafeLoader`). `readCustomKernelConfig` parses only the `custom.config` entry, and `getCustomKernelConfig` parses the whole block (for `amdhsa.kernels`) only for a kernel without an explicit `CustomKernel` block. With the in-process `ParallelMap` calls, shared toolchain objects and eight `worksteal` workers, one run of the unit tests on a gfx942 host pinned to 25 CPUs took 126 s, against 653 s serial on the commit before that work | [#14049](https://github.com/ROCm/rocm-libraries/issues/14049) |

### Known bugs and flaky tests

| Gap | Regression risk | Impact | Mitigation today | Tracking |
| --- | --- | --- | --- | --- |
| A stale `TensileLogic` known-bugs entry only warns in the build, which leaves `--strict-known-bugs` off; and an orphaned entry, whose `solution_name` matches nothing, is ignored everywhere | Low | Low | The logic-corpus lane runs with `--strict-known-bugs`, so a stale entry fails the pull request that touched that logic; the build still reports stale entries as warnings | AIHPBLAS-4196 |
| The library logic gate has no check name, no test report, and cannot be run in isolation by CI | Low | Medium | It runs on every kernel-generating build including local ones, which gives it good reach | AIHPBLAS-4196 |
| The library logic gate checks matrix instructions, work-group shapes, and the XCC work-group mapping, but does not run derived-parameter assignment (`Solution.assignDerivedParameters`), so a logic entry that fails there still passes the gate | Medium | Medium | Such an entry fails later in the build, during code generation, rather than at the gate | AIHPBLAS-3575 |

### Static analysis and type checking

| Gap | Regression risk | Impact | Mitigation today | Tracking |
| --- | --- | --- | --- | --- |
| Python linting is configured (`tox -e lint`) but no CI job runs it, and `ignore = E, W` narrows it to pyflakes | Medium | Low | `black` is enforced through `pre-commit`; pyflakes-class bugs are otherwise caught in review | AIHPBLAS-5037 |
| No type checking on TensileLite, despite type hints being a documented style rule | Medium | Medium | None. A large dynamically typed code generator with no type verification | AIHPBLAS-5038 |
