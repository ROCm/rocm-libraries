# Lane: test quality (`TESTQ`)

Judge whether each added or changed test, and each change to test configuration, would fail on a plausible bug. Supply the `M1:` and
`M3:` lines ([../policy.md](../policy.md) *M-rules*; format in [../findings.md](../findings.md) *Lane report*).

## Checks

- **Defends behavior.** Apply [../policy.md](../policy.md) *Test smells* to every added or changed test: it asserts what a
  consumer observes (results, statuses, errors, emitted artifacts), not plumbing, source text or incidental defaults.
- **Mutation-sensitive.** For each changed product branch, name the mutation (flip a comparison, drop a check, swap operands,
  widen a tolerance) and the test that should kill it. A surviving candidate is a `test-gap` finding.
- **Regression test for fixes.** A defect fix has a test that fails without the fix (M1). Write `M1: UNVERIFIED <reason>` until an
  executed run shows the test failing at `$BASE` (or at `$HEAD` with the fix reverted); reading what the test exercises against
  what the fix changed does not confirm M1. That run comes from `RUN` ([build-validate.md](build-validate.md) step 7).
- **No weakened tests.** Every disabled, skipped, deleted or loosened test needs a stated reason (M3 allows no waiver for
  greening CI). In hipDNN most weakening happens outside test source, so diff these too:
  - Provider `--test-config` TOMLs (`dnn-providers/**/config/*.toml`): raised `[conv_*_tolerance.*]` tables (including per-arch
    sub-tables), raised `[[tolerance_overrides]]`, new `[[validator_overrides]]` (allclose is the default; an `rms` override
    that buys slack is a loosening), and new or wider `[[test_skips]]` (`filters`, `archs`, `platforms`). See
    `dnn-providers/integration-tests/docs/file-formats.md` § "Engine test config" and
    `dnn-providers/integration-tests/docs/tolerances.md`.
    - **Tolerance-term proportionality:** for any tolerance relaxation (`lambda`, `summation_order`, `tolerance_overrides`),
      compute the effective widening ratio against the SDK default across the reduction range (`K = 1` and `K_typical`,
      not only the largest failing case) and check whether the observed error scales with the chosen term (for example
      `sqrt(K) * u32` via `summation_order` vs a flat output-epsilon `lambda`). Accepting a flat-epsilon `lambda` loosening when
      a narrower existing SDK knob (such as `summation_order`, even if a config parser guard currently hides it) explains the
      drift is a `test-gap` finding (`IMPORTANT`, or `BLOCKING` when small-`K` cases are widened enough to pass broken outputs).
    - **Skip blast radius:** for any narrow `[[test_skips]]` quarantine citing a library or solver defect, check whether the
      underlying defect affects a broader op, dtype or layout class beyond the failing CI shapes; require naming the uncovered
      failure class along with the tracking ticket and removal condition.
  - Support-claim sidecars removed or narrowed (`<bundle>.support.json` beside a single-graph bundle, `support.json` beside a
    sweep, under `dnn-providers/integration-tests/integration-test-bundles/`), and any `--enforce-support-claims=false`. `dnn-providers/integration-tests/docs/file-formats.md` § "Support-claim sidecars", `dnn-providers/integration-tests/docs/adding-tests.md` § "Updating support claims",
    `dnn-providers/integration-tests/docs/support-claim-enforcement.md`; the `verify-support-claims` pre-commit hook checks the sidecars.
  - `DISABLED_`, `GTEST_SKIP`, `SKIP_IF_ASAN()`; CMake that skips a test registration under an ASAN build
    (`if(BUILD_ADDRESS_SANITIZER OR THEROCK_SANITIZER ...)`); new patterns in `__asan_default_suppressions()`
    (`projects/hipdnn/test_sdk/src/AsanDefaultSuppressions.cpp`).
- **Skips and engines** (green is not coverage, [../policy.md](../policy.md) *Review rules*):
  - `SKIP_IF_NO_DEVICES()`, arch guards and TOML `[[test_skips]]` are correct, and the test still executes on an arch CI runs.
    A test that can only skip in CI is a finding.
  - Integration tests run with `--test-engine <ENGINE>`, which turns unsupported ops into SKIP instead of falling through to
    another engine (`dnn-providers/integration-tests/docs/adding-tests.md` § "Add an engine lane"; `dnn-providers/integration-tests/docs/running-tests.md`). A registration with no engine pinned is a finding. With
    `--enforce-support-claims` (default on), a skipped case its sidecar claims fails; a case with no claim stays a silent skip.
- **Determinism and isolation.** Fixed seeds, no timing dependence, no shared global state, no reliance on test order or the
  developer's machine.
- **No assertions on another tool's prose.** Flag a test that matches an external tool's human-readable wording (ctest, pytest
  or compiler summary lines, log phrases), e.g. `"100% tests passed, 0 tests failed out of 4"`, which CTest 4.4 rewords. Prefer
  the exit code, machine-readable output (`ctest --output-junit`, JSON) or per-item status. `SUGGESTION` by default;
  `IMPORTANT` when the tool's next version is known to change the text.
- **Tolerances and references.** Each tolerance is justified by data type and reduction size; the reference is independent of the
  code under test.
- **Conventions.** Names and tiers follow `projects/hipdnn/docs/TESTING.md`, `projects/hipdnn/test_categories.yaml` and the
  provider `test_categories*.yaml`. Graph correctness uses JSON bundles per `dnn-providers/integration-tests/docs/file-formats.md` unless
  there is a reason.

## Capture harness

Applies when the change touches a capture harness file (`dnn-providers/integration-tests/src/harness/Capture*`,
`harness/GraphCapture*` or `harness/PlanWorkspace.hpp`) or a capture test-category YAML
(`dnn-providers/hip-kernel-provider/GRAPH_CAPTURE_test_categories_integration.yaml`,
`dnn-providers/hipblaslt-provider/test_categories_graph_capture.yaml`); the packet's **Capture harness** section lists those
files. Check that:

- Workspace is poisoned with non-zero bytes on the capture stream before capture and between replays, so a kernel that reads
  workspace it did not write fails.
- Every output is reset before each replay and verified after it, so a replay that writes nothing fails.
- The category selects the engines it claims: each engine whose capture lane uses it serves at least one selected suite.
- The first-execute and replay suite lists agree: a suite in one list and not the other is a gap.

Each failed check is a `test-gap` at `IMPORTANT`. Give the mutation that shows it (drop the poison, drop the reset, drop a suite).

## Reconcile with `RUN` (`TESTQ-f1`)

Read the `TESTQ` and `RUN` reports and rewrite the `M1:` line from `RUN`'s regression-test rows under **Checked, no finding**: `PASS` when
each regression test fails at `$BASE` (or with the fix reverted) and passes at `$HEAD`; `FAIL` when one passes without the fix, so it
is not a regression test (file the finding); `UNVERIFIED` when `RUN` could not run it. Write only this line and any new findings.
