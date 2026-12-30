# Lane: test breadth (`TESTB`)

Map the behavior the change adds or alters to the tests that exercise it, and report the gaps.

## Method

1. List each behavior the diff introduces or changes: new op or attribute, branch, data type, layout, error, config knob, arch path.
2. For each, find the tests at `$HEAD` that reach it (`git -C "$CLONE" grep` the symbol, follow the fixture, read the bundle and
   sweep JSON). Record test name and tier.
3. Report every behavior with no reaching test, and every dimension below that the change claims but tests do not cover.
4. For each behavior with no reaching test, record whether the PR provides a safe-default flag (default OFF; cite the option) or a
   written waiver (cite where). A flag satisfies M2 only as `M2: WAIVED(W-FLAG)` with a tracker ([../policy.md](../policy.md)
   *M-rules*), never `PASS`, and never satisfies the *Execution state* dimension below (`W-FLAG` cannot waive execution-state
   coverage, [../policy.md](../policy.md) *Review rules*). Give the `M2:` line ([../findings.md](../findings.md) *Lane report*). New functionality with none of the three is `BLOCKING` ([../policy.md](../policy.md) *M-rules*).

## Dimensions

- Data types, including compute type and mixed precision.
- Layouts and strides: packed, NHWC/NCHW, non-contiguous, broadcast, zero-size, size one.
- Shapes: boundaries of every tiling, alignment and workspace threshold the code checks.
- Attribute combinations the code branches on, and their defaults.
- Observability and reporting flags: when code branches on a logging, diagnostic or output-reporting flag (such as
  `--gtest_output`), a test verifies consistent exit status and behavior both with and without the flag.
- Negative cases: invalid inputs rejected with the right status; unsupported cases declined by applicability, not mis-executed.
- Architectures: each arch the change touches has a test that executes there ([../policy.md](../policy.md) *Review rules*, green
  is not coverage).
- **Execution state.** For each engine that reports `SUPPORTS_GRAPH_CAPTURE`, a test exists for each case below
  ([../policy.md](../policy.md) *Review rules*, execution state). The tier depends on what the change touches. When the change
  adds the note, or touches the engine's execute, build or destroy path or its capture-relevant restore path, each missing case
  is its own `test-gap` at `IMPORTANT`. When the change touches the engine only elsewhere (matcher, descriptor fields other than
  the note, tests, docs), its missing cases are one `test-gap` per review, listing them, at `SUGGESTION`. For an engine the
  change does not touch, missing cases are pre-existing: `FUTURE WORK` at most ([common.md](common.md) *Rules*). A capture made
  after an eager verified run of the same plan is warm-capture evidence only and covers none of the first-execute cases.
  - A first-execute capture (the plan's first `execute()` runs inside the capture, with no eager run before it), once per
    capture mode: Global, ThreadLocal and Relaxed are three cases.
  - A first-execute capture of a deserialized (restored) plan.
  - A plan build or destroy on a second thread while a Global capture is open.
  - For a process-lifetime or grow-only structure on the execute path (a cache, table or pool that only grows), a fresh-process
    test on each side of its capacity.
  - A new shape or a larger batch executed after a capture of the same engine.
  - Execution and capture on a non-default stream.
  - Concurrent replay with independent handles and workspaces. Replay that shares one handle is prevented in code or
    documented; a shared-handle replay that is neither is a gap.
- Support claims: a new bundle for an engine and arch the change claims has a claim in its sidecar (`<bundle>.support.json`, or
  `support.json` for a sweep), so a regression fails instead of skipping (`dnn-providers/integration-tests/docs/file-formats.md` §
  "Support-claim sidecars", `dnn-providers/integration-tests/docs/adding-tests.md` § "Updating support claims", `dnn-providers/integration-tests/docs/support-claim-enforcement.md`).
- Tiers: new cases land in the tier CI runs for the PR (`standard` runs on every PR), not only `full` or `comprehensive`. What a case
  costs in its tier, and whether it belongs in a cheaper one, is `TIER`'s: hand placement to it. `quick` keeps at most one basic test per feature, so a behavior's PR coverage is `standard`.
- Python and C++ entry points both, when the change is visible through both (Python tests:
  `projects/hipdnn/python/frontend_wheel_package/tests`).

"Covered" is a claim that needs a test name. A gap is a `test-gap` finding. Give the mutation that would demonstrate it, the file
it applies to, and the suite or selection that must pass unmutated (derive the selection yourself: the test target and the gtest filter or ctest regex where the
behavior belongs; verifiers may reuse the mapping `RUN` records from changed files to tests).
