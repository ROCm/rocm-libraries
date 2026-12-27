# Lane: test breadth (`TESTB`)

Map the behavior the change adds or alters to the tests that exercise it, and report the gaps.

## Method

1. List each behavior the diff introduces or changes: new solver, primitive or API entry point, `IsApplicable` branch, data type,
   layout, error, environment variable, find or database path, arch path.
2. For each, find the tests at `$HEAD` that reach it (`git -C "$CLONE" grep` the symbol and the solver's `SolverDbId` under
   `projects/miopen/test/`, follow the fixture and its parameter lists). Record the full test name, its declared instantiation
   prefix (`Quick*` includes variants such as `QuickNhwc`) and its effective tier after applying `test_categories.yaml` positive
   patterns, global and OS excludes, and the matching `exclude_gpu_*` list. A prefix alone does not establish coverage.
3. Report every behavior with no reaching test, and every dimension below that the change claims but tests do not cover.
4. For each behavior with no reaching test, record whether the PR provides a safe-default flag (default OFF; cite the option or
   environment variable) or a written waiver (cite where). A flag satisfies M2 only as `M2: WAIVED(W-FLAG)` with a tracker
   ([../policy.md](../policy.md) *M-rules*), never `PASS`. Give the `M2:` line ([../findings.md](../findings.md) *Lane report*).
   New functionality with none of the three is `BLOCKING` ([../policy.md](../policy.md) *M-rules*).
5. Classify every test added or moved under a `Quick*` prefix. A clearly fast, bounded, host-only `CPU_*` unit test that uses no
   device and compiles no kernel may pass with no author question when its added cases preserve the unsharded five-minute quick
   budget. Add a **Needs human decision** question for every GPU test, device-using or kernel-compiling test, multi-case sweep,
   unbounded or unmeasured addition, or addition that threatens that budget. Options are `Quick`, `Standard`, `Comprehensive` and
   `Full`; recommend one from the effective YAML selection, test class, case count, runtime and projected tier total.
   `Quick*` is minimal fast feedback, not a synonym for "new test"; ordinary PR regressions normally start at `Standard`, broad
   nightly matrices at `Comprehensive`, and expensive/exhaustive cases at `Full`. The question remains open only until the PR body
   or an existing open thread supplies a supported placement rationale. If the placement demonstrably misses required presubmit
   coverage or exceeds its budget, file a finding as well as the question.

## Dimensions

- Data types, including compute type, mixed precision, FP8 and BF16, and int8 where the primitive supports them.
- Layouts and strides: NCHW, NHWC, NCDHW, NDHWC, packed and non-packed, groups and depthwise, zero-size, size one.
- Shapes: boundaries of every tiling, alignment, 32-bit index and workspace threshold the solver checks in `IsApplicable`.
- Directions: forward, backward data and backward weights, each a separate solver path in convolution.
- Attribute combinations the code branches on (stride, dilation, padding, alpha/beta, activation mode), and their defaults.
- Negative cases: invalid inputs rejected with the right `miopenStatus_t`; unsupported problems declined by `IsApplicable`, not
  mis-executed. A test that a solver is *not* applicable is as important as one that it is.
- Tuning: a tunable solver's search space has a test that a non-default perf config runs and verifies, not only the default.
- Find modes: normal find, immediate mode and the find-db fast path when the change touches selection.
- Architectures: each arch the change touches has a test that executes there ([../policy.md](../policy.md) *Review rules*, green
  is not coverage).
- Tiers: new cases land in the first effective tier their purpose and runtime justify, after every YAML exclusion. Apply the
  gated `Quick*` author question in step 5; behavior that must gate an ordinary PR is selected by `standard`, not only
  `comprehensive` or `full`.
- Entry points: the C API and MIOpenDriver both, when the change is visible through both (`GPU_MIOpenDriver*` tests), and the
  hipDNN MIOpen provider when the change alters an entry point it calls.

"Covered" is a claim that needs a test name. A gap is a `test-gap` finding. Give the mutation that would demonstrate it, the file
it applies to, and the suite or selection that must pass unmutated (derive the selection yourself: `miopen_gtest` with a
`--gtest_filter` where the behavior belongs, or a `ctest -R` regex; verifiers may reuse the mapping `RUN` records from changed
files to tests).
