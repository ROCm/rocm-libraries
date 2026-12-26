> **Interim document — work in progress.** This describes current plans and open questions. It will be revised or replaced as decisions are made.

# Testing notes

The decided [testing strategy](../testing-strategy.md) holds the test rules, prerequisite tests, allowed skips,
tiers and budgets, where each tier runs, and each layer's oracle; it wins where this page differs. This page holds
the testing plans not yet decided: what each part must prove, references by kernel family, keeping CI green, and the
work still needed. The day-to-day mechanics (labels, `jitkc-tools run`, resource budgets, tolerances) are in
[`kb/policy/testing.md`](../../kb/policy/testing.md) and [`kb/policy/tolerances.md`](../../kb/policy/tolerances.md).

## Principles

- **Test each part on its own terms.** The compiler, the standard library and each kernel make different
  promises, so they have separate suites. An integration test never stands in for a missing unit test.
- **Every kernel has an independent reference.** Ground truth comes only from comparing a GPU result with a
  reference that does not share the kernel's code: a CPU reference in high precision, or a GPU reference
  that is itself checked against a CPU reference on small sizes. Agreement between two variants, or with
  an earlier binary, is a useful regression check, but it does not prove correctness.
- **Tests live with what they test.** A kernel's problem sizes, reference, tolerances and budgets live in
  the kernel's directory. Adding a kernel never means editing a shared test list.
- **Tiers trade depth for time.** The same tests run at different depths, in the repository's tiers
  ([testing strategy](../testing-strategy.md#tiers-and-budgets)).
- **CPU and GPU are separate axes.** Everything that can be checked without a GPU is, so it runs on any
  machine. GPU tests run on each hardware family the project supports.
- **Registered means run.** A test that is built but selected by no tier is a defect.
- **Every test must earn its cost.** See below.

## The value of a test

Writing a test costs little, especially with agents doing the writing. Running it costs time in every
tier it joins, and maintaining it costs attention every time the code it covers changes. A suite that
grows without limit becomes slow, flaky and ignored. So a test is added only when it pays for itself.

- **Name the defect.** Each test states the class of defect it catches that no cheaper test already
  catches. "More coverage" is not a defect class.
- **Cover code paths, not combinations.** A kernel's variants matter only where they generate different
  code. Pick problems and knob values that reach each distinct path (tails, unrolled and rolled loops, each
  instruction family, each data type), not the Cartesian product of every knob and shape.
- **Do not run the same binary twice.** Variants that compile to identical code objects need one numeric
  run. The content key and code-object digest make this check free.
- **Share instead of copy.** Problem sets and references belong to a kernel family (below), not to each
  kernel. A new kernel in a family inherits them and adds only what is specific to it.
- **Spend each tier's time budget deliberately.** A test that does not fit its tier's budget moves to a
  deeper tier or is cut, never quietly lengthening the tier.
- **Remove what does not pay.** A test that duplicates another's coverage, or that cannot fail because of
  how the code is built, is deleted. Runtime and failure history per test are recorded so this can be
  judged on evidence.

## References by kernel family

References are shared at the level of the operation, not written per kernel. One convolution reference
covers every convolution kernel (direct, implicit GEMM, Winograd, depthwise, any layout); one attention
reference covers every attention kernel; and so on for GEMM, normalization, pointwise and reductions. A
family also shares its problem sets for each tier and its edge-case generators.

hipDNN already maintains both kinds of reference for most of these operations. jitKC copies them
instead of writing its own, and takes no dependency on hipDNN, because hipDNN builds on jitKC and not
the other way round. The references copied:

- **CPU references** in hipDNN's test SDK: convolution, matrix multiply, scaled dot-product attention
  (including ragged), RMSNorm, layer norm, batch norm, reductions, pointwise, block-scale quantize and
  dequantize, mixture-of-experts grouped matrix multiply, and resampling.
- **GPU references** in hipDNN's integration tests: simple kernels compiled at run time, with a graph
  executor and on-device comparison, for shapes where the CPU reference is too slow.

Each copy records the hipDNN commit it came from, so it can be compared with the original and updated
deliberately. Only families hipDNN does not cover get references written from scratch, under the kernel
family's directory. Moving the references to a shared library that both projects use is a possible later
step.

## Structure

### 1. Compiler

What it must prove: the compiler accepts exactly the valid programs, generates correct code for every
construct on every target, fails cleanly on everything else, and is deterministic.

The compiler's tests live in `tests/` and use only jitKC's own test kernels (`tests/kernels/` and the
kernels beside each suite), so they pass with no kernel tree present.

| Suite | Needs | What it covers |
|---|---|---|
| Unit | CPU | Individual components: descriptor parsing and validation, the expression evaluator, the BIR builder and verifier, the intrinsic and target tables, content-key computation, the worker protocol, artifact serialization |
| Language | CPU | Every `jitkc.*` construct compiles on every target that supports it and is refused with a diagnostic where it is not. Checks on the generated IR or ISA where the exact form matters |
| Conformance | GPU | Every operation × type, every conversion pair, every atomic × scope, and every control-flow form, executed in small kernels and compared with a CPU computation, on each hardware family |
| Diagnostics | CPU | Each error names the right source line and failure class |
| Robustness | CPU | Fuzzing, compile-time budgets, malformed inputs, worker crashes, hangs and memory exhaustion |
| Determinism | CPU | Identical inputs give identical bytes across processes, threads and builds |
| C API | CPU and GPU | Every public function, including argument packing and launch geometry (CPU) and `jitkcLaunch` on caller streams and graph capture (GPU) |

### 2. Standard library

What it must prove: each module does what its header promises, on every target and data type it claims.

Its tests live in `tests/std/`, with self-test kernels there and the block-level test kernels in `tests/kernels/`.

| Suite | Needs | What it covers |
|---|---|---|
| Compile matrix | CPU | Every module × every target × every data type it claims compiles. Every combination it does not claim is refused cleanly |
| Self-tests | GPU | Each module's behaviour checked against a CPU reference, at both wave sizes, on each hardware family |
| Contract | CPU | A module's public functions and their behaviour do not change without a version change |
| Byte identity | CPU | A change to a module leaves the code objects of kernels that use it unchanged, unless the change says otherwise |

### 3. Kernels

What it must prove: each kernel computes the right answer for every variant and problem it accepts, never
claims a problem it cannot run, and stays within its resource budget.

Kernel tests live in the kernel trees, with the libraries that ship the kernels, never in jitKC: a family's in
`<tree>/<family>/tests/`. Each tree also runs the shared tools on its own kernels (resource budgets, determinism,
`jitkc-tools run` dry runs and reference runs, its layout check) under a label of its own. jitKC's kernel tree
example, `tests/kernel_tree` (label `kernel_tree`), shows the registration on jitKC's test kernels.

Each kernel family directory (for example `<tree>/conv/`) holds what its kernels share:

- the binding to the family's reference;
- problem sets for each tier;
- edge-case generators.

Each kernel directory holds what is its own:

- the descriptor and kernel source;
- a test file with:
  - any extra problems specific to the kernel;
  - the tolerances and resource budgets;
- recorded codegen statistics, for the change report.

A generic runner reads these and runs the kernel. A per-kernel C++ test is needed only for behaviour the
runner cannot express.

| Suite | Needs | What it covers |
|---|---|---|
| Applicability | CPU | Every descriptor field that limits applicability declines a problem that violates it (one test per field, each checked by mutation) |
| Compile | CPU | Every catalog variant compiles on every target the kernel claims; resources stay within budget |
| Reference | GPU | Results match the reference within tolerance, including edge shapes (tails, minimum and maximum sizes, unaligned strides) and special values (NaN, infinity, denormals) |
| Fusion | GPU | Fused kernels match the reference applied to the fused graph |
| Budgets | CPU | Stated resource properties hold (no scratch, no spills, or the kernel's own limits with their reasons). Changes in resources and instruction counts are reported for review, never failed |
| Byte identity on request | CPU | A change that claims to leave code generation alone (a refactor, a standard-library cleanup) produces identical code objects |
| Performance | GPU | Timed against a recorded baseline and the hardware roofline. A separate tier, not a correctness gate |

### 4. Integrations

| Suite | Needs | What it covers |
|---|---|---|
| hipDNN | CPU and GPU | Generated descriptor sets load; graphs reach the right engines; hipDNN's test bundles pass for every engine that uses jitKC kernels; prebuilt catalogs load and run |
| Python (planned) | CPU and GPU | The Python API, and framework operators compared with the framework's own reference |
| Packaging | CPU | A clean install builds and compiles a kernel with no source tree present; CMake integration rebuilds only what changed |

## Keeping CI green

Another kernel project in this repository spent months with red CI. Its test history over five months shows
which causes matter most: tier time budgets, goldens tied to incidental output, two changes that pass
separately but fail together, toolchain updates, and tests that were registered but never run. The usual
response was to re-run until green, which hid the causes. jitKC's design already removes some
causes: there is no textual IR and no code-object manager, compiles run in a supervised worker, and there
is no Python in the compile path. The rules below address the rest.

- **No snapshot gates.** Exact-match checks of compiler output (hashes of IR or ISA, recorded register
  and instruction counts) are never pass/fail tests. They detect that output changed, not that it is
  wrong, so almost every failure is an intended change, and people learn to re-record without looking.
  That project's hash goldens caused well over a hundred red runs this way. What each concern uses
  instead:
  - correctness: references;
  - performance: timed runs against baselines and the roofline;
  - resources: budgets, hand-written statements of what a kernel must keep, each with its reason;
  - "this change does not alter code generation": a byte-identity comparison that the change asks for.

  Recorded codegen statistics remain as a report, so reviewers see what a change did, but they never fail.
- **Toolchain changes are their own change.** A compiler update is a separate change that shows the
  codegen report and justifies every budget it moves. It never arrives as an unexplained failure in someone
  else's change.
- **A canary lane runs the next compiler.** A nightly, non-blocking lane builds and tests against the
  newest toolchain, so LLVM changes, including changed intrinsic signatures, are seen before they are
  adopted.
- **Changes land against the current base.** jitKC paths use a merge queue or require an up-to-date
  base, so two changes that pass separately cannot break the main branch together.
- **Tier budgets hold on the slowest runner.**
  - Budgets are measured on the slowest supported runner.
  - A tier fails when it uses more than 70% of its CI step.
  - Each test's own time limit is at least three times its recorded 95th-percentile runtime.
  - Work that grows with the size of a catalog belongs in the full tier.
- **Nothing passes by doing nothing.** A required test fails if it skips, selects no cases or makes no
  comparisons. A missing required tool fails the lane; it does not turn tests into skips. A tolerance must
  be small relative to the reference values, or the check proves nothing.
- **Every change runs every CPU test.** One host lane runs all `nogpu` tests for every target, whatever
  GPU families a change's CI selects.
- **Know what each test exercises.** Each test declares whether it runs from the source tree or from the
  installed package. The CI of record runs the installed package.
- **Flakes are tracked, not re-run away.**
  - Runtime and failure history are recorded per test.
  - A failure that passes when re-run in the same job is labelled flaky.
  - A quarantined test has an owner and an expiry date.
  - Skipping a test to unblock a merge is not allowed.
- **A hung GPU runtime is its own outcome.** GPU tests run under a watchdog, so a runtime hang is reported
  as a hang, not as a kernel failure.
- **Timestamps are set, not waited for.** Build tests that depend on file times set those times
  explicitly. A `sleep` before `touch` breaks on machines whose clock steps backwards.

## Work needed

Each item has a size (S, M or L). The [plan](plan.md) schedules them in its longer-term phases. Tier labels,
prerequisites, CI placement and gate hygiene are in the [testing strategy](../testing-strategy.md).

1. **Compiler unit tests (M).** A unit-test target linking the compiler's internal libraries. It covers the
   descriptor, expressions, BIR verifier, tables, content key, protocol and serialization.
2. **Compiler conformance suite (M).** Generated small kernels for every operation × type, conversion pair,
   atomic × scope and control-flow form. Each runs against a CPU computation on every hardware family.
   This is also the regression net for the [completeness work](plan.md#longer-term).
3. **Standard-library compile matrix (S) and self-test coverage (M).** Every module × target × data type
   it claims. Every module gets a GPU self-test with a CPU reference.
4. **Generic kernel test runner (M).** One runner that reads the family's reference binding and problem
   sets and the kernel's own test file (extra problems, tolerances, budgets), and runs compile,
   applicability, reference and fusion checks. It runs each distinct code object once.
   - Move the problem sizes and references out of the per-kernel C++ files into each kernel's directory.
   - Keep a C++ test only where the runner cannot express the check.
   - Every kernel must have a test file to merge.
5. **Family references and problem sets (M to L).** Copy hipDNN's CPU and GPU references for each kernel
   family they cover, recording the source commit, and write family problem sets for each tier. Start with
   the families that hipDNN ships: convolution, normalization and attention.
6. **Edge cases and special values (M).** Standard problem generators for tails, minimum and maximum sizes,
   unaligned strides, and NaN, infinity and denormal inputs. Every kernel's standard set uses them.
7. **GPU references for large problems (S to M).** Use hipDNN's GPU references where a CPU reference is
   too slow for the standard and later tiers. Write new ones only for families hipDNN lacks, each checked
   against the CPU reference on small sizes.
8. **hipDNN in the test suite (M).** Run hipDNN's quick bundles in the standard tier and its full bundles in
    the full tier, against a plugin built from the same tree.
9. **Hardware lanes (M).** A standing GPU lane for each supported family, running the comprehensive tier
    nightly. The quick and standard tiers keep running on whatever GPU the developer has.
10. **Performance tier (M).** Timed runs against recorded baselines and the hardware roofline, kept out of
    the correctness tiers. Report attained versus attainable throughput, not only speed-ups.
11. **Test value review (S, then ongoing).** Record runtime and failure history per test. Cut tests that
    duplicate others' coverage, and collapse variant × shape products to the distinct code paths they
    reach.
12. **Codegen report in review (S).** Publish the codegen change report on each change, and take the
    toolchain identity from the compile worker instead of the toolchain on the path. Turn any recorded
    value that matters into a budget with a reason.
13. **Canary lane against the next compiler (M).** Nightly and non-blocking. The generated intrinsic table
    also checks each intrinsic's signature, so a changed signature is caught when the table is generated.
14. **Windows (M).** Paths over 260 characters and text encoding outside Python.
15. **Python tests (when the Python layer exists).** API unit tests, and operator tests against the
    framework's reference.
