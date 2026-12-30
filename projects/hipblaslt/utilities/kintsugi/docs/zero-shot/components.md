# Zero-shot components

The zero-shot modules are in `advisor/zeroshot/` under the Kintsugi package root,
`projects/hipblaslt/utilities/kintsugi/`. For the build sequence and terminology, see
[Zero-shot library builds](overview.md). [API reference](../api-reference.md) explains how to
build the generated reference, which lists each module's functions, classes, and options.

## Enumeration and coverage

Kintsugi identifies the problem types, request forms, and MX cases that an architecture supports.
For each one in the job's scope, it checks that the job built a library.

- [coverage.py](../../advisor/zeroshot/coverage.py) enumerates candidate
  [problem types](problem-types.md) and layouts, assigns a verdict to each, and probes
  [request forms](request-forms.md). The module, which also has a command-line interface, loads a
  job and runs the problem-type [coverage check](coverage-check.md).
- [axes.py](../../advisor/zeroshot/axes.py) classifies every key of TensileLite's `ProblemType`
  and records the evidence for each classification. It specifies what callers can request through
  the hipBLASLt API and defines the value domains, request forms, and form labels. The coverage
  check uses the header check in `axes.py`.
- [mx.py](../../advisor/zeroshot/mx.py) contains the [catalog of MX cases](mx-cases.md) and the
  kernel rules for MX block scaling and for 4-bit and 6-bit inputs. It reports one verdict per
  stage and generates the library's build plan. The module also runs the MX artifact check and
  has a command-line interface. Its copy of the hipBLASLt API tables is in `mx_api.json`.
- [discovery.py](../../advisor/zeroshot/discovery.py) runs the probes in worker processes and
  records the cost of each enumeration. Concurrent requests for the same architecture share a
  single enumeration.
- [support.py](../../advisor/zeroshot/support.py) builds the job's support table (`support_matrix`
  in the job record). For each data type and transpose, the table reports whether the job built a
  library and, if so, whether the selection check passed. If the job built no library for that
  combination, the table shows whether the build failed, the library was not requested, or the
  combination is not supported. It also lists kernel counts and MX cases. The client and the
  driver command print the table as the final job summary. To print the table for a job on disk,
  run `support.py` from the command line.

## Legality and the search space

For each problem type, Kintsugi determines which kernels are legal and which parameters to vary
in the search.

- For [legality checks](legality.md), [oracle.py](../../advisor/zeroshot/oracle.py) uses
  TensileLite to derive a `Solution` from a parameter set and generate the kernel's code in
  process. The coverage probes also assemble that code. The module builds problem types, writes
  logic files with the architecture's `DeviceNames`, and runs the build's own logic file check.
- [genes.py](../../advisor/zeroshot/genes.py) classifies each parameter in TensileLite's catalog
  as [searched, pinned, or excluded](kernel-space.md). It also defines the blind rule and the pin
  audit, and it has a command-line interface. The module builds the target's search space with
  the following components.
  - Parameter domains
  - Moves
  - Starting kernels
  - Feature probe
  - Record
- [floor.py](../../advisor/zeroshot/floor.py) computes the library's
  [size-domain floor](size-domain-floor.md), the weakest constraints that its kernels impose on
  problem sizes. To compute the floor, the module queries the generator about the narrowest
  reads, the shallowest loop, the smallest macro tiles, and the buffer loads and stores. Kintsugi
  excludes a size from the domain if every floor kernel rejects it.
- [always_on.py](../../advisor/zeroshot/always_on.py) parses the
  [required settings](required-settings.md) and pins the required kernel parameters. After
  selection, it attaches the required epilogue features. It also surveys the epilogue patterns
  of shipped libraries.

## Synthesis of one library

Each synthesis builds one library for one architecture, problem type, and layout.

- [synth.py](../../advisor/zeroshot/synth.py) runs the following stages of a synthesis, from
  probing the epilogue to writing the file.
  - Mode
  - Search space
  - Sizes
  - Starting kernels
  - MAP-Elites
  - Shortlist
  - Selection
  - Round loop
  - Write
- [shapes.py](../../advisor/zeroshot/shapes.py) draws
  [Sobol and Halton samples](shape-sampling.md) in log space and adds boundary strata. It labels
  the regimes and removes duplicate and excluded sizes.
- For a given problem size, [scoring.py](../../advisor/zeroshot/scoring.py) reproduces the
  hipBLASLt runtime's [Origami ranking](scoring.md) of the library's kernels. It applies the
  selection filter and determines which kernel the runtime would choose. The module also builds
  the loader record that the scorer reads, and it probes the native scorer module.
- [launch.py](../../advisor/zeroshot/launch.py) applies the host's launch-grid task predicate
  during the [dispatch replay](dispatch-replay.md), under the handle's summation-order policy.
- [select.py](../../advisor/zeroshot/select.py) bases [library selection](selection.md) on
  throughput loss. It implements Saturate, refinement, minimum cover, and the online bound. For
  the final set, it computes [statistics](statistics.md) and determines whether the set passes
  the [selection check](selection-check.md).

## Job execution

A job is a batch of libraries that are built with a shared CPU budget.

- [driver.py](../../advisor/zeroshot/driver.py) runs the job and provides the build's
  command-line interface. It identifies the supported problem types and manages a process pool
  with a read guard for each worker. If a file-read audit fails, the driver withdraws the
  libraries. It also runs the problem-type coverage check and writes the
  [job record](publishing.md).
- [budget.py](../../advisor/zeroshot/budget.py) detects the available CPUs and manages the
  [CPU slots](workers-and-budget.md) that builds share. It controls startup order, limits the
  thread count, and schedules the build checks. It temporarily assigns helper processes to
  active library builds and publishes the spare CPU slots available to those helpers.
- [helpers.py](../../advisor/zeroshot/helpers.py) runs a library's optional
  [helper processes](helper-processes.md), which derive, assemble, and score candidates in
  parallel with the library's worker. Each helper runs under the library's guard rules and writes
  its own audit.
- [score_helpers.py](../../advisor/zeroshot/score_helpers.py) splits a large scoring request into
  blocks of whole kernels for the helpers to score. During MAC fallback selection, the helpers
  compute the trial sets for one step in parallel.
- [shares.py](../../advisor/zeroshot/shares.py) builds a job as N independent
  [shares](shares.md) and merges them. The shares can run on any combination of hosts, and each
  has its own directory and outcome. The module defines the plan, its digest, and the host
  fingerprint. It also implements the merge checks.
- [stages.py](../../advisor/zeroshot/stages.py) writes one [record](stage-records.md) per stage
  for the job and for each library build. Each record contains the following fields.
  - Wall time
  - CPU time
  - Peak memory
  - Processes started
  - Worker count

## Guard and job records

During a build, Kintsugi blocks reads of existing libraries and records the job's provenance.

- [guard.py](../../advisor/zeroshot/guard.py) implements the [read guard](read-guard.md) as a
  PEP 578 audit hook named `LibraryFree`. It also audits an external `strace` log.
- [provenance.py](../../advisor/zeroshot/provenance.py) writes the following information to the
  build record.
  - Commit
  - Fixed limits
  - Search settings
  - Hashes of the source, scorer, and toolchain
- [freeze.py](../../advisor/zeroshot/freeze.py) reconciles each
  [published file](publishing.md) with its worker's record and audit. To seal the job, it writes
  `libraries.sha256`, `freeze.json`, and `FROZEN`. The module also verifies a freeze.
- [attest.py](../../advisor/zeroshot/attest.py) writes the job's session record and reviews an
  external `strace` log bound to the job's freeze.
- [identity.py](../../advisor/zeroshot/identity.py) decides
  [whether two frozen jobs are the same build](job-identity.md). To construct a canonical view of
  a job, the module renumbers the Solution UIDs in order of first appearance and normalizes only
  the listed keys that depend on the run. It computes the digest of that view. When it compares
  two jobs, it reports the guard policies of the two sessions separately. You can run
  `identity.py` from the command line.
- [names.py](../../advisor/zeroshot/names.py) handles renamed keys and values when it reads job
  records, library records, freezes, audits, and evaluation documents. Kintsugi never rewrites a
  frozen job, so its files keep the old names. For each kind of document, the module has one rule
  per renamed key or value.

## Evaluation

These modules plan and check a frozen job's GPU evaluation without using a GPU themselves.

- [challenge.py](../../advisor/zeroshot/challenge.py) draws the evaluation sizes from the freeze.
- [methodology.py](../../advisor/zeroshot/methodology.py) merges overrides and replacements into
  the default [evaluation methodology](evaluation-methodology.md) in `default_methodology.json`.
  It checks the resulting commands against the bench.
- For a frozen library, [conditions.py](../../advisor/zeroshot/conditions.py) defines the
  following [run-time conditions](run-time-conditions.md) and their timing cases in the
  evaluation plan.
  - Beta
  - Bias
  - Activation
  - Strides
  - Batch layout
  - Alpha source
  - Scaling
  - Workspace
- [evaluation.py](../../advisor/zeroshot/evaluation.py) makes the
  [evaluation plan](evaluation.md) from a methodology. It stores and reviews the result sets and
  replays the dispatch on the CPU.
- [records.py](../../advisor/zeroshot/records.py) keeps the plan receipt and chained result sets
  under `evaluation/`, along with the lock that serializes evaluation calls.
- [acceptance.py](../../advisor/zeroshot/acceptance.py) runs the advisory acceptance check.

## Code outside the zero-shot package

Zero-shot builds use the hardware tables in [models.py](../../advisor/models.py) and the
module's roofline model, which takes the vector rate as an argument. They also use code from the
[MCP server](../../mcp/server.py) and its [tools](../../mcp/tools.py), which call the zero-shot
modules.

Kintsugi requires the native scorer module `_origami_edit_delta` from Origami's `edit_delta`
component. The component is outside Kintsugi and builds the module alongside the `origami-score`
executable. The bindings are in `shared/origami/edit_delta/bindings.cpp` at the top of the
repository, and `devices.json` in the same directory contains the reference device records. The
module exposes Origami's architectures, reference devices, and device profiles to Python. Python
code can query the instructions in a profile and call Origami's ranking functions.
[native.py](../../native.py) finds the module alongside `origami-score`. `scoring.py` checks the
module's interface version and verifies that it exposes the functions required for the build. If
the module is missing or either check fails, Kintsugi finds no supported
[problem types](problem-types.md) during enumeration.

In `projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Solution.py`, TensileLite rejects
parameter sets that cannot produce a valid kernel. Zero-shot synthesis requires this check to
reject any MAC kernel whose `ThreadTile` is not a multiple of its `VectorWidth`.
[Legality](legality.md) explains why the oracle needs that rule.

## Related pages

- [Zero-shot build sequence and terminology](overview.md)
- [Coverage cache](coverage-cache.md)
- [Building the generated reference](../api-reference.md)
- [MCP tools that call these modules](mcp-tools.md)
