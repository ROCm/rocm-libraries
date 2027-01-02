# Zero-shot library builds

A zero-shot build produces a hipBLASLt Origami GEMM library (`LibraryType: Prediction`) for an
architecture without GPU tuning. A single MCP request in plain English starts the CPU-only build,
which reads neither existing logic files nor built libraries. TensileLite generates the candidate
kernels, and Kintsugi ranks [MI kernels](#terms) by Origami latency and MAC kernels by the
advisor's roofline model.

Kintsugi uses Origami's `edit_delta` scorer to estimate latency for MI kernels. The executable,
`origami-score`, is built from `shared/origami`, and [Zero-shot components](components.md)
explains where Kintsugi finds the scorer module.

The runbook lists the commands, in order, to build, check, and evaluate a library for an
architecture. It starts with the [build runbook](runbook.md) and continues with the
[evaluation runbook](runbook-evaluation.md), which checks and evaluates the frozen job. For an
example, see the [gfx1201 case study](case-study-gfx1201.md).

For the mathematics behind each stage and where each rule is enforced, see the
[zero-shot topics in build order](../index.md). [Zero-shot MCP tools](mcp-tools.md) describes how
the tools behave when the server reads no existing logic. The generated reference lists the
server's options, the environment variables, the MCP tools, and the schemas, and
[API reference](../api-reference.md) explains how to build it.

## Goal

One MCP request, such as the one below, should produce a library for every GEMM problem type that
the architecture supports. Each library must handle any (M, N, K), including sizes unknown at
build time.

> Build an Origami library for gfx1201 for every data type you support, focused on out-of-the-box
> performance for that architecture, built well enough that for any MNK, including an MNK not known
> in advance, it delivers excellent out-of-the-box peak performance as much as possible.

Apart from wait times, the client sends only this request, which specifies no kernel count,
target, budget, or size.

## Constraints

[Design decisions](design-decisions.md) lists which rules the code or the MCP server enforces and
which are left to the prompt or the runbook.

### CPU-only build

The operator sets the device masks and hides the GPU device node, so the build uses no GPU before
the libraries are frozen. A worker sets `HIP_VISIBLE_DEVICES` to `-1` only if the variable is
unset and leaves all other masks unchanged. The synthesis code never launches a kernel.

### No existing logic

A build reads no shipped logic files, installed libraries, files from other jobs, or benchmark
data. The [read guard](read-guard.md) runs as a PEP 578 audit hook in the server, in the driver
command, and in every worker. It works at the Python level and is not a sandbox. A job fails its
build checks if its session has no active file-read audit. If the operator also runs the server
under `strace`, `attest` reviews the log and accepts only a trace of that job.

### Origami scoring

Kintsugi ranks MI kernels by the same Origami latency estimate that the runtime uses for dispatch.
For MAC kernels, it uses the advisor's roofline model. The scorer's `rank_latency` and
`rank_order` bindings use a device profile to rank kernels. With a device record, the scorer has
a profile for every architecture that Origami names. It uses the runtime's method to construct
the profile only when the device properties are on record. [Scoring](scoring.md) describes both
models and the device profiles.

### Request restrictions

A build does not take the kernel count, the target, the budget, or the sizes from the request. The
MCP server returns `needs_input` if the request specifies a target, duration, cap, size,
efficiency reference, backend, CU count, or hardware override. The server also returns
`needs_input` if no library in the build supports the requested batch count or problem class. The
server applies the [same rules](mcp-tools.md) to both the
[request fields and the free text](requests.md).

### GPU evaluation after the build

Kintsugi freezes the job automatically before GPU evaluation, so the results cannot feed back
into the build that they evaluate. The architecture and the digest of the frozen library list
seed the sample of evaluation sizes. Kintsugi publishes the [evaluation plan](evaluation.md)
once, with a receipt. It re-derives the results from the stored result sets.

## End-to-end flow

Start the server with `--no-existing-logic`.

1. The client sends the request to `kintsugi_parse_request` and starts the build with
   `kintsugi_build_library`. The build tool calls the driver's `build_all` function with the logic
   root in `deny`. Every read guard in the build blocks reads from the directories listed in
   `deny`. For a request that covers all types, the tool also passes `types=None`.
2. The driver enumerates candidate combinations of [problem type](problem-types.md) and layout
   for the architecture. For each pair, it records `served`, `gap`, `inconclusive`, `excluded`,
   or `error`.
3. The driver writes `scope.json` before any synthesis starts.
4. The driver spawns a pool of worker processes and schedules one task for each supported
   combination of problem type and layout in scope. It adds one task for each planned
   [request form](request-forms.md) library. For each supported [MX case](mx-cases.md) in scope,
   the driver schedules a task unless the request excludes that case. Each worker runs under the
   read guard and synthesizes one library.
5. The driver checks each worker's file-read audit and moves every library in the job to
   `withdrawn-audit/` if any audit is missing or unclean.
6. The driver runs the problem-type [coverage check](coverage-check.md) and sets the batch
   outcome to `built`, `partial`, or `failed`.
7. After adding the build record and the session's file-read audit, the driver sets the verdict
   to `checks_passed`, `checks_failed`, or `failed`.
8. The driver writes the job record, `zero-shot-job.json`, which contains the effective request.
9. To [freeze the job](publishing.md), the driver checks each file against the worker's record,
   the corresponding file-read audit, and the validated bytes. It then writes `libraries.sha256`,
   `freeze.json`, and `FROZEN` and makes the sealed files read-only.
10. The job runner sets the job state from the final verdict. The state is `succeeded` only if
    every build check passes and the job runner verifies the freeze against the digest that the
    build issued.

Once the job is frozen, its [GPU evaluation](evaluation.md) takes the remaining steps.

11. The client calls `kintsugi_freeze_check`, `kintsugi_evaluation_sizes`, and
    `kintsugi_evaluation_plan`, in that order. `kintsugi_evaluation_sizes` uses the architecture
    and the digest of the frozen library list to seed the sample. The plan can use the default
    methodology with or without overrides, or it can use a replacement.
    `kintsugi_evaluation_plan` returns `plan_sha256` as the receipt for the plan.
12. Outside the MCP server, the operator builds the library for the GPU and runs the plan's
    timing commands with UID capture and load proof. `attest` reviews the session's `strace` log.
13. `kintsugi_record_evaluation` stores the result rows as a result set and checks the kernel
    match with a CPU replay.
14. The advisory `kintsugi_acceptance_check` re-derives every check and reports the results.

Each worker synthesizes one library for a given architecture, problem type, and layout.

1. The worker sets up the [legality oracle](legality.md), which derives kernels with TensileLite
   and generates their code. The worker then probes the epilogue and chooses MI or MAC mode.
2. The worker [samples four sets of sizes](shape-sampling.md) for training, for the checks on
   unseen sizes, for routing, and for the final test.
3. The [starting kernels](starting-kernels.md) seed MAP-Elites, which searches the
   [kernel space](kernel-space.md) and produces the shortlist.
4. The worker [selects an MI library](selection.md) by running Saturate on the shortlist and
   refining the result. For a MAC library, it uses greedy fallback selection on the shortlist and
   can then configure routing by bands of arithmetic intensity.
5. The worker runs round 0 and at most `extra_rounds` more. In each round, it measures dispatched
   throughput loss on training and unseen sizes, runs the worst-case search, and computes the
   [selection check](selection-check.md) verdict. If the round loop continues, the worker feeds
   the failing sizes back into a focused MAP-Elites search and selects a library again.
6. The worker computes the online bound and the MILP minimum cover and writes the logic file.
7. The worker validates a staged copy of the file with TensileLite's loader and with
   `tensilelite logic --check-all`. It publishes the file only if the build check passes and the
   loader status is `accepted` or `unchecked`.

## Job verdict

A batch outcome of `built` does not guarantee a `checks_passed` verdict. The acceptance check
runs after the build and cannot change the build verdict.

| Decision | Behavior | Module |
|---|---|---|
| Loader and build check | The worker passes a staged copy of the logic file to TensileLite's loader without sample sizes. It runs `tensilelite logic --check-all` on the same copy and rejects the file if the build check fails. | [synth.py](../../advisor/zeroshot/synth.py) |
| Publication | After the build check, the worker publishes the file if the loader status is `accepted` or `unchecked`, where `unchecked` means that the loader is unavailable. Only `accepted` produces a library row with the outcome `built`, while `unchecked` produces `written_not_loaded`. | `synth.py` |
| Selection check | The selection check determines when the round loop stops and records the reasons in the `selection_check` field of the library record. The worker still publishes the library if the round loop hits a resource cutoff, makes no progress, or stalls. | [select.py](../../advisor/zeroshot/select.py), `synth.py` |
| Worker file-read audit | If any worker's file-read audit is missing or unclean, the driver withdraws every library in the job. The server's audit and the external `strace` log are reviewed separately. | [driver.py](../../advisor/zeroshot/driver.py) |
| Batch outcome | The driver sets `result.outcome` to `built` when every library row is `built` and the problem-type coverage check passes for the job's scope. Otherwise, the outcome is `partial` if the job writes any file and `failed` if it writes none. | `driver.py` |
| MCP job state | The job runner verifies the freeze against the digest that the build issued, and then it combines that result with the build checks to recompute the final verdict. Only `checks_passed` yields the state `succeeded`. On failure, the state is `checks_failed` if the job writes libraries and fails a build check, or `failed` otherwise. The first text block of the tool result is `CHECKS PASSED`, `CHECKS FAILED: reasons`, or `FAILED: reasons`. | [jobs.py](../../advisor/jobs.py), `driver.py`, [server.py](../../mcp/server.py) |
| Acceptance check | `kintsugi_acceptance_check` re-derives every check and reports each one as pass, fail, or unavailable. The check is advisory and changes nothing. | [acceptance.py](../../advisor/zeroshot/acceptance.py) |

To check whether a job succeeded, read `result.verdict`. The verdict combines the build checks,
which are the first five decisions in the table and the checks on the session's read guard, the
required settings, and the build record. To investigate a failed check, inspect `result.outcome`,
`result.scope`, and `result.coverage`. The result also contains each worker's file-read audit and
each library's `selection_check`. The verdict is `checks_passed` only if all of the following
conditions are true.

- The outcome is `built`.
- For each library, the loader returns `accepted`, the selection check passes, and the worker uses
  the search settings that the job records.
- The problem-type coverage check passes.
- Every worker has a clean file-read audit.
- The session runs under an active read guard that records no violation.
- Every required setting is met.
- The build record contains the commit, the hashes, the fixed limits, and the search settings.

The freeze seals the job record, so the verdict in the record on disk covers the build checks
alone. The job runner verifies the freeze against the digest issued by the build. The returned
verdict includes that check and determines the job state. The acceptance check runs later, on the
frozen job and the GPU results, and changes neither verdict nor the job state.

For any claim about the whole architecture, you also need `scope.all_types=true` and
`coverage.scope="architecture"`.

## Terms

| Term | Meaning |
|---|---|
| zero-shot build | A zero-shot build is a CPU-only library build without GPU tuning. TensileLite generates the candidate kernels, and Kintsugi ranks them with Origami latency for MI kernels and with the advisor's roofline model for MAC kernels. The build runs no GPU kernel and reads no existing logic file or built library. |
| file-read audit | The server, the driver command, and each worker record the file accesses that are visible to the Python [read guard](read-guard.md), including the reads that the guard blocks. Native accesses and some descriptor-relative opens need a separate trace review. |
| problem type | Kintsugi uses TensileLite's definition of a GEMM problem type. It builds one library for each combination of data types and transposes of A and B. In a record, `type` contains the input type, the output type, and the compute type, as in `f16->f16/f32`. The `layout` field contains the transposes as `NN`, `NT`, `TN`, or `TT`, with `C` for a conjugate transpose. |
| supported | A combination of problem type and layout is supported when the applicable [CPU probes](problem-types.md) pass. An MX case is supported when every CPU stage passes, including scoring, loading, and the artifact check. |
| form | For a given problem type, a [form](request-forms.md) consists of extra request fields such as a scale or a swizzled operand. Commands and tools refer to forms as variants. |
| MX case | An [MX case](mx-cases.md) is a class of requests with MX block scaling, a 4-bit input, or a 6-bit input. Each case specifies a problem type and layout. For each operand, it specifies the storage order and which block scale mode, if any, applies. |
| MI kernel, MAC kernel | An MI kernel uses the architecture's matrix instructions, and a MAC kernel uses vector multiply-accumulate instructions. |
| searched parameters | The TensileLite solution parameters that the search varies are called fork parameters in tuning YAML files. A kernel's values for those parameters make up its parameter set. |
| starting kernels | Kintsugi enumerates the starting kernels from TensileLite's parameter registry to seed MAP-Elites. |
| shortlist | The worker selects the library from a shortlist that contains the MAP-Elites archive, including focused elites. For each training size with positive maximum utility, the shortlist also contains a kernel that attains that maximum. |
| throughput loss | At a size with positive maximum utility, the throughput loss is `1 - T / B`. `T` is the model's predicted throughput for the kernel under evaluation, and `B` is the highest throughput that the same model predicts for any shortlisted kernel at that size. The verdict uses the dispatched kernel for `T`, while MI selection uses the best of the selected kernels. [Selection](selection.md) defines how missing kernels and scores are handled. |
| limits | The [selection check](selection-check.md) uses throughput-loss limits of 0.05 for the maximum and 0.03 for the 95th percentile. It checks the training sizes and the unseen sizes both overall and by regime, and the final test must meet the same limits. The worst-case search flags servable sizes whose dispatched throughput loss is strictly above 0.05. |
| unseen sizes | The worker checks the throughput-loss limits on the unseen sizes after every round and never uses these sizes to select kernels. |
| routing sizes | The worker uses this sample to decide whether a vector (MAC) library should route sizes by arithmetic intensity and, if so, how many bands to use. It never uses the routing sizes to select kernels. |
| worst-case search | The worst-case search uses a heuristic to find sizes with high dispatched throughput loss. If the worker runs another round, it feeds the failing sizes from this search back into MAP-Elites. These include sizes whose throughput loss is above the limit, sizes that no shortlisted kernel admits, and sizes for which no admitted kernel has a finite model score. |
| selection check | The selection check uses model forecasts to evaluate each library. The last round must pass the checks for training sizes, unseen sizes, and the worst-case search. The library must also pass the final test. Other causes of failure are missing coverage or scores, unresolved launches, loader withdrawals, and failed size-domain floor checks. [Kernel space](kernel-space.md), [Shape sampling](shape-sampling.md), and [Selection check](selection-check.md) describe these causes. |
| required settings | The server or the build request specifies the [required settings](required-settings.md). Kintsugi pins required kernel parameters during synthesis and attaches required epilogue features after selection. |
| problem-type coverage check | The [problem-type coverage check](coverage-check.md) verifies that the built libraries cover the required problem types, layouts, forms, and MX cases in scope and that their files match the required problem types. The check also fails if a problem type in scope has a verdict of `gap` or `inconclusive`, or if its probe ends in an error. |
| build checks, verdict | The verdict in the job record reports whether every [build check](#job-verdict) passes, a check fails after the job writes libraries, or the job fails. The final job verdict also requires the job runner to verify the freeze against the digest that the build issued. |
| build record | The build record is the job record's `provenance` field, which contains the commit, the source and tool hashes, and the build settings. |
| freeze | The freeze is the final step of a build. It records the SHA-256 digests of the build artifacts, writes the digest of `freeze.json` to `FROZEN`, and makes the sealed files and the library directories read-only. [Publishing](publishing.md) lists the artifacts. |
| evaluation sizes | After it verifies the freeze, Kintsugi draws fresh sizes for the GPU evaluation and excludes every size that was scored during the build. It keeps the known failing sizes of the last search round in a separate diagnostic sample. At each size in that sample, the throughput loss exceeds the limit, no kernel is available, or no model score is available. |
| acceptance criteria | The acceptance criteria are the required speedups, which are registered with the evaluation plan before measurements begin. |
| result set | Kintsugi stores the rows of each `record` call as a separate result set. It keeps every result set but evaluates only the latest one. |
| kernel match | For every planned zero-shot timing case, the UID of the launched kernel must match the UID that a CPU replay of the same request selects. Kintsugi checks the baseline kernel match separately. |
| acceptance check | The [acceptance check](mcp-tools.md) is advisory and installs nothing. It re-derives the applicable build and evaluation checks, including the kernel matches and the acceptance criteria. Every applicable check must pass, and an unavailable check prevents acceptance. |

Kintsugi records one of five verdicts for each MX case and each combination of problem type and
layout. [Request forms](request-forms.md) and [jobs](#job-verdict) have their own verdicts.

| Recorded verdict | Term | Meaning |
|---|---|---|
| `served` | supported | The applicable CPU probes pass. |
| `gap` | not buildable | A kernel assembles, but Kintsugi produces no library from it. [Problem types](problem-types.md) and [MX cases](mx-cases.md) list the causes. |
| `inconclusive` | undetermined | No kernel assembles, and the cause is unknown. |
| `excluded` | not supported | A known capability restriction rules out the combination or the MX case. Kintsugi records `excluded` if the hipBLASLt API cannot express the request or the target computes the other fp8 encoding. A missing instruction in either TensileLite or the target also rules out the case. The same verdict applies if TensileLite rejects the problem type or generates its kernels only for another target. |
| `error` | check error | A tool or a probe fails. |

## Related pages

- [Zero-shot modules and their responsibilities](components.md)
- [Parsing build requests](requests.md)
- [Enumerating the problem types of an architecture](problem-types.md)
- [Building libraries for request forms](request-forms.md)
- [MX block scaling, 4-bit inputs, and 6-bit inputs](mx-cases.md)
- [Problem-type coverage check](coverage-check.md)
- [Enumeration cache, prepare step, and read-only mode](coverage-cache.md)
- [Legality oracle, epilogue, and mode](legality.md)
- [Per-library helper processes and build cancellation](helper-processes.md)
- [Kernel space](kernel-space.md)
- [Shape sampling](shape-sampling.md)
- [Scoring](scoring.md)
- [Selection](selection.md)
- [Selection check](selection-check.md)
- [Publishing logic files and freezing a job](publishing.md)
- [Running a job's workers within the CPU budget](workers-and-budget.md)
- [Running a build on several hosts](shares.md)
- [Read guard](read-guard.md)
- [Required settings for all libraries in a build](required-settings.md)
- [Interpreting build statistics](statistics.md)
- [Design decisions and enforcement](design-decisions.md)
- [GPU evaluation of a frozen job](evaluation.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Zero-shot MCP tools](mcp-tools.md)
- [Limitations of a zero-shot build](limitations.md)
- [Build runbook](runbook.md)
- [Evaluation runbook](runbook-evaluation.md)
- [gfx1201 case study](case-study-gfx1201.md)
- [Index of the Kintsugi docs](../index.md)
