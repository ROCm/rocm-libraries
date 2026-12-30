# Evaluation settings

Kintsugi ships a default methodology for timing a zero-shot library on a GPU, so you can plan an
evaluation of a frozen zero-shot job without supplying your own methodology. The default is in
[`advisor/zeroshot/default_methodology.json`](../advisor/zeroshot/default_methodology.json). It
describes how the product team times GEMMs with `hipblaslt-bench`, as far as that is documented.
Kintsugi uses the same default for every architecture. When it renders the plan, it computes the
values that depend on the architecture or the problem.

You can print the effective methodology, override single entries, or replace the whole document.
[Evaluation methodology](zero-shot/evaluation-methodology.md) explains the evidence behind each
default.

## Shipped default

Each entry records its source and status.

| Status | Meaning |
| --- | --- |
| `documented` | A document or record specifies the value. |
| `owner-instruction` | The evaluation owner requested the value. |
| `inferred` | No document specifies the value. |
| `override` | An override supplied the value without specifying a source. |

| Setting | Default | Status | Description |
| --- | --- | --- | --- |
| `initialization` | `trig_float` | owner-instruction | The timing command passes this value as the bench's `initialization` option. The perf problem sets and geko use `trig_float`, while the bench's own default is `hpl`. |
| `rotating_buffer` | `512` | documented | With `rotating`, the bench cycles through copies of the buffers to flush the data cache (`TESTING.md`). |
| `icache_flush` | `false` | inferred | `flush` invalidates the instruction cache. No product record has a value for it, and the bench's tuning mode and geko turn it on. |
| `gpu_timer` | `false` | inferred | With `use_gpu_timer` off, the bench uses the host timer, which is its default. |
| `iterations` | `{"target_ms": 100, "overhead_us": 6}` | inferred | For each case, `iters` is `ceil(target / (max(compute time, memory time) + overhead))`, computed from the device's nominal limits. The rule comes from the product dashboard, and its two constants are not published. To fix the count, set `iterations` to a positive integer in place of the rule. |
| `warmup_iterations` | `{"iterations_divided_by": 1}` | documented | `cold_iters` is the number of untimed launches before the timed batch, and the default makes it equal to `iters`. One product run on another architecture uses a fifth as many warm-up launches as timed launches. |
| `type_names` | a table | documented | For the options `a_type` through `compute_type`, the table maps TensileLite's types to the names that the bench accepts. Kintsugi rejects a type that has no name in the table and never guesses one. |
| `library_dirs` | `evaluation/libraries/zero-shot` and `evaluation/libraries/baseline` | inferred | The baseline and zero-shot commands for a case differ only in their library directories, which are relative to the job directory. |
| `load_evidence` | a description | inferred | Each side's run records which library it loads. The evidence is the log of one launch with `HIPBLASLT_LOG_LEVEL=4`, which shows the library directory, and the digests of that directory. |
| `uid_capture` | a description | documented | The SolutionUID of the launched kernel comes from the lines that `print_kernel_info` adds to the bench output. |
| `condition_sizes` | `1` | inferred | For each library, `condition_sizes` limits the number of fresh evaluation sizes on which each run-time condition is timed. For each condition, the plan's condition catalog records the actual count, which is lower if fewer sizes fit. No document specifies the limit. The default of `1` is the minimum needed to identify and time the kernel for a condition. |
| `aggregation` | `geomean` | documented | Kintsugi divides the baseline time by the zero-shot time for each case and reports the geometric mean of those ratios across the fresh cases. |

## Timing command

The timing command also sets alpha to 1 and beta to 0, and it selects the first solution that
the heuristic returns. These settings match the product rows and the bench defaults.

For each side, the command sets `HIPBLASLT_TENSILE_LIBPATH` to the corresponding directory in
`library_dirs`. A result row reports the command as it was planned. Stage each built library in
its directory, or override both paths before you generate the plan.

The command clears `HIPBLASLT_TUNING_FILE` first because the bench flushes the instruction cache
whenever that variable is set, regardless of `icache_flush`. It also clears the two
solution-selector variables, `TENSILE_SOLUTION_SELECTION_METHOD` and `TENSILE_PREDICTION_LIB`.

The iteration rule uses the nominal device limits in [`advisor/models.py`](../advisor/models.py)
for the job's architecture, and the plan records them. If the architecture has no nominal
limits, set `iterations` to a fixed count or use the rule's `device` field to specify the peak
rates for the model's type classes.

## Run-time conditions

A third section of the document, `conditions`, specifies the bench arguments for run-time
conditions such as beta, bias, activation, and padded layouts. For each condition, Kintsugi
replaces `{condition}` in the timing command with that condition's arguments. The optional
settings `condition_sizes` and `request_capture` also apply to the conditions.

The default includes the conditions whose bench arguments come from the bench parser's option
table in hipBLASLt's `clients/bench/src/client.cpp` or from a bench input used for timing. It
covers the following run-time conditions.

- Nonzero beta with shared or separate storage for C and D
- Shared storage for C and D
- Bias that follows D, for each listed type
- Each activation
- Alpha vector or alpha device scalar
- General batch
- Operand scaling

Switches and enumerated values come from the option table. The nonzero beta is 1, as in geko's
bench input and the tuning how-to.

The timing command still sets alpha to 1 and beta to 0. The bench takes the later value when a
scalar option appears twice, so a condition that is placed last may repeat one of its own
options once. No other option may appear twice. A condition must omit options supplied
by the case or the methodology settings. Specifying sizes, transposes, types, iterations, or
initialization in a condition would make the recorded plan differ from the experiment that the
bench runs. Each option's type determines how its value is parsed.

The two sides of a case must run the same command, except for the library that each side loads.
The plan records the values of alpha and beta that the bench obtains when it converts them to the
library's compute type. Only complex problems use the imaginary parts.

### Condition parameters

The shipped default sets each condition parameter to the value from the product dashboard's GEMM
runs, or to the bench's own default where the dashboard omits a value.

| Parameter of `conditions` | Default | Status | Source |
| --- | --- | --- | --- |
| `alpha_host_scalar.parameters.alpha` | `1` | documented | In the dashboard's stored GEMM run records, alpha is 1 on every row examined. |
| `padded_leading_dimensions.parameters.padding`, `padded_batch_strides.parameters.padding` | `0` | documented | In those records, every leading dimension equals the stored row count and, on batched rows, every stride equals the matrix size. |
| `workspace.parameters.workspace_bytes` | `134217728` | inferred | The records examined, their metadata, and the dashboard's pages mention no workspace, so the value is the bench's default of 128 MiB. |

A library's base cases time the bench's default request, which uses these parameter values.
A plan made from the default therefore marks each of these conditions that a library admits as
`excluded` and records that reason. These exclusions do not make the plan `diagnostic`. A
library without a split kernel has no workspace condition. A tuning run of a
[runtime edit](runtime-edits.md#request-and-workspace) uses the same default workspace
size.

If the library has no batched base cases, the catalog row for `padded_batch_strides` reports
that no case issues a strided batch. If a base case does not issue the library's base request,
nothing times those parameter values in that case. The affected conditions then keep the status
`planned`, and the plan lists them in `diagnostic_reasons`.

To time one of these conditions, override its parameter for the server or for a single call.
For example, `{"conditions": {"alpha_host_scalar": {"parameters": {"alpha": 2}}}}` sets the host
alpha to 2.

- To time the host alpha condition, choose an alpha that differs from 1 after conversion by the
  bench.
- For padded leading dimensions or batch strides, specify at least 1 element of padding.
- To time the workspace condition, specify the workspace size in bytes as a positive integer
  less than 134217728.

Kintsugi rejects an override if the condition does not accept the specified parameter.

Each case must request the configured parameter value for its condition. The plan lists the
condition in `diagnostic_reasons` if the arguments specify a different value directly or produce
one by adding text around the placeholder. Of these parameters, only alpha can appear as a
literal in the arguments. If the arguments omit `{alpha}`, the default alpha has no effect
on them, and an alpha that an override supplies must match the literal.

The hipBLASLt guides illustrate option values without prescribing a timing procedure. The
general-batched guide uses alpha 1.5 and beta 0.5, while the FP emulation guide uses a 32 GiB
workspace.

These parameter rules apply when you use `hipblaslt-bench` with the shipped methodology, with or
without overrides. If you replace the methodology, specify a value to time for each condition.
If the replacement sets padding to 0 or alpha to 1, the plan lists the condition in
`diagnostic_reasons`.

The default has no entry for a bias that follows A or B. In that case the bench requires its
gradient mode and a bias stride, and the plan's check does not model that combination. If a
library uses a bias that follows A or B, the plan lists the condition in `diagnostic_reasons`
and remains `diagnostic`.

## Library-load proof

The library-load proof has two parts. The first is a command that checks the frozen logic files
against `libraries.sha256`, and it passes without a built library. The second is the evidence
that `load_evidence` describes, which identifies the library that a timing process loaded. The plan
repeats that description with the library directory of each side.

## Command checks

Kintsugi checks every command before it publishes a plan.

- A command must consist of plain words, and a placeholder must be a plain `{name}`. Kintsugi
  rejects quoting, shell syntax, format specifications, and conversions.
- Kintsugi checks that each `hipblaslt-bench` option is used only for its intended setting. For
  example, `iters` sets the iteration count, and `flush` controls instruction cache
  invalidation. The bench parser must accept the initialization value and type names. Each count
  must fit in a signed 32-bit integer.
- Kintsugi treats any other executable as a replacement runner. It checks the command's
  structure and compares the command with the runner's captured help output.
- Kintsugi checks every rendered command again, including its counts.
- If you supply `bench_help` from the bench executable you plan to run, every option in a
  command must appear in that help output. An option may take a value only if the output shows
  that it takes one. Without `bench_help`, the `bench_flags` acceptance check is unavailable.

## Printing the methodology

To see what a plan would use, call the tool `kintsugi_evaluation_methodology` or run
`python3 -m kintsugi.advisor.zeroshot.evaluation methodology`. Both print the effective document
with the source and the status of every entry.

## Changing the methodology

An override changes single entries, and a replacement supplies a whole document.

To change one setting for one plan, pass an override as the tool argument
`methodology_overrides`.

```json
{"settings": {"icache_flush": {"value": true}}}
```

An override can also record the source of the new value, as in this change to the warm-up.

```json
{"settings": {"warmup_iterations": {"value": {"iterations_divided_by": 5},
                                    "source": "team benchmarking note", "status": "documented"}}}
```

An [MCP server](mcp-server.md#server-options) that is started with overrides applies them to
every plan that it makes. The following command starts a server that reads them from
`overrides.json`. Because the command passes `--no-existing-logic`, the server starts only if all
three device visibility variables are set to `-1`.

```bash
HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  hipblaslt-kintsugi mcp --no-existing-logic --evaluation-overrides overrides.json
```

Overrides form a partial document that Kintsugi merges into the default entry by entry. Objects
merge, `null` removes an entry, and any other value replaces the entry. When an override changes
a value, the entry takes the `source` and `status` that the override supplies, and the status is
`override` if the override supplies none. Kintsugi applies server overrides before per-call
overrides. If an override specifies an unknown step, setting, or field, or if the merged
document contains an invalid value, Kintsugi rejects the override and publishes nothing.

To replace the methodology, pass the complete document as the tool argument `methodology` or
start the server with `--evaluation-methodology FILE`. If a call supplies a replacement
methodology, Kintsugi also skips the server's layers, and the plan records that in
`not_applied`. On the evaluation command line, both `methodology` and `plan` accept an overrides
file or a replacement methodology through the options that each command's help lists.

A methodology or overrides file must contain a single JSON object with no duplicate keys.
Kintsugi rejects `null` and lists at the top level. With `--no-existing-logic`, the server sets
up its deny rules before reading the methodology and overrides files. The session's file-read
audit covers both reads. The server stops if either file is under a denied root, directly or
through a link.

## Methodology record

`plan.json` records the effective document, its sha256, and its source, such as
`built-in default`, `built-in default with overrides`, or `replacement (call)`. The plan also
records which layers Kintsugi used to resolve the methodology and which values it derived from
the job's architecture. For each overridden value, `overridden` records who changed it, the
`path`, the previous value (`from`), and the new value (`to`).

`results.json` contains the same methodology, source, and overridden values. During acceptance,
the `plan` check reports the source. Kintsugi rejects plans with edited records and plans
generated under a different version of the default.

## Adding a setting

Add the setting to `methodology.SETTINGS` in
[`advisor/zeroshot/methodology.py`](../advisor/zeroshot/methodology.py) and to the default
document. The code that merges overrides and records the methodology does not refer to any
setting by name, so it needs no change. Every registered step must also appear in
`evaluation.PLANNED`, the list of steps that the plan renders, which is in
[`advisor/zeroshot/evaluation.py`](../advisor/zeroshot/evaluation.py). Kintsugi rejects a
registered step that is missing from that list instead of ignoring it. For another bench
executable, define its option semantics in `methodology.RUNNERS`.

## Related pages

- [Evaluation methodology](zero-shot/evaluation-methodology.md)
- [Evaluation](zero-shot/evaluation.md)
- [Zero-shot MCP tools](zero-shot/mcp-tools.md)
- [Evaluation runbook](zero-shot/runbook-evaluation.md)
- [MCP server options](mcp-server.md#server-options)
- [Runtime edits](runtime-edits.md)
