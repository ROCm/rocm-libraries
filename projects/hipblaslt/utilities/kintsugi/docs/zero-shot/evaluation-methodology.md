# Default evaluation methodology

Kintsugi uses a methodology document to build every bench command in an
[evaluation plan](evaluation.md#evaluation-plan). If you do not supply one, it uses the shipped
default. The default follows the documented parts of the product team's procedure for timing GEMMs
with `hipblaslt-bench`. Each entry records the evidence for its value.
[Evaluation settings](../evaluation-settings.md) lists every setting by name and shows how to
override or replace the document.

## Default document

The default is the file [default_methodology.json](../../advisor/zeroshot/default_methodology.json),
which [methodology.py](../../advisor/zeroshot/methodology.py) reads and checks. The product launch
command is not published, so the timing command in the document is a reconstruction.

Kintsugi uses the same document for every architecture. When it renders a plan, it derives the
values that depend on the architecture or on the problem. You can override individual entries or
replace the document with a complete one. The [evaluation runbook](runbook-evaluation.md) shows how
to make a plan with the default and no overrides.

Every entry has a source and a status. The status is `documented` if the value appears in an in-tree
document or in a stored product run, and `owner-instruction` if the method owner set it. The status
is `inferred` if the product timing recipe omits the value and the default derives it from other
evidence. If you override an entry without giving a source, its status is `override`.

## Settings and evidence

| Setting | Default | Evidence |
|---|---|---|
| Initialization | `trig_float` | The method owner specifies `trig_float`. The performance problem sets under `clients/scripts/performance/problems/` and the geko tuning utility use it, but the product run records do not store the initialization. |
| Rotating buffers, which flush the data cache | `--rotating 512` | `TESTING.md`, the performance problem sets, and geko document this value. Every row of the product run records includes it. |
| Instruction-cache flush | Off, so no `--flush` | The setting is inferred because no product record includes it. The performance problem sets leave the flush off, as the bench does by default. In its tuning mode, the bench turns the flush on by default. |
| Warm-up | `--cold_iters` equal to `--iters` | This value is documented in the performance problem sets and in the product runs on the architecture that the dashboard covers. The document also records one product run on another architecture with one warm-up iteration for every five timed iterations. Override `warmup_iterations` to reproduce that count. |
| Timed iterations | Per case, `ceil(100 ms / (max(T_compute, T_memory) + 6 us))` | The product dashboard documents the rule, but its two constants (100 ms and 6 us) are inferred. |
| Timer | The host timer, so no `--use_gpu_timer` | The setting is inferred from the bench's default. |
| Solution selection and scalars | `--algo_method heuristic --requested_solution 1`, alpha 1 and beta 0 | Every product row has these values, which are also the bench's defaults. |
| Run-time conditions | One fresh size for each condition, with the arguments listed below | The count is inferred, but all the arguments come from the bench's option table and from in-tree documents. |
| Aggregation | The geometric mean, over the fresh cases, of the baseline time divided by the zero-shot time | The dashboard reports this mean as relative performance. |

In the iteration rule, `T_compute` is a case's execution time at the device's peak rate, and
`T_memory` is its time at the device's memory bandwidth.

The [gfx1201 case study](case-study-gfx1201-evaluation.md) describes the evaluations behind the
default and reports the measured effects of the instruction-cache flush and the warm-up.

## Rationale

### Fixed iteration counts

The product recipe fixes the iteration count per problem, so the default uses a fixed count per
case. According to `TESTING.md`, no product lane uses the bench's `--adaptive` mode. The default
leaves that mode off, so each plan entry is one measurement.

### Device limits

By default, Kintsugi takes the nominal peak rate and memory bandwidth for the job's architecture
from [advisor/models.py](../../advisor/models.py). It uses those limits to compute the iteration
count and records them in the plan.

Only the compute term of the iteration rule scales with the peak rate. The memory term, the fixed
overhead, and the rounding can leave a count unchanged when the limits change.

You can override the nominal limits by adding a `device` entry to the iteration rule or by setting a
fixed iteration count. If the architecture has no nominal limits, you must supply one of the two. In
`device`, use the model's type class names for the peak rates, because Kintsugi rejects any other
name.

### Type names

Kintsugi uses the methodology's `type_names` table to look up the bench name for each type in the
problem. A test checks the table against the bench's parser. If a type has no entry, Kintsugi
rejects it without trying to infer a name. The table has no entry for a half-precision compute type
or for the 4-bit and 6-bit types.

### Library directories

The `library_dirs` setting specifies the library directory that each side's command uses. The
defaults are `evaluation/libraries/zero-shot` and `evaluation/libraries/baseline` under the job
directory. Stage the built libraries in those directories, or override the paths before planning.

For a given case, the zero-shot command and the baseline command differ only in the library
directory. The options in each result row must match those in the planned command, so Kintsugi
rejects rows with a different library directory. This check covers only what the runner reports. To
verify which library the timing process loads, collect the
[launch log and directory digests](#library-load-proof) specified in `load_evidence`.

### Environment

The default timing command starts with `env -u` to clear `HIPBLASLT_TUNING_FILE` and the two
variables that select solutions, `TENSILE_SOLUTION_SELECTION_METHOD` and `TENSILE_PREDICTION_LIB`.

If `HIPBLASLT_TUNING_FILE` is set, the bench flushes the instruction cache even without `--flush`.
To keep such a run from being recorded as "flush off", Kintsugi rejects any `hipblaslt-bench`
command that does not clear the variable.

### Library-load proof

The default includes only timing and the library-load proof, so it
[does not verify a kernel's output](limitations.md).

The proof command, `sha256sum -c libraries.sha256`, checks the frozen logic files. It passes even
without a built library, so it shows nothing about the device library that a timing process loads.

The plan lists both library directories and includes the instructions from `load_evidence` for
checking which library each timing process loads. Run the zero-shot and baseline commands once each
with `HIPBLASLT_LOG_LEVEL=4`. For each launch, save the log and record the digests for the library
directory listed in that log. The UID in each zero-shot result row also helps identify the library
used for that launch.

### Command checks

A command consists of plain words and plain `{name}` placeholders. Kintsugi checks that each
`hipblaslt-bench` option depends only on its corresponding setting. For example, `--iters` takes the
iteration count, while the instruction-cache flush setting controls whether the command includes
`--flush`. The bench's parser must accept the initialization and the type names, and each count must
fit in a signed 32-bit integer.

Kintsugi checks every rendered command again before it publishes the plan. If a `--help` capture is
available, Kintsugi rejects unlisted options. It accepts a value only if the capture indicates that
the option takes one.

Kintsugi treats any executable other than `hipblaslt-bench` as a replacement runner. It checks the
structure of each command and validates the options against that runner's own capture.
[Evaluation after the freeze](evaluation.md#evaluation-plan) describes how Kintsugi makes a plan from
the methodology and checks its commands.

### Clock pinning and run order

The methodology has no settings for run order or clock pinning, and you cannot verify either from
the plan. For example, you might run both sides back to back on the same device and alternate which
side runs first.

## Run-time conditions

A methodology defines its run-time conditions in the `conditions` section. Kintsugi inserts the
arguments of a condition at `{condition}` in the timing command.
[Run-time conditions](run-time-conditions.md) describes how Kintsugi plans a condition and what makes
a plan `diagnostic`.

Each condition is timed only on fresh sizes that fit it, up to the limit set by `condition_sizes`.
The default of 1 is inferred, because no document specifies a count.

The default takes each condition's arguments from the bench's option table. It takes parameter
values from the product run records, which specify alpha 1 and a packed layout. If the records omit
a parameter, such as the workspace size, the default uses the bench's default. Values for other
arguments come only from bench inputs intended for timing. The guides show how to use the options.
Do not take timing values from their examples.

| Condition entry | Default arguments | Evidence |
|---|---|---|
| `beta`, `c_differs_from_d` | Beta 1, with and without `c_equal_d` | No product row has a nonzero beta, so the value 1 is inferred. Both geko's bench input and the bench commands in the tuning how-to use beta 1. |
| `c_equals_d` | `c_equal_d` | The option table lists `c_equal_d` as a switch. |
| `bias` | `bias_vector` and `bias_type` | Kintsugi takes the bias type from the frozen library's header and lets the bias follow D, as the bench does by default. |
| `activation` | `activation_type` | The plan uses the bench's name for each activation that the library supports. |
| `general_batched` | `batch_mode 1` | The general-batched how-to also documents `batch_mode 1`. |
| `alpha_vector`, `alpha_device_scalar` | `scaleAlpha_vector` and `device_scalar_alpha` | The option table lists both arguments as switches, and the changelog documents them. |
| `scale_ab_scalar`, `scale_ab_vector`, `scale_cd` | `scaleA` and `scaleB` at 1 or 2, `scaleC` and `scaleD` at 1 | In the option table, 0 means no scaling, 1 means scalar scaling, and 2 means vector scaling. One performance problem set uses 2 in its timing runs. |
| `padded_leading_dimensions`, `padded_batch_strides` | The four `ld` options or the four `stride_` options, with a `padding` of 0 | In the GEMM runs recorded on the product dashboard, each leading dimension equals the stored row count. For batched cases, each stride equals the matrix size. According to `TESTING.md`, the larger nightly problem set also uses the natural minimum stride. |
| `workspace` | `workspace` with `workspace_bytes` 134217728 | The product run records, their metadata, and the dashboard's pages mention no workspace. The methodology therefore uses the bench default of 128 MiB and marks the value as inferred. The bench commands in the FP emulation guide request 32 GiB, which is above the runtime's cap. |
| `alpha_host_scalar` | `alpha` with an `alpha` of 1 | Every row of the product run records has alpha 1. The general-batched guide shows 1.5 as an example of the option, not as a value to time. |

A bias that follows A or B needs the bench's gradient mode and a bias stride. The default omits this
case because no document provides the bench arguments for it. For a library with such a bias, the
plan reports the condition and is `diagnostic`.

### Restating alpha and beta

The timing command sets alpha to 1 and beta to 0. When a scalar option appears twice, the bench uses
the second value. Because `{condition}` comes last in the timing command, a condition can override
alpha or beta by repeating its own option for that scalar.

### Condition parameters

At the method owner's instruction, the default methodology uses the product dashboard's values for
padding, workspace size, and host alpha. If the dashboard omits a value, the methodology uses the
bench default.

The bench's default request has the same values. Because a library's base cases already time that
request, a plan made from the default excludes the corresponding conditions and records the reason.
These exclusions do not make the plan `diagnostic`. If no base case is batched, the
`padded_batch_strides` row reports instead that no case issues a strided batch. If a base case does
not issue the library's base request, Kintsugi leaves those conditions planned instead of excluding
them, and it lists them in the plan's reasons.

To time a different value, override `conditions.<name>.parameters` or specify the value in a
replacement methodology.

## Viewing the effective methodology

To preview the effective methodology without creating a plan, call `kintsugi_evaluation_methodology`
or run the following command.

```
python3 -m kintsugi.advisor.zeroshot.evaluation methodology
```

Both reject inputs that would fail validation during planning. Each preview shows the effective
document with its sha256 and source, lists the overridden values, and identifies the steps and
settings that Kintsugi recognizes. Start the server with `--evaluation-methodology` to replace its
default methodology and with `--evaluation-overrides` to override individual entries. You can supply
further overrides in each call.

## Related pages

- [Evaluation settings](../evaluation-settings.md)
- [Evaluation after the freeze](evaluation.md)
- [Run-time conditions](run-time-conditions.md)
- [Evaluation runbook](runbook-evaluation.md)
- [GPU evaluation of the gfx1201 libraries](case-study-gfx1201-evaluation.md)
