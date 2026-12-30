# Evaluation after the freeze

After a zero-shot job is frozen, Kintsugi plans a GPU evaluation of its libraries, records the
results, and runs the acceptance check. The GPU run itself happens outside Kintsugi. Kintsugi builds
the commands from a methodology document and checks the runner's result rows, but it cannot observe
the run. The [evaluation runbook](runbook-evaluation.md) lists the commands for every step in order.

## Steps

The [zero-shot MCP server](mcp-tools.md) provides a tool for each step except the GPU run. A step
cannot run until the previous step produces the required inputs.

| Step | Tool | Guarantee |
|---|---|---|
| Freeze verification | `kintsugi_freeze_check` | No evaluation step runs for a job whose freeze does not verify. |
| Evaluation sizes | `kintsugi_evaluation_sizes` | Kintsugi [derives the sizes](../../advisor/zeroshot/challenge.py) from the frozen job and fixes the set on the first draw. The fresh cases exclude every size that the build scored. |
| Evaluation plan | `kintsugi_evaluation_plan` | Every command comes from the methodology. The plan is published once, and its sha256 is the receipt. |
| GPU build and timing | None | The operator runs the plan's commands outside Kintsugi, so Kintsugi guarantees nothing about this step. |
| Result recording | `kintsugi_record_evaluation` | Kintsugi checks each row against the plan and [records the results](../../advisor/zeroshot/evaluation.py) as one [result set](../../advisor/zeroshot/records.py) per call. It recomputes the evaluation from the stored sets. |
| Acceptance check | `kintsugi_acceptance_check` | Kintsugi [derives every check again](../../advisor/zeroshot/acceptance.py) from the frozen job and the stored files. The result is advisory and changes nothing. |

Each tool behaves the same way from the command line.

Kintsugi treats a configuration that TensileLite accepts as valid. None of the evaluation steps
tests a kernel's output.

## Evaluation sizes

Kintsugi draws the evaluation sizes after it verifies the freeze. The architecture and the list of
frozen libraries determine the seed, so identical inputs and draw parameters reproduce the same
sizes.

Kintsugi publishes the set once, atomically, under `evaluation/challenge/`. On each later call, it
recomputes the set and rejects the call if the stored set differs or if the draw parameters have
changed. An explicit `per_stratum` of 0 is valid and overrides the default.

The draw produces two samples and marks each size with its sample.

Kintsugi draws fresh cases (`fresh`) within the specified caps. It uses the frozen records to
exclude every size that any search in the job submitted for scoring. The excluded sizes include the
splits, the probes, the samples of the worst-case search, the sizes fed back into later rounds, and
the sizes that a failed search had scored.

Kintsugi builds a separate, diagnostic sample of known failing sizes (`known_failing`) from the last
round of each library's search. The sample includes sizes for which that round still reported a
throughput loss above the limit, no kernel, or no model score. It excludes the sizes that the search
trained on and the sizes outside the caps.

The build supplies the known failing sizes, so only the fresh cases are independent of the build.
Kintsugi evaluates the acceptance criteria on the fresh cases only.

Kintsugi refuses to draw when the freeze does not verify, when a library has no size history in the
freeze, or when the caps leave a library without a fresh case. A library has no size history if its
worker died without writing a record.

## Evaluation plan

### Contents of a plan

For every evaluation size of each covered type and layout, Kintsugi
[plans a pair of timing entries](../../advisor/zeroshot/evaluation.py), one with the zero-shot
library and one with the baseline. The library directory is the only difference between the two
sides. Under each planned [run-time condition](run-time-conditions.md), the plan adds further timing
cases.

The plan records the size model's assumptions about requests. It calls for capturing the launched
solution UID and collecting the library-load proof, but it includes no correctness test.

Kintsugi builds every command from the methodology document without hard-coding any bench flags.
That document is the [shipped default](evaluation-methodology.md), the default with overrides, or a
replacement. The plan records the effective document, its source, and every overridden value.

### Methodology checks

When the plan tool validates a methodology, it checks that each command template has a placeholder
for every input to its step. A timing template needs placeholders for the case, the library, and
every setting, so that the rendered command selects the measurement that the plan specifies. The
tool also type-checks the setting values. It rejects unknown steps, settings, and fields, along with
any registered step that no plan renders.

A command consists of plain words and plain placeholders. Each `hipblaslt-bench` option takes its
value only from the corresponding setting (for example, the iteration count for `--iters`). Each
command must use only values and counts that `hipblaslt-bench` accepts. The rendered commands must
distinguish the cases from one another, and the tool checks every rendered command before it
publishes the plan.

The tool validates flags only against a `--help` capture of the bench that will run. The capture
must list every option that a command emits, and an option may take a value only where the capture
shows one. Without a capture, the plan records that its flags are not validated, and the acceptance
check cannot pass.

### Diagnostic plans

Kintsugi labels every plan `acceptance` or `diagnostic`. You can run a diagnostic plan and record
its results, but the results cannot count toward acceptance. The plan lists every reason for the
label under `diagnostic_reasons`. The following situations, among others, make a plan diagnostic.

- The methodology does not define a planned run-time condition for a library, or a base case differs
  from the bench's default request. The plan needs no cases for a condition if the catalog records
  its exclusion with a reason and supporting evidence.
- The job's build checks failed. For such a job, Kintsugi creates a plan only if you acknowledge the
  exact reasons in the job verdict.
- A registered dataset has rows for a library whose record has no sampling domain.

[Run-time conditions](run-time-conditions.md) lists all the ways that a run-time condition or a base
case can make a plan diagnostic.

### Publication

Kintsugi writes the plan to `evaluation/plan.json` with an exclusive create, so the plan is
published once. The plan's sha256 (`plan_sha256`) is the receipt. Each result row must include that
digest, and Kintsugi accepts the row only for the matching plan. Kintsugi cannot tell when you took
the measurements. To establish that the plan predates them, you must save the receipt before you
start timing. You can attach acceptance criteria only when you publish the plan.

The plan tool rejects any methodology or command that fails validation, along with the following
inputs and requests.

- An incomplete methodology
- An unknown placeholder or one with a format specifier
- Unsupported acceptance criteria
- A job without evaluation sizes
- A second plan for the same freeze
- Any plan for a job that already has results

If the session is denied access to a dataset, the tool rejects the dataset without reading it.

## GPU run

The operator builds the device libraries and runs the plan's commands on a GPU. Kintsugi plans these
steps from the methodology but cannot run them. After the run, it checks the options and the
launched solution UID in each row of the runner's report against the plan and the frozen libraries.
Kintsugi cannot observe which command ran, when it ran, or which library the process loaded. Save
the receipt before taking measurements, and collect
[load evidence](evaluation-methodology.md#library-load-proof) for both library directories.

## Recording results

### Result rows

The record step requires the freeze digest and `plan_sha256` in every row and checks the following
conditions across the submitted results.

- Every planned step must have exactly one result, and no unplanned step may have a result.
- The runner must report the options that it used, and those options must match the plan exactly.
- Each zero-shot timing row must report the UID of the kernel launched from the corresponding
  zero-shot library. Each baseline row must report a UID that does not match any frozen kernel.
- The zero-shot and baseline times must both be positive, and their ratio must be finite.
- The load proof must list every frozen library.

The record step also recomputes the plan from its inputs and rejects a stored plan that differs.

The inputs to the record step must be regular files in the work directory or in one of the server's
evaluation roots (`--evaluation-root`). Kintsugi enforces
[limits on their number and total size](runbook-evaluation.md).

### Result sets

Each record call writes its rows to a separate result set in `evaluation/result-sets/NNNN.json`.
Kintsugi numbers the files in call order and keeps every result set. It always recomputes the
evaluation from the plan, the freeze, and the stored sets.

Kintsugi writes the summary to `evaluation/results.json` without changing the job verdict. The
summary lists every result set and evaluates the latest one. It reports `checks_passed` or
`checks_failed` with named reasons and includes both kernel matches and every acceptance criterion.

### Kernel match

For each planned zero-shot case, Kintsugi replays dispatch on the CPU using the runtime's ranking
order and the request specified in the planned command. The reported launch UID must identify the
kernel that the replay selects. A missing UID does not count as a match.

The replay is `unavailable` if it has no scorer or if its scorer module differs from the one that
the frozen job recorded. If the replay is inconclusive for even one case, the kernel match is
`unavailable`.

### Baseline kernel match

Each baseline timing row must report a UID that does not match any frozen kernel. Verifying that the
UID identifies the kernel that the baseline library dispatches requires a replay of that library's
dispatch. Kintsugi has no such replay. It does not model a baseline's library families (Equality,
GridBased, and Origami) or their precedence.

If you do not supply a replay to the evaluation module, Kintsugi reports `unavailable` for the
baseline kernel match and marks the results `checks_failed`. No job can pass the acceptance check
without that replay.

## Acceptance criteria

Each acceptance criterion sets a lower bound on a speedup or an upper bound on the fraction of cases
in which the zero-shot library is slower. You register the criteria with the plan, before anything
is measured. Kintsugi computes each criterion over the paired times of the fresh cases.

- `min_speedup` is the smallest ratio of the baseline time to the zero-shot time among the cases.
- `min_geomean_speedup` is the geometric mean of the per-case ratios of the baseline time to the
  zero-shot time.
- `max_slower_fraction` is the fraction of cases whose ratio is below 1.

A criteria document contains at least one of these criteria. A missing measurement makes a criterion
`unavailable`. Kintsugi summarizes the known failing sizes and the cases under a run-time condition
separately and excludes both groups from every acceptance criterion. It does not evaluate other
policy inputs, such as a count of regressions.

## Acceptance check

Kintsugi derives every acceptance check again from the frozen job and the stored files, without
relying on earlier verdicts. It uses the result rows exactly as the runner reported them. Each check
returns `pass`, `fail`, or `unavailable`, and the job passes only if every check returns `pass`. The
acceptance check is advisory and does not change or install anything.

| Check | Derivation |
|---|---|
| `freeze` | The job's freeze must verify. If the caller saved the digest that the build issued, the freeze must have that digest. |
| `verdict` | Kintsugi recomputes the job verdict from the frozen record. |
| `problem_type_coverage` | Kintsugi takes the result of the problem-type coverage check from the frozen job. |
| `external_audit` | Kintsugi [reviews the saved trace again](read-guard.md) against the frozen job. The stored record must match the result of that review. |
| `plan` | The stored plan must match the plan that Kintsugi recomputes from its inputs. It must have the label `acceptance`, specify acceptance criteria, and include cases for every planned run-time condition of each library. |
| `bench_flags` | The plan's flags must have been validated against a `--help` capture. Without a capture, this check is `unavailable`. |
| `results` | The stored summary must have the status `checks_passed` and match the summary that Kintsugi recomputes from the plan and the stored result sets. |
| `kernel_match` | Kintsugi checks whether each reported zero-shot UID identifies the kernel selected by the CPU replay. |
| `baseline_kernel_match` | Kintsugi compares each reported baseline UID with the UID from the supplied dispatch replay. Without a replay, this check is `unavailable`. |
| `acceptance_criteria` | Kintsugi evaluates each registered criterion on the measurements. |
| `device_profile` | The check passes automatically if the job's scorer profile was built from recorded device properties. Otherwise, it passes when `kernel_match` does. |
| `dataset` | For a registered dataset, Kintsugi verifies that every guard rule recorded by the job denied access to the dataset's path. |

Pass the digests that you saved to the acceptance check. Kintsugi uses the build's freeze digest to
verify the freeze, `plan_sha256` to verify the plan, and the `result_set_sha256` from a record call
to verify the history of result sets. Any mismatch fails the check, even if the job directory is
internally consistent.

## Registering a dataset

You can register a dataset with the plan after the freeze. Registration adds no cases to the plan,
which still uses only the evaluation sizes.

### Dataset access during the build

The plan records the dataset's sha256 and whether the build's read guards denied access to the file.
Kintsugi checks the rules that the frozen job recorded for the session and every worker. If every
guard denied access, the plan records `withheld_from_build` as `proven`. An allowed root inside a
denied root counts as readable. Kintsugi repeats the check against the frozen rules each time it
reads the plan.

A `proven` result covers only the recorded guard rules. It cannot rule out reads that the
[read guard](read-guard.md) cannot observe, such as reads by native code.

If the server is denied access to a path, it never reads the file. To register a dataset at that
path, run the plan tool from the command line in a separate process.

A [job merged from shares](merging-shares.md) lacks the session guards for the individual shares, so
the plan cannot record `proven` for it.

### Disclosure

The dataset is a CSV file, a TSV file, or a JSON list of rows. Kintsugi reads the dataset once to
collect counts without storing any rows. It rejects unreadable datasets. If a dataset exceeds
64 MiB, Kintsugi registers it without counts and records the omission in the plan.

A planned case is any distinct shape (M, N, K, and the batch) of a planned timing entry. The
disclosure counts the rows outside the planned cases and the rows outside the
[sampling domain](shape-sampling.md) that is recorded for each library. Kintsugi groups the rows
outside the domain by the constraint that excludes the packed problem. The shapes module identifies
that constraint as an axis interval, the stride limit, the memory budget, or a cap.

To match rows to libraries, Kintsugi uses the available fields for the type, the layout, M, N, K,
and the batch. It takes the type from a label column or from the bench's type columns, which it
compares with the frozen headers. Kintsugi counts rows with unidentified types and reports a
separate `unparsed` count for rows without integer sizes. A row counts as outside the domain only if
every domain read for that row excludes it.

If a library has no recorded domain, Kintsugi lists it by name, counts its matching rows under
`domain_unknown`, and marks the plan `diagnostic`. If another domain admits one of those rows,
Kintsugi counts that row only under `domain_unknown`.

Some rows are outside the domain only because of a library's
[size-domain floor](size-domain-floor.md), and that floor may not be verified. The floor is a short
list of floor kernels, and a size is outside the domain when every floor kernel refuses it. Kintsugi
derives the floor kernels from recorded generator requests. Their predicates bound the leading sizes
from below and the 32-bit buffer offsets from above, so a floor can leave out both small sizes and
large ones. [Selection check](selection-check.md) describes when a floor is verified.

An unverified floor can exclude a row even if a kernel exists for it. In the following cases,
Kintsugi prefixes the reason for exclusion with `unverified: `.

- A library with an unverified floor excludes the row for lack of a kernel. The reason then has the
  form `no kernel: <predicate>`.
- A library with an unverified floor excludes the row solely because M or N is below the library's
  minimum size. Only a floor can raise that minimum above 1.
- A floor excludes a row that also matches a library with no recorded domain. Because that library
  may have a kernel for the row, Kintsugi adds the prefix even if the floor is verified. It also
  counts the row under `domain_unknown`.

Kintsugi discloses all other rows without the prefix. The `outside_domain.unverified` entry reports
how many rows carry the prefix and lists every library with an unverified floor or a missing domain.
For each unverified floor, it includes the reasons for the verdict.

## Integrity of the stored files

The evaluation tools require the freeze digest in the job directory to match the digest that the
build issued.

- Kintsugi writes the plan's receipt to `evaluation/receipt.json` before it writes the plan. While
  the receipt exists, Kintsugi refuses to recreate a missing plan. It neither reads nor replaces a
  plan whose sha256 differs from the receipt.
- Kintsugi rejects duplicate JSON members and non-finite numbers in result files and stored records.
  It reports rows with out-of-range numbers as malformed and does not store those rows. It
  revalidates every stored row on each read.
- Each result set records the previous set's sha256. The summary records the sha256 of the result
  set that it evaluates. For every set, it lists the status, the number of malformed rows, and the
  kernel match.
- Kintsugi uses `evaluation/.lock` to serialize planning, recording, and acceptance checks. Each
  record call therefore reports its own result set, and readers never see a summary while Kintsugi
  replaces it.

The file owner can still rewrite the files. Kintsugi rejects an in-place edit if the stored plan
differs from the recomputed plan or if the stored plan's sha256 differs from the receipt. Kintsugi
also rejects results recorded under a different plan.

If the owner deletes the plan, its receipt, and every result set before replanning the evaluation,
the files alone cannot reveal the change. Only a `plan_sha256` saved outside the job directory can
reveal that the plan was replaced. Detecting a rewritten history of result sets requires a
`result_set_sha256` saved outside that directory. For the duration of its session, the server
remembers the freeze digest of each build, the first plan receipt of each job, and the result set
that it last recorded.

## Related pages

- [Evaluation runbook](runbook-evaluation.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Run-time conditions](run-time-conditions.md)
- [Publishing and the freeze](publishing.md)
- [Read guard and trace review](read-guard.md)
- [Zero-shot MCP tools](mcp-tools.md)
- [Limitations](limitations.md)
