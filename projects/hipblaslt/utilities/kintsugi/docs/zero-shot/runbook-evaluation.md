# Zero-shot runbook for checking and evaluating a frozen job

Once the server that ran the [build](runbook.md) in steps 0 to 5 exits, you or an agent can
complete the zero-shot procedure by running steps 6 to 11 in order. First check the job's records,
trace, and freeze on the CPU (steps 6 and 7). Then plan the GPU evaluation, record its results,
and run the acceptance check (steps 8 to 11).

Use the [command line](#command-line-or-mcp-tool) for these checks after the server exits, because
the corresponding MCP tools work only in the session that built the job.

Run the commands from `projects/hipblaslt/utilities`, as in the build runbook. `ARCH` is the target
architecture, `TRACE` is the trace file from step 4, and `<out_dir>` is the job's output directory.
A file name without a directory, such as `criteria.json`, refers to a file of your own in the
working directory.

## Step 6. Check the files

The server's job manager records the job state, the error, and the driver result in
`<job dir>/job.json`. The job directory, `<job dir>`, is under `--work-dir` and is the default
`out_dir`. The client writes the final `kintsugi_job` answer to `build-result.json`.

Each worker writes one library's synthesis record and selection check to
`<out_dir>/<type>/record_<layout>.json`. `driver.build_all` writes the following information to
the job record in `<out_dir>/zero-shot-job.json`.

- Job scope and outcome
- Coverage
- Per-library rows
- Audit counts
- Support table (`support_matrix`)

The job record's coverage section lists the type and layout pairs that the job must contain
(`coverage.required`) and the pairs that a library covers (`coverage.covered`). A complex type has
nine layouts, so do not expect four required libraries for every supported type.

First, recheck coverage offline. Exit status 1 means that coverage is incomplete, and exit status
2 means that there is no verdict.

```
python3 -m kintsugi.advisor.zeroshot.coverage --arch ARCH --job <out_dir>/zero-shot-job.json --variants --output report.json
```

If the coverage check fails, the job is frozen with the verdict `checks_failed`. You can use the
job as it is or rebuild it.

Next, use [`attest.py`](../../advisor/zeroshot/attest.py) to review the external trace after the
server exits.

```
python3 -m kintsugi.advisor.zeroshot.attest TRACE --job <out_dir>
```

`attest` rejects jobs from untraced sessions. It also rejects a trace unless it includes the job's
server, the job record, and all workers, including those that failed. The job records the server's
working directory at startup as `provenance.cwd`, which `attest` uses to resolve relative paths.
If `attest` cannot read a line or resolve a path, the result is `inconclusive`. `attest` keeps a
gzip copy of the trace in `<out_dir>/evaluation/`, and the acceptance check reviews that copy
again.

The build and the freeze both check each worker's file-read audit, so you do not repeat those
checks in this step. The build withdraws all libraries if any worker's audit fails.

When the session ends, the server closes its own audit, `library-free-audit.json`. That audit
covers the processes that ran the discovery probes, so the violation count that each job records
from it includes their violations.

### Trace review in the build's session

During the build session, `kintsugi_strace_review` runs the same checks as `attest` on the trace
written so far. The trace file must be under one of the server's evaluation roots. The tool
rejects the trace unless it shows the job's server, the job record, and every worker up to its
exit. A truncated line makes the result `inconclusive`. With a clean review, `external_audit` can
pass when you run `kintsugi_acceptance_check` in the same session. After the server exits,
`attest` reviews the entire trace and replaces the review record from `kintsugi_strace_review`.

## Step 7. Verify the freeze

The build ends with an automatic [freeze](publishing.md), which records the sha256 of each
published logic file and of the library list. Along with those hashes, the freeze seals the job
record, including the seed, the limits, the source commit, and the scorer hashes. Kintsugi writes
a `FROZEN` marker and makes the frozen files read-only.

While the build session is open, you can recompute the freeze with `kintsugi_freeze_check`. After
the server exits, run [`freeze.py`](../../advisor/zeroshot/freeze.py) from the command line.

```
python3 -P -m kintsugi.advisor.zeroshot.freeze verify <out_dir>
```

The command prints the verdict recorded at freeze time and exits with status 0 if every hash
matches. Verify the freeze before you run anything on a GPU. Every evaluation step rejects a job
that fails verification.

## Step 8. Write the acceptance criteria before any GPU job

The acceptance criteria set minimum speedups or limit the fraction of cases that are slower than
the baseline. Before you take any measurements, save the criteria in a separate file using the
`kintsugi.acceptance-criteria/1` schema. The `evaluation plan` example in step 9 uses
`criteria.json`. The numbers in the following example only illustrate the format.

```json
{"schema": "kintsugi.acceptance-criteria/1",
 "criteria": {"min_speedup": 0.9, "min_geomean_speedup": 1.0, "max_slower_fraction": 0.25},
 "source": "<who set the criteria, and where that is recorded>"}
```

For each case at a fresh evaluation size, the speedup is the baseline time divided by the
zero-shot time. Specify at least one of the following criteria.

| Criterion | Meaning |
|---|---|
| `min_speedup` | Lowest speedup across cases |
| `min_geomean_speedup` | Geometric mean of the per-case speedups |
| `max_slower_fraction` | Fraction of cases with a speedup below 1 |

Attach the criteria to the plan in step 9, because you cannot add or change them after
publication. The acceptance check evaluates each criterion against the recorded measurements.

Reviewers assess any additional policy requirements themselves. For example, they may require a
count of regressions among matched cases, a clean run of the CPU suites, or an independent review.
The acceptance check does not evaluate these requirements.

The output of a kernel is not a criterion, because Kintsugi treats every configuration that
TensileLite accepts as valid (see step 11).

## Step 9. Draw the evaluation sizes and publish the plan

After the server exits, run the following [`evaluation.py`](../../advisor/zeroshot/evaluation.py)
and [`challenge.py`](../../advisor/zeroshot/challenge.py) commands in the environment from step 4.
Both `challenge` and `evaluation plan` reject a job that fails freeze verification.

```
python3 -P -m kintsugi.advisor.zeroshot.evaluation methodology
python3 -P -m kintsugi.advisor.zeroshot.challenge <out_dir>
python3 -P -m kintsugi.advisor.zeroshot.evaluation plan <out_dir> \
    --bench-help bench-help.txt --acceptance-criteria criteria.json --dataset <dataset>
```

`evaluation plan` refuses a second run and never overwrites `<out_dir>/evaluation/plan.json`. Pass
the criteria, any methodology options, the bench's `--help` output, and any held-out dataset
together when you publish the plan.

### Methodology

`evaluation methodology` prints the methodology that a plan uses and the source of each entry.
With no options, the command prints the [default methodology](evaluation-methodology.md). Supply a
file with `--overrides` to change individual entries or with `--methodology` to replace the entire
methodology. For example, an overrides file can contain
`{"settings": {"icache_flush": {"value": true}}}`. Pass the same option to `evaluation plan`,
which records your choice in the plan.

### Evaluation sizes

`challenge` draws one set of evaluation sizes per freeze, writes it to
`<out_dir>/evaluation/challenge/`, and prints its manifest. To seed the draw, `challenge` hashes
the architecture together with the digest of the frozen library list. It excludes from the fresh
draws every size that a search in the job sent to the scorer. If the freeze lacks a library's
synthesis sizes, `challenge` rejects that library. It also rejects caps that would leave a library
without a fresh case. If you run the command again, it checks the stored set and never redraws it.

### Evaluation plan

`evaluation plan` derives the timing cases from `coverage.covered`, including the conjugate
layouts, and from the frozen kernels. It builds the command for each case from the methodology,
which maps each problem to the bench's type and transpose flags. Each command template must bind
the placeholders that its step requires.

The baseline and zero-shot commands use the corresponding paths in `library_dirs`, both relative
to the job directory. If you need different paths, override both before you run
`evaluation plan`.

Save the `--help` output of the bench that you will run in `bench-help.txt`. When you pass that
file with `--bench-help`, `evaluation plan` checks every flag in the methodology against that
bench. If you omit `--bench-help`, the plan records `flags_validated: false` and `acceptance`
reports `bench_flags` as unavailable.

Pass the acceptance criteria from step 8 with `--acceptance-criteria criteria.json`.

`--dataset` registers an external dataset as held out. Omit the option if you have no such
dataset. The dataset file must have been under a deny path during synthesis in step 4.
`evaluation plan` records the file's sha256 and whether the read guards for the session and each
worker denied access to the file. Kintsugi does not plan or check any of the held-out dataset's
cases. The server cannot register the dataset, because it never reads files under its deny paths.

`evaluation plan` prints `plan_sha256` followed by the sha256 of the published plan. Save the
digest outside the job directory so that you can use it in steps 10 and 11 and verify later that
the plan has not been replaced.

### Diagnostic plans

The first line that `evaluation plan` prints identifies the plan as an acceptance plan or a
diagnostic plan. If the plan is diagnostic, the job cannot pass the acceptance check, and the
command prints one `diagnostic:` line per reason.

If the freeze is incomplete, you can publish only a diagnostic plan. To publish it, pass
`--acknowledge` with the exact JSON list of reasons from the verdict printed in step 7.

A plan is also diagnostic if the methodology omits a run-time condition that a library supports.
The default methodology covers every condition supported by a stock library. It takes the host
alpha and padding values from the product dashboard and uses the bench's default workspace. Each
library's base cases already measure performance with [these values](evaluation-methodology.md),
so the plan adds no timing cases for them. If a library has no batched base case, its row in the
plan shows that no timing case covers strided batches. To run the benchmark with a different
value, [override the setting](../evaluation-settings.md).

If a base case does not issue the library's base request, the plan is diagnostic.
`evaluation plan` prints a separate `diagnostic:` line for the mismatch and lists the run-time
conditions.

## Step 10. Run the plan on a GPU outside Kintsugi

Kintsugi does not launch GPU jobs. The plan specifies the load-proof command in
`steps.library_load_proof` and one timing entry per case on each side in `steps.timing`.

1. Run the load-proof command from the job directory. If you use the default command, run it
   before you build either library, to confirm that the logic files are the ones that the freeze
   sealed. The default command checks the frozen logic files against `libraries.sha256` and needs
   no built library.
2. Build the baseline and zero-shot libraries from the same source. For the zero-shot build,
   replace only the frozen libraries' logic files in every CU and chip-ID directory for the target
   architecture. Stage each library in the directory that the plan specifies for it.
3. For each side, collect the evidence specified in `library_load_proof.evidence`. If you use the
   default methodology, run that side's command once with `HIPBLASLT_LOG_LEVEL=4` before timing
   it, and record the sha256 of every file in the directory shown in the log.
4. From the job directory, run each timing command with the `options` from its plan entry
   unchanged. Follow the plan's `uid_capture` instructions to record the UID of the kernel launched
   for each case on both sides.
5. Write the results as `.json` files in one directory. Each file contains an array of rows.

Kintsugi reads at most 512 files and 64 MiB in total from that directory, so put several rows in
each file. A full plan exceeds the limit if you write one file per row.

Include the entry's `id`, the `freeze_digest`, and the `plan_sha256` in every row. For timing
rows, copy the entry's `options` unchanged and add `time_us` and `solution_uid`. In the load-proof
row, `loaded_sha256` lists the sha256 of every logic file used to build the zero-shot library, and
`record` checks that this list includes every digest in `libraries.sha256`. Keep the evidence
specified in `library_load_proof.evidence` with your run records, separate from the result rows.

The plan does not include a correctness test, and no row contains a pass or fail verdict for a
kernel.

## Step 11. Record the results and run the acceptance check

Run `record` and [`acceptance`](../../advisor/zeroshot/acceptance.py) on the CPU with the
`plan_sha256` from step 9. Kintsugi needs the scorer from step 2 to rank kernels during dispatch
replay, so use the environment from step 4.

```
python3 -P -m kintsugi.advisor.zeroshot.evaluation record <out_dir> <results dir> --plan-sha256 <plan_sha256>
python3 -P -m kintsugi.advisor.zeroshot.acceptance <out_dir> --plan-sha256 <plan_sha256> \
    --result-set-sha256 <result_set_sha256>
```

### Recording the results

`record` checks the rows against the plan and requires one result per planned step. Include the
options you used, the UIDs of the kernels that ran, and the library-load proof. `record` replays
the runtime's dispatch for every timed case. On each run, it writes `evaluation/results.json` and
saves the rows as a new result set under `<out_dir>/evaluation/result-sets/`. The acceptance check
evaluates only the latest result set.

`record` prints `checks_passed` and exits with status 0 only if every check passes. Otherwise, it
prints `checks_failed` and lists the reasons. It also prints the number of the stored result set
and its `result_set_sha256`, which you keep with the `plan_sha256`.

`record` reports a row as malformed and does not store it if a number is out of range or a field
has the wrong type. It rejects a results file that repeats a JSON field.

In the results, `kernel_match` reports whether every timed case launched the kernel that the CPU
replay selected. Kintsugi cannot replay the baseline library's dispatch on the CPU (see
[Limitations](limitations.md)), so `record` prints `checks_failed` and identifies
`baseline_kernel_match` as unavailable. The acceptance check reports `baseline_kernel_match` as
unavailable, which does not count as a pass.

### Acceptance check

`acceptance` is advisory and makes no changes. It recomputes the freeze and the verdict, rechecks
the problem-type coverage, and repeats the trace review from step 6.

The digest of the published plan must match `plan_sha256`, and the digest of the recorded result
set must match `result_set_sha256`. Besides verifying both digests, `acceptance` derives the plan
and the results again. It compares the kernels that ran with those selected by the CPU replay and
evaluates the acceptance criteria against the recorded measurements. `acceptance` reports pass,
fail, or unavailable for each check and exits with status 0 only if every check passes.

Neither command reads a pass or fail verdict for a kernel, because Kintsugi treats every
configuration that TensileLite accepts as valid. If a kernel produces an incorrect result, fix the
codegen or validation bug in TensileLite.

## Command line or MCP tool

For the checks in steps 7 to 11, the MCP tools and their command-line counterparts call the same
functions and write the same files. The [MCP tools](mcp-tools.md) work only in the session that
built the job, so use the command line after the server exits.

- The trace is complete only after the server has exited.
- You cannot look up a job after its server has exited.
- A server never reads a dataset under one of its deny paths.

For step 6, you can use `kintsugi_strace_review` to review the trace, but only during the session
that built the job.

## Related pages

- [Build runbook, including builds on several hosts](runbook.md)
- [Publishing and the freeze](publishing.md)
- [Read guard, its audits, and the trace review](read-guard.md)
- [Evaluation sizes, plan, record, and acceptance check](evaluation.md)
- [Default evaluation methodology](evaluation-methodology.md)
- [Evaluation settings and how to override or replace the methodology](../evaluation-settings.md)
- [Steps enforced by the code and steps left to the operator](design-decisions.md)
- [Zero-shot MCP tools](mcp-tools.md)
- [Limitations of the evaluation tools](limitations.md)
- [Scripted gfx1201 GPU evaluations that predate these commands](case-study-gfx1201-evaluation.md)
