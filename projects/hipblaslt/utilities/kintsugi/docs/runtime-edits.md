# Runtime edits

A runtime edit changes how hipBLASLt launches a kernel that is already installed, so nothing is
rebuilt. Kintsugi plans these edits from a logic file, times each queued edit against the
unchanged kernel on a GPU, and exports the winning edits as a tuning overlay.

Each edit overrides `GlobalSplitU` or `WorkGroupMapping` for one exact row of the logic file.
[`tunable_parameters.json`](../../../tensilelite/tensilelite/Kintsugi/tunable_parameters.json)
lists the launch parameters that hipBLASLt can override. Wherever an overlay does not match,
hipBLASLt keeps the original kernel and its settings.

Run the commands on this page from `projects/hipblaslt/utilities`, with `$logic` set as in
[Getting started](getting-started.md#planning-edits-for-a-shipped-logic-file).

## Pipeline

Each stage after `candidates` reads the previous stage's output file. `prioritize` also reads
the plan that `candidates` writes.

| Stage | Command | Requirement | Output |
| --- | --- | --- | --- |
| Plan | `candidates` | TensileLite | Proposed edits for each exact row, with TensileLite's verdict on each edit |
| Forecast | `predict` | Origami | Predicted change in kernel time for each edit |
| Queue | `prioritize` | None | Report with the ordered queue |
| Measure | `benchmark` | GPU and `hipblaslt-bench` | Report with one measurement per queued edit |
| Export | `export` | None | Overlay CSV and a report listing the exported rows |

```sh
python3 -m kintsugi candidates --logic "$logic" --output candidates.json
python3 -m kintsugi predict --candidates candidates.json --output predictions.json
python3 -m kintsugi prioritize --candidates candidates.json --predictions predictions.json --output queue.json
python3 -m kintsugi benchmark --report queue.json --dry-run --output measured.json
python3 -m kintsugi export --report measured.json --overlay wins.csv   # exits with 3, because a preview has no row to export
```

For each exact row, the planner proposes one edit per parameter. It targets the parameter's
neutral value or, if the kernel already uses that value, an alternative value.
[Launch planner](planner/launch-planner.md) describes the proposals and the legality replay
behind each verdict.

Kintsugi includes forecasts in the report and the optimization graph but never uses them to
decide which edits to queue or in what order.

## Automatic splits

With `GlobalSplitU: -1`, hipBLASLt chooses the split at launch. The planner asks Origami to
select a grid for the kernel, the exact problem, and the device, then uses that grid's split as
the starting value for the edit.

hipBLASLt computes its split without reading Origami's value, so the two splits can differ. Even
when they differ, Kintsugi times the baseline launch with hipBLASLt's own split and the edited
launch with the override.

By default, the planner targets 1 when Origami selects a split greater than 1 and targets 2 when
Origami selects 1. Use `--target` to override the default. Kintsugi sorts the queued edits by
direction, which the planner determines from each edit's starting value and target. If Origami
selects 1 but hipBLASLt already splits at launch, the planner still classifies the proposed
split as an addition, so the default queue leaves it out.

To resolve an automatic split, the planner needs the CU count of the device and a version of the
`origami` Python package that has `hardware_t.get_simds_per_cu`. The planner reads the device's
CU count from `CUCount` in the logic file or from `--compute-units`. Use the count that HIP
reports, which `hipblaslt-bench` prints as `CUs`. If the CU count or a compatible `origami`
package is missing, the planner marks the row as unresolved and records the reason. It never
guesses a split. At measurement time, Kintsugi skips an edit of an automatic split if the GPU's
CU count differs from the count in the plan. For the grid selection query and the `origami`
installation steps, see [Automatic splits](planner/launch-planner.md#automatic-splits) on the
launch planner page.

## Running the pipeline in one command

`run` performs every stage of the pipeline. For a real measurement, choose an idle GPU that
matches the logic file and pass the path to the `hipblaslt-bench` executable with `--bench`.

```sh
python3 -m kintsugi run --logic "$logic" --bench ../build/release/clients/hipblaslt-bench \
  --devices 0 --limit 2 --receipts receipts --output measured.json \
  --html measured.html --overlay wins.csv
```

```text
4 candidates, 2 queued; measured 2: 1 win, 0 losses, 1 unresolved (1 unstable), 0 skipped, 0 errors; 1 overlay row
```

In the example summary, `unstable` counts the unresolved edits that failed the stability check.
`relaunches` counts the processes that Kintsugi restarts after a signal and appears in the
summary only when that count is nonzero.

Kintsugi writes `wins.csv` only if an edit wins, and it keeps that win even if another edit ends
in an error. Kintsugi never replaces an existing overlay, so name a file that does not exist
yet.

`--dry-run` previews the run with the timings in
[`fixtures/mock_timings.json`](../fixtures/mock_timings.json), and `--fixture FILE` replays
timings that you recorded. Kintsugi never exports the results of either preview.

## Measuring one edit

Select an edit by specifying its exact row and parameter with `--edit`. To override the
planner's proposed value, pass `--target`.

```sh
python3 -m kintsugi run --logic "$logic" --edit 0:GlobalSplitU --target GlobalSplitU=4 \
  --dry-run --output edit.json
```

To measure the edit, drop `--dry-run` and add `--bench` and `--receipts`.

For a parameter with a direction, such as `GlobalSplitU`, a removal sets the parameter to its
neutral value and an addition moves it away from that value. Kintsugi classifies all other
edits as changes. By default, it queues legal removals before changes and appends additions only
if you pass `--include-additions`.

With `--edit`, your selection replaces the default queue, so you can measure an addition without
`--include-additions`. Kintsugi reports an error if you name an edit that was not planned. Use
`--limit` to set how many edits Kintsugi takes from the front of the queue.

## Measurement method

Each queued edit goes through these steps on one GPU.

| Step | Description |
| --- | --- |
| Probe | hipBLASLt selects a kernel and writes a cache row with the full problem key, the build stamp, and the kernel's installed index. |
| Check | Kintsugi skips the edit if the solution UID differs from the UID in the plan or if hipBLASLt rejects the override. |
| Time | Kintsugi alternates between baseline and edited launches of the kernel at that index. `hipblaslt-bench` uses adaptive GPU timing for both. |
| Decide | Kintsugi compares the two timing series to determine whether the edit wins, loses, or remains unresolved. |
| Export | Kintsugi replays the decision, copies the problem key and the kernel identity from hipBLASLt's cache row, and adds the winning override. |

Each timing pair consists of one baseline launch and one edited launch. Use `--repeats` to set
the number of pairs per edit, which must be at least two.

An edit wins only when all of these conditions hold.

- Every timed launch reports `converged` or `stable`.
- Neither series has a spread above `--max-spread-pct`, where the spread is the sample standard
  deviation of the log times.
- The median gain is above `--noise-floor-pct`.
- The log speedup is above the combined spread of the two series.

An edit that is slower by the same margins is a loss, and anything else is unresolved. A known
bitwise failure prevents export. If `hipblaslt-bench` reports a validation failure for any
launch, Kintsugi records the edit as an error.

`hipblaslt-kintsugi benchmark --help` prints the default values for the timing options.

## Request and workspace

Unless you change the request with `--bench-args`, each launch passes alpha = 1 and beta = 0 as
host scalars and uses the same buffer for C and D. hipBLASLt replays an overlay row only for
this plain request, and only if it stores both scalars as floats. It stores them as doubles for
FP64 compute and as 32-bit integers for INT32 compute, so Kintsugi refuses to measure or export
the edits of a logic file with either compute type. A logic file with TF32 math on FP32 data is
measured with the compute type `xf32_r`.

Tuning with runtime edits uses a different timing method from
[zero-shot library evaluation](evaluation-settings.md). The two share the default workspace size
and the `hipblaslt-bench` names for real data types.

`--workspace` defaults to 134217728 bytes (128 MiB), which is the value of the `workspace_bytes`
parameter in the evaluation methodology and the default of `hipblaslt-bench` itself. At 128 MiB,
the probe may select a different kernel than it would with a larger workspace, and it may fail
to bind a kernel that requires more. If an edit exceeds the workspace budget, Kintsugi skips it
or records it as an error. Because workspace is allocated in whole tiles, a split can fit
hipBLASLt's 128 MiB cap and still require more than 128 MiB of workspace. Raise `--workspace` to
measure such an edit.

In MCP mode `gpu`, the sweep and the edits use the default workspace unless the request
specifies `workspace_bytes`. The sweep uses the plain request even though hipBLASLt requires it
only for overlay replay. It also passes any arguments specific to the problem type, such as an
alpha vector.

## Workers and receipts

Kintsugi starts one worker per GPU, up to the limit set by `--max-workers`. Each worker takes
the next edit from the queue, and the results stay in queue order. Kintsugi skips busy GPUs
unless you list them with `--devices` or pass `--devices all`. It always skips a GPU that
another Kintsugi run has reserved. Run one Kintsugi job per GPU on an otherwise quiet machine.

`--receipts DIR` saves the result of each edit as it finishes, so you can resume a run by
repeating the command with the same directory. When you resume the run, Kintsugi reads the
results of completed edits from their receipts. Pass `--retry-interrupted` to restart
interrupted edits and `--retry-errors` to restart failed ones. Each retry starts at the probe
and uses only samples from the new attempt.

Each receipt contains a digest of the inputs to its measurement.

- The plan
- The `hipblaslt-bench` executable
- The workspace size
- The arguments passed through `--bench-args`
- The values of `--repeats`, `--noise-floor-pct`, `--max-spread-pct`, and `--timeout`

If you resume a run with a different value for any input, Kintsugi reports a digest mismatch and
records the edit as an error. The digest includes the effective value of each option, whether
you supply it on the command line or accept the default. To resume a run that used 268435456
bytes of workspace, you must therefore pass `--workspace 268435456`.

The probe and each timed launch run as separate `hipblaslt-bench` processes. If a signal kills
a process before it writes a result, Kintsugi restarts just that process, up to
`--launch-retries` times. Kintsugi records the edit as an error if any process exceeds
`--timeout` or if a signal kills a process on its final attempt before it writes a result.
Kintsugi retries the whole edit only if you pass `--retry-errors` or `--retry-interrupted`.

## Overlay file

Kintsugi copies the original problem key and the identity of the installed kernel from
hipBLASLt's cache row. Each overlay row also contains these fields.

- The workspace
- One measured override
- The measurement digest
- Latency statistics
- A checksum

Before you start the application, export these variables.

```sh
export HIPBLASLT_TUNING_MODE=cache
export HIPBLASLT_TUNING_CACHE_PATH="$PWD/wins.csv"
export HIPBLASLT_TUNING_OVERLAY=1
```

Run the application with the same hipBLASLt build and device class that you used to measure the
edit. hipBLASLt applies an overlay row only if the problem key, the build, and the kernel match
the values recorded during measurement. If any check fails, hipBLASLt continues normal cache
replay without the edit. The section "Replaying a Kintsugi overlay" of
[Using hipBLASLt offline tuning](../../../docs/how-to/how-to-use-hipblaslt-offline-tuning.rst)
explains which workspace to allocate, which checks trigger the fallback, and how to confirm that
an edit ran.

## Limitations

- Kintsugi considers reports in order and follows the queue order within each report. For each
  full problem key, it keeps only the first win, and it never combines overrides.
- An overlay applies only to the exact hipBLASLt build and device class that were used to
  measure its edits.
- In the C++ extension, `algoGetHeuristic` approves an edit for a specific single-GEMM instance,
  problem, and kernel. Unless the caller sets explicit tuning, every launch that matches all
  three uses the edit, regardless of which call returned the algorithm. The C API and grouped
  GEMM never apply an edit.
- `hipblaslt-bench` passes explicit tuning to every GEMM that it initializes itself, so
  hipBLASLt applies no overlay to those launches. With `--partitions N` and the default
  `--algo_method heuristic`, the first partition can still launch with an edit.
- Forecasts have no effect on whether an edit is eligible or selected.

## Related pages

- [Launch planner](planner/launch-planner.md)
- [Optimization graph](optimization-graph.md)
- [Structural edits](structural-edits.md)
- [Evaluation settings](evaluation-settings.md)
- [Exit codes](overview.md#exit-codes)
- [Overlay replay in hipBLASLt](../../../docs/how-to/how-to-use-hipblaslt-offline-tuning.rst)
