# Stage records

A zero-shot build records timings for every library stage and every job stage. Use these records to
see which stages take the most time, to track the peak resident memory during the run, or to compare
two builds of the same request.

## Timing section

The recorder in [stages.py](../../advisor/zeroshot/stages.py) adds a `timing` section to every
library record and to the job record. The section identifies the monotonic clock as its time source,
reports the CPU counts that the build saw, and lists the stages in order with a total. The generated
[API reference](../api-reference.md) lists the name of the `timing` schema and documents the
recorder.

Two builds of the same request record the same stages in the same order, with the same counters.
Only the measurements differ, so when the [identity check](job-identity.md) compares two frozen
jobs, it compares everything else in these records.

## Stage measurements

Each stage records its wall time and three CPU times. The process CPU time includes every thread,
while the thread CPU time covers only the thread that records the stage. Only descendants that exit
and are reaped during the stage contribute to the children's CPU time.

Each stage also records peak resident memory separately for the process and for its reaped
descendants. Both peaks cover the run so far, because the operating system reports no peak for a
single stage.

`workers` is the pool size that the driver chose for the stage. It limits how many
[library or probe processes](workers-and-budget.md) the stage may run at once, but it does not
reserve CPUs. The recorder increments `processes_started` when a `subprocess` or `multiprocessing`
call that starts a child process returns successfully. A failed launch does not count, but a pool
worker counts even if it dies later.

The recorder writes null for a measurement that is unavailable. `processes_started` needs
`sys.monitoring`, which Python has from version 3.12, so it is null on an older Python. A process
cannot count the children that its native code launches, so `native_processes_started` is always
null. Those processes, such as rocisa's assembler runs, still contribute to the children's CPU time.
Without the `resource` module, the children's CPU time and both peak memory values are null. The
build still records the wall time, the process CPU time, and the thread CPU time.

Process-wide measurements include every thread, so jobs that run together in one MCP server share
them.

In `cpus`, `machine` is the total number of CPUs on the machine, and `affinity` is the number of
CPUs that the process may run on. The recorder sets `available` to TensileLite's
`availableCPUCount`, which limits the affinity count by the cgroup quota and by `KUBE_CPU_REQUEST`.

## Stages of a library

| Stage | Work |
|---|---|
| `setup` | Oracle and epilogue probe |
| `mode` | Choice between MI (matrix-instruction) and MAC (vector) kernels |
| `sizes` | Shape sampling |
| `seeds` | Starting kernels |
| `search` | MAP-Elites search |
| `round` | One round of the selection check |
| `final_test` | Final test sample |
| `attach` | Attachment of required epilogue features |
| `write` | Writing the logic file |
| `check` | Loader and logic check |
| `publish` | Publishing the logic file |

For each round of the [selection check](selection-check.md), the recorder writes a separate `round`
stage that includes the round index. The `attach` stage is present only when epilogue features are
required.

Each stage also records the change in two search counters, one for oracle derivations and one for
calls to the scorer. Each `attach` trial uses its own oracle, so that stage also records the number
of trials and the number of derivations that those oracles perform. If a library fails, its record
still contains every stage that it reached.

## Stages of the job

| Stage | Work |
|---|---|
| `request` | Time from the tool call to the start of the job |
| `discovery` | Enumerating the architecture's problem types |
| `provenance` | Collecting the build record |
| `synthesis` | Building the libraries |
| `gate` | Problem-type coverage check |
| `record` | Assembling and writing the job record |
| `freeze` | Parsing the published files and sealing the job |
| `verify` | Verifying the freeze |
| `reverify` | Job runner's own check of the freeze |

Only MCP builds include the `request` and `reverify` stages. The `request` stage starts at the tool
call and not at the start of the job, because the server enumerates the problem types during this
stage, before it admits the job. The `synthesis` stage records the number of libraries along with
its measurements.

When the build writes `zero-shot-job.json`, `gate` is the last completed stage. The
[freeze](publishing.md) seals the file as written, with the
[`discovery` entry](#other-timing-entries) and the stages through `gate`. The later stages also
appear in the return value of `build_all` and, for MCP jobs, in `job.json`. The job's `elapsed_s`
stops before the freeze.

Both `gate` and `freeze` spend nearly all their time parsing logic files. The coverage check parses
the whole logic file of each MX library, and the freeze parses every published file. The `gate`
stage also probes the forms if nothing has probed them before.

Both stages keep `workers` at 1 even when [check processes](check-processes.md) parse the files in
parallel, because `workers` counts only library and probe processes. The recorder counts the
launches of the check processes in `processes_started`, and their CPU time is part of the children's
CPU time.

## Other timing entries

The `timing` section of a job also contains the entries `discovery`, `to_verdict_s`, and
`freeze_check`, which are separate from the list of stages.

Kintsugi takes the `discovery` measurements where it produces the matrix of problem types and the
forms. The entry contains the same measurements as a stage and two flags. On a disk cache hit,
`computed` is false. When the server reuses a result that it produced for another request, `in_run`
is false and the current job spends nothing on discovery.

`to_verdict_s` is measured on the monotonic clock from the start of the build until the verdict is
published. In an MCP build, the measurement begins at the start of the request.

When Kintsugi checks the freeze for the published verdict, `freeze_check` is `verified` on success
or `failed` on failure. Kintsugi records `skipped` if the build writes nothing or the freeze is
refused. The last line of output from the driver's command line ends with `(N s); freeze verified`
for `verified`, `(N s); freeze verification failed` for `failed`, or `(N s); not frozen` for
`skipped`.

## Related pages

- [Publishing and the freeze](publishing.md)
- [Check processes](check-processes.md)
- [Workers and the CPU budget](workers-and-budget.md)
- [Round loop and selection check](selection-check.md)
