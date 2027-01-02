# MCP server

The Kintsugi MCP server lets an agent or a script plan, build, and evaluate hipBLASLt kernel
libraries. Its tools rank the kernels for a problem type and write logic files. For each requested
size, the advisor selects the candidate kernel that measures fastest in `gpu` mode and the one
with the shortest predicted runtime in `analytical` mode. In `library` mode, it builds an Origami
library on the CPU. For a zero-shot build, which needs no GPU tuning and no existing logic, the
server can also plan, record, and check a GPU evaluation that runs outside the server.

Describe the problem to the agent in your own words. For example, you can ask it to "find the
fastest kernel for an fp16 GEMM with M = N = K = 4096 on gfx942" or to "build me an Origami
library for bf16 with bias at 80% or more, without any GPU, in twenty minutes".

The `mcp` command serves the advisor over [MCP](https://modelcontextprotocol.io) on stdin and
stdout. The server uses only the Python standard library, so it needs no MCP package.

## Registering the server

Add the server to your MCP client's configuration. Replace `<checkout>` with the path to the
repository and `<work directory>` with the directory where the server stores job files.

```json
{
  "mcpServers": {
    "kintsugi": {
      "command": "python3",
      "args": ["-P", "-m", "kintsugi.mcp", "--work-dir", "<work directory>"],
      "env": {"PYTHONPATH": "<checkout>/projects/hipblaslt/utilities:<checkout>/projects/hipblaslt/tensilelite"}
    }
  }
}
```

The `-P` option keeps a file in the client's working directory from shadowing a module. It needs
Python 3.11 or later, so remove it on Python 3.10.

If Kintsugi and TensileLite are [installed](getting-started.md#installation) in your client's
environment, set `"command": "hipblaslt-kintsugi"` and
`"args": ["mcp", "--work-dir", "<work directory>"]`. You get the same tools without `-P` or
`PYTHONPATH`.

## Modes

| Mode | Requirements | Behavior | Output |
| --- | --- | --- | --- |
| `gpu` | A GPU and `hipblaslt-bench` | The advisor ranks the candidate kernels and times the installed kernels at each size. For an exact row, it uses `run` to measure the [runtime edits](runtime-edits.md) that rank highest in the graph. | An Equality logic YAML with the fastest measured kernel for each size, and an overlay CSV if a measured runtime edit wins |
| `analytical` | CPU only | The advisor ranks the candidate kernels with an analytical backend and takes the fastest kernel for each size. | An Equality logic YAML |
| `library` | CPU only | Within the time budget, the advisor decides how many kernels to include in the Origami library and selects them. | An Origami (`Prediction`) logic YAML |

The agent asks for clarification if you omit the mode or give conflicting instructions about GPU
use. If you rule out GPU use, the server never runs the request on a GPU.

With `--no-existing-logic`, the server builds only
[zero-shot libraries](#zero-shot-libraries) and rejects calls to tools that read the logic tree.

## Kernel selection

On a server that reads the shipped logic tree, kernel selection starts at the advisor's entry
points in [`advisor/engine.py`](../advisor/engine.py).

### Candidate kernels

For each logic file of the target architecture, the advisor checks whether the header matches the
requested data and compute types, layout, bias, gradient, activation, auxiliary output, and
scaling. It takes the candidate kernels from the exact matches in a single device directory and
excludes handwritten and unchecked kernels. For each size, it also excludes the kernels whose
runtime predicates reject that size. If no file matches exactly, the advisor returns the closest
matches to the agent and explains how each differs from the request.

The advisor keeps an index of the headers in memory and on disk, so a later scan does not read
every header again. `KINTSUGI_CACHE_DIR` sets the cache directory.

### Backends

A backend predicts or measures the runtime of a kernel at a problem size. The default, `auto`,
selects `origami-analytical` if `origami-score` is installed and can model the device's
architecture and CU count. Otherwise, it selects `roofline`. In `analytical` and `library` modes,
the advisor selects kernels by these predicted runtimes.

The advisor uses its first-order `roofline` model to rank kernels for the architectures in the
hardware table of [`advisor/models.py`](../advisor/models.py). The model estimates loop time from
the iteration count, the peak matrix rate, and an assumed L2 bandwidth. It also accounts for tile
and wave quantization and the HBM bound. How closely its estimates match measured runtimes has
not been established.

The `origami-analytical` and `formocast` backends run Origami's analytical model and its
Formocast simulator through `origami-score`. Given a device record, the scorer can build a
profile for any architecture that Origami names, and it includes reference records for some
architectures. `formocast` is available only for devices with Formocast constants. For each
size, `roofline` shortlists 16 kernels for the selected Origami backend to score. Neither Origami
backend scores Stream-K kernels.

The `gpu` backend is available only in `gpu` mode. It uses `auto` to rank kernels before timing
them with `hipblaslt-bench`.

Build `origami-score`, the command-line interface to Origami's edit scorer, from
`shared/origami` as described in [Getting started](getting-started.md#requirements).
If a request names an Origami backend that cannot run for the device, the advisor returns an
error that explains why. It never falls back to another backend. For each architecture with a
scorer reference record, `origami_hardware` in `advisor/models.py` lists the CU count and
indicates whether Formocast has device constants.

Requests, logic files (`CUCount`), and plans use the CU count that HIP reports. The scorer
reports Origami's count, and `origami_hardware` lists the same count. On a device in WGP mode,
Origami's count is twice the HIP count. Kintsugi compares the two counts in HIP units. If the
scorer's device record includes device properties, Kintsugi reads the HIP count from that record.
Otherwise, it converts Origami's count with Origami's own ratio. The conversion needs Origami's
Python package. If Kintsugi cannot convert the count, it rejects the forecast and reports why.

If neither the request nor the logic file specifies a CU count, Kintsugi models the nominal
device. Both its CU count and the scorer's count are in Origami units, so Kintsugi compares them
directly.

### Library size

The advisor uses efficiency at each size to decide how many kernels to include. Efficiency is
the reference time divided by the kernel's time at that size. By default
(`efficiency_reference: best_kernel`), the reference is the fastest candidate's time at that
size. With an Origami backend, it is the fastest time on that size's shortlist. Set
`efficiency_reference: roofline` to use the roofline time of each size instead.

The advisor first builds a greedy cover. At each step, it adds the kernel that brings the most
additional sizes up to the target efficiency, which is 0.8 by default. The cover aims at every
size that at least one candidate kernel can bring to the target. Refinement then adds kernels for
as long as one more kernel raises the mean efficiency by more than 0.2 percentage points.
`max_kernels` or the time budget can stop either step early, and the result reports how many
sizes reached the target.

If you omit the sizes, the coverage set combines two grids over M, N, and K with the sizes that
the shipped logic of that problem type was tuned for. One grid uses logarithmically spaced values
from 64 to 16384, while the other uses the small and irregular values 1, 2, 53, 1013, and 5003.
Both grids are smaller for budgets under 120 seconds.

If every candidate's predicates reject a small or irregular size, the advisor excludes it from
the coverage set. Another family in the logic tree must handle that size. The result reports the
total number of excluded sizes in `small_or_irregular_outside_candidates_count` and lists the
first 20 in `small_or_irregular_outside_candidates`.

### Logic file checks

The advisor copies shipped kernels into the logic file. It assigns each copy a new `SolutionUID`
if it can import TensileLite's UID helper and omits `SolutionUID` otherwise.

Before the advisor writes the file, it loads the file with TensileLite's library loader. The
loader must keep every solution valid and report no type mismatch. In `gpu` and `analytical`
modes, the advisor also checks each row of the Equality file against the size predicates of the
row's kernel. An Origami file has no exact rows, so the advisor checks every coverage size
against the size predicates of every derived solution. If the selected kernel's derived
predicates reject a size, the advisor reruns kernel selection for that size. The result lists the
sizes that no derived solution accepts in `coverage.after_derivation`. If a kernel fails
validation, the advisor replaces it and checks the file again.

If the generator is installed, the advisor writes the file only if a selection remains and the
loader accepts it. Without the generator, the advisor skips the loader check, writes the
selection, and reports `unchecked`. It never overwrites an existing file.

The result's `outcome` is `built` when the loader accepts the file and the advisor writes it. It
is `written_not_loaded` when the advisor writes the file but cannot import a loader to check it.
The advisor reports `partial` if it writes a file after an early stop or with incomplete coverage
at the target efficiency. If no selection remains or the loader rejects the file, the advisor
writes nothing and reports `failed`.

The advisor writes the logic file without compiling the library. Follow the install hint in the
result to rebuild hipBLASLt with that file and benchmark the library.

### Time budget

For a library build, the default `time_budget_s` is 600 seconds. The advisor models kernel
runtimes until 60% of the budget has elapsed and selects kernels until the 80% mark. It uses the
remaining time to check and write the file. When a build stops early, the advisor reports the
reason and still checks and writes a logic file for any kernels it has selected.

### All data types

If you request "all data types" or set `all_types: true` without specifying an input type, the
advisor tries the input types in the architecture's logic. It handles each type in
`ALL_TYPE_INPUTS` in [`advisor/spec.py`](../advisor/spec.py) as if you had requested that type
alone. `kintsugi_parse_request` lists the types that the build will cover and explains why the
others are not supported. If no type is supported, the tool returns a question that gives the
reason for each type, and it does not recommend a build. If you also specify an input type or a
mode other than `library`, the parser asks you to clarify the request.

Each library goes into its own subdirectory. If you specify a time budget, it covers the whole
job. As each build starts, the advisor divides the remaining time equally among the input types
left to build. If you omit the budget, each type gets the default.

With `auto`, Origami can finish scoring a type's candidates without finding a usable kernel for
any size. This can happen when none of the kernels uses a matrix instruction. The advisor then
retries with `roofline` in the time left for that type and records both attempts in the same row.
If the first attempt runs out of time, the advisor skips the retry.

The result has `kind: library-set`. It contains one row for each input type and the full library
result of each type. A row lists the candidate logic files of its type, its
`efficiency_reference`, and its `reference`. If a type has only one candidate kernel,
`efficiency_reference: best_kernel` makes that kernel its own reference. Its efficiency is then
100% at every size with a score, so check `mean_roofline_efficiency` too.

## Tools and jobs

An agent usually starts with `kintsugi_capabilities`, which reports the available modes and
backends along with the status of the logic tree, TensileLite's loader, `origami-score`,
`hipblaslt-bench`, and the GPU device nodes. It then passes your request to
`kintsugi_parse_request` and gets back a structured request, the parser's assumptions, and any
questions for you. `kintsugi_find_logic` and `kintsugi_rank_kernels` inspect the candidates
without writing a file. The agent starts the job with `kintsugi_optimize_gemm` in `gpu` or
`analytical` mode and with `kintsugi_build_library` in `library` mode. It then polls
`kintsugi_job` for the job's state, progress, and result.

The server sends its instructions to the agent when the session starts. In response to
`tools/list`, it returns a description and an input schema for each tool. The
[generated reference](api-reference.md) contains the same list, which is built from the server's
tool table in [`mcp/tools.py`](../mcp/tools.py).
[Zero-shot MCP tools](zero-shot/mcp-tools.md) describes the tools that check and evaluate a
zero-shot build.

When a call starts a job or polls it with `kintsugi_job`, the server returns a record with the
job ID, state, and progress. Once the job finishes, the record also includes `result`. A call
that starts a job waits up to `wait_seconds` for the result. If you omit `wait_seconds`, the
limit is the server's `--wait` setting, which is 50 seconds by default. `kintsugi_job` does not
wait unless the call sets `wait_seconds`. The server answers such a poll even when all call
threads are busy or a batch contains a long-running call.

The server checks the arguments of a call against the tool's schema before anything runs. It
writes files under the work directory, one directory per job, unless `output_dir` names a new or
empty directory inside the work directory. Rankings and completed advisor results are
`kintsugi.advisor/1` documents. Each contains a `backend` field and an `evidence` field set to
`analytical` or `measured`.

Use the `optimize-gemm` prompt to start a conversation about GEMM optimization or
`build-library` to start one about a library build. When the client closes stdin, the server
gives the requests in flight a short grace period and then cancels the running jobs.

## Server options

Run `hipblaslt-kintsugi mcp --help` to list the server options and their defaults. Several
defaults can come from an environment variable, which the help text or the
[generated reference](api-reference.md) shows.

When you start the server, you can set the work directory with `--work-dir`, the logic tree with
`--logic-root`, and the benchmark with `--bench`. Tool calls cannot override these settings or
the values of `--no-existing-logic`, `--cpu-budget`, `--coverage-cache`, or `--evaluation-root`.

Use `wait_seconds` to override `--wait` for a single call. A library build can add its own
required settings to the server's, and an evaluation call can override or replace the server's
methodology for a single plan.

With `--no-existing-logic`, every library build is zero-shot, and the server never reads a logic
tree or a built library that already exists. Its [file-read audit](zero-shot/read-guard.md)
refuses and records any attempt at such a read. The option also turns `--require-masks` on by
default, so the server refuses to start unless `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, and
`CUDA_VISIBLE_DEVICES` are all `-1`. `--no-require-masks` turns that check off.

`--required-settings` requires `--no-existing-logic` and accepts JSON such as
`{"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"}`. These requirements apply to
every library in every zero-shot build during the session. To add
[required settings](zero-shot/required-settings.md) for one build, pass them in the
`required_settings` argument of `kintsugi_build_library`. Both sets then apply, and conflicting
values for the same kernel parameter cause an error.

`--cpu-budget` limits the number of CPUs that the server's zero-shot builds use together, and
`KINTSUGI_CPU_BUDGET` sets the same limit. If you set both, the smaller one applies. If you set
neither, the builds share every CPU that the server process may use. The budget counts one CPU
slot for each process that computes. A library that is being synthesized holds one slot, and a
helper process lent to a library holds one only while it has work. The Slurm allocation,
available memory, and open file limit cap the budget in every case.
[Workers and the CPU budget](zero-shot/workers-and-budget.md) explains how these caps apply and
how the builds share the slots.

With `--coverage-cache`, the server keeps the zero-shot problem-type matrix in a
[coverage cache](zero-shot/coverage-cache.md) on disk. The cache is keyed by the architecture,
toolchain, generator, sources, and scorer.

The evaluation tools can read results and datasets from the work directory and from the
directory that `--evaluation-root` names. Use `--evaluation-methodology` to supply a methodology
for the server or `--evaluation-overrides` to change the shipped defaults. An evaluation call
can override or replace the resulting methodology for a single plan.
[Evaluation settings](evaluation-settings.md#changing-the-methodology) explains how these layers
combine.

## Scripts for a zero-shot build

The benchmarks package does not install the zero-shot build scripts, so run them from a source
checkout. Each script lists its options with `--help`.

[`scripts/mcp-server.sh`](../scripts/mcp-server.sh) starts
`python3 -m kintsugi.mcp --no-existing-logic` in the environment set up by
[`scripts/test-env.sh`](../scripts/test-env.sh). The setup script adds the checkout to
`PYTHONPATH`, hides GPUs from the runtimes, and uses `KINTSUGI_ROCISA` to locate `rocisa`. Put
server options such as `--work-dir` after the options for `mcp-server.sh`, and the script
forwards them to the server. On request, `mcp-server.sh` runs the server under `strace` and
writes the trace that `attest` reviews. It can also hide GPU device nodes from the server and its
workers. The server reads `KINTSUGI_SCORER` and `KINTSUGI_DENY_PATHS` as it does without the
script.

[`scripts/mcp_client.py`](../scripts/mcp_client.py) starts the server command that you give it
and drives a single build.

1. The client calls `kintsugi_capabilities` to learn what the server can do, including whether
   `library` mode is available.
2. After trimming leading and trailing whitespace, it sends your request to
   `kintsugi_parse_request`.
3. If `library` mode is available and the parser returns a ready request for that mode, the
   client sends the same text to `kintsugi_build_library`. Neither call includes a structured
   override. The client leaves all other response checks to you.
4. Once the build starts, the client polls `kintsugi_job` until the job ends, then calls any
   tools you specified for that job, such as `kintsugi_freeze_check`.

The client keeps every message of the session and saves each answer as a file of its own. Its
output directory must not hold an earlier session. The client stops if the server asks a
question, and it exits with status 0 only if the job succeeds and every subsequent tool responds.

When the job ends, the client prints the support table from `result.support_matrix.text` in the
job record. Each data type has a row labeled `input->output/compute` with one cell per
transpose. The table includes NN, NT, TN, and TT for all types, plus NC, CN, TC, CT, and CC for
complex types. For a built library, the cell reports the kernel count and whether the selection
check passed. If there is no library, the cell indicates whether the build failed, the library
was not requested, or the case is not supported. For each transpose, the table also counts the
MX cases that have a library. After the table, the client prints the directory where the server
wrote the logic files, and its last line reports how the job ended.

The [build runbook](zero-shot/runbook.md) shows how to run the server and the client together.

## Zero-shot libraries

With `--no-existing-logic`, the server builds every library on the CPU without reading existing
logic files or built libraries. These zero-shot builds never run a kernel on a GPU, even for
tuning. TensileLite generates the candidate kernels. To select among them, the advisor uses
Origami's latency model for matrix-instruction kernels and its own roofline model for vector
kernels.

Kintsugi enumerates the problem types by probing every entry in TensileLite's typed-GEMM table
with every transpose combination of A and B on the target architecture. It builds a library for
each supported combination of data types and layout. Kintsugi then checks the resulting
libraries against the table, records a verdict, and freezes the build files. The verdict
(`checks_passed`, `checks_failed`, or `failed`) determines the job state.

The tools that follow the build verify the freeze, and then plan, record, and check a GPU
evaluation that runs outside the server. Each tool refuses to run when its precondition fails.
Kintsugi treats configurations that TensileLite accepts as valid, and none of these tools checks
kernel output.

The zero-shot pages describe each part of the method.

| Topic | Page |
| --- | --- |
| Goal, constraints, flow of a build, and terms | [Zero-shot overview](zero-shot/overview.md) |
| Enumeration of the problem types and the meaning of each status | [Problem types](zero-shot/problem-types.md) |
| Additional forms of a data type requested with `variants`, such as scaled or converted inputs | [Request forms](zero-shot/request-forms.md) |
| MX cases, which `kintsugi_mx_support` reports stage by stage | [MX cases](zero-shot/mx-cases.md) |
| Request parsing and clarification rules | [Requests](zero-shot/requests.md) |
| Required settings for every kernel in a library or for its epilogue | [Required settings](zero-shot/required-settings.md) |
| Build checks, verdict, and freeze | [Publishing](zero-shot/publishing.md) |
| Shared CPU budget for builds on the same server | [Workers and the CPU budget](zero-shot/workers-and-budget.md) |
| Stage timings in each library record and the job record | [Stage records](zero-shot/stage-records.md) |
| File-read audit and external trace review with `kintsugi_strace_review` | [Read guard](zero-shot/read-guard.md) |
| Build identity checks for two jobs with `kintsugi_job_identity` | [Job identity](zero-shot/job-identity.md) |
| Build and evaluation tools by stage | [Zero-shot MCP tools](zero-shot/mcp-tools.md) |
| GPU evaluation planning, recording, and acceptance check | [Evaluation](zero-shot/evaluation.md) |
| Build commands in execution order | [Build runbook](zero-shot/runbook.md) |
| Zero-shot build and GPU evaluation for gfx1201 | [gfx1201 case study](zero-shot/case-study-gfx1201.md) |

The [index](index.md#zero-shot-libraries) lists every zero-shot page.

Kintsugi can still read records that use old key or value names. If a job stores result sets in
`evaluation/ingests/`, the former name for `evaluation/result-sets/`, Kintsugi continues to use
that directory. The renaming rules are in
[`advisor/zeroshot/names.py`](../advisor/zeroshot/names.py).

## Evaluation methodology

Kintsugi ships a default methodology for timing the frozen libraries, so you can plan a
zero-shot evaluation without supplying one. [Evaluation settings](evaluation-settings.md) lists
the settings and explains how to print, override, or replace them. For the evidence behind each
default, see [Evaluation methodology](zero-shot/evaluation-methodology.md).

## Related pages

- [Getting started](getting-started.md)
- [Runtime edits](runtime-edits.md)
- [Zero-shot overview](zero-shot/overview.md)
- [Evaluation settings](evaluation-settings.md)
- [API reference](api-reference.md)
