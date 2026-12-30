# Zero-shot runbook for building a library

Build the zero-shot library for your target architecture on the CPU. Whether you run the build
yourself or use an agent, follow steps 0 to 5 in order and keep the evidence that the build read no
existing logic. Then [check and evaluate the frozen job](runbook-evaluation.md) in steps 6 to 11.

The [zero-shot overview](overview.md) explains the method, its goal, its constraints, and its
terms. The other zero-shot pages explain what each step does and why. Of these,
[Design decisions](design-decisions.md) lists which steps the code enforces and which are left to
you. The experiment in the [gfx1201 case study](case-study-gfx1201.md) led to this procedure but
did not follow these steps.

## Procedure

Only step 10 needs a GPU, and Kintsugi does not run that step. You run every other step on the
CPU, from the command line or through MCP.

| Steps | Task | Environment | Page |
|---|---|---|---|
| 0 to 2 | Setting up the prerequisites, committing the per-architecture code, and building the scorer | CPU | This page |
| 3 | Probing coverage | CPU, command line | This page |
| 4 and 5 | Starting the server under `strace` without existing logic, building over stdio, and stopping the server | CPU, MCP | This page |
| 6 and 7 | Checking the records, reviewing the trace, and verifying the freeze | CPU, command line | [Evaluation runbook](runbook-evaluation.md) |
| 8 and 9 | Writing the acceptance criteria, drawing the evaluation sizes, and publishing the plan once | CPU, command line | [Evaluation runbook](runbook-evaluation.md) |
| 10 | Running the plan | GPU, outside Kintsugi | [Evaluation runbook](runbook-evaluation.md) |
| 11 | Recording the results and running the acceptance check | CPU, command line | [Evaluation runbook](runbook-evaluation.md) |

Outside the commands, paths that start with `projects/` or `shared/` are relative to the
repository root, and all other package paths are relative to
`projects/hipblaslt/utilities/kintsugi/`. In the commands, `ARCH` is the target architecture and
`<out_dir>` is the job's output directory, which step 6 describes.

## Step 0. Pin and record the prerequisites

- The ROCm compiler and assembler for the target must be installed, and `--offload-arch` must
  accept the architecture.
- You need a rocisa build, and `PYTHONPATH` must include its directory along with
  `projects/hipblaslt/utilities` and `projects/hipblaslt/tensilelite`.
- Python must be version 3.11 or later, with NumPy, SciPy 1.9 or later, and PyYAML. The `zeroshot`
  extra in `pyproject.toml` lists the Python packages, and SciPy supplies the HiGHS solver behind
  `milp`.
- The scorer is Origami's `edit_delta` component, which includes the `origami-score` executable.
  You need nanobind to build it from `shared/origami` in step 2.
- The job records the source commit, so build from a Git checkout. Without a checkout, the verdict
  is `checks_failed`.

The script paths start with `kintsugi/`, so run the commands from `projects/hipblaslt/utilities`.
For the `cd` command in step 4, start at the repository root.

Use the Python options shown in each command. `-P` requires Python 3.11 and prevents Python from
prepending the current directory to its module search path. A Python file of your own in
`projects/hipblaslt/utilities` can still shadow a module, because `PYTHONPATH` includes that
directory.

Record the compiler version, the versions of the Python dependencies, the source commit, and the
sha256 of the `origami-score` executable and of the `_origami_edit_delta*.so` file beside it.

Apply the device isolation from step 4 to every CPU step, including the coverage preflight.
Importing a module linked against HIP, such as Origami or rocisa, opens the device node even for
CPU-only work.

## Step 1. Commit the per-architecture code before the build

For a new architecture, commit the following source changes before the build so that the job
records a revision that includes them.

- Add Origami's constants for the architecture and its matrix-instruction latency table. The
  profile comes from Origami and a device record, so neither the scorer binding nor the Python
  code lists architectures.
- Provide a [device record](scoring.md) of kind `properties` with the fields that HIP reports for
  the target device. Pass the record through `KINTSUGI_DEVICE_PROPERTIES`, or add it to
  `shared/origami/edit_delta/devices.json` and rebuild the scorer.
- Set the record's `uniformSummationOrder` if the handle's summation-order default changes for the
  architecture. A test checks the reference records against the handle's rule.

If the device record is nominal or missing, `device_profile.status` is `nominal` or `unknown`.
Neither status confirms that the profile matches the runtime, so the acceptance check requires a
successful replay of the kernel selection for `device_profile`. The `matches_runtime` status
waives that requirement only for `device_profile`. Every job still needs a successful replay to
pass `kernel_match`.

The tests need no per-architecture work, because the profile tests and the runtime-pick tests in
`tests/test_profiles.py` iterate over the architectures that the scorer reports.

Check these architecture-specific items while you write the code.

- wave64
- MFMA shapes per type
- FNUZ fp8 on gfx942
- XCD count and `WorkGroupMappingXCC`
- LDS rate (`LDS_BYTES_PER_CLOCK`)
- fp32 and fp64 becoming matrix-instruction types that Origami scores
- chip-ID predicates on gfx950
- layout of the logic directory

## Step 2. Build the scorer at the source commit

1. Configure `shared/origami` with CMake and `-DORIGAMI_BUILD_EDIT_DELTA_CLI=ON`, then build it.
2. Set `KINTSUGI_SCORER` to the path of the `origami-score` executable.

Kintsugi sorts the `_origami_edit_delta*.so` files beside `origami-score` and loads the first one.
It rejects the module if its `RANK_PARITY` is below the minimum required by
[`scoring.py`](../../advisor/zeroshot/scoring.py) or if a required entry point is missing. The
error reports both `RANK_PARITY` values or identifies the missing entry point. In either case,
rebuild the scorer at the same commit as the sources.

The scorer build reads TensileLite's type table from `projects/hipblaslt/tensilelite/rocisa`, so
set `-DORIGAMI_TENSILELITE_ROCISA_DIR` if the table is in another location.

## Step 3. Probe coverage first

Before any build, run the command-line coverage probe in
[`coverage.py`](../../advisor/zeroshot/coverage.py). [Problem types](problem-types.md) explains the
probe and its verdicts.

```
python3 -m kintsugi.advisor.zeroshot.coverage --arch ARCH --variants --output probe.json
```

The exit status is 0 when coverage is complete, 1 when it is incomplete, and 2 when there is no
verdict, for example because the types cannot be enumerated or the toolchain is broken.

Resolve every case in which the probe reports a type as not buildable or undetermined, or reports
a check error. Depending on the cause, correct the scorer profile, widen the search, or fix
TensileLite. Never exclude a type by hand.

## Step 4. Start the server without existing logic

Set all three device masks and the deny paths, hide the device node, and run the server under
`strace`. The server checks only the masks and refuses to start if any are missing. Workers set
only `HIP_VISIBLE_DEVICES` by default.

```
cd projects/hipblaslt/utilities
export PYTHONPATH=$PWD:$PWD/../tensilelite:<rocisa build dir>
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
export KINTSUGI_SCORER=<path>/origami-score
export KINTSUGI_OPERAND_BUDGET_BYTES=<bytes of device memory the operands may use>
export KINTSUGI_DENY_PATHS=<earlier runs>:<installed libraries>:<evaluation data>
<hide the device node> strace -f -y -e trace=%file,%process,chdir,fchdir -o TRACE \
    python3 -P -m kintsugi.mcp --work-dir FRESH_DIR/work --no-existing-logic --wait 50
```

To hide a device node, bind-mount `/dev/null` over it in a user namespace and a mount namespace.
Hide `/dev/dxg` on WSL, and hide both `/dev/kfd` and `/dev/dri` elsewhere.

`attest` uses the process events that `%process` selects (clone, fork, exec, and exit) to tie each
worker to the server, so the trace must include them. Do not quiet the trace, because `-qq` drops
the exit lines. Write the trace with `-o`, and keep `-y`, which prints the descriptor paths that
resolve relative opens and expose links. A trace taken with `-f -qq -e trace=%file` cannot be
attested.

Put the evaluation data under one of the deny paths at this point. The plan in step 9 can then
show that the build was denied access to that data.

The wrapper script [`mcp-server.sh`](../../scripts/mcp-server.sh) runs the same command from any
directory.

```
kintsugi/scripts/mcp-server.sh --trace TRACE --hide-device NODE --work-dir FRESH_DIR/work
```

The wrapper sets the masks and `PYTHONPATH`, and it reads the location of the rocisa build from
`KINTSUGI_ROCISA`. It hides each existing NODE and uses the same `strace` options to run the
server with `--no-existing-logic`. You still have to set `KINTSUGI_SCORER` and
`KINTSUGI_DENY_PATHS` yourself.

## Step 5. Build over stdio and stop the server

The client and the server exchange newline-delimited JSON-RPC messages. Send the client's
messages in the order shown. Where a comment follows a message, it describes what to check in the
reply or what to do next.

```jsonc
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"client","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"kintsugi_capabilities","arguments":{"arch":"ARCH"}}}
// Check no_existing_logic == true, modes.library.available == true and
// modes.library.origami_ranking["ARCH"].available == true. Its device_profile.status is
// "matches_runtime", "nominal" or "unknown". The acceptance check always needs a passing
// kernel match, and only "matches_runtime" passes its device_profile check without one.
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"kintsugi_parse_request","arguments":{"description":"<the request, with ARCH>"}}}
// Check ready == true and source == "zero-shot". Read data_types, coverage.passes and
// effective_request.
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"kintsugi_build_library","arguments":{"description":"<the same text>","wait_seconds":30},"_meta":{"progressToken":"build"}}}
// The reply is {"job_id":"<JOB>","state":"running",...}.
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"kintsugi_job","arguments":{"job_id":"<JOB>","wait_seconds":600}}}
// Repeat while state is running. Save the final reply as build-result.json.
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"kintsugi_problem_type_support","arguments":{"job_id":"<JOB>"}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"kintsugi_freeze_check","arguments":{"job_id":"<JOB>"}}}
// Then close stdin. The server stops and closes its audit, which completes TRACE.
```

### Rules for the session

The request is one plain-English sentence, such as the one quoted in the
[gfx1201 case study](case-study-gfx1201.md#request). Send the sentence exactly as written and
do not add structured overrides. [Requests](requests.md) describes how the server interprets the
request.

Read each tool's answer from `result.structuredContent` and handle the following cases
separately.

| Reply | Meaning |
|---|---|
| JSON-RPC `error` | The parameters are invalid, for example because of an unknown property. |
| Result with `result.isError == true` | The tool reported an error. |
| Normal answer that contains `needs_input` | The server is asking a question. |

The job state follows the [verdict](overview.md#job-verdict), so only a complete, frozen job
reaches `succeeded`. The first text block of the reply is `CHECKS PASSED`,
`CHECKS FAILED: reasons`, or `FAILED: reasons`. Report the entire first text block verbatim. Before
you claim that the build covers the whole architecture, also check that `scope.all_types=true` and
`coverage.scope="architecture"`.

Stop the server after the freeze check, because the trace review in step 6 needs the complete
trace and the remaining steps use the command line. You can look up a job only in the session that
built it and publish its plan only once, in step 9.

### Client script

The client script [`mcp_client.py`](../../scripts/mcp_client.py) makes the same calls, except
that it requests the capabilities without `arch` and therefore receives them for every
architecture. It saves the transcript and each answer in DIR, which must not contain files from an
earlier session.

```
kintsugi/scripts/mcp_client.py --out DIR --request-file REQUEST.txt \
    --then kintsugi_problem_type_support --then kintsugi_freeze_check \
    -- kintsugi/scripts/mcp-server.sh --trace DIR/trace --hide-device NODE --work-dir DIR/work
```

Before the build, the client checks the following conditions.

- The server lists every tool that the client calls.
- Each planned call uses only argument names allowed by the tool's advertised schema, supplies
  every required argument, and respects the schema's numeric bounds.
- The capabilities report `modes.library.available` as true.
- The parsed request is `ready`, and its mode is `library`.

In `capabilities.json`, manually check `no_existing_logic` and the `origami_ranking` entry for
your architecture, including its `device_profile`. Also check `source`, `data_types`,
`coverage.passes`, and `effective_request` in `parsed-request.json`.

The client treats a reply that contains `needs_input`, or a parsed request that is not `ready`, as
a question from the server and stops. When the job ends, the client prints a support table of
build results by data type and transpose, followed by the verdict line. It exits with status 0
only if the job state is `succeeded` and every `--then` tool answered.

The client passes the current session's job ID and the JSON object after `=` to each `--then`
tool. The arguments in that object cannot override the job ID. Use `@FILE` in place of the object
to read it from a file. If you name a tool twice, the client saves the second answer as
`<tool>-2.json`.

## Building on several hosts

Steps 4 and 5 run on one host, but you can use [`driver.py`](../../advisor/zeroshot/driver.py)
from the command line to build the same job on any number of hosts. Once each host has built its
share of the libraries independently, merge the shares into one job with a single command.
[Shares](shares.md) describes the design.

### Host requirements

Use the same checkout and Python environment at the same path on every host. The ROCm
installations must match across hosts, including the compiler, the HIP version, and the libraries
that they load. Set the CPU-only variables from step 4 on each host.

Use the same value on every host for each `KINTSUGI_*` variable except the following.

- `KINTSUGI_CPU_BUDGET`
- `KINTSUGI_WORKER_MEMORY_MB`
- `KINTSUGI_COVERAGE_CACHE`
- `KINTSUGI_MX_WORKERS`
- `KINTSUGI_CACHE_DIR`

Also use the same values on every host for all [variables that the generator reads](shares.md),
including `Tensile_*`, `TENSILE_*`, `ROCM_VERSION`, `ROCM_PATH`, and `HIP_PATH`.

During the build, the hosts can share read access only to a coverage cache created with
`--prepare`. The share and merge commands each print one line explaining that they ignore
`KINTSUGI_COVERAGE_CACHE`. Both reject a cache directory inside `<out_dir>` or `<out_dir>.shares`.

Unset the compiler launchers (`Tensile_ASM_COMPILER_LAUNCHER` and `Tensile_CXX_COMPILER_LAUNCHER`)
and the generator's debug switches (`ENABLE_DEBUG_STINKYTOFU_ASM` and
`ENABLE_DEBUG_STINKYTOFU_LOGICAL`), because a share and the merge refuse to start when any of them
is set.

`<out_dir>` must not exist yet, and it must not be inside the Kintsugi package, the generator, or
the rocisa module. Use the same parent path for `<out_dir>` on every host. All hosts must resolve
any symbolic links in that path identically, so that `<out_dir>` resolves to the same path
everywhere. Kintsugi records the resolved path to `<out_dir>` and includes it in the plan's
digest. If a host resolves `<out_dir>` differently, the merge rejects that host's share and prints
this message.

```
build again share K (<its directory>: it was built for the job '<that path>': every host must resolve the job to one path, and this one resolves it to <path>)
```

Keep the path short, because a share stages its libraries under
`<out_dir>.shares/K-of-N/<16 hex digits>/tree/<name of out_dir>`. The share refuses to start if
the length of that staging path plus 1024 bytes exceeds the host's path length limit.

### Commands

If you want a prepared coverage cache, run the probe once for ARCH before you build the shares,
and save the results in a directory that every host can read.

```sh
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --coverage-cache <cache_dir> --prepare
```

Then pass `--coverage-cache <cache_dir> --read-only-cache` to every share and to the merge.

Build the N shares in any order on any host. Share K writes to
`<out_dir>.shares/K-of-N/<a new directory>`.

```sh
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --out <out_dir> --share K/N
```

To run the shares as a Slurm array of N tasks, submit `sbatch -a 1-N share.sh`, where `share.sh`
contains the following command.

```sh
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --out <out_dir> \
    --share "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"
```

You can also launch the shares in a loop over ssh if you set the same environment on every host.

```sh
for K in 1 2 3; do ssh "host$K" "cd <checkout> && <the share command with $K/3>" & done; wait
```

Finally, run the merge once on any host that can read `<out_dir>.shares`.

```sh
python3 -m kintsugi.advisor.zeroshot.driver --arch ARCH --out <out_dir> --merge-shares N
```

### Rules for a share

The merge rejects shares built from a different plan, so use the same type, variant, pin, and
attach options for every share and for the merge. Worker and helper counts can vary by host.

Each share uses the CPU budget of a standalone build. If you run several shares concurrently on
one host, divide its CPUs among them by setting each share's worker count with `--workers`, a
Slurm allocation, or `KINTSUGI_CPU_BUDGET`. These limits apply to the library builds and the
discovery probes in both the share and merge commands.

A share prints `SHARE K/N: ... outcome sha256 ...` and exits with one of the following statuses.

| Exit status | Meaning |
|---|---|
| 0 | The share is complete, all its libraries built successfully, and the session's file-read audit shows no refused reads. |
| 1 | The share is complete, but a library failed or the session refused a read. |
| 2 | The share refused to start or to write its outcome, and it printed the reason. If the share refused to write its outcome, the merge ignores that attempt. |

An interrupted share leaves no `outcome.json`, so the merge reads nothing from that attempt and
you have to rerun the share. As with any build, killing only the share command leaves its child
processes running. Anything that they still write goes into the interrupted attempt. Stop those
processes on the same host before you rerun the share there. You can remove the interrupted
attempt's directory or leave it in place.

The merge uses completed shares unchanged and keeps failed libraries just as a single-host build
does. To replace a share, remove the attempt directory shown in its output and rerun the share. If
several attempts are complete, the merge checks them in directory name order and uses the first
one that passes.

The merge recognizes a share attempt only if its directory matches
`<out_dir>.shares/K-of-N/<16 hex digits>` and contains `outcome.json`. It skips and reports copies
under other names, links, and directories without an outcome. Rebuild the share instead of copying
or renaming an attempt.

### Rules for the merge

The merge creates nothing until it can use all the shares, and it reports the reason for each
missing or rejected share. Rebuild those shares and rerun the merge. The merge also refuses to run
if `<out_dir>` already exists.

A merge is finished when the command has printed the verdict line and exited. The verdict line is
`CHECKS PASSED`, `CHECKS FAILED`, or `FAILED: N libraries in <out_dir> ...`. If the merge fails or
stops before then and leaves `<out_dir>` behind, remove that directory regardless of its contents
and rerun the merge. Make the directory writable first if it is frozen. Even a frozen job may lack
the session's file-read audit when its command did not finish. The merge does not modify the
shares.

For each share, the merge reads the session's file-read audit directly and checks every file
against the share's outcome and the merge plan. It cannot tell whether a whole attempt was
replaced by another consistent one. To check that yourself, compare the `outcome sha256` that each
share printed with the `outcome_sha256` in the job's `shards` section.

With `--mixed-cpus`, the merge accepts shares that were built on a different CPU model, and the
job records that the option was used. Before you rely on such a job, compare it with a job built
on a single CPU model.

### Prepared cache

Without a prepared cache, the N shares run the discovery probes in parallel, once per share. The
merge runs them once more. To run the probes once, prepare the cache with the same checkout and
toolchain as the build hosts. With `--coverage-cache <cache_dir> --read-only-cache`, the share and
merge commands plan from the cached results and never fall back to running the probes.

If the cache has no entry for a host, the command reports what is missing and creates nothing.
This happens when the checkout, toolchain, scorer, or device profile differs from the one used to
prepare the cache. Prepare the cache again in that case.

The command rejects `<cache_dir>` if it is inside `<out_dir>`, `<out_dir>.shares`, their parent
directory, or the checkout that contains the package and the generator. It also rejects a cache
that contains a temporary or working directory. Leave the compiler launchers unset during cache
preparation, as you do for share builds. Prepare the cache before any build writes to
`<cache_dir>`, and never run `--prepare` while a build is writing there. As in a single-host
build, the audits record the job's own paths.

### Checking the job

Run steps 6 and 7, but skip the trace review. `attest` rejects a job built from shares, because a
single trace cannot cover all the processes that built the shares. Such a job therefore has no
external audit, and `external_audit` cannot pass in its acceptance check (step 11). The job's
records also do not prove that a registered dataset was withheld from the build. Each share's
directory contains the file-read audit for that share's session, and the job's `shards` section
records the audit's sha256.

## Changes to TensileLite generator sources

Each context includes a fingerprint of the TensileLite generator's Python sources. If you change
one of those sources, such as `Solution.py`, you cannot join query records saved before the change
with documents activated after it. Rerun the saved queries with
`python -m tensilelite.Kintsugi.space <command> <arguments>`.

The planner's goldens contain only results, so a golden test fails only if a source change alters
a recorded result. If you intend to change the recorded results, run the golden tests with
`KINTSUGI_UPDATE_GOLDENS=1`, review the diff, and commit the updated goldens with the source
change. [Planner parameter space](../planner/parameter-space.md) describes the commands and the
goldens.

## Related pages

- [Evaluation runbook](runbook-evaluation.md)
- [Zero-shot overview](overview.md)
- [Coverage probe and its verdicts](problem-types.md)
- [Scorer, device record, and device profile](scoring.md)
- [Shares](shares.md)
- [Merging shares](merging-shares.md)
- [Read guard, its audits, and the trace review](read-guard.md)
- [Steps enforced by the code and steps left to the operator](design-decisions.md)
- [gfx1201 case study](case-study-gfx1201.md)
- [MCP server, its wrapper script, and its client script](../mcp-server.md)
