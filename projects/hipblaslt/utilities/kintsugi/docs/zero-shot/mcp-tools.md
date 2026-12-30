# Zero-shot MCP tools

Agents use Kintsugi's MCP server in `--no-existing-logic` mode to build zero-shot libraries. If you
write a client for this mode, send the user's request unchanged and quote the verdict line verbatim.
For the other modes and the startup options, see [MCP server](../mcp-server.md).

## No-existing-logic mode

In normal mode, the tools read the shipped logic tree. With `--no-existing-logic`, the whole server
runs under the [read guard](read-guard.md), library builds are zero-shot, and the server rejects
calls to the tools that need the logic tree. The mode is fixed when the server starts. A request
cannot select it, and a tool call cannot change any server option.

A server that reads no existing logic refuses to start unless `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES`, and `CUDA_VISIBLE_DEVICES` are all -1. Set the masks and start the server
with `DIR` as its work directory.

```
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
python3 -P -m kintsugi.mcp --work-dir DIR --no-existing-logic
```

This command starts the server without tracing. If the acceptance check needs the external audit,
[start the server under `strace`](read-guard.md) instead.

The server uses JSON-RPC over stdin and stdout, identifies itself as `hipblaslt-kintsugi`, and
implements the MCP methods for tools and prompts. To keep generator diagnostics out of protocol
messages, it reserves file descriptor 1 for JSON-RPC and redirects Python's stdout to stderr. The
code is in [mcp/server.py](../../mcp/server.py) and [mcp/tools.py](../../mcp/tools.py).

For [scoring](scoring.md), the environment variable `KINTSUGI_SCORER` specifies the `origami-score`
executable, and Kintsugi loads the native module `_origami_edit_delta` from the same directory. Both
are built from Origami's `edit_delta` scorer in `shared/origami`. To
[block reads from additional paths](read-guard.md) during the session, set `KINTSUGI_DENY_PATHS`.
`KINTSUGI_OPERAND_BUDGET_BYTES` sets the operand memory budget for
[shape sampling](shape-sampling.md) and is required when the scorer reports no device memory.

## Stages of a build and its evaluation

The server enforces the order of the build and evaluation stages by rejecting a call whose
prerequisites are missing.

| Stage | Enforcement |
|---|---|
| Capabilities | You can query the server's mode and check whether Origami ranking is available for each architecture without calling another tool first. |
| Request parsing | If the build cannot enforce a constraint, the parser returns the same question that the build would ask. |
| Library build | Each build is zero-shot and ends with the verdict and the freeze, and the job state follows the verdict. |
| Post-build checks | The server reruns each check against the job files on disk. |
| Evaluation | The server rejects an evaluation call if the job's freeze fails verification. It publishes the plan once, and the results must conform to that plan. |

You can [list all the tools and their arguments](#listing-the-tools) directly from the server.

### Capabilities

`kintsugi_capabilities` lists the server's modes and backends. With `--no-existing-logic`, it
confirms that the server reads no existing logic and marks the analytical and GPU modes as
unavailable. For the requested architecture, the response reports the availability of Origami
ranking, the scorer module that answered, and the status of the device profile. If you omit the
architecture, the response covers every architecture that Origami lists. Library mode is available
when the generator is installed and Origami ranking is available for at least one of those
architectures. The response also lists the server's default
[required settings](required-settings.md) and the settings that you can require for a build.

### Request parsing

Pass the required description to `kintsugi_parse_request` to get a structured request, the parser's
assumptions, and any questions for the user. The response also indicates whether the request is
ready and which tool to call next.

With `--no-existing-logic`, the parsed request has no target, efficiency reference, budget, cap,
backend, or CU count at its top level. If the request supplies any of these values, the parser lists
them separately and marks them as unused. For a library request, the parser reports which data types
the build would include and why it would omit the others. The response includes the effective
request that the build would return. If the build cannot enforce a constraint, the parser marks the
request as not ready.

Kintsugi uses the request fields and the description to
[select data types, forms, and MX cases](requests.md).

### Library build

Start a build with `kintsugi_build_library` and poll the job with `kintsugi_job`. Each poll returns
the job's state and last eight progress messages, plus the result once the job finishes. The result
contains the full [job record](publishing.md), including the verdict, the freeze, and the effective
request. For a failed job, `kintsugi_job` also returns the failure details as text.

For a finished job, the first text block in the tool response is the verdict line (`CHECKS PASSED`,
`CHECKS FAILED: reasons`, or `FAILED: reasons`).

If you specify an output directory, use a relative path to a new or empty directory under the work
directory.

### Post-build checks

Pass an architecture to `kintsugi_problem_type_support` to get its probe report, or pass the ID of a
finished job to run the [problem-type coverage check](coverage-check.md) within the job's scope. The
tool accepts a finished job even if its build checks failed. It rejects a job that is still running,
a job without a scope, and a job whose architecture differs from an `arch` passed in the same call.
The report includes the forms if you ask for them.

`kintsugi_mx_support` returns the same report as the [MX command](mx-cases.md). If you omit the type
list or pass an empty list, the report covers every type with an MX case. If you pass a case ID, the
tool returns the full staged verdict for that case and nothing else. The tool rejects invalid case
IDs and types without an MX case. It also rejects the call if the toolchain for the requested
architecture fails to respond or if the server lacks TensileLite's generator.

For a job in the current session, `kintsugi_freeze_check` recomputes every hash in the job's
[freeze](publishing.md).

The read-only tool `kintsugi_job_identity` returns the same information as the
[identity command](job-identity.md). For one job it returns the digest of the job's canonical view,
and for two jobs it reports whether they are the same build and where they differ. If the identity
command cannot view a job, the tool rejects the job with the command's exact error message. The tool
also rejects a job if the freeze under which the job was read differs from the freeze that its build
issued. The identity reader opens the job through its own file descriptors, so it rejects a pipe or
a link in the job at once. The tool accepts only jobs from the current session. For a build from
another session, compare digests or use the identity command.

`kintsugi_strace_review` checks the server's trace against a frozen job and writes the
[external audit](read-guard.md) required by the acceptance check.

### Evaluation

The [evaluation tools](evaluation.md) draw the evaluation sizes and show the methodology before they
publish the plan. After you run the GPU measurements outside the server, use the tools to record the
results and run the acceptance check.

## Enforced rules

- A request cannot set the mode, the logic root, the bench, or any other server option.
- You cannot tune the build through a request. The server returns `needs_input` if a request field
  or the description specifies a target, duration, kernel cap, size list, efficiency reference,
  backend, CU count, or hardware override. You also get `needs_input` if no library in the build
  supports the requested batch count or problem class.
- Before running a tool, the server checks the arguments against the tool's schema and rejects
  unknown properties in the call.
- Only `kintsugi_parse_request` and `kintsugi_build_library` accept the zero-shot fields of a
  request, and only on a server that reads no existing logic.
- The server refuses a build for an architecture whose scorer probe fails.
- The server sets the job state to `succeeded` only if the verdict is `checks_passed` and the freeze
  verifies against the digest that the build issued.
- During a session, the server keeps each build's freeze digest, each job's first plan receipt, and
  the last result set that it recorded. The evaluation tools accept a job only while the freeze in
  its directory matches the stored digest.

## Prompts and instructions

The server's prompts are `optimize-gemm` and `build-library`, and each takes one required argument,
the request. With `--no-existing-logic`, `build-library` asks for the verdict line, the selection
checks, the coverage check, and the freeze. It does not ask for a target or a budget.

When a client initializes, the server sends the build and evaluation steps in order, along with
these instructions.

- Ask the user any questions that `kintsugi_parse_request` returns and never invent an architecture,
  a type, a mode, or a bench flag.
- After the server publishes the plan, save `plan_sha256` and run the GPU evaluation outside the
  server before recording the results.
- Quote the verdict line verbatim and report failed or unavailable checks as not passed.
- Identify which results are forecasts and name the backend that produced each one.

The initialization instructions also explain required settings and include an example call.

## Client responsibilities

Call `kintsugi_parse_request` first and pass the user's exact request text without structured
overrides. Report the scope, coverage, and limitations alongside the verdict line. The server cannot
prevent a client from misquoting a record. It can only make the record unambiguous and keep it on
disk.

## Jobs

You can look up only jobs from the current session. The server runs at most 4 jobs at once and keeps
64 finished jobs for polling. After the server shuts down, use the saved records with the
command-line tools in the [evaluation runbook](runbook-evaluation.md).

Pass a progress token with the build call to receive notifications while the call is pending. Once
the call returns, you can get progress updates only by polling `kintsugi_job`.

A freshly started server waits for the problem-type matrix before it finishes parsing its first
library request. It probes the requested architecture unless the [coverage cache](coverage-cache.md)
supplied at startup contains a valid matrix.

## Listing the tools

The [generated reference](../api-reference.md) lists every tool with its description and its
arguments, taken from the server's own tool table. To get the same list with `tools/list`, send
these three lines to the server's stdin.

```
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"client","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
```

The `tools/list` response contains each tool's name, description, and input schema.

## Example calls

Each JSON object contains abbreviated `tools/call` parameters. The [build runbook](runbook.md) shows
a full exchange.

On a server running with `--no-existing-logic`, start a zero-shot build for all supported data
types, then poll the job.

```json
{"name": "kintsugi_build_library",
 "arguments": {"description": "Build an Origami library for gfx1201 for every data type you support, ..."}}
```

```json
{"name": "kintsugi_job", "arguments": {"job_id": "<JOB>", "wait_seconds": 600}}
```

Pass the finished job's ID to `kintsugi_problem_type_support` to check its problem-type coverage.

```json
{"name": "kintsugi_problem_type_support", "arguments": {"job_id": "<JOB>"}}
```

Pass `gfx942` as `arch` to list the supported problem types.

```json
{"name": "kintsugi_problem_type_support", "arguments": {"arch": "gfx942"}}
```

When you request a cap of 32 kernels, the server returns `needs_input` with a question about the cap
and an explanation of why it rejects `max_kernels`.

```json
{"name": "kintsugi_build_library", "arguments": {"description": "fp16 on gfx1201", "max_kernels": 32}}
```

For this zero-shot build, use `required_settings` to set `StreamK` to 3 and attach the shipped
epilogue patterns.

```json
{"name": "kintsugi_build_library",
 "arguments": {"description": "fp8 on gfx1201",
               "required_settings": {"kernel_parameters": {"StreamK": 3}, "epilogue": "shipped"}}}
```

Send this analytical tuning request to a server that reads the shipped logic tree.

```json
{"name": "kintsugi_optimize_gemm",
 "arguments": {"description": "bf16 NN on gfx950, 4096x4096x4096, no GPU", "mode": "analytical"}}
```

## Related pages

- [MCP server](../mcp-server.md)
- [Requests](requests.md)
- [Evaluation after the freeze](evaluation.md)
- [Read guard](read-guard.md)
- [Zero-shot runbook for building a library](runbook.md)
- [API reference](../api-reference.md)
