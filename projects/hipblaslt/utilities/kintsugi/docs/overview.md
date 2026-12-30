# Overview

Kintsugi is an MCP server that lets an agent plan, build, and evaluate hipBLASLt kernel
libraries. Its tools call an advisor that finds, ranks, and selects kernels for a problem type.
The same advisor can build a whole Origami library on the CPU, without GPU tuning. Kintsugi is
also a command-line tool, `hipblaslt-kintsugi`, for editing kernel parameters, either at launch
(a runtime edit) or in a logic file (a structural edit).

## MCP server and advisor

The advisor ranks the candidate kernels for a requested problem type and can write the selected
kernels to a logic file. An agent can also request a whole Origami library.
[MCP server](mcp-server.md) has example requests, explains how the advisor selects kernels, and
describes the server's modes and options.

The server uses [zero-shot builds](zero-shot/overview.md) for every library when you start it
with `--no-existing-logic`. A zero-shot build generates an Origami library for the target
architecture on the CPU without GPU tuning. It reads neither existing logic files nor prebuilt
libraries. After the build, the MCP tools verify that the job files are frozen and plan a GPU
evaluation, which runs outside the server. When you report the results, the tools record them
and run an advisory acceptance check.

## Runtime and structural edits

It is hard to tell whether another value of a kernel parameter is legal, faster, or neither.
Testing a change by hand means editing a logic file, rebuilding the library, and timing the
kernel, but the generator often rejects the new value before you can run the benchmark.
Kintsugi keeps the kernel that hipBLASLt currently selects and proposes edits to it, one
parameter change at a time. For every edit, Kintsugi records a TensileLite verdict, a model
forecast, or a GPU measurement, and it keeps the three kinds of evidence apart.

A [runtime edit](runtime-edits.md) overrides a launch setting of the installed kernel for one
exact problem size, so nothing is recompiled. Kintsugi times the edited launch against the
unchanged kernel on a GPU. If the edit wins, Kintsugi exports it as one row of a tuning-cache
overlay, which hipBLASLt replays when the application asks for it.

A [structural edit](structural-edits.md) changes kernel state stored in a logic file, so it
requires a rebuild. If TensileLite's generator accepts the edit, Kintsugi writes a checked logic
patch and leaves the rebuild and timing to you.

Reports and viewers label runtime edits as the runtime tier and structural edits as the
compile-time tier.

## Components

The planner is part of TensileLite, in `projects/hipblaslt/tensilelite/tensilelite/Kintsugi`,
because it calls the kernel generator. The utility, in `projects/hipblaslt/utilities/kintsugi`,
imports the planner as `tensilelite.Kintsugi`. The utility implements the command line and runs
the measurements, and it also contains the viewers, the advisor, and the MCP server.

| Component | Description | Page |
| --- | --- | --- |
| MCP server | The server exposes the advisor's operations as MCP tools. | [MCP server](mcp-server.md) |
| Advisor | The advisor finds logic files for the requested problem type, ranks the candidate kernels, and can write the selected kernels to a YAML logic file. If the generator is installed, TensileLite's loader checks the file. | [MCP server](mcp-server.md) |
| Zero-shot libraries | Kintsugi builds the target architecture's Origami library on the CPU without GPU tuning. | [Zero-shot overview](zero-shot/overview.md) |
| Runtime tier | Kintsugi plans launch overrides and asks Origami to forecast their effect on kernel time. It times the overrides on a GPU and exports the ones that beat the unchanged kernel. | [Runtime edits](runtime-edits.md) |
| Compile-time tier | Kintsugi replays structural edits through the generator and writes a checked logic patch for an edit that the generator accepts. | [Structural edits](structural-edits.md) |
| Parameter space | The parameter space includes every stored kernel and every field that TensileLite recognizes. You can view it offline or query it to check whether an edit is legal. | [Parameter space](parameter-space.md) |
| Optimization graph | The graph shows why Kintsugi proposed each edit and what, if anything, blocked it. It also shows what the model forecast and what the GPU measured. | [Optimization graph](optimization-graph.md) |
| Planner | The planner builds the candidate plans and replays structural edits in TensileLite. It also defines the parameter-space contract. | [Planner overview](planner/overview.md) |

## Architecture

The [command line](../cli.py) runs every component, including the
[MCP server](../mcp/server.py). The server exposes the
[advisor's operations](../advisor/engine.py) as tools and handles long-running requests as
jobs.

The advisor uses the planners to select kernels for the requested problem type. It searches the
logic tree for candidates and ranks them using model forecasts or GPU measurements. If the
generator is installed, the advisor loads the chosen kernels with TensileLite's loader and
writes the logic file only if the loader accepts it. If the generator is not installed, the
advisor writes the file and marks it as unchecked in the result. With `--no-existing-logic`,
the server sends every library build request to the
[zero-shot driver](../advisor/zeroshot/driver.py), which reads no existing logic file.

Runtime and structural edits both start from one TensileLite logic file. For a runtime edit,
the [planner](../../../tensilelite/tensilelite/Kintsugi/planner.py) reads the logic file and
proposes edits for the kernels selected by its exact-size rows. Origami's command-line edit
scorer, `origami-score`, forecasts how each edit affects kernel time. The scorer is built from
`shared/origami`, and [Getting started](getting-started.md#requirements) explains
how. Kintsugi runs `hipblaslt-bench` on a GPU to
[time each edit in queue order](../bench_runner.py) against the unchanged kernel. The export
step then replays every decision and [writes the wins to an overlay CSV](../cache_export.py).
The hipBLASLt runtime applies an overlay row only if it matches the problem, the build, and the
kernel. Otherwise, the runtime keeps the original settings.

For a structural edit, the planner
[loads the values adjacent to each stored value](../structure.py) with the same TensileLite
library loader that a rebuild uses. The plan records a verdict for each of those values.
[`patch`](../logic_patch.py) checks one edit with the generator before it writes the changed
lines of the logic file.

The parameter space needs only the generator's loader. Kintsugi
[reads a logic file or a tuning config](../space/reader.py) into a `kintsugi.space/1` document.
You can attach saved reports, plans, and receipts to the space as evidence and
[view it as an offline page](../space_html.py).

For each saved report, Kintsugi [builds a typed optimization graph](../graph.py) that combines
the report's runtime edits with the structural plan for the same logic file. You can supply one
or more reports and export the graphs as JSON or as an [offline page](../graph_html.py).

## Commands and documents

From a checkout, [run Kintsugi](getting-started.md) with `python3 -m kintsugi`. Both the
hipBLASLt benchmarks package and an editable install provide `hipblaslt-kintsugi`, which
accepts the same commands.

`hipblaslt-kintsugi --help` lists the commands. `hipblaslt-kintsugi COMMAND --help` lists the
options of one command, and `hipblaslt-kintsugi space COMMAND --help` does the same for a
parameter-space command. The commands and options in the
[generated reference](api-reference.md) come from the same parsers that produce the help text.

Each command prints a short summary of its result. The exceptions are `visualize`, which prints
nothing, `mcp`, which reserves standard output for the protocol, and `patch`, which prints the
diff of a legal edit and moves its summary to standard error unless you specify where to write
the patch.

Every command except `visualize` and `mcp` accepts `--json` to print its JSON document instead of
the summary. With `--output FILE`, `visualize` and `space export` save the HTML page, while
`patch` saves the patched logic YAML. For all other commands that accept `--json`, `--output`
saves the JSON document. If you repeat `--report`, the command writes each report or graph as a
separate element of one JSON array.

The `schema` field in each document contains a schema identifier such as `kintsugi.report/1`.
The generated reference lists each document's schema and the module that defines the document.
When Kintsugi reads a document, it checks the logic and plan digests, the report checksum, and
the queue. These checks detect corruption but cannot detect forgery, so use only files that you
trust.

When a command writes a report, an HTML page, graph JSON, a diff, or patched logic, it replaces
any file at the same path. It never replaces an existing overlay. A command refuses to write to
a path that is also one of its inputs or another of its outputs. The one exception is
`patch --in-place`, which rewrites its input file.

When a command fails, it prints the reason to standard error. With `--json` it prints a
`kintsugi.report/1` document that contains the exit code and the error instead.

## Exit codes

Use the exit code to check the status of the stage, and the report to check individual edits.

| Code | Meaning |
| --- | --- |
| `0` | The command finishes without an error. A benchmark or a preview that runs to completion returns `0` even if some edits fail or are skipped, so check the report. |
| `1` | `space parity` finds a disagreement. |
| `2` | The input is invalid. |
| `3` | `export` or a non-preview `run` produces no overlay rows. This code also applies if the generator rejects the edit passed to `patch` or if `space parity` is incomplete. |
| `4` | The benchmark is unavailable because there is no executable or no usable device. |
| `5` | A schema or consistency check fails. |

## Limitations

- Planning needs a source checkout and uses only the exact-size rows of a logic file.
- It has not been established how closely a model's forecasts match GPU measurements.
  Forecasts never determine which runtime edits are eligible or which ones Kintsugi selects,
  but the advisor uses them to choose kernels in `analytical` and `library` modes.
- An edit is legal when TensileLite derives the kernel, even if the kernel fails to assemble,
  produces incorrect results, or runs no faster.

[Runtime edits](runtime-edits.md#limitations) and
[Structural edits](structural-edits.md#limitations) list the limitations of each tier.

## Related pages

- [Getting started](getting-started.md)
- [MCP server](mcp-server.md)
- [Planner overview](planner/overview.md)
- [API reference](api-reference.md)
- [Documentation index](index.md)
