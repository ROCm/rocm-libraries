<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/logo/kintsugi-logo-dark.svg"><img src="docs/media/logo/kintsugi-logo.svg" alt="Kintsugi logo" width="200" height="200"></picture></p>
<h1 align="center">Kintsugi: Natural Language to GEMM Libraries</h1>

Kintsugi is an MCP server that lets an agent plan, build, and evaluate hipBLASLt kernel
libraries. Its tools call an advisor to find, rank, and select kernels for a problem type. The
advisor writes logic files and can also build a whole Origami library on the CPU without GPU
tuning (a zero-shot build). The GPU evaluation of that library runs outside the server, but the
MCP tools plan the run and check the measurements.

You can also edit kernel parameters from the command line with `hipblaslt-kintsugi`. The
command checks one parameter change at a time on the kernel that hipBLASLt currently selects. A
runtime edit changes a launch parameter of an installed kernel, and Kintsugi times it on a GPU
against the unchanged kernel. A structural edit changes the kernel state stored in a logic file,
and TensileLite's generator checks it before you rebuild. The
[overview](docs/overview.md#runtime-and-structural-edits) describes both kinds of edit.

## Quick start

### MCP server

Add this entry to your MCP client's configuration. Replace `<checkout>` with the path to the
repository root and `<work directory>` with the directory where the server writes job files.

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

`-P` needs Python 3.11 or later, so drop it on 3.10.

After you register the server, describe what you want to the agent in your own words. You can
ask it to "find the fastest kernel for an fp16 GEMM with M = N = K = 4096 on gfx942" or to
"build me an Origami library for bf16 with bias at 80% or more, without any GPU, in twenty
minutes". The agent asks for any missing details, such as the mode, before the server starts
the job. The advisor writes the resulting logic file under the work directory. If the generator
is installed, TensileLite's loader checks the file.

Start the server with `--no-existing-logic` to make every library build a
[zero-shot build](docs/zero-shot/overview.md), which reads no existing logic files or built
libraries.

For server modes and options, see [MCP server](docs/mcp-server.md). The
[zero-shot build runbook](docs/zero-shot/runbook.md) lists the commands in execution order.

### Command line

To render the bundled example report, run these commands from the repository root with Python
3.10 or later. You don't need a GPU, a compiler, or any installed Python packages.

```sh
cd projects/hipblaslt/utilities
export PYTHONPATH="$PWD/../tensilelite${PYTHONPATH:+:$PYTHONPATH}"
python3 -m kintsugi visualize --report kintsugi/tests/fixtures/viz/example.json --output example.html
python3 -m kintsugi graph --report kintsugi/tests/fixtures/viz/example.json --output example.json
```

Open `example.html` in a browser, or read the same graph from `example.json`. The hipBLASLt
benchmarks package installs `hipblaslt-kintsugi`, which you can use in place of
`python3 -m kintsugi`.

Run `python3 -m kintsugi --help` to list the commands or pass `--help` to an individual command
to see its options. [Getting started](docs/getting-started.md) covers the requirements for each
command and shows how to install Kintsugi and plan edits for a real logic file.

## Documentation

The [index](docs/index.md) lists every page under `docs/` with a short summary.

| Task | Page |
| --- | --- |
| Understanding how Kintsugi's components fit together | [Overview](docs/overview.md) |
| Installing Kintsugi and running it for the first time | [Getting started](docs/getting-started.md) |
| Letting an agent find, rank, and select kernels, or build a library | [MCP server](docs/mcp-server.md) |
| Using the CPU to build an Origami library for a target architecture without GPU tuning | [Zero-shot overview](docs/zero-shot/overview.md) |
| Planning launch overrides, timing them on a GPU, and exporting measured wins as an overlay | [Runtime edits](docs/runtime-edits.md) |
| Using an overlay in a hipBLASLt application | [Runtime edits](docs/runtime-edits.md#overlay-file) |
| Checking a structural edit with the generator and writing a logic patch | [Structural edits](docs/structural-edits.md) |
| Using the offline viewer to browse every TensileLite field, inspect every stored kernel, and check legality | [Parameter space](docs/parameter-space.md) |
| Seeing why Kintsugi proposed each edit, whether a guard blocked it, what the model forecast, and what the GPU measured | [Optimization graph](docs/optimization-graph.md) |
| Understanding how the planner builds candidate plans, replays structural edits, and defines the parameter-space contract | [Planner overview](docs/planner/overview.md) |
| Looking up a command, an option, a tool, or a schema | [API reference](docs/api-reference.md) |
| Watching the two videos or reading the slides from the Kintsugi talk | [Talks and presentations](docs/talks.md) |

The lists in the [API reference](docs/api-reference.md) are generated from the code and cover
commands, options, tools, environment variables, and schemas. [`AGENTS.md`](AGENTS.md) describes
how to maintain the docs.

## Running the tests

From the repository root, run the first command for the utility suite and the second for the
planner suite.

```sh
(cd projects/hipblaslt/utilities && PYTHONPATH="$PWD/../tensilelite${PYTHONPATH:+:$PYTHONPATH}" python3 -m pytest -q kintsugi/tests)
(cd projects/hipblaslt/tensilelite && python3 -m pytest -q tensilelite/Kintsugi/tests)
```

[Testing](docs/testing.md) describes the markers, the runner for both suites, and the coverage
check.
