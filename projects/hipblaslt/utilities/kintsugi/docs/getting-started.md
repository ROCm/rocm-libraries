# Getting started

You can run Kintsugi from a source checkout or install its Python package. Most commands run on
the CPU, and only a real measurement needs a GPU. You can render the bundled example report with
Python alone. Kintsugi uses TensileLite and `origami-score` to plan edits for a shipped logic
file on the CPU.

## Requirements

| Requirement | Commands |
| --- | --- |
| Python alone | `prioritize`, `export`, and `benchmark --dry-run`, plus `graph` and `visualize` without `--logic` |
| TensileLite, `rocisa`, and a ROCm compiler | `candidates`, `run`, `structure`, `patch`, and `space`, plus `graph` and `visualize` with `--logic` |
| `origami-score` | `predict` and `run`, plus the forecasts for `structure` (disabled by `--no-forecast`) |
| Origami's Python package, `origami` | `candidates` and `run` for kernels whose stored `GlobalSplitU` value is automatic |
| An idle GPU and `hipblaslt-bench` | `benchmark` and `run` without `--dry-run` or `--fixture`, and MCP mode `gpu` |

`graph` and `visualize` use TensileLite to replay the compile-time tier only when you pass
`--logic`.

The `origami-score` command runs Origami's `edit_delta` scorer in `shared/origami/edit_delta`.
To build `origami-score` from `shared/origami`, follow the instructions for the optional edit
scorer in the [Origami README](../../../../../shared/origami/README.md). Kintsugi looks for
`origami-score` on `PATH` or at the path specified by `KINTSUGI_SCORER`.

The planner requires a version of Origami's Python package that includes
`hardware_t.get_simds_per_cu`. The launch planner page explains
[how to install the package](planner/launch-planner.md#installing-origamis-python-package). If the
package or this member is missing, `candidates` and `run` list a row with an automatic
`GlobalSplitU` as unresolved.

| Use | Minimum Python | Python packages |
| --- | --- | --- |
| Kintsugi commands listed here, MCP mode `analytical`, and MCP mode `library` | 3.10 (3.11 for `python3 -P -m kintsugi.mcp`) | PyYAML to read logic files and TensileLite's requirements to run the generator |
| Zero-shot library build (`--no-existing-logic`) and the evaluation tools | 3.10 | `zeroshot` extra (NumPy and SciPy 1.9 or later) |
| MCP mode `gpu` | 3.11 | Same packages as the first row |
| Tests | 3.10 (3.11 for tests that start a second interpreter with `-P`) | `test` extra for the suite, plus the `browser` extra (Playwright) for the page tests |

MCP mode `gpu` measures edits in a second interpreter started with `-P`. Because `-P` requires
Python 3.11 or later, you also need that version for `python3 -P -m kintsugi.mcp`. You can start
the server with `hipblaslt-kintsugi mcp` without passing `-P`.

Use Python 3.11 or later for the full test suite because some tests start the second
interpreter with `-P`. Those tests run only when both the generator and `origami-score` are
available.

The MCP server reads the checkout's logic tree unless you specify a different tree with
`--logic-root`.

To build a zero-shot library or run the evaluation tools, use Kintsugi directly from a Git
checkout or install that checkout in editable mode. The job records the checked-out commit. If
you use a copy without Git metadata, such as the benchmarks package or a wheel, the verdict
stays `checks_failed`.

## Running from a checkout

Kintsugi runs from the source tree without an install, as long as the TensileLite directory is
on `PYTHONPATH`.

```sh
cd projects/hipblaslt/utilities
export PYTHONPATH="$PWD/../tensilelite${PYTHONPATH:+:$PYTHONPATH}"
python3 -m kintsugi --help
```

Run `python3 -m kintsugi` from `utilities`. In the `kintsugi` directory, the local `queue.py`
shadows Python's standard `queue` module.

## Installation

[`pyproject.toml`](../pyproject.toml) lists `hipblaslt-kintsugi` as the distribution name for
`utilities/kintsugi`, and you import the package as `kintsugi`. An editable install adds the
`hipblaslt-kintsugi` command and lets you run Kintsugi without setting `PYTHONPATH`. Run the
installation commands from the repository root.

```sh
python3 -m pip install -e projects/hipblaslt/utilities/kintsugi   # or kintsugi[zeroshot], kintsugi[test]
python3 -m pip install -e projects/hipblaslt/tensilelite
```

The `hipblaslt-kintsugi` distribution does not declare TensileLite or `rocisa` as dependencies
because neither is on a package index. Install TensileLite from the same checkout as Kintsugi.
To install `rocisa`, run `invoke rocisa` as described in
[TensileLite's README](../../../tensilelite/README.md). You can skip both installations by
keeping TensileLite and `rocisa` on `PYTHONPATH`.

CMake installs hipBLASLt without reading `pyproject.toml`. The benchmarks component includes the
`hipblaslt-kintsugi` launcher and the Python package.

## Rendering the bundled example

You do not need a GPU, a compiler, or any installed Python package to render the example report
bundled with the tests. Set `PYTHONPATH` as described in
[Running from a checkout](#running-from-a-checkout) and run these commands from `utilities`.

```sh
python3 -m kintsugi visualize --report kintsugi/tests/fixtures/viz/example.json --output example.html
python3 -m kintsugi graph --report kintsugi/tests/fixtures/viz/example.json --output example.json
```

Open `example.html` in a browser to see the [optimization graph](optimization-graph.md) of the
report, or read the same graph from `example.json`.

## Planning edits for a shipped logic file

To plan edits for a shipped logic file on the CPU, Kintsugi needs PyYAML, the in-tree `rocisa`
module on `PYTHONPATH`, a ROCm compiler, and `origami-score`. The `invoke build` command builds
`rocisa` under `build/release/tensilelite/rocisa`. Run these commands from `utilities`.

```sh
root=../library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full
logic=$root/aquavanjaram/gfx942/Equality/aquavanjaram_Cijk_Ailk_Bljk_BBS_BH_Bias_UserArgs.yaml
python3 -m kintsugi run --logic "$logic" --dry-run --output preview.json --html preview.html
python3 -m kintsugi space export --logic "$logic" --output space.html
```

`run` prints a summary line of this form.

```text
4 candidates, 3 queued; 3 fixture previews: 3 wins, 0 losses, 0 unresolved, 0 skipped, 0 errors; 0 overlay rows
```

`preview.html` is the optimization graph of the planned edits. The graph shows forecasts and
example timings alongside every structural parameter value that TensileLite accepts or rejects.
The timings come from [`fixtures/mock_timings.json`](../fixtures/mock_timings.json).

`space.html` shows the [parameter space](parameter-space.md) for the logic file at `$logic`.

A preview never produces an overlay. A dry run uses fixture timings, so the wins that it counts
are examples of the report format and are not measurements.

Keep `$logic` set to this path for the examples on the other pages.

## Related pages

- [Kintsugi components and architecture](overview.md)
- [Measuring runtime edits and exporting an overlay](runtime-edits.md)
- [Checking structural edits and writing a patch](structural-edits.md)
- [Registering the MCP server with an agent](mcp-server.md)
- [Running the test suites](testing.md)
