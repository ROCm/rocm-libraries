# Planner overview

TensileLite includes the Kintsugi planner in the `tensilelite.Kintsugi` package. The planner
proposes edits to the kernels that a tuned hipBLASLt library currently selects. It loads a
logic file as TensileLite does during library creation and replays each proposed edit through
the solution generator. The generator decides whether each edit is legal, and the planner
writes the results as JSON.

The planner runs on the CPU and never builds, launches, or times a kernel. The utility in
`projects/hipblaslt/utilities/kintsugi` writes logic patches and uses `hipblaslt-bench` to time
runtime edits. You must rebuild the library yourself after you apply a logic patch. The utility
also includes the following components.

- MCP server
- Advisor
- Viewers
- Evidence producers

The [Kintsugi overview](../overview.md) describes the utility and how it works with the planner.

## Components

The [launch planner](launch-planner.md) proposes one launch override per runtime-tunable
parameter for each exact row of a logic file. If the stored value of `GlobalSplitU` is
automatic, it also reports the starting split for the edit. Run it with
`python3 -m tensilelite.Kintsugi LOGIC` or call `plan_candidates` from Python.

The [structural planner](structural-planner.md) replays changes to stored kernel state that
hipBLASLt cannot override at launch. Call `plan_structure` or `evaluate_edit` from Python. To
apply a structural edit, patch the logic file and rebuild the library.

The `space` package describes the generator's whole configuration space, places the kernels of
a logic file or a tuning config in that space, and answers queries about single kernels. The
package does no planning. To inspect the [parameter space](parameter-space.md), use the `space`
package in Python or run `python3 -m tensilelite.Kintsugi space`.

The launch planner reads its parameters from
[`tunable_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/tunable_parameters.json)
and the structural planner from
[`structural_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/structural_parameters.json).
[Adding a parameter](adding-a-parameter.md) shows how to extend either table.

Each planner loads the logic file with
[`logic_loader.py`](../../../../tensilelite/tensilelite/Kintsugi/logic_loader.py), replays the
edits on the loaded solutions, and writes a plan. The `space` package reads a logic file the
same way for its witnesses and its oracle queries. The package needs only an architecture to
build the catalog, and it can place a tuning config's permutations in the parameter space
without a logic file.

## Requirements

The planner needs Python 3.10 or later, an importable `rocisa`, and the ROCm compiler
(`amdclang++`). The loader uses the logic file's `ArchitectureName` to query `amdclang++`, so
you do not need a matching GPU. The logic file must be inside this Git checkout, because the
plan records the file's path in the repository and the checkout's revision.

## Quick start

Run these commands from the repository root.

```sh
cd projects/hipblaslt/tensilelite
logic=tensilelite/Kintsugi/tests/fixtures/gfx942.yaml

python3 -m tensilelite.Kintsugi "$logic" --compute-units 304 --target WorkGroupMapping=4
python3 -m tensilelite.Kintsugi space why --logic "$logic" --slot 0 --set PrefetchGlobalRead=3
```

The first command plans launch overrides for the two exact rows of the fixture and prints a
`kintsugi.candidates/1` document with four independent edits. For row 0, one proposed edit
changes `GlobalSplitU` from 2 to 1 and the other changes `WorkGroupMapping` from 8 to 4.

The second command asks whether the kernel in slot 0 can use `PrefetchGlobalRead=3`. It prints
a `why` record that reports the request as `refused`. The record includes the generator's
message, `Kernel Uses 148992 > 65536 bytes of LDS`, and identifies the `reject()` call in
`Solution.py` that rejected the request.

Each command takes a second or two. Both commands write JSON to stdout, or to a file with
`-o FILE`, and the generator's own output goes to stderr.

## Documents

The planner writes plans and space documents as JSON. It reads two JSON tables, one for
runtime-tunable parameters (`kintsugi.tunable-parameters/1`) and one for structural parameters
(`kintsugi.structural-parameters/1`). Each plan, space document, and table identifies its
schema in a `schema` field.

A launch plan (`kintsugi.candidates/1`) covers one logic file. The plan contains the proposed
launch overrides with the generator's verdict on each, and it lists any rows that the launch
planner could not plan.

A structural plan (`kintsugi.structure/1`) also covers one logic file. For each selected
kernel, the plan lists the structural parameters, the neighboring candidate values for each
stored value, and the verdict on each candidate. A `kintsugi.structural-edit/1` result records
the verdict on a single requested edit to a stored solution.

Each `space` query command prints one `kintsugi.space/1` record. A full space document uses
the same schema and contains the following sections.

- Catalog
- Witnesses
- Query answers
- Evidence

The [launch planner](launch-planner.md) and [structural planner](structural-planner.md) pages
describe their plan formats. [Planner parameter space](parameter-space.md) explains the space
document and its query records. The generated [API reference](../api-reference.md) lists each
schema and the module that defines it.

The planner writes each document as sorted JSON with two-space indentation and a final newline.
It treats a non-finite number as an error. Only the report from `space parity` omits the
`schema` field.

## Python API

Import the planner's public names from `tensilelite.Kintsugi`.

```python
from tensilelite.Kintsugi import evaluate_edit, plan_candidates, plan_structure
```

When you first use a public name, `tensilelite.Kintsugi` loads the module that defines it.
This lets you import the parameter tables without loading the kernel generator. The `space`
package also loads its modules on demand. Its `schema` and `evidence` modules need only the
standard library, so the utility can read planner documents on a machine that has no `rocisa`.

Run this example from `projects/hipblaslt/tensilelite`.

```python
from tensilelite.Kintsugi import plan_candidates, tunable_parameters

plan = plan_candidates("tensilelite/Kintsugi/tests/fixtures/gfx942.yaml", compute_units=304)
print(sorted(tunable_parameters()))
```

The generator keeps process-wide state, such as its global parameters and its ISA table.
[`generator.py`](../../../../tensilelite/tensilelite/Kintsugi/generator.py) has what a
derivation needs to work with that state. A caller holds the module's lock while TensileLite
derives a solution. Inside the lock, `generator_state()` resets the generator's globals for the
derivation and restores the caller's values afterwards. The module imports the generator only
when one of its functions runs.

The generated [API reference](../api-reference.md) lists each function's signature and
docstring.

## Verdicts

`legal` and `accepted` mean that TensileLite derived a valid kernel, but nothing in
`tensilelite.Kintsugi` assembles, runs, or times it. Use the utility to time a launch override
against the incumbent. Rebuild the library before you measure a structural edit.

- `runtime_expressible` means that the solution advertises support for a launch override. The
  flag does not guarantee a successful launch or a speedup.
- A derivation trace records the reads and writes it observes, and it does not cover every
  path through the generator.
- Each structural candidate replaces one stored parameter value in a single kernel with a
  neighboring value. These candidates are not a search of the parameter space.
- The `space` oracle loads one solution in isolation. Use `space parity` to measure how closely
  the oracle's answers match the results for whole logic files.
- The runtime keeps the original settings when an overlay does not match the selected kernel,
  the problem, or the device.

## Running the tests

Run the planner suite from `projects/hipblaslt/tensilelite`.

```sh
python3 -m pytest -q tensilelite/Kintsugi/tests
```

`tox -e kintsugi` runs the same suite in its own environment without installing Origami's
Python package, so pytest skips the tests that require it. TensileLite's coverage environments
exclude the planner, so use `utilities/kintsugi/scripts/run-tests.sh --coverage` to run both
Kintsugi suites and measure planner coverage.

If `rocisa` has not been built, pytest still collects the suite but reports one skipped test
for each test module that imports the generator at module scope. In
[`tests/conftest.py`](../../../../tensilelite/tensilelite/Kintsugi/tests/conftest.py), list
every such test module in `GENERATOR`. A test checks that `GENERATOR` contains exactly the
names of the modules that fail to import without `rocisa`. [Testing](../testing.md) describes
the markers, the runner for both suites, and the coverage check.

## Related pages

- [Launch planner](launch-planner.md)
- [Structural planner](structural-planner.md)
- [Planner parameter space](parameter-space.md)
- [Adding a parameter](adding-a-parameter.md)
- [Kintsugi overview](../overview.md)
- [API reference](../api-reference.md)
