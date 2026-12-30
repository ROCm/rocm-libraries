# Parameter space

The parameter space is TensileLite's configuration space for one logic file, or for one size
group of a tuning config. To see which values the generator accepts for each field of a kernel,
use the `space` commands to print the parameter space as JSON or export it as an offline viewer
page. The oracle checks proposed changes to a kernel's stored values by querying the generator.
With only the generator's loader, you can inspect the parameter space without a report, a
scorer, or a GPU.

Run the examples from `projects/hipblaslt/utilities`, with `$logic` set as in
[Getting started](getting-started.md#planning-edits-for-a-shipped-logic-file).

```sh
python3 -m kintsugi space catalog --arch gfx942 --output catalog.json
python3 -m kintsugi space light --logic "$logic" --slot 0 --row 0 --json
python3 -m kintsugi space export --logic "$logic" --slot 0 --output space.html --space-json space.json
```

For each field that TensileLite recognizes on the target architecture, `space catalog` lists its
domain, its lane, and the rules that refer to it. `space light` prints the field values that one
stored kernel binds. Use `--slot` to specify its solution slot in the logic file and `--row` to
specify the ordinal of an exact row that selects that slot. `space export` writes the viewer
page. Pass `--space-json` to also save the JSON documents that the viewer uses to draw the
space.

The `space` commands write `kintsugi.space/1` documents. The exceptions are `space parity`,
which writes a `kintsugi.space-parity/1` report, and `space export --json`, which prints a
`kintsugi.space-export/1` summary of the page that it wrote.

## Terms

| Term | Meaning |
| --- | --- |
| Field | A field is one TensileLite state key in a namespace, such as `solution/DepthU`, `problem/DataType`, `derived/LdsNumBytes`, or `launch/GlobalSplitU`. Kintsugi builds the [field catalog](planner/parameter-space.md#document-format) from TensileLite's registered parameters and matrix-instruction keys, along with the problem type and the internal support defaults. The catalog also includes the keys that TensileLite assigns during derivation and the probed capabilities. |
| Witness | A witness is a stored kernel that the loader accepted, or a permutation of a tuning config that the generator accepted. For each field, a witness records the requested value, the origin of the request, and the derived value. Only a witness establishes that a combination of field values is legal. The viewer draws one line per witness through one value in each field, so two values are connected only if the same witness binds both. |
| Unchecked | If a kernel stores `NoReject` or names a handwritten kernel, the viewer lights it and labels it `unchecked`. Unchecked kernels have no moves, do not count toward any band, and cannot support pins. |
| Context | The context consists of the target's capability facts, the problem type, and the internal support parameters. The viewer shows them in the folded context lane. |
| Row | Selecting an exact row of the logic file adds the launch sizes without changing the kernel. If the reader does not support the index order of a row, it marks the row `indeterminate`. |

## Viewer

For a given input, `space export` always writes the same bytes to a single offline page. The
viewer draws the parameter space with Canvas 2D and the DOM, and it loads nothing from the
network. The content security policy uses hashes to allow only the page's own script and style.
[Design language](design-language.md) explains what the viewer's marks and colors mean.
Kintsugi's other viewer, the [optimization graph](optimization-graph.md), reads reports.

Select a kernel by slot, tile (`256x128`), row (`4096x1024`), or name. For each bound field, the
inspector shows the requested value, the effective value, and the origin of the request.

Click a value to pin it. The viewer keeps only the kernels that bind every pin, and it clears
your selection if the selected kernel does not bind the new pin. When no remaining kernel binds
a value, the viewer uses a hollow mark to indicate that the value's legality is unknown. Each
column footer counts only values bound by an accepted kernel. The viewer still displays values
that kernels request but never bind.

Under Moves, the inspector lists each request for the selected kernel under one of the labels
legal, refused, normalized, indeterminate, unprobed, or released companion. Only legal requests
and released companions count as moves. When you select a move, the inspector shows its recipe
and a copy button or explains why the move has no recipe. If the move changes a kernel field,
the viewer redraws the lit path through the new values.

The `Rules` overlay is off by default. Once you enable it, focus on a field to see which rules
mention it, or focus on a refusal to see which rules explain it.

Repeat `--logic` to include several files on one page, and pass `--slot` to open the viewer with
a specific kernel selected. With `--no-rows`, `space export` omits the exact-row index. The
viewer then reports the rows of each kernel as unknown, because it cannot tell whether any row
selects the kernel. If the page would exceed 20 MB, `space export` refuses to write it and
suggests a smaller scope. It never drops content silently.

## Oracle queries

`space moves`, `space slice`, and `space why` each load one accepted kernel in isolation and ask
the generator to check proposed changes to its stored values.

```sh
python3 -m kintsugi space moves --logic "$logic" --slot 0 --output moves.json
python3 -m kintsugi space why --logic "$logic" --slot 0 --set PrefetchGlobalRead=3
python3 -m kintsugi space slice --logic "$logic" --slot 0 --fields DepthU,1LDSBuffer --values DepthU=32,64
```

The oracle reports one state for each request. Every `accepted` answer is a move to a valid
kernel that the generator derived. A `refused` answer includes the generator's message. It also
identifies the rule that caused the refusal unless the generator refused the supplied type. A
`normalized` answer means that the generator replaced the requested value with another. Neither
a refusal nor a normalization is a move.

The oracle reports `indeterminate` if the checks are bypassed or the derivation raises an
unexplained exception. It returns the same state if the generator accepts or normalizes a
registered value that you supplied with a different type. An `unprobed` value lies outside the
registered domain of its field, so the oracle never asks the generator about it.

A move identifies the resulting kernel and lists the bindings that differ from those of the base
kernel. Kintsugi exports the move's patch as typed `set` and `remove` operations, so a reader
can check the result without the generator. [Structural edits](structural-edits.md) shows how to
turn a legal move into a logic patch.

If the generator refuses a request with all other inputs fixed, the oracle retries it once. On
the retry, the generator again derives companion fields such as `DepthU` and the vector widths.
The oracle labels the second answer as released and reports it alongside the original refusal.
It never releases a matrix-instruction field.

`space moves` runs the default probes for the selected kernel. It reports the state of every
request and includes the resulting move for each `accepted` request. Use `--field` to restrict
the query to one field. For each enumerated field, `--complete` replaces the default probes with
checks of every registered value except the kernel's own. Without `--field`, the query still
skips bypass fields and the non-neutral values of diagnostic fields.

`space slice` checks every combination of values for one to three axis fields, up to 4096 cells.
Use `--values` to specify the values along an axis and `--set` to pin a field that is not one of
the axes. A cell is `unprobed` if one of its values falls outside the registered domain of its
field. A slice is `closed` only when every axis covers its domain and every cell is decided.

`space why` checks one request and counts the stored kernels in the file that bind the requested
value. It reports the state of the request, the reasons for that state, and the rules behind
them.

Name a field as it appears in the logic file (`DepthU`) or include its namespace
(`solution/DepthU`), and write values as JSON (`true`, `32`, `[2, 8]`). The oracle preserves
every pin exactly as you enter it and passes registered values to the generator with the type
that you supply. For example, if you enter `BufferLoad=1`, the oracle passes the integer `1` to
the generator even though the registered value is `true`. If you supply a registered value with
a different type and the generator refuses it, the oracle returns `refused` with a type error
message and no rule. Each answer applies only to the exact request that you submitted.

[Planner parameter space](planner/parameter-space.md) defines the request states and the queries
in full.

## Parity check

The oracle loads each kernel in isolation, while library creation loads the whole logic file.
`space parity` [samples the oracle's answers](planner/parameter-space.md#parity) in each stratum
and compares them with the results of reloading the whole file. A stratum is a combination of
library type, layout, and move class. The command reports every shortfall in the sample and
every stratum with a disagreement.

By default, `space parity` checks 200 reloads per stratum (`--per-stratum`) and 2000 per library
type (`--per-type`). For each library type, `--kernels` limits the number of kernels that the
oracle checks, and `--budget` sets the time limit. Set `--seed` to reproduce the sample.

`space parity` exits with `0` if the check completes and every result agrees, with `1` on a
disagreement, and with `3` if the check is incomplete. If a missing tool prevents a reload, the
comparison is inconclusive.

Use `--parity-report` to pass the report to `space moves`, `space slice`, or `space why`. Each
command then hides all answers from any stratum with a disagreement.

## Evidence

Kintsugi attaches the [evidence records](planner/parameter-space.md#evidence) from saved files
to the space as properties of existing witnesses. Attaching evidence never creates a witness,
and it never changes a byte of the catalog, the witnesses, or the query answers.

To show evidence in the viewer, run `space export` with `preview.json` from
[Getting started](getting-started.md#planning-edits-for-a-shipped-logic-file), `structure.json` from
[Structural edits](structural-edits.md), and `moves.json` from
[Oracle queries](#oracle-queries).

```sh
python3 -m kintsugi space export --logic "$logic" --report preview.json --structure structure.json \
  --query moves.json --output space.html
```

`space evidence` attaches the same files and writes the document without a page. `space export`
requires `--logic` with any evidence option because evidence binds only to kernels in logic
files.

With `--query`, Kintsugi checks each saved `moves`, `why`, or `slice` record against the
document that contains its base witness and then attaches the record to that document byte for
byte. A `--report` or `--query` file can contain one record or an array. `--reads` records which
fields the generator reads when it derives each kernel.

[`space/imports.py`](../space/imports.py) reads evidence from saved files, while
[`space/origami.py`](../space/origami.py) produces forecasts.
[`space/collect.py`](../space/collect.py) attaches both to the space.

### Moves and refusals

Kintsugi records a legal runtime edit from a report as a launch move for the kernel and exact
row specified by the edit. A legal structural edit from a plan becomes a kernel-wide move. Each
move has a realization (`launch_override`, `rebuild_library`, or `rebuild_kernel`). When
possible, Kintsugi also includes a recipe with the fields `arguments`, `operations`, `commands`,
and `realization`. A launch move without `launch_override` has neither runtime support nor a
recipe. For a refused edit, Kintsugi keeps the generator's reasons and omits the recipe. If you
attach a report, you can use `--receipt` to include the runtime receipt for an edit that it
lists.

Reports use the `logic-row-v1` scheme for edit identifiers, and structure plans use
`logic-solution-v1`. Kintsugi keeps each edit identifier as an alias that resolves to the
corresponding move or request.

### Forecasts and measurements

A forecast or a measurement describes an ordered pair of launches on one exact row and one
device, with `delta_pct = 100 * (trial - base) / base`. An `ok` forecast reports a numeric
`delta_pct` and marks the result as a `tie` if that value is zero. When the model cannot see the
change, the status is `blind`. The remaining statuses are `unsupported`, `error`, and
`not_asked`. Fixture timings are previews, so Kintsugi creates no runtime record for them.

With `--score-origami`, Kintsugi calls the native module of Origami's edit scorer to compute
forecasts for ordered pairs of slots in the first logic file. Use `--compare` to specify the
pairs. Kintsugi also adds a `model-reads` record that lists the fields that Origami reads.

Kintsugi looks for the module alongside `origami-score` unless you specify a different directory
with `--origami`. `origami-score` is built from `shared/origami`, and
[Getting started](getting-started.md#requirements) explains how. If the module is
missing, every forecast has the status `not_asked`. Kintsugi refuses `--origami` and `--compare`
without `--score-origami`.

### Binding

A fact binds to a witness only if the logic file, the architecture, and an accepted slot match.
The fact must name every companion file. If the fact and the witness both specify a CU count,
the counts must agree. For a row-specific fact, Kintsugi also checks that an exact row with the
same problem size selects that slot. A structural move applies to the whole kernel, so it binds
without a row. If a fact matches no stored witness, Kintsugi lists it as unbound and lights
nothing in the viewer.

## Tuning configs

The `benchmark-config` profile uses `BenchmarkProcess` to read a tuning config just as a
benchmark run does. Kintsugi reads one size group of one problem for one architecture. When you
pass `--config`, you must specify the architecture with `--arch`. Use `--problem` to select an
entry of `BenchmarkProblems` by index and `--group` to select its size group. If you omit both
options, Kintsugi reads the first problem and its first size group. Nothing is built or run.

```sh
config=../tensilelite/tensilelite/Kintsugi/tests/fixtures/config_gfx942.yaml
python3 -m kintsugi space region --config "$config" --arch gfx942 --json
python3 -m kintsugi space light --config "$config" --arch gfx942 --permutation 0 --json
python3 -m kintsugi space export --config "$config" --arch gfx942 --permutation 0 --output config.html
```

Without a permutation, a size group is a region. For each field, a region lists the values that
the group requests and the number of permutations that request each value. A region has no
witness, so the page draws no line through it. Kintsugi keeps the entries of each `Groups` list
together. When two groups set the same parameter, Kintsugi follows the generator's merge order,
so it uses the later setting and marks the earlier one as overridden.

When you pass `--permutation N`, Kintsugi uses `_build_and_validate_solution` to derive the
permutation at position `N`, just as a benchmark run does. An accepted permutation is a witness,
so the viewer draws it like a stored kernel. If a check fails, Kintsugi marks the permutation as
refused and reports the generator's message. When the derivation raises an exception that the
benchmark step would have swallowed, the permutation is `indeterminate`. If you do not have a
ROCm compiler that can probe the target architecture, every permutation is `indeterminate`. The
viewer draws no line for an `indeterminate` permutation.

For a tuning config, `space light` requires exactly one permutation, while `space export` can
take several. `space region` does not accept a permutation. `space export` accepts logic files,
a config, or both, and it puts the permutations of the config last on the page. A config witness
(`benchmark-config`) never shares a support set with a stored kernel (`logic-load`). Each pin
applies only to the file in which you set it.

A config is a `.yaml` or `.json` file. `space light` and `space export` refuse `--arch`,
`--problem`, `--group`, and `--permutation` without `--config`. The planner implements the
`benchmark-config` profile in
[`space/config.py`](../../../tensilelite/tensilelite/Kintsugi/space/config.py).

## Reading documents without the generator

[`space/reader.py`](../space/reader.py) reads and checks a `kintsugi.space/1` document with the
standard library alone. The benchmarks package installs the contract and evidence modules that
the reader imports, so the reader never accepts a record that it could not check.

## Related pages

- [Planner parameter space](planner/parameter-space.md)
- [Design language](design-language.md)
- [Structural edits](structural-edits.md)
- [Optimization graph](optimization-graph.md)
