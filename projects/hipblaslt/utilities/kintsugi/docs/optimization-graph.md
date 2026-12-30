# Optimization graph

The optimization graph shows why each edit in a Kintsugi report was proposed and what, if
anything, stopped it. It also shows any model forecasts and measurements for the edit.
`visualize` draws the graph as an offline HTML page, and `graph` writes it as JSON for an agent
or a script. Both commands accept one or more reports. If reports are your only input, neither
command needs a GPU, compiler, or scorer.

```sh
python3 -m kintsugi visualize --report kintsugi/tests/fixtures/viz/example.json --output example.html
python3 -m kintsugi graph --report kintsugi/tests/fixtures/viz/example.json --output example.json
```

Pass the report's logic file with `--logic` to include the stored kernel state. Kintsugi then
replays the file's structural parameters and builds the compile-time tier with the same forecasts
as `structure`. If you supply a saved [structure plan](structural-edits.md#structure-plan) for
that logic file with `--structure`, Kintsugi skips the replay and can build the graph without a
generator. Use `--no-structure` to omit the compile-time tier. When there is neither a generator
nor a saved plan, the command leaves the tier out and prints a note on standard error.

If you pass `--structure`, set `--logic` to the file used to generate the plan and omit
`--no-structure`. The command exits with code `5` if you break either rule.

`run --html` writes the graph of a run and includes the compile-time tier by default.

## Nodes and edges

For each exact row (M, N, K, and batch), the `problem` node records the tile grid, workgroups,
and grid occupancy. The `solution` node identifies the kernel that hipBLASLt selects for that row
and includes its stored configuration. When Kintsugi uses a plan to build the graph, the
`solution` node also records the kernel's derived quantities.

Each `parameter` node describes one parameter of the selected kernel. For a runtime parameter,
the node records the stored value, range, support flag, and starting value for edits. When the
split is automatic, the planner resolves the starting value. For a compile-time parameter, the
node records the stored value and the counts of legal and refused values.

The graph uses `derived` nodes for quantities that an edit changes and `constraint` nodes for the
guards that it must pass. Derived quantities include the workgroup count, split workspace size,
macro tile, and LDS usage in bytes.

Every proposed change, legal or illegal, has an `edit` node with its guard trace and any
available forecast, measurement, or recipe. The `outcome` node records the edit's status.

- win
- loss
- unresolved
- skipped
- error
- blocked
- illegal
- queued
- not queued
- preview
- legal and waiting for a rebuild

### Edge types

- `selects`
- `configures`
- `couples_to`
- `constrains`
- `proposes`
- `perturbs`
- `satisfies`
- `blocked_by`
- `outcome`

A `blocked_by` edge records the reason, while an `outcome` edge records the predicted and
measured changes.

## Tiers and provenance

Each node, edge, and edit records its `tier` (`runtime` or `compile_time`) and its `provenance`.

| Provenance | Badge | Meaning |
| --- | --- | --- |
| `static_oracle` | ORACLE | The logic file, the generator, or a static guard decides the result on the CPU, and that result is exact and repeatable. |
| `analytical` | PREDICTED | A named model forecasts the result on the CPU, and the forecast is not a measurement. |
| `measured` | MEASURED | The result is observed on a GPU, either when the edit is timed against the unchanged kernel or when the runtime refuses it. |
| `unmeasured` | UNMEASURED | A guard blocks the edit, or Kintsugi has neither a measurement nor a useful forecast for it. |

Kintsugi assigns each edit the first applicable evidence class in the order `measured`,
`blocked`, `analytical`, and `unmeasured`. The edit's `evidence` object stores `static`,
`analytical`, and `measured` evidence separately.

## Guards

A guard is a check that an edit must pass at a particular stage of a run. During planning,
Kintsugi checks the parameter range, the generator's legality verdict, LDS capacity, and the
support flag. It then applies the guards for queueing, binding, timing, and the final decision in
that order.

Kintsugi computes one guard instead of observing it. hipBLASLt drops a solution whose split
workspace exceeds 128 MiB, so Kintsugi marks an edit that would exceed the limit as blocked
before it is measured.

## Graph viewer

`visualize` writes one offline HTML file that loads nothing from the network.

The tier badge on each parameter and edit distinguishes launch overrides (RUNTIME) from stored
kernel state (COMPILE-TIME). A launch override requires no recompilation, while a change to
stored kernel state requires a library rebuild. The edit's recipe specifies whether the rebuild
compiles a new kernel.

The viewer shows evidence with a label and a line style.

- Solid line for ORACLE
- Dashed line for PREDICTED
- Bold line for MEASURED
- Dotted line for UNMEASURED

A BLOCKED edit is muted and marked with a circled slash. A percentage shows the change in kernel
time, so a negative value means the edited kernel runs faster.

Filter the graph by tier, evidence, outcome, and parameter. You can also search by size
(`4096x1536x64`), kernel, parameter, or edit ID.

Click a parameter or an edit to see its value, legal domain, verdict, forecast, and measurement.
The panel also shows the exact commands for trying another value. For a runtime edit, that is a
`run` command, and you can batch several runtime edits into one run. For a structural edit, the
panel shows the `patch`, rebuild, and timing commands.

Drag to pan, scroll to move, and hold Ctrl while scrolling to zoom. Select a node to highlight
its dependencies and the nodes it affects. To limit the layout to that neighborhood, double-click
the node or choose Focus. The Structure tab counts edits by tier and evidence, and selecting a
count filters the graph.

The graph viewer uses the styles in [`viewer/graph.css`](../viewer/graph.css) and does not follow
the parameter-space viewer's [design language](design-language.md).

## JSON format

Both `graph --output FILE` and `visualize --graph-json FILE` write a `kintsugi.graph/2` document
generated by [`graph.py`](../graph.py).

| Section | Contents |
| --- | --- |
| `tiers`, `provenances`, `evidence_classes` | These sections define the tiers, provenance values, and evidence classes and specify the cost and rule for each tier. |
| `nodes`, `edges` | These sections contain the typed graph. Nodes of the same exact row share its index in `rows`. |
| `parameter_domains` | Each entry records the parameter's tier. For a runtime parameter, the entry also lists the range and the neutral, alternative, and automatic values. For a compile-time parameter, it lists the group, the registered and stored values, and the counts of legal and refused values. |
| `constraints` | The graph records each guard's pass and fail counts and the reasons for its failures. It also records the formula or unit of each derived quantity. |
| `edits` | Each entry records the edit's tier, provenance, and selector along with the proposed change and its effects on derived quantities. The entry also contains the guard trace, `evidence`, any forecasts, the measurement if there is one, and `recipe`. |
| `runnable_commands` | These commands replan, preview, or measure edits and replay the structural parameters. `requires_gpu` identifies the commands that need a GPU. |
| `command_template` | The template contains the parts that the commands in `runnable_commands` are built from. Its `structural` entry contains the patch, apply, rebuild, and timing commands. |
| `summary_index` | The index groups edits by status, parameter, problem, and kernel, and it has counts by tier, provenance, and evidence. It also lists wins, regressions, and blockers, and the untested edits with the best forecast first. |

Refused edits have no `recipe`. For other edits, the recipe describes either a runtime override
or a patch to the logic file.

- A `runtime_override` recipe identifies the preview and measure commands by ID and includes the
  `--edit` arguments, bench option, and overlay column.
- A `logic_patch` recipe specifies the `patch` arguments and the exact lines to replace. Its
  `rebuild` field is `kernel` or `library`, and `unset` lists the fields that fall back to the
  file's defaults.

If you pass several reports, Kintsugi writes one JSON array with a separate graph for each
report.

## Related pages

- [Runtime edits](runtime-edits.md)
- [Structural edits](structural-edits.md)
- [Parameter space](parameter-space.md)
- [Design language](design-language.md)
- [API reference](api-reference.md)
