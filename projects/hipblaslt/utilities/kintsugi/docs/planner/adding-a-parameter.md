# Adding a parameter

To let Kintsugi plan edits to a new TensileLite parameter, add the parameter to exactly one of
the planner's two tables.

## Choosing the table

Use the runtime-tunable table if the generator, `hipblaslt-bench`, and the hipBLASLt runtime
already accept the value as a launch argument. Kintsugi can then time an edit to the parameter
without a rebuild.

If the logic file stores the value as part of the solution and nothing overrides it at launch,
use the structural table. Kintsugi can then check an edit with the generator, but the edit
needs a rebuild.

Kintsugi rejects the structural table if a parameter name appears in both tables.

## Adding a runtime-tunable parameter

The planner, the utility, and the C++ runtime build all read the same definition of each
parameter from
[`tunable_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/tunable_parameters.json).

1. Create the new entry by copying an existing one so that you include every field.
2. Set `name` to the parameter name in TensileLite and provide the `label` and `description` to
   display in reports.
3. Find the flag for the override in the kernel's internal support parameters and put its name
   in `support_flag`. In `blocked_by`, list the problem-type and internal-support flags that
   prevent the override even when the kernel supports it.
4. Set `range` to the minimum and maximum override values. Use `neutral` for the value that
   disables the mechanism and `alternative` for the value that Kintsugi proposes when a kernel
   already uses `neutral`. For `automatic`, use the stored value that the runtime resolves at
   each launch, or null. Set `directional` to true if switching to `neutral` turns the
   mechanism off and switching away from `neutral` turns it on.
5. Use `cache_column` for the column name in the tuning-cache overlay and `bench_option` for
   the `hipblaslt-bench` option that sets the parameter. In `runtime`, name the corresponding
   C++ fields and setters.
6. Set `automatic_resolver` only if a resolver registered in
   [`automatic.py`](../../../../tensilelite/tensilelite/Kintsugi/automatic.py) can determine
   the launch value for the automatic setting. Automatic incumbents stay unresolved if you
   leave `automatic_resolver` unset, but planning fails if you specify an unregistered name.
   [Launch planner](launch-planner.md#automatic-splits) describes how the automatic split is
   resolved and recorded.

The loader checks an entry when it first reads the table, and it reports what is wrong. The
bounds of `range` must be positive integers, and `neutral` and `alternative` must be distinct
values within those bounds. The automatic value must lie outside the range, so that it can
never be mistaken for an override. Names, labels, cache columns, and bench options must be
unique across the table.

Each overlay row must include a cache column for every parameter in the table. Overlays
exported before you add the parameter lack the new column, so the runtime replays them without
applying any edits. Export the overlay again, and regenerate
[`tests/fixtures/overlay_golden.csv`](../../tests/fixtures/overlay_golden.csv), which the C++
store test embeds.

Run the launch planner on a logic file whose kernels support the override. Inspect the proposed
edits to the new parameter before you run the planner tests.

```sh
cd projects/hipblaslt/tensilelite
python3 -m tensilelite.Kintsugi tensilelite/Kintsugi/tests/fixtures/gfx942.yaml --compute-units 304
python3 -m pytest -q tensilelite/Kintsugi/tests
```

## Adding a structural parameter

1. Add an entry to
   [`structural_parameters.json`](../../../../tensilelite/tensilelite/Kintsugi/structural_parameters.json)
   with the TensileLite parameter name, a short label unique within the table, and a
   one-sentence description.
2. Assign the parameter to one of the groups defined in the table (geometry, memory,
   scheduling, or dispatch).
3. Choose a [`neighbors` policy](structural-planner.md#candidate-values) based on the candidate
   values you want the planner to try.

For each entry, a test checks that the parameter is part of the stored solution state and that
TensileLite registers its values in `validParameters`. The loader rejects the table if an entry
uses an unknown group or policy, duplicates a name or label, or uses a parameter name from the
runtime-tunable table.

The catalog of the [planner parameter space](parameter-space.md) takes its fields from the
generator and only its labels and probe policies from the structural table.

Run the structural planner on a logic file. For each edit to the new parameter, check whether
the planner's verdict matches what you expect from TensileLite. Then run the planner tests.

```sh
cd projects/hipblaslt/tensilelite
python3 - <<'EOF'
from tensilelite.Kintsugi import canonical_json, plan_structure

print(canonical_json(plan_structure("tensilelite/Kintsugi/tests/fixtures/gfx942.yaml")))
EOF
python3 -m pytest -q tensilelite/Kintsugi/tests
```

Replace the fixture with a logic file shipped for your target architecture. Make sure it
contains exact rows, since those are the only rows the structural planner reads.

## Related pages

- [Launch planner](launch-planner.md)
- [Structural planner](structural-planner.md)
- [Planner parameter space](parameter-space.md)
- [Runtime edits](../runtime-edits.md)
- [Structural edits](../structural-edits.md)
- [API reference](../api-reference.md)
