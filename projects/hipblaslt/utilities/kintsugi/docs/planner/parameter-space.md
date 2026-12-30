# Planner parameter space

The planner's `space` package describes the generator's configuration space as a
`kintsugi.space/1` document. It places the kernels of a logic file, or the permutations of a
tuning config, in that space without producing a plan. Use the utility's
[commands and viewer](../parameter-space.md) to explore these documents.
[Design language](../design-language.md) explains how the viewers draw them.

A witness is one complete assignment of values that a named generator entry point accepted, and
it is the only object in a document that asserts legality. Every other object in the document is
a field, a request, an answer to a request, or a property attached to a witness.

## Document format

A `kintsugi.space/1` document has exactly four sections.

`catalog` lists the fields of one architecture. A field is identified as `namespace/name`, for
example `solution/DepthU`. The planner uses the generator's own tables and source code to create
a catalog field for each of the following.

- a registered parameter
- a matrix-instruction key
- a default for the problem type or for an internal support parameter
- a key that the derivation assigns
- a capability key that the derivation reads
- a launch quantity

If a file stores a key that never appears in the generator's source code, the planner classifies
the key as a `carried/*` field of that file. A key that the planner cannot account for is an
`unclassified/*` field. The planner uses `structural_parameters.json` to add labels and probe
policies to fields. Which fields exist never depends on that file.

The planner also reads the generator's syntax tree and records each refusal site in the catalog
as a rule. A rule is a `reject()` call, a `Valid = False` assignment, or a `raise` statement.

`witnesses` has one section per source, and each section has a profile and a scope. The profile
is `logic-load` for a logic file and `benchmark-config` for a tuning config. The scope is `full`
when every slot was derived with its whole file loaded. A `logic-load` section stores every slot
in columns, including the slots that no row selects. For each slot, the columns record the
requested and the effective values, the origin of each request, and any type mismatch. The row
index keeps every component of every row key.

`queries` contains the oracle's `moves`, `slice`, and `why` records. The oracle answers each
query in `isolated` scope by loading a single solution. `evidence` contains properties of
witnesses and never adds a witness.

Each query command prints a single query record, while `light` and `region` each print a record
of their own type. Each record includes its schema name. A `light` record lists every value that
one stored kernel or one config permutation binds. If you specify an exact row, the record also
includes the launch sizes of that row. A `region` record lists, for each field, the values that
an unexpanded tuning config requests and the number of permutations that request each value.

Values are typed, so `True` is not `1`. The format tags floats and versions and writes an
integer beyond `2**53 - 1` as text. Each column marks its own missing entries without encoding
them as values.

[`space/schema.py`](../../../../tensilelite/tensilelite/Kintsugi/space/schema.py) defines the
contract. It needs only the standard library, so a reader without the generator can import it.

## Commands

Run the planner's `space` commands from `projects/hipblaslt/tensilelite` to print any part of a
document.

```sh
logic=tensilelite/Kintsugi/tests/fixtures/gfx942.yaml
python3 -m tensilelite.Kintsugi space witnesses --logic "$logic" -o space.json
python3 -m tensilelite.Kintsugi space slice --logic "$logic" --slot 0 \
    --fields DepthU,1LDSBuffer --values DepthU=32,64
python3 -m tensilelite.Kintsugi space region \
    --config tensilelite/Kintsugi/tests/fixtures/config_gfx942.yaml --arch gfx942
```

`python3 -m tensilelite.Kintsugi space --help` lists the commands, and each command's `--help`
lists its options. The [generated reference](../api-reference.md) lists the same commands and
options, together with the schemas.

Each command prints JSON to stdout by default. With `-o FILE`, it writes the file atomically, so
the output file is either complete or absent.

The planner reads a tuning config for one architecture at a time, so `--config` requires
`--arch`. Use `--problem` to select a benchmark problem in the config and `--group` to select a
size group. Both default to 0. `--values` and `--set` take JSON values, so `true` and `1` are
different values.

Every command exits with 2 on an invalid invocation. `parity` exits with 0 when the measurement
is complete and the isolated and whole-file results agree, with 1 on a disagreement, and with 3
when the measurement is incomplete. The planner's `parity` report has no `schema` field, while
the utility's `space parity` command tags the same report as `kintsugi.space-parity/1`.

## Request states

Each oracle request ends in exactly one state.

| State | Meaning |
| --- | --- |
| `accepted` | The generator derives a valid kernel, and the answer is a move. |
| `refused` | When the generator invalidates a request, the answer lists the reasons and the corresponding rules. If library creation would refuse a value's type, the answer reports the expected type without citing a rule. |
| `normalized` | The generator replaces the requested value with another, so the answer is never a move. |
| `indeterminate` | The oracle cannot certify the request. |
| `unprobed` | The request is never put to the generator, because the value falls outside the field's registered domain for the architecture. |

A request is `indeterminate` in the following cases.

- The request sets or carries `NoReject` or names a handwritten kernel. The oracle returns
  `indeterminate` for such a request before it asks the generator anything.
- The derivation raises an exception that no rule in the catalog raises.
- The generator accepts or normalizes a value whose type in the request differs from its
  registered type.
- A parity report has quarantined the stratum of the request.

## Queries

Each query starts from one accepted witness and supplies replacement values for selected stored
fields. For the fixed answer, the oracle pins those fields and leaves every other stored input
unchanged. If the fixed answer is a refusal, the oracle retries the request once with the
companions released. The companions are the values that the generator derives from the request,
and they never include the value of a matrix-instruction field. The oracle records the released
answer and its `closure` beside the refusal.

Only accepted answers are moves, and each move records the following.

- the base witness and the result witness
- the request, the mode, and the closure
- the stored fields that the move changes or removes
- the launch quantities that the move changes
- a patch of `set` and `remove` operations
- any other slots of the same file that already store the result

The oracle caches answers by context, stored inputs, and typed request. If you pass
`--parity-report REPORT` to `moves`, `slice`, or `why`, the command hides all answers in any
stratum with a disagreement in that report.

[`space/query.py`](../../../../tensilelite/tensilelite/Kintsugi/space/query.py) implements the
oracle, and [`space/probe.py`](../../../../tensilelite/tensilelite/Kintsugi/space/probe.py)
implements the default probes. The oracle uses the same replay as the
[structural planner](structural-planner.md).

### `moves`

`moves` runs the default probes for every field, and the answers for a given kernel form its
star. For a field with a small domain, `moves` probes every value except the kernel's own. For a
large domain, it probes the values in use, the neighbors of the kernel's own value, and the
extremes of the domain. A default probe never sets a bypass flag and may set a diagnostic field
only to its neutral value.

For each enumerated field, `moves` with `--complete` probes every registered value except the
kernel's own. Unless you specify `--field`, it skips bypass fields and the non-neutral values of
diagnostic fields.

`moves` reports coverage for each field. Coverage includes the kernel's own value as `accepted`,
so the totals of the five states add up to the size of the domain.

### `slice`

`slice` uses one to three fields as axes and queries every combination of their values. A slice
has one cell per combination and at most 4096 cells. In each cell, the oracle pins every axis,
even when its value matches the kernel's own value. The cell records the fixed answer as its
`state` and keeps the released answer beside it. If you omit `--values` for an axis, `slice`
uses the whole registered domain of the field.

A slice is `closed` only when every axis covers its whole domain and no cell is indeterminate or
unprobed. Treat a refused cell as refuted only if the slice is `closed`.

### `why`

`why` submits one request to the oracle and reports the request's state, the generator's
message, and any type mismatch. The record lists the stored witnesses that bind the requested
values and cites the rule behind each refusal. If the oracle retries the request, `why` also
reports the released answer.

## Evidence

An evidence record describes a property of its subject. Any of these objects can be the subject
if the document already contains it.

- a witness
- a request
- a move
- an invocation of a witness on one exact row and one device
- an ordered comparison of two invocations
- the catalog

A fact that matches no witness is kept as an `unbound` record, which has no subject and never
becomes a witness.

Each record's identifier is a hash of all its other parts.

- subject, if any
- scope
- kind
- payload
- producer
- digest of the source

The kind of a record determines which subjects are valid. A `reads` record describes a witness,
and a `refusal` record describes a request. Forecasts and measurements describe ordered
comparisons of two invocations.

For each kernel in a logic file, `witnesses --reads` attaches a `reads` record. The record lists
the reads made by the returned copy of the kernel's state during derivation. To attach
previously saved records to those kernels, use `--evidence FILE`. The utility produces the
forecasts and the measurements, and [Parameter space](../parameter-space.md#evidence) shows how
to attach them.

Attaching evidence leaves every other section unchanged, byte for byte.
[`space/evidence.py`](../../../../tensilelite/tensilelite/Kintsugi/space/evidence.py) defines
and validates the record kinds using only the standard library.

## Parity

The oracle loads a single solution, while library creation loads the whole file. `parity`
compares the answers to the same requests under both conditions.

`parity` stratifies its sample by library type, layout, and move class and balances it across
accepted, refused, and normalized answers. It then replays each sampled answer with the whole
file loaded. When `parity` applies the patch of an accepted move, the generator must derive the
same result witness. For a normalized request, the generator must derive the witness that the
answer recorded. A request that was refused in isolation must also fail with the whole file
loaded.

If a reload fails and no rule explains why, `parity` marks the result as indeterminate and never
counts it as an agreement. A single disagreement quarantines its stratum. `parity` reports every
shortfall in the sample.

## Validation and tests

`validate` checks a document against the following invariants.

- Each witness is complete, which means that every slot requests each defaulted field and every
  accepted slot binds it.
- Identifiers match their content.
- Slot states agree with the attestation.
- Row keys decode to slots in the same section.
- The moves of each query are exactly its accepted answers.

The catalog tests fail if they detect any of the following discrepancies between the catalog and
the generator.

- a missing field for a registered key, a matrix-instruction key, or a default
- a registered list that fails to preserve each value and its type on a round trip
- a field without a lane
- a missing field for a capability key that the generator reads
- a module that refuses a solution but is not one of the modules in the rule inventory
- a `reject()` call that is missing from the inventory

The fixtures must not contain `unclassified/*` fields.

`tests/goldens/` contains goldens for each fixture's default star and for one slice. Each golden
stores only results, so changing the generator's source code can cause a golden test to fail
only if a recorded result changes. If you intend to change a result, rerun the tests with
`KINTSUGI_UPDATE_GOLDENS=1`, review the difference, and commit the updated golden.

## Limitations

- The oracle loads one solution in isolation. `parity` checks a sample of the oracle's answers
  by replaying the corresponding requests with the whole file loaded.
- `accepted` means that TensileLite derived a valid kernel. Nothing in the `space` package
  assembles, runs, or times that kernel.
- A slice covers at most 4096 cells.
- To build the region of a tuning config, the planner counts at most 65536 combinations of group
  entries. It refuses a config that has more.

## Related pages

- [Planner overview](overview.md)
- [Parameter space](../parameter-space.md)
- [Structural planner](structural-planner.md)
- [Design language](../design-language.md)
- [API reference](../api-reference.md)
