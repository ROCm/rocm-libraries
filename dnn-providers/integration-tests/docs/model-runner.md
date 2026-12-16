# Model runner

`hipdnn_model_runner_tests` makes test cases from an operation model at run time. It does not
read bundle files. It generates one case, runs it, records it, and discards it. Then it goes to
the next case.

The option `HIPDNNINTEGRATIONTESTS_ENABLE_MODEL_RUNNER` builds it. The option is ON by default.

## Files

Each operation has a folder `models/<op>/`. The build copies it to
`lib/integration-test-bundles/models/<op>/`. The runner reads the copy next to its own binary,
so an edit to an installed file takes effect without a rebuild.

| File | Contents |
|---|---|
| `model.yaml` | Settings, their values, a usage label per value, rules, named bases, tensor shapes, tier counts |
| `model.graph-template.json` | The graph, with `${case....}` placeholders that the runner fills |
| `fingerprint.txt` | The hash of `model.yaml`, `pins.yaml`, `model.graph-template.json`, the shape group file and the generator version, with carriage returns removed. The runner stops when it does not match |
| `ledger.support.json` | Per engine and GPU: the case keys that the engine accepted and got right |
| `pins.yaml` | Optional. Hand-written cases that `--cases pins` runs from their tier up. A pin that is an exact case of a real model carries `real_model: true` (default `false`); the runner reads the key, and `--shapes` does not act on pins. A pin may not set a value or a combination that an `exclusions:` entry declares as a gap: loading the pins refuses it and names the entry (the planned must-refuse pins are the only exception and do not exist yet). A pin can name a fill profile or give its own input ranges (see [Fill profiles](#fill-profiles)); only a pin's own ranges enter its case key |
| `shape_groups.yaml` | Optional. The shape groups that `shape_groups` names. The fingerprint also covers this file |

`model.yaml` also holds `exclusions`: what the model declines to test, each entry with a category
and a reason. It lists schema fields and enum values, and combinations of values. See
[Schema coverage](#schema-coverage).

The loader rejects an axis id that starts with `#`. Inline fill lines in a case key start with
`#fill`; fingerprint headers start with `#file`.

These optional `model.yaml` keys are for the shapes generator:

- `shapes_only: true` on an axis value or a size class: only the shapes generator picks the value,
  on a shape axis.
- `shape_axes: [<axis id>, ...]`: the axes that the shapes generator changes. It keeps every other
  axis at the base. A group must be all inside or all outside this list.
- `shape_contexts: [<axis id>, ...]`: shape axes whose values the shapes generator takes one at a
  time as a context. An axis of a group stands for the whole group.
- `cost: {expression: "<expression>", limits: {quick: N, standard: N, comprehensive: N, full: N}}`:
  the cost of one case, from the variables, and the largest cost per tier. Each limit is at least
  1 and is not smaller than the limit of the tier below it. The generators with tiers keep each
  case within the limit of the tier its position falls in by the tier counts. Fuzzing has no
  tier and no limit.
- `shape_groups: {file: <file>, pair_with: {<axis id>: [<value id>, ...], ...}}`: groups of fixed
  shape axis values in `<file>`, one `- {id: <id>, values: {<axis id>: <value id>, ...}}` per line.
  The shapes generator gives each group with each `pair_with` value, and with no other shape value.
  An entry may carry `min_tier: <quick|standard|comprehensive|full>`: the group's cases are left
  out of the tiers below it and come in from that tier on, so they are in every higher tier too.
  Without it the group's cases come in at any tier whose cost limit admits them.

## Fill profiles

A fill profile is a group of input ranges, one per tensor (for example query and key from -3 to
3), used together as one value. `model.yaml` lists profiles under `fill_profiles:` as the values
of an axis that the model declares in `axes:`:

```yaml
fill_profiles:
  mode:
    log: &positive {In0: '{"kind": "free", "lo": 0.25, "hi": 2.0}'}
    sqrt: *positive
```

The keys are an axis id, one of its value ids, and a tensor id. A recipe is the JSON text of a
bundle case's `inputs` entry. The loader checks every recipe, in a profile or in a pin. Text that
is not a JSON object is refused with `'<text>' is not a JSON object`. An object is checked with
the parser that reads a bundle's `inputs`, and an object that parser rejects (an unknown `kind`
or key, a malformed `values` list) is refused with the parser's own message, after the path of
the recipe. The loader does not check that `lo` is below `hi`. A value without a profile gets the
default fill. A profile does not add values and does not change which cases the generators make;
it only sets the input ranges of the cases that hold the value. A tensor that a case does not
hold is skipped. One tensor cannot be filled by profiles of two axes. The old `fills:` key is
refused by name.

A pin has one optional `fill:` key, in one of two forms:

```yaml
pins:
  - {id: wide-qk, tier: standard, reason: "...", fill: qk_wide3}
  - id: own-ranges
    tier: standard
    reason: "..."
    fill:
      Q: '{"kind": "free", "lo": -3, "hi": 3}'
      dO: '{"kind": "free", "lo": -0.5, "hi": 0.5}'
```

A name selects a profile of any axis, and is the same as setting that axis under `values:`; the
pin must not also set that axis, and the name must belong to one axis only. A map gives recipes
by tensor id; it cannot be mixed with a name. Each tensor of a map must be in the pin's case and
must not already be filled by a profile of the pin's values. Rules read axis values, so they do
not see a map.

A pin that names a profile has the key of the generated case with the same values. A pin with a
map is a different test (other input data): its key also hashes one line
`#fill <tensor id>=<recipe>` per tensor, in tensor id order, with each recipe printed compactly
with sorted object keys. Spaces and key order in the recipe do not change the key, but a
different range does. Write a number the same way every time (`3`, not `3.0`): the key follows
the printed text. `--list` rows, record values and the `MR` line keep their format; find a pin's
map through its `pin=<id>` column and `pins.yaml`.

## Running

```
hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier quick \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --report-dir <dir>
```

- `--cases generated|pins|model-reference-gaps` is required (except with `--fuzz`, which does not
  take it) and selects the one kind of case that the run holds. There is no default and no value
  that runs two kinds, so `--start`, `--count`, `--list` and the shards always count positions
  inside that one kind.
  `generated` runs the cases of the generator. `pins` runs the pins of `pins.yaml`: the pins of
  the tier and of the tiers below it, or with `--increment` only the pins of the tier itself;
  position 0 is the first of them. With `--cases pins` the options `--generator`, `--shapes`,
  `--seed`, `--max-changes`, `--narrow` and `--positions` are refused. On tier runs, these
  options apply only to generated cases. The benchmark (`--generator` without `--tier`) needs
  `--cases generated`.
  `model-reference-gaps` holds cases of the gaps that the model declares on purpose: the rule
  records of `exclusions:` whose category is `reference_unsupported`, which the model never
  generates because the GPU reference cannot check them. It has no tier, so `--tier` (given in
  any form, also with an empty value) and `--increment` are refused as well as `--generator`,
  `--shapes`, `--max-changes`, `--narrow` and `--positions`, and so is `--probe`. Each of these
  refusals stops the run before any case runs and prints a line that names the refused option
  and `--cases`.
  `--seed` prints the line that says `--seed` needs `--fuzz`, which does not name `--cases`.
  The cases of one record are built as follows. A record that names one axis gives one case per
  value it marks. A record that names several axes gives first the base case (every axis at its
  first marked value), then one case for each other marked value of each axis (the other axes at
  their first marked value), and then extra combinations of marked values until the record holds
  `GAP_COMBINATION_CAP` cases, 100 (the base case and the one-at-a-time cases count; the cap is
  per record). The base case and the one-at-a-time cases are never cut: a record that has more
  than 100 of them gets all of them and no extra combination, and its summary line says so. The
  values of an axis come in the order that the entry lists them. The extra combinations come in
  a fixed order: first those that put two values together that no earlier case of the record puts
  together, then all others; each group in odometer order (the first axis changes slowest). An
  extra combination for which no case is found is skipped and takes no place under the cap.
  Each case is built from the plain base of the model with the record itself lifted: the case
  breaks that record and no other rule, legality rule or gap record, so `--list` normally ends
  each row with the one id of its record (`gaps=` lists the ids of every gap record that the case
  breaks, joined by commas). The other settings come from a deterministic search that changes
  the settings of the first rule that the case breaks, tries the choices in a fixed order, never
  visits a case twice and goes back when a choice leads nowhere; it ends at the first case that
  breaks no rule, or when every case that it can reach was visited. The search tries only the
  builder's ordered changes and their repairs, so in a model with a deep chain of dependent axes
  it can miss a legal case; such a case is reported as not found (a base or one-at-a-time case
  then stops the run by name, an extra combination is counted as skipped). An exact solver
  checked the shipped models: every base and one-at-a-time case of every gap record is found.
  When some combinations of a record are left out, or the base and one-at-a-time cases are over
  the cap,
  one line `record <id>: <n> of <m> combinations covered` (with `; <k> skipped (break a legality
  rule)` when some were skipped, and `; the base and one-at-a-time cases alone are over the cap
  of 100` when they are over the cap) is printed after the cases: on stderr for `--list`, so
  `--list-file` stays clean, and on stdout, before the `MR-SUMMARY` lines, for a run. A base or
  one-at-a-time case for which the search finds no case stops the run with one message that names
  every such case and its record. An operation with no gap record lists nothing.
  Without `--list` the run is always a plan-stage probe (`--probe` is refused for this kind): for
  each case the engine is asked whether it would accept it, and nothing runs. `MR-RUN` shows
  `probe=plan`, an empty `tier=` and `base=plain` (the engine's named base does not apply), and
  each record carries `probe: plan` and `gaps`. A case
  that the engine declines outside its envelope is `PASS` (`declined`); a case that it declines
  inside its envelope is `FAIL`; a case that it accepts is `FAIL` with the cause `gap_accepted`.
  With `--engine GPU_REF` an accepted case means that the gap has narrowed: the GPU reference
  can now check what the model leaves out. A `[[defect_skips]]` match gives `SKIPPED`. The exit
  code is 1 when any case fails. A field-form entry has no record, so no case.
- `--tier quick|standard|comprehensive|full` runs the cases of that tier. Each tier holds the
  cases of the tiers below it. `--increment` runs only the cases that the tier below does not hold.
- `--generator settings_stepwise_near_base|shapes_at_base|random` selects the case
  generator. The default is `settings_stepwise_near_base`. `shapes_at_base` is the shapes
  generator. It needs `shape_axes` and `cost`. It prints `shape values:` and `shape pairs:` lines
  on stderr, and a `shape value never fits:` line for a value that no full-tier case can hold.
  The line comes again when a smaller cost is found. The last line of a value holds the cost in
  the file. With `--report-dir` it also writes those values to `shapes-never-fit.txt`. A run with
  `--start` and `--count` stops the generator at its last position, so it reports only the values
  found up to there.
- A tier holds at most its count of cases, and that count includes the cases of the tiers below
  it. `shapes_at_base` and `random` end a tier sooner when no other case fits the tier's cost
  limit. The next tier then starts at the next position and continues to its own count. The
  runner prints a `shortfall:` line for the tier. The end comes from the generator at run time,
  so every run of the same model and base ends the tier at the same position. `--increment`
  starts at that position. In an `--increment` run, position 0 is that first case.
- `shapes_at_base` has a seeded walk after its list. No tier holds walk cases. Walk positions
  start at the full tier's count. Run them with `--cases generated --tier full --start S --count
  N`. The seed
  selects the walk and breaks ties in the pair step. The walk is robustness fuzzing over the
  model's values, not production coverage.
- With a `cost`, the settings generator leaves a case out of a position whose tier limit it
  exceeds, and its pair stays open. It tries the smallest case for the pair first: the base with
  the pair's two changes and no optional extra change. It takes a pair that it left out again
  whenever the position moves into the next tier. `random` draws a case over the limit again
  from the same seeded stream, and ends the tier early when no draw fits. `shapes_at_base`
  repairs a too-large case and grows it in a larger tier. The list does not depend on the tier
  you run: the same positions hold the same cases in every run.
- With `--generator settings_stepwise_near_base` (the default) or `shapes_at_base`, `--seed N`
  replaces the model's seed. In `settings_stepwise_near_base` the seed breaks ties in the pair
  step, so another seed gives another list that covers the same pairs. The runner prints the
  seed and its source on a `settings seed:` or `shapes seed:` line.
- `--shapes all|real|synthetic` selects the real-model cases of a `--cases generated --tier` run.
  The default is `all`: every case, as without the option. `real` keeps only the real-model cases:
  with `shapes_at_base`, the shape group step alone (no value step, no pair step, no walk).
  `synthetic` skips the shape group step of `shapes_at_base`. The other generators have no
  real-model cases: `real` gives them no generated case (the run reports a `shortfall:`);
  `synthetic` and `all` behave as without the option. The shape group step does not use the
  seed, so the `real` list is the same for every `--seed`. The tiers keep their cost limits and
  positions: `real` and `synthetic` lists end tiers early like any other shapes list. The steps
  of `shapes_at_base` skip the keys that an earlier step gave, so a `real` or `synthetic` list is
  not the `all` list cut down: a case that the group step skips in `all` (the value step gave it
  first) is in the `real` list, and the pair step may pick other cases when the group step does
  not run. `--shapes` needs `--cases generated` and `--tier`, and does not take `--fuzz`. It does
  not act on pins: a pin runs whatever `real_model` says.
- `--list` prints the cases and runs nothing. `--list-file <path>` writes them to a file.
- `--start S --count N` runs N positions from position S.
- `--positions <list>` runs only the listed positions of a `--cases generated --tier` run, in one
  process. The list is comma-separated positions and ranges `a-b` (both ends included), for
  example `3,7-9,42`; the largest position is 2^64-2 (18446744073709551614). The entries must
  ascend, and each position may appear once: a list that repeats or reorders a position is
  refused, not sorted. A listed position is run as `--start P --count 1` runs it: the same case,
  record (`i` is the position), data seed and exit-status rule, and `--list` prints the same row.
  The runs differ in what they print on stderr: the `shortfall:` and `shape walk:` lines name the
  end of the whole list, one line per early-ended tier, and a listed walk index with no case
  prints one line of its own. A position past the end of the generator's list selects no case,
  as with `--start`. A position of a tier above `--tier` that lies below the count of `--tier`
  (the tier ended early and the next tier started before the count) is not run, as `--start P
  --count 1` does not run it; a `--start S --count N` slice whose end passes the nominal count
  of `--tier` still runs them, and a slice keeps every other behaviour it had (the walk of a
  slice also stops at an index with no case, and its end wraps modulo 2^64).
  With `--increment`, a listed position P whose absolute end (the start of the tier + P + 1)
  would pass 2^64-1 selects no case and does not extend the run, and the run stops at the last
  listed position below that limit. For every position that the tier can reach, a listed
  position gives exactly what `--start P --count 1` gives. For such extreme positions (near
  2^64) the work done, the `shortfall:` diagnostic and the result for some models can differ
  from the run of that one position: an unreachable tail inside the nominal tier still extends
  the traversal up to the nominal end of the tier; a list of only unreachable positions prints no
  `shortfall:` line where the run of one such position prints one; and for a model whose tiers
  have equal counts, the run of one such position can keep walking where the list returns.
  Positions are counted as for `--start`: with `--increment`, position 0 is the first case of
  the increment, and with `GTEST_TOTAL_SHARDS` the run keeps the listed positions P with
  P mod total = index.
  Cost: the finite list of the generator is sequential, so the run walks it once from position 0
  to the last listed position and builds every case on the way, listed or not, as `--start 0
  --count <last + 1>` does; `--increment` first finds the start of the tier with one more walk of
  the list. The hole between the end of the list and the start of the walk holds no case. The
  `shapes_at_base` walk is indexed (walk case k comes from the seed and k alone), so the run
  builds only the walk cases at listed positions (with a shard, only those of the shard); a
  listed walk position with no case prints `shape walk: no case at walk index <k>` and the run
  goes on with the next listed position.
  The list is one command-line argument, so the system's argument length limits it.
  `--positions` is refused with exit status 2 and one stderr line that names it: with `--start`
  or `--count` (also with an empty value), with `--fuzz`, with `--cases pins` or `--cases
  model-reference-gaps`, without `--tier`, with an empty list, with a malformed or out-of-order
  list, or with a list text that starts with `-` and is not an option of the runner (the line
  names the first entry). A `--positions` with no operand, or one followed by an option such as
  `--tier`, prints argparse's own `Too few arguments for '--positions'.` and the usage text. When
  `--positions` is named, `--start` and `--count` are converted only where they are used, so the
  refusal above comes before a bad number; otherwise they report a bad number as before.
- `--engine GPU_REF` runs the GPU reference as the engine under test.
- `--oracle gpu|cpu` selects the reference that gives the expected values. The default is gpu.
  With cpu, a case with more tensor elements than `--cpu-oracle-max-elements` is not checked.
- `--data-seed N` changes the input data. The default is 0.
- A floating-point input with 16384 or more elements is filled on the GPU with rocRAND, as in the
  bundle runner. Other inputs are filled on the host. `HIPDNN_TEST_HOST_INPUT_FILL=1` fills every
  input on the host.
- Before it builds the inputs, the runner adds up the bytes of the case and compares them with
  the free device memory (`hipMemGetInfo`) and the free host memory. The host side counts every
  input, the engine outputs and the oracle outputs. The device side counts the inputs, the engine
  outputs, the oracle outputs when `--oracle gpu` is used, and the float scratch of the largest
  device fill at its point in the fill order. A seeded dropout case adds the temporary keep mask
  (4 bytes times B times H_q times S_q times S_kv): on the device when the GPU reference runs or the
  fill runs on the device, and on the host when the oracle is the CPU one or the fill runs on the
  host. Free host memory is the smaller of `MemAvailable`
  and the room left under the `memory.max` of the process's control group or any parent group
  (a `memory.max` of `max` is no limit). When the GPU reference runs, an output with more than
  4294967040 elements is also refused, because the reference runs one thread per output element
  and a launch takes no more. A case that does not fit gets the verdict `NOT_CHECKED_SIZE` with
  the cause `over_capacity` and the numbers in its detail. Engine workspace is not counted. An
  input of an admitted case that has more elements than one launch takes is still filled on the
  GPU, in several launches.
- A graph with seeded dropout and an `rng_dump` output is checked in one more way. The
  oracle draws its own keep mask from the seed, the offset and the probability and writes it to its
  own `rng_dump`. The runner checks that the engine's dump holds only 0 and 1 and keeps about the
  expected share, then compares it with the oracle's dump bit for bit. Only the live positions are
  compared, the entries inside each sequence's real lengths (from the `seq_len` tensors or the
  cumulative sequence-length tensors; without them every position is live). The first differing
  element is reported as a mismatch with its batch, head, row
  and key. The dump is not part of the tolerance comparison, and every other output is compared as
  before. A graph without a dump is judged as before. With `--engine GPU_REF` the engine writes
  the mask its own code draws, so against `--oracle cpu` the check compares the GPU draw with the
  CPU draw, and against `--oracle gpu` it compares the GPU reference with itself.
- `--no-validate` does not call `validate()` after `from_binary()`.
- `GTEST_TOTAL_SHARDS` and `GTEST_SHARD_INDEX` split a run. Shard k runs the positions i with
  i mod N = k.

The runner prints one `MR` line per case and a summary at the end. With `--report-dir` it also
writes `records.jsonl` (a started line before each case, then a finished line). With
`--ledger-delta` (default off), except in a `--probe` run, it also writes `ledger-delta.json`
and `pin-engine-proposals.json`. A sharded run writes `records.<k>of<N>.jsonl`,
`ledger-delta.<k>of<N>.json` and `pin-engine-proposals.<k>of<N>.json` instead, so shards can share
one `--report-dir`; an unsharded run keeps the plain names. `shapes-never-fit.txt` keeps its
fixed name, so give each shard its own `--report-dir` when you use `shapes_at_base`.
`scripts/model_runner/compare_records.py` reads a report directory of a sharded run as one run.
The exit code is not zero when a case fails. A generator that gives fewer cases than the run
asks for is reported on stderr and does not change the exit code.

## Dumping tensors

When the environment variable `HIPDNN_TEST_DUMP_DIR` names a directory, the runner writes the
tensors of each case that gets an engine run to `<dir>/<case key>/`. When the variable is unset
or empty, the runner writes no file for this purpose. There is no command-line option for it.

```
<dir>/<case key>/
    case.json                        the case and a table of its tensors
    in/<id>.bin                      every input tensor of the graph
    ref/<id>.bin                     the oracle's output tensors
    eng/<engine>/<id>.bin            the engine's output tensors
    eng/<engine>/result.json         the verdict and the tolerance of this engine
```

- `<case key>` is the 16-hex key of the case. `<id>` is the tensor id of the model
  (`Q`, `K`, `V`, `dO`, `O`, `Stats`, `Bias`, `SeqLenQ`, `SeqLenKv`, `DropoutMask`, `DropoutScale`,
  `DropoutScaleInv`, `DropoutSeed`, `DropoutOffset`, `Scale`, `Sink`, `dQ`, `dK`, `dV`, `dBias`, `dSink` for `sdpa_bwd`), not the name in the graph.
  `<engine>` is the engine name with every `:` replaced by `_`.
- A `.bin` file has no header. It holds the tensor in logical dense row-major order (the last
  dimension varies fastest), little-endian, in the tensor's own data type, whatever the strides of
  the tensor in memory. The data types are `fp32`, `fp16`, `bf16`, `int32` and `int64`; a tensor of
  another data type stops the run (see below). A scalar input that has a value in the graph is
  written as that value, in its own data type, because the engine uses the graph value; this holds
  for `fp32` and `int32` scalars, and a scalar of another type stops the run. Any other input is
  written from its buffer after the fill.
- The output tensors are written before they are compared, so a failing case is dumped too and a
  `--data-mode nan-inf` run keeps the non-finite values that the comparison later treats as equal.
  A ragged tensor is not written, and `case.json` then has `"fit_formula": false`. So has a case
  that has the tensors `SeqLenQ` and `SeqLenKv` (per-batch lengths): rows past a length have no
  defined value.
- A `.bin` file is written as `<file>.tmp`, closed and renamed. A run that stops during a write
  leaves no partial file under the final name; a stale `<file>.tmp` is overwritten by the next
  write. A file that exists is never replaced, so `in/*.bin` and `ref/*.bin` keep the bytes of the
  first run that wrote them when another engine runs the same case against the same `<dir>`; the
  runner does not compare the later oracle output with them.
- An engine run is published by `case.json`: the engine is listed in `engines` when the run
  captured all its outputs, whatever the comparison found; the error of a comparison that failed
  after the capture is in `harness_error` of `result.json`. The runner writes `result.json`
  first and `case.json` last. A run that did not capture its outputs (for example an engine error
  after the inputs were filled) is listed in `engines_incomplete`: its `result.json` exists and its
  output tensors do not. An engine counts as published only when `case.json` lists it and
  `eng/<engine>/result.json` and every output file of the engine that the table names are regular
  files. Before the run of an engine, the runner checks this: an engine that is not published
  loses its `eng/<engine>/` directory and its entries in `engines` and `engines_incomplete`, so
  that a run which stops early advertises nothing, and the run writes its files and its result
  again. Other engines, `in/` and `ref/` are not touched. A published engine keeps its files and
  its result, so that the result and the tensors come from one run.
- `case.json` is merged with the file that an earlier engine run left: tensors are added by role
  and id. A case that a second list also contains keeps its first `list` and gets the other list in
  `list_also`; this also happens when the engine is already published, and then nothing else
  changes. `list.list_seed` is the seed the list was made with (the `--seed` of a tier run, the
  seed of the model when the run gives none, the `--seed` of a fuzz run, `null` for pins and gaps).
  The runner does not know `list.stream`, `runner.sha256_16`, `runner.git`, `job` and `chunk`: it
  writes `null`, and the script that drives the runner has to fill them in.
- A case that the engine declines, or that stops before the inputs are filled, writes nothing,
  except that an engine which `case.json` lists and which is no longer intact is taken out of
  both listings first. A case that a skip rule skips does the same and writes nothing else.
- When any step of the dump fails, the run stops: a file, a directory or a manifest that cannot be
  written or read, a path whose lookup fails (a symbolic link loop, no access), a path that is a
  directory where a file belongs, a tensor that cannot be copied to the host, a tensor of a data
  type that the dump does not hold, a failed allocation of the dump. No record of the case is
  written after its `started` line, the runner prints one line `hipdnn_model_runner_tests: tensor
  dump failed: <reason>` on stderr (line breaks of the reason become spaces) and exits with
  status 3. This is not a verdict of the case, and the case is not marked as a harness error. A run
  that exits with 3 has not finished its list. Status 3 is also what a hold wrapper may report as
  "no GPU"; the runner's line on stderr tells the two apart.
- One `<dir>` must have one writer at a time. It is meant for one GPU and one `--data-seed`: the
  case key does not hold them, so a second run with other values would find the first run's files
  and keep them.

## Fuzzing

```
hipdnn_model_runner_tests --op sdpa_fwd --fuzz --seed 7 --count 2000 \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --report-dir <dir>
```

- Fuzz case i is computed from the model, the seed and i: the same three give the same case.
  The runner computes case i directly, so `--start` costs nothing.
- `--start S --count N` runs N positions from position S. Without `--count` the run does not
  end; stop it when you want.
- To reproduce a case, run its seed with `--start i --count 1`. Give the same data mode,
  `--nan-inf-one-element` setting, data seed, oracle, engine and engine TOML. The `MR` line
  gives i. The `MR-FUZZ` line gives the op, seed, model fingerprint, data mode, data seed,
  oracle and `nan_inf_one_element` (0 or 1).
- `--data-mode nan-inf` writes NaN, +infinity or -infinity to 1 to 3 elements of each
  floating-point input that has 2 or more elements. Without `--nan-inf-one-element`,
  one-element inputs, for example a scale tensor, keep their normal values. With it, each
  one-element floating-point input gets one NaN, +infinity or -infinity, and the other inputs
  get the same values as without it. An output element where the engine and the oracle hold
  the same non-finite value counts as equal. The comparison grades all other elements as
  usual. A mismatch detail starts with the number of output elements whose non-finite values
  differ.
- In nan-inf mode, each floating-point output starts as a quiet NaN with a fixed payload. An
  element that keeps this marker was not written. The marker matches only the marker, so an
  element that one side does not write and the other side writes as NaN is a disagreement.
- For SDPA backward, the runner derives O and Stats from Q, K and V first. Then it writes the
  non-finite values. A NaN in Q does not go into O, and O can get its own NaN.
- `--split k/n` runs only the positions i with i mod n = k. The parts of one run cover all
  positions once.
- `--state <file>` names the progress file. The default is
  `mr-fuzz-<op>-<engine>-<data mode>-s<seed>-<k>of<n>.state` in the current directory, with
  each character outside `A-Z`, `a-z`, `0-9`, `_`, `.` and `-` changed to `_`. The runner writes
  it again after each case. It holds the run identity and the highest finished position.
- `--resume` continues the run of the state file at the position after the highest finished
  one, to the same end. Give the same op, seed, data mode, `--nan-inf-one-element` setting,
  data seed, oracle, split and engine. The runner refuses to resume when one of these, or the
  model fingerprint, changed. `--resume` takes no `--start` or `--count`.
- With `--report-dir`, `records.jsonl` starts with a header line (`fuzz_header`) that holds the
  run identity, then a started and a finished line per case. `--resume` adds a header and its
  cases to the same file. With `--split`, the file is `records.<k>of<N>.jsonl` for part k of N,
  and `--resume` trims only its own part's file.
- `--list` with `--count` prints the fuzz cases and runs nothing.

Fuzz runs use the verdict table and the defect skips of a tier run. They read the ledger, but
they write no ledger delta.

## Verdicts

| Case | Engine accepts | Engine declines |
|---|---|---|
| The graph does not build | FAIL | FAIL |
| The oracle supports it | PASS or FAIL from the comparison | PASS. FAIL when the ledger lists the key, a pin names the engine, or the case is inside the engine's envelope |
| The oracle does not support it | FAIL, or SKIPPED by a `cause = "reference"` skip | As in the row above |
| Too large for `--oracle cpu`, or for the machine (`over_capacity`) | NOT_CHECKED_SIZE | As in the row above |
| A probed case of a declared model-reference gap (`--cases model-reference-gaps`) | FAIL (`gap_accepted`) | As in the row above |
| A `[[defect_skips]]` entry matches | SKIPPED | SKIPPED |

An envelope, `models/<op>/envelopes/<engine>.yaml`, holds the cases that an engine claims to
accept on each GPU that it lists. An optional `platforms:` list scopes the claim to specific
platforms. An absent or empty list means every platform, the same as an absent `gpus:` entry on a
rule. Its optional `use` key says what the runner does with it:
`narrow_and_claim`, the default, drives `--narrow` generation and the verdict table above;
`narrow_only` drives `--narrow` generation only, and for the verdict the engine has no envelope,
so a decline passes unless the ledger lists the key or a pin names the engine. A rule with
`limit: {expression, max}` puts a case outside when the expression of model variables is above max.
The runner checks the skips first. A skipped case does not run.
Each record names the cell in its `cause` field, for example `accepted`, `declined` or
`mismatch`. The summary counts the verdicts (`MR-SUMMARY`) and the causes (`MR-CAUSE`).

A pin's `engines:` entry can restrict its engine requirement to specific GPUs and platforms. On a
GPU or platform it does not list, a decline is graded as if the pin did not name the engine.

## Engine TOML

The runner reads the engine TOML that `--test-config` names. Tolerances come from
`[[tolerance_overrides]]` and `[[validator_overrides]]`, and the dynamic tolerance takes its
constants from the convolution and SDPA-backward tolerance tables (see
[Tolerances](tolerances.md)). The override `filters` match the case name,
for example `SdpaFwd.bf16_*`. Two sections are for the runner only:

```toml
[model_runner.sdpa_fwd]
base = "bshd"                # a base of the model; without it the run uses the plain base

[[defect_skips]]
ticket = "ALMIOPEN-1234"
op = "sdpa_fwd"              # optional; without it the entry applies to every operation
cause = "engine"             # or "reference"
reason = "wrong output for head size 192"
archs = ["gfx942"]           # optional
platforms = ["linux"]        # optional
when = { head_dim_qk = "d192", dtype_q = ["bf16", "fp16"], bias = "!= absent" }
```

A `when` value is a value id of the model, `"= <id>"`, `"!= <id>"`, or a list of ids. Every
term must match. The first matching entry wins. The runner does not read `[[test_skips]]`;
those entries apply to the bundle tests only.

A `[[tolerance_overrides]]` entry can name cases by their settings in the same way. It takes
`when`, `archs`, `platforms` and `op` like a defect skip, and `filters` is then optional. It
accepts exactly these keys: `filters`, `atol`, `rtol`, `ticket`, `reason`, `op`, `archs`,
`platforms`, `when` and `tensors`. Any other key is a load error that names the key and the
entry:

```toml
[[tolerance_overrides]]
reason = "bf16 output sums differ from the reference"   # required with 'when'
ticket = "ALMIOPEN-1234"     # optional
when = { dtype_io = "bf16", scale_source = "unset" }
atol = 2.5e-2
rtol = 1.6e-2
```

An entry matches a case when its `op`, `archs`, `platforms`, `when` and `filters` all hold; a
missing key holds for every case. The last matching entry in the file wins, whether it has
`when` or only `filters`, and it replaces the default or dynamic tolerance as a whole. A
`when` key that is not a setting of the operation gives a warning and the entry matches no
case. The bundle tests and the C++ graph tests have no case settings: they ignore an entry
that has `op`, `when`, `archs`, `platforms` or `tensors`, even with an empty value. A selector
that is present must be an array (`when`: a table); anything else is a load error.

`tensors` limits an entry to some output tensors of a case. It is a list of globs, none of
them empty, that match the label of an output tensor: its name, or `uid=N` when it has none.
An entry without `tensors`, or with an empty list, applies to every output tensor. The runner
evaluates each output tensor on its own: the last entry whose `op`, `archs`, `platforms`,
`when`, `filters` and `tensors` all hold for that tensor wins, and a tensor that no entry
holds for keeps its default or dynamic tolerance. For example, with these two entries
`sdpa_bwd::dQ` gets atol 2e-4, and so does an fp32 `sdpa_bwd::dBias`, while a 16-bit
`sdpa_bwd::dBias` gets 1e-2. With the order reversed every output tensor gets 2e-4, because the
entry without `tensors` is then the last:

```toml
[[tolerance_overrides]]
reason = "fp32 reductions differ from the reference"
when = { dtype_io = "fp32" }
atol = 2e-4
rtol = 1e-5

[[tolerance_overrides]]
reason = "a 16-bit dBias output has fewer significant digits than dQ, dK and dV"
when = { dtype_io = "fp32", bias_dtype = ["fp16", "bf16"] }
tensors = ["sdpa_bwd::dBias"]
atol = 1e-2
rtol = 1e-2
```

## Ledger

After a run, merge the delta into the ledger by hand:

```
python3 scripts/model_runner/ledger.py apply <report dir>/ledger-delta.json
```

For a sharded run, pass every `<report dir>/ledger-delta.<k>of<N>.json`; `apply` takes several
files.

The delta lists the new keys that the engine accepted and got right, and the ledger keys that
the engine now declines. Commit the changed `ledger.support.json` when you agree with it.

`--ledger-delta` also writes `<report dir>/pin-engine-proposals.json`
(`pin-engine-proposals.<k>of<N>.json` for a sharded run): the pins whose case passed
with the engine not already listed for it on the run's GPU, as `{"op","engine","gpu","pins":[...]}`.
Add the named engine and GPU to each listed pin's `engines:` entry in `models/<op>/pins.yaml` by
hand when you agree with the proposal. A pin the engine declined is never proposed, even when the
verdict passed.

## Schema coverage

Run the schema coverage tool after you edit an operation's `.fbs` file, its `model.yaml` or
its `model.graph-template.json`:

```
python3 scripts/model_runner/schema_coverage.py --op pointwise [--rev <git rev>] [--details]
```

The tool needs PyYAML. It reads `graph.fbs` (`Graph` and `Node`), `tensor_attributes.fbs`,
`data_types.fbs` and the `.fbs` file of the template's node type. With `--rev` it reads these
files from that git revision; the model pack always comes from the working tree. It skips
fields with the `cache_ignore` or `cache_uid_key` attribute.

Each other field gets one status:

| Status | Meaning |
|---|---|
| bound | A template placeholder sets the field, or the template sets a value other than the default |
| excluded | `exclusions` in `model.yaml` lists the field with a category and a reason |
| default | The template writes the schema default value |
| gap | The template does not write the field |

Each value of an enum that a checked field uses is bound (a binding, a tensor data type or a
template value can give it), excluded, or a gap. A value that a one-term `forbid` rule in `rules:`
removes does not count as bound, so it is a gap until an entry lists it; a hybrid entry (below)
removes the value and lists it in one place. `${case.<name>}` placeholders that operation hooks
fill count as bound. For an enum field, the tool takes the upper-case string literals in the hook
sources as the values they give. A bound field or value that `exclusions` also lists gets a `NOTE`
line. Remove the entry, or add the `forbid` of a hybrid entry, when it is no longer true.

`rules:` says what a graph can be: the combinations that the frontend or the builder refuses.
`exclusions:` says what the model declines to test, and why. An entry has a category, so the model
says which settings do not belong to the operation and which features the GPU reference cannot
check:

| Category | Meaning | Extra key |
|---|---|---|
| `not_applicable` | The setting is not part of this operation | |
| `reference_unsupported` | A real feature that the GPU reference cannot check | |
| `blocked_by_framework` | A real feature that the GPU reference can check but the runner cannot generate yet: a coverage gap | `needs`: what the runner is missing |

The policy is that the generated cases follow the gaps of the GPU reference. A model entry has no
`reference` key, and the loader and the tool refuse one: `reference_unsupported` means the GPU
reference cannot check it, so there is nothing to choose. `--oracle` does not select which model
entries apply. A few entries still declare limits of the CPU reference only (the pointwise unary
type rule, and part of the binary type rule), and a defect skip cannot be limited to one oracle.

An entry has one of three forms:

| Form | Keys | Meaning |
|---|---|---|
| field-form | `field`, `category`, `reason`, `needs` for `blocked_by_framework` | The schema field or enum value is not in the model |
| rule-form | `id`, `forbid`, `category` (`reference_unsupported`), `reason` | A combination of values that the model keeps out; `forbid` is written like a rule |
| hybrid | `field`, `id`, `forbid`, `category`, `reason`, `needs` for `blocked_by_framework` | A field-form entry whose value is in the model and removed by one-term `forbid` records |

A rule-form or hybrid entry takes `forbid` only: `requires`, `only` and `gpus` are refused, and so
is `not_applicable`, because a combination that no graph can hold is a rule. The `forbid` of a
hybrid entry holds one-term maps only; a list of maps is allowed, so a value that lives on two
axes gets two maps. The records of rule-form and hybrid entries join the rules after the last
record of `rules:`, in the order of `exclusions:`, so the generators treat them as rules. A
`rules:` entry refuses `category`, `reference` and `needs`.

To list the declared combinations, fields and values that the model leaves out for the GPU
reference, which does not prove that the reference refuses each one:

```
grep -n 'category: reference_unsupported' models/<op>/model.yaml
```

The model loader and the tool refuse an entry without a category, with another category, or
without the extra key that its category needs. The tool prints an `EXCLUSIONS` line with the
number of entries of each category and the form counts (`forms: field=<n> rule=<n> hybrid=<n>`),
and each `EXCLUDED` line names the category. It checks only `field` against the schema; a
rule-form entry names no schema field.

The tool reports these errors: a template key that is not a schema field, a placeholder that
names no binding or tensor, a model binding that no template field uses, and an entry that names
nothing in the schema, has no reason, has a missing or wrong category, `needs` or `id`, has a
`reference` key, or has keys that its form refuses. The exit code is 0 when there is no gap and
no error, 1 when there is one, and 2 for a usage or read error.

To close a gap, bind the field or value in the model, or add an entry:

```yaml
exclusions:
  - {field: PointwiseMode.UNSET, category: not_applicable, reason: "not an operation"}
  - {field: PointwiseMode.DIV, category: reference_unsupported, reason: "the GPU reference does not implement it"}
  - {field: SdpaAttributes.block_mask_tensor_uid, category: blocked_by_framework, needs: "a UINT8 block-mask tensor and a bit-pattern fill", reason: "block masks are not in the model yet"}
  - id: MR-DROPOUT-NOT-PAGED
    forbid:
      - {dropout: philox4x32_10_with_dump, paged_kv: present}
      - {dropout: philox4x32_10_no_dump, dropout_probability: between, paged_kv: present}
    category: reference_unsupported
    reason: "with a dump, the references check the dropout dump width against the page size and a short page fails; they draw a seeded mask of probability between 0 and 1 only for K and V that are not paged"
  - field: DataType.FP8_E4M3
    id: MR-NO-FP8
    forbid: {dtype: fp8_e4m3}
    category: reference_unsupported
    reason: "the GPU reference has no FP8 plan"
```

Then write the new fingerprint to `fingerprint.txt`. It covers the model, its pins, its graph template and its shape groups.

## CTest

`cmake/ModelRunnerTests.cmake` defines `hipdnn_add_model_runner_test()`. Each call adds two
targets: a generated target (`--cases generated`, named
`hipdnn_model_runner_<op>[_<engine>]_<tier>`)
and a pins target (`--cases pins`, named `hipdnn_model_runner_<op>[_<engine>]_pins_<tier>`). Each
runs its whole tier and carries only its own tier's label, so `ctest -L comprehensive` runs only
the comprehensive targets. The other labels are `model_runner`, the operation, the engine and the
kind (`generated`, `pins` or `gaps`), so `ctest -L pins` runs every pins target. A pins target of
an operation with no `pins.yaml` runs no case and passes. The call with `TIER standard` also adds
a gaps target (`--cases model-reference-gaps`, no `--tier`, named
`hipdnn_model_runner_<op>[_<engine>]_gaps_standard`): one per operation and engine, also for an
operation with no gap record, where it runs no case and passes. With the GPU reference as the
engine it fails when the GPU reference accepts a gap case. The gaps targets and the schema checks
carry the labels `standard`, `comprehensive` and `full`. A schema check
(`hipdnn_model_runner_<op>_schema_check`, one per operation, no GPU, build tree only) runs
`scripts/model_runner/schema_coverage.py --op <op>`. Run one runner process per GPU at a time:
two runner processes on one GPU gave wrong results for one engine.

## SDPA forward

The model is `models/sdpa-fwd/`. It has 50 settings, for example the data types, head sizes,
dimension orders, masks, bias, dropout, paged K and V, and ragged batches. `ops/sdpa/Hooks.cpp`
gives the values of the index tensors (sequence lengths, ragged offsets, page tables) and the
floating-point attributes.

The model has one named base: `bshd` (the packed BSHD layout of every operand).
`hipkernel_Gfx942AttentionDense.toml` names `bshd`, because that engine declines other layouts.

`dropout` is `absent` (the base), `philox4x32_10_with_dump`, `caller_mask` or
`philox4x32_10_no_dump`. Both Philox values name the seeded recipe and say whether a dump comes
with it. `philox4x32_10_with_dump` means a seed (`DropoutSeed`, uid 8), an offset
(`DropoutOffset`, uid 9) and a dump (`RngDump`, uid 10) of the engine's keep mask.
`philox4x32_10_no_dump` means a seed and an offset and no dump. Both values use the axis
`dropout_probability`: `zero` gives probability 0.0 and `between` gives 0.1; the seed is 1234
and the offset 0. So `philox4x32_10_no_dump` gives two kinds of case. With `between` the
references draw the keep mask from the seed and the offset, and the engine's output is judged
against theirs; `ASM_SDPA_ENGINE` and `hipkernel:Gfx942AttentionDense`
decline it, and their envelopes put it outside the claim. With `zero` the references apply no
dropout, so the case is a graph that carries a seed and an offset and is judged as a plain
attention; `ASM_SDPA_ENGINE` accepts it and `hipkernel:Gfx942AttentionDense` declines it. The
references draw the mask only for K and V that are not paged, so the rule `MR-DROPOUT-NOT-PAGED`
keeps `philox4x32_10_no_dump` with `between` away from paged K and V; `zero` may use them. A
packed (`ragged`) case may use the value.

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_sdpa_fwd_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_sdpa_fwd_ASM_SDPA_ENGINE_<tier>` | `ASM_SDPA_ENGINE` | all four |
| `hipdnn_model_runner_sdpa_fwd_hipkernel_Gfx942AttentionDense_<tier>` | `hipkernel:Gfx942AttentionDense` | all four |
| `hipdnn_model_runner_sdpa_fwd_<engine>_pins_<tier>` | the pins of each engine above | as above |
| `hipdnn_model_runner_sdpa_fwd_<engine>_gaps_standard` | the gaps against each engine above | standard |
| `hipdnn_model_runner_sdpa_fwd_schema_check` | none | standard and above |

The engine tests need `HIPDNN_ENABLE_SDPA=ON`. `ASM_SDPA_ENGINE` also needs the target
`asm_kernel_kpack`. `hipkernel:Gfx942AttentionDense` needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`,
`HIPKERNELPROVIDER_ENABLE_ROCKE=ON` and its DVC files.

After you edit `model.yaml`, `pins.yaml`, `model.graph-template.json` or the shape group file, write the new fingerprint to `fingerprint.txt`. The runner prints
the expected value when they do not match.

## Pointwise

The model is `models/pointwise/`. It has one `PointwiseAttributes` node. Its settings are the
mode, the mode parameters, the data types of the inputs, the output and the computation, the
rank, the layout, and the broadcast of one input. The mode decides the number of inputs. The
model generates only the modes and data types that the GPU reference supports, and it names the
others as gaps in `exclusions:`. A gap with an axis value is a hybrid entry: the values are
appended after the live values of their axes, marked `fringe`, and a one-term `forbid` keeps each
out of every list (the data types fp64 and the four FP8 types, and the modes `div`,
`add_square`, `cmp_eq`, `cmp_neq`, `cmp_ge`, `cmp_lt`, `cmp_le`, `gelu_bwd` and
`gelu_approx_tanh_bwd`). The other excluded modes (`GEN_INDEX`, the logical modes and the swish,
elu and softplus backward modes) are field-form entries that have no axis value, and some gaps
are rule-form entries that forbid a combination. List them with
`grep -n 'category: reference_unsupported' models/pointwise/model.yaml`; for a hybrid entry the
match is its category line. The rule-form and hybrid gaps are probed by `--cases
model-reference-gaps`; a field-form entry has no case.
The pointwise pack has no C++ code.

Two model features serve this pack:

- A tensor's `dims` can be one list per value of an axis, for example
  `{by: rank, values: {r3: [N, C, W], r4: [N, C, H, W]}}`.
- `fill_profiles` gives an input fill recipe per tensor and per value of an axis (see
  [Fill profiles](#fill-profiles)). For example, `log` and `sqrt` read inputs from 0.25 to 2. A
  case without a recipe gets the default fill.

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_pointwise_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_pointwise_hipkernel_StandalonePointwise_<tier>` | `hipkernel:StandalonePointwise` | all four |
| `hipdnn_model_runner_pointwise_MIOPEN_ENGINE_<tier>` | `MIOPEN_ENGINE` | all four |
| `hipdnn_model_runner_pointwise_<engine>_pins_<tier>` | the pins of each engine above | as above |
| `hipdnn_model_runner_pointwise_<engine>_gaps_standard` | the gaps against each engine above | standard |
| `hipdnn_model_runner_pointwise_schema_check` | none | standard and above |

`hipkernel:StandalonePointwise` needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`. `MIOPEN_ENGINE` needs
the `miopen-provider` component.

## Convolution forward

The model is `models/conv-fwd/`. It has one `ConvolutionFwdAttributes` node. Its settings are
the spatial rank (1 to 3), the data types of the inputs and the output, the layout, the filter
extents, the padding, the stride, the dilation, the groups and the size class. The output extents
come from shape expressions. A rule forbids the settings that give an output extent below 1. The
model generates only cross-correlation and the type tuples that the GPU reference supports. It
names the others as gaps in `exclusions:`. The data types fp64, int8 and the four FP8 types, and
int32 for the output only, are hybrid entries: each is appended after the live values of
`dtype_in` and `dtype_out` (`dtype_out` only for int32), marked `fringe`, behind a one-term
`forbid`. The convolution mode `CONVOLUTION` is a field-form entry, because the model has no
axis for it. List the gaps with
`grep -n 'category: reference_unsupported' models/conv-fwd/model.yaml`; for a hybrid entry the
match is its category line. The rule-form and hybrid gaps are probed by `--cases
model-reference-gaps`; a field-form entry has no case. The convolution forward pack has no C++
code.

A binding can be one list of integer expressions per value of an axis, for example
`{by: spatial_rank, values: {s1: [S], s2: [S, S]}}`. The runner writes it into the graph as a
JSON array.

An output of this pack gets the tolerance that the bundle harness computes for a convolution
forward output: the dynamic tolerance from the graph and the input fill recipes, with the
coefficients of `[conv_fwd_tolerance.<type>]` (and its arch table) in the engine TOML; see
[Tolerances](tolerances.md).

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_conv_fwd_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_conv_fwd_MIOPEN_ENGINE_<tier>` | `MIOPEN_ENGINE` | all four |
| `hipdnn_model_runner_conv_fwd_hipkernel_Gfx950ConvFwdAot_<tier>` | `hipkernel:Gfx950ConvFwdAot` | all four |
| `hipdnn_model_runner_conv_fwd_<engine>_pins_<tier>` | the pins of each engine above | as above |
| `hipdnn_model_runner_conv_fwd_<engine>_gaps_standard` | the gaps against each engine above | standard |
| `hipdnn_model_runner_conv_fwd_schema_check` | none | standard and above |

`hipkernel:Gfx950ConvFwdAot` needs `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`,
`HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, gfx950 in `GPU_TARGETS` and the DVC outputs of
`descriptors/rocKE/gfx950_conv_fwd_aot`.
`hipkernel_Gfx950ConvFwdAot.toml` names the base `nhwc_fp16`, because the engine accepts only 2D
channels-last fp16 and bf16 graphs.

## SDPA backward

The model is `models/sdpa-bwd/`. It has one `SdpaBackwardAttributes` node. Its settings are
the data type, the sizes, the head sharing, the head sizes, the dimension orders and strides of
the inputs and the gradients, the diagonal band, the bias and its gradient, ALiBi, the scale,
the deterministic-algorithm flag, padding with per-batch sequence lengths, packed batches, dropout (a caller mask, or seeded dropout), the
attention sink with its data type and optional gradient, the value range of V, and the value
range of the filled inputs (`fill_range`).
The model holds only graphs that both references support.

`deterministic_algorithm` sets `is_deterministic_algorithm` (`requested`). The runner
judges the flag as accepted or declined by each engine, with the output values matching the
answer key; it does not check that two runs give the same bytes. `ASM_SDPA_ENGINE` declines
`requested`; the FlyDSL engines accept it.

`fill_range` is a setting for the value range of the filled inputs. `unit` is the base value and
supplies no recipe, so the default fill applies. The other six values are named fill profiles
(see [Fill profiles](#fill-profiles)): `qk_wide3` (Q and K from -3 to 3), `qk_wide4` (Q and K
from -4 to 4), `do_small` (dO from -0.25 to 0.25), `qk_wide3_do_small` (Q and K from -3 to 3 and
dO from -0.25 to 0.25), `do_wide2` (dO from -2 to 2) and `bias_neg` (Bias from -4 to 0).
Selecting `bias_neg` does not turn the bias on: the rule `MR-FILL-BIAS-NEEDS-BIAS` forbids it
with `bias: absent`, so a pin that sets it also sets `bias: present`. The `shapes_at_base`
generator keeps `fill_range` at `unit`.

O and Stats are not filled. The input fill runs the SDPA forward of the filled Q, K and V
through a reference executor and writes its O and Stats. The pack uses the hooks of the SDPA
forward model (`ops/sdpa/Hooks.cpp`). A setting that the backward model does not have takes its
default in the hooks.

`dropout` is `absent` (the base), `caller_mask` or `philox4x32_10_no_dump`. The value
`philox4x32_10_no_dump` names the seeded recipe with no dump (the backward model has no dump
value). It sets a dropout probability of 0.1, a seed of 1234 and an offset of 0 (`DropoutSeed`
and `DropoutOffset`, INT64 `[1,1,1,1]`), and no dump. The input fill gives the forward the same probability, seed and offset, so O and Stats come from the forward
with the dropout applied. The references draw the same keep mask from the seed and the offset and
judge dQ, dK and dV against it. A packed (`ragged`) case may use the value: the references draw
the mask at the padded extents.

Limits of seeded dropout. (1) A backward engine writes no dump of its mask, so the runner checks
the mask only through the engine's gradients; a wrong mask in a few elements can hide inside the
allowed error. (2) `ASM_SDPA_ENGINE` declines the value. (3) A dump is compared only for an engine
that writes one, and no backward engine does (the exclusion `rng_dump_tensor_uid`). (4) Both
references draw the mask in one way, so their agreement shows that the two codes agree, not that
the way is right; known-answer tests and the FlyDSL engines are the independent evidence.

`batch_packing` is `padded` (the base) or `ragged`. A ragged case stores the sequences of Q, K, V,
O, dO, dQ, dK, dV and Stats back to back, and each of those nine tensors has its own INT32 table
of start offsets in elements (`OffsetQ` to `OffsetStats`). The `MR-RAGGED-*` rules give a ragged
case `sequence_lengths: variable`, the BSHD order of Q, K, V, O and dO, no strided view, gradients
that follow their inputs and no dropout mask. `max_total_seq_len` applies to ragged cases:
`unset` leaves `max_total_seq_len_q` and `max_total_seq_len_kv` out, `exact` sets each to the sum of
its sequence lengths and `larger` to that sum plus 3. The hooks write the offset tables and the two
totals.

A `[[tolerance_overrides]]` entry that matches an SDPA backward output sets its tolerance. Every
other half, bfloat16 or float SDPA backward output (dQ, dK, dV and dBias) gets the dynamic
tolerance, which follows the largest magnitude of the reference output; see
[Tolerances](tolerances.md#the-sdpa-backward-dynamic-tolerance). An output that the dynamic
tolerance does not cover gets the default SDPA tolerance (1e-2 for fp16 and bf16, 1e-5 for fp32).
The bundle harness grades its SDPA backward cases in the same order, with the per-class rows of
the test plan as the `[[tolerance_overrides]]` entries.

The attention sink has two settings. `attention_sinks` is `absent` (the base), `present` (a Sink
input, tensor `Sink`) or `present_with_gradient` (a Sink input and a dSink output, tensor `dSink`,
labelled `sdpa_bwd::dSink`). `sink_dtype` applies when a sink is present: `fp32`, `fp16` or `bf16`; it
is a setting of its own, outside the data-type setting. The rule `MR-SINK-DTYPE-IS-Q-OR-FLOAT` keeps
a 16-bit sink at the data type of Q. dSink has the data type of the sink. The dynamic tolerance does
not cover dSink, so dSink gets the default SDPA tolerance, unless a `[[tolerance_overrides]]` entry
without a `tensors` key matches the case.

CTests:

| Test | Engine | Tiers |
|---|---|---|
| `hipdnn_model_runner_sdpa_bwd_GPU_REF_<tier>` | the GPU reference, against the CPU reference | quick, standard |
| `hipdnn_model_runner_sdpa_bwd_ASM_SDPA_ENGINE_<tier>` | `ASM_SDPA_ENGINE` | all four |
| `hipdnn_model_runner_sdpa_bwd_hipkernel_flydsl_sdpa_bwd_split_<tier>` | `hipkernel:flydsl_sdpa_bwd_split` | all four |
| `hipdnn_model_runner_sdpa_bwd_hipkernel_flydsl_sdpa_bwd_merged_<tier>` | `hipkernel:flydsl_sdpa_bwd_merged` | all four |
| `hipdnn_model_runner_sdpa_bwd_GPU_REF_pins_<tier>`, `hipdnn_model_runner_sdpa_bwd_ASM_SDPA_ENGINE_pins_<tier>` and `hipdnn_model_runner_sdpa_bwd_hipkernel_flydsl_sdpa_bwd_<split or merged>_pins_<tier>` | the pins of each engine above | as above |
| `hipdnn_model_runner_sdpa_bwd_<engine>_gaps_standard` | the gaps against each engine above | standard |
| `hipdnn_model_runner_sdpa_bwd_schema_check` | none | standard and above |

The engine tests need `HIPDNN_ENABLE_SDPA=ON`. `ASM_SDPA_ENGINE` also needs the target
`asm_kernel_kpack`. The FlyDSL engines need `HIPDNN_ENABLE_KERNEL_INGESTOR=ON` and FlyDSL content
for gfx942 or gfx950; each is registered once per tier, not once per GPU.

The FlyDSL engines have envelopes: `hipkernel_flydsl_sdpa_bwd_split.yaml` claims gfx942 and gfx950,
`hipkernel_flydsl_sdpa_bwd_merged.yaml` claims gfx950. A FlyDSL decline of a case inside the claim is
`FAIL`; a decline outside it is `PASS`. There is no claim for the other GPUs.
