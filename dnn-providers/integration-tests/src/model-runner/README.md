# Model runner

`hipdnn_model_runner_tests` is a test binary that builds its cases from an operation **model**
(a YAML description of an op's settings and their valid combinations) at run time, instead of
reading fixed bundle files from disk. It is an optional mode next to the bundle runner
(`hipdnn_integration_tests`): same engines and oracles, with its own verdict table (see
[Verdicts](../../docs/model-runner.md#verdicts)), but the cases come from a generator instead of
being checked into the tree. This makes it cheap to reach deep into an
op's setting space — tiered sweeps for CI, and open-ended fuzzing for finding engine bugs that a
fixed bundle list would never happen to hit.

This document is a tour for someone who has never used the runner: what it is for, the words it
uses, how to build and run it, and everything its fuzzing mode can and cannot do. For the exact
file formats (`model.yaml`, `model.graph-template.json`, …), the per-operation CTest wiring, the ledger
and the schema-coverage tool, see the reference document
[`docs/model-runner.md`](../../docs/model-runner.md) — this README links to it rather than
repeating it.

## Concepts

- **Model** — the YAML description of one operation (`models/<op>/model.yaml`) plus its graph
  template. It defines every setting the runner can vary and which combinations are valid.
  `--op` and the model's folder name can differ: every `_` after the first character of `--op`
  becomes `-` in the folder (`--op sdpa_fwd` reads `models/sdpa-fwd/`).
- **Axis / value** — a **setting** of the model (axis) and the ids it can take (values), for
  example the axis `dtype_q` with values `fp16`, `bf16`, `fp32`. A value is tagged common, rare or
  fringe; generators use that to decide how much attention a value deserves.
- **Rule** — a condition over axis values written in `model.yaml` as `forbid` (a term set that is
  invalid) or `requires` (a `when`/`then` pair). Either form rules out a case; the loader turns
  `requires` into the same forbid-rule form internally. Rules are legality: what a graph can hold.
  Limits that the model declares, such as a combination that the GPU reference cannot check, are
  under `exclusions:`.
- **Base** — the one case the model calls "plain": every axis at its default value. Generators grow
  cases outward from a base. An engine's TOML can name a different, named base (see
  [Engine TOML](#engine-toml) below); without a `base` key the run uses the plain base.
- **Pin** — a hand-written case in `models/<op>/pins.yaml` that a tier, and every tier above it,
  runs under `--cases pins`; the generator does not produce it. Its `engines:` list names the
  engines that must accept the case. An entry can restrict that requirement to specific GPUs
  and/or platforms; an absent list means every GPU, or every platform. `real_model: true` marks a
  pin that is an exact case of a real model; the runner reads the key, and `--shapes` and
  `--narrow` act on generated cases only, never on pins (see the
  [options](../../docs/model-runner.md)). A pin can name a fill profile or give its own input
  ranges; only a pin's own ranges enter its case key (see
  [Fill profiles](../../docs/model-runner.md#fill-profiles)).
- **Fill profile** — a group of input ranges, one per tensor (for example query and key from -3
  to 3), used together as one value. A model lists profiles as the values of a setting; a pin
  names one or gives its own.
- **Envelope** — `models/<op>/envelopes/<engine>.yaml`: the cases one engine claims to accept, per
  GPU and, with an optional `platforms:` list (absent means every platform), per platform.
  `--narrow` uses it to generate only cases inside the claim; for most envelopes it also
  changes how a decline is graded (see [Verdicts](../../docs/model-runner.md#verdicts) in the
  reference doc) — not for an envelope whose `use` is `narrow_only`, which only drives `--narrow`.
- **Tier** — `quick`, `standard`, `comprehensive` or `full`. One `model.yaml` per op holds a
  `tiers:` map with each tier's fixed case-count cap, and, for a model with cost-limited axes
  (shapes), an optional `cost:` block with a per-tier cost cap. A tier's count cap includes the
  cases of the tiers below it. A tier normally runs up to its count cap, but the `shapes_at_base`
  and `random` generators can end a tier early at run time, before the cap, when no further case
  fits the tier's cost limit — the next tier then starts at the next position and continues to
  its own cap, and the run reports a shortfall. `--increment` runs only the cases a tier adds
  over the tier below it. With a `cost:` block, every case of a tier-based generator stays
  within the cost limit of the tier its position falls in by the count caps, so the list does
  not depend on the tier you run. Fuzzing has no tier and no cost limit.
- **Generator** — the algorithm that turns a position `i` into a case, chosen with
  `--generator <name>`. Four are available:
  - `settings_stepwise_near_base` (the default) — grows outward from the base, one tier at a time,
    changing a bounded number of settings per case (`--max-changes 3|4`, default 3). A seed
    breaks ties in its pair step: the model's seed, or `--seed N` on a tier run. With a cost, a
    case over the limit of its position is left out and its pair stays open; the generator tries
    the smallest case for the pair first (the base with the pair's two changes), and takes the
    pair up again when the position moves into the next tier.
  - `shapes_at_base` — keeps every non-shape axis at the base and varies only the shape axes,
    under the tier's cost cap. The model needs `shape_axes` and a `cost:` block in `model.yaml`;
    of the shipped models, only `sdpa_bwd` has one. No tier holds its seeded walk: walk positions
    start at the full tier's count and run with `--cases generated --tier full --start`/`--count`.
    The seed selects
    the walk and breaks ties in the pair step. It is the model's seed, or `--seed N` on a tier run.
    The walk is robustness fuzzing, not production coverage.
  - `random` — rejection-sampled random cases; case `i` depends only on `(seed, i)`. With a
    cost, a case over the limit of its position is drawn again from the same seeded stream; when
    no draw fits, the tier ends early.
- **Seeds** — two kinds. `model.yaml` sets a fixed generation seed that drives the
  generators (`settings_stepwise_near_base`, `shapes_at_base` and `random` all use it),
  so a tier run of the same model with the same generator always produces the same cases.
  Fuzzing's `--seed` is a different, caller-chosen seed with its own semantics — see
  [Fuzzing](#fuzzing).
  On a `settings_stepwise_near_base` or `shapes_at_base` tier run, `--seed N` replaces the model's
  seed and changes the cases.

## Quick start

### Build it

The CMake option `HIPDNNINTEGRATIONTESTS_ENABLE_MODEL_RUNNER` (ON by default) builds the runner.
From the repository root of a superbuild built in `build/`:

```bash
cmake --build build --target hipdnn_model_runner_tests
```

The binary lands at `build/bin/hipdnn_model_runner_tests`. It also stages its `models/` tree to
`build/lib/integration-test-bundles/models/` (each op under its own folder name there — see
[Model](#concepts) above), so an edit to a staged model file takes effect without a rebuild.

### List cases without running anything

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier quick --list
```

Prints each case's name, key and settings and runs nothing. Add `--list-file <path>` to write the
rows to a file instead of stdout.

### Run a tier against an engine

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier quick \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --report-dir <report dir>
```

`<plugin>` is the path to the provider plugin library that holds the engine. `--engine GPU_REF`
runs the GPU reference executor itself as the engine under test and needs no `--test-article`
(useful for checking the model and its oracle agree with no real engine in the loop).

### Run the pins

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases pins --tier standard \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML>
```

`--cases` is required, except with `--fuzz`, which refuses it. A run holds one kind of case:
`generated`, `pins` or `model-reference-gaps`. `--cases pins`
runs the hand-written pins of the tier and the tiers below it (with `--increment`, only the
tier's own pins) and nothing generated. It refuses `--generator`, `--shapes`, `--seed`,
`--max-changes`, `--narrow` and `--positions`. On tier runs, these options apply only to
generated cases; each refusal prints a line that names the option and `--cases`.

### List the model-reference gap cases

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases model-reference-gaps --list
```

`--cases model-reference-gaps` builds cases for the gaps that `exclusions:` declares with the
category `reference_unsupported` (`src/model-runner/Gaps.cpp`). It has no tier: `--tier`,
`--increment` and `--probe` are refused, as are the generated-only options. Each row ends with
`gaps=<ids>`, the gap records that the case breaks. The order of the cases of a record, and the
cap of 100 cases per record, are in `docs/model-runner.md`.

### Check the model-reference gaps against an engine

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases model-reference-gaps \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML>
```

Without `--list` the run is a plan-stage probe of every gap case: `PASS` when the engine declines
the case outside its envelope, `FAIL` when it accepts it (`gap_accepted`) or declines it inside its
envelope. With `--engine GPU_REF`, a `gap_accepted` line says that the gap has narrowed.

### Narrow to one engine's claimed cases

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier full --narrow \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML>
```

`--narrow` generates only cases inside that engine's envelope for the GPU of the device running
the command. It needs `--cases generated`, `--tier` and `--engine`, and cannot be combined with
`--fuzz` or `--list`. A pins run is never narrowed.

### Probe only (no data, no oracle)

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier quick --probe ranking \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML>
```

`--probe ranking` stops once engine selection decides whether the engine under test accepts or
declines the graph (a decline here is reported with `decline_stage` `ranking`); `--probe plan`
stops after the plan is built. Neither fills input data or calls an oracle. `--probe` needs `--tier`
and does not take `--fuzz` or `--list`.

### Choose the oracle

`--oracle gpu` (the default) or `--oracle cpu` selects which reference executor's output a case is
graded against. `--cpu-oracle-max-elements <n>` (default 16777216, applies to every `--oracle cpu`
run) skips grading (verdict `NOT_CHECKED_SIZE`) for a case whose tensors together hold more than
`n` elements in total, since the CPU reference is much slower.

Before the inputs are built, a case whose bytes (inputs, engine outputs, oracle outputs and the
scratch of a device fill) exceed the free device or host memory, or that gives the GPU reference
an output above one launch's 4294967040 threads, is not run: it gets the verdict
`NOT_CHECKED_SIZE` with the cause `over_capacity`. The CPU oracle's outputs count on the host
only. See `docs/model-runner.md`.

### Run a slice of the sequence

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier full \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --start 100 --count 50
```

Runs 50 positions starting at position 100 of the generated cases of the tier. `--start` and
`--count` count positions inside the one kind that `--cases` names.

### Run scattered positions in one process

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --cases generated --tier full \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --positions 3,7-9,42
```

Runs positions 3, 7, 8, 9 and 42 of the generated cases of the tier, in that order. Each position
gives what `--start P --count 1` gives (same case, data seed, record and `--list` row; only the
stderr lines about the end of the list name the whole list). The list is comma-separated
positions and ranges `a-b`, both ends included, up to the largest position 2^64-2, in ascending
order with no repeat; anything else is refused. The finite list of the generator is sequential:
the run walks it once from position 0 to the last listed position (`--increment` first walks it
once more to find the start of the tier) and drops the cases that are not listed. The
`shapes_at_base` walk is indexed, so the run builds only the walk cases at listed
positions. A position of a higher tier that lies below the tier's count (the tier ended early) is
not run, as with `--start P --count 1`. For every position that the tier can reach, a listed
position gives exactly what `--start P --count 1` gives; with `--increment`, a position beyond
the reachable limit (the start of the tier + P + 1 above 2^64-1) selects no case and does not
extend the run. For such extreme positions (near 2^64) the work done, the `shortfall:`
diagnostic and models whose tier counts are equal can differ from the singleton run: an
unreachable tail inside the nominal tier still extends the traversal up to the nominal end; a
list of only unreachable positions prints no `shortfall:` line where the singleton prints one;
with equal tier counts a singleton can keep walking where the list returns. It needs `--cases
generated` and `--tier`, and is refused with `--start`, `--count` or `--fuzz`; each refusal
prints one line that names `--positions`. See `docs/model-runner.md`.

### Read the report

With `--report-dir <dir>` the runner writes `<dir>/records.jsonl`
(`<dir>/records.<k>of<N>.jsonl` for shard k of N). With `--ledger-delta` (default off), outside
of `--probe` and `--fuzz` runs, it also writes `<dir>/ledger-delta.json` and
`<dir>/pin-engine-proposals.json` (also named `.<k>of<N>` for a sharded run): a proposal to add,
for each pin whose case passed with the
engine not already listed for it on this run's GPU, an entry to that pin's `engines:` list in
`models/<op>/pins.yaml`. A pin the engine declined is never proposed, even when the verdict
passed. Like `ledger-delta.json`, this is a proposal file the runner never applies itself. With
`--generator shapes_at_base`, it also writes `<dir>/shapes-never-fit.txt`, listing the values that
no case of the tier could hold; that file keeps a fixed name, so give each shard its own
`--report-dir` for it. In a fuzz
run, the first line of the records file is a `fuzz_header` object (and `--resume` appends another
one);
every other line is one case. Each case line carries (fields are omitted when empty): `op`, `name`,
`key`, `verdict`, `cause`, `ticket` (the matching defect-skip's ticket), `engine`, `gpu`, `i` (the
position), `pin` (the pin id, if the case came from a pin), `wall_ms`, `validate_refused` (true when
`validate()` rejected the graph; never set with `--no-validate`), `decline_stage`, `probe`,
`envelope` (`inside`/`outside`/absent), `gaps` (the ids of the gap records that a
`--cases model-reference-gaps` case breaks, joined by commas), `detail` (why the verdict landed
where it did) and `values`
(the case's `axis=value` pairs). Before each case runs, the runner also writes a started line
carrying `started:true`, `i`, `key` and `values`, so a crash still names the case.

To keep the input, oracle and engine tensors of each case, set the environment variable
`HIPDNN_TEST_DUMP_DIR` to a directory; see
[Dumping tensors](../../docs/model-runner.md#dumping-tensors).

### Exit codes

- `0` — the run completed and no case failed.
- `1` — a case failed, or the run hit an error (bad state file, write failure, …).
- `2` — a command-line usage error.
- `3` — the tensor dump (`HIPDNN_TEST_DUMP_DIR`) could not be written; the run stopped at the case
  that it failed on and printed `tensor dump failed: <reason>` on stderr.
- `77` — no HIP device is available and the run needed one (a `--tier` or `--fuzz` run that is not
  `--list`-only; the benchmark mode — `--cases generated --generator` with no `--tier` — needs no
  GPU either, so it never returns this code). This is the CTest `SKIP_RETURN_CODE`, so CTest
  reports the test as
  skipped rather than failed.

## Fuzzing

```bash
build/bin/hipdnn_model_runner_tests --op sdpa_fwd --fuzz --seed 7 --count 2000 \
    --engine ASM_SDPA_ENGINE --test-article <plugin> --test-config <engine TOML> \
    --report-dir <report dir>
```

Fuzzing is open-ended: instead of a tiered, bounded sequence, case `i` comes directly from
`(model, --seed, i)` with no upper end, so `--start` is free (the runner never has to generate
the cases before it) and a run can simply be left going until you decide to stop it. `--fuzz`
requires `--seed` and rejects `GTEST_TOTAL_SHARDS` sharding (use `--split` instead, below).

What it can do:

- **Deterministic case choice** — the same model, `--seed` and position `i` always give the same
  case; `--start i --count 1` reruns exactly one position.
- **Progress tracking, resume and sharding** — `--state <file>` names a progress file (default
  `mr-fuzz-<op>-<engine>-<data mode>-s<seed>-<k>of<n>.state` in the current directory); the runner
  rewrites it after every case. `--resume` continues that file's run from the position after the
  last one it finished, refusing to resume if the op, seed, data mode, `--nan-inf-one-element`
  setting, data seed, oracle, split or engine changed, or the model itself changed (its
  fingerprint). `--split k/n` splits one logical run across `n` independent invocations, each
  covering the positions `i` where `i mod n == k`.
- **Two input data modes** — `--data-mode normal` (the default) fills inputs the same way a tiered
  run would. `--data-mode nan-inf` writes NaN, +infinity or -infinity into 1–3 elements of every
  floating-point input with 2+ elements; `--nan-inf-one-element` additionally forces one non-finite
  value into every one-element floating-point input (for example a scale tensor), which the plain
  nan-inf mode leaves alone. `--data-seed <n>` (default 0) reseeds only the input values, independent
  of which case `--seed`/`i` selected; it also works on tier runs, not only fuzzing.
- **Reproducing one case** — rerun its seed with `--start i --count 1`, and give it the same data
  mode, `--nan-inf-one-element` setting, data seed, oracle, engine and engine TOML. The case's `MR`
  line gives `i`; the run's `MR-FUZZ` line gives the op, seed, model fingerprint, data mode, data
  seed, oracle and `nan_inf_one_element` used. Pass a different `--state` and `--report-dir` for the
  reproduction run: reusing the originals truncates the long run's progress file and its
  records file (`records.<k>of<N>.jsonl` for part k of N), destroying its resume point and records.
- **The same verdict table and defect skips as a tier run** — fuzz cases are graded with the same
  ledger, envelope and `[[defect_skips]]` rules described in the reference doc's
  [Verdicts](../../docs/model-runner.md#verdicts) section (fuzz runs read the ledger but never
  write a ledger delta).

Known limitations (true of this runner as it stands on this branch):

- **Fuzzing ignores the engine's configured base.** A tier run uses the base the engine's TOML
  names (`[model_runner.<op>] base = "..."`, see [Engine TOML](#engine-toml)); fuzzing always
  samples from the whole model with no base bias at all. For an engine whose envelope is narrow
  (accepts only cases near one particular base), most fuzzed cases fall outside what it accepts, so
  a fuzz run can spend almost all of its positions on cases the engine simply declines rather than
  exercising it.
- **`[[defect_skips]]` cannot target the data mode.** A skip's `when` clause can only match the
  model's own settings (axes); the fuzz data mode (`normal` vs `nan-inf`) is a run option, not a
  model axis, so it is invisible to `when`. A skip rule that matches a case skips it in every data
  mode — there is no way to write a rule that skips only the nan-inf run of a shape, or that skips
  nan-inf but lets normal data through (or vice versa).

### Planned/possible expansion of fuzzing

None of the following exists yet on this branch; they are ideas recorded for later consideration,
not commitments:

- Make fuzzing sample near the engine's configured base (or inside its envelope) instead of from
  the whole model, so narrow engines get a useful fraction of accepted cases instead of almost
  none.
- Additional fuzz modes alongside the current whole-model random sampling: sampling weighted by a
  value's usage tag, sampling categorical extremes ("edges"), a mix of the two, a mode that changes
  only a small number of settings from the base (which would also address the base-bias limitation
  above), and a mode that samples valid cases that sit one step outside each forbidden rule (the
  boundary of the model).
- A way to restrict which part of the model a fuzz (or tiered) run draws from — for example
  holding some settings fixed, varying only a named subset, or picking a different base — without
  changing the generators themselves.
- More data modes beyond normal and NaN/inf (for example tiny/huge magnitudes, negative zero,
  denormals, or other adversarial inputs), and a fuzz pair-coverage map.
- A shrinker that reduces a failing fuzz case down to the smallest case that still fails and
  prints it as a candidate pin.
- Recording where in a case NaN/inf values were injected, inside the nan-inf fuzz records.
- Choosing which one-element inputs (scale, descale, sink, …) get a non-finite value, instead of
  `--nan-inf-one-element` applying to all of them.
- Cross-checking the schema-coverage tool's gaps against what `--fuzz --list` actually produces,
  instead of reasoning about generator coverage by hand.

## Models that exist

| Op | Lives at |
|---|---|
| `pointwise` | `models/pointwise/` |
| `conv_fwd` | `models/conv-fwd/` |
| `sdpa_fwd` | `models/sdpa-fwd/` |
| `sdpa_bwd` | `models/sdpa-bwd/` |
| `_selftest` | `models/_selftest/` (a small model used to test the runner itself, not a real op) |

`models/<op>/` is relative to `dnn-providers/integration-tests/`. See the reference doc's
per-op sections ([SDPA forward](../../docs/model-runner.md#sdpa-forward),
[Pointwise](../../docs/model-runner.md#pointwise),
[Convolution forward](../../docs/model-runner.md#convolution-forward),
[SDPA backward](../../docs/model-runner.md#sdpa-backward)) for what each model covers, its CTests
and its engine requirements.

## Engine TOML

The runner reads two sections of the engine TOML that `--test-config` names, beyond the tolerance
and validator overrides the bundle runner also reads:

```toml
[model_runner.sdpa_fwd]
base = "bshd"                # a named base of the model; omit it to use the plain base

[[defect_skips]]
ticket = "ALMIOPEN-1234"      # required
op = "sdpa_fwd"               # optional; applies to every op if omitted
cause = "engine"              # required; "engine" or "reference"
reason = "wrong output for head size 192"  # required
archs = ["gfx942"]            # optional
platforms = ["linux"]         # optional
when = { head_dim_qk = "d192", dtype_q = ["bf16", "fp16"], bias = "!= absent" }
```

`[model_runner.<op>]` names which base a tier run grows cases from for that engine (narrow fuzzing
to this base is one of the planned items above — today fuzzing ignores it). `[[defect_skips]]`
entries mark cases that are known to fail for a filed reason instead of being reported as new
failures; `when` matches on the case's own settings only (see
[Limitations](#fuzzing) above). Full details, including how `when` terms combine, are in the
reference doc's [Engine TOML](../../docs/model-runner.md#engine-toml) section.

## Adding a model

Adding an operation means creating a `models/` folder for it (the new op's `--op` name with every
`_` after the first character turned into `-`, as in the table above) with a `model.yaml`, a
`model.graph-template.json` and a `fingerprint.txt`, then registering its CTests (a generated, a
pins and, at the standard tier, a gaps CTest per call) with `hipdnn_add_model_runner_test()`.
See the reference doc's [Files](../../docs/model-runner.md#files) section for what each file must
hold and its
[Schema coverage](../../docs/model-runner.md#schema-coverage) section for the tool that checks a
model against the operation's schema before you ship it.
