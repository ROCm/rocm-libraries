# UHD Generation Tool

Train and export heuristic models for hipDNN's Universal Heuristic Descriptor (UHD) system.

## Overview

This tool takes benchmark timing data and produces:
1. A trained LightGBM model
2. A FlatBuffer model artifact (`model.bin`) for `TreeDataAdapter`
3. A UHD descriptor (`<stem>.uhd.json`) for the shared plugin-SDK runtime (RFC 0019 §4)

`train --adapter linear_data` produces a RelLin per-configuration linear model and the
`LinearDataAdapter` artifact instead ([below](#the-linear_data-adapter-rellin)).
`train --adapter mlp_data` produces an ensemble of small neural networks, for an engine's
L1 estimate (`--role predict_engine`) or as a catalog ranker (`--role sort_kernel_catalog`),
and the `MlpDataAdapter` artifact ([below](#the-mlp_data-adapter)).

Promotion installs that pair into a descriptor tree. Every model -- L1 included -- is
reached through a reference in its owning UED's role map (RFC 0019 §3.1); a UHD never
names the engine it serves.

## Installation

```bash
cd projects/hipdnn/tools/uhd_gen
pip install -e .
```

## The pipeline

```
  sweep  ->  export-benchmarks  ->  dataset  ->  train  ->  evaluate  ->  promote
   |          |                      |            |          |             |
   |          |                      |            |          |             `- writes the UED's
   |          |                      |            |          |                role/architecture reference
   |          |                      |            |          `- eval_report.json (§11.2/§11.4 regret)
   |          |                      |            `- <stem>.uhd.json + model.bin
   |          |                      `- dataset.parquet: §8.3's checks applied, the
   |          |                         collector's is_valid/skip_reason rewritten as
   |          |                         `error`, tflops/gbs derived from the engine's counts
   |          `- §8.3 collection CSV: appendable, resumable, one per shard
   `- ingestor benchmark log
```

```bash
# 1. sweep: run the graphs you care about with benchmark logging on
HIPDNN_LOG_LEVEL=info HIPDNN_LOG_FILE=sweep.log <run your graphs>

# 2. export-benchmarks: log -> the §8.3 collection CSV, one per shard, appendable
python -m uhd_gen export-benchmarks sweep.log -o bench.csv

# 3. uhd_gen.dataset: the collected shards -> the published §8.3 dataset. This is where
#    §8.3's checks are applied, where a failed candidate's is_valid/skip_reason becomes
#    the dataset's `error`, and where tflops and gbs are derived from the `<root>.flops`
#    and `<root>.bytes` the engine published beside the problem (RFC 0019 §13.6) -- the
#    collector measures times, the engine that ran the graph knows what work it did.
python -m uhd_gen.dataset \
    --csv bench.csv \
    --out dataset.parquet

# 4. train: dataset -> descriptor + model artifact. A collected .csv works too, with a
#    target the CSV carries (a timing column) and none of §8.3's checks applied.
python -m uhd_gen train \
    --input dataset.parquet \
    --features q.M q.N q.K kernel.tile_m kernel.tile_n kernel.tile_k device.cu_count \
    --descriptor-tree ./descriptors --engine hipkernel:gemm \
    --training-arches gfx942 \
    --target tflops \
    --group-by benchmark device \
    --output-dir ./uhd_output \
    --descriptor-name gemm \
    --name "GEMM UHD"

# 5. evaluate: how much worse is the model's pick than the best kernel measured?
python -m uhd_gen evaluate \
    --input dataset.parquet \
    --model-dir ./uhd_output

# 6. promote: install the pair and update only its role/architecture reference
python -m uhd_gen promote \
    --model-dir ./uhd_output \
    --descriptor-tree ./descriptors \
    --engine hipkernel:gemm --arch gfx942
```

**Step 6 is not optional.** The UED's `sort_kernel_catalog` map must name the
model under the target architecture (or `default`). Promotion updates that entry;
other architectures and roles retain their existing models. An unavailable or
incompatible model disables only that model, leaving a valid engine usable with
deterministic priority/descriptor-ID ranking. A broken explicit architecture entry
does not silently select the default model.

### Feature columns use published symbol names

`--features` takes exact published column names without the leading `$`.
For example, `attention_dense.seqlen_q` becomes `$attention_dense.seqlen_q`.
The runtime does not add a synthetic `q.` namespace.

| Source | Example |
|--------|---------|
| Engine-published graph, node, or tensor binding | `attention_dense.seqlen_q`, `q.dims[2]` |
| Per-candidate UKD metadata | `kernel.tile_m`, `kernel.split_k` |
| Device properties | `device.cu_count` |

Use the names returned by candidate enumeration. Renaming columns without changing
the engine's published bindings produces a model the engine cannot evaluate.

### Constant feature columns are dropped, and named

A column with one value across the whole input cannot separate one candidate from
another. `train` detects those before fitting, names each one with its value, and
**drops** it:

```
WARNING - Dropping 2 feature column(s) that never vary in this corpus:
kernel.tile_m=128, device.cu_count=304. RFC 0019.13 §10.4: this prunes model inputs
only, and leaves the engine's authored public knobs untouched.
```

No tree can split on such a column, so it adds nothing to the model — and it is not
free. RFC 0019 §6.3 hashes the whole `features_signature` into `features_hash`, so a
dead column enlarges the contract the runtime has to reproduce and bakes itself into the
descriptor's identity. Keeping it makes a later, more correct retrain that omits it read
as a contract break rather than as a better model.

**The test is variance in this corpus, never the column's name.** A rule of the form
"single-arch runs must not pass `device.*`" is wrong here:
`GenericPlanBuilder::candidateFeatures` deliberately supports merging a sweep across
several boards or partition modes of one architecture, and gfx942 spans boards and partitions
whose `total_global_mem`, `memory_clock_rate`, `peak_memory_bandwidth`, `clock_rate`,
`l2_cache_size`, `xcd_count` and `physical_cu_count` genuinely differ. The
13 `$device.*` fields `deviceFeatureValues` publishes therefore behave differently
depending on what was collected: a single-board corpus loses all 13, and a corpus merged
across those two boards keeps the ones that vary and loses the rest.

Every drop is named with its value because constancy is measured against the corpus that
was collected, and a CSV cannot tell two opposite situations apart. rocKE's attention
kernels bake their geometry in, so the matcher pins 8 of their 14 fields before ranking
begins and those 8 can never vary. But a column that *does* vary in the world, sampled at
one value because the corpus is thin, reads identically — and only the author can tell
those apart. Naming the omission is what lets them: a thin sweep is fixed by collecting
more, not by shipping a feature no tree used.

`train_manifest.json` records `requested_features` and `dropped_constant_features` (each
with its constant value), so the provenance says what was asked for and what never varied.

- pruning a model input is never knob removal. Training and ordinary promotion preserve
  the UED's authored knobs (RFC 0019.13 §10.4). Explicit `promote --remove-knob NAME`
  requires a model trained against the intended major-revised UED and rejects removal of a
  field the model still consumes;
- when **two thirds or more** of the requested columns are constant, `train` warns that
  the proportion looks like a thin corpus and points at the input file. The threshold
  sits above the 8-of-14 rocKE shape (57%) on purpose: a warning that fires on every
  normal run is one people learn to ignore;
- when **every** requested column is constant, `train` fails and names each column with
  its value. That is an error, not an empty feature set: a model over zero varying
  features scores every candidate identically, and shipping one is worse than shipping
  none — the engine ranks by a model that cannot discriminate instead of falling back to
  its declared order.

### `train` arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--input` | Yes | Path to benchmark CSV/JSON |
| `--features` / `--feature-signature` | One | Exact published columns, or a JSON file containing inline feature expressions |
| `--descriptor-tree` / `--provenance` | One | Descriptor snapshot used for collection, or its recorded identity/revision provenance |
| `--engine` | If ambiguous | UED name or UUID in the descriptor tree |
| `--feature-evaluator` | Only if undiscoverable | Shared `hipdnn_uhd_features` executable. Every signature needs it, raw references included: it is the one implementation of `features_hash`. Looked up in this order — this flag, `HIPDNN_UHD_FEATURE_EVALUATOR`, `bin/` and `build/bin/` under the interpreter prefix or above this package, then PATH. All relative, so a checkout mounted at a different root inside a container resolves the same way |
| `--metric` | No | Ranking metric the score estimates (RFC 0019 §4.4): `tflops` (label column `tflops`, objective `max`) or `time` (label column `avgTimeMs`, objective `min`). Written as `score.metric`. Default: `tflops` when `--target` is omitted or is `tflops`; any other `--target` without `--metric` trains a metric-less ranker that orders its own catalog only. |
| `--target` | No | Target column name (default: the metric's label column). With a metric it must be that label; a contradiction is refused. |
| `--objective` | No | `max` or `min`. A metric fixes it and a contradicting value is refused; a metric-less model defaults to `max`, so pass `min` for a cost target such as `latency_ms`, or the runtime will prefer the *worst* kernel. |
| `--calibrated` | No | Declare the score cross-engine comparable — RFC 0019 §4.1's `score.calibrated` header, which §11.3 reads when it compares predicted values across engines. Requires a metric. Off by default; nothing here verifies the claim, but RFC 0019.13 §11.2 pins a calibrated score to `avgTimeMs`, so `--timing-statistic avgTimeMs` is required alongside it. |
| `--timing-statistic` | With `--calibrated` | Which measured timing the target was derived from (`avgTimeMs`, `minTimeMs`, `robustMeanMs`). Recorded in the manifest per §10.5: §11.2 refuses cross-engine comparison between models trained on different statistics, so it has to be readable off the artifact. |
| `--group-by` | No | Columns for GroupKFold CV |
| `--group-by-feature` | No | Train a two-layer (grouped) artifact keyed on this feature. Each group's layer-2 model is exported under the value the feature row carries — a string column's categorical code — which is what the runtime compares. Refused for `--role predict_engine`: the runtime scores an L1 model's root ensemble only, so a grouped L1 artifact has no per-row contract |
| `--output-dir` | Yes | Output directory |
| `--name` | No | UHD display name |
| `--descriptor-name` | No | Stem for the emitted descriptor (default: `heuristic`), producing `<stem>.uhd.json` |
| `--uhd-id` | No | Reuse this UUID as the descriptor's id instead of minting a fresh one |
| `--num-boost-round` | No | Max boosting rounds (default: 500) |
| `--early-stopping` | No | Early stopping patience (default: 50) |
| `--model-family` | No | Library that fits the ensemble: `lightgbm` (default), `sklearn-hgb` or `xgboost`. Every family is the same `tree_data` artifact (`--adapter tree_data` only); see [Model families](#model-families) |
| `--keep-lgbm` | No | Keep intermediate .lgbm file (LightGBM only) |
| `--model-encoding` | No | `model.bin` tree encoding: `split_leaf` (default) or `node_arrays`, for a runtime that predates `split_leaf` (see [The `model.bin` encoding](#the-modelbin-encoding)). LightGBM only: the other model families always write `node_arrays` |
| `--leaf-precision` | No | `split_leaf` leaf storage: `float32` (default) or `float64` (exact). LightGBM only: the other model families always store exact `float64` leaves |
| `--early-exit` | No | `auto` (default), `none`, or `TREES:KEEP[,TREES:KEEP...]`: the catalog-ranking early-exit schedule written into `model.bin` (see [Early exit](#early-exit)). LightGBM only: the other model families write no schedule, and refuse an explicit one |
| `--adapter` | No | Model family: `tree_data` (default), `linear_data` (see [The `linear_data` adapter](#the-linear_data-adapter-rellin)) or `mlp_data` (either role, a catalog ranker for `sort_kernel_catalog`; refuses `--group-by-feature`; see [The `mlp_data` adapter](#the-mlp_data-adapter)). `generate` takes the same flag |
| `--key-features` | No | `linear_data`: the features whose values together identify a kernel configuration (default: every `$kernel.*` reference in the signature) |
| `--family-features` | No | `linear_data`: a coarser key whose family fit scores a configuration never seen in training (default: none) |
| `--ridge` / `--min-rows` | No | `linear_data`: ridge strength (default `1e-2`) and the row count below which a configuration is shrunk harder (default `10`) |
| `--mlp-hidden` | No | `mlp_data`: comma-separated hidden layer widths of each network (default `64,64`) |
| `--mlp-members` | No | `mlp_data`: networks in the ensemble (default `3`) |
| `--mlp-epochs` | No | `mlp_data`: epochs of the cosine schedule; a member stops earlier when its validation loss stops improving (default `300`) |
| `--mlp-seed` | No | `mlp_data`: seed of the first member; member `k` uses `seed + k` (default `0`) |
| `--mlp-max-rows` | No | `mlp_data`: subsample a corpus of more rows than this, seeded; `0` uses every row (default `0`) |
| `--training-arches` | No | Architectures the model was trained on, for §9.2 OOD detection |
| `--model-version` | No | Semantic version embedded in the model metadata |

`--uhd-id` makes retraining a no-edit operation: pass the id the engine's UED already
names and the pair is simply overwritten in place. A value that is not a UUID is
rejected before training starts — a typo'd id becomes the descriptor's *identity*, so
the UED would point at an id nothing defines and the engine would load with no
heuristic and no error.

`--role predict_engine` trains only on rows collected under the model's metric: every
row's `binding.metric` must equal `--metric`, and a mismatch fails naming both. A row
measured under the `tflops` selector records what that selector picked, so a `time` model
fitted on it models the wrong engine behaviour without any number looking wrong.

`train_manifest.json` records `training_problem_keys` — the problems (in `evaluate`'s
`(benchmark, device)` identity) the model was fitted on — for every role whose corpus has a
`benchmark` column, so a later standalone `evaluate` proves its holdout from content.

Each row records `feature_semantics_revision`, the revision of the plugin build that published
its features: an engine-estimate row in its binding, a catalog sweep row in a column of that
name, taken from the candidate page. Rows from a build before revision 2, or imported without
a binding or that column, record none. `train` does not refuse rows for their revision: the
model records the evaluator's revision, `train_manifest.json` counts the rows per revision
under `rows_feature_semantics_revisions` (`unrecorded` for rows that record none), a warning
names rows recorded at another revision than the evaluator's, and rows that record none are
noted, not judged. Whether such rows are fit to train on is the caller's decision: they are
when the features the model reads did not change between the revisions
(`restamp_semantics.py`'s `REVISION_CHANGES`). One graph's rows must still publish one work
count, so a corpus mixing rows of one graph from two revisions whose count differs is refused
like any other work disagreement.

### `promote` arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--model-dir` | Yes | The `train --output-dir` result: one `<stem>.uhd.json` plus its artifact |
| `--descriptor-tree` | Yes | Tree holding the engine's `<name>.ued.json`; searched recursively |
| `--engine` | If ambiguous | The UED's `name` (e.g. `hipkernel:pointwise_model`) |
| `--arch` | Unless unambiguous | Target architecture, or explicit `default`; may be inferred from one training architecture |
| `--role` | No | UED model role (default: `sort_kernel_catalog`) |
| `--remove-knob` | No | Explicit authored knob removal; requires compatible major-revised training provenance |
| `--dry-run` | No | Print the plan, write nothing |
| `--uhd-id` | For an opaque engine, unless recorded | `METRIC=UUID` (repeatable) or a bare UUID for the one model being promoted. The model must already carry the id — `promote` never renames a model; a mismatch is refused |
| `--feature-evaluator` | Only if undiscoverable | Shared `hipdnn_uhd_features` of the build the model is promoted for, looked up as for `train`. A model with a `features_signature` whose recorded `trained_against.feature_semantics_revision` (absent means 1) differs from the revision this evaluator reports is refused, naming both — the loader would refuse it the same way |

`promote` copies the descriptor and artifact into the UED's directory — under
`heuristics/<ued-id>/<role>/<arch>/<metric>/`, or directly under `<arch>/` for a
metric-less ranker — and binds it under `<role>.<arch>`. Every role binds a **list** per
arch (RFC 0019 §3.1): `sort_kernel_catalog` and `predict_engine` hold one UHD per
`score.metric`, and `predict_applicable_kernels`, the candidate generators for future JIT
spaces, follows the same rule. The incoming UHD replaces only the bound UHD of its own
metric (a metric-less one replaces the metric-less one; the metric is read from the bound
UHD itself, which must therefore be installed in the tree) and otherwise joins the list; a
single id is converted to a list. It preserves other model references and authored knobs.

**One UUID is one model, under every arch key that binds it.** Promoting a model already
installed elsewhere in the tree for another arch binds the installed copy (no second
copy) when its document and artifact bytes are identical, and re-promoting identical
content changes nothing. The same id with *different* content is refused: it would
silently change what every other arch binding of that id scores with. Train the
replacement under a new id, or promote it to the arch it is installed for to replace it
in place.

An engine with no UED (MIOpen, AITER) reads only the UHD ids its provider declares, per
metric. The id `promote` installs under must be that declaration: the one the collection
recorded (`train_manifest.json`'s `binding.uhd_id`, which the engine's description
reports), or `--uhd-id METRIC=UUID`. With neither, promotion is refused — a model under
any other id is one the engine never reads. Because the loader keys on the id, not the
path, a different model already installed under that id anywhere in the tree is
**replaced where it lies** (document and artifact, under their existing file names) when
it is this slot's model: a `tree_data` or `mlp_data` model of the same `score.metric` whose artifact's
training architectures are all among those being promoted for (`--arch`, or the
manifest's `training_arches` for `--arch default`). That is how a retrained ASM SDPA
model replaces the one shipped beside the provider. An installed model under the id that
serves another metric or architecture, or whose coverage cannot be read, is refused, and
so is the id installed twice.

It validates everything before writing anything, and refuses rather than half-succeed:

- the descriptor must satisfy the canonical schema and its artifact must exist;
  missing or incompatible models otherwise leave runtime selection in fallback. As the
  runtime parser requires, the `artifact` or `library` path is relative, `/`-separated and
  names a file inside the descriptor's directory (no leading `/`, no `\`, `:` or NUL, no
  `..` segment anywhere, and a final segment other than empty or `.`), a declared `hash` is 64
  lowercase hex digits with no prefix, and a `custom_library` body declares its `hash`;
- the artifact must pass the checks the runtime applies when it loads it: for
  `tree_data`, the declared digest, the `HGBM` file identifier, the FlatBuffers
  verifier's structural checks (every offset, vtable, vector, string terminator and nested
  table, as `VerifyGbdtModelBuffer`), the artifact's `features_hash` matching the
  descriptor's, and its `num_features` equal to the `features_signature` slot count; for
  `linear_data` and `mlp_data`, the same checks on their artifacts (`HLIN` and `HMLP`
  identifiers, their own verifiers and bounds) -- an `mlp_data` artifact must also name the
  UHD's `score.metric`, and installs under either role; for
  any other artifact, the declared digest. A `predict_engine` model must not be a grouped
  (two-layer) artifact. A `custom_library` body's `config` must be omitted or empty, as
  the runtime parser requires.
  The descriptor's `features_hash` is recomputed from its `features_signature` and
  `categorical_encoding` through the feature evaluator, as the loader does, rather than
  compared with another stored copy.
  When the descriptor declares no digest, `promote` writes the artifact's (bare hex
  SHA-256, as the runtime compares it) into the installed copy, so the runtime's model
  identity follows the bytes installed rather than a UUID that outlives a weight change;
- with more than one UED in the tree, `--engine` is **required**. Promoting into the
  wrong engine fails twice over: the engine you retrained keeps its old model, and one
  you never touched starts ranking with a model trained for a different kernel set.
  Both load cleanly and report nothing, so this is never guessed;
- replacing a descriptor or artifact still used by another engine, role, or
  architecture is refused. Use distinct artifact and descriptor paths;
- recorded UED, KMD, and UMD identities/revisions must remain compatible, checked per
  target arch: every matcher of a pack serving that arch that the model recorded must
  still exist at a compatible revision; recorded matchers that only the engine's
  *other*-arch packs own are ignored (a model collected over gfx942 and gfx950 packs is
  valid on each), and one no pack of the engine owns any more is refused. This is the rule
  the runtime loader applies.
- every `$kernel.*` axis the signature reads (by base name: `$kernel.tile[0]` reads
  `tile`) must be a field of the engine's KMD **and** a knob of its UED as installed,
  after any `--remove-knob`. The runtime drops any other model and ranks by priority, then
  id (RFC 0019 §6.3 check 2). Problem-side facts such as dtype, head counts or causal
  come from the graph's own columns, never `$kernel.*`;
- a model that reads bare a feature a valid graph may leave unbound is refused: read it
  through `value_or_default`, which `python -m uhd_gen rewrite-signature` does for an
  installed model without retraining (see
  [Optional features are read through a default](#optional-features-are-read-through-a-default));
- a `predict_engine` model for a descriptor-backed engine must record
  `trained_against.selector_revision`, which the runtime compares with the engine's
  current selector revision. Every binding `hipdnn_bench` records carries it. A binding may
  also carry `trained_against.codegen_revision`, a digest of the engine's code objects; the
  model records it only when every measurement it trains on reports the same one.

## `evaluate`: regret against the best kernel that was measured

RMSE on `log(target)` is what `train` reports, and it can improve while the model's
*choice* gets worse. `evaluate` measures the choice, per RFC 0019.13 §11.2 and §11.4:

- **top-1 regret** — how much worse the model's pick is than the oracle `v*(p)`, the
  best measured candidate for that problem. `t(v̂)/t(v*) − 1` under `objective: min`,
  `1 − t(v̂)/t(v*)` under `max`; non-negative either way, reported as mean, p50, p95,
  max;
- **regret tail** — the fraction of problems whose regret exceeds 5%;
- **top-k recall** — how often the oracle is in the model's top k, for k = 1, 3, 5;
- **per-regime regret** — the same mean, grouped by the corpus's regime column. §11.2
  makes this the *primary* form: an aggregate hides a model that is excellent on the
  dense middle of the corpus and useless on decode-shaped or prime-dimension problems.
- **§11.4 references** — the same figures for the two things the model has to be read
  against: the **static order** the engine ships (its `priority`/`id` ordering, read
  off the corpus's enumeration order) and **random** choice from `V(p)`, plus the
  oracle's zero. The model's regret is not interpretable alone: §11.4 wants to know
  whether it beats the ordering it replaces. It also warns when it does not, in
  aggregate (MUST 2) or in any one regime (MUST 3).

The model's pick is the one the engine would make: a candidate is rankable only when its
recovered score is finite and, for a physical score (a declared `score.metric`, or a
`log`/`log1p`/`sqrt` transform), positive. Anything else the runtime discards, so it
ranks last in declared order here too, and calibration leaves it out and counts it as
`excluded_runtime_discarded_predictions`. This is the only regret `uhd_gen` reports:
`train` has no out-of-fold estimate, because one fitted unlike the exported model
describes a model nobody ships.

It writes `eval_report.json` — the artifact §10.4 names — into `--model-dir`.

```bash
python -m uhd_gen evaluate --input bench.csv --model-dir ./uhd_output
```

```
Regret report (0019.13 §11.2, §11.4) -- ./uhd_output/eval_report.json
  metric:             (none: ranks its own catalog only)
  target/objective:   minTimeMs (min)
  problems grouped by: benchmark, device
  split:              group_holdout_by_problem, seed 0, 12 eval / 48 train problem(s)
  problems scored:    12
  top-1 regret:       mean 0.7012  p50 0.0000  p95 2.1976  max 2.2109
  regret tail (>5%):  0.4167 (5 problem(s))
  top-1 recall:       strict 0.5833   tie-aware 0.5833
  vs §11.4 references: static order 1.2210   random 1.8043   oracle 0.0000 (mean top-1 regret)
  per-regime regret:  (from column 'regime')
    decode                   mean 1.4025  (6 problem(s))
    prefill                  mean 0.0000  (6 problem(s))
  holdout integrity:  held_out
```

### A problem is `(benchmark, device)`

The `device` column is the device's identity by its properties (RFC 0019.13 §4.1): the hash
of its DeviceKey -- arch, CU count, memory, clocks -- the same for every GPU of one kind. The
same graph on two different kinds of card is two problems with two different best kernels;
on two GPUs of one kind it is one. Grouped on
`benchmark` alone, the oracle becomes the best kernel on whichever card is faster and
the regret figure is a different quantity — on the demo corpus above, conflating two
devices moved the mean from 0.70 to 0.26.

A corpus exported before the `device` column existed carries it empty on every row.
`evaluate` degrades to `benchmark` alone rather than refusing, and says so on stdout,
in `grouping.degraded`, and in `warnings[]`:

```
!! DEGRADED PROBLEM GROUPING: problems are identified by 'benchmark' ALONE because
no 'device' column in this corpus ... They are not comparable with figures from a
corpus that carries device identity. Re-export from a sweep that logs the `device`
column.
```

### The split holds out problems, not rows

Regret belongs to the evaluation slice (§5.6.4); on training data it is optimistic and
is not the number anyone wants. `evaluate` holds out `--eval-fraction` of the
**problems**, assigned by a seeded SHA-256 of the problem key: a shape is held out when its
hash, read as a fraction of the hash range, is below `--eval-fraction`. That is
reproducible from `(shape, --seed)` alone, independent of row order, and independent of
which other shapes the corpus holds, so neither concatenating a log differently nor
growing the corpus moves a shape across the split. The held-out count is `--eval-fraction`
of the shapes in expectation, not exactly; a corpus too small for any shape to fall below it
holds out its lowest-hash shape.

Splitting *rows* would put some of a problem's candidates in training and the rest in
evaluation. The evaluation-side oracle would then be the best of a subset, and a
mediocre pick would look correct because the better candidate was not there to compare
against. On the fixture in `tests/test_evaluate.py` that turns a true regret of 3.00
into 2.25; the tests assert the group-aware figure.

The model must not have trained on the evaluation problems, and only problem identity
can show that. `train` records the `(benchmark, device)` keys it fitted on as
`training_problem_keys`; `evaluate` compares them with every evaluated problem: disjoint
is `held_out`, any shared problem is `COMPROMISED` (printed first, with the count). A
model that records no keys reports `unknown` — a different file name is not evidence,
since a renamed copy of the training corpus is the same problems. When one side has no
device identity the keys are compared on the graph alone, and a shared graph is
`unknown`. The fix for a compromised run is one extra step:

```bash
# write the training side of the split, then fit on that
python -m uhd_gen evaluate --input bench.csv --model-dir ./uhd_output \
    --emit-train-slice train_slice.csv
python -m uhd_gen train --input train_slice.csv ... --output-dir ./uhd_honest
python -m uhd_gen evaluate --input bench.csv --model-dir ./uhd_honest   # same --seed
```

On the demo corpus that raises the reported mean regret from 0.45 to 0.70: the leak was
worth a third of the number.

### What is excluded, and what is not

§5.6.3 warns that dropping a configuration from the evaluation slice removes it from
the oracle. So only rows that carry no usable measurement are dropped, and every drop
is counted in `exclusions`:

| Excluded | Why |
|----------|-----|
| `is_valid=False` rows | A candidate that never ran has no time and cannot be the best. Its empty timing column would otherwise read as a zero and win every `min`. Only a collected CSV carries the flag. |
| `numerically_valid=False` rows | A candidate checked wrong has no time for the right answer; a direct corpus may still carry its wrong answer's (fast) timing, which would otherwise become the oracle. Counted as `numerically_invalid_rows`; an undecided (null) verdict stays. |
| Rows whose target is empty or non-numeric | Same reason, without the flag -- which is how a published dataset spells it, since §8.3 has no validity column and records the failure in `error` instead. |
| Problems with one measured candidate | With nothing to choose between, a correct pick is not evidence; scoring it as regret 0 would dilute the mean. |
| Problems whose oracle value is not positive | Both formulas divide by it, and under `max` the ratio's sense flips. |

Every measured candidate of an evaluated problem stays in `V(p)`.

### Ties within noise

Regret needs no tie rule — it is measured in the target metric, so two kernels a
fraction of a percent apart produce a regret a fraction of a percent from zero, which
is §11.2's stated reason for measuring it that way. **Top-k recall does need one**: it
is a rank test, and it scores the second of two statistically indistinguishable kernels
as an outright miss.

So recall is reported twice. `strict` demands the exact oracle row in the top k.
`tie_aware` accepts any candidate that is tied with the oracle, where tied means either

- within `--tie-rel-tolerance` (default 1%) of the oracle's measured value — unit-free,
  works for either objective, and it is the same quantity the regret column reports, so
  "tied" means exactly "costs less than 1%"; or
- within `--tie-sigma` standard errors of it, using `stddevMs` and `iters`. Applied
  **only** when the target is a millisecond timing (`minTimeMs`, `avgTimeMs`,
  `robustMeanMs`), because `stddevMs` is in milliseconds and widening a TFLOPS
  comparison by it would be a units error. For `avgTimeMs` that band is exact; for
  `minTimeMs` — §8.5's default target — and for `robustMeanMs`, the sample spread is a
  scale for the noise rather than that estimator's own error, so the band is
  approximate and deliberately so: the alternative is no noise notion at all for
  either.

The band needs the columns to be there. §8.3 makes `stddevMs` and `iters` part of the
result envelope, and both `export-benchmarks` and `generate` emit them; a corpus that
drops them turns the band off, and `ties.policy` then names the missing column rather
than blaming the target's units. `evaluate` also warns loudly, because nothing else in
the report changes when the band goes away.

`topk_recall.trivial` records the fraction of problems with no more than k measured
candidates, so a recall@5 of 1.0 on 4-candidate problems is legible as the tautology it
is.

### `evaluate` arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--input` | Yes | Benchmark CSV/JSON to evaluate on |
| `--model-dir` | Yes | A `train --output-dir` result |
| `--model` | No | Artifact to rank with (default: `model.lgbm` if kept, else the descriptor's `tree_data` (or `linear_data` or `mlp_data`) `.artifact` -- the file the engine itself loads) |
| `--output` | No | Report path (default: `<model-dir>/eval_report.json`) |
| `--eval-fraction` | No | Fraction of **problems** held out and scored (default: 0.2; `1.0` scores everything and says loudly that the figure is optimistic) |
| `--seed` | No | Seed for the problem-level split (default: 0), recorded in the report |
| `--target` | No | Measured column regret is computed in (default: the manifest's `target`) |
| `--objective` | No | Override the direction read from the descriptor/manifest. Refused when it contradicts the descriptor's `score.metric` |
| `--device-column` | No | Column holding device identity (default: `device`) |
| `--regime-column` | No | Regime column for the per-regime table (default: the first of `regime`, `corpus_regime`, `q.regime`, `problem.regime` that is present) |
| `--tie-rel-tolerance` | No | Tie tolerance for tie-aware recall (default: 0.01) |
| `--tie-sigma` | No | Noise-band width in standard errors (default: 2.0) |
| `--regret-tail-threshold` | No | Tail cutoff (default: 0.05, §11.2's 5%) |
| `--include-per-problem` | No | Write every problem's oracle, pick and regret into the report |
| `--emit-train-slice` | No | Write the training side of this split to a CSV |

The **objective is read, never assumed** — from the descriptor, falling back to the
manifest. Both directions are legal and the wrong one inverts every number, so a corpus
that offers neither is an error rather than a guess. A descriptor naming a `score.metric`
fixes the direction (`tflops` max, `time` min), so regret is always computed in the
metric's direction. Regret is asserted non-negative; a negative one means the direction
is backwards, and `evaluate` fails instead of printing a plausible small number.

### `eval_report.json`

| Key | Contents |
|-----|----------|
| `schema` | `uhd_gen.eval_report/1` |
| `corpus` | path, row count, problem count |
| `metric`, `target`, `objective` | the descriptor's `score.metric` (null for a metric-less ranker), and what regret was measured in, in which direction |
| `grouping` | the problem-identity columns, `degraded`, and why |
| `split` | method, unit, seed, fraction, train/eval problem counts, and the evaluated problem keys |
| `slice` | that `V(p)` is what the sweep measured rather than every applicable configuration, so `v*(p)` is a lower bound (§11.1) |
| `exclusions` | counts by reason, plus the policy that produced them |
| `metrics` | `problems_scored`, `top1_regret` (mean/p50/p95/max), `regret_tail`, `topk_recall` (`strict`/`tie_aware`/`trivial`), `per_regime`, `per_regime_status`, `per_source`, `per_source_status`, and `references` |
| `metrics.references` | §11.4's `oracle`, `static_order` and `random`, each carrying the same `top1_regret`/`regret_tail`/`topk_recall`/`per_regime`/`per_source` block plus a note on how it was derived |
| `ties` | tolerance, sigma, whether the noise band applied, and the policy |
| `model` | artifact, features, what it was trained on, how many rows |
| `holdout_integrity` | `held_out`, `COMPROMISED`, or `unknown`, with the reason; `generate --recall` records `recall` |
| `not_implemented` | the parts of §11.2/§11.3/§11.4 this command does not compute |
| `warnings` | every loud condition, in the order printed |
| `per_problem` | with `--include-per-problem`: key, regime, source, candidate count, oracle, pick, regret, ranks |

`per_regime` is `null` when the corpus has no regime column, and `per_regime_status`
says so — an absent metric someone expected is worse than a stated gap.

`per_source` is the same table keyed by the graph's source (`model`, `kernel`, `sweep`) from
the `regime.source` column, so accuracy on model-sourced shapes reads apart from synthetic
sweeps; it is `null`, with `per_source_status` saying why, when the rows carry no source.

`not_implemented` names what is missing rather than leaving a reader to infer it:
§11.2's regime-weighted aggregates (nothing declares weights yet), its calibration
metrics (required only when `score.calibrated` is true), §11.3's leave-one-regime-out
and leave-variants-out splits (both need retraining per fold), §5.6.3's round-0
core versus full slice and steering versus reserved portions (properties of a corpus
collected by the campaign loop, which does not exist yet), and two of §11.4's
obligations — MUST 4's regression check against a previously promoted UHD, which has no
loader here, and item 5's scoring-time comparison, which §11.4 itself notes is blocked
on the §11.6 (B5) harness.

§11.4's static-order reference is read off the corpus: a problem's rows are in the
order the engine enumerated its catalog, which is the `priority`/`id` order Stage 1
ships, so the static pick is the first row carrying a usable measurement. A corpus
re-sorted after collection no longer carries that order, and the reference then
describes a permutation rather than the shipped one; the note in the report says so.
The random reference is an exact expectation over `V(p)`, never a sampled draw, so the
sanity floor does not move between runs.

## Input Format

`--input` takes three forms and the suffix decides, for `train`, `evaluate`, `knobs` and
`merge` alike:

| Suffix | What it is | When |
|--------|------------|------|
| `.parquet` | The dataset `uhd_gen/dataset` publishes from collected shards (§8.3) | The route a model anyone ships should come by |
| `.csv` | A collected corpus, read directly | A quick local run |
| `.json` | The same rows as records | Hand-written corpora and fixtures |

**Collection stays CSV; publication is Parquet.** The format that has to survive a
two-day sweep and the format a trainer wants are not the same format. Parquet writes
its footer last, so a run killed mid-flight leaves a file that cannot be read at all,
against §8's requirement that the benchmark step be resumable from a partial result;
and a Parquet file cannot be appended to, so §8.8's "shard outputs merge by appending"
would become a full rewrite. CSV has both properties. So `hipdnn_bench` and
`export-benchmarks` keep writing CSV, and `uhd_gen.dataset` reads the merged shards
once, derives `tflops` and `gbs` from the engine's published counts, and writes the
typed dataset. A `hipdnn_bench --sweep` row names its problem by the features the runtime
extracted for the graph (the catalog page's `problem_features`) and its device by the kind
of GPU (`device` and `device.*`); a run that is not a sweep names its problem only by its
`--query` (`q.*`) columns.

```bash
python -m uhd_gen.dataset \
    --csv shards/*.csv \
    --out dataset.parquet

python -m uhd_gen train --input dataset.parquet ...
```

Prefer the dataset for the reason that argued for Parquet in the first place: it
carries its own column types, so a column that is empty in one shard and populated in
another cannot concatenate to `object` and quietly change what the trainer sees. The
CSV branch is the escape hatch, not the route -- nothing §8.3 specifies is checked on
it (no measurement-or-error rule, no completeness agreement, no candidate-set
comparison across a merge), which is what the importer exists for.

**A failure is spelled differently at the two ends, and the importer is where it is
translated.** The collector writes what the runtime record carries at the moment of
failure: `is_valid=False`, a `skip_reason`, and empty timing columns. §8.3's published
dataset carries no validity flag at all -- a failed candidate is a null measurement plus
a non-empty `error` -- so that no two columns can disagree about whether a row was
measured. `uhd_gen.dataset` rewrites the one into the other and then drops `is_valid` and
`skip_reason` as collection bookkeeping, which is why the chain above composes: a sweep
containing a failure is a normal sweep, not a corpus the importer refuses.

**A candidate checked wrong is a failure too, with its verdict kept.** The bench's timing
flag is independent of its correctness check, so a kernel that computed the wrong answer
quickly arrives `is_valid` with a fast time. A row with `numerically_valid=False` is
published with its timings and `tflops`/`gbs` null, its `validation` reason copied into
`error` (or `numerically_valid=False` when it gave none), and its problem marked
incomplete -- but unlike the collector's flag, `numerically_valid` and `validation` stay as
columns, so evaluation and promotion see the same verdict generation recorded. A row
`generate` already suppressed publishes the same way. Null is undecided, not wrong: it
stays a measurement. Every entrance -- `generate`, `train`, `uhd_gen.dataset`,
`import-immediate`, `evaluate`, `promote` -- reads the verdict through one helper,
`uhd_gen/correctness.py`, so none of them can disagree about which rows it covers.

`train` drops a row that carries no measurement in either spelling -- the flag, a
non-empty `error`, or a target that is not a finite number -- and a row checked
numerically wrong whatever it carries, and logs how many went by each. The failed rows
stay in the dataset, because a candidate that could not run is information about feature
space and §8.3 keeps it; they are excluded at the fit, exactly as `evaluate` excludes
them from the oracle.

**A graph is identified by its content.** A collected row's `benchmark` is the graph's
content key, which `hipdnn_bench` reports as `graph_key` and `hipdnn_corpus_gen` records
as the manifest's `benchmark`: it ignores the graph's name and id, so one graph is one key
however many names it was written under, and a training set holds each measurement of it
once.

**Identity columns are read as text on every route.** `benchmark`, `device`, `graph_id`,
`graph_key` and `device_id` name something; nothing computes with them. Left to inference a device
called `0007` becomes the integer 7 from one format and the string `"0007"` from the
other, and one problem becomes two.

Whichever form it arrives in, the corpus must carry:
- Feature columns (problem dimensions, kernel config, device properties)
- Target column (typically TFLOPS or time)

The §11.2 label rule is applied to all three alike: a `--calibrated` model must be
trained with `--timing-statistic avgTimeMs`, and the published dataset earns no
exemption from it.

Example CSV:
```csv
q.M,q.N,q.K,kernel.tile_m,kernel.tile_n,kernel.tile_k,device.cu_count,tflops
1024,1024,1024,128,128,32,120,50.5
2048,2048,2048,256,128,32,120,75.2
...
```

### Inline computed features and device coverage

Pass `--feature-signature features.json` instead of `--features`:

```json
[
  "$kernel.tile_m",
  "$device.cu_count",
  {"ceil_div": ["$q.dims[2]", "$kernel.tile_m"]}
]
```

Build `hipdnn_uhd_features`. Training and runtime use the same descriptor expression
language (the kernel ingestor's `jsonexpr`), and the tool also owns `features_hash`: RFC 0019 §6.3
gives that digest one definition, `FeatureExtractor::computeHash`, which the tool
asks for rather than reimplements. So the binary is needed for every training run,
not only for signatures containing expressions, and a run that cannot find it fails
naming what to supply instead of stamping a digest nothing verified. Expressions and
categorical vocabularies are part of the feature hash; there is no separate named
`derived` block.

Every evaluator response also carries `feature_semantics_revision`, the build's
`FEATURE_SEMANTICS_REVISION` (`hipdnn_plugin_sdk/heuristics/FeatureSemantics.hpp`): what the
values behind published feature names *mean*. `features_hash` fingerprints which names a
model reads, not how the C++ computes them, so a change to a FLOP or byte convention, an
operand encoding or a feature name bumps this revision instead. `train` records the
evaluator's revision in `trained_against.feature_semantics_revision`; `promote` and
`evaluate` refuse a model whose recorded revision differs from their evaluator's, naming
both; and the loader refuses it at bind time for every role, logging both revisions (an
opaque engine's declared `predict_engine` model reports `UNAVAILABLE` with that reason, and a
UED role-mapped model is disabled like any other provenance refusal, the engine keeping its
declared-order fallback). A document recording no revision — every model trained before it
existed — is revision 1, and so is an evaluator whose responses carry none. Only models with a
`features_signature` are subject to it: a
signature-less ranker reads no published feature.

**Re-stamping across a revision.** A bump expires every model, including those whose inputs
it did not change. `restamp` rebinds such a model to the new revision instead of a retrain,
with proof its inputs held; see [Re-stamping a model](#re-stamping-a-model). The runtime rule
stays exact equality.

An explicit computed expression using a device field that never varied in the
training corpus is rejected. Automatic feature proposals omit such expressions
and retain the raw device field — which training then drops on the same evidence,
by the variance rule above, naming it with its value. `device_coverage` in
`train_manifest.json` records the observed values of every device field either way.

Automatic feature proposals never read a tensor identifier's value. A published name ending
in `.uid`, such as the `<engine>.bias.uid` a matcher binds so dispatch finds the tensor's
buffer, labels the tensor and says nothing about the problem, and a corpus fixes it, so a
model reading the number would score the corpus's label. The proposal reads it as a presence
flag instead, `{"!=": ["$<engine>.bias.uid", -1]}`. The attention packs of the
hip-kernel-provider (Flydsl SDPA, the gfx942 and gfx950 dense and unified attention) bind an
absent optional tensor's uid as -1, so the flag is the matcher's own test and any other
value, 0 included, is a bound tensor. Not every matcher does: `gfx1151_wmma_attention` binds
`lse.uid` as the output's uid when stats are off (its `write_lse` says whether they are on)
and leaves `scale.uid`, `bias.uid`, `sink.uid`, `q_offset.uid`, `page_table.uid` and
`seq_len_*.uid` unbound when the tensor is absent, and `flydsl_rmsnorm` leaves `inv_rms.uid`
unbound outside a training graph. A column some rows leave unbound enters a proposal only if
it is one of hipDNN's optional features, which an engine's namespace never is, so such a
column is left out of the proposal without an `omitted_proposals` entry. The uid of an
optional operand of a graph node (`graph.nodes[<i>].<operand>.uid`) is one of those features,
and the flag reads it through its default,
`{"!=": [{"value_or_default": ["$graph.nodes[0].bias.uid", -1]}, -1]}`, which is 0 on a row
that leaves it unbound; it is still the presence flag and never a read of the uid's value.
`generation_manifest.json` lists each identifier read as a flag under `omitted_proposals`
with `reason: tensor_identifier` and the flag read instead; with `--feature-search` the entry
names the flag only when the recipe the search chose reads it. An authored recipe is taken
as written.

A value a row does not publish is **absent**, never zero and never NaN: a conv-fwd row
has no `dy`, and pandas fills that hole with NaN, which `evaluate_feature_rows` turns back
into JSON `null` before the evaluator sees it (a column no row publishes goes over as
`null` too). The evaluator treats `null` as unbound, exactly like the runtime: a bare
`$graph.nodes[0].dy.dims[0]` makes that row unscorable, while
`{"value_or_default": ["$graph.nodes[0].dy.dims[0]", 0]}` or `present` state what an
absent input means. Aggregates follow the same rule: "no node of this type" may sum to 0,
but "work unknown" stays absent and is never silently 0. Whether a signature is usable on
a corpus is therefore the evaluator's answer over the published feature maps
(`check_signature_evaluates`), not a check that every referenced name is published.

### Optional features are read through a default

Some published features are absent on perfectly valid graphs: an optional attribute the graph
leaves unset (SDPA's `attn_scale_value`, `dropout_probability`, `left_bound`, ...), a field of
an optional tensor it does not carry (`attn_mask`, `seq_len_q`, ...), an element of a vector
attribute the node is too low-rank to have (`dilation[1]` of a 1-D convolution), and the work
features where hipDNN cannot count the work. A model reading one bare cannot score such a
graph (RFC 0019 §6.7, absent is not zero, and §6.8 item 9). hipDNN lists them, from the schemas' optional fields:
`hipdnn_uhd_features --optional-features` prints the list, and `--lint` reports the
references of a signature that read one unguarded. A name does not say its node's type, so
each node is taken to be any type having every operand the signature reads at it.

- `train` reads every such reference through `value_or_default`, with the default
  `uhd_gen/optional.py` holds: the API's meaning of "unset" (1.0 for the SDPA scale, 0 for the
  dropout probability, 1/sqrt(K) for the GDN/KDA scale, the last axis of the input for a
  BlockScaleQuantize `axis`, the float maximum for a ReLU upper clip, ...) or, where unset has
  no number, a marker: -1 (an omitted tensor's fields, an unset uid or sequence length, unknown
  work, an engine-config constraint the config does not pin). A row without the feature trains
  on the value the runtime will read. A test fails when hipDNN gains an optional attribute
  the table does not cover.
- `generate`'s automatic selection keeps a column some rows leave unbound when it is one of
  those features; any other gap (a rank some rows' tensor lacks) still leaves the column out.
  `--feature-search` (below) reads each such column through `value_or_default` itself, with
  the same default.
- In a `tflops` model the work features may stay bare: where the work is unknown, throughput
  is too, and reporting nothing there is the right answer.
- `promote` refuses a model that reads one unguarded, and `hipdnn_validate_descriptors`
  warns about one.

A model trained before this is migrated without retraining:

```bash
python -m uhd_gen rewrite-signature <tree>/.../heuristic.uhd.json ... [--role ROLE] [--dry-run]
    [--feature-evaluator PATH] [--report FILE] [--proof-rows N] [--seed N]
```

`--role` names the role each model is bound to (default: the role directory in its path;
a path that names none needs it), `--feature-evaluator` is as for `train`, `--report FILE`
also writes the JSON report to a file, `--proof-rows N` (default 64) and `--seed N` set the
random rows the proof uses, and `--dry-run` proves and reports without writing. The JSON
report goes to stdout, one entry per descriptor, and the exit status is 1 if any descriptor
fails.

It wraps each unguarded reference, restates `features_hash`, the hash the artifact embeds
(`tree_data`, `linear_data` and `mlp_data`; the trees, weights and every other value are
unchanged, which it checks) and the artifact digest the adapter records (`<adapter>.hash`),
after proving through the evaluator that the features are identical on rows binding every
reference of the old and the rewritten signature and that a row lacking each wrapped one is
now scorable. The artifact and then the descriptor are written through temporary files and
`os.replace`, after the staged artifact passes the loader's checks. An adapter whose artifact
embeds the hash but that has no rule (`table`) is refused: retrain it.
A recipe found by `--feature-search` before its optional reads were guarded is rewritten the
same way, into the form the search writes now: a bare optional column becomes
`value_or_default` of it wherever it appears in an expression, and a bare uid presence flag
becomes the guarded flag; a recipe the search wrote now is `already_safe`.

The proof covers only graphs the old model could already score. Graphs that become scorable
(those lacking a wrapped feature) are outside what the old model trained on: they reach it
with the default or the marker, which no training row held, and go down whichever branches
that value selects. A model whose training rows always bound the feature has learnt nothing
about such graphs, so before promoting a rewritten model, `evaluate` it on rows that lack the
feature (for example a corpus with the optional `form`s), or retrain it on a corpus that
includes them.

A ranker's model hash and features hash are inputs to its engine's selector revision, so
rewriting a `sort_kernel_catalog` model changes it, and the `predict_engine` models recording
the old one are unavailable until they are restamped or retrained. The report's
`selector_revision` says whether the rewrite changes it (`changes`) and names the
`predict_engine` models installed beside the ranker
(`l1_models_to_restamp_or_retrain`).

### Re-stamping a model

The loader refuses a model whose recorded revisions are not the build's exactly: an L1 model
whose `trained_against.selector_revision` is not its engine's selector revision, and any model
with a `features_signature` whose `trained_against.feature_semantics_revision` (absent: 1) is
not the build's `FEATURE_SEMANTICS_REVISION`. Every edit to an engine's selector inputs, and
every feature semantics bump, therefore expires models, including after edits that cannot move
a prediction. `restamp` rebinds such a model instead of a retrain, and only with proof:

```bash
python -m uhd_gen restamp <model .uhd.json> \
    [--selector-before <document at the model's revision> \
     --selector-after <document of this build>] \
    [--semantics-to REVISION] \
    [--rows-before <corpus at the old revision> --rows-after <corpus at the new one>] \
    [--arch ARCH] [--max-median-change 0.03] [--outlier-change 0.10] \
    [--max-outlier-fraction 0.05] [--min-graphs 30] [--feature-evaluator PATH] \
    [--force --reason TEXT] [--report FILE] [--write]
```

It judges two axes, each a revision member:

- **Selector** (`selector_revision`), when both selector documents are given; the model must
  be an L1 `predict_engine` model.
- **Feature semantics** (`feature_semantics_revision`), when the model has a
  `features_signature` and records another revision than `--semantics-to` (default: this
  uhd_gen's newest, which follows `FeatureSemantics.hpp`).

Every axis that moved is judged before anything is written, and the model is written once,
only when all of them pass: it is never half re-stamped. When no axis moved, the model is
already current and nothing is written. `--rows-before`/`--rows-after` and `--min-graphs`
serve both proofs that need rows: an engine's L1 corpora for selector parity, the model's
graphs for feature identity.

#### The selector axis

The selector documents come from the build. For an engine built from a UED (FlyDSL, rocKE,
any kernel-ingestor engine) the hip-kernel-provider census writes
engineSelectorDocument() as `<build>/selector_revisions/<engine>.<arch>.selector.json`, and
the tool recomputes the revision from it; run the census on the commit the model was trained
at (or on the branch's base) for `--selector-before`. A native engine whose revision digests
its own sources writes a dump of them (ASM SDPA:
`<build>/selector_revisions/ASM_SDPA_ENGINE.selector.json`). `--selector-before` must hash to
the revision the model records.

Every difference between the documents is judged, and only these rules vouch for one:

| Kind | Rule | Covers |
|---|---|---|
| `generic-untuned-v1` (UED engines) | `toc-key-moved` | a kernel's or launch's TOC key changed while the code identity the document records for it (`identity`, or a non-empty `sha256`) held |
| | `dispatch-renamed` | a kernel kept its pack and its dispatch function while the dispatch entry's id changed; dispatch table entries added, removed or renamed |
| | `pack-listing` | a pack added or removed; each kernel moved in or out of it is judged, and refused, on its own |
| `hkp-source-digest-v1` (native) | `measured-parity` | a host source changed (not a `.co`, `.csv`, `.hip`, `kernels/` or `codegen.py` input), and the engine's own L1 corpora at the two revisions, each collected at its revision over the same graphs, agree per graph: median `\|ln(after/before)\|` of the label <= 0.03, at most 5% of graphs over 0.10, at least 30 graphs, and no graph newly served (a newly declined one is allowed and counted) |

Anything else is refused: a rebuilt code object, a priority, metadata, symbol or architecture
change, a kernel or launch added or removed, a kernel moved to another pack (a pack owns the
matchers that decide which graphs its kernels serve, which the document does not record), an
embedded-source kernel's `source_file` (the document records no digest of that source), a TOC
key whose code the document does not pin, another dispatch function, a ranker, knob, matcher
or descriptor change, a slot change, and any input the tool has no rule for. A
refusal prints each change grouped by kind, with why it can move what the model measured and
examples, then what to do instead, in this order:

1. **Retrain** (the default): collect at the new revision and train a new L1; a changed L2
   is trained first.
2. **Edit the restamp tool**: when the two documents alone prove a refused change harmless,
   add the rule to `restamp.py` with a test that also refuses the unsafe form of the change.
3. **Edit the revision hashing**: when an input never affects which kernel runs, how it is
   launched or how fast, stop hashing it (engineSelectorDocument() in the plugin SDK's
   `MakeEngine.hpp`, or the native engine's input list); every engine of that kind then
   moves once.
4. **Force**: when the judgment rests on something neither document shows and you will own
   it in review, re-stamp with
   `python -m uhd_gen restamp <model> ... --force --reason "<why>" --write` (see below); the
   printed step names the full command and both documents to attach to the pull request.
   When force itself is refused (`breaks`), the only remedies are retraining or fixing the
   engine (its descriptor revision, or the withdrawn knob).

#### The feature semantics axis

`REVISION_CHANGES` in `restamp_semantics.py` lists, for each revision of
`FeatureSemantics.hpp`, the published features whose values it may have changed (revision 2:
`graph.flops`, `graph.nodes[i].flops`, `graph.flops_by_type.SdpaBackwardAttributes` and
`.ResampleBwdAttributes`, `graph.logical_bytes`, `graph.arithmetic_intensity`). A model reads
such a feature through its `features_signature` or its label: a `tflops` label is
`graph.flops` over time.

The proof is `unread` when the model reads none of them; it needs no rows. Otherwise it is
`measured-identity`: an operator's attestation over the corpora they supply, not a proof
over the model's training graphs (the tool records each corpus's row revisions, not the
corpora themselves, and does not check that they cover what the model was trained on). A
published feature is a function of the graph alone, so two corpora of
the model's graphs (any collection or dataset rows, each with a `features` map, as an object
or JSON text, or flattened columns), collected by a build at each revision, must publish
every changed feature the model reads identically (relative 1e-12, absent on both sides
counting as equal). Only a shared graph that publishes at least one of them, on either side,
is evidence: at least `--min-graphs` (at least 1) such graphs are needed, and each changed
feature the model reads must be published on one of them, so rows that publish nothing the
model reads prove nothing. An engine whose graphs never hold what the revision changed (an
RMSNorm or a dense SDPA forward engine under revision 2) passes; one whose values moved is
refused, naming a graph, and must be retrained. A revision step `REVISION_CHANGES` does not
describe is refused rather than assumed harmless, and a model is never re-stamped backwards.
The identity summary records the revisions each corpus's bindings name (`revisions`), and a
warning names rows not collected at the revision the proof assumes; it does not refuse on
them.

#### `--force --reason`

The last resort before retraining, for a refusal the operator judges harmless for the model:
`python -m uhd_gen restamp <model> ... --force --reason "<why>" --write` re-stamps what is not
proven harmless (a change no rule covers, failed or missing parity, a moved feature value, too
few graphs, missing rows, an undescribed revision step) when the model still loads, recording
`proof: "forced"`, the reason and what was not proven in `x-restamps`, so it runs again until
it is retrained; its estimates may not hold for this build. `--reason` is required. It never
overrides an input error (a model that is not L1 for the selector axis, no recorded selector
revision, documents of another engine or UED, a `--selector-before` at another revision, a
backwards semantics target, unreadable files), and it refuses, writing nothing, when the
stamped model would still not load or its engine withdrew a dial:

- the selector axis's after document is a UED engine's, and the model's `trained_against`,
  at the new selector revision, fails the loader's provenance check against that document's
  UED, KMD(s) and UMDs (a breaking descriptor revision);
- the after document lacks a knob the before document has, engine-wide or in a slot of the
  same name (a knob removed or renamed is breaking, RFC 0019 §8.1, whether or not the UED
  revision was bumped); an added knob is additive and does not block;
- the model's `features_signature` (and `categorical_encoding`) does not hash to its
  `features_hash` under the build's evaluator (`--feature-evaluator`, found as for `train`
  otherwise; force is refused when none is found);
- a forced feature semantics target is not the revision that evaluator computes (the check
  `promote` and the loader make).

The text report then says first that the model was re-stamped without proof, the reason,
what was not proven, and to retrain.

#### What is written

A pass sets each moved revision and appends one entry per axis to
`trained_against["x-restamps"]`, which the loader, `hkp_pack` and uhd_gen's provenance checks
ignore: `{member: "selector_revision", from, to, proof, changes[, parity]}` and
`{member: "feature_semantics_revision", from, to, proof, compared[, identity]}`. A forced axis
records `proof: "forced"`, its `reason` and `unproven` (what was not proven) beside them; a
forced semantics axis that measured nothing lists the changed features the model reads as
`reads` instead of `compared`.
Without `--write` it only judges. A `train_manifest.json` beside the model that records this
model (`uhd_id`) and its provenance takes the new `trained_against` too (and `uhd_sha256`
when it hashed the model as it was), so `promote` still accepts the pair.
`--report` writes the verdict as
`uhd_gen.restamp_report/3` (the selector axis's fields at the top level, the semantics axis
under `semantics`, and `forced`, `reason`, `unproven`, `breaks`, `problems`), and the exit
status is 1 on a refusal. The runtime rule is unchanged: the loaded model must match the
build's revisions exactly.

### Feature exclusions, `feature-search`, and overriding

**Exclusions.** A proposal (and a search) never reads these published columns, because a model
that does learns the corpus rather than the cost; each is listed in `omitted_proposals` with its
`reason`:

| Reason | Columns |
|---|---|
| `positional_tensor` | `graph.tensors[<i>].*`: positional copies of a node's tensor roles, which are role-ambiguous (the node-role columns stay) |
| `derived_numel` | names ending `.numel`: the product of the published dims |
| `caller_value` | `graph.nodes[<i>].attn_scale_value` and a matcher's `<namespace>.scale`, `.sm_scale` or `.softmax_scale`, each also with a `_bits` or `_value` suffix (not `scale_source`, a mode, nor a tensor of the scale such as `scale.uid`): caller-chosen multipliers, often `1/sqrt(head_dim)`, so a second head_dim to a model |
| `board_identity` | `device.total_global_mem`: varies only between the pooled boards |

Strides, `dropout_p`/`dropout_probability` and `virtual` are kept. An authored recipe
(`--features`, `--feature-signature`) is never filtered.

**Search.** `generate --feature-search` searches what to add to the proposal on the training
rows (never the evaluation slice), and keeps the proposal unless the addition wins on graphs
the selection never saw. It is scored for one metric's label and for the `--adapter` model, and
every metric of the run shares the recipe it finds, so it takes one `--metric` and `--adapter
tree_data` or `mlp_data` (not `linear_data`, which fits a per-problem slowdown the search does
not score). `generate` and `feature-search` take the same `--adapter`, `--max-candidates`,
`--num-boost-round`, `--early-stopping` and `--seed` spellings. The same search runs on any
rows, to read what it chooses:

```bash
python -m uhd_gen feature-search --input train.csv --target tflops \
    --descriptor-tree ./descriptors --engine hipkernel:my_engine --knobs block_m block_n \
    --output-dir ./search
```

The **baseline** is the recipe the run would use without the search: `generate`'s proposal
(dimension-to-tile pairs from `--dim-tile` included), or for `feature-search` every published
column past the exclusion rules plus the presence flags (`--baseline recipe.json` names another).
The search never removes a baseline feature, and scores the baseline as `train` reads it: every
optional feature a valid graph may leave unbound through its default (for `generate`, as the
run's metric decides; `feature-search` guards them all), so rows that leave one unbound are
scored, not refused. Under `generate`, `omitted_proposals` lists the proposal's omissions (with
`--dim-tile`, a grid divided by a `$device.cu_count` that does not vary included): the search
reads no column the proposal does not, and the recipe keeps every proposal entry.

The **candidates** it may add are `jsonexpr` expressions over the published columns every row
binds and the optional features (see "Optional features are read through a default") some rows
leave unbound (constant columns drop out, and an expression offered twice is one candidate;
columns that merely have equal values on the rows are all kept and listed under
`candidates.equal_candidates`). The rows that leave an optional column unbound stay in and take
the column's default: every candidate over it reads it as `{"value_or_default": ["$<name>",
<default>]}`, so the recipe passes the optional-read lint `train` and `promote` apply (which
optional names need the guard follows the run's metric, as `hipdnn_uhd_features --lint`
decides; `uhd_gen feature-search`, which names no metric, guards them all). The fill
`d / (ceil_div(d, m) * m)` of an optional dim is read as 1 where the dim is unbound. An optional
column that holds strings cannot take a default, so no candidate reads it (standalone
`feature-search` lists it under `exclusions` with the reason `optional_categorical`). The
templates are: padding (`ceil_div(d, m) * m`,
`d / (ceil_div(d, m) * m)`, `d % m`, for m in 8..128), ratios of dims of different tensor roles,
stride order (`{">": ["$q.strides[1]", "$q.strides[2]"]}`, for each adjacent pair before a
tensor's innermost stride), grid counts (`ceil_div(d, t)` of one non-innermost axis times the
extents of the tensor's other non-innermost axes, `t` one of the catalog's tile-like integer
fields, `block_*` or `tile_*`, else 64 and 128; also divided by `$device.cu_count` when that
varies), tiers (`d` rounded up to each catalog field's values, given `--catalog-values
file.json` or the KDP kernels of `--descriptor-tree`, which `generate` always reads) and, for a
catalog ranker, **tiles**: a problem extent against a kernel field the recipe may read (an
integer field of at least 1 with two or more values above 1, such as `bm`): the tile count
`ceil_div(e, $kernel.bm)` and the fill `e / (ceil_div(e, $kernel.bm) * $kernel.bm)`, where an
extent `e` is a tensor dim or a tensor's product of all its dims but one (a convolution's GEMM
view). These order one problem's configurations, which the raw dims and fields give a tree only
as a sawtooth. `generate` offers the shipping UED's knobs; `feature-search --knobs` names them
(none by default). More than `--max-candidates` (2000) candidates are refused, not sampled.

The **score** is the loss the shipped model is judged by: for a catalog ranker the mean top-1
regret within each problem (a graph on a device, the row ranked first by the prediction as
`evaluate` ranks it), for an engine estimate (and `feature-search --loss relative_error`) the
mean absolute relative error of the predicted metric. Every model fits the log of the target,
and losses are averaged per graph, so a graph measured on two boards counts once. The training
graphs are dealt into 5 folds by `--seed`; fold 4 is the **gate** and takes no part in the
selection. A gain has a standard error only over at least two graphs the loss scores (for a
catalog ranker, a graph with a problem of two rows), so with fewer in the selection folds or
in the gate fold (a search over 5 to 9 graphs has one gate graph) the recipe is the baseline,
the decision says which, and the report records `scored_graphs`:

1. One LightGBM fit (`train`'s parameters) on folds 0-3 with the baseline and every candidate
   ranks the candidates by gain; those with none are dropped. For a
   catalog ranker the fit reads the label less its problem's mean, so the ranking follows what
   orders one problem's configurations rather than what tells big problems from small ones.
2. Cross-validation over folds 0-3 scores the baseline and the baseline plus the top 4, 8, 16,
   32, 64 and 128 of the ranking. The best prefix goes on only if its gain over the baseline
   exceeds one standard error (over graphs, paired).
3. The `--adapter` model (LightGBM, or the MLP ensemble the run trains, with its
   `--mlp-hidden/--mlp-epochs/--mlp-max-rows/--mlp-members`: one network's seed moves the
   regret about as much as a recipe does) is fitted on folds 0-3 with the baseline and with that
   prefix, and both are scored on the gate fold; this is repeated with a second seed. The prefix
   is added only if, with each recipe's per-graph losses averaged over the two refits, it beats
   the baseline by more than two standard errors, and each refit gains by more than one of its
   own standard errors (the standard error over graphs holds a fit fixed, and an MLP's early stop
   moves every graph at once: one refit can carry the whole average); otherwise the recipe is the
   baseline.

A search therefore never ships a recipe that scored worse than the baseline on its own gate.
Every added entry is checked against `hipdnn_uhd_features` on every row before it is written,
and the same rows and seed give the same recipe. Folds hold whole graphs: by default a graph is
its `benchmark`; `feature-search --group-by` names the columns that together identify one.

Every LightGBM fit (the ranking, cross-validation and a `tree_data` gate) runs at most
`--num-boost-round` rounds and stops early. It holds out a seeded 15% of its training graphs,
whole, as the MLP holds out its own; it stops once its RMSE there has not fallen for
`--early-stopping` rounds (50 by default, as `train`; 0 or less keeps every round, as it does for
`train`, and the fit then reads every row), and it predicts with its best round. A search's cost
therefore follows the rounds a fit needs, not `--num-boost-round`. Under
`generate --feature-search` both options bound the search's LightGBM fits whatever the
`--adapter`.

The output directory (`feature_search/` beside the model for `generate`, whose
`generation_manifest.json` records a summary under `feature_search`: the report's `schema`
(`uhd_gen.feature_search/2`), the decision, the selected prefix, the gate and the features
added) holds `recipe.json`, a features-signature array; `feature_search_report.json`, with the
candidate counts per template, the exclusions, the gain ranking, every ladder step's
cross-validated loss, gain and standard error, the gate's losses, gain and standard error and
whether a refit's own gain vetoed an averaged gain that passed (`gate.refit_veto`), a summary of
the LightGBM fits' best rounds (`model.trees`: how many fits, and the least, median and most),
and the decision; and a Markdown summary.

**Overriding.** `--features` or `--feature-signature` is taken as written and skips the
search. To choose a subset of what the search found, edit `recipe.json` and pass it back as
`--feature-signature recipe.json`. `--feature-search` together with either is an error.

### Reproducible generation

`python -m uhd_gen generate --help` describes the combined workflow. It accepts
graph files or corpus directories, enumerates matched candidates through
`hipdnn_bench enumerate`, checks identities and knob tuples during timing, then
trains, evaluates a held-out problem/device split, and promotes.
`--no-promote` validates installation without changing the shipping tree.

`--metric` names the ranking metrics to train (`tflops`, `time`; repeatable or
space-separated; default `tflops`). One run emits **one UHD per metric** (RFC 0019
§13.4): with a single metric the model lands in `model/` exactly as before; with several,
each lands in `model_<metric>/`, is evaluated on its own, and is promoted in turn — each
promotion adds its UHD to the arch's role list and replaces only that metric's entry.
The catalog sweep is timed once and feeds every metric. `--uhd-id METRIC=UUID`
(repeatable) names a metric's UHD id; a bare UUID names the UHD of a single-metric run
and is refused when more than one metric is requested. An engine with no UED (MIOpen,
AITER) reads only the ids its provider declares per metric, and its description reports
the one for the requested metric as `binding.uhd_id`: `generate` trains and promotes
under that id, refuses a `--uhd-id` that contradicts it, and — when the engine reports
none and no `--uhd-id` names one — stops after the first graph rather than minting an id
the engine would never read. `generation_manifest.json` (`uhd_gen.generation/2`) records
a `models` entry per UHD with its metric, id, directory, corpus and the exact
train/evaluate commands.

A catalog ranker is fitted only on axes the **shipping** UED admits. Collection exposes
every KMD field so every catalog entry is reachable, but `generate` offers `$kernel.*`
features only for the shipping UED's knobs. A field the matcher binds from the graph
(dtype, head counts, causal, ...) is read from its problem-side twin column instead.
`generation_manifest.json`'s `withheld_kernel_fields` lists every KMD field that was not
offered, with the reason (`graph_bound` and the column to read instead, or
`not_a_shipping_knob`). An authored `--feature-signature`/`--features` that reads any other
kernel field is refused before training.

`--graphs` takes both serialized forms: hand-written or exported `*.json`, and the
binary FlatBuffers `hipdnn_corpus_gen` writes as `graphs/<operation>_<n>.fb`, so a
generated corpus composes with `generate` directly. A `hipdnn_corpus_gen` root (or its
`manifest.json` itself) is read through the manifest's `graphs[].file` list — the
manifest is never collected as a graph, and a listed file that is missing is an error;
any other directory is searched recursively, skipping `manifest.json`. Form is decided
by content rather than extension, the same way `hipdnn_bench` decides it, so a renamed
file still loads. An ID-less JSON graph is given a reproducible UUID5 of its canonical
content; a serialized graph already carries its own id and the bench preserves it, so
nothing is injected there.

**One bad graph costs that graph, not the run.** A graph whose collection fails (the
bench crashes, runs past `--bench-timeout` seconds (default 3600; the run is killed), or its
response fails validation) is skipped for every device and metric
and recorded with its error under `failed_graphs` in `generation_manifest.json`. Up to
`--max-graph-failures` of the graphs (a fraction, default `0.05`) may fail; more fails
the run and lists them, since failures that common are systematic, not incidental. The
measurements of the graphs that did collect are not lost: the run writes them as a
collection (`collection_manifest.json`, with every failure under `failed_graphs`) in the
staging directory it reports, publishes no output directory and trains nothing. After
investigating the failures, `python -m uhd_gen.dataset add --collection <staging-directory>`
converts that collection, and `generate --dataset` trains on it without measuring again.

Collection times **one invocation per graph**: `hipdnn_bench enumerate` decides the
candidate set, then a single `hipdnn_bench --sweep --json` times every candidate in
that set, in one process. Plugin load, graph build and kernel compilation are paid
once per graph instead of once per row, which is most of the wall time on kernels
that run in well under a millisecond. Collection pins restrict which candidates are
enrolled; they are never combined with a candidate's own settings, so one enrolled
tuple still times exactly one candidate. The sweep must return exactly the
enumerated candidates — a subset is silent data loss and fails the run.

The trade is crash granularity: a candidate that fails to build or run is reported
as an unsuccessful result and still reaches the corpus, but a candidate that crashes
the process costs its graph's remaining rows rather than only its own.

Each candidate is timed with STANDARD autotune; an internal exhaustive sweep must
not substitute a different kernel. Providers that do not implement enumeration
report unsupported, not an empty catalog. `is_valid` keeps its timing-based meaning
— "a measurement was obtained" — and `numerically_valid` carries the separate
per-candidate correctness verdict beside it.

Every collected row carries §8.3's envelope, `stddevMs` and `iters` included, so
`evaluate`'s noise band works on a generated corpus rather than being inert on it.

**A failure never destroys the measurements.** Collection is the expensive half of a
run, and §8.7 is explicit that measurements outlive the strategy that requested them,
so a failure anywhere after collection — training, evaluation, an empty holdout,
installation validation — leaves the staging directory in place and names it in the
error. It is only consumed by the rename into `--output-dir` that a successful run
performs, so nothing accumulates from runs that worked. Delete a reported stage once
you no longer need what it measured.

**What the catalog model is scored in.** Each metric fixes its label (RFC 0019 §13.4):
`tflops` is `graph.flops / (avgTimeMs * 1e9)`, derived per candidate from the engine's
published `graph.flops`; `time` is `avgTimeMs` itself. Either is trained as
`sort_kernel_catalog` with `score.calibrated: true` and the metric's objective (`max`,
`min`) — `avgTimeMs` because RFC 0019.13 §11.2 pins a calibrated score to the mean. That
is what gives the role the cross-engine standing RFC 0019 §11.1 describes, and with it
§11.2's `B only` ranking row. When no `--metric` was given and the engine publishes no
work count, it falls back to `robustMeanMs`/`min`/uncalibrated with **no** `score.metric`
— the engine's metric-less default ranker, which is legal (§2.5, §15.1), ranks this
engine's own catalog just as well, and warns that the score is no longer comparable with
another engine's; the thorough policy then falls back to the engine's L1 prediction. An
explicitly requested `--metric tflops` without a work count fails instead. `mlp_data` has no
such fallback: a catalog `generate --adapter mlp_data` must pass `--metric`
([below](#the-mlp_data-adapter)).

`generate` takes the work count from the engine's own published `graph.flops`, which is
the effective count the runtime computed for the graph it just ran. A corpus that was
collected as CSV and published by `uhd_gen.dataset` instead carries `tflops` and `gbs`
derived from the `<root>.flops` and `<root>.bytes` that same engine logged beside the
problem, and the row's own `avgTimeMs` -- the statistic a calibrated label is defined on,
in both paths. Both take the count from the engine and differ only in which of its
outputs they read. `--resolve-duplicates` keys a problem on its shape, graph and device
together, so one shape measured on two boards stays two problems. Every row must carry
the ordering column: an undated row is neither older nor newer than another, so it is
refused rather than silently dropped.

### Regenerating a shipped model

On a GPU of the target architecture, with the provider built and its descriptors staged:

```bash
cd projects/hipdnn/tools
PLUGINS=<build>/lib/hipdnn_plugins/engines

# 1. A corpus for the engine: every candidate problem is offered to it, so the corpus is
#    what that engine serves. Deterministic from the seed and the in-tree inputs. The
#    operation declarations are the ones installed beside the tool (--operations overrides).
<build>/bin/hipdnn_corpus_gen --operation sdpa_fwd \
    --plugin-dir $PLUGINS --engine-name <engine> --output corpus --count 1000 --seed 0

# 2. L2 (catalog ranker), then L1 (engine estimate). L2 goes first because an immediate
#    run executes whatever the installed catalog ranker picks, so L1's labels then
#    describe the selector that ships. An engine with no catalog to rank takes L1 alone.
COMMON="--graphs corpus --descriptor-tree <tree> --engine <engine> --engine-id <id> \
    --bench <build>/bin/hipdnn_bench --plugin-dir $PLUGINS \
    --feature-evaluator <build>/bin/hipdnn_uhd_features --metric tflops time --arch <arch>"
python -m uhd_gen generate $COMMON --role sort_kernel_catalog --output-dir out/l2
python -m uhd_gen generate $COMMON --role predict_engine --output-dir out/l1
```

`--engine-id` is the id `hipdnn_list_engines` reports for the engine. `generate` promotes
into `--descriptor-tree`; `promote` installs a kept model (`out/l1/model_<metric>/`) into
the source tree, run with `--dry-run` first. `python -m uhd_gen.compare_engines` joins
several engines' L1 `corpus*.csv` on the corpus manifest's `benchmark` ids and reports,
per ranking metric, coverage and per-regime winners over the graphs more than one engine
serves on the same device: an engine's measurements of one graph on two kinds of GPU are two
problems, never merged into one best. A row counts only toward the metric its `binding.metric` was collected under, so a
label may name both of an engine's corpora (`MIOpen=corpus_tflops.csv`,
`MIOpen=corpus_time.csv`). `reproduce/score_predictions.py` scores a bake-off: given each
engine's `predict_engine` answer per graph and the same engines' L1 corpora, it reports, per
ranking metric and regime, how often the engine predicted best is the one measured best, and
the regret of the pick when it is not. `--tuned ENGINE=l2/corpus.csv` adds an engine's L2
sweep over the same corpus, for the regret against full tuning; an engine measured but never
predicted has no model, and the report says what the heuristic loses for want of one. It reads
measurements through `correctness.measured_rows`, like training, and scores one kind of GPU.
The UHD pipeline's `trigger_uhd_bakeoff` runs it from the image's checkout, so an image built
from this tree can score a bake-off.

### Engine-level immediate predictions

`predict_engine` trains an engine's **normal untuned performance**, not the best
configuration found by a sweep. Collection builds only that engine's plan with
`global.benchmarking=0`, and `generate` runs the bench with `HIPDNN_FORCE_BENCHMARKING=0` so
an inherited override cannot turn the search back on; it warms the plan up and measures
ordinary execution with HIP events.
It does not enumerate configurations or invoke autotune. Every bench run, of either role,
starts from an empty `HIPDNN_CACHE_DIR` of its own: a benchmark winner record outranks the
engine's own pick, and neither the caller's nor one an earlier run left may decide a label.
Full-graph work and elapsed time determine the TFLOPS label; unsupported work
accounting is not replaced with a guessed label. Only a `tflops` collection needs
`graph.flops`: a `time` collection over graphs whose provider publishes no FLOP count is
complete, and its rows carry no `tflops`.

The `tflops` label is `graph.flops / (avgTimeMs * 1e9)`; the `time` label is `avgTimeMs`.
RFC 0019.13 §11.2 requires a UHD declaring `calibrated: true` to train on
`avgTimeMs`, and §10.6.2 repeats it for this role specifically; L1 always declares it, so
the mean is the label and never the minimum or the robust mean. `robustMeanMs` stays on
every corpus row as §8.5's informational statistic, alongside `stddevMs` and `iters`.
Which statistic produced the label is recorded as `timing_statistic` in
`train_manifest.json`, because §11.2 refuses cross-engine comparison between models
trained on different ones.

The engine picks its kernel at plan build with its ranker for the request's metric
(RFC 0019 §11.4), so an immediate measurement belongs to one metric: collection passes
`--ranking-metric <metric>` and checks the response names it, and a multi-metric L1 run
collects once per metric into `corpus_<metric>.json`. Every row's `binding.metric` names
the metric it was described under; normalization refuses a row without one, and `train`
and `evaluate` refuse rows whose metric (or selector revision) differs from the model's,
naming both.

An immediate row keeps its `numerically_valid` verdict and `validation` reason through
import and readback. A pick checked wrong (`false`) keeps its row with every timing and
derived label null, and `generate`, `train` and `evaluate` leave it out of the labels and
the oracle; null -- what today's collector writes, since one engine's single pick has no
reference to compare against -- is undecided and trains.

The bench measures against `--descriptor-tree` and nothing else, for both roles: it is
passed as `HIPDNN_DESCRIPTOR_DIR` (the replacement root; L2 passes its knob-expanded copy
of it), and any inherited `HIPDNN_DESCRIPTOR_RUNTIME_DIR`/`HIPDNN_DESCRIPTOR_PATH` is
cleared. Those add roots, and the loader keeps the first definition of an id, so an
earlier root's selector would otherwise produce labels for a tree this run never
installs into. The tree must therefore be a complete root the engine can load from (for a
kpack-backed provider, the arch root that owns `kpack`), exactly as for L2.

```bash
hipdnn_bench --graph graph.json --engine-name vendor:gemm \
    --describe-engine-prediction
hipdnn_bench --graph graph.json --engine-name vendor:gemm \
    --collect-immediate --ranking-metric tflops

python -m uhd_gen generate \
    --graphs ./graphs --descriptor-tree ./descriptors \
    --engine vendor:gemm --engine-id <ENGINE-ID> \
    --role predict_engine --metric tflops time --arch gfx942 \
    --features graph.flops device.cu_count \
    --output-dir ./immediate-model

HIPDNN_DESCRIPTOR_PATH=./descriptors hipdnn_bench \
    --graph graph.json --engine-name vendor:gemm --predict-engine \
    --ranking-metric time
```

Choose features from the description's published graph and device fields. L1 signatures
cannot consume candidate metadata. An engine-level query takes no constraint, so
`--workspace-limit` (and `--knob global.workspace_size_limit`) is refused by both
`hipdnn_bench` and `uhd_gen generate` for this role: a limited run would be a
configuration-level query, not an L1 one.
The example feature set demonstrates the workflow, not an accuracy recommendation.

Each `hipdnn_bench` process pays the engine's setup once, and that setup can be most of a
graph's time: MIOpen loading its CK grouped-convolution library takes about 11 s of a ~17 s
graph on gfx1151. So collection hands the bench `--bench-batch` graphs at a time (default
100) as a `--graph-list` (one path per line): one process and one handle measure them in
turn, each graph with its own graph, plan and buffers, and write one JSON line per graph
naming it as `graph_path`. This holds for both roles: an engine-level (L1) measurement, and
a catalog (L2) sweep, which times every candidate of each graph. A batch is killed once it
goes `--bench-timeout` seconds without finishing a graph. The graph a batch crashed or
stalled on is measured again alone, and the graphs after it go to a fresh `--graph-list`
run. A graph answered with a failure, or swept without timing a single candidate (an
earlier graph may have left the device or handle broken), is measured again alone too, so a
graph is recorded as failed only when it fails on its own. A training L1 run measures graphs
alone until one produces rows, since that graph's UHD id is checked before the rest are
batched.
`--bench-batch 1` runs one process per graph. `--plugin-dir` may name the engine's plugin
library rather than a directory, so the bench loads only that plugin and no other
provider's setup.

```bash
hipdnn_bench --graph-list graphs.txt --engine-name MIOPEN_ENGINE \
    --plugin-dir <plugin dir>/miopen_plugin.dll \
    --collect-immediate --ranking-metric tflops
hipdnn_bench --graph-list graphs.txt --engine-name hipkernel:ConvFwd \
    --plugin-dir <plugin dir> --sweep --json
```

Generation preserves supplied graph UUIDs and assigns reproducible IDs to ID-less
JSON inputs. It records the physical device ID, selector revision, commands,
constraints, warmup, timing statistics, and disjoint training/evaluation graph-device
identities. L1 evaluation reports calibration errors and cross-engine immediate
selection regret, in the model's metric and direction (keys such as
`signed_bias_tflops` / `signed_bias_time`); every compared model must predict the same
metric, and a corpus with only one measured engine cannot establish cross-engine
selection quality.

The cross-engine oracle is every valid measurement, scored or not. An engine whose model
declines a graph (an `INVALID`/`UNAVAILABLE` answer, or a value the metric cannot take) is
placed as the runtime places it — after every scored engine, in the static engine order
(`sortEngineIds`; engines it does not name are ordered by public ID, and
`HIPDNN_HEUR_FALLBACK_ENGINE_ORDER` is not applied) — so selection regret includes the loss
of a declined fastest engine. Calibration is over scored rows only, and
`prediction_coverage` reports how many rows and problems were scored, and how many picks
fell to static order.
UED role-map keys use the bare architecture (for example, `gfx942`); candidate
collection retains feature-suffixed architecture strings in `device_arch`.

The runtime lives in `hipdnn_plugin_sdk/heuristics/uhd/` and, like the descriptor expression
language it evaluates, exists only with `HIPDNN_ENABLE_KERNEL_INGESTOR`; an engine reaches it
through a binding that
lives in compiled code: a `predict_engine` UED role for a descriptor-backed
engine, or, for an engine that ships no UED, the UHD UUID its provider declares in its
own engine definition (RFC 0019 Open Question 7, RESOLVED). Authoring an L1 model for an
opaque engine therefore means publishing a UHD carrying one of the ids that engine
already declares in its provider code, into a descriptor root that provider reads. The document itself declares no
engine, role or arch; an id no engine declares is unreachable, and an engine whose
declared id resolves to nothing contributes no score and falls back to static ordering.
An opaque engine's UHD must not name a descriptor set in `trained_against` -- it has no UED,
KMD or UMD to be trained against, and one that names them is refused. It must instead record
`trained_against.selector_revision`: the exact selector-revision string the engine reports in
its prediction binding, which names the selection logic the measurements were taken under.
The binding's `provider_build` (the loaded plugin's name, version and API version) is a
diagnostic, never a compatibility key: measurements from two builds reporting one selector
revision are repeats of each other. So is its `feature_semantics_revision`, the revision the
published features were computed at, which collected rows record and `train` counts. A model
recording a different selector revision, or none, is
refused -- the engine stays applicable and reports UNAVAILABLE naming both revisions.
Start a fresh consumer process after installing a model: a compiled model is cached
for the lifetime of the engine that owns it.

`trained_against.codegen_revision` is published by the generic (descriptor) engine and is
recorded, never a compatibility key. It digests the bytes of the engine's code objects. A code
object that carries a packer `identity` (one the packer compiled from rocKE IR) enters the
selector revision by that compiler-independent identity instead, so a compiler bump within one
LLVM flavor moves only the codegen revision (an LLVM-major bump that changes the IR flavor
rocKE emits moves both). A prebuilt code object (FlyDSL) or a HIP-compiled one still enters
by its `sha256`: a prebuilt one moves both only when it is regenerated, and a HIP-compiled one
moves both on every compiler change. The runtime binds a model whose `codegen_revision` differs from the engine's and
logs one warning. `uhd_gen` does the same where it checks a model against the bindings
measurements or runtime predictions carry (`evaluate`), and never refuses measurements that
differ only in it (collections, datasets, repeats of one shape). A model
records the `codegen_revision` only when every measurement it trains on reports the same
one; measurements from different compilers train together, the model records none, and the
evaluation report's `warnings` says so. A `--provenance` or `--descriptor-tree` snapshot
names the contract only: a `codegen_revision` it records that differs from the
measurements' is warned about, and the model records the measurements'. A model that records
a `codegen_revision` is written as UHD 1.2, the first version that carries the key.

Install the intended catalog-ranking model before collecting L1 measurements.
Changing that model changes the descriptor engine's immediate selector and can
invalidate an existing L1 model. Collect and train L1 against the final selector;
do not reuse labels from the previous ranking policy.

### Prediction queries and engine-selection policies

Predictions are a generation-tool surface, not a consumer API: there is no `Graph`
method for them (RFC 0019 Open Question 12, RFC 0017 §2). `hipdnn_bench` publishes
them for a finalized graph, and a C++ tool can read the same descriptor attributes
through `hipdnn_frontend::detail::getEnginePrediction()`:

```bash
# L1 (engine kind), described without evaluating a model:
hipdnn_bench --graph graph.json --engine-name <engine> --describe-engine-prediction
# L1 evaluated:
hipdnn_bench --graph graph.json --engine-name <engine> --predict-engine
# L2 (configuration kind): add the knob constraints that name the configuration.
hipdnn_bench --graph graph.json --engine-name <engine> --predict-engine --knob tile=128
```

Under the hood the engine descriptor answers the engine-kind query
(`HIPDNN_ATTR_ENGINE_PREDICTION_EXT`) and an engine config descriptor answers the
configuration-kind query (`HIPDNN_ATTR_ENGINECFG_PREDICTION_EXT`); the descriptor
queried states the kind, and the `*_PREDICTION_EVALUATE_EXT` input selects describe
(0) versus evaluate (1). Consumers still select engines the ordinary way:

```python
error = graph.create_execution_plans([hipdnn.HeuristicMode.B,
                                      hipdnn.HeuristicMode.FALLBACK])
```

- The quick policy (**Mode A**) ranks applicable engines by their L1 prediction in the
  request's ranking metric, without querying L2 or materializing losing engines'
  configuration catalogs. The chosen engine picks its kernel at plan build with its
  ranker for that metric, tuning disabled.
- The thorough policy (**Mode B**) uses an engine's calibrated L2 configuration
  prediction in that metric when available, otherwise its L1 prediction. The L2 result
  owns an `EngineVariant` containing the engine ID and explicit knob settings. Plan
  construction preserves those settings to execute the scored configuration.
- Engines without a usable prediction in the metric remain eligible after scored
  engines. If no engine has a usable score, the prediction policy declines rather than
  fabricating a ranking. An explicitly supplied fallback mode can then run.

`AVAILABLE` carries a `value` in the requested `metric`'s units (TFLOPS for `tflops`,
milliseconds for `time`); an engine never answers in another metric. `UNAVAILABLE` and
`INVALID` do not remove engine applicability. Description queries do not evaluate a model; evaluated
queries can omit binding/features metadata to keep the policy path lightweight.
Neither prediction kind times GPU work; L2 may prepare a candidate to ensure the
returned selection is executable.

A configuration-kind query scores the configuration its knob constraints name, so
replaying an `AVAILABLE` result is replaying those same knobs:

```python
knobs = [hipdnn.KnobSetting("tile", 128)]
error = graph.create_execution_plan_ext(engine_id, knobs)
```

Check the returned error, then call `build_plans()` before execution.
Preserving a configuration does not confer compiled-plan serialization support.
Graph serialization embeds a built plan only when the engine advertises that
capability; otherwise it stores the graph alone. For an engine without that
capability, restore the graph and explicitly reapply the owned configuration.

L2 cross-engine comparison requires a model trained against the metric's own label with
`--metric <m> --calibrated --timing-statistic avgTimeMs`. `generate` produces exactly
that for every requested metric it can label, and for the default run on an engine that
publishes no `graph.flops` says in a warning that the model it produced ranks a catalog
without being a calibrated L2 estimate. Do not relabel a latency or arbitrary-score model
as TFLOPS.

## Growing a training set

Measuring and training are separate steps, so measurements outlive the model they were
taken for and a later model can train on all of them:

```bash
# Measure a corpus once; the collection is the measurements plus everything training reads.
python -m uhd_gen generate --collect-only --graphs corpus/sdpa_fwd/graphs \
    --descriptor-tree tree --engine-id 4714091817493728420 --role predict_engine --output-dir col_1

# Or across N GPUs: --shard K/N measures every N-th graph, one collection per shard.
python -m uhd_gen generate --collect-only --shard 0/4 --graphs corpus/sdpa_fwd/graphs ... --output-dir col_1_s0

# Convert collections into a stored dataset (Parquet; appends, and skips a collection already
# added), then train on it.
python -m uhd_gen.dataset add --into store/sdpa_fwd --collection col_1 col_2 col_3
python -m uhd_gen generate --dataset store/sdpa_fwd --descriptor-tree tree ... --output-dir model
```

A dataset is `dataset.parquet` plus `dataset_manifest.json`, one entry per contribution
(collection, one-shot `generate` folder via `--generation`, or §8.3 CSVs via `--csv` with the
binding stated). Every contribution must share one engine binding. A contribution is stored
under an id derived from its binding and rows, so the same measurements are added once
whatever they are called; `--label` names it. `add` only appends: `python -m uhd_gen.dataset
remove`, `add --replace` and `retag` correct what is stored, each recorded in the manifest's
`history`. `generate --contribution ID...` (ids or labels) trains on a subset; `python -m uhd_gen.dataset export` writes contributions' rows back
out as JSON. A dataset of §8.3 CSVs alone trains as `train` would (`--target`, `--objective`,
`--group-by-feature`, `--no-promote`).

Training reads **one measurement of each configuration on each shape and kind of device**, from
the usable ones:
a row checked numerically wrong, not measured (`is_valid`), not run (`succeeded`), errored, or
without a finite `avgTimeMs` is removed, and of the repeats left the lowest `avgTimeMs` is kept
(the newer on a tie). The same shape measured on two GPUs of one kind (one `device`) is one problem, not two;
kept twice, it would be weighted twice. For a catalog sweep, distinct kernel configurations on
one shape are distinct rows. A repeat taken under another engine binding is refused rather
than set aside. A dataset writes this table as `training.parquet` after every change and
`generate` reads it; training on a subset (`--contribution`) computes it the same way from the
history. `superseded_rows` and `excluded_rows` (per reason) in the generation manifest count
what training set aside. A run measuring `--graphs` keeps everything it measured in
`measurements.json`; its corpus files hold what training read.

A collected row carries its regime (`regime`, `regime.<facet>`, `regime.operation`) and its
graph's source (`regime.source`: `model`, `kernel` or `sweep`) from the `manifest.csv`
`hipdnn_corpus_gen` wrote beside the graphs. These are envelope columns, never features; the
source is not named `source` because the dataset store keeps that column for a contribution's
metric.

### `size`: how many more shapes, and from which regimes

```bash
python -m uhd_gen size --dataset store/sdpa_fwd \
    --test-set store/test_set.json --create-test-set --target 0.70 --tolerance 0.10 \
    --descriptor-tree tree --engine-id 4714091817493728420 --arch gfx950 --uhd-id <id> \
    --output-dir sizing_1
```

1. **A pinned test set.** It is stratified by regime and created once. It is reused every
   round, so rounds are comparable, and never replaced.
2. **A learning curve.** `generate --dataset` trains on nested subsets of the other shapes
   (`--draws` random subsets per size), and `evaluate` scores each model on the test set.
3. **A measured ceiling.** A repeat measurement (another collection or GPU) disagrees with the
   label by two measurement errors, where a perfect model faces only one. The ceiling is how
   often the disagreement over sqrt(2) is within the tolerance. When no shape was measured
   twice, the ceiling is reported as unknown. When the curve already exceeds it, it is marked
   as not binding and the fit estimates its own floor.
4. **A fit.** miss(n) = floor + a·n^-b, with an interval from resampling the draws, solved for
   `--target`. A target at or past the ceiling is refused, because better measurement reaches
   it and more shapes cannot. Without a target, the plan is the next doubling.
5. **Regime quotas.** Every regime is first brought to `--floor` training shapes (30). The rest
   is split in proportion to each regime's test misses, shrunk toward the global rate for thin
   regimes, and scaled up by the rate of usable rows.

`sizing_report.json` (`uhd_gen.sizing/1`) holds the curve, the ceiling, the fit, the per-regime
table, the recommendation and the prediction. `--previous` checks the last round's prediction
against this round's result. `regime_quotas.json` is the input `hipdnn_corpus_gen` takes:

```bash
hipdnn_corpus_gen ... --regime-quotas sizing_1/regime_quotas.json \
    --exclude-corpus corpus_1/sdpa_fwd/manifest.json --seed <new>
```

With quotas, corpus_gen fills each named regime first. A regime its first pass under-fills is
searched again with the regime's declared equalities pinned (`seqlen_q == 1`) or tied
(`heads_kv == heads`), so a walk can reach populations it would otherwise almost never meet.
Every point still passes the engine, the constraints, `--keep` and `--exclude-corpus`.
`manifest.json` `reports.regime_quota` records asked, delivered and saturated per regime, and
the tool exits 3 when a quota is short without being shown saturated. A regime the
declaration's own constraints exclude (sdpa's `cross_*`, kept so lifting `seqlen_q <= seqlen_k`
files cross attention correctly) is marked `excluded_by_constraints`: no engine was asked.

L1 (`predict_engine`) models only: within-X% is a per-row error, which is what an L1 predicts.

## Slotted engines (RFC 0021)

A UED that declares `slots` selects one kernel per slot, in slot order. Everything above
holds for an unslotted engine, and for each slot of a slotted one unless stated here.

| | Unslotted | Slotted |
|---|---|---|
| Candidate id | the kernel id | per-slot kernel ids in slot order, `prep=<id>\|dkdv=<id>\|dq=<id>` |
| Knob id | `<field>` | `<slot>.<field>` |
| Sweep kernel columns | `kernel.<field>` | `kernel.<slot>.<field>`, plus `kernel` (the composite id) and `slot_reference` |
| Catalog ranker | one `sort_kernel_catalog` | one per slot, metric-less |
| Engine estimate | `predict_engine` | `predict_engine`, engine-level; its `trained_against` names every slot's KMD in `kmds` |
| Descriptor `version` | `1.0` (a UHD that records `codegen_revision`: `1.2`) | `1.1` for the UED, KDPs and slot-aware UHDs, `1.2` for a UHD that also records `codegen_revision` (`uhd.schema.json` accepts `1.0`, `1.1` and `1.2`) |

**Training data.** `hipdnn_bench --sweep` times every composite candidate: the product of the
slot catalogs. `slot_reference` names the slots whose training rows a row is, joined by `|`:
the reference program (every slot at its first kernel in kernel-id order) is every slot's row,
a candidate that varies exactly one slot is that slot's row, any other is empty. A slot's
ranker therefore learns whole-program times with the other slots held at their reference
kernels. These training reference picks can differ from the runtime's; the RFC's
separability assumption covers the difference. A reference program that fails to time fails
the sweep; no row is dropped and no other kernel substitutes. `ws.*` workspace tokens
describe the engine's buffer, not the problem, and never reach a training row.

```bash
hipdnn_bench --graph g.json --engine-name <engine> --plugin-dir <dir> --sweep > sweep.csv
python -m uhd_gen.dataset add --into store --csv sweep.csv --engine <engine> --engine-id <id> \
    --arch gfx950 --selector-revision <rev> --collected-at <timestamp>
python -m uhd_gen.dataset export --from store --purpose training --slot dkdv --out dkdv.json
python -m uhd_gen generate --dataset store --slot dkdv --no-promote --target avgTimeMs \
    --objective min --features q.seqlen kernel.tile --eval-fraction 0.25 \
    --descriptor-tree <tree> --engine <UED name> --arch gfx950 \
    --feature-evaluator <build>/bin/hipdnn_uhd_features --output-dir out/dkdv
python -m uhd_gen promote --model-dir out/dkdv/model --descriptor-tree <tree> \
    --engine <UED name> --role sort_kernel_catalog --arch gfx950 --corpus out/dkdv/corpus.json \
    --feature-evaluator <build>/bin/hipdnn_uhd_features
python -m uhd_gen knobs --input sweep.csv --slot dkdv
```

`--slot <name>` takes one slot's rows and rewrites them as an unslotted corpus: `kernel` is the
slot's kernel id, `kernel.<slot>.<field>` becomes `kernel.<field>` (the ranker's
`$kernel.<field>` signature), and the other slots' columns, `slot_reference` and `ws.*` are
dropped. `generate --slot` also records the slot's provenance (`trained_against` with `slot`
and that slot's KMD, from `--descriptor-tree` and `--engine`), and `train` writes a model whose
`trained_against` carries `slot` or `kmds` as a `1.1` UHD (`1.0` otherwise; an L1 model that
also records `codegen_revision` is `1.2`). The dataset is a published one, so `generate`
needs `--no-promote` and `--features` (or `--feature-signature`), needs at least five
training problems plus held-out ones, and leaves installing to `promote`.

`dataset export`, `generate` and `knobs` accept `--slot`, and each refuses a corpus that is
not a slotted sweep; `generate` also needs `--dataset`. `generate` refuses to collect
measurements for a slotted engine (the L2 `sort_kernel_catalog` path): sweep with
`hipdnn_bench`, add the CSV, train per slot, and `promote` each model.

A slot ranker is trained without `--metric`: a model that declares `score.metric` makes the
loader drop the engine, and `generate --slot` and `promote` refuse it. `train` defaults
`--metric` to `tflops` when `--target` is omitted or `tflops`, so give a slot ranker an
explicit other target, such as `avgTimeMs`. An `mlp_data` model always names the metric it
predicts, so it can never be a slot ranker (a slot has no time of its own, and a slot ranker
must be metric-less): `generate --adapter mlp_data --slot` is refused before anything is read,
and `promote` and the packer refuse such a model bound to a slot. Use `tree_data` or
`linear_data` for slot rankers. A slotted engine's own L1 estimate is another matter: its
`predict_engine` model names a metric and records every slot's KMD in `trained_against.kmds`
(a `1.1` UHD, `1.2` with a `codegen_revision`), and it may be `mlp_data`.

**Installing.** A slot ranker records its slot in `trained_against.slot` and installs under
`heuristics/<ued-id>/<slot>/sort_kernel_catalog/<arch>/`; `predict_engine` installs at the
engine. `promote` refuses a `sort_kernel_catalog` model that records no slot, names a slot
the engine lacks, declares `score.metric`, has a `kernel.<field>` feature outside the slot's
KMD fields and knobs, or reads a shared-workspace token (`$ws.*`); it also refuses the
`predict_applicable_kernels` role (slots carry none). `--remove-knob NAME` edits the knobs of the model's slot only.

**Tests.** The slot tests (`tests/test_promote_slots.py`, `test_slot_ranker_install.py`,
`test_slotted_sweep.py`) import pandas, pyarrow and lightgbm, which CI does not install: they
skip there and run only locally.

## The `linear_data` adapter (RelLin)

`python -m uhd_gen train --adapter linear_data ...` fits one ridge regression per kernel
configuration instead of a tree ensemble. It is a cheap alternative for a small catalog:
about 220 ns per candidate at run time (one hash lookup and one dot product over 31 basis
terms, catalogs of 17-255 candidates sharing their problem features). Whether it ranks as
well as a tree model depends on the catalog; compare the two with `evaluate` before
choosing it.

What it predicts. A candidate's score is its **log slowdown against the best candidate of
the same problem**, `log t - log min t` (or `log max v - log v` for a rate such as TFLOPS),
so **lower is better** whatever the corpus holds. The descriptor therefore always declares
`objective: min`, no `score` block and no metric, and the runtime refuses a `linear_data`
UHD that declares otherwise (RFC 0019 §7.5). Consequences for `train`:

- `--target` and `--objective` name the corpus's own label and its direction (defaults:
  `tflops`, `max`); the manifest records them and `evaluate` ranks measured values in that
  direction.
- `--metric`, `--calibrated`, `--group-by-feature` and `--role predict_engine` are refused:
  the score is in no physical unit and is not comparable across engines.
- The target is relative to the best candidate of a problem, so the corpus needs problem
  identity: `--group-by`, or a `benchmark` column.

How it fits (`rellin.py`).

- The **key** is the feature slots identifying a configuration: by default every
  `$kernel.*` reference of the (pruned) signature, or `--key-features`. Every other varying
  feature is a **basis term**, standardized over its finite training values, and
  `log1p`-transformed when those are non-negative and reach above 64.
- Each configuration's coefficients are a ridge fit (`--ridge`, default `1e-2`) shrunk toward
  its family's (`--family-features`) and, through the family, toward a fit on every row. A
  configuration with fewer than `--min-rows` (10) rows is shrunk much harder.
- The **guard**: each basis term is clamped to the range it took in training (an infinite
  value included), and a measured configuration's prediction is floored at the smallest
  slowdown it showed in training, so a measured configuration that was never the best cannot
  be extrapolated into the winner. That holds for measured configurations only: a family or
  the global fit, which describes configurations the corpus never measured, floors at 0, so
  an unmeasured configuration can tie or beat a measured winner.

`model.bin` is a `LinearModel` (`linear_model.fbs`, identifier `HLIN`). Loading it checks, in
order: the digest, the identifier, the FlatBuffers verifier, `features_hash`, then the model's
own bounds (every index in range, coefficient and key lengths, finiteness, `scale > 0`,
`lo <= hi`, unique keys, a global entry). `artifact.load_linear_artifact` repeats those checks
offline with the runtime's reasons, `promote` runs it before installing, and `evaluate`
scores the shipped bytes through `evaluate._linear_scorer`, which `TestLinearDataAdapter`
pins against the C++ adapter on a shared fixture. A linear model can be installed for
`sort_kernel_catalog` only, and an installed one is never replaced in place by another id's
promotion (only a `predict_engine` model has that path, and a linear model cannot be one).

```bash
python -m uhd_gen train --adapter linear_data \
    --input bench.csv --provenance prov.json \
    --features kernel.tile kernel.stages q.size \
    --group-by benchmark device --target avgTimeMs --objective min \
    --output-dir ./uhd_output
```

## The `mlp_data` adapter

`python -m uhd_gen train --adapter mlp_data --metric tflops ...` fits an ensemble of small
fully connected networks to the log of one metric (`MlpDataAdapter`, `mlp_model.fbs`,
identifier `HMLP`). It serves both roles. With `--role predict_engine` it is one engine's L1
estimate: the same job a `tree_data` L1 model does, for about 2 us per engine at run time
where a 500-tree model takes 6-15 us, more as engines' models crowd the CPU cache. Those
figures are from one Ryzen AI MAX+ 395 core (clang -O3, the portable SSE2 build, median of 7
runs, one NHWC convolution graph, 77 inputs, three 64-64 networks): 2.0-2.2 us per
`mlp_data` estimate (about 1.3 us with the opt-in AVX2 path), 6.0-7.0 us for one 500-tree,
127-leaf model, and 10-15 us per engine when 32 engines' models are scored in turn. Pick it
when the cost of scoring every engine of a graph matters; compare the two with `evaluate` on
a held-out corpus first: that evaluation, not this adapter, decides between `mlp_data` and
`tree_data`. With `--role sort_kernel_catalog` it is a catalog ranker, an ungrouped one like
a single-layer `tree_data` model (see the end of this section). `--group-by-feature` is
refused: there is one ensemble per model and no grouped artifact.

What it predicts. The network estimates the **log** of the registered ranking metric
(`--metric`, default `tflops` as for any L1 model; a non-default `--target` needs `--metric`
too, since the artifact names the metric it predicts), so the descriptor is the one a
`tree_data` model of that role has: `objective` the metric's direction, `score: {metric,
calibrated, transform: log}`, and `mlp_data: {artifact, hash}`. The artifact records the
metric it predicts and the runtime refuses it when the UHD's `score.metric` differs.

How it fits (`mlp.py`, numpy only: no new dependency, deterministic given its seeds).

- Per engine, every row of its L1 corpus, or every candidate row of a catalog corpus
  (`--mlp-max-rows` subsamples a larger one). The
  feature matrix is the one `tree_data` fits, after constant columns are dropped.
- Inputs: `t = sign(x) * log1p(|x|)` with a missing value at 0, standardized by the column's
  mean and spread over the training rows. A column that never varies is not an input; a
  column missing in some but not all rows also contributes a 0/1 missing flag.
  The inputs are not clamped, so a row outside the training range gets an extrapolated
  score; run `evaluate` on graphs larger than the training corpus to check how the model
  extrapolates there.
- The target is `log(metric)`, standardized (`target_mean`, `target_scale = std + 1e-9`).
- Each network is `input -> 64 -> SiLU -> 64 -> SiLU -> 1` (`--mlp-hidden`), initialised as
  PyTorch's `nn.Linear` is, trained on L1 loss by AdamW (rate `3e-3`, weight decay `1e-4`)
  under cosine annealing over `--mlp-epochs`, in minibatches of 256. A seeded 15% of the
  rows (of the problems, when the corpus has problem identity) validate; a member stops
  after 25 epochs without a better validation loss and keeps its best weights.
- The score is the mean of `--mlp-members` such networks (member `k` seeded `--mlp-seed + k`
  for its weights, split and shuffles), mapped back by `target_mean + target_scale * mean`.
  `train_manifest.json` records the fit (`mlp_fit`): widths, seeds, rows, epochs run and each
  member's held-out loss.

`model.bin` is an `MlpModel`. Loading it checks, in order: the size (at most 64 MiB), the
digest, the identifier, the FlatBuffers verifier, then the model's bounds -- 1 to 4096
features, a network input of 1 to 512 values, at most 512 wide layers, 1 to 8 layers per
network and 1 to 64 networks, every slot in range, finite weights and standardization with
`scale > 0`, each layer's inputs equal to the last one's outputs and one output at the end --
then the UHD's `score.metric` and `features_hash`. `artifact.load_mlp_artifact` repeats those
checks offline with the runtime's reasons, `promote` runs it before installing, and
`evaluate` scores the shipped bytes through `evaluate._mlp_scorer` (float32 members and a
double ensemble mean, as the runtime does; a row with an infinite feature scores NaN, which
the runtime declines). `TestMlpDataAdapter` pins the C++ adapter against the writer on a
shared fixture. An installed `mlp_data` model and a `tree_data` one may replace each other in
place for the same slot (`promote`, [above](#promote-arguments)).

As a catalog ranker (`--role sort_kernel_catalog`) the model is trained, evaluated and
installed like an ungrouped `tree_data` model: `evaluate` ranks the held-out problems'
candidates by its score and reports the regret against the best candidate, and `promote`
installs it into the role's slot. Nothing prefers it: whether it is the model to ship is what
that evaluation decides, against a `tree_data` or `linear_data` one trained on the same
corpus. `sort_kernel_catalog` ranks the candidates of one problem, so its rows come in
problems; the early-stopping split therefore holds out whole problems (15% of them, seeded),
keyed by the first `--group-by` column (the `benchmark` column by default) as the
`tree_data` trainer's `GroupKFold` keys them, so a candidate is never validated against
siblings it trained next to. An L1 corpus holds out whole graphs the same way, keyed by its
`benchmark` column: it has one row per graph and device, so a graph measured on two
devices never has one device's row train the network and the other's validate it. Only a
corpus with no problem identity splits by row. `mlp_fit.validation_split` records `group` or
`row`.

```bash
python -m uhd_gen train --adapter mlp_data --role predict_engine --metric time \
    --engine provider:engine7 --input l1_corpus.json \
    --features graph.flops graph.nodes \
    --mlp-hidden 64,64 --mlp-members 3 --mlp-epochs 300 \
    --output-dir ./uhd_l1
```

**`generate --adapter mlp_data`** trains through `train`, so it holds an `mlp_data` run to
what `train` needs, and refuses a run that cannot meet it before it measures or reads anything:

- *The metric is forwarded.* `--metric` reaches `train` as `--metric`, not only as the label
  column and direction it implies, so the artifact names it (`generate --dataset <published>
  --adapter mlp_data --metric time` writes `score.metric: time`). A `tree_data` run still
  reaches `train` as `--target`/`--objective`: there `--metric time` only picks the label, and
  a slot ranker has to stay metric-less.
- *No `--slot`.* A slot ranker must be metric-less (RFC 0021 §7) and an `mlp_data` model always
  names a metric, so `--slot` with `--adapter mlp_data` is refused.
- *No `robustMeanMs` fallback.* A catalog run without `--metric` falls back to the metric-less
  `robustMeanMs` label when the engine publishes no `graph.flops`, which `mlp_data` cannot
  train; that is only known after the sweep, so a catalog (`sort_kernel_catalog`) run needs
  `--metric tflops` or `--metric time` up front. An L1 (`predict_engine`) run keeps its default
  `tflops`.

A slotted engine's L1 estimate may be `mlp_data` (its `trained_against` carries `kmds`, a `1.1`
UHD, or `1.2` with a `codegen_revision`); its slot rankers may not.

## Output

`train` generates:

```
output_dir/
├── <stem>.uhd.json     # the UHD: features, objective, score metric, artifact
├── model.bin           # FlatBuffer GbdtModel for TreeDataAdapter (LinearModel for LinearDataAdapter, MlpModel for MlpDataAdapter)
└── train_manifest.json # training provenance
```

`<stem>` comes from `--descriptor-name` (default `heuristic`).

`DescriptorLoader` globs `<stem>.uhd.json` and reads `tree_data.artifact` as a
path relative to that file, so the directory relocates as a unit.

For a descriptor-backed engine, the UED names the heuristic by id. `train` prints
the id and records it in `train_manifest.json`; `promote` updates the UED and
isolates model files by engine, role, architecture and metric:

```
descriptor_tree/
├── <engine>.ued.json   # <role>.<arch> lists the UHDs, one per metric
└── heuristics/
    └── <engine-uuid>/
        └── <role>/
            └── <arch>/
                ├── <stem>.uhd.json      # a metric-less ranker, if any
                ├── model.bin
                └── <metric>/
                    ├── <stem>.uhd.json
                    └── model.bin
```

L1 and L2, and each metric's model, may all use the default source filenames without
overwriting each other: `<role>` and `<metric>` keep them in separate directories, and
each is referenced from its own entry in the UED role map.

### The artifact is content-addressed, and reproducible

`train` writes `tree_data.hash` — the SHA-256 of `model.bin`, bare hex, which is the form
`TreeDataAdapter` recomputes before parsing and refuses on mismatch (RFC 0019 §7.2). That
answers the question `features_hash` does not: `features_hash` fingerprints the *input
contract*, so two models over one signature and different training hash identically.
`train_manifest.json` records both halves RFC 0019.13 §10.5 asks for, `model_sha256` and
`uhd_sha256` over the emitted descriptor document.

`evaluate` runs the loader's checks before scoring (`uhd_gen/artifact.py`): declared
`tree_data.hash`, the `HGBM` file identifier, and the structural checks
`TreeDataAdapter::prepareTrees` applies, so a file the engine would refuse — and silently
replace with static order — is an error here rather than a regret figure. A grouped
artifact chooses its group in the objective's direction (the smallest layer-1 score under
`min`), as the runtime does.

A content hash is only worth recording if the bytes can be rebuilt, so conversion is
deterministic: converting one `.lgbm` twice produces identical files. Nothing stamps the
wall clock into the buffer. `training_date` is taken from an explicit argument, or from
`SOURCE_DATE_EPOCH` when the environment sets one, and is otherwise **omitted** rather
than invented — an absent optional field costs a reader nothing, while a `datetime.now()`
costs them the ability to check a shipped artifact against its source. A
`SOURCE_DATE_EPOCH` that is not an integer count of seconds is an error, not a silently
dropped stamp.

```bash
SOURCE_DATE_EPOCH=$(git log -1 --format=%ct) python -m uhd_gen train ...
sha256sum model.bin   # equals tree_data.hash, and equals it again on the next conversion
```

## The `model.bin` encoding

`gbdt_model.fbs` holds a tree in one of two encodings, and each tree says which it uses.

- **`split_leaf`** (written by default) stores splits and leaves apart. Every array is a
  union of typed arrays, so its tag in the file says how it is stored, and the writer picks
  the narrowest type that holds it exactly: split features, children and threshold indices
  as `int8`/`uint8`, `int16`/`uint16` or `int32`; thresholds once each in a model-wide
  `threshold_table`, `float32` when every one is exactly a `float32` and `float64` otherwise;
  leaves as `float32` (`--leaf-precision float64` keeps them exact); and the per-split
  routing flags only when they are not all the default.
- **`node_arrays`** is the original encoding: seven node-parallel arrays of `int32`,
  `double` and `bool`. A runtime built before `split_leaf` reads only this one: `train` and
  `generate` write it with `--model-encoding node_arrays`.

The runtime reads both. It decodes either one, at load, into the same compiled form, so
scoring speed does not depend on the encoding. A tag it does not know (a type a later
schema adds) is refused by name ("stored as integer array type N, which this runtime
cannot read") rather than read as another type.

Measured on a 500-tree, 127-leaf model with 54 features:

| Encoding | `model.bin` | Load | Score |
|---|---|---|---|
| `node_arrays` | 3.83 MB | 1.22 ms | 32 µs/row |
| `split_leaf`, `float64` leaves | 0.98 MB | 1.15 ms | 32 µs/row, identical scores |
| `split_leaf`, `float32` leaves | 0.72 MB | 1.15 ms | 32 µs/row, within 2.4e-7 |

A `float32` leaf is within 2^-24 of its `float64` value, so a row's score moves by at most
2^-24 × Σ over trees of that tree's largest |leaf|, far below the accuracy of a measured
throughput. A leaf outside `float32`'s normal range (magnitude above 3.4e38, or nonzero
below 1.2e-38) is refused when the model is written, with the advice to use
`--leaf-precision float64`, rather than stored as `inf` or `0`. Thresholds are never
rounded: a split compares against the value LightGBM chose.

### How the runtime walks a tree

`TreeDataAdapter` compares ranks, not values. At load it sorts each feature's distinct split
thresholds into a table and stores, per split, its threshold's position `r` there. A row is
mapped once to positions, one binary search per feature the model reads (a catalog's rows
share their problem features, so `scoreBatch` reuses the previous row's position when a value
repeats), and every split then compares two integers: `x <= t[r]` exactly when fewer than
`r + 1` thresholds lie below `x`, and `x < t[r]` exactly when fewer than `r + 1` lie at or
below it. NaN and features past a short row's end take the split's default direction.
Decisions, leaf values and summation order are a direct walk's, so scores are bit for bit
the same. A compiled split is 16 bytes. On the shipped gfx942 conv fwd model (500 trees ×
127 leaves), ranking catalogs of 17-400 candidates took 1.8-2.0× less time than the walk
it replaced, with identical scores.

### Early exit

`GbdtModel.early_exit` is an optional schedule of `(trees, keep)` stages for ranking a
whole catalog: `scoreBatch` sums the first `trees` trees for every candidate still in,
keeps the `keep` best in the UHD objective's direction (ties keep the earlier row), and
goes on; the last stage's survivors are scored by the whole model. A pruned candidate
carries its partial sum, ranks after every usable fully scored candidate (later stages
first, then by that sum) and reports no estimate. Stages must increase in `trees` and
decrease in `keep`; a malformed schedule is refused, and a grouped model's is ignored.
Single-row scoring (`score()`, `predict_engine`) always uses every tree. A runtime that
predates the field ignores it and scores every candidate fully, which is still correct.

`train --early-exit auto` chooses a schedule for a `sort_kernel_catalog` model from
out-of-fold predictions of its cross-validation folds, so it never ranks rows a model was
trained on. It tries one- and two-stage schedules over prefixes of 5-100 trees and
shortlists of 8-32, and keeps the one doing the fewest tree walks whose mean top-1 regret
is within 0.02 points, and p95 within 0.2 points, of scoring every candidate fully; none
if no schedule saves at least 20% of the walks. The candidates' figures are recorded in
`train_manifest.json` `early_exit`.
`--early-exit 30:16` or `10:32,40:8` writes a schedule as given. It is refused for a
calibrated model (a pruned candidate carries no estimate), a grouped one (whose runtime
ignores the schedule), `predict_engine` (which scores one row with every tree) and a
non-LightGBM `--model-family` (see [Model families](#model-families)).
`--early-exit none` (the default for those models) writes none.
`evaluate` applies the stored schedule exactly as the runtime does, so its regret is
the shipped model's.

A schedule is part of `model.bin`, so adding, changing or removing one changes
`tree_data.hash` and, through the ranker's identity, the engine's selector revision
(`engineSelectorRevision`; RFC 0019 [Section 8.1](../../docs/rfcs/0019_UniversalHeuristicDescriptor.md#81-descriptor-versions-and-uhd-coupling)).
A `predict_engine` estimate that records the old revision in `trained_against` is then
unavailable until it is retrained against the new one. `auto` is the default, so
regenerating an eligible catalog ranker has this effect even when its trees come out the
same: pass `--early-exit none` when the engine's estimates are not retrained alongside it.

## Generated FlatBuffers bindings

`model.bin` is written through flatc-generated Python bindings that
live in `_generated/`, committed alongside the tool the same way the C++
`*_generated.h` headers are committed alongside the SDK.

```
_generated/hipdnn_flatbuffers_sdk/data_objects/
├── GbdtModel.py, GbdtTree.py, GbdtGroup.py                          # gbdt_model.fbs
├── IntegerArray.py, RealArray.py, *Array.py                         # its typed arrays
├── LinearModel.py, LinearConfig.py, LinearBasisTerm.py              # linear_model.fbs
└── MlpModel.py, MlpNetwork.py, MlpLayer.py, MlpInput.py             # mlp_model.fbs
```

`uhd_gen/__init__.py` prepends that directory to `sys.path`, so `import
hipdnn_flatbuffers_sdk.data_objects.GbdtModel` resolves to the bindings that
match the schema shipping beside this tool rather than to any other copy
installed on the system.

Regenerate after editing the schema — a build with `HIPDNN_GENERATE_SDK_HEADERS=ON`
does it automatically, and so does the `flatc-hipdnn` pre-commit hook:

```bash
python projects/hipdnn/scripts/run_flatc.py \
    projects/hipdnn/flatbuffers_sdk/schemas/gbdt_model.fbs \
    projects/hipdnn/flatbuffers_sdk/schemas/linear_model.fbs \
    projects/hipdnn/flatbuffers_sdk/schemas/mlp_model.fbs
```

That command emits both the C++ header and these bindings from one invocation, so
the two cannot drift. Requires flatc 25.9.23 on PATH (see
`projects/hipdnn/CONTRIBUTING.md`).

**Do not hand-write FlatBuffers vtables here.** A hand-written vtable whose slot count
disagrees with the schema shifts every later field one slot, so every artifact fails
verification, and a test asserting only the four-byte file identifier still passes: the
identifier sits before the root table and survives any vtable error. The descriptor is
JSON; `model.bin` is the only FlatBuffer this tool writes, and it goes through
generated bindings.

### `<stem>.uhd.json`

```json
{
  "version": "1.0",
  "id": "...",
  "name": "GEMM UHD",
  "adapter": "tree_data",
  "features_signature": ["$q.M", "$q.N", "$q.K", "$kernel.tile_m", ...],
  "features_hash": "sha256:...",
  "objective": "max",
  "score": {"metric": "tflops", "calibrated": false, "transform": "log"},
  "categorical_encoding": {"$kernel.dtype": {"bf16": 0, "fp16": 1}},
  "tree_data": {"artifact": "model.bin"}
}
```

`score.metric` is the registered ranking metric the score estimates (`tflops` or `time`,
RFC 0019 §4.4), and `objective` is always that metric's direction. A metric-less
ranker omits `metric`, and cannot declare `calibrated: true`.

`categorical_encoding` maps each string-valued feature to the codes the model was
fitted with. It is derived from the training corpus, keyed by the full `$reference`
from `features_signature` (never the trailing field name — `kernel.dtype` and
`q.attention_dense.dtype` are two vocabularies, not one), and holds the values exactly
as the corpus spells them; codes run from 0 in sorted order. It is written only when
the corpus has a string column, and it is folded into `features_hash`, so changing the
map is a contract change even though the signature text is unchanged. The same dict is
recorded in `train_manifest.json` (as `{}` when there is none) and is the one
`evaluate` scores through, so evaluation encodes exactly as the fit did.

## Training Details

- **Target transform**: `log(target)` for scale-invariant training; its inverse `exp` is
  positive for every finite prediction, so the runtime never orders a physical score last
  as non-positive (`log1p`'s `expm1` could). Targets must be strictly positive
- **Cross-validation**: GroupKFold over shapes -- the first grouping column, `--group-by`'s
  or the inferred `benchmark` -- so every device's measurements of one shape share a fold
- **Early stopping**: Prevents overfitting
- **Model format**: LightGBM, scikit-learn `HistGradientBoostingRegressor` or XGBoost
  (`--model-family`) → FlatBuffer GbdtModel

### Model families

`--model-family` picks the library that fits the ensemble: `lightgbm` (the default),
`sklearn-hgb` or `xgboost`. All three are written as the same `tree_data` `model.bin`
the runtime already reads, so a family needs no runtime change and loads in any hipDNN
that reads LightGBM models. `train_manifest.json` records the family and its tree count;
the artifact's `framework` field names the library (`sklearn`, `xgboost`).

The export is exact: for every input the runtime returns the same double as the library's
own per-tree outputs added in the runtime's order. Two details make it so:

- scikit-learn splits on float64 thresholds with `<=`, as the runtime does. A threshold
  of `+inf` (a split that only sends missing values one way) is written as the largest
  double, which no finite feature exceeds;
- XGBoost compares a float32 copy of the feature with `<` against a float32 threshold.
  The export writes the float64 midpoint between that threshold and the float32 just
  below it, with `<=` or `<` chosen by which way float32 rounding sends the midpoint, so
  every double the runtime sees takes the branch XGBoost takes.

Leaves are stored already scaled by the learning rate, so `learningRate` is 1.0. XGBoost
`predict` itself differs from the runtime by float32 rounding of the sum (about 1e-6 on a
log-time score); scikit-learn's by the order of the addition only.

A family's `model.bin` is always written in the `node_arrays` encoding with `float64`
leaves (see [The `model.bin` encoding](#the-modelbin-encoding)), because `float32` leaves
would break the bit-exact match above. `--model-encoding` and `--leaf-precision` apply to
LightGBM models only.

Refused, with the reason: `--adapter linear_data` and `mlp_data` (a family fits a
`tree_data` ensemble), `--group-by-feature` and `--keep-lgbm` (LightGBM only), an explicit
`--early-exit` schedule (the schedule is chosen and written for LightGBM models only; a
family writes none, which is also what `--early-exit auto` resolves to), XGBoost
`dart` with dropout (its trees are rescaled at prediction time), XGBoost objectives and
scikit-learn losses with an inverse link (the runtime sums leaves and applies none),
multi-output models and categorical splits (`tree_data` has neither).

`xgboost` is optional: `pip install -e ".[xgboost]"`.

## Progress output

`generate`, `train`, `evaluate` and `feature-search` print machine-readable progress for job
schedulers and pipelines: one line to stderr, flushed, at the start and end of each phase and
at most every 30 seconds while it advances.

```
UHD_PROGRESS stage=<phase> done=<n> total=<n|?> unit=<word> ts=<unix seconds>
```

Every phase begins with a start line at `done=0`. `done` counts `unit`s finished out of
`total` (`?` when no sound bound is known) and never falls within a phase. The same stage,
unit and total can repeat in consecutive phases (a `train` phase per metric `generate` trains
and per `--group-by-feature` group), so a reader detects a new phase by its start line. A
phase that stops early (early stopping, a feature search where fewer candidates gain than it
offers) ends below `total`; a phase that fails prints no end line. Stdout and every file
written are the same as without these lines, and a stderr that is closed or whose reader went
away stops the lines, never the command.

The fields are fixed: none is renamed, reordered or given a new meaning, and none is
appended. A format that needs to change gets a new prefix instead of `UHD_PROGRESS`.

| Phase | Unit | Counts |
|-------|------|--------|
| `models` | `model` | models `generate` has trained and scored, of one per metric |
| `feature-search` | `fit` | LightGBM fits that select what to add: the ranking fit, then a fit per selection fold for the baseline and each ladder prefix, of that count for a ranking of every candidate offered (`0` when there is none, or too few scored graphs) |
| `feature-pass` | `fit` | the gate's fits of the run's adapter (`tree_data` or the `mlp_data` ensemble), of two recipes a repeat; printed only when cross-validation selects a prefix for the gate |
| `train` | `cv-round`, then `round` | LightGBM: cross-validated boosting rounds of `--num-boost-round`, then the final fit's rounds of those cross-validation chose; with `--group-by-feature`, once for the whole model and once per group |
| `train` | `epoch` | `mlp_data`: epochs of `--mlp-members` × `--mlp-epochs`; a member that stops early counts its remaining epochs |
| `evaluate` | `problem` | held-out problems scored, by every role including `predict_engine` |

`linear_data` and the non-LightGBM model families print no `train` lines. The fits a feature
search scores recipes with print none either; the search reports its own phases. Building and
evaluating a feature search's candidates, before its first fit, prints no lines.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Integration

The output files are loaded by hipDNN's UHD system:

`DescriptorLoader` parses `<stem>.uhd.json` while walking a descriptor tree, and
`makeKernelHeuristic` builds the scorer from it: `TreeDataAdapter` loads
`tree_data.artifact` relative to the descriptor, and `FeatureExtractor`
recomputes `features_hash` from `features_signature` and refuses the pair if the
two disagree.
