# Validate and install

Installing a UHD where the engine reads it **changes which kernel (or engine) is chosen**.
Stage V proves the engine reads the candidate and chooses at least as well, before anything
in the checkout changes. Everything runs on the local build and GPU, with the skill's
scripts (`$UHD/scripts/`, [SKILL.md](SKILL.md)): `candidate_tree.py`, `validate_l1.py`,
`validate_l2.py` and `decide.py`, which exits 0 when every gate passes. Graphs come from
`eval_slice.py` ([data.md](data.md)). Upstream installation semantics:
`projects/hipdnn/tools/uhd_gen/promote.py`.

The **incumbent** is the model the checkout already binds for the same engine, role, arch
and metric, if there is one; every comparison below is against it, and "none" is a normal
case. Find it by its id: the UUID the UED's role map names for the arch key and metric (an
opaque engine: the id its binding declares), then the `*.uhd.json` carrying that `id` in the
checkout's descriptor sources (`grep -rl '"id": "<uuid>"'`).

## The graphs

```bash
python3 $UHD/scripts/eval_slice.py sample <each training set's eval_slice.json> \
  --count 200 --trained <the model's run>/generation_manifest.json --out sample.json
```
draws up to 200 graphs spread evenly over the slices' regimes, and refuses if any is among
the model's `training_problem_keys`. A slice is a tenth of its set, so a smoke set (200
graphs per operation) gives every slice graph, about 20 per operation. A closed shape set has
no slice: its whole set is the graph list, and the verdict is recall.

For a catalog ranker (L2), count the graphs where it has a choice. A graph matches one cell
of the catalog: its kernels grouped by every field except the knobs the UED ranks on. The
ranker only orders kernels within a cell, so on a graph whose cell holds one kernel every
arm runs the same kernel and the comparison says nothing. Some catalogs have few cells with
more than one kernel, and a sample spread over regimes can miss all of them. When the sample
holds too few such graphs, draw graphs from those cells (the training run's shape set, or
`hipdnn_corpus_gen --model-shapes` over shapes picked for them) and report how many graphs
of the sample had a choice.

`<model dir>` below is the model's `models[i].model_dir` (the directory holding
`heuristic.uhd.json`).

## Stage V: engine predictor (L1)

```bash
python3 $UHD/scripts/validate_l1.py --bench <build>/bin/hipdnn_bench \
  --plugin-dir <abs plugin dir> --engine-id <id> \
  --descriptor-root <tree> --candidate-dir <model dir> --declared-id <uhd id> \
  --sample sample.json --metric <metric> --work-dir <new dir> --out rows.json \
  --feature-evaluator <build>/bin/hipdnn_uhd_features \
  [--promote <engine> sort_kernel_catalog <arch key> <L2 model dir> \
   --promote <engine> predict_engine <arch key> <model dir>]
python3 $UHD/scripts/decide.py l1 --rows rows.json --candidate-dir <model dir> --out report.json
```

- `<tree>`: the tree the engine was collected under ([generate.md](generate.md), step 5): a
  descriptor engine's per-arch root; for an opaque engine, its provider's descriptor root, or
  an empty directory when the build installs none for that provider.
- **Opaque engine**: `--declared-id` is the id its binding declares for the arch and metric.
  The copy holds the candidate as the only document carrying it.
- **Descriptor engine**: `--declared-id` is the model's own `id`, and `--promote` installs, in
  order, the L2 its rows were measured under and then the candidate. The candidate's truth is
  measured under that tree, the incumbent's under `<tree>` as it stands.
- Every engine call reads only the tree named for it (`HIPDNN_DESCRIPTOR_RUNTIME_DIR` and
  `HIPDNN_DESCRIPTOR_PATH` are cleared) and gets an empty `HIPDNN_CACHE_DIR`.
- Gates: `identity` (the engine could only have read the candidate), `available` (it predicts
  for every graph it executes; `--min-available` relaxes it, `--min-graphs` sets how many it
  must execute), `metric` (the candidate's `score.metric` and every answer name the declared
  metric), `selector_revision` (the engine reports the revision the model was trained
  against; the gate also reports the engine's and the candidate's `codegen_revision`, with a
  note when they differ, and never fails on them), `accuracy` (candidate median |error| ≤ incumbent × 1.05, `--max-regression`
  changes it). Both models' accuracy is always reported. With no incumbent, pass
  `--no-incumbent`: the accuracy gate then asks only that the candidate was scored, and the
  report says `baseline: none`.

## Stage V: catalog ranker (L2)

1. Offline regret on the held-out graphs' stored catalog sweeps:
   ```bash
   python3 -m uhd_gen.dataset export --from <L2 dataset dir> --out exported.json \
     --contribution <the model's contribution ids> --metric <metric>
   python3 $UHD/scripts/eval_slice.py rows exported.json <slices> --out slice_rows.json
   python3 -m uhd_gen evaluate --input slice_rows.json --model-dir <model dir> \
     --eval-fraction 1.0 --feature-evaluator <build>/bin/hipdnn_uhd_features --output candidate.json
   python3 -m uhd_gen evaluate --input slice_rows.json --model-dir <incumbent ranker dir> \
     --target <the candidate's target> --eval-fraction 1.0 ... --output incumbent.json
   ```
   The incumbent ranker is the UHD the installed UED's `sort_kernel_catalog` entry names for
   the arch key. A `native` adapter is the engine's own scoring code: there is no model to score
   offline, so the comparison is the paired GPU timing below (`--baseline native`).
2. Whether the runtime reads it, on the GPU:
   ```bash
   python3 $UHD/scripts/validate_l2.py --bench <build>/bin/hipdnn_bench --plugin-dir <abs plugin dir> \
     --engine-id <id> --engine <engine> --root <per-arch root> --role sort_kernel_catalog \
     --arch-key <arch key> --candidate-dir <model dir> --sample sample.json \
     --ranking-metric <metric> --feature-evaluator <build>/bin/hipdnn_uhd_features \
     --work-dir <new dir> --out rows.json
   python3 $UHD/scripts/decide.py l2 --rows rows.json --candidate-report candidate.json \
     [--incumbent-report incumbent.json] [--baseline model|native|none] --out report.json
   ```
   Every run reads only the tree named for it, gets an empty `HIPDNN_CACHE_DIR`, and logs at
   INFO. Gates: `available`, `read` (the runtime never said "the model is not used", "ranking
   degrades to static_order" or "cannot be brought up"), `winner_records` (no benchmark winner
   record ordered the catalog), `regret` (candidate mean top-1 regret no worse than the
   incumbent's plus noise slack; `--baseline none` when the build binds no L2 for the arch).

`passed` is true only when every gate holds, and `decide.py` exits 1 otherwise; the report
names each failing gate's problems. For a smoke round, read the gates, not the exit code: a
smoke round passes with only `accuracy` failing ([generate.md](generate.md), "Tier").
Every metric's model is validated separately.

**Revalidating a shipped ranker** after its kernels' code changed, without retraining: there
is no new candidate to promote, so compare the shipped tree against a copy whose UED drops
the ranker's arch binding, which leaves the native scorer. Run both arms with
`HIPDNN_DESCRIPTOR_DIR` on each tree, interleaved over several rounds per graph, and compare
per-graph medians. Use a build whose code objects are those of the new commit, and graphs
where the ranker has a choice (above). It passes when, on at least 30 such graphs, the mean
per-graph ratio (model median over native median) is at most 1.005 (`decide.py`'s
`CATALOG_REGRET_SLACK`) and at most 5% of the graphs are more than 10% slower than native; report the mean, the count over
10% and the worst graph. For a rocke catalog, what to record is in the IngestorGenerator
README, "Trained rankers and catalog changes": `basis: revalidated` when it passes, else a
retrain, or `basis: stale` (`tools/ranker_records.py mark-stale`) until one is done. A release
ships no stale record (`tools/ranker_records.py report --fail-on-stale`).

## Install (only with the user's go-ahead)

Install into the user's checkout, on the branch they name. Inspect `git status` first: never
reset, stash or overwrite their work.

- **Descriptor engine**: `python3 -m uhd_gen promote --model-dir <model dir>
  --descriptor-tree <the UED's directory in the checkout> --engine <engine> --role <role>
  --arch <arch key> --feature-evaluator <build>/bin/hipdnn_uhd_features`. It installs the UHD
  and its payload under the UED's `heuristics/` and rebinds only the role map entry of the
  model's own metric; it refuses a UED it cannot bind safely.
- **Opaque engine**: `--descriptor-tree` is the source directory in the checkout that the
  provider's build stages into the descriptor directory the engine reads (its
  `CMakeLists.txt` copies or packs it under `<plugin dir>/arch_content/`), with `--uhd-id <declared
  id>`. An incumbent under the id there is replaced in place when it serves exactly this
  metric and arch; promote refuses any other model under the id. When the provider's build
  stages no models, the engine reads them only from the descriptor roots the environment
  names (`HIPDNN_DESCRIPTOR_PATH`, `HIPDNN_DESCRIPTOR_RUNTIME_DIR`): there is no place in the
  checkout to install into. Deploy the model directory under such a root, and report that it
  is deployed, not installed.
- `--dry-run` first to see the plan. Then `git diff --stat` must list only the model's files
  (UHD, payload, and for a descriptor engine its UED); a descriptor engine's L2 and L1 go in
  together. Commit only when the user asks; the message names the model, device, revision,
  the sets it trained on and the Stage V verdict. Never push without permission.
- **Rocke catalog** (an IngestorGenerator engine whose kernels are `kind: rocke`): also record,
  per bound arch, `trained_catalog_sha256` (`tools/catalog_fingerprint.py`) and
  `trained_codegen` (`tools/codegen_fingerprint.py`, with `trained_at` the commit the timings
  were taken at and `basis: retrained`) beside `heuristics` in both the manifest and the
  selection, and add the model's `TRAINING.md`. The loader refuses the binding without them.
  Steps: IngestorGenerator README, "Shipping a trained model".

## Slotted engines

The commands above hold per slot ([generate.md](generate.md), "Slotted engines"):

- **Offline regret.** Export the slot's rows with `dataset export ... --slot <slot>` and score
  the slot's candidate and incumbent on them.
- **GPU step.** `validate_l2.py` and `decide.py` have no slot option; report that step as not
  run for a slot ranker rather than reading a whole-engine result as that slot's.
- **Install.** The same `promote` (rules: uhd_gen README, "Slotted engines"); the slot comes from `trained_against.slot`; a `predict_engine` model installs at the engine.
- **Check the install.** `hipdnn_validate_descriptors <installed root> --expect-engine <engine>
  --json` lists each slot ranker in `model_checks` with its `slot`.

## Metrics at runtime

With more than one metric bound under one arch key, the engine picks its kernel at plan build
by the effective ranking metric: `HIPDNN_HEUR_RANKING_METRIC`, else the heuristic
descriptor's ranking-metric attribute, else `tflops`. Validate each metric's model under its
own metric (`--metric` / `--ranking-metric`).

## Rollback

`git revert` the install commit. Before a commit, `git checkout -- <the model's files>` (and
remove the new `heuristics/` files) restores the incumbent. Keep backups of a previous UHD
pair outside the descriptor tree: every `*.uhd.json` under it is scanned, and a copy inside is
a duplicate installed identity that makes the next promote refuse.

## Report

Model directory, engine, device, role, metric, the graphs (slices, count), every gate with its
problems (L1: executed/available graphs, both models' median |error|; L2: candidate vs incumbent
regret, `read`, winner records), the verdict, and -- when installed -- the checkout, branch,
files changed and commit, or that nothing was installed. A model measured on one product
serves every product of its arch once installed; say which products it was validated on.

## Common failures

| Symptom | Fix |
|---|---|
| the IngestorGenerator loader refuses a binding "over a rocke catalog without" a record | record what the ranker was trained on: IngestorGenerator README, "Shipping a trained model" |
| `tests/test_trained_rankers.py` reports a catalog or codegen fingerprint mismatch | the catalog or its kernels' code moved since training: re-record (instructions unchanged), revalidate (Stage V above) or retrain, by the rule in the IngestorGenerator README, "Trained rankers and catalog changes". A codegen move may instead be marked stale with `tools/ranker_records.py mark-stale` during development; a catalog move always needs a retrain |
| `hipdnn_ranker_release_check` (`ranker_records.py report --fail-on-stale`) fails | a bound ranker's record is `basis: stale`; retrain or revalidate it before the release |
| `identity` fails | another document carries the declared id in the tree, or the installed copy differs from the model |
| `selector_revision` fails | the engine changed since training. `python -m uhd_gen restamp <model> --selector-before <doc> --selector-after <doc>` re-stamps the model when a rule proves the change leaves what it measured valid (a pinned code object moved to another TOC key, a dispatch entry renamed; for a native engine, measured parity) and otherwise lists each change with what to do instead (uhd_gen README, "Re-stamping a model"); the default is to collect at the current revision and retrain. The last resort before retraining is `--force --reason TEXT`: it re-stamps what is not proven, recording `proof: "forced"`, but never overrides an input error and never stamps a model the loader would still refuse or whose engine withdrew a knob (a breaking descriptor revision, a knob removed or renamed, a signature that no longer hashes to its `features_hash`); the model's estimates may not hold, so retrain it later |
| promote, evaluate or the loader refuses the feature semantics revision | the build's `FEATURE_SEMANTICS_REVISION` moved since training. `python -m uhd_gen restamp <model>` re-stamps it with proof the features it reads did not change (see the uhd_gen README, "Re-stamping a model"): none read, or `--rows-before`/`--rows-after` of its graphs at both revisions publish them identically. It refuses anything else; then retrain, or, as the last resort with the same limits, `--force --reason TEXT`. Rows record the revision they were collected at (`binding.feature_semantics_revision`); `train` counts them in `rows_feature_semantics_revisions` and warns about rows of another revision but does not refuse them, so collect at the current revision before retraining a model that reads a changed feature |
| `available` fails | the engine did not predict for some executed graphs; read `unavailable_sample` for its reasons |
| L1 opaque model never read | trained without the id its binding declares (`--uhd-id`) |
| L2 `read` fails | the runtime refused the ranker (a knob axis missing from the UED's knobs or the KMD fields, a features hash from another `hipdnn_uhd_features`); see [triage.md](triage.md) |
| L2 `winner_records` fails | the build carries a benchmark winner record that outranks any model |
| every config `config_not_applicable` | the tree handed in is one engine's folder, not the per-arch root that owns `kpack/` |
| promote refuses: reads features a valid graph may leave unbound | the model reads an optional feature bare (an optional attribute, a field of an optional tensor, a vector element past the node's rank); `python -m uhd_gen rewrite-signature <installed heuristic.uhd.json>` reads each through a default without retraining (a `table` model is retrained instead). Rewriting a `sort_kernel_catalog` model changes its engine's selector revision: restamp or retrain the `predict_engine` models its report names |
| promote refuses an invalid marker | training rows carry `numerically_valid: false`: a kernel or UMD fix, not a retrain |
| promote refuses the arch key | the UED's role map uses `default` or another key than the model was trained for |
