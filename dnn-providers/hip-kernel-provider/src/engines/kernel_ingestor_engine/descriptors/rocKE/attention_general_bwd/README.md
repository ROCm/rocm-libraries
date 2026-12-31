# attention_general_bwd

SDPA backward for gfx942 and gfx950, built by rocKE (`kernels/common/attention_bwd*.py`, catalog
`dispatch/attention_bwd/hipdnn_catalog.py`). Engine: `hipkernel:AttentionGeneralBwd`, a slotted
engine (RFC 0021) with a shared workspace (`ws.bytes`):

- `prep` (one launch): selected by the graph alone; one prep kernel matches a graph.
- `main` (launches `main`, `dq`, `convert_dk`, `convert_dv`; `dq` is the split-dQ kernel in
  `main_splitdq_gfx950`): every main kernel of the class the graph pins (dtype, head size,
  sequence mode, stage vec, dK/dV mode, mask class, dQ mode) whose own plan can stand in for the
  engine's pick: same prep launch and workspace layout, legal for the graph and the device
  (`packs/AttentionGeneralBwdNative.cpp`, `resolveCandidate` in
  `packs/AttentionGeneralBwdGeometry.hpp`). A THD (ragged) graph admits only the engine's pick:
  a temporary limit, see "Main-slot ranking".

## Coverage

- Architectures: gfx942, gfx950. Seven packs: `prep_{arch}`, `main_{arch}` and `dense_{arch}`
  for each arch, plus `main_splitdq_gfx950`.
- Kernels: prep 24 (gfx942) / 25 (gfx950); general main 202 (gfx942) / 213 + 3 split-dQ
  (gfx950); dense main 23 (gfx942) / 1 (gfx950). One general main kernel per (class,
  tuned-table key, head packing), one dense main kernel per (class, compiled shape, layout
  and band).
- dtype: bf16, fp16. head_size: 32, 64, 128. Layouts: BSHD, BHSD, THD. Masks: none, causal
  (top-left, bottom-right), sliding window. dQ: atomic, split (gfx950).

## The dense family

rocKE's dense SDPA backward is a shape-specialised path inside cells the general family already
declares, with its shape baked into the code object: one kernel per (sequence lengths, head
counts, head size, data type, layout, mask, band). The engine offers it as an extra kernel of the `main` slot rather than a
route of its own, so the ranker chooses between dense and general for a shape and the overlay
can never add or remove a served cell.

- **Catalog model.** Only the tuned dense keys of `DENSE_BWD_TUNED` are shipped, as exact-shape
  kernels in the `dense_{arch}` packs. Every other shape stays on general.
  A run-time-shaped dense backward (lengths and head counts as kernargs, one bucketed catalog)
  was considered and is out of scope: it loses the compile-time band classification the dense
  shell's speed rests on, so it is a new kernel body rather than a packaging choice. See the
  backward design doc 8.2.
- **What a dense row states.** `family = dense` plus what it was compiled for: the sequence
  lengths, the head counts, the layout and the band (`dense_band_left`, `dense_band_right`,
  `dense_band_br`: two bands over one shape are two kernels). A general row states the wildcard
  (`0` / `""`) in each. These fields are not pinned class fields, because a pinned equality
  cannot express "any shape": `resolveCandidate` gates them instead, and declines a request
  that is one field away from the row.
- **Admission.** A dense kernel is offered only where its plan reproduces the engine's own
  (always general) pick's prep launch and workspace, since the slot shares one of each. A dense
  configuration that wins on another `dq_mode`, `dkv_mode` or `g_split` cannot be served here,
  which is why the sweep has an engine-pinned lane (`--dense-engine-pin`).
- **Not offered.** Persistent dense kernels: the grid is sized from the device CU count, which
  no hipDNN request carries (`DENSE_PERSISTENT` in `dispatch/attention_bwd/hipdnn.py`). Dense
  entries tuned with split dQ: the engine runs the general dQ convert after a dense main kernel
  and does not build the dense split-dQ launch (`DENSE_SPLIT_DQ`).
- **Which keys ship.** A tuned dense key becomes a catalog row when it is admissible
  (`hipdnn_catalog.dense_declines(arch)` gives the reason for a key that is not), and it stays
  in the tuned table only if, timed through this engine on the device, the dense kernel is the
  fastest main candidate of its graph at every measured batch: faster than the engine's own
  pick and than every tuned general kernel of the class. A key that wins only at some batches
  is not shipped: a dense row carries no batch, so the engine would offer it at every batch
  its plan is admissible at, and the acceptance is per shape.
  In practice the keys that pass are in classes the general tuned table does not cover.
  `descriptor-packaging/training/attention_general_bwd/scripts/dense_graphs.py` makes the
  graphs that reach each dense row; the measured results are in the PR description, not here.
- **Who serves it.** The native score ranks the engine's own (general) pick first, so a dense
  kernel is served where the trained main-slot ranker picks it. Without a bound model the
  engine serves general on every shape.

## Main-slot ranking

The main slot's `sort_kernel_catalog` binds the native scorer as `default`
(`attention_general_bwd_main.uhd.json`, symbol `hipkernel.attention_general_bwd.main_score`):
the engine's own pick (rocKE's policy, the most specific tuned entry else the class default)
first, then priority and id. The prep slot has one candidate per graph and no ranker.

A trained model is bound per arch (`descriptor-packaging/tools/general_bwd_trained_rankers.yaml`),
trained on the catalog with its dense rows: the `family_id` knob is what lets it choose dense
against general for a shape.

A bound model lives under
`heuristics/0bd5a4d5-70c4-4e48-9da8-6edc0f174b06/main/sort_kernel_catalog/<arch>/`:
`heuristic.uhd.json` in git, `model.bin` in DVC (`model.bin.dvc`, remote `ingestor`).

- Metric-less tree rankers (`tree_data`). Each model reads a subset of the main slot's knobs
  (`main_block_n`, `tuning_key_id`, `head_pack_on`, `lb_mirror_on`, `lb_interleave_on`,
  `worklist_on`, `static_scale_id`, `family_id`: int restatements of the KMD's choice fields,
  the last of them dense against general for the graph's shape) and of the
  graph features (shapes, data type, mask class, and for gfx942 the engine pick's tile and
  tuned key); the exact list is the model's `features_signature` in its `heuristic.uhd.json`
  and differs per arch. The label is `robustMeanMs` of `hipdnn_bench --sweep`, warm cache.
- Trained on dense graphs only (BSHD and BHSD, causal and window masks), each main candidate
  timed on the device with `hipdnn_corpus_gen` (`sdpa_bwd`), `hipdnn_bench` and `uhd_gen` (the
  `hipdnn-uhd` skill), plus dense graphs around the rocKE backward census. The graph sets, the
  held-out graph ids and the scripts that made and judged them are
  under `descriptor-packaging/training/attention_general_bwd/` (its README has the tool
  revisions and the full recipe; the graph data is in DVC, remote `ingestor`). The measured
  labels are not published: rocKE rules keep timings out of public artifacts. THD graphs are not
  timed (`hipdnn_bench` does not fill the ragged offset tables of a graph, so a THD run reads an
  invalid table) and keep the engine's pick. This is a temporary limit: lift the THD rule in
  `resolveCandidate` (`AttentionGeneralBwdGeometry.hpp`) and its Python twin
  `_declined_reason` (`general_bwd_alternates.py`) once the bench times THD and a model is
  trained on it, then regenerate `alternates_<arch>.jsonl`.
- Validated on held-out graphs (never trained on) offline and at runtime on each arch, native
  tree against model tree on the same graphs. On gfx950 a few held-out graphs are not ranked at
  least as well as by the native pick; the measured results are in the PR description, not here.
- Correctness: `IntegrationGpu<arch>AttentionGeneralBwd.EveryAdmittedMainKernelMatchesTheReference`
  runs every main kernel the engine admits for each catalog-row graph against hipDNN's GPU
  reference, so on those graphs a ranked-first kernel is one checked on the device;
  `TestAttentionGeneralBwdReplay` checks every admitted candidate's launches against rocKE's
  planner. `hipdnn_bench`'s own cross-check cannot decide fp16 rows (its input fill overflows
  dQ), so those training rows carry no verdict.
- If the loader refuses a model (a failed provenance or feature check, a missing `model.bin`),
  the slot ranks in declared order, not with the engine's pick first: the SDK logs an error
  naming the model and arch (`descriptor loader: ... disabled: ...`). A shipped-ranker gate
  that fails with the KDPs and models pulled is how that surfaces in the tests.

## Retraining

The config records the models (`descriptor-packaging/tools/general_bwd_trained_rankers.yaml`:
the main slot's `heuristics` and `trained_catalog_sha256`), and `TestShippedSlotRankers` in
`projects/hipdnn/tools/IngestorGenerator/tests/test_trained_rankers.py` fails (with the KDPs
pulled) when a shipped main-slot catalog no longer matches the fingerprint the model was trained
on: any main kernel added, removed or changed needs a retrain.

1. Make the data, train and judge the model with the recipe in
   `descriptor-packaging/training/attention_general_bwd/README.md` (graph sets, sweep, merge,
   `train.py`, held-out and Stage V judging; the graph sets are in DVC beside it, the labels are
   not: see its "What is not published").
2. Install it: `python -m uhd_gen promote --model-dir <out>/model --descriptor-tree <this
   directory> --engine hipkernel:AttentionGeneralBwd --role sort_kernel_catalog --arch <arch>
   --corpus <out>/corpus.json --feature-evaluator <build>/bin/hipdnn_uhd_features`.
3. Record the new ids and `projects/hipdnn/tools/IngestorGenerator/tools/catalog_fingerprint.py
   <every main-slot KDP of the arch under artifacts/>` in `general_bwd_trained_rankers.yaml`,
   regenerate with `general_bwd_catalog.py --generate --verify`, `dvc add` the new `model.bin`,
   and push it.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/*.kdp.json` | DVC | the seven packs; pointer `artifacts.dvc` (remote `ingestor`) |
| `attention_general_bwd.ued.json` | git | engine; slots, main-slot knobs and ranker bindings |
| `attention_general_bwd_{prep,main}.kmd.json` | git | slot variant fields |
| `attention_general_bwd_{prep,main}.udd.json` | git | slot dispatch symbols |
| `attention_general_bwd_main.uhd.json` | git | native main-slot scorer |
| `heuristics/.../main/sort_kernel_catalog/<arch>/` | git + DVC | trained main-slot rankers |
| `*.umd.json` | git | dtype and per-pack operation matchers |

## Notes

- Fetch the DVC content with `dvc pull -r ingestor` on `artifacts.dvc` and each `model.bin.dvc`.
  See `../../README.md`.
- The packer copies `heuristics/` into every arch shard. A shard installed on its own (without
  the other arch's packs) logs that the other arch's model is disabled, because that model's
  provenance names UMDs only the other shard carries; the device's own model still binds.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/attention_general_bwd.yaml`,
  written by `descriptor-packaging/tools/general_bwd_catalog.py`; regeneration keeps descriptor
  ids stable.
