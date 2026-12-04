# AttentionGeneralBwd main-slot ranker: training data and judging

What it takes to retrain or re-judge the trained main-slot rankers of
`hipkernel:AttentionGeneralBwd` (the models under
`src/engines/kernel_ingestor_engine/descriptors/rocKE/attention_general_bwd/heuristics/`).
The engine README describes the ranker; this directory holds what made it. It carries no
timings or perf numbers (rocKE rules keep perf evidence out of public artifacts): the labeled
sweep data the models were trained on is not published, and the scripts print their results
when run on data you measure or are given.

| Where | What |
| --- | --- |
| `scripts/` | graph generator, sweep driver, training, held-out listing, offline and runtime judging |
| `heldout/` | the graphs each shipped model was held out on (git, no timings) |
| `data/*.dvc` | the graph sets and the candidate lists, without timings (DVC, remote `ingestor`) |

## What the shipped models were trained on

| | gfx942 | gfx950 |
| --- | --- | --- |
| Run name (`train.py` first argument) | `v2_gfx942` | `v3_gfx950` |
| UHD id | `10c3f054-934d-4c8d-98ca-f8c9111c8009` | `8b6c4f63-6c5a-4206-941a-da5c14a10aff` |
| `model.bin` md5 | `9a8f1a23b48d66f1d12a3f51f2d1f49f` | `d64a0eee5491dfe8a3957b3f8df65e7c` |
| Candidate list (no timings) | `data/candidates_v2_gfx942.csv` | `data/candidates_v3_gfx950.csv` |
| Graphs / measured rows | 2672 / 4075 | 4672 / 9043 |
| Held-out graphs (all / with more than one candidate) | 700 / 254 | 1202 / 663 |
| Held-out list | `heldout/heldout_v2_gfx942.tsv` | `heldout/heldout_v3_gfx950.tsv` |
| Extra features beyond `train.py`'s default list | `main.mask_class`, `main.main_block_n`, `main.tuning_key`, `q.numel`, `k.numel` | `main.mask_class` |

Both models are `tree_data`, trained with `--eval-fraction 0.25 --seed 20261118`, target
`robustMeanMs` (min), main slot only. The labeled dataset is what `uhd_gen dataset add`
produced from the merged sweep CSV; that CSV is every sweep CSV of the sets below with THD,
empty and duplicate graphs dropped (none were).

### Graph sets

Each tarball holds `graphs/<problem>.fb` (flatbuffer graphs, the file name is the dataset's
`problem` column) and the generator's manifest. Every graph of the candidate lists is in exactly
one set.

| Set (`data/`) | Arch | How it was made |
| --- | --- | --- |
| `corpus_gfx942_seed20261119_count2000.tar.gz` | gfx942 | `sweep.sh gfx942 <out> --count 2000 --seed 20261119` (`hipdnn_corpus_gen`, `sdpa_bwd`, BSHD) |
| `census_gfx942.tar.gz` | gfx942 | `census_graphs.py gfx942`, then `graph_json_to_fb` (672 graphs, BSHD and BHSD) |
| `corpus_gfx950_seed20261120_count2000.tar.gz` | gfx950 | `sweep.sh gfx950 <out> --count 2000 --seed 20261120` |
| `corpus_gfx950_seed20261121_count2000_excluding_seed20261120.tar.gz` | gfx950 | `--count 2000 --seed 20261121 --exclude-corpus <the seed 20261120 corpus>` (the generator reported 200 graphs already in the excluded corpus) |
| `census_gfx950.tar.gz` | gfx950 | `census_graphs.py gfx950`, then `graph_json_to_fb` |

gfx942 trained on the first two sets, gfx950 on the last three. The census generator is
deterministic: it reproduces the tracked census JSON byte for byte. The tarballs are the
exact graphs that were swept, so use them in preference to regenerating the corpus sets, whose
content depends on the engine and plugin build that filtered them.

### Tool revisions

- `uhd_gen`, `hipdnn_bench`, `hipdnn_corpus_gen`, `hipdnn_uhd_features` and the hipDNN backend:
  rocm-libraries `00cec915b4f` (the commit this work branched from). Nothing under
  `projects/hipdnn` other than `tools/IngestorGenerator` changed on the branch up to the
  training runs, so the branch commits the sweeps and training ran at use the same tools.
  `sdpa_bwd.opmeta.json` sha256 `6c1118324dbfcb493e794da3a6ffde78efc766ed0a140b7ebd6093c89bd9b2f2`.
- Engine under test: the branch's `hipkernel:AttentionGeneralBwd` with its candidate catalog:
  UED `0bd5a4d5-70c4-4e48-9da8-6edc0f174b06`, main KMD `b0b95d84-8486-40a6-81d4-c03d0283e809`;
  UMDs `698459c2-1236-4ce8-b4f8-c9b6d5bb51d8` and `80ad9fa8-e5bb-4588-a85c-125eb0850815`
  (gfx942), `3264bf6f-48fc-4dbe-8c84-360df8607488`, `698459c2-...` and
  `894b32dd-3edf-4d50-9f57-10135ae81339` (gfx950). The models' `trained_against` records
  these, and `descriptor-packaging/tools/general_bwd_trained_rankers.yaml` records the catalog
  fingerprint each was trained on: a change to any main kernel needs a new sweep and a retrain.
- Build and run on the same checkout. A `uhd_gen` newer than the `hipdnn_uhd_features` in
  your build fails `promote` with "an evaluator without --lint predates optional-feature
  checks": rebuild the evaluator. Python needs `uhd_gen`'s requirements
  (`projects/hipdnn/tools/uhd_gen`); `census_graphs.py` imports rocKE's Python from this
  checkout.

### What is not published

The merged sweep CSVs and the `uhd_gen` dataset stores carry the measured `*Ms` labels, so
they are not in the repository. `data/candidates_*.csv` is the same table without the latency
columns (`minTimeMs`, `avgTimeMs`, `robustMeanMs`, `stddevMs`), the within-graph `rank` and the
timing-run columns (`iters`, `converged`): it names every graph, candidate kernel, validity
verdict and workspace size of the shipped runs. A retrain needs fresh timings (step 3) or the
labeled CSVs from the rocKE owners. The held-out lists in `heldout/` are seed-determined from
the graph keys, so they hold for any data over the same graphs. A retrain mints a new UHD id
each time (the id is not derived from the model), and `model.bin` is not expected to match the
shipped md5 unless the same labeled CSV and package versions are used.

## Recipe

All commands run from this directory. `BUILD` is a hipDNN build tree with
`HIPKERNELPROVIDER_ENABLE_ROCKE=ON` and `HIPDNN_ENABLE_SDPA=ON` that holds `bin/hipdnn_bench`,
`bin/hipdnn_corpus_gen`, `bin/hipdnn_uhd_features` and `lib/hipdnn_plugins/engines`. Anything
that touches a GPU (`sweep.sh`, `stagev.sh`) belongs on a gfx942 or gfx950 node through your
scheduler; `train.py` is CPU only.

1. Fetch the data and unpack the graph sets:
   `dvc pull -r ingestor data/*.dvc`, then `tar xzf data/<set>.tar.gz -C <dir>` per set.
2. Optional, to make a new set instead: `sweep.sh <arch> <out> --count N --seed S` for a
   generated set, or `python scripts/census_graphs.py <arch> <dir>` and
   `graph_json_to_fb <fb dir> <dir>/json/*.json` for the census set (a
   single-file tool: `scripts/graph_json_to_fb.cpp` includes the hipDNN flatbuffers SDK's
   `utilities/json/Graph.hpp` and nlohmann/json).
3. Time every candidate: `HIPDNN_BUILD=BUILD scripts/sweep.sh <arch> <out> --corpus <set dir>`
   writes one CSV per graph. (The raw sweep directories of the shipped runs are not stored, and
   neither are the labeled merged CSVs.)
4. Train: `scripts/train.py <name> <arch> --work <dir> --build BUILD --merged
   <merged CSV> --extra-features ...` (or `--sweeps <sweep dir>...` to merge fresh
   sweeps). Use `OMP_NUM_THREADS=<cores>` on a compute node; the model is `<dir>/out/model`.
   `train.py`'s header lists the extra features of the shipped runs.
5. Held-out graphs: `scripts/heldout_ids.py <dir> > heldout.tsv`. The split is a seeded
   SHA-256 of the graph key, so the same data, seed and fraction give the same list as
   `heldout/`.
6. Judge offline: `scripts/native_eval.py <dir>` scores the model against the engine's own pick
   (tuning key and head pack equal to the graph-bound tokens) on the held-out graphs.
7. Judge at runtime (Stage V): `scripts/stagev_prep.py <arch> <dir> <stage V dir> --build BUILD
   <graph dir>...` builds a native and a model descriptor tree and the held-out graph list;
   `HIPDNN_BUILD=BUILD scripts/stagev.sh <arch> <stage V dir>` times each tree twice with
   `hipdnn_bench --collect-immediate`; `scripts/stagev_analyze.py <stage V dir>` reports how
   often the model decided the main slot and how many graphs run slower than with the native
   tree.
8. Install: see "Retraining" in the engine README (`uhd_gen promote`, then
   `general_bwd_trained_rankers.yaml`, `general_bwd_catalog.py --generate --verify`, `dvc add`
   the new `model.bin`).

## Notes

- Labels are `robustMeanMs`, warm cache. The bench has no L2 flush; a cold-cache label would
  need that first.
- fp16 rows carry no numeric verdict: the bench's input fill overflows fp16 dQ, so every fp16
  row is `numerically_valid=Unknown`. `uhd_gen` keeps those rows (only `False` is dropped).
  Correctness of every admitted kernel is covered by the device suite instead.
- THD graphs are not in the data: the bench does not fill ragged offset tables.
