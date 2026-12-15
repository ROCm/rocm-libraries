# How this ranker was trained

The `sort_kernel_catalog` `tflops` model `ec206b80-2400-4b75-be6e-9dd9ea9a0a43` of
`hipkernel:Gfx942AttentionUnified2D` (`heuristic.uhd.json` here, `model.bin` in DVC). Everything a
retrain needs to reproduce it, or to compare a new model with it. The commands use the
`hipdnn-uhd` skill's tools (`projects/hipdnn/tools/ai/skills/hipdnn-uhd`); `<build>` is a hipDNN
build with the provider, `<store>` the UHD store, `<plugins>` `<build>/lib/hipdnn_plugins/engines`
and `<root>` the build's gfx942 descriptor root.

## What it was trained on

- **Catalog:** the 115 kernels of `artifacts/gfx942_attention_unified_2d.kdp.json` (the 95
  kernel widened catalog plus one additive-bias kernel per cell), catalog
  fingerprint `a3fbf68c…` (`engine.trained_catalog_sha256`).
- **Kernel code:** codegen fingerprint `cf603d23…` at `llvm24` when the model was trained
  (`tools/codegen_fingerprint.py`): the LLVM IR the 115 kernels lower to. Merging the SDPA
  staging branch as it landed on develop (#17483) changed that IR, and
  `engine.trained_codegen` was re-recorded as `9c765059…` without a retrain, the way #17483
  re-recorded it for the 95 kernel ranker. The model has not been re-timed on the merged
  kernels. A change to either fingerprint needs a retrain or a re-record like that one;
  `tests/test_trained_rankers.py` fails until one is done.
- **Device:** one gfx942 device with 304 CUs and 64 KiB of LDS, the only device in the data, so
  the model reads no `$device.*` feature and its calibrated estimates belong to that device.
- **Toolchain:** ROCm 10.3 nightly wheels, build `10.3.0a20261121` (`rocm[devel]` in the build's
  venv; LLVM 24).

## Graphs

Three shape sets from `hipdnn_corpus_gen`, every graph bottom-right causal SDPA forward at head
size 64 or 128, without stats. `sdpa_fwd` allows bottom-right alignment only for Sq < Skv, so the
searched part of each set is append (decode-like) prefill; equal-length prefill comes in through
`--model-shapes`, from the CSVs in `training_shapes/`:

- `standard.csv`: the 401 shapes of the catalog's reduction sweep plus 700 seeded synthetic
  Sq = Skv shapes (S log-uniform from 32 to 8192 in steps of 16, batch up to 32k tokens, at most
  128 query heads).
- `short.csv`: 700 seeded synthetic Sq = Skv shapes up to 2048 (B * S at most 16k tokens),
  weighted toward MHA and MQA, where a first round lost to the native scorer.

```
KEEP="--keep q.is_causal=true --keep q.alignment=bottom_right --keep q.head_dim=64 \
      --keep q.head_dim=128 --keep q.generate_stats=false"
COMMON="--operation sdpa_fwd --engine-name hipkernel:Gfx942AttentionUnified2D \
        --plugin-dir <plugins> --bench-path <build>/bin/hipdnn_bench $KEEP"
hipdnn_corpus_gen $COMMON --output set-0001/sdpa_fwd --count 200  --seed 1 --include-extremes
hipdnn_corpus_gen $COMMON --output set-0002/sdpa_fwd --count 2000 --seed 2 --include-extremes \
    --exclude-corpus set-0001/sdpa_fwd/manifest.json \
    --model-shapes training_shapes/standard.csv --model-share 0.5 --regime-floor 50
hipdnn_corpus_gen $COMMON --output set-0003/sdpa_fwd --count 1000 --seed 3 \
    --exclude-corpus set-0001/sdpa_fwd/manifest.json \
    --exclude-corpus set-0002/sdpa_fwd/manifest.json \
    --model-shapes training_shapes/short.csv --model-share 0.5 \
    --regime-quota append_short_mha=200 --regime-quota append_short_mqa=200
```

A fourth set holds 300 graphs with an fp32 `attn_mask`, which the catalog's bias kernels serve
(one kernel per cell, so they teach the model nothing and only score it on that regime):

```
hipdnn_corpus_gen --operation sdpa_fwd --engine-name hipkernel:Gfx942AttentionUnified2D \
    --plugin-dir <plugins> --bench-path <build>/bin/hipdnn_bench \
    --keep q.is_causal=true --keep q.alignment=bottom_right --keep q.head_dim=64 \
    --keep q.head_dim=128 --keep q.generate_stats=false \
    --keep q.form=bias_f32 --keep q.form=bias_f32_bcast \
    --output bias1/sdpa_fwd --count 300 --seed 4
```

3500 graphs. Held out, per set and regime, by `eval_slice.py choose <set>/sdpa_fwd/manifest.json
--fraction 0.1 --seed 0`: 322 from the three sets and 31 from the bias set = 353 graphs, never trained on
(`eval_slice.py holdout set-000{1,2,3}/eval_slice.json bias1/eval_slice.json --out
holdout.json`); 189 of them have more than one candidate kernel.

## Timings and training

Every kernel of each graph's cell, timed by `hipdnn_bench` on the device above (9,410 rows over
the 3,144 training graphs of the four sets), then one model per metric:

```
python -m uhd_gen generate --graphs set-000N/sdpa_fwd --collect-only \
    --engine hipkernel:Gfx942AttentionUnified2D --engine-id 4911043944656693173 \
    --role sort_kernel_catalog --bench <build>/bin/hipdnn_bench --plugin-dir <plugins> \
    --descriptor-tree <root> --output-dir <collection N>              # N = 1, 2, 3
python -m uhd_gen.dataset add --into <dataset> --collection <collection N> --corpus-id set-000N
python -m uhd_gen generate --dataset <dataset> --descriptor-tree <root> \
    --engine hipkernel:Gfx942AttentionUnified2D --engine-id 4911043944656693173 \
    --role sort_kernel_catalog --arch gfx942 --eval-benchmarks holdout.json \
    --metric tflops --feature-evaluator <build>/bin/hipdnn_uhd_features --no-promote \
    --output-dir <run>
```

`uhd_gen`'s defaults: LightGBM, up to 500 boosting rounds with early stopping after 50 (500
trees), log-tflops target, rows grouped by graph and device. The dataset itself is not kept in
the repository; its training input's sha256 was `724bd2fa75311fc0…`, and the commands above
rebuild it on the same device and toolchain.

## Validation

- Offline: `uhd_gen evaluate` on the 353 held-out graphs' stored timings: mean top-1 regret
  0.0098 on the 189 with a choice, against 0.273 for the catalog's static order.
- On the device: Stage V (`decide.py l2 --baseline native`) on 200 held-out graphs
  (`eval_slice.py sample ... --count 200 --seed 0`). Both arms use one build: its descriptor
  root as shipped, and a copy of that root whose UED drops only the gfx942
  `sort_kernel_catalog` binding, so the native scorer ranks the same packed kernels. One
  paired run per graph (`validate_l2.py`). Results for this model: the runtime reads it, no
  winner record decides, and the regret gate passes; the picks run at a geomean 0.964 of the
  native pick's time (mean 0.969, worst 1.155, 5 of 200 graphs more than 5% slower), by
  regime 0.961 short prefill (Sq up to 64), 0.946 mid, 0.989 long.
