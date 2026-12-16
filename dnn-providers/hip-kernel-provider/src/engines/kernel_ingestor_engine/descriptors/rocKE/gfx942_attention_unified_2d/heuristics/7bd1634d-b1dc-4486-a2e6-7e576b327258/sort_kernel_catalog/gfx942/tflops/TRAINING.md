# How this ranker was trained

The `sort_kernel_catalog` `tflops` model `364c8def-0f95-41fe-bab5-6ab83dbe9769` of
`hipkernel:Gfx942AttentionUnified2D` (`heuristic.uhd.json` here, `model.bin` in DVC). Everything a
retrain needs to reproduce it, or to compare a new model with it. The commands use the
`hipdnn-uhd` skill's tools ([`projects/hipdnn/tools/ai/skills/hipdnn-uhd`](../../../../../../../../../../../../../projects/hipdnn/tools/ai/skills/hipdnn-uhd/SKILL.md)); `<build>` is a hipDNN
build with the provider, `<store>` the UHD store, `<plugins>` `<build>/lib/hipdnn_plugins/engines`
and `<root>` the build's gfx942 descriptor root.

---

## Table of Contents

- [What it was trained on](#what-it-was-trained-on)
- [Graphs](#graphs)
- [Timings and training](#timings-and-training)
- [Validation](#validation)

---

## What it was trained on

- **Catalog:** the 380 kernels of `artifacts/gfx942_attention_unified_2d.kdp.json` (bottom-right
  causal, top-left causal, full attention, and bottom-right causal with a 128-key lookahead),
  catalog fingerprint `ab5a0278…` (`engine.trained_catalog_sha256`).
- **Kernel code:** codegen fingerprint `ecb9a2eb…` at `llvm24` (`engine.trained_codegen`,
  [`tools/codegen_fingerprint.py`](../../../../../../../../../../../../../projects/hipdnn/tools/IngestorGenerator/tools/codegen_fingerprint.py)): the LLVM IR the 380 kernels lower to. A change to either
  fingerprint needs a retrain; [`tests/test_trained_rankers.py`](../../../../../../../../../../../../../projects/hipdnn/tools/IngestorGenerator/tests/test_trained_rankers.py) fails until it is done.
- **Device:** one gfx942 device with 304 CUs and 64 KiB of LDS, the only device in the data, so
  the model reads no `$device.*` feature and its calibrated estimates belong to that device.
- **Toolchain:** the code objects were compiled by CI's COMGR (AMD clang 24.0.0git, llvm-project
  `d196b6e0be62`).

## Graphs

Three shape sets from `hipdnn_corpus_gen`, SDPA forward at head size 64 or 128 without stats and
without a window, causal or not, either alignment. `sdpa_fwd` allows bottom-right alignment only
for Sq < Skv, so equal-length bottom-right prefill comes in through `--model-shapes`, from the CSVs
in `training_shapes/`. No set holds a lookahead (`right_bound` > 0): `sdpa_fwd` has no such
facet, so the lookahead kernels' rankings are extrapolated.

```
KEEP="--keep q.head_dim=64 --keep q.head_dim=128 --keep q.dtype=bf16 --keep q.dtype=fp16 \
      --keep q.generate_stats=false --keep q.window=none --keep q.value_head_dim=same"
COMMON="--operation sdpa_fwd --engine-name hipkernel:Gfx942AttentionUnified2D \
        --plugin-dir <plugins> --bench-path <build>/bin/hipdnn_bench \
        --per-combination 150 --max-bytes 4294967296 $KEEP"
hipdnn_corpus_gen $COMMON --output set-0001/sdpa_fwd --count 200  --seed 1 --include-extremes
hipdnn_corpus_gen $COMMON --output set-0002/sdpa_fwd --count 1800 --seed 2 --include-extremes \
    --exclude-corpus set-0001/sdpa_fwd/manifest.json \
    --model-shapes training_shapes/standard.csv --model-shapes training_shapes/short.csv \
    --model-share 0.3
hipdnn_corpus_gen $COMMON --output set-0003/sdpa_fwd --count 800 --seed 3 --include-extremes \
    --keep q.alignment=top_left \
    --exclude-corpus set-0001/sdpa_fwd/manifest.json \
    --exclude-corpus set-0002/sdpa_fwd/manifest.json
```

Held out, per set and regime, by `eval_slice.py choose <set>/sdpa_fwd/manifest.json` (a tenth of
each regime; `eval_slice.py holdout set-000{1,2,3}/eval_slice.json --out holdout.json`).

## Timings and training

Every kernel of each graph's cell, timed by `hipdnn_bench` on the device above: all of set-0001,
`--shard 0/2` of set-0003 and `--shard 0/4` of set-0002, 1050 graphs and 4833 rows, of which 942
graphs were trained on and 108 held out.

```
python -m uhd_gen generate --graphs set-000N/sdpa_fwd --collect-only [--shard K/N] \
    --engine hipkernel:Gfx942AttentionUnified2D --engine-id 4911043944656693173 \
    --role sort_kernel_catalog --bench <build>/bin/hipdnn_bench --plugin-dir <plugins> \
    --descriptor-tree <root> --output-dir <collection N>
python -m uhd_gen.dataset add --into <dataset> --collection <collection N> --corpus-id set-000N
python -m uhd_gen generate --dataset <dataset> --descriptor-tree <root> \
    --engine hipkernel:Gfx942AttentionUnified2D --engine-id 4911043944656693173 \
    --role sort_kernel_catalog --arch gfx942 --eval-benchmarks holdout.json \
    --metric tflops --feature-evaluator <build>/bin/hipdnn_uhd_features --no-promote \
    --feature-signature <signature.json> --output-dir <run>
```

The signature is the one `heuristic.uhd.json` records: the ten tiling knobs, the matched
`mask_type`, the graph's `diagonal_alignment` and `right_bound` (-1 when unset), the node's FLOPs
(-1 when hipDNN cannot count them) and the data type, dims and outer strides of Q, K, V and O. It
reads no attention scale (`scale_bits`, `attn_scale_value`: a second head size), no positional
`graph.tensors[N]`, `tensor_count`, `logical_bytes` or `arithmetic_intensity` (they change when
K and V are one tensor), and no KMD band field (a graph's candidates share one band, and those
fields are not UED knobs). `uhd_gen`'s defaults otherwise: LightGBM, early stopping after 50
rounds (397 trees), log-tflops target, rows grouped by graph and device. The dataset is not kept
in the repository; its training input's sha256 was `5768624483294ce3…`.

## Validation

- Offline: `uhd_gen evaluate` on the 108 held-out graphs' stored timings: mean top-1 regret 4.5%
  (static order 25.4%, the previous ranker `a1332ef3…` 8.7%).
- On the device: Stage V (`validate_l2.py`, `decide.py l2 --baseline model`) on 200 held-out
  graphs (`eval_slice.py sample ... --count 200`), against the previous ranker in the build's
  descriptor root: every gate passes. The pull request that shipped the model gives the timings.
