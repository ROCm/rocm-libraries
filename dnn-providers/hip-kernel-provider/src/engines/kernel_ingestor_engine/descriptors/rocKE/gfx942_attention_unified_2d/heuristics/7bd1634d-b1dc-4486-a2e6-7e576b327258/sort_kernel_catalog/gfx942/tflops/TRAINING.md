# How this ranker was trained

The `sort_kernel_catalog` `tflops` model `a1332ef3-1a18-4777-91d6-0f4ddc5c9e7b` of
`hipkernel:Gfx942AttentionUnified2D` (`heuristic.uhd.json` here, `model.bin` in DVC). Everything a
retrain needs to reproduce it, or to compare a new model with it. The commands use the
`hipdnn-uhd` skill's tools (`projects/hipdnn/tools/ai/skills/hipdnn-uhd`); `<build>` is a hipDNN
build with the provider, `<store>` the UHD store, `<plugins>` `<build>/lib/hipdnn_plugins/engines`
and `<root>` the build's gfx942 descriptor root.

## What it was trained on

- **Catalog:** the 95 kernels of `artifacts/gfx942_attention_unified_2d.kdp.json`, catalog
  fingerprint `9885ca1a…` (`engine.trained_catalog_sha256`).
- **Kernel code:** the codegen fingerprint in `engine.trained_codegen` at `llvm24`
  (`tools/codegen_fingerprint.py`): the code the 95 kernels compile from. Trained at
  `44b66c265aab` (`trained_at`; on the SDPA staging branch, kept reachable by
  `refs/pull/17483/head`) with fingerprint `59755a76…`, then re-recorded three times without a
  retrain, the kernels' instructions unchanged each time:
  - `9eda1554…`: the merged tree renamed LLVM IR local values.
  - `252235b7…`: a K/V page is addressed by a plain `getelementptr` instead of an `inbounds`
    one, and the module carries LLVM 24's datalayout (all 95 code objects byte-identical before
    and after, compiled with one COMGR).
  - `ddccd20d…`: the fingerprint moved from the IR alone to the packer's code-object identity
    (IR, COMGR ISA name and options); the same catalog gives `252235b7…` under the old formula.

  The re-record rests on the machine code: compiled at `44b66c265aab` and at the recording
  commit with ROCm 10.3's COMGR (LLVM 24 `d196b6e0be62`), every kernel's instructions are
  identical. The code objects differ only in
  one kernel argument's name in the AMDGPU metadata (`qq_bias_stride_0` became
  `qq_bias_stride0`) and, in 2 of them, the section offsets that the shorter note shifts. Any
  other change to either fingerprint needs a retrain, or a re-record as the IngestorGenerator
  README describes; `tests/test_trained_rankers.py` fails until it is done or the
  record is marked stale.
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

3200 graphs. Held out, per set and regime, by `eval_slice.py choose <set>/sdpa_fwd/manifest.json
--fraction 0.1 --seed 0`: 20 + 200 + 100 = 320 graphs, never trained on (`eval_slice.py holdout
set-000{1,2,3}/eval_slice.json --out holdout.json`).

## Timings and training

Every kernel of each graph's cell, timed by `hipdnn_bench` on the device above (13,497 rows over
the 2880 training graphs), then one model per metric:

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

`uhd_gen`'s defaults: LightGBM, up to 500 boosting rounds with early stopping after 50 (148
trees), log-tflops target, rows grouped by graph and device. The dataset itself is not kept in
the repository; its training input's sha256 was `101cc569dcd2d6c7…`, and the commands above
rebuild it on the same device and toolchain.

## Validation

- Offline: `uhd_gen evaluate` on the 320 held-out graphs' stored timings, against the native
  scorer (`native_offline.py`).
- On the device: Stage V (`decide.py l2 --baseline native`) on 200 held-out graphs
  (`eval_slice.py sample ... --count 200 --seed 0`). Both arms use one build: its descriptor
  root as shipped, and a copy of that root whose UED drops only the gfx942
  `sort_kernel_catalog` binding, so the native scorer ranks the same packed kernels. Five
  interleaved rounds per graph (the arm that runs first alternates), the median per arm. The
  pull request that shipped the model gives the results.
