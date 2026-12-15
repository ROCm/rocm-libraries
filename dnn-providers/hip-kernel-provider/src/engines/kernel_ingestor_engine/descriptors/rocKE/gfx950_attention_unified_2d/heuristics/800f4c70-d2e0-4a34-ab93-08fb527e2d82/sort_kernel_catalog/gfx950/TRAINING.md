# How this ranker was trained

The gfx950 `sort_kernel_catalog` models of `hipkernel:Gfx950AttentionUnified2D`: `tflops`
`af8bdded-7551-437e-82d9-2c2f7c070dca` and `time` `d83da43e-f23a-4216-ba8a-8c047880a8f2`
(`heuristic.uhd.json` in each metric's directory, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 420 kernels of `artifacts/gfx950_attention_unified_2d.kdp.json`, catalog
  fingerprint `4fabc35d…` (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `70f539db8890` (#15113), the commit recorded as `trained_at`; the
  training run recorded no earlier commit. The kernel source changed since, among others in
  #14967, which bounds the K/V and block-table reads, and the LLVM IR of every launch differs. The
  models were not retrained: the codegen fingerprint in `engine.trained_codegen`, `ec29eea4…`, is
  the code at the recording commit, with `basis: revalidated`, because the models passed Stage V
  on that code (below). Any other change to either fingerprint needs a retrain, a re-record or
  another revalidation, as the IngestorGenerator README describes; `tests/test_trained_rankers.py`
  fails until it is done.

## Revalidation (Stage V, 2026-12-14)

- **Build:** hipDNN with the provider at `e2f9a765a3b8` (the SDPA staging branch before #17483
  brought it to develop). Compiled with ROCm 10.3's COMGR (LLVM 24 `d196b6e0be62`), its code
  objects for these kernels are byte-identical to those of the recording commit.
- **Device and toolchain:** one gfx950 device; ROCm 10.3 nightly wheels, build `10.3.0a20261203`
  (`rocm[devel]`).
- **Protocol:** the `hipdnn-uhd` skill's Stage V for `sort_kernel_catalog`: the build's descriptor
  root as shipped against a copy whose UED drops only the gfx950 binding, so the native scorer
  ranks the same packed kernels. Five interleaved rounds per graph (the arm that runs first
  alternates), the median per arm; every arm ran, with no winner record served.
- **Sample:** a graph matches one cell of the catalog (the kernel metadata without the UED's
  knobs), and only 21 of its 396 cells hold more than one kernel, the cells #15113 trained on. 252
  graphs, 12 per multi-variant cell: shapes drawn by a seeded script (half equal-length prefill
  with S from 64 to 4096, half append with Skv from 256 to 8192 and Sq from 16 to 512; batch 1 to
  32, at most 64k KV tokens per graph), made into graphs by `hipdnn_corpus_gen --model-shapes
  <csv> --model-share 1 --sweep-share 0 --kernel-share 0`. Every graph offers the model 2 or 3
  kernels.

Model time over native time per graph (below 1 is faster):

| Metric | Graphs | Geomean | > 5% faster | > 5% slower | Worst |
|---|---|---|---|---|---|
| `tflops` | 252 | 0.980 | 32 | 1 | 1.17× |
| `time` | 252 | 0.982 | 30 | 0 | 1.04× |

A first sample of 200 graphs drawn over the whole engine read 1.000: none of them fell in a
multi-variant cell, so the model never chose.

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.
