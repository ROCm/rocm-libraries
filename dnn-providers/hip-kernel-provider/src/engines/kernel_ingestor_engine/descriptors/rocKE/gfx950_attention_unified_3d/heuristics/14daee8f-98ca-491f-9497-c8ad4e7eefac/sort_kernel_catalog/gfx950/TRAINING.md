# How this ranker was trained

The gfx950 `sort_kernel_catalog` models of `hipkernel:Gfx950AttentionUnified3D`: `tflops`
`80b57cd6-ce8f-41cd-9a8e-18e0b1862304` and `time` `a6acccb8-8263-41f3-98c0-ad7e29918422`
(`heuristic.uhd.json` in each metric's directory, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 239 kernels (478 segment and reduce launches) of
  `artifacts/gfx950_attention_unified_3d.kdp.json`, catalog fingerprint `50d89545…`
  (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `70f539db8890` (#15113), the commit recorded as `trained_at`; the
  training run recorded no earlier commit. The kernel source changed since, among others in
  #14967, which bounds the K/V and block-table reads, and the LLVM IR of every launch differs. The
  models were not retrained: the codegen fingerprint in `engine.trained_codegen`, `1ab68ea5…`, is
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
- **Sample:** a graph matches one cell of the catalog (the kernel metadata without the UED's knob,
  `num_segments`), and only 5 of its 232 cells hold more than one kernel, the cells #15113 trained
  on (bf16, head size 128, bottom-right causal, the decode grid). 200 graphs, 40 per multi-variant
  cell: decode shapes drawn by a seeded script (one query token, Skv from 512 to 32768, batch 1 to
  64, at most 256k KV tokens per graph), made into graphs by `hipdnn_corpus_gen --model-shapes
  <csv> --model-share 1 --sweep-share 0 --kernel-share 0`. Every graph offers the model 2 or 3
  kernels.

Model time over native time per graph (below 1 is faster):

| Metric | Graphs | Geomean | > 5% faster | > 5% slower | Worst |
|---|---|---|---|---|---|
| `tflops` | 200 | 0.895 | 58 | 1 | 1.06× |
| `time` | 200 | 0.896 | 56 | 4 | 1.09× |

A first sample of 200 graphs drawn over the whole engine read 0.993: only 17 of them fell in a
multi-variant cell.

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.
