# How this ranker was trained

The gfx942 `sort_kernel_catalog` model of `hipkernel:Gfx942AttentionDense`: `tflops`
`948543e3-03a7-4ff1-b8bc-50424275b002` (`heuristic.uhd.json` here, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 272 kernels of `artifacts/gfx942_attention_dense.kdp.json`, catalog fingerprint
  `60c6e2fa…` (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `76edde2ef049` (#14904), the commit recorded as `trained_at`; the
  training run recorded no earlier commit. The kernel source changed since, among others in
  #16327, which passes the strides at launch, and the LLVM IR of every launch differs. The model
  was not retrained: the codegen fingerprint in `engine.trained_codegen`, `a5a7cd5c…`, is the
  code at the recording commit, with `basis: revalidated`, because the model passed Stage V on
  that code (below). Any other change to either fingerprint needs a retrain, a re-record or
  another revalidation, as the IngestorGenerator README describes; `tests/test_trained_rankers.py`
  fails until it is done.

## Revalidation (Stage V, 2026-12-14)

- **Build:** hipDNN with the provider at `e2f9a765a3b8` (the SDPA staging branch before #17483
  brought it to develop). Compiled with ROCm 10.3's COMGR (LLVM 24 `d196b6e0be62`), its code
  objects for these kernels are byte-identical to those of the recording commit.
- **Device and toolchain:** one gfx942 device; ROCm 10.3 nightly wheels, build `10.3.0a20261203`
  (`rocm[devel]`).
- **Protocol:** the `hipdnn-uhd` skill's Stage V for `sort_kernel_catalog`: the build's descriptor
  root as shipped against a copy whose UED drops only the gfx942 binding, so the native scorer
  ranks the same packed kernels. Five interleaved rounds per graph (the arm that runs first
  alternates), the median per arm; every arm ran, with no winner record served.
- **Sample:** 200 graphs from `hipdnn_corpus_gen --operation sdpa_fwd --engine-name
  hipkernel:Gfx942AttentionDense --count 200 --seed 3612`. 125 of them offer the model more than
  one kernel (2 to 9), and the results are on those; on the other 75 both arms run the one kernel.

Model time over native time per graph (below 1 is faster):

| Metric | Graphs | Geomean | > 5% faster | > 5% slower | Worst |
|---|---|---|---|---|---|
| `tflops` | 125 | 0.882 | 52 | 7 | 2.13× (a short bf16 GQA append at batch 3) |

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.
