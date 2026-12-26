# How this ranker was trained

The gfx950 `sort_kernel_catalog` models of `hipkernel:Gfx950AttentionUnified3D`: `tflops`
`80b57cd6-ce8f-41cd-9a8e-18e0b1862304` and `time` `a6acccb8-8263-41f3-98c0-ad7e29918422`
(`heuristic.uhd.json` in each metric's directory, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 239 kernels (478 segment and reduce launches) of
  `artifacts/gfx950_attention_unified_3d.kdp.json`, catalog fingerprint `50d89545…`
  (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `70f539db8890`, the commit recorded as `trained_at`; the
  training run recorded no earlier commit. The kernel source changed since, among others in
  `6ae123bdc5ce`, which bounds the K/V and block-table reads, and the LLVM IR of every launch
  differs. The models were not retrained: the codegen fingerprint in `engine.trained_codegen`,
  `1ab68ea5…`, is the code at the recording commit, with `basis: revalidated`, because the models
  passed Stage V on that code (below). Any other change to either fingerprint needs a retrain, a
  re-record or another revalidation, as the IngestorGenerator README describes;
  `tests/test_trained_rankers.py` fails until it is done or the
  record is marked stale.

## Revalidation (Stage V, 2026-12-14)

- **Build:** hipDNN with the provider at `e2f9a765a3b8` (the SDPA staging branch before it
  landed on develop; `refs/pull/17483/head` keeps it reachable). Compiled with ROCm 10.3's COMGR
  (LLVM 24 `d196b6e0be62`), its code objects for these kernels are byte-identical to those of
  the recording commit.
- **Device and toolchain:** one gfx950 device; ROCm 10.3 nightly wheels, build `10.3.0a20261203`
  (`rocm[devel]`).
- **Protocol:** the `hipdnn-uhd` skill's Stage V for `sort_kernel_catalog`: the build's descriptor
  root as shipped against a copy whose UED drops only the gfx950 binding, so the native scorer
  ranks the same packed kernels. Five interleaved rounds per graph (the arm that runs first
  alternates), the median per arm; every arm ran, with no winner record served.
- **Sample:** a graph matches one cell of the catalog (the kernel metadata without the UED's
  knob, `num_segments`), and only 5 of its 232 cells hold more than one kernel, the cells the
  models were trained on (bf16, head size 128, bottom-right causal, the decode grid). 200 graphs,
  40 per multi-variant cell, with the shapes in `revalidation_shapes/shapes.csv`: decode shapes
  drawn by a script seeded with 3611 (one query token, Skv from 512 to 32768, batch 1 to 64, at
  most 256k KV tokens per graph), made into graphs by `hipdnn_corpus_gen --model-shapes
  revalidation_shapes/shapes.csv --model-share 1 --sweep-share 0 --kernel-share 0`. Every graph
  offers the model 2 or 3 kernels.

**Verdict:** passed, for every metric, the revalidation gate in the IngestorGenerator README.
The pull request that recorded this value gives the measured ratios.

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.
