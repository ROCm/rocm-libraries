# How this ranker was trained

The gfx942 `sort_kernel_catalog` model of `hipkernel:Gfx942AttentionDense`: `tflops`
`948543e3-03a7-4ff1-b8bc-50424275b002` (`heuristic.uhd.json` here, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 272 kernels of `artifacts/gfx942_attention_dense.kdp.json`, catalog fingerprint
  `60c6e2fa…` (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `76edde2ef049`, the commit recorded as `trained_at` (on the SDPA
  staging branch; `refs/pull/17483/head` keeps it reachable); the training run recorded no
  earlier commit. The kernel source changed since, among others in `e08eddf5b117`, which passes
  the strides at launch, and the LLVM IR of every launch differs. The model was not retrained,
  and its record is `basis: stale` (see "Stale since" below).

## Revalidation (Stage V, 2026-12-14)

- **Build:** hipDNN with the provider at `e2f9a765a3b8` (the SDPA staging branch before it
  landed on develop; `refs/pull/17483/head` keeps it reachable). Compiled with ROCm 10.3's COMGR
  (LLVM 24 `d196b6e0be62`), its code objects for these kernels are byte-identical to those of
  the recording commit.
- **Device and toolchain:** one gfx942 device; ROCm 10.3 nightly wheels, build `10.3.0a20261203`
  (`rocm[devel]`).
- **Protocol:** the `hipdnn-uhd` skill's Stage V for `sort_kernel_catalog`: the build's descriptor
  root as shipped against a copy whose UED drops only the gfx942 binding, so the native scorer
  ranks the same packed kernels. Five interleaved rounds per graph (the arm that runs first
  alternates), the median per arm; every arm ran, with no winner record served.
- **Sample:** 200 graphs from `hipdnn_corpus_gen --operation sdpa_fwd --engine-name
  hipkernel:Gfx942AttentionDense --count 200 --seed 3612`. 125 of them offer the model more than
  one kernel (2 to 9), and the results are on those; on the other 75 both arms run the one kernel.

**Verdict:** passed, for every metric, the revalidation gate in the IngestorGenerator README,
but the model ranks one graph much slower than the native scorer does (see "Stale since"
below). The pull request that recorded this value gives the measured ratios.

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.

## Stale since `4727f43da406`

Stage V on this code found a graph the model ranks much slower than the native scorer does, in
every round. The record keeps the codegen fingerprint `a5a7cd5c…`. A release ships no stale model:
retrain or revalidate it first (IngestorGenerator README, "Trained rankers and catalog changes").
