# How this ranker was trained

The gfx950 `sort_kernel_catalog` models of `hipkernel:Gfx950AttentionDense`: `tflops`
`a1e85dc0-4c37-495a-b8d3-5b49a1b5f8f8` and `time` `83088640-725f-4fd2-8e3b-1259b7ebb898`
(`heuristic.uhd.json` in each metric's directory, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 60 kernels of `artifacts/gfx950_attention_dense.kdp.json`, catalog fingerprint
  `520640f5…` (`engine.trained_catalog_sha256`).
- **Kernel code:** trained at `76edde2ef049`, the commit recorded as `trained_at` (on the SDPA
  staging branch; `refs/pull/17483/head` keeps it reachable); the training run recorded no
  earlier commit. The kernel source changed since, among others in `e08eddf5b117`, which passes
  the strides at launch, and the LLVM IR of every launch differs. The models were not
  retrained: the codegen fingerprint in `engine.trained_codegen`, `47ecad83…`, is the code at
  the recording commit, with `basis: revalidated`, because the models passed Stage V on that
  code (below). Any other change to either fingerprint needs a retrain, a re-record or another
  revalidation, as the IngestorGenerator README describes; `tests/test_trained_rankers.py`
  fails until it is done or the record is marked stale.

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
- **Sample:** 200 graphs from `hipdnn_corpus_gen --operation sdpa_fwd --engine-name
  hipkernel:Gfx950AttentionDense --count 200 --seed 3611`. 143 of them offer the model more than
  one kernel (2 to 7), and the results are on those; on the other 57 both arms run the one kernel.

**Verdict:** passed, for every metric, the revalidation gate in the IngestorGenerator README.
The pull request that recorded this value gives the measured ratios.

The training data is not kept, so the sample cannot be shown to be held out; it is seeded and
drawn independently of the training corpora.
