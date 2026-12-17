# How this ranker was trained

The `sort_kernel_catalog` `tflops` model `ced4e2d1-e66a-4ab5-bfb2-fa3626f881d8` of
`hipkernel:Gfx942AttentionUnified3d` (`heuristic.uhd.json` here, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 560 kernels (1120 segment and reduce launches) of
  `artifacts/gfx942_attention_unified3d.kdp.json`, catalog fingerprint `25a902ef…`
  (`engine.trained_catalog_sha256`).
- **Kernel code:** the codegen fingerprint in `engine.trained_codegen` at `llvm24`
  (`tools/codegen_fingerprint.py`). The model was installed by `886472ee28f7`, the commit
  recorded as `trained_at`; the training run recorded no earlier commit. Its
  fingerprint, `4acc4899…`, was first recorded after the training, with `basis: re-recorded`.
  The value moved in two steps: from `886472ee28f7` to `e2f9a765a3b8` (the SDPA staging
  branch before it landed on develop; `refs/pull/17483/head` keeps it reachable) the IR's local
  value and label names changed, and `6ae123bdc5ce` bounded paged K/V reads past the sequence,
  which no kernel of this catalog uses (each reads a strided cache); from there to the
  recording commit only LLVM 24's datalayout changed.

  The re-record rests on the machine code: compiled at `886472ee28f7` and at the recording
  commit with ROCm 10.3's COMGR (LLVM 24 `d196b6e0be62`), every launch's instructions are
  identical. The code objects differ only in
  one kernel argument's name in the AMDGPU metadata (`qq_bias_stride_0` became
  `qq_bias_stride0`) and, in 126 of them, the section offsets that the shorter note shifts. Any
  other change to either fingerprint needs a retrain, or a re-record as the IngestorGenerator
  README describes; `tests/test_trained_rankers.py` fails until it is done or the
  record is marked stale.
