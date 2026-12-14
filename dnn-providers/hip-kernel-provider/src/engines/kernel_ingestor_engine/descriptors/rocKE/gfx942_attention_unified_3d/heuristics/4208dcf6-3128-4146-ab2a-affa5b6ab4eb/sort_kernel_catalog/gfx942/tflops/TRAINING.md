# How this ranker was trained

The `sort_kernel_catalog` `tflops` model `ced4e2d1-e66a-4ab5-bfb2-fa3626f881d8` of
`hipkernel:Gfx942AttentionUnified3d` (`heuristic.uhd.json` here, `model.bin` in DVC).

## What it was trained on

- **Catalog:** the 560 kernels (1120 segment and reduce launches) of
  `artifacts/gfx942_attention_unified3d.kdp.json`, catalog fingerprint `25a902ef…`
  (`engine.trained_catalog_sha256`).
- **Kernel code:** the codegen fingerprint in `engine.trained_codegen` at `llvm24`
  (`tools/codegen_fingerprint.py`). The model was installed by `886472ee28f7` (#15102), the
  commit recorded as `trained_at`; the training run recorded no earlier commit. Its
  fingerprint, `4acc4899…`, was first recorded after the training, with `basis: re-recorded`,
  in two steps, each one of the IngestorGenerator README's methods:
  - from `886472ee28f7` to `e2f9a765a3b8` (the SDPA staging branch before #17483 brought it to
    develop), normalized-IR equality: the LLVM IR of every launch is equal once local value and
    label names are renumbered, and the ISA name and COMGR options are equal. The kernel source
    changed in between (#14967 bounds paged K/V reads past the sequence), but only for paged
    KV layouts, and every kernel of this catalog reads a strided cache;
  - from there to the recording commit, code-object equality: the IR changed only in LLVM 24's
    datalayout, and all 1120 code objects are byte-identical.

  Compiled at `886472ee28f7` and at the recording commit with ROCm 10.3's COMGR (LLVM 24
  `d196b6e0be62`), every launch's instructions are identical. The code objects differ only in
  one kernel argument's name in the AMDGPU metadata (`qq_bias_stride_0` became
  `qq_bias_stride0`) and, in 126 of them, the section offsets that the shorter note shifts. Any
  other change to either fingerprint needs a retrain, or a re-record as the IngestorGenerator
  README describes; `tests/test_trained_rankers.py` fails until it is done.
