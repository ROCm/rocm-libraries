# How this ranker was trained

The `gfx950` `sort_kernel_catalog` model `8b6c4f63-6c5a-4206-941a-da5c14a10aff` of the `main` slot of
`hipkernel:AttentionGeneralBwd` (`heuristic.uhd.json` here, `model.bin` in DVC). It is bound in
`descriptor-packaging/tools/general_bwd_trained_rankers.yaml`, which `general_bwd_catalog.py`
copies into the slot of `configs/attention_general_bwd.yaml`.

## What it was trained on

- **Catalog:** the `main` slot kernels of `attention_general_bwd_main_gfx950.kdp.json` and `attention_general_bwd_main_splitdq_gfx950.kdp.json`, catalog fingerprint `329334a3…`
  (`trained_catalog_sha256`).
- **Kernel code:** the codegen fingerprint in `trained_codegen` at `llvm24`
  (`tools/codegen_fingerprint.py`; 864 launches built from 241 distinct code objects). The model
  was installed by `9536c09500f4`, the commit recorded as `trained_at` (on the SDPA staging
  branch; `refs/pull/17483/head` keeps it reachable); the training run recorded no earlier
  commit. Its fingerprint, `23deb0b2…`, was first recorded after the training, with
  `basis: re-recorded`. Method: code-object equality. Every launch was built at
  `9536c09500f4` and at the recording commit and compiled with ROCm 10.3's COMGR (LLVM 24
  `d196b6e0be62`); each code object's sha256 is equal. Any other change to either fingerprint
  needs a retrain, or a re-record as the IngestorGenerator README describes;
  `tests/test_trained_rankers.py` fails until it is done or the
  record is marked stale.
