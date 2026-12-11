# gfx950_attention_dense_dropout

The dropout kernels of `hipkernel:Gfx950AttentionDense`, a satellite bundle of `../gfx950_attention_dense/`: the same
engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx950/attention_dense.py`, builder `build_attention_dense`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx950 only.
- Variants: 14, the home variants the prefill shape corpus reaches with dropout on, in both forms (the manifest lists
  them). Head counts are kernargs, as in the home.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx950`, SdpaSemanticsRegister SEM-015) and the
  explicit mask (KMD `dropout_mask` 1, `..._dropout_mask.gfx950`); the native matcher pairs a graph only with kernels of
  its form (`packs/AttentionDropout.hpp`). No stats output.
- Plans save under `hipkernel.gfx950_attention_dense.dispatch.dropout.v1` and `.dispatch.dropout_mask.v1`; a graph
  that also writes an `rng_dump` (`../attention_dropout_dump/`) is saved without its plan.
- Dropout requests these kernels cannot serve are declined at graph match, with the cause in the log; the cases,
  each beside an accepted control, are `DeclinesEachDropoutTheKernelsCannotServeByItsCause` in
  `src/tests/engines/kernel_ingestor_engine/packs/TestAttentionDenseMatchers.cpp`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx950_attention_dense.kdp.json` | DVC | 24 KB, the 14 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attention_dense_dropout.yaml`; its manifest
  `gfx950_attention_dense_dropout.engine.yaml` states how the cells are chosen. The engine block equals the home's;
  generate.py checks it and reuses the home's engine ids.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
