# gfx942_attention_dense_dropout

The dropout kernels of `hipkernel:Gfx942AttentionDense`, a satellite bundle of `../gfx942_attention_dense/`: the same
engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx942/attention_dense.py`, builder `build_attention_dense`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx942 only.
- Variants: 36, the cells rocKE's dispatch picks for the prefill shape corpus with dropout on, in both forms and with
  their `emit_lse` twins (the manifest lists the cells). Head counts, batch and sequence lengths are kernargs, as in
  the home.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx942`, SdpaSemanticsRegister SEM-015) and the
  explicit mask (KMD `dropout_mask` 1, `..._dropout_mask.gfx942`); the native matcher pairs a graph only with kernels of
  its form (`packs/AttentionDropout.hpp`). The `emit_lse` variants write the pre-dropout LSE.
- Plans save under `hipkernel.gfx942_attention_dense.dispatch.dropout.v1` and `.dispatch.dropout_mask.v1`; a graph
  that also writes an `rng_dump` (`../attention_dropout_dump/`) is saved without its plan.
- Dropout requests these kernels cannot serve are declined at graph match, with the cause in the log; the cases,
  each beside an accepted control, are `DeclinesEachDropoutTheKernelsCannotServeByItsCause` in
  `src/tests/engines/kernel_ingestor_engine/packs/TestAttentionDenseMatchers.cpp`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_dense.kdp.json` | DVC | 107 KB, the 36 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_dense_dropout.yaml`; its manifest
  `gfx942_attention_dense_dropout.engine.yaml` states how the cells are chosen. The engine block equals the home's;
  generate.py checks it and reuses the home's engine ids.
- `use_cfvst` and `use_exp2_fast` are pinned in the specs to the values the kernel resolves (the manifest says why).
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
