# gfx942_attention_unified_2d_dropout

The dropout kernels of `hipkernel:Gfx942AttentionUnified2D`, a satellite bundle of `../gfx942_attention_unified_2d/`:
the same engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx942/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx942 only.
- Variants: 18, the 9 home cells the prefill shape corpus reaches with dropout on, in both forms, at the home's default
  geometry (the manifest lists the cells). A variant bakes only the GQA ratio, as in the home; other cells with
  dropout are declined.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx942`, SdpaSemanticsRegister SEM-015) and the
  explicit mask (KMD `dropout_mask` 1, `..._dropout_mask.gfx942`); the native matcher pairs a graph only with kernels of
  its form (`packs/AttentionDropout.hpp`). No LSE output, as in the home.
- A Philox graph may also name an `rng_dump`, written after the attention launch by `../attention_dropout_dump/`.
- Dropout requests these kernels cannot serve are declined at graph match; the cases, each beside an accepted
  control, are `DeclinesEachDropoutTheKernelsCannotServe` in
  `src/tests/engines/kernel_ingestor_engine/packs/TestUnifiedAttention2DDropout.cpp`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_unified_2d.kdp.json` | DVC | 34 KB, the 18 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_unified_2d_dropout.yaml`; its
  manifest `gfx942_attention_unified_2d_dropout.engine.yaml` states how the cells are chosen. The engine block equals
  the home's; generate.py checks it and reuses the home's engine ids.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
