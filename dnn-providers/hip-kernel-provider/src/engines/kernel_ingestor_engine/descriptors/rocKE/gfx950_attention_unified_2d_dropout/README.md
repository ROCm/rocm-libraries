# gfx950_attention_unified_2d_dropout

The dropout kernels of `hipkernel:Gfx950AttentionUnified2D`, a satellite bundle of `../gfx950_attention_unified_2d/`:
the same engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx950/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx950 only.
- Variants: 88, the 22 home cells the prefill shape corpus reaches with dropout on, in both forms and with and without
  LSE, at the home's default geometry (the manifest lists the cells). Head counts are baked, as in the home: other
  head configurations with dropout are declined.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx950`, SdpaSemanticsRegister SEM-015) and the
  explicit mask (KMD `dropout_mask` 1, `..._dropout_mask.gfx950`); the native matcher pairs a graph only with kernels of
  its form (`packs/AttentionDropout.hpp`). The LSE twins (`emit_lse` 1) write the pre-dropout stats head-major.
- A Philox graph may also name an `rng_dump`, written after the attention launch by `../attention_dropout_dump/`.
- Dropout requests these kernels cannot serve are declined at graph match; the cases, each beside an accepted
  control, are `DeclinesEachDropoutTheKernelsCannotServe` in
  `src/tests/engines/kernel_ingestor_engine/packs/TestUnifiedAttention2DDropout.cpp`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx950_attention_unified_2d.kdp.json` | DVC | 134 KB, the 88 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attention_unified_2d_dropout.yaml`; its
  manifest `gfx950_attention_unified_2d_dropout.engine.yaml` states how the cells are chosen. The engine block equals
  the home's; generate.py checks it and reuses the home's engine ids.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
