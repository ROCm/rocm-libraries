# gfx950_attention_unified_2d_dropout

The dropout kernels of `hipkernel:Gfx950AttentionUnified2D`, a satellite bundle of `../gfx950_attention_unified_2d/`:
the same engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx950/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx950 only.
- Variants: 88, the 22 home cells the prefill shape corpus reaches with dropout on, each in the two dropout forms and
  with and without LSE, all at the home's default geometry (narrow 16x16 MFMA, 4 warps x 16 rows, KV tile 64,
  `block_size` 16). Cells: BF16 head_size 128 with (query, KV) heads (128, 8) and (64, 8) bottom-right causal and
  unmasked, (28, 4), (32, 32), (32, 8), (40, 40), (40, 8), (48, 8), (64, 4), (96, 8) bottom-right causal; BF16
  head_size 64 (64, 8) bottom-right causal and unmasked; FP16 head_size 128 (128, 8), (28, 4), (32, 32), (32, 8),
  (40, 40), (40, 8), (64, 4), (64, 8) bottom-right causal. Head counts are baked, as in the home: other head
  configurations with dropout are declined.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx950`): the mask is drawn in the kernel from the graph's
  probability, seed and offset (SdpaSemanticsRegister SEM-015). Explicit mask (KMD `dropout_mask` 1,
  `..._dropout_mask.gfx950`): the kernel reads the graph's dropout mask and scale tensors. The output is scaled by
  1/(1-p).
- LSE twins (`..._lsehm_dropout*`, KMD `emit_lse` 1) also write the stats output head-major ([B, Hq, S, 1]), from the
  scores before dropout.
- The native matcher pairs a dropout graph only with the kernels of its form and a graph without dropout only with
  the home's (`packs/AttentionDropout.hpp`, `candidateDropoutForm`); the form's arguments follow the kernel's 18
  (`unified2DKernelSignature`).
- A Philox graph may also name an `rng_dump`, written after the attention launch by `../attention_dropout_dump/`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx950_attention_unified_2d.kdp.json` | DVC | 134 KB, the 88 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attention_unified_2d_dropout.yaml`; its
  manifest `gfx950_attention_unified_2d_dropout.engine.yaml` states how the cells are chosen. The engine block equals
  the home's; generate.py checks it and reuses the home's engine ids.
- The home's trained rankers never rank these kernels: the matcher splits on the dropout form, one kernel per cell,
  LSE and form here.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
