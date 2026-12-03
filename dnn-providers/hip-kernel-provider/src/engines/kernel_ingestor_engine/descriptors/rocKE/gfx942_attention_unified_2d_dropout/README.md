# gfx942_attention_unified_2d_dropout

The dropout kernels of `hipkernel:Gfx942AttentionUnified2D`, a satellite bundle of `../gfx942_attention_unified_2d/`:
the same engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx942/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx942 only.
- Variants: 18, the 9 home cells the prefill shape corpus reaches with dropout on, each in the two dropout forms, all
  bottom-right causal at the home's default geometry for their head size (transposed 32x32x8 MFMA, `block_size` 16;
  head_size 128: 2 warps x 32 rows, KV tile 32; head_size 64: 4 warps x 32 rows, KV tile 64). Cells: BF16 and FP16
  head_size 128 at GQA ratios 1, 4, 8 and 16; BF16 head_size 64 at ratio 8. As in the home, a variant bakes only the
  ratio and serves every head pair of it; other cells with dropout are declined.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx942`): the mask is drawn in the kernel from the graph's
  probability, seed and offset (SdpaSemanticsRegister SEM-015). Explicit mask (KMD `dropout_mask` 1,
  `..._dropout_mask.gfx942`): the kernel reads the graph's dropout mask and scale tensors. The output is scaled by
  1/(1-p). No LSE output, as in the home.
- The native matcher pairs a dropout graph only with the kernels of its form and a graph without dropout only with
  the home's (`packs/AttentionDropout.hpp`, `candidateDropoutForm`); the form's arguments follow the kernel's 21
  (`gfx942Unified2DKernelSignature`).
- A Philox graph may also name an `rng_dump`, written after the attention launch by `../attention_dropout_dump/`.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_unified_2d.kdp.json` | DVC | 34 KB, the 18 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_unified_2d_dropout.yaml`; its
  manifest `gfx942_attention_unified_2d_dropout.engine.yaml` states how the cells are chosen. The engine block equals
  the home's; generate.py checks it and reuses the home's engine ids.
- The home's score order (light narrow geometry, production stack, default geometry) has one kernel per cell and form
  to rank here.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
