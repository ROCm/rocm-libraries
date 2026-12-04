# gfx942_attention_dense_alibi

The ALiBi kernels of `hipkernel:Gfx942AttentionDense`, a satellite bundle of `../gfx942_attention_dense/`: the same
engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx942/attention_dense.py`, builder `build_attention_dense`, `use_alibi`).

## Coverage

- Architecture: gfx942 only.
- Variants: 88, KMD `use_alibi` 1, 44 at each of the 128/64 and 256/64 tiles: one-CTA-per-block grids for every head
  size (D64, D128), dtype, window (none, 128, 512, 1024, 2048) and `emit_lse` (40), and the D128 persistent grid for
  each dtype and `emit_lse` without a window (4). The grids follow the home catalog's at each tile: `qb_minor`, except
  `bt_hkv_minor` for the window-free 256/64 kernels (`qb_minor` is the slower order there). seqlen_q and seqlen_kv
  must be multiples of 128 and 64; the 256/64 kernels serve seqlen_q multiples of 256, where the trained ranker picks
  between the two tiles.
- Differences from the home catalog's causal kernels, which the trained ranker also sees: the home adds the 64/64
  and 256/32 tiles, serves windows at 64/64, 256/32 and 256/64 but not at 128/64 (the satellite serves them at
  128/64 and 256/64), carries `hq_minor_swz` and more persistent decodes at 256/64, and several body-lever variants
  per cell (the satellite: one kernel per cell and grid).
- ALiBi (`alibi_mask`): hipDNN's slopes (SdpaSemanticsRegister SEM-021), computed in the kernel from the query head
  count; the launch passes a null `alibi_slopes_ptr`. Top-left causal band only (any left window, no right bound),
  the one band hipDNN defines ALiBi on.
- Layouts: as in the home. The kernels take `alibi_slopes_ptr` after the shape and any fast-division pairs, before
  any `lse_ptr`, and the twelve Q/K/V/O strides last, and read the strides under the home's rule, so a strided ALiBi
  graph is served wherever its plain twin is. Plans save under `hipkernel.gfx942_attention_dense.dispatch.alibi.v1`.
- The native matcher pairs an ALiBi graph only with these kernels and a plain graph only with the home's
  (`packs/Gfx942AttentionDenseNative.cpp`).

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_dense.kdp.json` | DVC | the 88 variants; same KDP name as the home's, its own ids. Pointer: `artifacts.dvc` |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_dense_alibi.yaml` (the engine
  block equals the home's; generate.py checks it and reuses the home's engine ids).
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
