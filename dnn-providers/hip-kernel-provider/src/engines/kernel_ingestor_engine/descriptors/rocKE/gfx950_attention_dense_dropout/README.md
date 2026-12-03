# gfx950_attention_dense_dropout

The dropout kernels of `hipkernel:Gfx950AttentionDense`, a satellite bundle of `../gfx950_attention_dense/`: the same
engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx950/attention_dense.py`, builder `build_attention_dense`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx950 only.
- Variants: 14, seven home variants in each of the two dropout forms, on the `qb_minor` grid: BF16 head_size 64
  causal and non-causal, BF16 head_size 128 causal and non-causal, FP16 head_size 128 causal, all at tile 256/64, and
  BF16/FP16 head_size 128 causal at 128/64. These are the home variants the prefill shape corpus reaches with dropout
  on. Head counts are kernargs, as in the home, so every head configuration is served.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx950`): the mask is drawn in the kernel from the graph's
  probability, seed and offset (SdpaSemanticsRegister SEM-015). Explicit mask (KMD `dropout_mask` 1,
  `..._dropout_mask.gfx950`): the kernel reads the graph's dropout mask and scale tensors. The output is scaled by
  1/(1-p); no stats output.
- Plans save under `hipkernel.gfx950_attention_dense.dispatch.dropout.v1` (Philox) and `.dispatch.dropout_mask.v1`
  (mask). The native matcher pairs a dropout graph only with the kernels of its form and a graph without dropout only
  with the home's (`packs/AttentionDropout.hpp`, `candidateDropoutForm`).
- A graph that also writes an `rng_dump` (`../attention_dropout_dump/`) is saved without its plan: its engine details
  lack the plan-serialization note, since the dump is a second launch that a saved plan cannot restore.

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
