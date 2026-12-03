# gfx942_attention_dense_dropout

The dropout kernels of `hipkernel:Gfx942AttentionDense`, a satellite bundle of `../gfx942_attention_dense/`: the same
engine, dispatch and KMD (the descriptors live there), with a KDP of its own. Built by rocKE
(`kernels/gfx942/attention_dense.py`, builder `build_attention_dense`, spec `dropout` or `dropout_mask`).

## Coverage

- Architecture: gfx942 only.
- Variants: 36, nine cells in each of the two dropout forms, each with its `emit_lse` twin. On the `qb_minor` grid:
  BF16 head_size 64 causal and non-causal at tile 128/64, BF16 head_size 64 causal at 256/64. On the persistent grid
  (304 CTAs, `persist_decode` pinned as in the home: `bt_hkv_minor` causal, `qb_major` non-causal): BF16 head_size
  128 causal and non-causal and FP16 head_size 128 causal at 128/64, BF16/FP16 head_size 128 causal at 256/64, and
  BF16 head_size 128 causal at 256/64 with `causal_diag_split`. These are the kernels rocKE's dispatch picks for the
  prefill shape corpus with dropout on. Head counts, batch and sequence lengths are kernargs, as in the home, so every
  shape the tile divides is served.
- Forms: Philox (KMD `dropout` 1, kernel names `..._dropout.gfx942`): the mask is drawn in the kernel from the graph's
  probability, seed and offset (SdpaSemanticsRegister SEM-015). Explicit mask (KMD `dropout_mask` 1,
  `..._dropout_mask.gfx942`): the kernel reads the graph's dropout mask and scale tensors. The output is scaled by
  1/(1-p); the `emit_lse` variants write the pre-dropout LSE.
- Plans save under `hipkernel.gfx942_attention_dense.dispatch.dropout.v1` (Philox) and `.dispatch.dropout_mask.v1`
  (mask). The native matcher pairs a dropout graph only with the kernels of its form and a graph without dropout only
  with the home's (`packs/AttentionDropout.hpp`, `candidateDropoutForm`).
- A graph that also writes an `rng_dump` (`../attention_dropout_dump/`) is saved without its plan: its engine details
  lack the plan-serialization note, since the dump is a second launch that a saved plan cannot restore.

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
