# gfx942_attention_unified_2d

Paged unified-attention prefill (vLLM's `unified_attention`) for gfx942, built by rocKE
(`kernels/gfx942/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`).
Engine: `hipkernel:Gfx942AttentionUnified2D`.

A hipDNN SDPA graph is dense, so the engine serves the graph's contiguous BSHD K/V as a paged
cache with an identity block table and stages that table, `seq_lens` and `query_start_len` in the
plan's workspace (`packs/Gfx942AttentionUnified2DGeometry.hpp`).

## Coverage

- Architecture: gfx942 only.
- Variants: 70 (all `kernel_source.kind = rocke`, compiled at pack time): 50 without additive
  bias and 20 with it. The selection without bias is
  `variant_reduce`'s cut of a 120-variant full space (20 cells, each at five geometries plus
  rocKE's production stack for its dtype and head size): every cell keeps its default
  geometry plus the alternatives a correctness-checked gfx942 sweep measured as needed. The
  production stack (mask limit, hoist, conflict-free V stores, K ring; direct-global Q at D64)
  is what rocKE's own dispatcher builds for a long prefill; it ships in every fp16 cell and
  every bf16 D64 cell, and the reduction kept no bf16 D128 production kernel. Narrow (16x16
  MFMA) kernels ship in the ratio-1 cells of D64 and fp16 D128, and at bf16 D128 ratios 1, 2,
  4 and 8.
- Additive bias (`*_addb`, KMD `use_additive_bias` 1): one kernel per cell, which adds the
  graph's `attn_mask` to the scaled scores. rocKE adds the bias on the narrow 16x16 MFMA path
  only, so it is each head size's default tile, warps and rows on that path with no codegen
  stack field on: D64 4 warps x 32 rows KV tile 64, D128 2 warps x 32 rows KV tile 32. A
  graph with an `attn_mask` matches only these; any other graph matches only the rest.
  The engine serves an fp32 `attn_mask` `[B|1, Hq|1, Sq|1, Skv]` (extent 1 or full on each
  leading axis, indexed by the query head), real, not ragged and not pass-by-value, with a
  unit-stride key axis and its largest element index below 2^31, and declines any other,
  with the cause in the INFO log. `-inf` masks a key; a row with no unmasked key
  outputs 0, as the hipDNN reference does for a row of `-inf` scores. A finite value,
  `finfo(float32).min` included, is a score like any other (a row of them gets the uniform
  softmax), and a NaN on a visible key makes its row NaN, as in the reference.
  Decode (seqlen_q 1) with an `attn_mask` is served here too: `hipkernel:Gfx942AttentionUnified3d`
  ships no bias kernel, so the decode hand-off to it applies only to graphs without one. Biased
  decode at head size 256 is declined (this catalog has 64 and 128 only).
- Cells: head size x dtype x GQA ratio. The kernels read the head counts as kernel arguments
  and bake only the ratio (KMD `num_queries_per_kv`), so one variant serves every head pair of
  its ratio.
- dtype: bf16, fp16. head_size: 64, 128. GQA ratio: 1, 2, 4, 8, 16.
- mask: bottom-right causal (KMD `mask_type` 2), the only band the gfx942 tiled 2D body
  computes.
- Geometries (llvm backend, `block_size` 16), one registry candidate each, five per head size
  in the full space; the first of each is its cells' default:
  - D64: transposed 32x32x8 MFMA 4 warps x 32 rows KV tile 64; transposed 8 warps x 32 rows
    KV tile 64 (also built with direct Q loads and the conflict-free V store); narrow 16x16
    MFMA 4 warps x 16 rows KV tile 64; narrow 4 warps x 32 rows KV tile 64; narrow 2 warps x
    16 rows KV tile 64.
  - D128: transposed 32x32x8 MFMA 2 warps x 32 rows KV tile 32; transposed 4 warps x 32 rows
    KV tile 32; narrow 4 warps x 16 rows KV tile 32; narrow 2 warps x 32 rows KV tile 32;
    narrow 2 warps x 16 rows KV tile 16.

  A correctness-checked gfx942 sweep of every LDS-legal geometry over 80 prefill shapes, run
  through rocKE's own launcher, chose the full space's five per head size.
- Batch: any. The kernel takes the batch as the `num_seqs` kernarg and derives its `cu_q`
  binary-search trip count from it at run time.
- Fixed in every variant: no sliding window, no sinks, no ALiBi, no softcap, no fp8, 32-bit K/V
  addressing (K/V larger than 0x7FFF0000 bytes is declined).

## Trained ranker

On gfx942 the catalog is ranked by trained `sort_kernel_catalog` models, one per metric
(`tflops`, `time`), bound in the UED's role map as `"gfx942": [<tflops id>, <time id>]` beside
the native scorer (`default`), which still ranks every other arch. The models are under
`heuristics/7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/<metric>/`:
`heuristic.uhd.json` in git, `model.bin` in DVC (`model.bin.dvc`). Every plain cell ships two
to four tile geometries, so the models have a choice there; each bias cell ships one kernel,
where the model and the native scorer agree.

- Trained on 5,200 SDPA graphs measured on an MI300X (`hipdnn_corpus_gen`, `hipdnn_bench`,
  `uhd_gen`; the `hipdnn-uhd` skill): 200 untargeted, 2,000 plain, 1,500 targeted at prefill with
  384 to 1,536 queries at batch 1 to 4 and at batch 128 to 1,024 with short sequences, 1,200
  targeted at D64 MHA and GQA-2 prefill with 384 to 1,280 queries (both `--model-shapes`), and
  300 with an fp32 `attn_mask` (`bias_f32`, `bias_f32_bcast`); 12,946 kernel timings.
- Held out (never trained on), 483 graphs with a choice: mean top-1 regret 0.0117 (`tflops`)
  and 0.0150 (`time`), against 0.164 and 0.248 for the native static order.
- Stage V on gfx942 (`validate_l2.py`, `decide.py l2`): the runtime reads each model, no winner
  record decides, and the regret gate passes, against the native scorer and against each earlier
  round of these models (0.0157 and 0.0194 on the same graphs for the round before).
- The engine config binds the ids (`engine.heuristics`) and records the fingerprint of the
  catalog they were trained on (`engine.trained_catalog_sha256`); `tests/test_trained_rankers.py`
  in the IngestorGenerator fails when the shipped KDP no longer matches, so any catalog change
  needs a retrain and the new ids and fingerprint in both configs.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_unified_2d.kdp.json` | DVC | 0.12 MB, the 70 variants. Pointer: `artifacts.dvc` (one artifact for the folder) |
| `gfx942_attention_unified_2d.kmd.json` | git | variant fields |
| `gfx942_attention_unified_2d.udd.json` | git | dispatch symbol |
| `gfx942_attention_unified_2d.ued.json` | git | engine, knobs `tile_size`, `num_warps`, `block_m_per_warp`, `use_mfma_32x32x8`, `use_transposed_qk_32x32`, `use_k_sliced_ring`, `use_q_direct_global`, `use_conflict_free_v_store`, `use_transposed_mask_limit`, `use_transposed_invariant_hoist` |
| `gfx942_attention_unified_2d.uhd.json` | git | native selector |
| `heuristics/.../gfx942/{tflops,time}/` | git + DVC | trained rankers (`heuristic.uhd.json`; `model.bin` via `model.bin.dvc`) |
| `kernel_dtype_matches_graph.umd.json` | git | dtype matcher |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- The native symbols (`hipkernel.gfx942_attention_unified_2d.*`) are registered in
  `packs/Gfx942AttentionUnified2DNative.cpp`.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_unified_2d.yaml`.
  A regeneration keeps descriptor ids stable: `generate.py` reuses the ids of this installed
  bundle by default (generator README, "Descriptor ids"). Generate into scratch space and
  splice additions with `tools/splice_additions.py` rather than copying a regenerated
  directory over this one, because the C++ files are regenerated from scratch and the KDP is
  DVC-backed.
