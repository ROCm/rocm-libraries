# gfx950_attention_unified_2d

Paged unified-attention prefill (vLLM's `unified_attention`) for gfx950, built by rocKE
(`kernels/gfx950/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`).
Engine: `hipkernel:Gfx950AttentionUnified2D`.

A hipDNN SDPA graph is dense, so the engine serves the graph's contiguous BSHD K/V as a paged
cache with an identity block table and stages that table, `seq_lens` and `query_start_len` in the
plan's workspace (`packs/Gfx950AttentionUnified2DGeometry.hpp`).

## Coverage

- Architecture: gfx950 only.
- Variants: 816 (all `kernel_source.kind = rocke`, compiled at pack time):
  - 222 without LSE: every one of the 198 cells at the default geometry, plus 24 variants of
    two other geometries in the D128 (and one D64) cells where a gfx950 sweep measured them
    winning. This is `variant_reduce`'s cut of the 792-variant full space (198 cells at four
    geometries).
  - 198 LSE-on twins (`*_lsehm`, KMD `emit_lse` 1): each cell's default-geometry kernel, which
    also writes the SDPA stats output head-major ([B, Hq, S, 1], `lse_layout` head_major). A
    graph that asks for stats matches only these; any other graph matches only the rest.
  - 198 additive-bias twins (`*_addb`, KMD `use_additive_bias` 1): each cell's default-geometry
    kernel, which adds the graph's `attn_mask` to the scaled scores. A graph with an
    `attn_mask` and no stats output matches only these.
  - 198 bias+LSE twins (`*_addb_lsehm`, KMD `use_additive_bias` 1 and `emit_lse` 1): each
    cell's default-geometry kernel with both, for a graph with an `attn_mask` and the stats
    output, which matches only these.
  The engine serves an fp32 `attn_mask` `[B|1, Hq|1, Sq|1, Skv]` (extent 1 or full on each
  leading axis, indexed by the query head), real, not ragged and not pass-by-value, with a
  unit-stride key axis and its largest element index below 2^31, and declines any other,
  with the cause in the INFO log. `-inf` masks a key; a row with no unmasked key
  outputs 0, as the hipDNN reference does for a row of `-inf` scores. A finite value,
  `finfo(float32).min` included, is a score like any other (a row of them gets the uniform
  softmax), and a NaN on a visible key makes its row NaN, as in the reference.
- dtype: bf16, fp16. head_size: 64, 128 (D256 prefill is deferred).
- mask: no mask, top-left causal, bottom-right causal (KMD `mask_type` 0, 1, 2).
- Query heads 4 to 128 and KV heads 1 to 128, varying per variant (group of 1 to 16).
- Geometries (llvm backend, `block_size` 16), one registry candidate each; the first is every
  cell's default:
  - narrow 16x16 MFMA, 4 warps x 16 rows, KV tile 64;
  - narrow 16x16 MFMA, 2 warps x 16 rows, KV tile 32 (3 bf16 causal variants);
  - transposed 32x32 MFMA, 4 warps x 32 rows, KV tile 64 (21 variants).

  The full space's wide 32x32 geometry (4 warps x 32 rows, KV tile 64) won no graph and is not
  shipped.
- Batch: any. The kernel takes the batch as the `num_seqs` kernarg and derives its `cu_q`
  binary-search trip count from it at runtime, so no batch is baked. The KMD still declares
  `num_seqs` (511); the engine does not read it.
- Decode (seqlen_q 1) whose GQA group divides 16 is left to `hipkernel:Gfx950AttentionUnified3D`.
- Fixed in every variant: no sliding window, no sinks, no ALiBi, no softcap, no fp8, 32-bit K/V
  addressing (K/V larger than 0x7FFF0000 bytes is declined).

## Trained ranker

On gfx950 the catalog is ranked by trained `sort_kernel_catalog` models, one per metric
(`tflops`, `time`), bound in the UED's role map as `"gfx950": [<tflops id>, <time id>]` beside
the native scorer (`default`, the baseline geometry first (4 warps x 16 rows, T64)), which still ranks every other arch. The models
are under `heuristics/800f4c70-d2e0-4a34-ab93-08fb527e2d82/sort_kernel_catalog/gfx950/<metric>/`: `heuristic.uhd.json` in
git, `model.bin` in DVC (`model.bin.dvc`). Only the cells that ship more than one variant give
a model a choice; elsewhere a graph matches one kernel and the model and the native scorer
agree.

- Retrained on the current catalog (bias and bias+LSE kernels included) from 5,100 SDPA graphs
  timed on an MI350X (`hipdnn_corpus_gen`, `hipdnn_bench`, `uhd_gen`; the `hipdnn-uhd` skill):
  2,000 targeted at the multi-variant D128 cells (query heads 24 to 128 over 4 to 40 KV heads),
  600 decode graphs of those cells (`--model-shapes`), 2,000 plain causal D128, 200 untargeted
  and 300 with an fp32 `attn_mask`; 6,425 kernel timings.
- Held out (never trained on), 121 graphs with a choice: mean top-1 regret 0.0003 for both
  `tflops` and `time`, against 0.121 and 0.202 for the native static order.
- Stage V on gfx950 (`validate_l2.py`, `decide.py l2 --baseline model`, against the models these
  replaced): the runtime reads each model, no winner record decides, and the regret gate passes.
- The engine config binds the ids (`engine.heuristics`) and records the fingerprint of the
  catalog they were trained on (`engine.trained_catalog_sha256`). `tests/test_trained_rankers.py` in the IngestorGenerator fails
  when the shipped KDP no longer matches: any kernel added, removed, renamed or changed needs a
  retrain (the skill's `generate.md`), then the new ids and
  `tools/catalog_fingerprint.py <this bundle>/artifacts/<pack>.kdp.json` in both configs.
- The bias kernels are one per cell and stats output, so a graph with an `attn_mask` has one
  kernel to pick and the models make no bias choice; the training set holds fp32 bias graphs
  (`corpus_gen` forms `bias_f32`, `bias_f32_bcast`) so they are scored on that regime too.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx950_attention_unified_2d.kdp.json` | DVC | 1.17 MB, the 816 variants. Pointer: `artifacts.dvc` (one artifact for the folder) |
| `gfx950_attention_unified_2d.kmd.json` | git | variant fields |
| `gfx950_attention_unified_2d.udd.json` | git | dispatch symbol |
| `gfx950_attention_unified_2d.ued.json` | git | engine, knobs `tile_size`, `num_warps`, `block_m_per_warp`, `use_mfma_32x32`, `use_transposed_qk_32x32` |
| `gfx950_attention_unified_2d.uhd.json` | git | native selector |
| `kernel_dtype_matches_graph.umd.json` | git | dtype matcher |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See `../../README.md`.
- The native symbols (`hipkernel.gfx950_attention_unified_2d.*`) are registered in
  `packs/Gfx950AttentionUnified2DNative.cpp`.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attention_unified_2d.yaml`.
  A regeneration keeps descriptor ids stable: `generate.py` reuses the ids of this installed
  bundle by default (generator README, "Descriptor ids"). Separately, generate into scratch
  space and splice additions with `tools/splice_additions.py` rather than copying a regenerated
  directory over this one, because the C++ files are regenerated from scratch and the KDP is
  DVC-backed.
