# gfx942_attention_unified_2d

Paged unified-attention prefill (vLLM's `unified_attention`) for gfx942, built by rocKE
(`kernels/gfx942/attention_tiled_2d.py`, builder `build_unified_attention_2d_tiled`).
Engine: `hipkernel:Gfx942AttentionUnified2D`.

A hipDNN SDPA graph is dense, so the engine serves the graph's contiguous BSHD K/V as a paged
cache with an identity block table and stages that table, `seq_lens` and `query_start_len` in the
plan's workspace (`packs/Gfx942AttentionUnified2DGeometry.hpp`).

## Coverage

- Architecture: gfx942 only.
- Variants: 380 (all `kernel_source.kind = rocke`, compiled at pack time): the 95
  bottom-right causal geometries below, 48 at D64 and 47 at D128, each shipped again for
  top-left causal, for no mask and for the bottom-right lookahead of 128 keys (the full
  space is 760 variants, 190 per mask). The
  bottom-right selection is `variant_reduce`'s cut (eps 0.05) of its 190-variant space: 20
  cells, each at five geometries plus rocKE's production stack for its dtype and head size,
  plus the 1-warp narrow geometry at every KV tile that fits the LDS (four at D64, three at
  D128). Every cell keeps its default geometry plus the alternatives a correctness-checked
  gfx942 autotune sweep measured as needed.
  - Default geometry (every cell): 20.
  - Production stack (what rocKE's own dispatcher builds for a long prefill): every D64 cell
    (mask limit, hoist, conflict-free V stores, sliced-K ring, direct-global Q), every fp16
    D128 cell (the same without direct-global Q, depth-2 ring) and every bf16 D128 cell (mask
    limit and hoist with a single K buffer): 20.
  - 1-warp narrow (16x16 MFMA, 16 rows): 44, the fastest kernel for most short-prefill graphs
    (D64: 8 at KV tile 16, 7 at 32, 8 at 64, 4 at 128; D128: 2 at 16, 9 at 32, 6 at 64).
  - Narrow 2 warps x 16 rows: KV tile 16 in every D128 cell (10); KV tile 64 at bf16 D64
    ratio 16 (1).
  - Against the previous 50-variant catalog: 56 added, 39 unchanged, 11 retired. The retired
    classes are the bf16 D128 transposed 4 warps x 32 rows (5), narrow 4 warps x 16 rows (2)
    and transposed 2 warps x 32 rows without the production stack (2), and the D64 ratio-1
    narrow 2 warps x 16 rows (bf16, fp16): a knob pin or winner record naming one of them no
    longer resolves.
- Cells: head size x dtype x GQA ratio. The kernels read the head counts as kernel arguments
  and bake only the ratio (KMD `num_queries_per_kv`), so one variant serves every head pair of
  its ratio.
- dtype: bf16, fp16. head_size: 64, 128. GQA ratio: 1, 2, 4, 8, 16.
- mask: no mask, top-left causal, bottom-right causal and the bottom-right lookahead of 128
  keys (KMD `mask_type` 0, 1, 2 and 3; KMD `lookahead` 128 on the last, 0 on the others,
  read through the rocKE spec's `lookahead()`), each its own kernel over the same
  geometries. A lookahead graph (bottom-right, no left bound, right bound R) matches only a
  kernel of `lookahead` R, and a causal graph never matches one. Not shipped: windows,
  top-left lookahead and any R but 128.
- Geometries (llvm backend, `block_size` 16), one registry candidate each, five per head size
  in the full space; the first of each is its cells' default:
  - D64: transposed 32x32x8 MFMA 4 warps x 32 rows KV tile 64; transposed 8 warps x 32 rows
    KV tile 64 (also built with direct Q loads and the conflict-free V store); narrow 16x16
    MFMA 4 warps x 16 rows KV tile 64; narrow 4 warps x 32 rows KV tile 64; narrow 2 warps x
    16 rows KV tile 64.
  - D128: transposed 32x32x8 MFMA 2 warps x 32 rows KV tile 32; transposed 4 warps x 32 rows
    KV tile 32; narrow 4 warps x 16 rows KV tile 32; narrow 2 warps x 32 rows KV tile 32;
    narrow 2 warps x 16 rows KV tile 16.
  - Both head sizes: narrow 16x16 MFMA 1 warp x 16 rows, KV tiles 16, 32, 64 and (D64 only)
    128; the 128-token tile exceeds the 64 KiB LDS at D128.

  A correctness-checked gfx942 sweep of every LDS-legal geometry over 80 prefill shapes, run
  through rocKE's own launcher, chose the full space's five per head size. A later sweep of
  every LDS-legal registry geometry over short (seqlen_q <= 64), mid and long prefill added
  the 1-warp narrow geometry, which no other geometry matched on short prefill.
- Reduction evidence: one autotuned hipDNN ranking per graph over 401 bottom-right graphs
  (real, recast, synthetic and short-prefill corpora), cross-checked against an independent
  rocKE-launcher sweep (the kept set is within that sweep's noise of the best of the full
  space). The final sweep of this selection (3 rounds, correctness on) measured its noise
  floor, at which `variant_reduce` would keep 94 of these 95 and proposes no rule: the one it
  drops is the fp16 D128 ratio-16 1-warp narrow kernel at KV tile 16, whose margin over its
  cell's next kernel is within the sweep's run-to-run drift, so it ships.
- Batch: any. The kernel takes the batch as the `num_seqs` kernarg and derives its `cu_q`
  binary-search trip count from it at run time.
- Fixed in every variant: no sliding window, no sinks, no ALiBi, no softcap, no fp8, 32-bit K/V
  addressing (K/V larger than 0x7FFF0000 bytes is declined).

## Trained ranker

On gfx942 the catalog is ranked by a trained `sort_kernel_catalog` model for the `tflops`
metric, bound in the UED's role map as `"gfx942": [<tflops id>]` beside the native scorer
(`default`), which stays the fallback when the model is not pulled. The model is under
`heuristics/7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops/`:
`heuristic.uhd.json` in git, `model.bin` in DVC (`model.bin.dvc`).

- Trained on 1050 SDPA graphs (942 trained, 108 held out) over the 380-kernel catalog: bottom-right
  and top-left causal and full attention, every kernel of the graph's cell timed on gfx942
  (`hipdnn_corpus_gen`, `hipdnn_bench`, `uhd_gen`; the `hipdnn-uhd` skill). `sdpa_fwd` allows
  bottom-right alignment only for Sq < Skv, so equal-length bottom-right prefill came in through
  `--model-shapes` (`training_shapes/`). No training graph has a lookahead (`sdpa_fwd` has no such
  facet), so the lookahead kernels' rankings are extrapolated. `TRAINING.md` beside the model
  records the commands, seeds, shape lists, held-out split, device and toolchain, so a retrain can
  reproduce the model or be compared with it.
- Validated on the held-out graphs (never trained on): mean top-1 regret 4.5% against 25.4% for
  static order and 8.7% for the ranker it replaces. Stage V on gfx942 (`decide.py l2 --baseline
  model`, 200 held-out graphs against that ranker): the runtime reads the model, no winner record
  decides, and the regret gate passes. The PR that shipped it gives the measured ratios.
- The engine config binds the ids (`engine.heuristics`) and records what they were trained
  on: the catalog fingerprint (`engine.trained_catalog_sha256`,
  `tools/catalog_fingerprint.py`), which hashes the kernels' descriptor fields, and the
  codegen fingerprint (`engine.trained_codegen`, `tools/codegen_fingerprint.py`), which hashes
  the LLVM IR the kernels lower to at `llvm24`. `tests/test_trained_rankers.py` in the
  IngestorGenerator fails when either no longer matches the shipped KDP: a kernel added,
  removed, renamed or respecified, or an edit to the builder, a helper it calls or rocKE's
  lowering that changes the code a kernel emits. Either needs a retrain (the skill's
  `generate.md`), then the new ids and both fingerprints in both configs. A compiler update
  that only rebuilds the code objects moves neither.
  `TestGfx942AttentionUnified2DModelBinding` (census) fails the build when the runtime would
  refuse a bound model.
- A build without `dvc pull -r ingestor` on `model.bin.dvc` leaves this whole bundle out, like
  any bundle with a DVC output missing: CMake warns and the engine is not packed. Release
  builds set `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON`, which makes it an error. The
  native scorer still ranks every arch the model does not cover, and decides on a descriptor
  tree packed without the model.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_unified_2d.kdp.json` | DVC | 0.67 MB, the 380 variants. Pointer: `artifacts.dvc` (one artifact for the folder) |
| `gfx942_attention_unified_2d.kmd.json` | git | variant fields |
| `gfx942_attention_unified_2d.udd.json` | git | dispatch symbol |
| `gfx942_attention_unified_2d.ued.json` | git | engine, knobs `tile_size`, `num_warps`, `block_m_per_warp`, `use_mfma_32x32x8`, `use_transposed_qk_32x32`, `use_k_sliced_ring`, `use_q_direct_global`, `use_conflict_free_v_store`, `use_transposed_mask_limit`, `use_transposed_invariant_hoist` |
| `gfx942_attention_unified_2d.uhd.json` | git | native selector |
| `heuristics/7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops/` | git + DVC | trained ranker: `heuristic.uhd.json` in git, `model.bin` in DVC (`model.bin.dvc`); `TRAINING.md` and `training_shapes/` record how it was trained |
| `kernel_dtype_matches_graph.umd.json` | git | dtype matcher |

## Notes

- Fetch `artifacts/` and the trained ranker with `dvc pull -r ingestor artifacts.dvc heuristics/7bd1634d-b1dc-4486-a2e6-7e576b327258/sort_kernel_catalog/gfx942/tflops/model.bin.dvc`. See `../../README.md`.
- The native symbols (`hipkernel.gfx942_attention_unified_2d.*`) are registered in
  `packs/Gfx942AttentionUnified2DNative.cpp`.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_unified_2d.yaml`.
  A regeneration keeps descriptor ids stable: `generate.py` reuses the ids of this installed
  bundle by default (generator README, "Descriptor ids"). Generate into scratch space and
  splice additions with `tools/splice_additions.py` rather than copying a regenerated
  directory over this one, because the C++ files are regenerated from scratch and the KDP is
  DVC-backed.
