# gfx950_attention_dense

Dense attention forward for gfx950, built by rocKE (`kernels/gfx950/attention_dense.py`,
builder `build_attention_dense`). Engine: `hipkernel:Gfx950AttentionDense`.

## Coverage

- Architecture: gfx950 only.
- Variants: 90 (all `kernel_source.kind = rocke`, compiled at pack time): 60 at the
  `qb_minor` block order (52 without additive bias, 8 with it) and 30 causal twins at
  `bt_hkv_minor`, named `..._btmin` (`..._addb_btmin` with a bias): 14 at head size 64,
  12 at 128 and 4 with a bias. A twin is the same kernel as its qb_minor namesake built
  for the L2-locality block order, whose grid is `(B, Hq, ceil(Sq/block_m))` rather than
  `(ceil(Sq/block_m), Hq, B)`; it is the KMD's `nonpersist_decode` that tells the engine
  which grid to launch. Non-causal graphs have no twin and stay at qb_minor.
- dtype: bf16, fp16.
- head_size: 64, 128.
- causal: both.
- block_m: 128, 256. block_n: 32, 64, 128, 256.
- Additive bias (`use_additive_bias`): every head size, dtype and mask, at the 128/64 tile
  only. So a bias graph needs `Sq % 128 == 0` and `Skv % 64 == 0`, and a forced
  `block_m`/`block_n` knob other than 128/64 matches no bias kernel.
- `attn_mask`: the engine serves an fp32 tensor `[B|1, Hq|1, Sq|1, Skv]` (extent 1 or
  full on each leading axis, indexed by the query head), real, not ragged and not
  pass-by-value, with a unit-stride key axis and its largest element index below 2^31.
  It declines any other `attn_mask`, with the cause in the INFO log. It also declines an
  `attn_mask` whose Q, K, V or O is not packed BSHD, at the graph match, with the cause
  `attn_mask`, the first stride that differs and its packed value: the bias kernels read
  no Q/K/V/O strides (see Layouts).
  `-inf` masks a key; a row with no unmasked key outputs 0, as the hipDNN reference
  does for a row of `-inf` scores. A finite value is a score as in the reference, except
  that one below `-2**97` is raised to that floor, which changes the output and LSE of a
  row whose visible keys all sit below it; see
  [Masking values](../../../../../../rocke/platform/dsl_docs/instances/attention.md#dense-additive-bias).
  A NaN on a visible key makes its row NaN, as in the reference.
- Query heads and KV heads: any. They are not variant fields -- the kernel reads
  `num_query_heads` / `num_kv_heads` as kernargs from the graph, so one variant per
  (dtype, head_size, causal, tile) serves every head configuration, the bias variants
  included. Each variant is built at the canonical 8 / 8 (a spec field, not metadata).
- Fixed in every variant: no sliding window, not ragged, not varlen, not paged, not persistent.
- Shape: each variant is built at batch 1, seqlen_q 512 and seqlen_kv 512, but batch and both
  sequence lengths are runtime kernel arguments. A variant serves a graph whose seqlen_q is a
  multiple of its block_m and seqlen_kv a multiple of its block_n.
- Layouts: Q, K, V and O may be any `[B, S, H, D]` view whose strides the engine's host predicate
  admits (`packs/AttentionDenseStrides.hpp`, the C++ twin of rocKE's
  `dense_strides_admit`), so BSHD, BHSD, batch slices and packed QKV graphs are served. Every
  variant takes the twelve `stride_{q,k,v,o}_{batch,head,token}` arguments last; a plain variant
  reads them, and a bias variant (`use_additive_bias` 1: the fp32 `attn_mask`, matched from the
  graph, with its pointer and three strides before the twelve) addresses packed BSHD and
  ignores them, so a bias graph is served only with packed operands. The bias read indexes only
  by the bias's own three strides. The bias kernels address packed Q, K, V and O, and rocKE's
  D128 bias body with LSE already sits at the 256-VGPR budget, so the extra stride arithmetic
  may not fit; serving strides there is open work. A strided graph with an
  `attn_mask` is declined at the graph match (see `attn_mask` above).
  The head-dim stride must be 1, every stride of an axis longer than 1 a multiple of 8 elements
  (a token stride at least the head size), no operand may overlap itself, each operand must
  declare a base alignment that is a multiple of 16 bytes, and the slabs must stay inside the kernel's
  32-bit offsets. Any other graph is declined with an INFO line naming the reason (`operand`,
  `alignment`, `head_dim_stride`, `stride_alignment`, `overlap` or `size_limit`). A graph that
  declares another alignment is declined first, with `alignment`, before its layout is
  judged; the stride predicate's own `pointer_alignment` reason is the second line for the
  same rule and is what refuses a plan when it is prepared (a declared alignment of 0 or less
  counts as 1 there, so it is refused too).
- Output memory: the launch refuses (`HIPDNN_PLUGIN_STATUS_BAD_PARAM`) an output whose byte
  span meets the span of Q, K or V, for example an O cut out of the fused QKV buffer. The
  kernel writes O while other workgroups still read the inputs, so the result would be wrong
  with no error. The test compares spans, not elements, so an O interleaved with an input is
  refused even where they share no element. Q, K and V may share storage with each other.
  The launch code this engine shares with gfx942 also checks a stats (LSE) output, against Q,
  K, V, O and the bias, the same way. This engine binds no stats output, so no gfx950 launch
  meets that check.
- Saved plans: new plans are saved under `hipkernel.gfx950_attention_dense.dispatch.v4`, which
  records the twelve strides, and plans with a bias under `dispatch.v5`, which also records the
  bias. Plans saved under `dispatch.v1`, `dispatch.v2` and `dispatch.v3` (the bias contract
  before the strides) still restore and launch their own older 8-, 10- and 14-argument kernels.
  The restore re-checks the saved strides against the saved `block_n` and `reads_strides`
  flag, and refuses a `dispatch.v5` plan that says its bias kernel reads the strides. Beyond
  that, `reads_strides` and `block_n` are trusted, as `block_m` is: a saved plan carries no KMD
  knobs, so the restore cannot ask which body its code object is.
- Not covered: an `attn_mask` over Q, K, V or O that are not packed BSHD (BHSD, a
  batch slice, a fused QKV buffer), declined as above.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx950_attention_dense.kdp.json` | DVC | 141 KB, the 90 variants. Pointer: `artifacts.dvc` (one artifact for the folder) |
| `gfx950_attention_dense.kmd.json` | git | variant fields, `nonpersist_decode` (block order, default `qb_minor`) included |
| `gfx950_attention_dense.udd.json` | git | dispatch symbol |
| `gfx950_attention_dense.ued.json` | git | engine, knobs `block_m`, `block_n`, `nonpersist_decode` |
| `gfx950_attention_dense.uhd.json` | git | native selector |
| `kernel_dtype_matches_graph.umd.json` | git | dtype matcher |

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`. See
  `../../README.md`.
- The native symbols (`hipkernel.gfx950_attention_dense.*`) are registered in
  `packs/Gfx950AttentionDenseNative.cpp`, which binds this engine's arch descriptor
  (tile rules, launch contracts, the `use_additive_bias` field). Matching, dispatch and the
  saved launch values, the additive bias included, are shared with the gfx942 engine in
  `packs/AttentionDenseNative.cpp`.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit.
- Saved plans store their launch values under `hipkernel.gfx950_attention_dense.dispatch.v6`
  (the kernel reads the head counts and the strides at runtime), or `.v7` for a plan that
  serves a bias kernel (v6 plus the bias uid and its batch, query-head and query-row strides).
  Both record `grid_order`, the block order the plan's kernel was built for, and a restore
  launches that order's grid: a `_btmin` kernel launched on the qb_minor grid would run the
  wrong work per block with no error, which is why the order is saved rather than assumed.
  Plans saved under `.v4` and `.v5` (the same arguments without `grid_order`) are
  `LEGACY`: they restore at qb_minor, which every kernel they could name was built for.
  Plans saved under `.v1` (head counts baked into the kernel), `.v2` (head counts at
  runtime) and `.v3` (the bias contract before the strides) still load. All seven stay
  registered so saved plans keep loading. The seven are one table,
  `GFX950_ATTENTION_DENSE_CONTRACTS` in `packs/Gfx950AttentionDenseLaunchValues.hpp` (symbol,
  kernel arguments, role); the descriptor, the dispatch handlers and the restore's name lookup
  derive from it. A new version is a new versioned name, one new row, and the row it
  supersedes turned `LEGACY`. The bias contract is versioned with the current one, so a new
  current version needs a new bias version too: two new names, two new rows with the bias
  row after the current one (`isContractTable` refuses a table whose bias row comes first),
  and both superseded rows turned `LEGACY`. A table holds at most 8 legacy rows
  (`ATTENTION_DENSE_MAX_LEGACY_CONTRACTS`), five today. A change of the kernel arguments also needs the
  shared ABI code (`AttentionDenseAbi` and the argument builders in
  `packs/AttentionDenseCommon.hpp` and `packs/AttentionDenseNative.cpp`) and a saved-plan
  golden sample.
- **Two rankers, and which one decides depends on the arch.** The UED binds
  `sort_kernel_catalog` as `default` (the native UHD) plus a `gfx950` list holding the
  trained `tflops` and `time` models, installed under
  `heuristics/4b3a0123-578f-4e9c-a965-b010a18ff107/sort_kernel_catalog/gfx950/<metric>/`.
  This pack ships for gfx950 alone, so the trained models are what rank it in a complete
  build. The native `score` symbol is the fallback, reached when no model loads, which in
  practice means a build whose `model.bin` was never pulled. The two do not always agree,
  and the knob suite's cold cases pin where they differ.
- **The trained models cover the 60 qb_minor kernels, bias kernels included, but were not
  shown a bias graph.** They were retrained on that catalog (52 collapsed kernels plus 8
  additive-bias kernels), before the 30 `_btmin` twins, and `engine.trained_catalog_sha256`
  pins it. The corpus tool
  cannot yet emit a graph that carries an `attn_mask`, so no training graph has a bias
  candidate. That does not change a choice today: the 8 bias kernels are one
  per head size, dtype and mask, all at 128/64, so a graph with an `attn_mask` has one
  qb_minor bias kernel to pick, plus its causal twin. It starts to matter when a second
  bias tile is added, which needs that corpus option and another retrain.
- **The native symbol reads the problem.** `preferredTile()` picks a tile from head size,
  mask and `seqlen_q`, and candidates are ranked by closeness to it, with the historical
  ascending `(block_m, block_n)` order as the tie-break. It is no longer a fixed
  256/64-first order. A causal `_btmin` twin ranks ahead of every qb_minor kernel of the
  graph, then the tile preference orders within each block order, so a causal graph is
  served at the twin of the tile it would have picked. See
  `rocke/library/builders/gfx950/attention/prefill/TILE_SELECTION_CASE_STUDY.md`, whose
  tile sweep was measured at qb_minor.
- **Regenerating the KDP now has a UHD consequence.** `engine.trained_catalog_sha256`
  fingerprints the catalog the trained models were measured against, so any kernel added,
  removed or renamed invalidates it and the generator's gate fails until the models are
  retrained and the fingerprint updated. Make the retain/retrain/drop choice explicitly
  (see the `hipdnn-ingestor-engine` RUNBOOK, "Trained heuristics survive regeneration
  only by intent") rather than regenerating past it. The `_btmin` twins made the pinned
  fingerprint stale: the choice is open until the twins are measured against their
  qb_minor namesakes through hipDNN's own selection, and the trained models, which see
  only `block_m` and `block_n` of a kernel and never its block order, were measured on
  qb_minor.
