# gfx942_attention_dense

Dense attention forward for gfx942, built by rocKE (`kernels/gfx942/attention_dense.py`,
builder `build_attention_dense`). Engine: `hipkernel:Gfx942AttentionDense`.

## Coverage

- Architecture: gfx942 only.
- Variants: all `kernel_source.kind = rocke`, compiled at pack time. The selection is
  `projects/hipdnn/tools/IngestorGenerator/configs/gfx942_attention_dense.yaml`.
- dtype: bf16, fp16.
- head_size: 64, 128.
- Mask: causal (top-left), unmasked, and causal sliding windows of 128, 512, 1024 and 2048
  keys (graph `left_bound` 128, 512, 1024 and 2048: `left_bound` L keeps L keys, the
  diagonal included, SdpaSemanticsRegister SEM-001). A window with
  seqlen_q - seqlen_kv >= W, whose last query rows see no key, is served with and without
  a stats output: the kernel writes O = 0 and, with LSE, LSE = -inf for those rows, as the
  hipDNN CPU reference does (`windowLeavesRowsWithoutKeys` in
  `packs/AttentionDenseNative.cpp`). An installed pack built before the kernel change still
  holds the old code.
- Bands beyond causal (KMD fields `right_bound` and `causal_bottom_right`, name slots
  `_rb<R>_br<0|1>`; D64 and D128, bf16 and fp16, with and without LSE, no bias, `qb_minor`
  grid, tiles (64, 64), (256, 32) and (256, 64)): lookahead (graph `right_bound` 128, no left
  bound), non-causal windows (`left_bound` 128, 512, 1024 or 2048, no right bound), a
  two-sided band (`left_bound` 128, `right_bound` 128) and bottom-right causal with
  seqlen_q != seqlen_kv (the offset seqlen_kv - seqlen_q is read at run time). A band whose
  rows see no key follows the window rule above. Bottom-right causal with
  seqlen_q > seqlen_kv is served with and without LSE: the kernel tests each row against the
  shifted diagonal and writes O = 0 and LSE = -inf for the first seqlen_q - seqlen_kv rows,
  as the hipDNN CPU reference does (a pack built before that kernel change does not zero
  them). A right bound other than 0 or 128 passes the graph match
  and matches no kernel (R is a compile-time parameter).
- Stats (LSE): the `emit_lse` variants (KMD field `emit_lse` 1, name slot `_lse1`) also
  write the natural-log softmax normalizer through a trailing `lse_ptr`. A graph whose
  stats output is the packed FP32 [B, Hq, Sq, 1] tensor is served only by them, and every
  other graph only by the `emit_lse` 0 variants. The LSE cells are reduced on their own
  timings, so they need not mirror the non-LSE cells. Max, Sum_exp, the dropout RNG dump
  and any other stats layout or dtype are declined.
- Additive bias (`use_additive_bias`, KMD field, name slot `_addb`): the bias variants are
  D64 and D128, bf16 and fp16, causal and unmasked, with and without LSE, and no window.
  They sweep the tile only (`block_m`, `block_n`; every other knob is held at its default)
  and are all on the `qb_minor` grid: no persistent, `bt_hkv_minor` or `hq_minor_swz`
  variant carries a bias, and a bias graph with a window matches no kernel. A bias graph
  needs `Sq % block_m == 0` and `Skv % block_n == 0` for a bias tile the selection lists,
  and a forced `block_m`/`block_n` knob outside them matches no bias kernel. A bias graph
  with no matching bias kernel misses silently, like any other kernel-level miss.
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
- Launch grids: the one-workgroup-per-block grid at the `qb_minor` block order (every cell),
  `bt_hkv_minor` and `hq_minor_swz` where the reduction kept them, and at D128 without a
  window the persistent grid: 304 workgroups (`num_persistent`) striding over the work items in
  a pinned `persist_decode` order (`qb_major`, `bt_hkv_minor`, `hkv_major` or
  `hq_minor_swz`, as kept; `xcd_local` is in the full enumeration only, as the shipped
  ranker has no code for it), with a fast-division magic/shift pair per
  decode divisor as kernel arguments. KMD fields `persistent`, `num_persistent`,
  `persist_decode`, `nonpersist_decode` and `kv_segments` (always 1: split KV is not
  served). `hq_minor_swz` serves only graphs with Hq a multiple of 8 (and on the
  persistent grid an even query-block count under causal balancing), and `xcd_local`
  only graphs with Hq a multiple of 8; a persistent decode only where its
  fast-division dividends stay below 2^30. The cold score prefers
  the persistent grid at D128 without a narrow window when 304 is a multiple of the
  device's CU count, and the `qb_minor` grid otherwise.
- Body levers (KMD fields, no launch change): `lds_row_pad`, `pv_priority`,
  `lds_num_buffers`, `v_reg_prefetch`, `causal_diag_split`, `o_store_width`,
  `pv_loop_order`, `use_cfvst`, `use_exp2_fast` and `lds_k_group_pad`. `use_cfvst` and
  `use_exp2_fast` carry the value the kernel resolves (its policy depends on dtype, head
  size and grid), so they have no KMD default. The shipped selection moves `lds_row_pad`,
  `pv_priority`, `v_reg_prefetch`, `causal_diag_split`, `lds_k_group_pad` and
  `use_exp2_fast` off their policy where the reduction kept such a variant, and holds the
  rest at it; the manifest's full enumeration (the sweep catalog) moves all of them.
  `window_wave_skip` and the narrow-window tile stay at their defaults: window cells are
  floor-only.
- Knobs: `block_m`, `block_n`, `lds_row_pad`, `pv_priority`, `persistent`,
  `persist_decode`, `nonpersist_decode`, `lds_num_buffers`, `v_reg_prefetch`,
  `causal_diag_split`, `o_store_width`, `pv_loop_order`, `use_cfvst`, `use_exp2_fast` and
  `lds_k_group_pad` (the UED's; the string ones are pinned by ordinal), every field that
  varies within a cell of the full enumeration; the native score ranks all of them, the
  policy arm of each first.
- Batch, sequence lengths and both head counts are runtime kernel arguments, so every
  variant serves any shape its tile divides. Each variant is built at batch 1,
  seqlen_q = seqlen_kv = 512 and 8 query/KV heads.
- Layouts: Q, K, V and O may be any `[B, S, H, D]` view whose strides the engine's host predicate
  admits (`packs/AttentionDenseStrides.hpp`, the C++ twin of rocKE's `dense_strides_admit`), so
  BSHD, BHSD, batch slices and packed QKV graphs are served. Every variant takes the twelve
  `stride_{q,k,v,o}_{batch,head,token}` arguments last (after `lse_ptr` where there is one,
  and after the bias pointer and its three strides in a bias variant).
  The grid and persistent variants read them. Two kinds of variant ignore them, so a graph
  whose operands are not packed BSHD never matches those: the `v_reg_prefetch` and
  `lds_num_buffers` 2 pipelines, and the bias variants (`use_additive_bias` 1), whose bias
  read indexes only by the bias's own three strides. The bias kernels address packed Q, K, V
  and O, and the extra stride arithmetic is not shown to fit their register budget; serving
  strides there is open work, as it is for the K double-buffer and V register-prefetch
  pipelines. A strided graph with an `attn_mask` is declined at the graph match (see
  `attn_mask` above).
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
  A launch that writes the LSE also refuses a stats output whose span (the packed FP32
  [B, Hq, Sq, 1] tensor) meets the span of Q, K, V, O or, for a bias kernel, the bias (up to
  the last element its strides reach): the kernel writes the LSE while other workgroups still
  read the inputs and write O.
- Saved plans: new plans are saved under `hipkernel.gfx942_attention_dense.dispatch.v3`, which
  records the twelve strides, and plans with a bias under `dispatch.v4`, which also records the
  bias. Plans saved under `dispatch.v1` and `dispatch.v2` (the bias contract before the
  strides) still restore and launch their own older kernel arguments. The restore re-checks the
  saved strides against the saved `block_n` and `reads_strides` flag, and refuses a `dispatch.v4`
  plan that says its bias kernel reads the strides. Beyond that, `reads_strides` and `block_n` are
  trusted, as `block_m` is: a saved plan carries no KMD knobs, so the restore cannot ask which
  body its code object is.
- Each grid is held fixed by its registry candidate: `gfx942_dense_qbminor`,
  `gfx942_dense_btminor_aot`, `gfx942_dense_hqswz_aot` and `gfx942_dense_persist_aot`.
  Only `gfx942_dense_qbminor` declares the `attn_bias` feature, which is what keeps the
  bias variants on that grid.
- Not covered by this engine (follow-ups). A graph-level gap is declined with an INFO line
  naming the cause. A window size the catalog lacks, or a sequence length no shipped tile
  divides, passes the graph match and then matches no kernel; so does a bias graph that
  needs a window, a tile or a grid no bias variant ships.
  - Not yet supported by this pack; the gfx942 kernel builds it, no variant ships it:
    - Attention sinks (`use_sinks`; gpt-oss). When this work started, hipDNN's SDPA
      references could not validate sinks; #14358 added that on 2026-11-02. gpt-oss's W=128
      layers need sink variants of the shipped W=128 cells.
    - Split KV (`kv_segments` > 1; needs a workspace and a combine launch).
    - Window rows that see no key (seqlen_q - seqlen_kv >= W) in a graph that binds a stats
      (LSE) output: see the Mask entry above.
  - Not yet in the gfx942 kernel: an `attn_mask` over Q, K, V or O that are not
    packed BSHD (BHSD, a batch slice, a fused QKV buffer). The bias bodies ignore the strides, so the
    graph match declines such a graph with the cause `attn_mask` instead of letting every
    bias kernel miss.
  - Not in the catalog: sliding windows other than 128, 512, 1024 and 2048 keys (W is a
    compile-time parameter). W=4096 (Mistral-7B-v0.1, StarCoder2, Command R7B, OLMo 3,
    EXAONE 4.0; all D128) is the first to add.
  - Not implemented in the gfx942 kernel: sequence lengths no shipped tile divides (no
    partial-tile path), varlen, ragged (packed) tensors and paged K/V (other rocKE kernels
    serve them), bottom-right windows and bands at seqlen_q != seqlen_kv, head sizes
    other than 64 and 128, FP32 and FP8 data types, dropout, block masks, an `attn_mask`
    other than the fp32 additive bias above, scale tensors, and the Max and Sum_exp outputs. The shipped tiles are block_m
    64, 128, 256 and 512 with block_n 32, 64 and 128, per cell as listed in the selection.
  - Addressing limit: K/V under 2^31 bytes and Q/O under 2^31 elements (32-bit offsets). With strided
    operands the same limits also hold per batch-and-head slab, where a K/V slab counts the two
    tiles a load may reach past the data.
  - Design limit: FLOAT accumulation, so a DOUBLE compute type is declined.

## Files

| File | In | Notes |
|---|---|---|
| `artifacts/gfx942_attention_dense.kdp.json` | DVC | the variants. Pointer: `artifacts.dvc` (one artifact for the folder) |
| `gfx942_attention_dense.kmd.json` | git | variant fields |
| `gfx942_attention_dense.udd.json` | git | dispatch symbol |
| `gfx942_attention_dense.ued.json` | git | engine, knobs `block_m`, `block_n`, `lds_row_pad`, `pv_priority`, `persistent`, `persist_decode`, `nonpersist_decode`, `lds_num_buffers`, `v_reg_prefetch`, `causal_diag_split`, `o_store_width`, `pv_loop_order`, `use_cfvst`, `use_exp2_fast`, `lds_k_group_pad` |
| `gfx942_attention_dense.uhd.json` | git | native selector |
| `kernel_dtype_matches_graph.umd.json` | git | dtype matcher |
| `heuristics/a74a5afb-30c0-41c2-8006-501d2961f808/sort_kernel_catalog/gfx942/tflops/` | git + DVC | the L2 kernel ranker: `heuristic.uhd.json`, `model.bin.dvc`, `.gitignore` in git; `model.bin` from DVC |

## Models

One trained model (UHD), the L2 `sort_kernel_catalog` kernel ranker
`b144ba5f-9b88-4ebf-aba8-5c15a162647b` (ranks this catalog's kernels and picks the one to run), is
bound in the UED for gfx942; other architectures keep the native selector. It is tracked at
`heuristics/a74a5afb-30c0-41c2-8006-501d2961f808/sort_kernel_catalog/gfx942/tflops/` (the UED id,
role, arch and metric): `heuristic.uhd.json`, `model.bin.dvc` and `.gitignore` in git, `model.bin`
from DVC.

The L2 does not read the attention scale (every training graph used 1/sqrt(d), so it would stand in
for the head size), a tensor uid, or a feature that depends on how many tensors the graph holds
(`graph.tensors[N]`, `graph.tensor_count`, `graph.logical_bytes` and
`graph.arithmetic_intensity`, its quotient: K and V may be one tensor). It reads each operand
through `graph.nodes[0].{q,k,v,o}`, and reads an unset `generate_stats` as false. It reads the
band from the graph (`diagonal_alignment`, and `left_bound` / `right_bound` with -1 for unset) and
the matched mask (`causal`, `causal_bottom_right`, `sliding_window`), and the node's FLOPs, which
hipDNN counts for every band (read with -1 where it cannot, so the L2 ranks every graph the engine
serves). The KMD's band fields are not read: a graph's candidates all share one band, and they are
not UED knobs. No training graph had a lookahead (`right_bound` > 0, alone or in a two-sided
window), a bottom-right causal mask with more queries than keys, a window of 512 or 2048 keys, or
an additive bias (`hipdnn_corpus_gen`'s `sdpa_fwd` generates none of them), so its rankings of
those kernels, and the TFLOPS scores it reports for them, are extrapolated from their tile and knob
fields. Retrain it when the catalog's kernels change;
`tests/test_trained_rankers.py` in the IngestorGenerator fails when the shipped KDP no longer
matches the fingerprint the configs record.

No L1 `predict_engine` (predicts the engine's TFLOPS) ships yet, and
`TestGfx942AttentionDenseModelBinding.TheBoundL1EnginePredictorLoadsAndMatchesThisBuild` checks that
none loads. An L1's selector revision digests the code identity of every kernel packed at build time,
so retrain it when the L2, the catalog or the kernels' code changes. A compiler bump within one
LLVM flavor only rebuilds the code objects, which moves its codegen revision instead: the runtime
still binds it and logs a warning.

How the L2 was trained (the `hipdnn-uhd` skill; `hipdnn_corpus_gen`, `hipdnn_bench`, `uhd_gen`), on
one gfx942 device with the 440-entry catalog compiled by CI's COMGR:

- Shape sets: three `hipdnn_corpus_gen --operation sdpa_fwd --per-combination 150 --max-bytes
  4294967296` sets for this engine, 200 graphs (`--seed 1`), 1800 graphs (`--seed 2`) and 400
  windowed graphs (`--seed 3`, `--keep q.window=local_128 --keep q.window=local_1024`), each
  excluding the earlier ones and with its evaluation slice (a tenth of each regime) held out of
  training. Every graph of the three sets (2400) was timed.
- Every catalog kernel of each graph's cell timed (`uhd_gen generate --collect-only --role
  sort_kernel_catalog`), then trained with `--metric tflops` and an explicit `--feature-signature`
  reading the features above.
- Validated on the held-out graphs with Stage V (`validate_l2.py` against the native scorer and
  against the ranker it replaces), then
  installed with `uhd_gen promote`, `model.bin` pushed with `dvc push -r ingestor`, and the id and
  the catalog fingerprint (`tools/catalog_fingerprint.py <this
  bundle>/artifacts/gfx942_attention_dense.kdp.json`) recorded in both IngestorGenerator configs.

A build without `dvc pull -r ingestor` on `model.bin.dvc` packs the bundle without the model: the
pack warns, its UHD does not ship, and the loader logs the dangling id and ranks kernels in declared
order. Release builds set `HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON`, which makes it an error.

## Notes

- Fetch `artifacts/` with `dvc pull -r ingestor artifacts.dvc`, and the L2 model with
  `dvc pull -r ingestor --recursive heuristics/`. See `../../README.md`.
- The native symbols (`hipkernel.gfx942_attention_dense.*`) are registered in
  `packs/Gfx942AttentionDenseNative.cpp`, which binds this engine's arch descriptor
  (tile rules, launch contracts, the `use_additive_bias` field). Matching, dispatch and the
  saved launch values, the additive bias included, are shared with the gfx950 engine in
  `packs/AttentionDenseNative.cpp`.
- Changing the KDP changes its md5. Update the `.dvc` pointer in the same commit, and retrain the
  L2 if the KDP's kernels changed (see Models).
- Saved plans store their launch values under `hipkernel.gfx942_attention_dense.dispatch.v3`
  (the kernel reads the head counts and the strides at runtime), or `.v4` for a plan that
  serves a bias kernel (v3 plus the bias uid and its batch, query-head and query-row
  strides). Plans saved under `.v1` (this engine's first contract: head counts at runtime)
  and `.v2` (its bias contract before the strides) still load. All four stay registered so
  saved plans keep loading. The four are one table, `GFX942_ATTENTION_DENSE_CONTRACTS` in
  `packs/Gfx942AttentionDenseLaunchValues.hpp` (symbol, kernel arguments, role); the
  descriptor, the dispatch handlers and the restore's name lookup derive from it. A new
  version is a new versioned name, one new row, and the row it supersedes turned `LEGACY`.
  The bias contract is versioned with the current one, so a new current version needs a new
  bias version too: two new names, two new rows with the bias row after the current one
  (`isContractTable` refuses a table whose bias row comes first), and both superseded rows
  turned `LEGACY`. A table holds at most 8 legacy rows (`ATTENTION_DENSE_MAX_LEGACY_CONTRACTS`).
  A change of the
  kernel arguments also needs the shared ABI code (`AttentionDenseAbi` and the argument
  builders in `packs/AttentionDenseCommon.hpp` and `packs/AttentionDenseNative.cpp`) and a
  saved-plan golden sample.
