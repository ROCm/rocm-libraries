# Attention Instances

The attention kernels are the SDPA/MHA product and live under `library/`
(post-#8977 split): kernel defs in `library/kernels/`, verify/parity/bench
drivers in `library/builders/`, dispatch in `library/dispatch/`. The reusable
attention **helper** layer stays in `platform/` (`library → platform` one-way).

Production tiled matrix-core, paged-KV decode:
- `library/kernels/common/attention_unified.py`
- `library/kernels/gfx950/attention_tiled_2d.py`, `library/kernels/gfx942/attention_tiled_2d.py`, `library/kernels/gfx1250/attention_tiled_2d.py`
- `library/kernels/gfx950/attention_tiled_3d.py`, `library/kernels/gfx942/attention_tiled_3d.py`, `library/kernels/gfx1250/attention_tiled_3d.py`
- `library/kernels/gfx950/attention_tiled_2d_fastkv_regp.py` -- fast paged-KV + register-resident P (gfx950)
- `library/kernels/gfx950/attention_dense.py` -- dense flash prefill (strided Q/K/V/O views, or paged K/V for one
  sequence or packed varlen sequences); block orders and grid choice: [case study](../architecture/attention_thread_block_mapping_case_study.md).
  Optional fp8 e4m3 (OCP) K/V (`kv_storage_dtype="fp8e4m3"`) with per-tensor `k_scale` /
  `v_scale`, dequantized on load into the bf16/fp16 compute path; default-order grid body
  only, aligned contiguous (non-paged) KV, no sinks
- `library/kernels/gfx942/attention_dense.py` -- the gfx942 dense prefill body
  (contiguous or paged K/V). It takes the
  same fp8 K/V cache through the shared loader in `library/kernels/common/_attention_fp8_kv_load.py`,
  but in the encoding its own `cvt_pk_f32_fp8` family decodes: FNUZ (`torch.float8_e4m3fnuz`),
  not the OCP bytes gfx950 reads. The two refuse each other's encoding rather than
  mis-decoding it. Per-arch refusals and the shared ones are in
  [SUPPORT_MATRIX.md](../../python/rocke/instances/SUPPORT_MATRIX.md) under `attention_dense`
- `library/kernels/common/fmha_mfma.py` (unified MFMA/WMMA forward, MFMA on CDNA / WMMA on RDNA).
  Opt-in `FmhaMfmaSpec.free_stride` adds per-tensor batch strides and rebases Q/K/V/O per batch
  (`global_ptr_add`), so one kernel reads BSHD, BHSD, general strides and packed QKV. Default off and
  byte-identical. The builder has no C++ mirror yet, though both lowerers emit it identically, so
  the default backend serves it. Host strides: `_sdpa_fwd_strides.py`.
- `platform/python/rocke/helpers/attention.py`

 FMHA expansion (CK Tile `01_fmha` family parity), all under `library/kernels/common/`:
- `_fmha_common.py` -- shared FmhaCommonSpec + scalar-inner body
- `_fmha_warp_body.py` -- shared warp-tiled inner body
- `fmha_varlen.py` -- 01_fmha varlen
- `fmha_appendkv.py` -- 01_fmha appendkv (with optional rotary)
- `fmha_paged_prefill.py` -- 01_fmha pagedkv_prefill
- `fmha_splitkv_decode.py` -- 01_fmha splitkv (segment + reduce)
- `fmha_head_grouping.py` -- 01_fmha head_grouping (GQA / MQA)
- `fmha_bwd.py` -- 01_fmha bwd (dQ / dK / dV atomic)
- `fmha_fwd_fp8.py` -- 01_fmha fp8 (per-tensor scales)

RDNA / gfx1250 WMMA forward:
- `library/kernels/gfx1151/wmma_fmha_fwd_v2.py` -- gfx11 / gfx12 multi-wave WMMA prefill
  (one query row per lane, transposed S/PV, shared padded LDS K/V; runtime shapes,
  head counts incl. a separate V head count, head widths, masks and bias strides;
  baked features: additive bias (fp32 or the Q dtype, see
  [RDNA additive bias](#rdna-additive-bias)), softcap, attention sinks, ALiBi, QQ-bias,
  OCP E4M3FN K/V, ragged and
  paged (power-of-two page; separate K and V block tables, which may be one table) layouts,
  a batch-strided Q against a paged cache (`dense_q`)
  and per-sequence live query counts (`seqused_q`); body in
  `platform/python/rocke/helpers/rdna_attention.py`)
- `library/kernels/gfx1151/wmma_fmha_decode.py` -- gfx11 / gfx12 split-KV, GQA-packed WMMA
  decode (Sq up to a few 16-row tiles: decode, speculative decode, cross attention); runtime
  split count with a fused or separate merge (`build_wmma_fmha_decode_module` ships decode +
  merge as one code object), runtime head counts incl. a separate V head count, head widths,
  masks and bias strides; the same baked features as the prefill; host helpers for split
  count, grids and workspace mirrored in C (`instance_gfx1151_wmma_fmha_decode.h`)
- `library/kernels/gfx1250/wmma_attention_fwd.py`, `library/kernels/gfx1250/_wmma_attention_common.py`

Helpers (all under `platform/python/rocke/helpers/`):
- `rotary.py` -- RoPE (interleaved + half layouts)
- `rng.py` -- Philox4x32-10 RNG for dropout
- `attention.py` (ext) -- alibi_bias_log2, alibi_bias_matrix, custom_mask
- `mfma_attention.py`, `mfma_attention_bwd.py` -- dtype-specific MFMA dispatch; `wmma_attention.py` -- the wave32 WMMA forward body (re-exported from `mfma_attention.py`)

 Sage + sparse attention (CK Tile `49_sageattention`, `50_sparse_attn`), under `library/kernels/common/`:
- `sage_attention.py` -- 4 quant variants (fp16/bf16, fp8-bf16, i8-fp8, i4-fp8)
- `sparse_attention.py` -- jenga + VSA sparse fwd

Helpers (under `platform/python/rocke/helpers/`):
- `qk_scale.py` -- per-head / per-block Q+K scale loaders
- `codebook.py` -- i8 / i4 -> fp8 codebook dequant chains
- `sparse_iter.py` -- block-sparse bitmap + VSA LUT K-iterators

The shipped stack supports scalar correctness kernels, tiled 2D matrix-core
kernels, and tiled 3D split-KV pipelines; scalar-inner kernels for every FMHA
variant CK Tile ships in `01_fmha`; Sage attention (four quant variants sharing
one builder); and two sparse attention kernels (Jenga block-sparse + VSA
variable-size). Per-variant spec surfaces mirror the pattern used for StreamK /
block-scale GEMM.

Arch coverage: the cross-arch builders live in `library/kernels/common/` and the
arch-specialized tiled bodies in `library/kernels/gfx942/`,
`library/kernels/gfx950/`, and `library/kernels/gfx1250/` (the gfx950 tiled-2D
kernel uses the wide-K MFMA atoms + `ds_read_*_tr_*`; gfx942 uses the narrow
16x16x16 atom; gfx1250 uses wave32 WMMA). The tiled FMHA forward
(`build_fmha_fwd_mfma`) emits one unified body that lowers to **MFMA on CDNA
(gfx942 / gfx950, wave64)** or **WMMA on RDNA (gfx1151 / gfx1201 RDNA4,
wave32)** by selecting the atom family from the target's MMA catalog; the
scalar unified 2D/3D kernels compile across the supported arches.

## Main Concepts

The gfx942/gfx950 tiled 3D decode kernels also accept non-paged, strided KV
through `kv_layout="strided"`. See the
[input contract and adapter usage](../../../docs/strided-kv-decode.md)
for BHSD/BSHD views, bounded outer strides, per-sequence lengths, and validation.

`UnifiedAttentionProblem` describes the problem and selects between paths.

The runtime entry point:

```text
run_unified_attention_torch(...)
```

Path selection:

```text
auto -> prefer tiled 3D for long-context decode
 -> use tiled 2D where appropriate
 -> scalar 2D for simple correctness/reference paths
```

The runtime caches HSACO and launchers by semantic problem keys. This matters because attention benchmarks should not include recompilation or module-load costs.

## Attention Features

Current coverage (verified via `library/builders/gfx950/attention/prefill/parity_unified_attention.py` `default` scenario set):

- causal masking (`rocke.helpers.attention::causal_mask`);
- sliding window (`sliding_window_mask`);
- softcap (`apply_softcap_log2`, `apply_softcap_scalar`);
- sinks;
- ALiBi (positional bias);
- QQ bias (query-query bias);
- fp16 and bf16 storage;
- head sizes 64, 128, and 256;
- block_size 16 and 64;
- paged KV cache (transform DAG `indirect + unmerge` for `block_tables`);
- FP8 K/V cache via `UnifiedAttentionProblem.use_fp8` (per-tensor `k_scale` / `v_scale`, cache stored as `fp8e4m3`) with output scale/clamp;
- 2D scalar correctness kernel + 2D MFMA tiled kernel;
- 3D split-KV (segment + reduce pipeline).

Additive attention bias (`UnifiedAttentionProblem.use_additive_bias`): an fp32
`[B, H, Sq, Sk]` bias added to the scores after softcap, like ALiBi/QQ bias
(`softcap(scale * Q K^T) + bias`), broadcastable over B and/or H via a
zero stride, indexed by the query head under GQA. Forward only, and on the unified
path **gfx950 only** (tiled 2D and 3D split-KV, in both engines); other arches report
it unsupported through `supports_native_unified_attention_tiled` / `_3d_tiled`. That
limit is the unified path's: the gfx942 / gfx950 dense kernels serve the bias too
([Dense additive bias](#dense-additive-bias)), and RDNA serves it through its WMMA
kernels ([RDNA additive bias](#rdna-additive-bias)). A gfx950
`AttentionRequest(use_attn_bias=True)` with an f32 bias reaches it through the
unified routes and the gfx950 tuning candidates. Verified by the
on-GPU numeric lane
[test_attention_additive_bias_gfx950_numeric.py](../../../library/tests/test_attention_additive_bias_gfx950_numeric.py)
rather than the parity scenario set above; knob semantics are in the
[builders/common Knob reference](../../../library/builders/common/README.md#knob-reference).

bf16 attention uses the `mfma_f32_16x16x16_bf16` op via the `_1k` LLVM variant (with `<4 x i16>` operands; the plain `bf16.16x16x16` intrinsic does not exist on this target).

### Dense additive bias

The contract both dense kernels (`library/kernels/{gfx942,gfx950}/attention_dense.py`,
`use_additive_bias=True`) hold for the additive bias, hipDNN's `attn_mask` and
PyTorch's float `attn_mask`. Each arch's prefill builder README
([gfx942](../../../library/builders/gfx942/attention/prefill/README.md),
[gfx950](../../../library/builders/gfx950/attention/prefill/README.md)) gives what
differs per arch: the grids and bodies that serve it, what it composes with, what is
refused, and an example.

- **Formula.** `softmax(scale * Q K^T + bias)`: the bias is added after the scale,
  before the mask. In the kernels' log2 domain the score gains `bias * log2e`.
- **Arguments.** The kernel takes the bias pointer and its batch, head and query
  strides after every other parameter except the twelve
  [launch-time strides](#launch-time-strides), which stay last
  (`attention_dense_signature` is the order). The kernel name gains `addb`.
- **Layout.** fp32 `[B|1, Hq|1, Sq|1, Skv]`, on q's device, indexed by the query
  head (not the KV head). The key axis must be full length at unit stride; the other
  strides are free (a padded row pitch works), and an extent-1 axis broadcasts
  through stride 0.
- **Size.** The kernel indexes the bias in i32: a launch whose largest element index
  reaches `2**31` (8 GiB of fp32) raises `NotImplementedError`; broadcast an axis or
  split the launch. Strides that reach past the tensor's storage raise `ValueError`.
- **Masking values.** `-inf` masks a key. A row with no unmasked key, including one a
  sliding window leaves without a key whatever its bias, writes zero output and
  `LSE=-inf` (`LSE=sink` with a finite sink), as the hipDNN reference does for a row
  of `-inf` scores. A finite bias is an ordinary score, except that one below `-2**97`
  (about -1.6e29) is raised to that, which keeps it above the kernel's own mask
  sentinel. A row whose visible keys are all below it (e.g. `finfo(float32).min`
  padding) therefore gets the uniform softmax over them, as the reference and PyTorch
  give it (O = mean(V) over the keys the mask leaves), with an `LSE` of about `-2**97`
  where theirs is about the bias itself; biases that differ below `-2**97` are not told
  apart. A NaN bias on a visible key makes its row NaN (O and `LSE`), as in the
  reference; a NaN on a key the mask removes is ignored. A bias above about 2.3e38
  overflows to a NaN row.
- **Packed Q, K, V and O only.** The bias bodies take the twelve launch-time stride
  arguments and ignore them: the bias read indexes only by the bias's own three
  strides. A strided Q, K, V or O raises `ValueError`; the hipDNN engines decline
  such a graph with the cause `attn_mask`. Serving strides in the bias bodies is open
  work.

The gfx950 dense kernel (`Gfx950AttentionDenseSpec.use_additive_bias`) serves the bias
above on its grid body (not persistent, not paged). It composes with every mask (the
numeric lane runs none, top-left, bottom-right and the sliding window; lookahead is
covered by host tests only), ragged lengths, varlen (indexed by in-sequence position),
sinks and LSE. Its bias-on body scales each score into the log2 domain right after the
QK MFMA (`s~ * kappa + bias * log2e`, where `s~` is the raw MFMA score and `kappa` is
`qk_scale = scale * log2e`, the notation of
`library/builders/gfx950/attention/ALGORITHM.md` section 0) instead of folding the
scale into the row max and the exp2 FMA, which a per-key term would break; the
bias-off IR is unchanged. Unlike the unified kernels (knob reference above), the dense
kernels add the bias before the mask, raise it to at least `-2**97` and write zeros for
a row with no unmasked key (the contract above).
Numerics:
[test_attention_dense_bias_gfx950_gpu.py](../../../library/tests/test_attention_dense_bias_gfx950_gpu.py),
which the CI GPU lane runs; the bias-on cases that
[known_gaps.md](../development/known_gaps.md) names (the windowed start-tile clamp
included) pin its IR in the representative golden. The hipDNN engine `hipkernel:Gfx950AttentionDense` serves an fp32
`attn_mask` through its `use_additive_bias` variants (128/64 tile).

The gfx942 dense kernel (`Gfx942AttentionDenseSpec.use_additive_bias`) serves the
bias above on both its grids (default and persistent). It has no ragged or varlen
body, so every row and key it visits lies inside the bias; it composes with
every mask it serves (none, top-left, bottom-right, sliding window), sinks and LSE.
It refuses the KV-segment split (the segment store skips the bias epilogue), the
`lds_num_buffers=2` / `v_reg_prefetch=True` K/V pipeline (the bias load queues behind
the next tile's loads) and paged K/V. Its scores are already in the log2 domain when
the bias-on code adds the bias times log2e, ahead of the mask, so unlike the gfx950
body it does not rescale them; the bias-off IR is unchanged.
`use_bias_x4` chooses 4-wide or scalar bias loads; the policy
(`_use_bias_x4`, whose docstring gives its reasons) picks 4-wide loads for every bias
body, and the name tags only an explicit value that differs from it. Tests: the host contract
[test_attention_dense_bias_gfx942.py](../../../library/tests/test_attention_dense_bias_gfx942.py)
(CPU lane), the numerics
[test_attention_dense_bias_gfx942_gpu.py](../../../library/tests/test_attention_dense_bias_gfx942_gpu.py),
which the CI GPU lane runs; bias-on cases pin its IR in the representative golden
(see the [prefill builder README](../../../library/builders/gfx942/attention/prefill/README.md)).

### RDNA additive bias

On gfx11 / gfx12 the WMMA prefill and decode kernels
(`library/kernels/gfx1151/wmma_fmha_fwd_v2.py`, `wmma_fmha_decode.py`, spec field
`bias`) serve the same additive bias, reached from `AttentionRequest(use_attn_bias=True,
attn_bias_dtype="f32" | "q")` (only the RDNA routes accept `attn_bias_dtype="q"`; the
CDNA routes take an f32 bias); `UnifiedAttentionProblem.use_additive_bias` does not apply
here.
The bias is `[B|1, Hq|1, Sq|1, Sk]` with a unit key stride and one runtime element stride
per leading axis (0 broadcasts), read in fp32 or in the Q dtype through a bounded buffer
resource (per (batch, head) in the prefill, per batch in the decode), so a read past the
slice returns 0. It is indexed by the query head (GQA / MQA), and the query row is
sequence-local on the ragged and paged layouts.
Scores take softcap, then ALiBi, QQ-bias and the bias, then the masks: the bias comes
before the masks as in the gfx942 / gfx950 dense kernels and the gfx950 unified 3D
split-KV kernel (which loads the bias under the mask predicate, then applies the mask
select); the gfx950 unified 2D kernel masks first, then adds it. It composes with every
mask, LSE, sinks, ALiBi, QQ-bias, softcap and fp8 K/V in the kernels, on the dense,
ragged and paged layouts. The hipDNN engines
`hipkernel:Gfx1151WmmaAttention` and `hipkernel:Gfx1151WmmaAttentionDecode` ship
fp32 and Q-dtype bias objects of every dense bucket and decode bucket, and of every
paged prefill object without attention sinks, so hipDNN's `attn_mask` is served on
dense and paged graphs. The kernels compose sinks with a bias, but the catalog does not
ship paged objects with both yet, so such a graph is declined with its cause logged
([RDNA hipDNN catalog gaps](../../../library/dispatch/attention/README.md#rdna-hipdnn-catalog-gaps)).
Numerics: the bias cases of
[test_wmma_fmha_fwd_v2_features.py](../../../library/tests/test_wmma_fmha_fwd_v2_features.py),
[test_wmma_fmha_fwd_v2_numeric.py](../../../library/tests/test_wmma_fmha_fwd_v2_numeric.py)
and [test_wmma_fmha_decode_numeric.py](../../../library/tests/test_wmma_fmha_decode_numeric.py).

### CK Tile family parity

CK Tile ``01_fmha`` family parity:
- variable-length packed-batch fwd (`fmha_varlen.py`);
- KV-cache append with optional rotary apply (`fmha_appendkv.py`);
- paged-KV prefill (`fmha_paged_prefill.py`);
- two-launch split-KV decode (`fmha_splitkv_decode.py`);
- GQA / MQA (`fmha_head_grouping.py`);
- backward dQ / dK / dV with atomic fp32 accumulate (`fmha_bwd.py`);
- FP8 KV cache with per-tensor `k_scale` / `v_scale` (`fmha_fwd_fp8.py`);
- additional mask families: alibi-bias-log2, alibi-bias-matrix, custom-mask (i8);
- rotary position embedding helpers: interleaved + LLaMA-half layouts;
- Philox4x32-10 RNG for dropout (CK Tile bit-for-bit compatible).

 kernels are v1 scalar-inner correctness oracles -- the body is shared
across every variant via `_fmha_common.fmha_fwd_inner_body`. The v2 MFMA
hoists drop in via the same spec surface; the production tiled MFMA bodies
already live in `attention_tiled_2d.py` / `attention_tiled_3d.py` and will be
hoisted under the same `FmhaCommonSpec` in v2.

The FP8 path uses the existing `cvt_fp8_to_f32` / `cvt_bf8_to_f32`
intrinsics and per-tensor scales. Per-block / per-head Q+K scales arrive
via `rocke.helpers.qk_scale` and are wired into `kernels.common.sage_attention`.

CK Tile ``49_sageattention``, ``50_sparse_attn``:
- Sage attention fwd with four ``quant_mode`` variants:
 - ``"fp16_bf16"`` -- baseline (pipeline validation path).
 - ``"fp8_bf16"`` -- fp8e4m3 K/V + per-block scales (real Sage).
 - ``"i8_fp8_bf16"`` -- i8 K/V; codebook re-materialises fp8 per element.
 - ``"i4_fp8_bf16"`` -- packed i4 K/V (two nibbles per byte) + 16-entry codebook.
- Block-sparse attention (``jenga_sparse_attention``) -- one-hot
 ``Mask[q_block, k_block]`` bitmap drives a per-K-block ``scf.if`` guard.
- Variable-size attention (``vsa_sparse_attention``) -- per-q LUT
 ``BlockLut[q_block, slot]`` of length ``BlockCount[q_block]``.
- Per-head / per-block QK scale loaders shared across the Sage family.
- i8 / i4 codebook dequant chains shared with the Sage int variants.
- Block-sparse / VSA K-iterators shared between the two sparse kernels.

## Helper Layer

File:

```text
platform/python/rocke/helpers/attention.py
```

Important helper ideas:

- online softmax state;
- paged KV descriptor;
- query/output descriptors;
- config selection for 2D and 3D;
- warp XOR reductions for max/sum;
- softcap in log2 space;
- causal and sliding-window masks;
- dtype-specific MFMA dispatch helpers.

Attention uses both raw IR and descriptors. Addressing is descriptor-friendly; butterfly reductions and some per-warp control patterns are specialized enough to stay closer to raw IR.

## MFMA / WMMA Forward Body Extension Points

Files:

```text
platform/python/rocke/helpers/mfma_attention.py        # MFMA forward inner body (dispatches to the WMMA body on wave32)
platform/python/rocke/helpers/wmma_attention.py        # WMMA (wave32) forward inner body
platform/python/rocke/helpers/_attention_shared.py     # row reduce / K-tile size / dtype map shared by both
platform/python/rocke/helpers/attention_fwd_ext.py     # the extension carrier and its emitters
platform/python/rocke/helpers/attention_band.py        # runtime two-sided band (shell-side)
```

`mfma_attention_fwd_inner_body` (which dispatches to the WMMA body on gfx11 / gfx12) takes one extra
keyword-only argument, `ext: Optional[AttnFwdExt] = None`. With `ext=None` (or an `AttnFwdExt()` with every
field at its default) the emitted IR is byte-identical to a build that does not know about the argument, so
existing kernels, kernel names and cache keys are unchanged. The existing hook conventions
(`extra_score_transform` in the body, the three-argument form in the warp body, the C function-pointer form in
the C++ twin) are untouched; the new options are Python-only and opt-in.

```python
AttnFwdExt(
    score_hook=None,        # (b, score, ScoreCoord) -> score
    seqlen_q=None,          # i32 runtime query length
    guard_seqlen_k=False,   # runtime key-length tail guard
    epilogue_hook=None,     # (b, RowEpilogue) -> Optional[i1]
)
```

- `score_hook` runs once per accumulator slot (four on MFMA, eight on WMMA) after the `scale_log2` multiply and
  the legacy `extra_score_transform`, before the key-tail select and the body's own mask. `ScoreCoord` carries
  `q_row` and `k_col` (i32, in-sequence), the raw K-loop value `kt`, the `slot`, and `q_valid` / `k_valid`
  (i1, `None` unless the matching guard is enabled). Scores are in the log2 domain: an additive natural-log
  bias must be multiplied by `LOG2E`. Loads inside the hook must be guarded by `q_valid` / `k_valid`.
- `seqlen_q` clamps Q addresses (the in-sequence row is pulled back; the overshoot is subtracted from the
  physical row, so callers that fold the batch into `q_tile_base` and pass `q_pos_base` can use it) and wraps
  the O store in `scf.if(q_row < seqlen_q)`, so rows past the sequence are never read or written.
- `guard_seqlen_k` uses a ceiling K trip count, clamps the K and V row addresses to the last valid key and
  masks key columns past `seqlen_k` with `-inf`. A caller that supplies `k_tile_stop` must supply a ceiling.
- `epilogue_hook` runs once per row slot after the K loop with a `RowEpilogue`: `q_row`, `m_log2` (running max,
  log2 domain), `l` (running sum), `row_valid`, `in_range`, and `is_row_leader` (true on exactly one lane of
  the row, for single-writer stores). `natural_lse_from_log2_stats` gives `LN2 * (m_log2 + log2(l))`. When the
  hook returns an i1 it is ANDed into the output-store validity. When `seqlen_q` or `epilogue_hook` is set the
  body stores O itself (invalid rows store exactly `0.0`, by select) and returns; the LSE is written by the hook.

Validity contract. A row is valid when its running max rose above `ROW_VALID_SENTINEL` (`-1e29`; the max
starts at `-1e30`) and the row is inside `seqlen_q`. This does not depend on `l`. Cells masked by a hook must
be filled with a true `-inf` (or a value at or below `-1e30`); with a milder finite fill the hook must return a
validity predicate derived from its mask or bounds. The body's own mask keeps its finite `-1e30` fill.

Not supported with `ext`: fp8 / bf8 K/V storage (raises `ValueError` before any emission) and the wide-atom
paths.

`attention_band.py` is a utility for the shell that owns the hooks; the bodies never call it.
`AttnRuntimeBounds(seqlen_q, seqlen_k, diag_offset=0, left_bound=-1, right_bound=-1)` accepts Python ints or
i32 values; `BandEmitter` provides `row_band`, `col_in`, `cell_keep`, `k_tile_range` and `k_tile_count_ceil`.

    keep(q, k) = k < seqlen_k
             and (right < 0 or k <= q + diag_offset + right)
             and (left  < 0 or k >= q + diag_offset - left)

`diag_offset` is `0` for a top-left diagonal and `seqlen_k - seqlen_q` for bottom-right. A row is valid when it
is inside `seqlen_q` and its band clipped to `[0, seqlen_k)` is non-empty. Bounds must stay below `2**30`.

Batch strides need no body support: a shell rebases the Q/K/V/O pointers by a 64-bit byte offset
(`global_ptr_add`) and passes per-slab strides. Rebased byte offsets must keep the vector-load alignment the
parameters declare.

Tests: `platform/tests/instances/test_attention_fwd_ext_ir.py`, `test_attention_band_ir.py` (offline) and
`test_attention_fwd_ext_numeric.py` (device, probe shell `_attention_fwd_ext_harness.py`).

## LSE Store (Forward Epilogue)

`kernels/common/_lse_store.py` provides epilogue-hook factories that store the log-sum-exp of each query row from the
MFMA / WMMA forward body (see the hook contract above). They are Python-only and opt-in: nothing changes unless the hook is
passed through `AttnFwdExt.epilogue_hook`.

Convention:

- natural log: `LSE = (m_log2 + log2(l)) * ln(2)`, with `m_log2` the running max in the log2 domain and `l` the running sum of
  `exp2(s - m_log2)`;
- stored as FP32;
- `-inf` for a row with no kept key. Dead rows are decided from the body's row validity (running-max sentinel and
  `q_row < seqlen_q`) plus the optional `extra_valid` predicate the caller supplies -- never from `l`;
- rows `>= seqlen_q` are not written; nothing is allocated (no LDS, no scratch).

```python
from kernels.common._lse_store import make_mfma_lse_epilogue, make_wmma_lse_epilogue

hook = make_mfma_lse_epilogue(          # make_wmma_lse_epilogue for the WMMA body
    b, lse_ptr, head_idx=head,
    row_stride=1, head_stride=seqlen_q,  # [B, H_q, S_q, 1]; batch via batch_idx/batch_stride
    extra_valid=None,                    # optional (b, RowEpilogue) -> i1, also returned to the body
)
ext = AttnFwdExt(seqlen_q=seqlen_q, epilogue_hook=hook, ...)
```

Element index of a row is `(row_base + q_row) * row_stride + head_idx * head_stride`; strides are ints or i32 values. For a
packed `[T_q, H_q, 1]` output use `row_stride=H_q`, `head_stride=1` and `row_base` = first token of the sequence. With
`batch_idx` and `batch_stride` the pointer is rebased once with a 64-bit byte offset. The MFMA accumulator replicates a row
across 16 lanes (4 row slots per lane) and the WMMA accumulator gives a lane 8 row slots; the body passes `is_row_leader`
(one lane per row), so each row is stored exactly once. The factories only differ in the slot count they accept.

## Scalar 2D Kernel

File:

```text
library/kernels/common/attention_unified.py
```

Concept:

```text
one workgroup computes one output scalar or narrow output unit for a query/head/dim coordinate
```

This is not the fastest path. It is valuable because it is direct and easier to validate.

Step by step:

```text
1. Decode workgroup IDs into query token, query head, and dimension.
2. Read sequence metadata such as cu_q and KV lengths.
3. Locate the query vector Q.
4. Initialize online softmax state:
 m = -inf
 l = 0
 acc = 0
5. Loop over all valid KV tokens for this query.
6. For each KV token:
 - resolve paged KV physical block through block table;
 - load K element(s);
 - accumulate qk dot in f32;
 - apply scale;
 - apply optional softcap;
 - apply causal/sliding/window masks;
 - update online softmax max m;
 - update denominator l;
 - load V;
 - update weighted accumulator.
7. Normalize acc by l.
8. Convert to output dtype.
9. Store output.
```

Correctness-sensitive details:

- the online softmax update must rescale prior accumulator when a new max appears;
- mask order must match reference semantics;
- paged KV table lookup must be part of address computation, not a post-hoc pointer adjustment;
- output should be compared against the AITER/PyTorch reference with dtype-appropriate tolerances.

## Tiled 2D Kernel

File:

```text
library/kernels/gfx950/attention_tiled_2d.py  (variants: library/kernels/gfx942/attention_tiled_2d.py, library/kernels/gfx1250/attention_tiled_2d.py)
```

Concept:

```text
one CTA covers a Q block and one KV head
```

High-level stages:

```text
1. Stage Q into LDS.
2. Iterate over K/V tiles.
3. Compute QK with MFMA.
4. Apply softcap, then masks and bias.
5. Online softmax reduce per row.
6. Compute P*V with MFMA.
7. Store output with coalesced vector stores.
```

Detailed flow:

```text
1. Workgroup IDs identify:
 - query block;
 - KV head;
 - batch/sequence context.

2. Load query tile:
 - descriptor maps query token/head/dim to Q memory;
 - threads cooperatively stage Q into LDS;
 - invalid query rows are masked.

3. For each KV tile:
 - use paged-KV descriptor to map logical token to physical block;
 - async-load or buffer-load K tile;
 - load V tile as needed;
 - wait/sync before LDS reads.

4. QK:
 - read Q and K fragments from LDS;
 - issue MFMA for q x k;
 - produce f32 score fragments.

5. Score processing:
 - apply scale;
 - apply softcap when configured;
 - apply causal and sliding-window masks (invalid positions become -inf);
 - add ALiBi/QQ bias if configured;
 - add the additive bias if configured (gfx950).

 The biases are added after the softcap, so the score is
 `softcap(scale * Q K^T) + bias`.

6. Online softmax:
 - reduce row max across lanes/waves;
 - compute exp2(score - max);
 - reduce row sum;
 - rescale previous accumulator and denominator;
 - update state.

7. P*V:
 - probabilities are staged/arranged for MFMA;
 - V fragments are read, often with transpose-friendly LDS patterns;
 - accumulate f32 output fragments.

8. Output:
 - normalize by denominator;
 - convert to fp16/bf16;
 - cshuffle-like or vectorized store to output descriptor.
```

Tiled 2D is useful for chunked prefill, sliding-window rows, and moderate contexts. It can under-occupy for long single-token decode compared with split-KV 3D.

## Tiled 3D Split-KV Kernel

Files:

```text
library/kernels/gfx950/attention_tiled_3d.py  (variants: library/kernels/gfx942/attention_tiled_3d.py, library/kernels/gfx1250/attention_tiled_3d.py)
```

The 3D path has two stages:

```text
segment kernel
reduce kernel
```

Runtime uses `PipelineLauncher` to launch both on one stream with managed workspaces.

## 3D Segment Kernel

Grid:

```text
grid_x = total query blocks
         (gfx942/gfx950, every sequence decoding: num_seqs; use_decode_grid)
grid_y = KV heads
grid_z = KV segments
```

Each workgroup processes one KV segment for one query block/head.

Step by step:

```text
1. Decode q block, kv head, and segment index.
2. Determine segment KV token range.
3. Stage Q (gfx942/gfx950: in LDS, then read into registers once).
4. Iterate only over KV tiles in this segment.
5. Compute QK with MFMA (gfx942/gfx950: S^T = K Q^T, so each lane owns
   one query row).
6. Apply softcap, then masks and bias.
7. Maintain online softmax state for this segment (gfx942/gfx950: one
   m / l pair per lane):
 - seg_max
 - seg_expsum
 - seg_output accumulator
8. Write segment output workspace:
 - segm_output in f32
 - segm_max
 - segm_expsum
```

The segment kernel does not produce the final normalized output when multiple segments exist. It produces numerically stable partials.

On gfx942 and gfx950 the transposed S^T layout keeps P in registers as the B operand of the PV MFMA (O^T = V^T P^T), so no P tile goes through LDS. The derivation, the differences between the two architectures, and how many segments a decode launch uses are in [gfx950 ALGORITHM.md §5.1](../../../library/builders/gfx950/attention/ALGORITHM.md#51-inside-the-segment-kernel) and [§6.1](../../../library/builders/gfx950/attention/ALGORITHM.md#61-how-many-segments-the-decode-split-rule), and in [gfx942 ALGORITHM.md §8](../../../library/builders/gfx942/attention/ALGORITHM.md#8-the-decode-path-3d-split-kv).

## 3D Reduce Kernel

Grid:

```text
grid_x = total query tokens
grid_y = query heads
grid_z = 1
```

Step by step:

```text
1. Load all segment maxima for the query/head.
2. Compute overall maximum:
 overall_m = max(seg_m)
3. For each segment:
 - weight = exp2(seg_m - overall_m)
 - denominator contribution = seg_expsum * weight
 - output contribution = seg_output * weight
4. Sum denominator and weighted output across segments.
5. Normalize:
 out = weighted_output / denominator
6. Convert to output dtype.
7. Store final output.
```

This is the standard numerically stable split-softmax combine.

## Workspace

The 3D path uses persistent workspace specs:

```text
segm_output
segm_max
segm_expsum
```

`WorkspacePool` keeps torch tensors alive across launches and avoids allocator lifetime races.

## Paged KV Addressing

Paged KV cache address calculation is non-affine because logical KV blocks map through `block_tables`.

Descriptor shape:

```text
logical token/block
 -> indirect table lookup
 -> physical block
 -> token within block
 -> kv head
 -> dimension
 -> byte offset
```

The transform DAG uses `indirect(...)` and `unmerge(...)` so page-table lookup is part of the descriptor rather than scattered through the kernel.

A cache past the i32 K/V buffer range (`kv_cache_needs_i64_addr`, one threshold for the unified and dense kernels) needs `use_i64_kv_addr`, which dispatch sets at selection from the smallest cache that holds the request (`dense_rules.dense_paged_fields`) and binding raises from the real cache, never clears (`with_num_kv_blocks`), and which changes the kernel identity, not `tuning_id`. The mechanism is in the gfx950 attention `ALGORITHM.md` §7.2 and §8.4.

## Online Softmax

The stable update is conceptually:

```text
new_m = max(old_m, score_max)
old_scale = exp2(old_m - new_m)
score_scale = exp2(score - new_m)
new_l = old_l * old_scale + sum(score_scale)
new_acc = old_acc * old_scale + sum(score_scale * V)
```

This avoids materializing the full attention matrix and keeps numerical behavior stable across long sequences.

## Attention Runtime Path

Runtime path:

```text
1. Build semantic key from problem/config.
2. Check HSACO/launcher cache.
3. If missing, build KernelDef and compile_kernel.
4. Create KernelLauncher or PipelineLauncher.
5. Allocate or reuse workspace.
6. Resolve torch stream.
7. Launch selected path.
8. Optionally time with HIP events.
```

This is why benchmark methodology matters: first-run compile and cache creation are not kernel steady-state.

## Runtime Param Fields

Step 1 above builds the key from the spec. By default *every* spec field participates, so each distinct batch/seqlen combination compiles its own kernel — the AOT instance explosion.

A **runtime param field** is a spec field the kernel body reads as a kernel argument instead of baking into the body. The spec declares them by overriding `runtime_param_fields`, and `attention_dense_cache_key` excludes exactly those fields from the key, so one compiled binary serves every value of them:

```text
attention_dense_cache_key(spec, arch) -> (arch, type(spec), <fields not in runtime_param_fields> + <block order>)
```

The block order the kernel uses is keyed explicitly because auto may pick it from shape fields the key drops.

The declaration lives on the spec that owns the body, not in the shared key function, because the two must agree: declaring a field the body still bakes is a cache collision — different problems served by the wrong binary. `library/tests/test_attention_builds.py::TestAttentionDenseRuntimeShapeCollision` guards that direction by asserting specs sharing a key lower to identical IR.

Both dense kernels opt in, `library/kernels/gfx942/attention_dense.py` and `library/kernels/gfx950/attention_dense.py`, on their default and persistent grids (sliding window included), declaring `("batch", "seqlen_q", "seqlen_kv", "num_query_heads", "num_kv_heads")`. Sub-modes that still bake the shape into the body declare nothing and keep per-shape identity: ragged and contiguous varlen on both arches (paged, one sequence or packed varlen, is runtime-shape and also declares `num_kv_blocks`; only gfx950 paged with a ragged single sequence stays baked), and on gfx950 also bottom-right causal with unequal Q/K lengths and the `gqa_pair` / `gqa_pair_2phase` persistent orders (their workgroup count is a formula of the shape). Equal-length bottom-right adds no extra shape specialization. The persistent body also takes a host-computed fast-division magic/shift pair per work-decode divisor, after those five (`runtime_kernarg_fields`); the pairs are derived from the declared fields, so they do not enter the key. The twelve launch-time stride arguments (below) come after all of these. Every other family declares nothing, so its identity is unchanged.

A spec on the runtime path also drops the `sq`/`sk` tokens from its symbol name, since one symbol now covers all shapes; the gfx942 spec likewise drops `hq`/`kv`. See `## Runtime Assumptions` in [runtime/limitations.md](../runtime/limitations.md) for why partial specialization (baking `batch` while keeping the seqlens runtime) is not safe to ship yet.

### Shape validity moves from compile time to launch time

Declaring a field runtime also moves *when* its validity can be checked. A baked shape is a constant the builder can inspect at emission; a runtime shape is a device-side `mul` of two kernargs, so there is nothing in the IR to look at — and because the field no longer splits the cache key, a check that only ran on a cache miss would be skipped for every later shape served by the same binary.

So shape validity belongs in `supports_attention_dense`, which runs **per launch**: `run_attention_dense` calls it before the launcher-cache lookup, on a spec still carrying the real shape. The checks that are properties of the base spec — dataclass re-validation, positive extents, `block_m % block_n`, and the 32-bit K/V and Q/O extent bounds — live in one shared `check_dense_spec_preflight` in `library/kernels/common/attention_dense_spec.py`, which each arch's `supports_attention_dense` calls before adding its own scope. A check belongs there only if it reads base-spec fields **and** its verdict is the same for every dense body; the LDS budget, dtype/head-size sets, mode rejections, and private knobs all stay per-arch.

The 32-bit bound is **signed**: offsets are built from IRBuilder `add`/`mul`, which lower to `add nsw` / `mul nsw` i32, where overflow is UB rather than a wrap. The buffer-resource `num_records` field is unsigned in hardware, but it is emitted through `const_i32` with no range check and the voffset feeding it is signed, so 2³¹ binds on both paths.

### Launch-time strides

Every gfx942 and gfx950 dense kernel takes twelve trailing `i32` kernel parameters, declared after every other parameter (the Q/K/V/O pointers, scale, the fp8 K/V scales, shape fields, fast-division pairs, sink, cumulative-offset, paged, LSE and KV-segment parameters, and the additive-bias pointer and its three strides): an element stride per `(batch, head, token)` axis for each of Q, K, V and O, named `stride_{q,k,v,o}_{batch,head,token}` (`DENSE_STRIDE_NAMES` in `library/kernels/common/_attention_dense_strides.py`). The head-dim stride is 1 and is not a parameter. The parenthesis is not a layout: each arch's `attention_dense_signature` is the order. For example a gfx950 grid bias kernel without LSE has 26 arguments: 10, then 4 for the bias, then the 12 (see the hipDNN `gfx950_attention_dense` descriptor README). The values are not a spec field, so they do not enter the cache key, the kernel name or the tuning id: one compiled binary serves every layout the host admits, so a BHSD buffer viewed as `[B, S, H, D]`, a batch slice or a packed QKV view launches without a copy.

The grid, KV-segment grid and persistent bodies address Q, K, V and O through them (`_reads_dense_strides` in each arch's `attention_dense.py`; `body_serves_strides` is its public form). The other bodies take the same arguments and ignore them, so the host launches them with packed `[B, S, H, D]` tensors only: on gfx950 the `gqa_pair` orders, and ragged, varlen and paged specs; on gfx942 the `v_reg_prefetch=1` and `lds_num_buffers=2` pipelines and paged specs; and on both the fp8 K/V-cache bodies (`kv_storage_dtype`) and the additive-bias bodies (`use_additive_bias`). The fp8 bodies are packed-only for two reasons: the sync-dequant loader reads K/V with a flat `k_base + row * (num_kv_heads * head_size) + d` packed element offset, which is not the `stride_k_token` launch argument it ignores, rather than the per-slab buffer resource the strided path hands out, and the kernel-side callers pass the constant `DENSE_ELEM_BYTES` of 2 while fp8 K/V are 1 byte per element: `emit_dense_slab_ptr` scales by it and `_kv_slab_rsrc` hands it to `dense_slab_bytes` as `elem_bytes`. `dense_slab_bytes` and the host admission (`dense_kv_elem_bytes`) are both parametrised and take the real width, so the hard-coding is at those call sites, not in the shared helpers. The bias read indexes only by the bias's own three strides; the bias bodies address packed Q, K, V and O, and on gfx950 the D128 bias body with LSE already sits at the 256-VGPR budget, so the extra stride arithmetic may not fit. Serving strides in these families is open work, family by family.

`run_attention_dense_torch` reads the strides off the four tensor views and passes them through `admit_dense_launch_strides`, whose stride check `dense_strides_admit` declines with one of `DENSE_STRIDE_REASONS` (`operand`, `head_dim_stride`, `stride_alignment`, `overlap`, `pointer_alignment`, `size_limit`): every stride of an axis longer than 1 is a positive multiple of 8 elements, the token stride is at least the head size, no view overlaps itself, and each base is 16-byte aligned. The alignment is measured on the real address, also for a raw address or an object with only `data_ptr()` or `ptr()`. A view with `stride()` is judged packed by its strides (extent-1 axes ignored), not by `is_contiguous()`; a view with no `stride()` that says it is not contiguous is refused, because its layout cannot be read. A strided O is refused with `kv_segments > 1` (the combine kernel writes packed O), and so is an O whose byte span meets that of Q, K or V, or of the additive bias or the sinks, LSE on or off: the kernels write O while other workgroups still read those inputs, so a shared span would give a wrong result with no error (spans come from each view's dims and strides; a raw address on a varlen or paged body is not checked; an empty array shares no byte). With LSE on, the LSE buffer is held apart from every array of the launch the same way. The hipDNN engines apply the stride check through a C++ twin (`denseStridesAdmit` in `AttentionDenseStrides.hpp`), and the two are held to one vectors file (`platform/tests/golden/attention_dense_stride_vectors.json`). The overlap checks are written separately in each language, each with its own tests; the vectors file does not cover them. In Python, `_launch_aliasing.refuse_span_overlap` is the one check and refusal: `_refuse_output_overlap` asks it for O against Q, K and V, and `validate_dense_launch` asks `refuse_output_aliasing` for O against the bias and the sinks. In the engines' `launch()`, `requireOutputDisjointFromInputs` and `requireStatsDisjointFromOperands` ask one search, `denseFirstBufferSharing`: O against Q, K, V and the bias (the only other input the engines serve), and the LSE against those and O. K and V are read through one buffer resource per `(batch, head)` slab whose bound `dense_slab_bytes` computes (one function for the host predicate and the kernel); Q and O are rebased per slab by a 64-bit pointer add (`emit_dense_slab_ptr`, shared by both arches). The whole-tensor 32-bit bound above still applies as well.

## Attention Failure Modes

- Comparing 2D CK against 3D Triton or vice versa without labeling algorithm.
- Timing Triton and CK with different event/stream mechanisms.
- Missing stream synchronization with torch allocator.
- Workspace tensors freed before asynchronous kernels complete.
- Segment reduce uses unstable softmax combine.
- Causal/sliding masks applied after softmax update instead of before.
- Paged KV table stride or block size mismatch.
- Head mapping wrong for grouped-query attention.
- 3D segment count too small or too large for occupancy.
- Vectorized output store crosses invalid query/head/dim tail.
