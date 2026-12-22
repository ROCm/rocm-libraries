# `builders/common` — cross-arch attention utilities

This package holds builder-layer modules that are shared across all
architecture targets (gfx942, gfx950, gfx1250, …).

## `attention_spec_builder.py`

`attention_spec_builder.py` is the single seam between an
`UnifiedAttentionProblem` descriptor and the arch-specific tiled-spec
dataclasses (`UnifiedAttention2DTiledSpec`, `UnifiedAttention3DTiledSpec`)
that drive kernel compilation.

`kernels/common/attention_unified.py` imports `_tiled_spec_from_problem`
and `_tiled_3d_spec_from_problem` from here; callers that already import
from that module do not need to change.

### Tiled-2D dispatch cases

`_tiled_spec_from_problem` evaluates branches in the order below; the first
matching branch wins.

#### Branch 1 — gfx1250

When `arch == "gfx1250"`: single-warp wave32 WMMA path.  Fixed
`num_warps=1`, `block_m_per_warp=16`; `tile_size` from `_select_2d_tile_size`.

#### Branch 2 — gfx942 bf16 wide-K flash (`_enable_gfx942_bf16_flash`)

Uses `mfma_f32_32x32x8_bf16` (the CDNA3-legal wide-K atom) with a
transposed V layout.  Two sub-variants:

* **Sliced-K ring** (`_enable_gfx942_flash_k_sliced_ring`): `nw=4`,
  `tile_size=64`, `use_conflict_free_v_store=True`,
  `use_k_single_buffer=False` (ring uses a 3-slot staging scheme).
* **Non-ring**: geometry from `_gfx942_bf16_wide_geometry` — `nw=4` /
  `tile_size=64` for D64, `nw=2` / `use_k_single_buffer=True` for D128;
  cfvst from `_gfx942_bf16_wide_use_cfvst`.

Both sub-variants set `use_mfma_32x32x8=True`, `use_transposed_qk_32x32=True`,
and the `use_transposed_mask_*` flags when `_enable_gfx942_flash_mask_limit`
is true.

#### Branch 3 — gfx942 fp16 flash (`_enable_gfx942_fp16_flash`)

Same 32x32x8 / transposed orientation as branch 2 but for fp16 shapes.
`num_warps` from `_select_gfx942_flash_num_warps`; cfvst and single-buffer
from `_gfx942_flash_use_cfvst` / `_gfx942_flash_use_single_buffer`.

#### Branch 4 — gfx950 / gfx942 generic (default)

All remaining shapes.  Key knob decisions:

| Knob | Condition |
|------|-----------|
| `use_mfma_32x32` | `_enable_mfma_32x32` |
| `use_transposed_qk_32x32` | `_enable_transposed_qk_32x32` |
| `use_transposed_half_local_pv` | same as `use_transposed_qk_32x32` — always stacked on the transposed path |
| `use_transposed_scalar_state` | `_enable_combo_2d OR _enable_transposed_subflags` |
| `use_mfma32_skip_legacy_qreg` | same as `use_transposed_scalar_state` |
| `use_transposed_mask_once` + `use_transposed_mask_limit` | `(combo AND no-SW) OR _enable_transposed_subflags` |
| `use_fast_paged_kv_desc` | combo AND no-SW AND bf16 AND `num_query_heads==64` AND `num_kv_heads==8` |
| `use_register_pv` | `_enable_register_pv`: bf16, no sinks, no SW, no softcap, no alibi, no qq_bias, no additive bias, no fp8 KV, no 32x32 path |
| `use_early_v_schedule` | `_enable_early_v_schedule` |
| `use_v_double_buffer` | `_enable_v_double_buffer` (gfx950 spec only; injected via field-presence guard) |
| `use_sched_barrier` | `_enable_sched_barrier` (gfx950 spec only; field-presence guard) |
| `use_k_single_buffer` | `_enable_k_single_buffer`: d128 small-tile cohort + env opt-in (gfx950 spec only) |
| `use_fp8_mfma_qk` | `_enable_fp8_mfma_qk`: decode fp8 path only |
| `use_i64_kv_addr` | cache size > 2 GiB (see gfx950 README "Paged-cache size" section) |
| `use_additive_bias` | `problem.use_additive_bias` (gfx950 spec only; passed directly by `_spec_gfx950_generic`; RDNA serves the bias through its WMMA kernels instead) |

### Tiled-3D dispatch cases

`_tiled_3d_spec_from_problem` has two branches:

* **gfx1250**: calls `_resolve_gfx1250_tiled3d` to get a `_ResolvedTiled3D`
  struct, then builds the spec from its fields (`num_waves`, `use_wide_lds_reads`,
  `use_dtla_prefetch`, `use_ds_tr_reads`, `use_fused_reduce`, `use_dpp_softmax`, …).
* **gfx942 / gfx950 (default)**: `_num_segments` (with its scope helpers
  `_gfx942_3d_decode_ctas_per_segment` and `_gfx950_3d_decode_ctas_per_segment`),
  `_select_3d_waves_per_eu`,
  `_kv_storage_dtype`, `_gfx942_3d_tile_size_override`,
  `_gfx950_3d_tile_size_override`, `_enable_gfx942_3d_wide_kv_load`,
  `_enable_i64_kv_addr`, `_use_decode_grid`, `_kv_cache_policy_3d`,
  `_kv_lds_swizzle_3d`, `_wave_page_id_load_3d`; on gfx950 only,
  `use_additive_bias` from the problem.

### Knob reference

Every knob a selector resolves must also reach the launcher cache key
(`_tiled_cache_key` / `_tiled_3d_cache_key` in
[`attention_unified.py`](../../kernels/common/attention_unified.py)): add the
selector's resolved output there when you wire it. The key is computed per launch
without building the spec, so a missing entry lets two shapes that build different
kernels share one cached binary.
[`test_attention_tiled_cache_key.py`](../../tests/test_attention_tiled_cache_key.py)
fails when key equality and built-spec equality disagree.

Tiled-3D knobs (gfx942 and gfx950 split-KV segment kernel) come first; the
Knob Catalog in `platform/dsl_docs/optimization/optimization_runbook.md`
(§12.1.K2) lists them with the other 3D fields. What each lever does to a decode
problem by default, with outcomes, caveats and the replay, is in the
[3D decode case study](attention_3d_decode/CASE_STUDY.md).

**`kv_cache_policy`** (3D) — Cache policy of the K/V copies, by the same names
as the 2D field. `_kv_cache_policy_3d` picks `"stream"` (the non-temporal bit only;
`"nt"` also sets SC0 and is a different policy) when every sequence decodes, K/V is
fp16/bf16 and the call's K/V is larger than the 256 MiB last-level cache. The size is
`2 × num_seqs × max_seqlen_k × num_kv_heads × head_size × 2` bytes (K and V, the longest
sequence's length for every sequence, 2 bytes per element). Each K/V byte is read once
per call, so caching K/V that does not fit only evicts other data. A K/V that fits keeps
`"all"`, so the next call over the same cache can hit in the last-level cache. The fp8
K/V loader keeps `"all"`; the gfx942 wide loader takes `"all"` or `"stream"`.

**`use_kv_lds_swizzle`** (3D) — Stores each K/V LDS row's 16-byte chunks
XOR-permuted by the row, which spreads the QK and PV reads over the LDS banks.
The copies fetch permuted source chunks, so the tiles need no padding. fp16/bf16
K/V, paged or strided; `head_size / 8` must be a power of two (the spec rejects, for
example, head size 192). Selected by `_kv_lds_swizzle_3d`.

**`use_wave_page_id_load`** (3D) — The wave loads the segment's page-table
entries 64 at a time, one per lane (the *wave page-id window*, unrelated to a sliding
window), and each tile reads its page ids from those registers, so no page-table load
sits on the KV loop's critical path. Paged
fp16/bf16 K/V. Selected by `_wave_page_id_load_3d`; the decode split rule in
`_num_segments` assumes it where both apply.

**`use_decode_grid`** (3D) — One workgroup per sequence along grid x when every
sequence has one query token, instead of the prefill upper bound and a search
over `query_start_len`. Derived from the problem by `_use_decode_grid`, not a
tuning knob; it stays a spec field because the binary and the launch grid differ.

**`tile_size_override`** (3D) — KV tokens per loop iteration when that is not one
page. gfx950: a multiple of the page size, so each iteration gathers several pages;
`_gfx950_3d_tile_size_override` uses it for decode with too few workgroups to fill the
device, together with the K/V LDS swizzle (paged K/V; strided K/V takes the tile
without it); the multi-page tiles are under revision
([case study §7](attention_3d_decode/CASE_STUDY.md#7-open-items)). gfx942: a divisor of
the page size (sub-page tiles);
`_gfx942_3d_tile_size_override` halves the page for head size 128 and above at
`block_size` 32 and above.

**`use_transposed_half_local_pv`** — Rewrites the PV phase of the transposed
32x32 kernel so each 32-lane warp-half reads only the P rows it owns,
eliminating the cross-half `lane^32` shuffle fetch.  Bit-identical to the
plain transposed path; measured +1.24x on Qwen3-30B-A3B prefill (bf16/d64,
single-seq, q=2048).  Enabled whenever `use_transposed_qk_32x32` is set.

**`use_mfma32_skip_legacy_qreg`** — Drops the dead 16x16 Q gather that the
original 32x32 code-path inherited from the 16x16 body.  After the 32x32
switch the Q registers are gathered in a separate 32x32-aligned loop, so the
legacy gather is a no-op VALU block; removing it shrinks the inner loop without
any correctness impact.  Enabled in the same cohort as `use_transposed_scalar_state`
(combo AND `_enable_transposed_subflags`).

**`use_fast_paged_kv_desc`** — Activates a specialised fast paged-KV descriptor
for the no-SW bf16 combo geometry (`nw=4`, `T=64`).  The descriptor pre-computes
a multi-block pointer stride so the inner loop skips the per-block
`make_buffer_rsrc`; only valid for the exact 64-query / 8-kv-head combination
that the spec's `__post_init__` validator enforces.  (A tensor-parallel-sharded
16q/2kv GQA-8 model also passes `num_queries_per_kv==8` but fails the absolute
head-count check — intentional.)

**`use_register_pv`** — Stores the P matrix in VGPRs rather than publishing
to `P_lds` before the PV multiply.  Requires the 16x16x32 MFMA path
(incompatible with `use_mfma_32x32`; the 32x32 path has its own in-register
P pipeline).  Enabled for bf16 shapes not on the sinks / sliding-window /
softcap / alibi / qq-bias / fp8-KV path.

**`use_agpr_alloc_zero`** — Requests zero AGPR allocation so the LLVM backend
uses VGPR-form MFMA for the PV accumulators, avoiding the AGPR↔VGPR copy
traffic that arises when the online-softmax alpha scaling touches the
accumulator.  Not wired into the production selector (opt-in spec flag, default
OFF); used in `attention_tiled_2d_fastkv_regp` and the ck83 Fix-A residency
experiments on gfx942.

**`use_v_double_buffer`** — Pre-fetches the next V tile while the current PV
MFMA is in flight.  Gfx950 spec only (gfx942 spec does not declare this field).
Enabled for the single-batch d128 short-prefill cohort by `_enable_v_double_buffer`.

**`use_sched_barrier`** — CK-Tile-derived `sched_barrier` steering: fences the
QK MFMA cluster from the post-QK async-prefetch VMEM stream so the LLVM
scheduler keeps QK MFMAs packed.  Gfx950 only.  Enabled for the single-batch
d128 short-prefill cohort where one resident wave cannot otherwise hide the
prefetch-in-MFMA-window cost (`num_warps==1 AND use_v_double_buffer`).

**`use_k_single_buffer`** — Reduces K LDS from two slots to one so a larger
`T=64` tile fits the 32 KB / 2-WG/CU budget at HD=128.  The next-K prefetch
is issued *after* the PV-wait barrier to avoid the WAR race that single-buffer
naively introduces.  Gfx950 only; see the gfx950 attention
[README](../gfx950/attention/README.md) "Single-batch d128" section for measured
results.

**`use_exp2_fast`** — Takes P (every score layout) and alpha of the online
softmax through `exp2_fast`, a single `v_exp_f32`, instead of the guarded
`exp2`.  Gfx942 and gfx950 2D specs, default OFF on the spec, kernel name gains an
`e2f` token.  On gfx942 it covers the narrow, wide and transposed score layouts of
the main builder; the 4-wave GQA builder shares the kernel name but picks its
exponential itself, so the knob never reaches it and no 4-wave route resolves it.
Every exponent argument is `s - m_new` or `m_old - m_new` with `m_new` the
running max, so it is `<= 0` or `-inf`; `exp2_fast` equals `exp2` bit for bit
down to -126 and returns zero below it.  The running sum is at least 1 once a
key is seen, so the flush cannot move it, and the fp16 and fp8 P operands are
unchanged.  What the flush drops is a term `p * V` with `p < 2^-126`: for fp16 V
it is below 2^-110, and for bf16 V the output moves by at most
`(keys seen) * 2^-126 * max|V|`, below 2^-42 for `|V| <= 2^64` and 2^20 keys.
That bound is a precondition of the bf16 bodies, not a property of every bf16
input: with `|V|` near 2^127 and a key more than 126 log2 units below the row
max, the guarded `exp2` keeps an O(1) term that the knob drops, at the P sites
and at the alpha site alike.  The large-V cases of
`test_gfx950_2d_exp2fast_numeric.py` and `test_gfx942_2d_exp2fast_numeric.py` pin
the bound on silicon.  The softcap
helper's own exponential pair stays guarded.  The spec-selection layer
(`_enable_2d_exp2_fast` in `kernels/common/attention_unified.py`, mirrored by the
native `rocke_unified_attn_enable_2d_exp2_fast`) owns the list of kernel bodies
the knob is on for: the ones a paired A/B on gfx950 silicon measured and put
ahead, chosen by resolved spec body and never by sequence length.  It stays off
for every other body, for 64-bit KV addressing, and for every spec with softcap,
ALiBi, QQ bias, additive bias, FP8 K/V storage, an LSE output or a non-default
mask.  A grid test holds every knob-on resolution to the list of measured
bodies.  The decision is part of `_tiled_cache_key`.  Explicit
tuning variants name the knob themselves (`tuning_spec_with_knobs`), and while it
is False it stays out of the tuning cache key and the config defaults
fingerprint, so stored ids do not move.  Both engines carry the field on gfx950; the
fastKV register-P wrapper refuses it in both.  The measured gfx950 scope and ratios
are in
[gfx950_exp2_fast_tiled_2d_ab_results.md](../gfx950/attention/gfx950_exp2_fast_tiled_2d_ab_results.md).

On gfx942 both engines carry the field too.  The selection layer
(`_enable_gfx942_2d_exp2_fast`, mirrored by `enable_gfx942_2d_exp2_fast` in the
native selectors) turns it on for the resolved bodies of the table
`_GFX942_2D_EXP2_FAST_BODIES` (native: `k_gfx942_2d_exp2_fast_bodies`), each at the
group sizes it was measured at, or at every group size where the table says so.  A
body is keyed by what the spec builders resolve (`_gfx942_2d_body`: dtype, head
size, block size, waves (`num_warps`), tile, rows per wave, register-resident P,
sinks, window and how the wide transposed body stages K), never by sequence length
or batch size.  The
table lists the narrow and wide bodies of head sizes 64, 128 and 256 whose paired A/B
on a gfx942 part put the whole body ahead, with no shape behind and no scratch or
VGPR spill growth, judged at the compilers the sweep ran with.  The sweep was decided
on LLVM 22 and every body was re-timed on the compiler pinned in CI (LLVM 24); the one
body that fell behind there was dropped.  LLVM 20 (a ROCm 7.1 JIT) was never timed: the
knob-on fp16 head size 128 block size 64 K/V ring body, on at every group size, uses
64 bytes of scratch there against 44 with the knob off (the LLVM 20 allowance in
`pending_lanes.py`), so the spill rule does not hold at that compiler for that body.
Five adopted bodies do spill more SGPRs to VGPR lanes with the knob on at LLVM 24;
that costs no scratch, and the lane register is counted in the VGPR total, which the
silicon A/B covers, so the sweep rule does not count it separately.
Bodies that were measured and did not qualify (the block size 64 bf16 head size 128
wide body and register-P body with one wave, the block size 16 bf16 head size 128
register-P body with one wave, the head size 64 fp16 sinks plus window
body) and every unmeasured body stay guarded, as does any spec with softcap, ALiBi,
QQ bias, FP8 K/V storage, an LSE output, a non-default mask, 64-bit KV addressing,
an explicit hipcc backend or a waves-per-EU pin other than the measured one, and
every cohort the 4-wave GQA builder takes (it shares the main spec's kernel name and
chooses its exponential itself; both engines' builders refuse a spec with the knob
on).  `exp2_fast_2d_ab.py` in
[benchmarks/gfx942/attention/prefill](../../benchmarks/gfx942/attention/prefill/exp2_fast_2d_ab.py)
runs the sweep and prints the table entries (the Python table and the rows of the
native one); its docstring has the decision rule and the steps. The measured gfx942
scope and ratios are in
[gfx942_exp2_fast_tiled_2d_ab_results.md](../gfx942/attention/prefill/gfx942_exp2_fast_tiled_2d_ab_results.md).

**`use_boundary_tile_mask`** — Tests each KV tile once, from workgroup-uniform
bounds against the causal, band, prefix and sliding-window limits (the window is
the runtime kernarg), and applies the per-element score mask only on boundary
tiles; interior tiles use the scaled scores as they are, since
`select(true, s, -inf) == s`.  Gfx942 and gfx950 2D specs, default OFF on the spec,
kernel name gains a `btm` token.  It is a branch around the mask only, inside the
KV loop (an `scf.if_else` on a loop-index compare), so unlike the mask phase split
it does not duplicate the loop body; it does split the scheduling region of the
softmax.  It covers the transposed 32x32 and the 16x16 score layouts and refuses
the non-transposed 32x32 layout, ALiBi, QQ bias, grouped-KV2 softmax, the mask
phase split of its arch (`use_mask_phase_split`, `use_causal_mask_phase_split`),
gfx950 additive bias and the fastKV register-P wrapper; the gfx942 4-wave GQA
builders refuse it too (they name their kernels from this spec and keep their own
masked / interior / masked peel).  The spec-selection layer
(`_enable_2d_boundary_tile_mask`) owns the per-cohort decision and its result is
part of `_tiled_cache_key`; it turns the knob on only for the gfx942 bodies a paired
A/B on silicon put ahead as a whole cohort (the wide transposed K-ring bodies of
head size 64 and, in fp16, head size 128 for causal prefill, and the fp16 head size
256 sliding-window body at the measured window widths), by resolved spec body, group
size and window width, never for gfx950 and never for a pure-decode batch
(`max_seqlen_q == 1`; the A/B timed prefill shapes only).  While it is False the field stays out of
the tuning cache key and the config defaults fingerprint.  Both native engines carry
the field and emit the same IR as the Python builders.  The measured scope and the
bodies that did not qualify are in
[gfx942_boundary_tile_mask_tiled_2d_ab_results.md](../gfx942/attention/prefill/gfx942_boundary_tile_mask_tiled_2d_ab_results.md).

**`use_qq_bias`** — Feature flag, not a perf lever.  Adds a float32
query-to-query bias to the scores (section 1 of the gfx950 attention
[ALGORITHM](../gfx950/attention/ALGORITHM.md) gives the formula).  Enabled by
`UnifiedAttentionProblem.use_qq_bias`; the tensor and its first-axis stride, in
elements, are passed to `run_unified_attention_torch(qq_bias=...,
qq_bias_stride_0=...)`.  The kernels take that stride as their
`qq_bias_stride0` argument, the name packed kernel descriptors and the
provider's argument lists use: the keyword `qq_bias_stride_0` feeds the
argument `qq_bias_stride0`.

**`use_additive_bias`** — Feature flag, not a perf lever.  Adds a float32
additive bias to the scaled QK scores before the online softmax, on both the
2D tiled and 3D split-KV kernels:
`S[q, k] += bias[seq*batch_stride + q_head*head_stride + q_local*sq_stride + k]`,
where `q_head` is the *query* head (GQA-correct), `q_local` is the query
position within its sequence, and `k` is the absolute key position (Sk stride
is 1).  Like ALiBi/QQ bias it is added after the softcap, so the score is
`softcap(scale * Q K^T) + bias`.  A stride of 0 broadcasts that dimension, so `[B,H,Sq,Sk]`,
`[1,H,Sq,Sk]`, `[B,1,Sq,Sk]` and `[1,1,Sq,Sk]` layouts are all supported, and
`sq_stride` may exceed `max_seqlen_k` for a padded row.  The bias load is
predicated on the same row/causal mask as the score: masked lanes (padding rows,
tail columns) load element 0 instead of an out-of-range index, and the value is
discarded.  Gfx950 spec only (field-presence guard);
`supports_native_unified_attention_tiled` / `_3d_tiled` reject it on other
arches.  gfx11 / gfx12 do not need it: the RDNA WMMA prefill and decode kernels
take the same bias (spec field `bias`, fp32 or Q dtype; see the
[RDNA additive bias](../../../platform/dsl_docs/instances/attention.md#rdna-additive-bias)
section).  Default OFF: the bias pointer and its three strides are appended to the
end of the kernel ABI only when ON (kernel name gains an `addb` token), so the
non-bias IR is unchanged.  On 2D the bias is emitted only on the 16x16 path and
the plain transposed 32x32 path: `__post_init__` rejects it together with
`use_transposed_mask_limit`, `use_transposed_invariant_hoist`,
`use_transposed_mask_once`, the non-transposed 32x32 path,
`use_grouped_kv2_softmax` and `use_register_pv`, and the selector keeps those
knobs off when `problem.use_additive_bias` is set.
Enabled by `UnifiedAttentionProblem.use_additive_bias`; the tensor and strides
are passed to `run_unified_attention_torch(additive_bias=...,
additive_bias_batch_stride=..., additive_bias_head_stride=...,
additive_bias_sq_stride=...)`.  The entry point validates these before launch:
the tensor must be present iff the flag is on, float32 and contiguous along Sk;
`additive_bias_sq_stride` has no default when bias is on and must be `0`
(broadcast over Sq, e.g. a `[B,1,1,Sk]` key-padding bias) or `>= max_seqlen_k`.
The kernels address the bias with i32 element indices and i32 strides, so each
stride must be in `[0, 2**31)` and the largest index a launch can read
(`(num_seqs-1)*batch_stride + (H_q-1)*head_stride + (max_seqlen_q-1)*sq_stride
+ max_seqlen_k-1`) must be below `2**31` (8 GiB of f32); larger layouts raise
`NotImplementedError` instead of wrapping into an out-of-bounds read.
Broadcasting a dimension (stride 0) shrinks the index; i64 bias addressing is a
follow-up.  That same index must also lie inside the tensor's storage (past its
storage offset), so strides that do not match the tensor raise `ValueError`.
The C++ engine mirrors it byte-for-byte (selectors, spec validation and
emission).  From the dispatcher, a gfx950 `AttentionRequest(use_attn_bias=True)`
(`attn_bias_dtype="f32"` only) sets `problem.use_additive_bias`; the explicit
tuning bindings take the bias as `tensors["attn_bias"]`
(`[B|1, H|1, Sq|1, Sk]`, unit key stride) and derive the three strides from it
(0 on a size-1 dimension).  Numeric coverage:
[test_attention_additive_bias_gfx950_numeric.py](../../tests/test_attention_additive_bias_gfx950_numeric.py).
