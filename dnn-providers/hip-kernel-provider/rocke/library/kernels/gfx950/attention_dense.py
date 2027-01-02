"""Dense flash-attention prefill kernel for gfx950.

Productized from the ``flash_dense_dualwave_swp`` experiment
(``kernels/gfx950/experiments/flash_dense_dualwave_swp/``). This is the shippable
step-1 pipeline with every WINNING lever baked in as always-on (no env gates):

  * **CK-1 transposed PV** — P feeds the PV MFMA in its native QK-output layout via a
    half-local V load (``pv32_v_load_paired``); the cross-half P-relayout shuffle is
    gone (~96 ``ds_bpermute`` removed). +35% over the pre-CK-1 winner.
  * **LDS bank-conflict padding on K** (``[NBUF, BN, D+8]``) — kills the 8-way conflict
    on the QK K-reads. The dominant base win (+80% over the naive baseline).
  * **native exp2_fast** (``v_exp_f32``, no overflow guard — the softmax argument is
    bounded: at most the lazy-rescale threshold plus a small fma rounding residue) — one
    instruction per exp.
  * **full-population ``sched_group_barrier`` template** naming DS_READ/MFMA/VALU/TRANS
    per PV step.
  * **diagonal-only causal masking** — a mask-free body loop over below-diagonal KV
    tiles (~94% at Sq=8192) plus a masked diagonal tail.
  * **depth-1 cluster split** fusing exp2 into the PV MFMA loop for MFMA/VALU co-exec.
  * **partial-vmcnt software prefetch** — the per-tile K/V DMA drain is a partial
    `vmcnt` (keeps the freshest V prefetch in flight across the barrier) instead of a
    full `vmcnt(0)` serialize; raises MfmaUtil, bit-identical.
  * **PV-only `s_setprio`** — the PV MFMA cluster is bracketed at raised priority so
    it wins issue slots; paired with the prefetch this is a measured ~+3.5%.
  * **vectorized O store**.
  * **gfx950 wide LDS DMA** (qualified D128/BN64 persistent path) — two
    ``buffer_load_dwordx4 ... lds`` operations per operand/wave feed 520/544-half
    slab-padded K/V layouts. IGLP-1 owns the wide-path loop schedule and
    K-major PV traversal keeps it at zero spill.

Measured on gfx950 (bf16, D=128, causal, 128/8 GQA, Sq=8192, 0 spill, err ~1.46e-3
vs SDPA). Absolute TFLOPS swing widely with auto-clock, so only SAME-SESSION
ratios are load-bearing; one representative session, each number pinned to its
config (grid / decode / V-pad / lazy):

    default grid            (one-CTA/q-block, V-pad 32, lazy on) : ~543 TFLOPS
    persistent baseline     (qb-major,        V-pad 0,  lazy off): ~877 TFLOPS
    persistent + V-pad      (qb-major,        V-pad 32, lazy off): ~912 TFLOPS
    persistent (SHIPPED)    (hkv-major,       V-pad 32, lazy on) : ~948 TFLOPS

Clock-invariant deltas (the load-bearing part): hkv/qb ~1.04x, V-pad 0->32 ~+5%,
lazy ~+2%. ``head_size``, the mask kind and the dtype are baked at build time; on
the runtime-shape path batch, both sequence lengths and both head counts are kernel
arguments (``runtime_param_fields``), and every dense kernel takes the twelve Q/K/V/O
strides as trailing arguments. Query/KV tile geometry, LDS V-row padding, occupancy
hint, and persistent knobs live on ``Gfx950AttentionDenseSpec``. Lazy online-softmax rescale
(skip the O/l rescale when every lane's tile-max is within 8 log2 of the running max)
is ALWAYS-ON by default
(``lazy_rescale=True``): parity-identical (1.46e-3) and ~+2%.

Head-size / seqlen coverage:
  * ``head_size`` is 64 or 128 (bf16/fp16, MHA + GQA incl. non-power-of-2 NQK).
    D=128 uses the per-row padded LDS fast path (1 K/V row per async-DMA instr).
    D=64 packs 2 rows per instr (64 lanes x 2 bf16 = 128 elems = 2 D=64 rows),
    which rules out a per-row pad because a padded row is not contiguous with
    the next -- so K instead pads between DMA row-GROUPS (``lds_k_group_pad``):
    the group stays contiguous for the DMA while the group pitch restores the
    QK read's bank spread. V still uses the unpadded packed pitch, so a
    conflict-free transposed-V layout remains an open D=64 lever. D=128 codegen
    is byte-identical across this change (same IR hash -> same TFLOPS).
  * ``seqlen_q``/``seqlen_kv`` must be a multiple of 256 / ``block_n`` on the
    default (aligned) kernel. Non-multiple lengths are handled by a SEPARATE
    ``ragged=True`` kernel path (its own kernel_name) that pads the boundary
    tiles ON-CHIP: OOB query rows load as 0 via a bounds-checked buffer load
    (register pad), OOB keys load as 0 into LDS (LDS pad), the grid/work-item
    count is ceil'd to cover the partial last query block, and the partial O rows
    are dropped by a guarded store. Causal at ``seqlen_q <= seqlen_kv`` needs no key
    mask (padded ktok >= seqlen_kv > every real query, so causal drops them); every
    other mask (non-causal, ``seqlen_q > seqlen_kv``, a right bound that reaches past
    ``seqlen_kv``) adds a ktok<seqlen_kv key mask. Any ``seqlen_q`` / ``seqlen_kv`` pair
    is valid, so full attention between different lengths (cross-attention) works. The
    aligned path is emitted byte-identically when ``ragged=False`` (no TFLOPS impact).

The mask is the cuDNN band ``(left = sliding_window, right = right_bound)`` on the
  top-left diagonal: key ``k`` is visible to query ``q`` iff ``q - k < left`` (when set)
  and ``k <= q + right`` (``causal=False``: unbounded; ``causal=True``: ``right_bound``,
  0 by default). A row whose band holds no key (``seqlen_q > seqlen_kv + window``)
  outputs zeros. Bottom-right alignment (``causal_bottom_right``) is plain causal only;
  with ``varlen`` its shift ``kv_len - q_len`` is read per sequence at run time
  (contiguous varlen from ``cu_seqlens_q/kv``, paged varlen from ``kv_lens``)
  instead of being baked from the spec maxima.

Additive bias (``use_additive_bias``, grid body only): an fp32 ``[B|1, Hq|1, Sq|1,
Skv]`` tensor added to the scaled scores before the mask. With it on, each score is
moved into the log2 domain (``s * qk_scale + bias / ln2``) right after the QK MFMA,
and the row max and exp2 use it as is; the bias-off body keeps the raw-score form
and its IR is unchanged. The spec refuses the bias with fp8 KV storage: the pair
has no numeric test.

Experimental/negative levers from the sweep (step-2 8-cluster, K-staging, per-nsub
staging, score truncation, PV V-prefetch) are intentionally NOT carried over; their
measured results are in the experiment's plan, which is not in the tree.
"""

import hashlib
from contextlib import nullcontext as _nullcontext
from dataclasses import dataclass, field, fields as _dataclass_fields
from types import MappingProxyType
from typing import Optional, Tuple

from rocke.core.ir import IRBuilder, KernelDef, PtrType, Value, F32, I32, I64, FP8E4M3
from rocke.helpers.attention import (
    mfma_32x32x16_for_dtype,
    pv32_v_load_paired,
)
from rocke.helpers.attention_arch_caps import attn_arch_caps
from rocke.helpers.attention_band import is_band_bound_below_i32_far
from rocke.helpers.schedule import MFMA, VALU, TRANS, DS_READ
from rocke.helpers.spec import align_up as _align_up
from kernels.common._attention_fp8_kv_load import issue_fp8_kv_dequant_tile_load
from kernels.common.attention_dense_spec import (
    AttentionDenseSpec as _AttentionDenseSpecBase,
    Fp8KvStorageSpecMixin,
    DENSE_TILE_GEOMETRIES,
    INT32_LIMIT,
    attention_dense_cache_key,
    check_dense_scale,
    check_dense_spec_preflight,
    refuse_kv_dtype_the_body_cannot_read,
    require_fp8_kv_dtype,
    require_fp8_kv_scale,
    validate_dense_launch,
)
from kernels.common._attention_fp8_kv_load import fp8_kv_chunks_per_thread
from kernels.common.attention_dense_decode import (
    NONPERSIST_DECODES,
    PERSIST_DECODES,
    DecodeShape,
    PersistBtHkvMinor,
    PersistGqaPair,
    PersistGqaPair2Phase,
    PersistHkvMajor,
    PersistHqMinorSwz,
    PersistQbMajor,
    fastdiv_kernargs,
    make_fastdiv,
)
from kernels.gfx950.attention_tiled_2d import (
    _mfma_32x32_c_col,
    _mfma_32x32_c_row,
    _mfma_32x32_c_row_elem_offset,
)
from kernels.common._attention_kv_seq_tail import buffer_offset_in_sequence
from kernels.common._attention_dense_paged import (
    declare_paged_params,
    paged_ceil_tiles,
    paged_kv_rsrcs,
    paged_kv_tail_tile,
    paged_page_bytes,
    paged_page_bytes_ir,
    paged_launch_args,
    paged_seq_setup,
    paged_wave_view,
)
from kernels.common.attention_dense_kv_split import (
    SEGMENT_PARAMS,
    allocate_segment_workspace,
    check_kv_segments,
    declare_segment_params,
    emit_segment_store,
    launch_segment_combine,
    segment_tile_range,
)
from kernels.common._attention_additive_bias import (
    BIAS_FLOOR,
    BIAS_LIVE_ROW_MIN,
    add_additive_bias_at,
    add_additive_bias_x4_at,
    additive_bias_elem_ptr,
    additive_bias_launch_values,
    additive_bias_row,
    append_additive_bias_signature,
    check_bias_constants,
    declare_additive_bias_params,
    make_bias_floor,
)
from kernels.common._lse_store import (
    dense_row_has_key,
    lse_store,
    zero_keyless_row,
)
from kernels.common._attention_dense_strides import (
    DENSE_ELEM_BYTES,
    admit_dense_launch_strides,
    append_dense_stride_signature,
    declare_dense_stride_params,
    dense_slab_bytes,
    emit_dense_slab_ptr,
    packed_launch_strides,
    unread_launch_strides,
)

LOG2E = 1.4426950408889634

# gfx950 LDS layout policy is separate from shared query/KV tile geometry.
GFX950_DENSE_LAYOUTS = MappingProxyType(
    {"default": MappingProxyType({"lds_v_row_pad": 32})}
)
# LDS-DMA widths of the K / V feeds, from the attention capability table: the
# default path issues the narrowest gfx950 width (1 dword), the wide_lds_dma
# path the widest (4 dwords, dwordx4).
_DMA_DWORDS = min(attn_arch_caps("gfx950").lds_dma_dwords)
_WIDE_DMA_DWORDS = attn_arch_caps("gfx950").max_lds_dma_dwords
# The per-lane addresses below are written for these two widths (2-element lanes
# on the default path, 8-element lanes on the wide path; see _DmaLanePosition).
if (_DMA_DWORDS, _WIDE_DMA_DWORDS) != (1, 4):
    raise RuntimeError(
        "gfx950 dense attention lane addressing assumes LDS-DMA widths (1, 4); "
        f"the capability table gives ({_DMA_DWORDS}, {_WIDE_DMA_DWORDS})"
    )

_DEFAULT_GFX950_LAYOUT = GFX950_DENSE_LAYOUTS["default"]

# Shipped defaults of the performance knobs on Gfx950AttentionDenseSpec.
#   lds_num_buffers=2: K/V double buffer. The prologue primes exactly two tiles,
#     and NBUF=3 is a measured dead end (256 VGPR + 58 spills).
#   lds_k_row_pad=8: D128 K-row padding, the +80% bank-conflict fix. Separate
#     from the inherited D<128 lds_k_group_pad so neither re-sweep moves the other.
_DEFAULT_LDS_NUM_BUFFERS = 2
_DEFAULT_LDS_K_ROW_PAD = 8

# KV-cache storage formats live in KV_STORAGE_DTYPES / Fp8KvStorageSpecMixin
# (kernels/common/attention_dense_spec.py), shared with gfx942.
# lds_v_row_pad: bf16 elements of V-row padding for the transposed PV read
#   (ds_read_b64_tr_b16). The transpose read has a stricter bank pattern than
#   K's ds_read_b128, so it needs a LARGER pad than the K pad (8): a measured
#   sweep @ GQA-8 S=8192 gives conflicts {VPAD0: 30, VPAD8: 29, VPAD16: 11,
#   VPAD32: 0} and TFLOPS {906, 901, 944, 953} -- i.e. +8 is useless here and
#   only +32 fully clears the V-read conflicts (matches flyDSL's SMEM_V_PAD).
# Lazy-rescale re-anchor threshold in the log2 domain: skip the O/l rescale when
# every lane's (tile_max - running_max) <= this. exp2(8)=256 bounds P (times the
# ordinary kernel's small fma rounding residue; see the scale-range note below), so
# the spec rejects anything larger.
_DEFAULT_LAZY_RESCALE_THRESHOLD = 8.0
# sched_barrier mask: 11 instruction-class bits (__builtin_amdgcn_sched_barrier).
_SCHED_BARRIER_MASK_MAX = 0x7FF
_PV_LOOP_ORDERS = frozenset({"d_major", "k_major"})
_IGLP_OFF = -1
# Why this kernel is exact in the shared scale range [DENSE_MIN_SCALE,
# DENSE_MAX_SCALE] (kernels.common.attention_dense_spec). The ordinary kernel
# takes the row max on unscaled scores (valid only for scale > 0) and computes
# exp2(fma(s, qk_scale, -m)) with m = fl(max * qk_scale).
# For the row-max element that argument is the product's rounding residue, at
# most half an ulp of max * qk_scale, so a large scale or score lets it grow
# until P overflows (first in the fp16 cast before the PV MFMA). At scale 2**4
# and |raw score| <= 1e6 the residue is at most 1, so P stays within about
# 2**9 even on top of the lazy-rescale threshold. The bounds also keep the
# -2**99 mask sentinel exact, finite and far below real scores after the scale.
#
# KNOWN LIMITATION (ordinary grid only): nothing bounds the raw score, so the
# residue above is bounded only by the size of the log2-domain row max m, not by
# the scale. Once |m| >= 2**28 (pre-softmax logit |q.k * scale| >~ 1.9e8) the
# residue can exceed 8 and fp16 P overflows; once |m| >= 2**31 (logit >~ 1.5e9)
# it can exceed 120 and exp2 itself overflows, for any dtype. The output is then
# inf/NaN. Real logits are many orders of magnitude smaller, so this is accepted.
# The persistent grid (which scales each fp32 score before the max), and this
# kernel's earlier form (Q pre-scaled before the MFMA), use the same rounded score
# for the max and every exponent, so the row max's exp2 argument is exactly 0 and
# the output stays finite at any magnitude. If this limit is ever hit, apply the
# persistent grid's form here: multiply each fp32 score by qk_scale after the QK
# MFMA and use exp2(s - m). That costs the ordinary path a little speed.

# A row with no visible key (a window past the end of the keys) is masked in every tile,
# so its running max stays at the mask sentinel: -2**99 * qk_scale on the grid body, i.e.
# <= -2**35 for scale >= DENSE_MIN_SCALE, and -1e30 on the persistent body (scores are
# scaled before the mask). Real maxima are far above both thresholds.
_EMPTY_ROW_MAX_GRID = -(2.0**33)
_EMPTY_ROW_MAX_PERSIST = -1e29
# The grid body's mask sentinel, written into masked scores (see neg_inf in
# build_attention_dense for why it is a power of two).
_MASK_SENTINEL = -(2.0**99)
# The bias floor and the live-row threshold are shared with the gfx942 dense kernel
# (see _attention_additive_bias); here they sit between -2**99 and about -2.3e29 in log2
# units. The order is checked against the sentinel this kernel really uses.
# _EMPTY_ROW_MAX_GRID (-2**33) cannot serve as the threshold: a real bias of, say, -1e10
# makes a legitimate row max far smaller than that.
_BIAS_FLOOR = BIAS_FLOOR
_BIAS_LIVE_ROW_MIN = BIAS_LIVE_ROW_MIN
check_bias_constants(_MASK_SENTINEL, LOG2E)


@dataclass(frozen=True)
class Gfx950AttentionDenseSpec(Fp8KvStorageSpecMixin, _AttentionDenseSpecBase):
    """gfx950 dense-attention spec and architecture-specific codegen policy."""

    lds_v_row_pad: int = _DEFAULT_GFX950_LAYOUT["lds_v_row_pad"]
    wide_lds_dma: bool = False
    emit_lse: bool = field(default=False, kw_only=True)
    # Keys the query may see AHEAD of its diagonal: key ``k`` is visible to the query
    # at diagonal position ``d`` iff ``k <= d + right_bound``. Only meaningful with
    # ``causal=True`` (0 = plain causal, the default; R > 0 = lookahead). ``causal=False``
    # is the unbounded right side. ``sliding_window`` still bounds ``d - k``, so
    # ``(sliding_window, right_bound)`` is the cuDNN ``(left, right)`` band on the
    # top-left diagonal. Not combinable with ``causal_bottom_right``.
    right_bound: int = field(default=0, kw_only=True)
    # KV-segment split on the default grid: each work item's KV tiles are split
    # into this many contiguous chunks, one CTA each, merged by a combine kernel
    # (see kernels.common.attention_dense_kv_split). 1 (default) emits nothing new.
    kv_segments: int = field(default=1, kw_only=True)
    # fp32 additive bias ``[B|1, Hq|1, Sq|1, Skv]`` added to the scaled scores
    # (``QK * scale + bias``), indexed by query head. Appends four kernel params
    # after all others (see ``_attention_additive_bias``). Grid body only.
    use_additive_bias: bool = field(default=False, kw_only=True)
    # KV-cache storage format. None keeps KV at the compute dtype; "fp8e4m3"
    # reads 1-byte fp8 KV and dequants to dtype in the loader (Q stays dtype).
    # Declared HERE, not on Fp8KvStorageSpecMixin, which carries only the
    # behaviour: attention_dense_cache_key walks dataclasses.fields in order,
    # so moving this field would move every gfx950 spec_hash, fp8 or not.
    # gfx950 decodes the fp8 byte as OCP e4m3.
    kv_storage_dtype: str | None = field(default=None, kw_only=True)

    def _supports_noncausal_window(self) -> bool:
        return True

    def _supports_noncausal_cross_length_ragged(self) -> bool:
        return True

    def _band_name_parts(self) -> tuple[str, ...]:
        return (f"rb{self.right_bound}",) if self.right_bound > 0 else ()

    @property
    def _aligned_causal(self) -> bool:
        # The auto block orders were measured without a lookahead.
        return super()._aligned_causal and self.right_bound == 0

    # Performance-only codegen knobs. Every legal value computes the same
    # attention output; defaults reproduce the shipped kernel byte-for-byte.
    # ``None`` resolves through the shipped per-path policy (``resolved_*``).
    lds_num_buffers: int = field(default=_DEFAULT_LDS_NUM_BUFFERS, kw_only=True)
    # D128 K-row pad (one row per DMA instr); inert at D64, which uses
    # lds_k_group_pad between packed row-groups instead.
    lds_k_row_pad: int = field(default=_DEFAULT_LDS_K_ROW_PAD, kw_only=True)
    lazy_rescale_threshold: float = field(
        default=_DEFAULT_LAZY_RESCALE_THRESHOLD, kw_only=True
    )
    use_exp2_fast: bool = field(default=True, kw_only=True)
    # Softmax exp2 ops emitted per PV MFMA step. None: ceil(N_SUB*16 / PV steps)
    # on the grid body, 1 on the persistent body (keeps it within 256 VGPR).
    exp_per_pv_step: Optional[int] = field(default=None, kw_only=True)
    # Loop-top wait keeps the newest V DMA in flight (the count stays derived:
    # any other value reads stale LDS). False drains to vmcnt(0).
    partial_vmcnt_prefetch: bool = field(default=True, kw_only=True)
    # s_setprio level around the PV cluster; 0 emits no priority change.
    pv_priority: int = field(default=1, kw_only=True)
    # Depth-1 sched_barrier before PV. None: on unless wide_lds_dma (IGLP owns it).
    pv_sched_fence: Optional[bool] = field(default=None, kw_only=True)
    pv_sched_fence_mask: int = field(default=0, kw_only=True)
    # Per-PV-step sched_group_barrier template. None: on unless wide_lds_dma.
    # MFMA/VALU/TRANS populations follow what each step emits.
    pv_sched_group_template: Optional[bool] = field(default=None, kw_only=True)
    pv_sched_group_ds_read: int = field(default=2, kw_only=True)
    # llvm.amdgcn.iglp.opt at the top of the KV loop body. None: 1 with
    # wide_lds_dma, else off. -1 is off; exclusive with the fence and template.
    iglp_mode: Optional[int] = field(default=None, kw_only=True)
    # PV MFMA traversal: "d_major" (output tile outer) or "k_major" (key step
    # outer). Each output tile accumulates in the same order either way.
    # None: k_major with wide_lds_dma (zero spill), else d_major.
    pv_loop_order: Optional[str] = field(default=None, kw_only=True)
    # Causal only: unmasked body over below-diagonal KV tiles plus a masked
    # diagonal tail, versus masking every tile. Sliding window keeps its phases.
    causal_diag_split: bool = field(default=True, kw_only=True)
    # Output elements per global store; alignment follows the width. bf16 only
    # below 4: narrower fp16 stores change which f32->f16 conversion the backend
    # selects for some elements, moving them by one ulp, so fp16 is fixed at 4.
    o_store_width: int = field(default=4, kw_only=True)
    # Move the wave-uniform K/V DMA row offset into a per-wave rebased buffer
    # descriptor (base += soff, num_records = smax(n - soff, 0), soffset 0),
    # leaving one loop-invariant lane voffset VGPR across all DMA passes while
    # preserving gfx950 raw MUBUF bounds checking (CDNA4 ISA 9.1.5.1 excludes
    # soffset from the raw-buffer range test). Default-off. A body that reads the
    # launch-time strides rebases each (batch, KV head) slab's descriptor the same
    # way, bounded by the slab.
    scalar_dma_offset: bool = field(default=False, kw_only=True)
    # Keep the per-element MFMA row offset on the wave-uniform key side in
    # do_mask / do_kbound_mask, folding only the per-lane half offset once
    # into the query threshold. Default-off.
    scalar_mask_key: bool = field(default=False, kw_only=True)

    def resolved_exp_per_pv_step(self) -> int:
        if self.exp_per_pv_step is not None:
            return int(self.exp_per_pv_step)
        if self.persistent:
            return 1
        n_sub = self.block_n // 32
        pv_steps = (self.head_size // 32) * (self.block_n // 16)
        return -(-(n_sub * 16) // pv_steps)

    def resolved_pv_sched_fence(self) -> bool:
        if self.pv_sched_fence is None:
            return not self.wide_lds_dma
        return bool(self.pv_sched_fence)

    def resolved_pv_sched_group_template(self) -> bool:
        if self.pv_sched_group_template is None:
            return not self.wide_lds_dma
        return bool(self.pv_sched_group_template)

    def resolved_iglp_mode(self) -> int:
        if self.iglp_mode is None:
            return 1 if self.wide_lds_dma else _IGLP_OFF
        return int(self.iglp_mode)

    def resolved_pv_loop_order(self) -> str:
        if self.pv_loop_order is None:
            return "k_major" if self.wide_lds_dma else "d_major"
        return self.pv_loop_order

    @classmethod
    def supported_persist_decodes(cls) -> frozenset[str]:
        return frozenset(
            {
                "auto",
                PersistQbMajor.name,
                PersistHkvMajor.name,
                PersistBtHkvMinor.name,
                PersistHqMinorSwz.name,
                PersistGqaPair.name,
                PersistGqaPair2Phase.name,
            }
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_kv_storage_dtype()
        if self.emit_lse and self.paged and self.varlen:
            raise ValueError(
                "NOT_YET_IMPLEMENTED: emit_lse is not yet supported with paged varlen"
            )
        if self.lds_v_row_pad < 0 or self.lds_v_row_pad % 8 != 0:
            raise ValueError(
                "lds_v_row_pad must be a non-negative multiple of 8 bf16 "
                f"elements (16 bytes), got {self.lds_v_row_pad}"
            )
        self._validate_codegen_knobs()
        if self.right_bound < 0:
            raise ValueError(
                f"right_bound must be >= 0 (causal=False is the unbounded side), "
                f"got {self.right_bound}"
            )
        # 2**30 is a safe cap: head_size in {64, 128} and preflight keeps
        # B*Sq*Hq*D < 2**31, so the max padded query row is < 2**25 + block_m
        # and q + right_bound < 2**31; seqlen_kv < 2**25, so no legal shape
        # loses a key to the cap.
        ok, why = is_band_bound_below_i32_far(
            "right_bound",
            self.right_bound,
            unbounded_hint="causal=False for an unbounded right side",
        )
        if not ok:
            raise ValueError(why)
        if self.right_bound > 0:
            if not self.causal:
                raise ValueError("right_bound > 0 requires causal=True")
            if self.causal_bottom_right:
                raise ValueError(
                    "right_bound > 0 is not supported with causal_bottom_right"
                )
            if self.paged or self.varlen:
                raise ValueError("right_bound > 0 is not supported with paged / varlen")
        if self.use_additive_bias:
            # The persistent body declares no shape params and runs its own
            # softmax; only the grid body adds the bias.
            if self.persistent:
                raise ValueError(
                    "use_additive_bias is implemented on the grid body only "
                    "(persistent=False)"
                )
            if self.paged:
                raise ValueError(
                    "NOT_YET_IMPLEMENTED: use_additive_bias is not supported with paged K/V"
                )
            # The KV-segment split writes partial rows for a combine kernel, so it
            # would bypass the bias epilogue's keyless-row handling; refused like
            # the other features without a segment rule (see check_kv_segments).
            if self.kv_segments != 1:
                raise ValueError(
                    "NOT_YET_IMPLEMENTED: use_additive_bias is not supported with kv_segments > 1"
                )
            # The fp8 loader dequantizes K/V and the epilogue adds the bias. Each
            # is computed against a reference alone; no test computes the pair, so
            # it is refused until one does.
            if self.kv_storage_dtype is not None:
                raise ValueError(
                    "NOT_YET_IMPLEMENTED: use_additive_bias is not supported with "
                    "fp8 KV (no numeric test covers the pair)"
                )
        if self.kv_storage_dtype == "fp8e4m3":
            # First-cut fp8 KV lands on the default-grid, aligned contiguous builder.
            # The sync-dequant loader uses a plain in-bounds global load, so ragged /
            # varlen / paged (partial-tile or indirected KV) are follow-ups, as are
            # the persistent-grid and paged paths.
            if self.persistent:
                raise ValueError("fp8 KV is not yet supported with persistent=True")
            if self.paged:
                raise ValueError("fp8 KV is not yet supported with paged KV")
            if self.ragged:
                raise ValueError("fp8 KV is not yet supported with ragged=True")
            if self.varlen:
                raise ValueError("fp8 KV is not yet supported with varlen=True")
        if self.causal_bottom_right:
            # Only the non-persistent builder shifts the diagonal: by the baked
            # length difference, or under varlen by each sequence's own
            # kv_len - q_len at run time (paged: the shared spec).
            if self.persistent:
                raise ValueError(
                    "causal_bottom_right is not supported with persistent=True"
                )
            if self.sliding_window > 0:
                raise ValueError(
                    "causal_bottom_right is not supported with sliding_window>0"
                )
        if self.wide_lds_dma:
            if not self.persistent:
                raise ValueError("wide_lds_dma requires persistent=True")
            if self.head_size != 128 or self.block_n != 64:
                raise ValueError("wide_lds_dma requires head_size=128 and block_n=64")
            if self.ragged or self.varlen:
                raise ValueError(
                    "wide_lds_dma is validated only for aligned single-sequence K/V"
                )
            # A wave's wide copy spans rows of the whole KV tile, so the tile must
            # sit in one page: one wave-uniform block-table lookup per tile.
            if self.paged and self.block_size < self.block_n:
                raise ValueError(
                    f"wide_lds_dma with paged K/V requires block_size >= block_n "
                    f"({self.block_n}), got {self.block_size}"
                )
            if (
                self.lds_k_group_pad != 8
                or self.lds_k_row_pad != _DEFAULT_LDS_K_ROW_PAD
                or self.lds_v_row_pad != _DEFAULT_GFX950_LAYOUT["lds_v_row_pad"]
            ):
                raise ValueError(
                    "wide_lds_dma requires K/V slab padding of 8/32 elements"
                )
        if self.scalar_dma_offset:
            if self.paged:
                raise ValueError(
                    "scalar_dma_offset is not supported with paged=True: "
                    "paged K/V uses per-page indirect block offsets instead of "
                    "a contiguous wave-rebased buffer descriptor"
                )
            if self.wide_lds_dma:
                raise ValueError(
                    "scalar_dma_offset is not supported with wide_lds_dma=True: "
                    "wide LDS DMA uses its own 16-byte contiguous loader"
                )
            if self.kv_storage_dtype == "fp8e4m3":
                raise ValueError(
                    "scalar_dma_offset is not supported with kv_storage_dtype='fp8e4m3': "
                    "fp8 KV uses the sync-dequant loader instead of async DMA"
                )
        if self.scalar_mask_key and self.paged_varlen_kv_clamp:
            raise ValueError(
                "scalar_mask_key is not supported with top-left causal paged varlen: "
                "its mask has no kv_len - 1 clamp on the causal bound"
            )

    def _validate_codegen_knobs(self) -> None:
        if self.lds_k_row_pad < 0 or self.lds_k_row_pad % 8 != 0:
            raise ValueError(
                "lds_k_row_pad must be a non-negative multiple of 8 elements "
                f"(16 bytes, keeps ds_read_b128 aligned), got {self.lds_k_row_pad}"
            )
        if self.lds_num_buffers != _DEFAULT_LDS_NUM_BUFFERS:
            raise ValueError(
                "lds_num_buffers: only 2 is implemented (the prologue primes two "
                f"tiles; 3 spills), got {self.lds_num_buffers}"
            )
        if (
            not 0.0
            < float(self.lazy_rescale_threshold)
            <= (_DEFAULT_LAZY_RESCALE_THRESHOLD)
        ):
            raise ValueError(
                "lazy_rescale_threshold must be in (0, 8] log2 units (8 bounds P "
                f"at 256), got {self.lazy_rescale_threshold}"
            )
        if self.exp_per_pv_step is not None and int(self.exp_per_pv_step) < 1:
            raise ValueError(
                f"exp_per_pv_step must be >= 1 or None, got {self.exp_per_pv_step}"
            )
        if not 0 <= int(self.pv_priority) <= 3:
            raise ValueError(f"pv_priority must be in 0..3, got {self.pv_priority}")
        if not 0 <= int(self.pv_sched_fence_mask) <= _SCHED_BARRIER_MASK_MAX:
            raise ValueError(
                f"pv_sched_fence_mask must be in 0..{_SCHED_BARRIER_MASK_MAX:#x}, "
                f"got {self.pv_sched_fence_mask}"
            )
        if int(self.pv_sched_group_ds_read) < 1:
            raise ValueError(
                "pv_sched_group_ds_read must be >= 1, got "
                f"{self.pv_sched_group_ds_read}"
            )
        if self.iglp_mode not in (None, _IGLP_OFF, 0, 1):
            raise ValueError(
                f"iglp_mode must be None, -1 (off), 0 or 1, got {self.iglp_mode}"
            )
        if self.pv_loop_order is not None and self.pv_loop_order not in (
            _PV_LOOP_ORDERS
        ):
            raise ValueError(
                f"pv_loop_order must be one of {sorted(_PV_LOOP_ORDERS)} or None, "
                f"got {self.pv_loop_order!r}"
            )
        if self.o_store_width not in (1, 2, 4):
            raise ValueError(
                f"o_store_width must be 1, 2 or 4, got {self.o_store_width}"
            )
        if self.o_store_width != 4 and self.dtype == "fp16":
            raise ValueError(
                f"o_store_width={self.o_store_width} is bf16-only: narrower fp16 "
                "stores are not bit-identical to the width-4 output"
            )
        if self.resolved_iglp_mode() != _IGLP_OFF and (
            self.resolved_pv_sched_fence() or self.resolved_pv_sched_group_template()
        ):
            raise ValueError(
                "iglp_mode owns loop scheduling; disable pv_sched_fence and "
                "pv_sched_group_template when enabling it"
            )

    @property
    def runtime_shape(self) -> bool:
        """Whether the body reads the problem shape *only* from its kernel params,
        baking it nowhere -- so ONE compiled kernel serves every shape and the three
        fields drop out of the cache key. This is what collapses the AOT
        batch x seqlen instance explosion.

        Not the same as having the params: every non-persistent body takes them (see
        ``_has_shape_params``). The sub-modes excluded here take them too, and use
        them for the q/k/o base offsets, but still bake seqlen somewhere else -- the
        ragged k-tail mask and OOB store predicate, the contiguous varlen k-tile
        trip count -- so they must keep per-shape identity. A moving bottom-right
        diagonal also bakes the sequence-length difference; equal-length
        bottom-right stays in the unshifted runtime-shape cohort, and varlen shifts
        each sequence's diagonal at run time.

        Paged is on this path, single- and multi-sequence (paged + ragged bakes it,
        as ragged does): the K/V bound reads the ``num_kv_blocks`` kernarg, and
        paged varlen reads each sequence's lengths from ``cu_seqlens_q`` and
        ``kv_lens`` (the spec's seqlens are maxima that size only the grid).
        Sliding-window attention uses the runtime k-tile trip count while keeping the
        window size specialized.

        The persistent body is on this path too (as on gfx942): it derives the work
        count from the params and decodes work items through host-computed
        fast-division pairs. The exceptions are the persistent orders that list no
        fast-division divisors (``gqa_pair``, ``gqa_pair_2phase``): their CTA count is
        a formula of the shape, so they stay baked. The ``auto`` order never picks
        them."""
        if (
            self.persistent
            and not PERSIST_DECODES[self.resolved_persist_decode].fastdiv_divisors
        ):
            return False
        return not (
            self.ragged
            or (self.varlen and not self.paged)
            or (
                self.causal_bottom_right
                and not self.varlen
                and self.seqlen_q != self.seqlen_kv
            )
        )

    @property
    def runtime_param_fields(self) -> tuple[str, ...]:
        """The shape fields this body reads *only* from its kernel params, and so
        the fields ``attention_dense_cache_key`` may drop.

        Gated on ``runtime_shape``, not on ``_has_shape_params``: taking a field as
        a kernarg is necessary but not sufficient: a sub-mode that also bakes the
        field elsewhere would be a cache collision if it declared it here.

        Kept in sync with the body by hand. A future per-batch specialization would
        narrow this (bake ``batch``, keep the seqlens runtime) -- the cache key
        follows automatically, but the symbol name would have to derive from this
        tuple first. It does not today.

        The head counts ride along: one binary serves every (num_query_heads,
        num_kv_heads) pair by reading them as kernargs and deriving the token strides
        and GQA ratio at launch. The grid still takes num_query_heads host-side, which
        is fine -- that never bakes into the binary.
        """
        if not self.runtime_shape:
            return ()
        return self._runtime_shape_fields()

    def _layout_name_parts(self) -> tuple[str, ...]:
        if self.head_size != 128:
            return ()
        parts = []
        # The base names the D<128 group pad; the D128 row pads are tagged only
        # when they differ from the shipped values, so default symbols are stable.
        if self.lds_k_row_pad != _DEFAULT_LDS_K_ROW_PAD:
            parts.append(f"krpad{self.lds_k_row_pad}")
        if self.lds_v_row_pad != _DEFAULT_GFX950_LAYOUT["lds_v_row_pad"]:
            parts.append(f"vpad{self.lds_v_row_pad}")
        return tuple(parts)

    def _shape_name_parts(self) -> tuple[str, ...]:
        return () if self.runtime_shape else super()._shape_name_parts()

    def _head_name_parts(self) -> tuple[str, ...]:
        # One runtime-shape binary serves every head count, so the symbol must not
        # claim an hq/kv -- mirrors _shape_name_parts dropping sq/sk.
        return () if self.runtime_shape else super()._head_name_parts()

    def _algorithm_name_parts(self) -> tuple[str, ...]:
        parts = list(super()._algorithm_name_parts())
        if self.wide_lds_dma:
            parts.append("wdma")
        # Preserve shipped symbols at the default while keeping explicitly
        # swept WPE binaries distinct for AOT packaging and name-based tools.
        if self.waves_per_eu != 2:
            parts.append(f"wpe{self.waves_per_eu}")
        codegen = self._codegen_name_part()
        if codegen:
            parts.append(codegen)
        if self.emit_lse:
            parts.append("lse")
        if self.kv_segments != 1:
            parts.append(f"kvs{self.kv_segments}")
        if self.use_additive_bias:
            parts.append("addb")
        return tuple(parts)

    def _codegen_name_part(self) -> str:
        """One token for every codegen knob set away from its default, so a
        name-keyed AOT catalog cannot serve a default binary for a tuned spec."""
        changed = sorted(
            (name, getattr(self, name))
            for name, default in _CODEGEN_KNOB_DEFAULTS.items()
            if getattr(self, name) != default
        )
        if not changed:
            return ""
        return "cg" + hashlib.sha256(repr(changed).encode()).hexdigest()[:8]


_CODEGEN_KNOB_DEFAULTS = MappingProxyType(
    {
        f.name: f.default
        for f in _dataclass_fields(Gfx950AttentionDenseSpec)
        if f.name
        in (
            "lds_num_buffers",
            "lazy_rescale_threshold",
            "use_exp2_fast",
            "exp_per_pv_step",
            "partial_vmcnt_prefetch",
            "pv_priority",
            "pv_sched_fence",
            "pv_sched_fence_mask",
            "pv_sched_group_template",
            "pv_sched_group_ds_read",
            "iglp_mode",
            "pv_loop_order",
            "causal_diag_split",
            "o_store_width",
            "scalar_dma_offset",
            "scalar_mask_key",
        )
    }
)

# Compatibility name for existing gfx950 callers. Cross-architecture code must
# import the neutral base from kernels.common.attention_dense_spec instead.
AttentionDenseSpec = Gfx950AttentionDenseSpec


#: gfx950 LDS per workgroup (``ArchTarget("gfx950").lds_capacity_bytes``).
GFX950_LDS_CAPACITY_BYTES = 163840


def gfx950_dense_static_lds_bytes(
    *,
    head_size: int,
    block_n: int,
    k_row_pad: int = _DEFAULT_LDS_K_ROW_PAD,
    v_row_pad: int = _DEFAULT_GFX950_LAYOUT["lds_v_row_pad"],
    k_group_pad: int = 8,
    wide_lds_dma: bool = False,
) -> int:
    """Static LDS the non-persistent body allocates for one ``(head_size, block_n)``.

    The K/V slabs, ``_NBUF`` = 2 buffers, 2-byte elements. The pad arguments are
    the spec's ``lds_k_row_pad`` / ``lds_v_row_pad`` / ``lds_k_group_pad`` and
    default to the layout every shipped variant is built with (K pad 8, V pad 32,
    group pad 8).

    ``wide_lds_dma=True`` uses the wide 8-rows-x-64-cols per slab-line layout
    (the ``wide_lds_dma`` K/V slab allocations in ``build_attention_dense``)::

        wide D128: K [2, D/64, BN/8, 64*8 + k_row_pad] +
                   V [2, D/64, BN/8, 64*8 + v_row_pad]
        wide D64:  same formula with D=64

    Standard (non-wide) layout::

        D128: K [2, BN, 128 + k_row_pad] + V [2, BN, 128 + v_row_pad]
              = 1184 * BN bytes at the defaults
        D64:  K [2, BN / 2, 2 * 64 + k_group_pad] + V [2, BN, 64]
              =  528 * BN bytes at the defaults

    D128 pads per row (K and V); D64 packs two rows per DMA group, pads K between
    groups and leaves V unpadded. ``block_m`` does not enter it. Returns 0 for any
    other head size; callers have already required 64 or 128.
    """
    buffers, element_bytes = 2, 2
    if head_size not in (64, 128):
        return 0
    if wide_lds_dma:
        # Wide layout: K[NBUF, D/64, BN/8, 64*8 + k_row_pad] +
        #              V[NBUF, D/64, BN/8, 64*8 + v_row_pad]
        k_line_stride = 64 * 8 + k_row_pad
        v_line_stride = 64 * 8 + v_row_pad
        k_d_rpt = head_size // 64
        k_n_rpt = block_n // 8
        k_bytes = buffers * k_d_rpt * k_n_rpt * k_line_stride
        v_bytes = buffers * k_d_rpt * k_n_rpt * v_line_stride
        return (k_bytes + v_bytes) * element_bytes
    if head_size == 128:
        return (
            buffers
            * block_n
            * ((head_size + k_row_pad) + (head_size + v_row_pad))
            * element_bytes
        )
    # head_size == 64
    rows_per_group = 2
    k_bytes = (
        buffers
        * (block_n // rows_per_group)
        * (rows_per_group * head_size + k_group_pad)
    )
    v_bytes = buffers * block_n * head_size
    return (k_bytes + v_bytes) * element_bytes


def gfx950_dense_tile_legality(*, head_size: int) -> Tuple[Tuple[int, int], ...]:
    """Every ``(block_m, block_n)`` the gfx950 dense kernel is built with.

    This is the single LDS-budget gate for the gfx950 dense catalog.
    ``dispatch/attention/axes.py`` derives ``_GFX950_BLOCK_M`` and
    ``_GFX950_BLOCK_N`` from this function, so the tuning sweep axis and
    the predicate stay in sync automatically.

    The C++ ``Gfx950AttentionDenseGeometry.hpp`` has its own independent
    implementation (hardcoded pads vs. the spec's actual pads here), so the
    two are intentionally kept separate rather than derived.

    The LDS budget is the rule none of the structural checks imply: D128
    block_n=256 satisfies every divisibility rule but needs 303,104 bytes
    against gfx950's 163,840-byte limit.
    """
    if head_size not in (64, 128):
        return ()
    legal = []
    for block_m in (128, 256):
        # Mirrors AttentionDenseSpec.num_waves: one wave per 32 query rows.
        num_waves = block_m // 32
        for block_n in range(32, block_m + 1, 32):
            if block_m % block_n or block_n % num_waves:
                continue
            if (
                gfx950_dense_static_lds_bytes(head_size=head_size, block_n=block_n)
                > GFX950_LDS_CAPACITY_BYTES
            ):
                continue
            legal.append((block_m, block_n))
    return tuple(legal)


def supports_attention_dense(
    spec: AttentionDenseSpec, *, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return (ok, reason). The kernel is gfx950-only and dense."""
    if arch != "gfx950":
        return False, f"attention_dense is gfx950-only (got {arch})"
    if not isinstance(spec, Gfx950AttentionDenseSpec):
        return False, (
            "gfx950 attention_dense requires Gfx950AttentionDenseSpec, got "
            f"{type(spec).__name__}"
        )
    # Shared preflight: dataclass re-validation (which reconstructs THIS subclass, so
    # the gfx950-private knob validators run too), positive extents, block_n dividing
    # the query tile, and the 32-bit extent bounds. All four are base-spec properties
    # with the same verdict for every dense body, so they live in kernels.common
    # rather than being replicated here and in gfx942. The 32-bit check is what the
    # runtime-shape path leans on: the extent is a device-side mul of two kernargs
    # there, and batch/seqlen no longer split the launcher-cache key, so this is the
    # only place an oversized launch can be caught -- and it runs per launch, since
    # run_attention_dense calls supports() before the cache lookup.
    ok, why = check_dense_spec_preflight(spec)
    if not ok:
        return False, why
    if spec.scalar_dma_offset:
        kv_row_bytes = spec.num_kv_heads * spec.head_size * spec.kv_elem_bytes
        kv_bytes = spec.batch * spec.seqlen_kv * kv_row_bytes
        prefetch_bytes = 2 * spec.block_n * kv_row_bytes
        if kv_bytes + prefetch_bytes >= INT32_LIMIT:
            return False, (
                f"K/V extent + prefetch headroom ({kv_bytes} + "
                f"{prefetch_bytes} B) reaches the 32-bit "
                f"scalar_dma_offset soff_bytes limit ({INT32_LIMIT} B)"
            )
    supported_block_m = {
        int(geometry["block_m"]) for geometry in DENSE_TILE_GEOMETRIES.values()
    }
    if spec.block_m not in supported_block_m:
        return False, (
            f"gfx950 block_m must be one of {sorted(supported_block_m)}, "
            f"got {spec.block_m}"
        )
    if spec.block_n % spec.num_waves != 0:
        return False, (
            f"block_n={spec.block_n} must be divisible by num_waves="
            f"{spec.num_waves} so K/V DMA rows distribute evenly"
        )
    # Last, because it is the only tile rule the structural checks above do not
    # imply: D128 block_n 256 divides correctly and still over-allocates. Without
    # it the spec is accepted here and fails in codegen, so a catalog built from
    # this predicate would ship a tile that cannot be lowered.
    lds_bytes = gfx950_dense_static_lds_bytes(
        head_size=int(spec.head_size),
        block_n=int(spec.block_n),
        k_row_pad=int(spec.lds_k_row_pad),
        v_row_pad=int(spec.lds_v_row_pad),
        k_group_pad=int(spec.lds_k_group_pad),
        wide_lds_dma=bool(spec.wide_lds_dma),
    )
    if lds_bytes > GFX950_LDS_CAPACITY_BYTES:
        return False, (
            f"static LDS {lds_bytes} bytes for head_size={spec.head_size} "
            f"block_n={spec.block_n} exceeds gfx950's "
            f"{GFX950_LDS_CAPACITY_BYTES}"
        )
    ok, why = check_kv_segments(spec)
    if not ok:
        return False, why
    if spec.kv_storage_dtype is not None:
        # The fp8 loader streams KV in flat groups of FP8_KV_CHUNK_ELEMS per
        # thread with no tail guard, so the tile element count must divide
        # evenly. Ask the loader itself rather than restating its arithmetic:
        # a second copy of the rule here could drift from the loop that runs,
        # and its ValueError text already names every term.
        try:
            fp8_kv_chunks_per_thread(
                block_n=spec.block_n,
                head_size=spec.head_size,
                threads=spec.num_waves * 64,
            )
        except ValueError as exc:
            return False, f"fp8 dense: {exc} (num_waves={spec.num_waves})"
        # fp8 KV dequant feeds a bf16 or fp16 MFMA (the base spec already limits
        # dtype to those two). Sinks on dense are a separate ticket, and the fp8
        # loader has no sink path yet, so gate that combination out here rather
        # than silently admitting it.
        if spec.use_sinks:
            return False, "fp8 dense does not support attention sinks yet"
    return True, ""


def _pv_steps(order: str, d_tiles: int, kk_steps: int) -> Tuple[Tuple[int, int], ...]:
    """PV MFMA ``(dt, kk_step)`` sequence for ``pv_loop_order``."""
    if order == "k_major":
        return tuple((dt, kk) for kk in range(kk_steps) for dt in range(d_tiles))
    return tuple((dt, kk) for dt in range(d_tiles) for kk in range(kk_steps))


def _dense_lse_output(
    b, dst, index, m, l, row_exists, row_has_key, lane_half, *, sinks, head, dtype
):
    """Emit stats from one half-wave while both halves retain their O stores."""
    owner = b.land(row_exists, b.cmp_eq(lane_half, b.const_i32(0)))
    with b.scf_if(owner):
        with b.scf_if(row_has_key):
            lse_store(b, dst, index, m, l, row_has_mass=row_has_key)
        with b.scf_if(b.lnot(row_has_key)):
            if sinks is not None:
                sink = b.cast_to_f32(b.global_load(sinks, head, dtype, align=2))
                sink_m = b.fmul(sink, b.const_f32(LOG2E))
                mass = b.cmp_eq(b.const_i32(1), b.const_i32(1))
                lse_store(b, dst, index, sink_m, b.const_f32(1.0), row_has_mass=mass)
            else:
                lse_store(
                    b,
                    dst,
                    index,
                    b.const_f32(0.0),
                    b.const_f32(1.0),
                    row_has_mass=row_has_key,
                )


def _rebased_num_records(b, num_records, soff_bytes):
    """Bytes left past ``soff_bytes`` in a ``num_records``-byte buffer, or 0.

    The value feeds a buffer descriptor, so it must stay in SGPRs: the
    ``select(soff < n, n - soff, 0)`` form is folded to ``usub.sat``, which
    gfx950 has only as VALU (``v_sub_u32 clamp``). That puts the descriptor in
    VGPRs and wraps every DMA in a readfirstlane waterfall loop. A signed max
    lowers to ``s_max_i32`` and is exact here: ``num_records < 2**31`` (the
    preflight bound) and ``soff_bytes`` overruns it by at most a few tiles, so
    ``n - soff`` never wraps across the signed range.
    """
    return b.smax(b.sub(num_records, soff_bytes), b.const_i32(0))


def _rebased_dma_rsrc(b, base_ptr, num_records, soff_bytes):
    """The buffer resource of one ``scalar_dma_offset`` DMA: ``base_ptr`` moved by
    the wave-uniform ``soff_bytes`` and bounded by the bytes left past it
    (:func:`_rebased_num_records`). The move is a plain offset, not an in-bounds
    one: the over-prefetched tile lies past the end."""
    rebased_ptr = b.global_ptr_offset(base_ptr, b.zext(soff_bytes, I64))
    return b.buffer_rsrc(rebased_ptr, _rebased_num_records(b, num_records, soff_bytes))


def build_attention_dense(
    spec: AttentionDenseSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Emit the dense flash-attention prefill kernel described by ``spec``."""
    if arch != "gfx950":
        raise NotImplementedError(f"attention_dense is gfx950-only (got {arch})")
    ok, reason = supports_attention_dense(spec, arch=arch)
    if not ok:
        raise ValueError(f"unsupported gfx950 attention_dense spec: {reason}")

    if spec.persistent:
        return _build_attention_dense_persistent(spec)

    B = spec.batch
    Sq = spec.seqlen_q
    Skv = spec.seqlen_kv
    Hq = spec.num_query_heads
    Hkv = spec.num_kv_heads
    D = spec.head_size
    causal = spec.causal
    dtype = spec.dtype_ir

    BLOCK_M = spec.block_m
    WAVES = spec.num_waves
    BN = spec.block_n
    NBUF = spec.lds_num_buffers
    PAD = spec.lds_k_row_pad
    W = spec.sliding_window
    Wt = W // BN  # window length in KV tiles (0 when disabled)
    # Bottom-right diagonal shift. With varlen the spec lengths are only maxima,
    # so each sequence's shift kv_len - q_len is read at run time (diag_off_rt
    # below); otherwise it is baked. The persistent builder returns above and
    # deliberately remains unchanged.
    BR_RUNTIME = spec.varlen and spec.causal_bottom_right
    DIAG_OFF = (Skv - Sq) if spec.causal_bottom_right and not BR_RUNTIME else 0
    RIGHT = spec.right_bound  # keys visible ahead of the diagonal (causal only)
    DIAG_TILES = (DIAG_OFF + RIGHT) // BN
    # A row whose band holds no key (top-left, Sq > Skv + W - 1, with a window) must
    # output zeros. WINDOW_EMPTY is the shape-INDEPENDENT part (a windowed non-LSE
    # kernel can face empty rows at some shape); EMPTY_ROWS adds the baked Sq/Skv test.
    # Under runtime_shape the cache key drops Sq/Skv, so one binary serves shapes with
    # and without empty rows -- there the empty-row handling must key off WINDOW_EMPTY
    # (always emit, runtime predicate) and the runtime KV extent, never baked EMPTY_ROWS.
    # emit_lse already zeroes empty rows via its own row_has_key, so both exclude it.
    WINDOW_EMPTY = W > 0 and not spec.varlen and not spec.emit_lse
    EMPTY_ROWS = WINDOW_EMPTY and Sq > Skv + W - 1
    varlen = spec.varlen
    # Packed sequences over a paged cache: per-sequence Q and KV tails, so bounded Q
    # loads, a ceil KV tile count, zeroed V tail rows and a guarded O store.
    PAGED_VARLEN = varlen and spec.paged
    KV_CLAMP = spec.paged_varlen_kv_clamp
    RAGGED = spec.ragged
    PAGED_I64 = spec.paged and spec.use_i64_kv_addr
    LAZY_RESCALE = spec.lazy_rescale
    LAZY_THRESHOLD = float(spec.lazy_rescale_threshold)
    use_sinks = spec.use_sinks
    USE_BIAS = spec.use_additive_bias
    KV_FP8 = spec.kv_storage_dtype == "fp8e4m3"
    kv_dtype = FP8E4M3 if KV_FP8 else dtype

    K_STEPS = D // 16
    D_TILES = D // 32
    N_SUB = BN // 32
    KK_STEPS = BN // 16
    PV_STEPS = _pv_steps(spec.resolved_pv_loop_order(), D_TILES, KK_STEPS)
    EXP_PER = spec.resolved_exp_per_pv_step()
    SCHED_GROUP = spec.resolved_pv_sched_group_template()
    SCHED_GROUP_DS_READ = int(spec.pv_sched_group_ds_read)
    PV_FENCE = spec.resolved_pv_sched_fence()
    PV_FENCE_MASK = int(spec.pv_sched_fence_mask)
    PV_PRIORITY = int(spec.pv_priority)
    IGLP = spec.resolved_iglp_mode()
    SCALAR_DMA_OFFSET = spec.scalar_dma_offset
    SCALAR_MASK_KEY = spec.scalar_mask_key
    gqa = Hq // Hkv
    stride_q_tok = Hq * D
    stride_k_tok = Hkv * D
    # DMA row packing: one async_buffer_load_lds instr moves 64 lanes x 2 bf16
    # (_DMA_DWORDS) = 128 elems. D==128 => 1 row/instr (the padded fast path).
    # D<128 => pack 128//D rows/instr into one contiguous LDS group; K places
    # those groups at a padded pitch, V at the plain packed pitch. Reads get the
    # correct pitch from their LDS tensor shape either way.
    ROWS_PER_INSTR = (64 * _DMA_DWORDS * 2) // D

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = WAVES * 64
    b.kernel.attrs["waves_per_eu"] = int(spec.waves_per_eu)

    q = b.param(
        "q_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    k = b.param(
        "k_ptr", PtrType(kv_dtype, "global"), noalias=True, readonly=True, align=16
    )
    v = b.param(
        "v_ptr", PtrType(kv_dtype, "global"), noalias=True, readonly=True, align=16
    )
    o = b.param(
        "o_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    scale = b.param("scale", F32)
    if KV_FP8:
        # Per-tensor fp8 KV dequant scales, declared right after scale to fix their
        # ABI position (mirrored in attention_dense_signature). Consumed by the fp8
        # sync-dequant loader; absent from the bf16 ABI.
        k_scale = b.param("k_scale", F32)
        v_scale = b.param("v_scale", F32)
    # Problem shape as kernel params. Unconditional here: every spec reaching this
    # body takes them, so the base offsets below read params with no baked
    # alternative. Declared right after scale to fix their ABI position (mirrored in
    # attention_dense_signature, gated there by _has_shape_params because that
    # function also serves the persistent body, which returned above and declares
    # them only on the runtime-shape path).
    #
    # Taking the shape as params is an ABI fact and is NOT the same as
    # ``spec.runtime_shape``, which is the narrower claim that the body bakes the
    # shape *nowhere* and so can drop it from the cache key. Sub-modes still bake it
    # elsewhere -- the paged K/V bound below, the ragged k-tail mask, the non-runtime
    # k-tile trip count -- and keep per-shape identity via runtime_param_fields.
    batch_p = b.param("batch", I32)
    seqlen_q_p = b.param("seqlen_q", I32)
    seqlen_kv_p = b.param("seqlen_kv", I32)
    # Heads as kernargs, runtime_shape ONLY -- unlike batch/seqlen above, which every
    # non-persistent spec takes. One binary then serves every (num_query_heads,
    # num_kv_heads): the token strides and GQA ratio are derived once as uniform (SGPR)
    # values. A baked spec reads none of these and keeps its exact IR, so the helpers
    # below return the compile-time constant for it, emitted in place at each use.
    num_kv_blocks_p = None
    if spec.runtime_shape:
        hq_p = b.param("num_query_heads", I32)
        hkv_p = b.param("num_kv_heads", I32)
        if spec.paged:
            num_kv_blocks_p = b.param("num_kv_blocks", I32)
        gqa_p = b.div(hq_p, hkv_p)
        stride_q_p = b.mul(hq_p, b.const_i32(D))
        stride_k_p = b.mul(hkv_p, b.const_i32(D))
    else:
        hq_p = hkv_p = gqa_p = stride_q_p = stride_k_p = None

    def _stride_q():
        return stride_q_p if spec.runtime_shape else b.const_i32(stride_q_tok)

    def _stride_k():
        return stride_k_p if spec.runtime_shape else b.const_i32(stride_k_tok)

    def _gqa():
        return gqa_p if spec.runtime_shape else b.const_i32(gqa)

    def _hq_count():
        return hq_p if spec.runtime_shape else b.const_i32(Hq)

    if use_sinks:
        sinks = b.param(
            "sink_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
        )
    if varlen:
        cu_q = b.param(
            "cu_seqlens_q", PtrType(I32, "global"), noalias=True, readonly=True, align=4
        )
    if varlen and not spec.paged:
        # Paged varlen takes the KV lengths from kv_lens instead.
        cu_kv = b.param(
            "cu_seqlens_kv",
            PtrType(I32, "global"),
            noalias=True,
            readonly=True,
            align=4,
        )
    block_tables = kv_lens = bt_stride = None
    if spec.paged:
        block_tables, kv_lens, bt_stride = declare_paged_params(b)
    if spec.emit_lse:
        lse = b.param(
            "lse_ptr",
            PtrType(F32, "global"),
            noalias=True,
            writeonly=True,
            align=4,
        )
    KVS = spec.kv_segments
    if KVS > 1:
        segment_params = declare_segment_params(b)
    if USE_BIAS:
        # After every other param; attention_dense_signature appends the same four.
        additive_bias = declare_additive_bias_params(b)
    # The 12 Q/K/V/O element strides, the constant tail of every dense ABI, after the
    # additive-bias parameters. Only the bodies _reads_dense_strides admits address
    # through them; the others keep packed [B, S, H, D] addressing and ignore them
    # (body_serves_strides).
    stride_args = declare_dense_stride_params(b)
    STRIDED = _reads_dense_strides(spec)
    qk_scale = b.fmul(scale, b.const_f32(LOG2E))

    # native v_exp_f32 (softmax arg bounded; see the scale-range note above
    # _EMPTY_ROW_MAX_GRID) or the guarded exp2
    _exp2 = b.exp2_fast if spec.use_exp2_fast else b.exp2

    tid = b.thread_id_x()
    wave = b.div(tid, b.const_i32(64))
    lane = b.mod(tid, b.const_i32(64))
    lane_m = b.mod(lane, b.const_i32(32))
    lane_h = b.div(lane, b.const_i32(32))
    d_base = b.mul(lane_h, b.const_i32(8))
    # The wave index as an SGPR value, taken here at kernel entry under full EXEC.
    # The strided K/V LDS-DMA destinations are formed from it (see lds_wave_bytes
    # below). The bodies that keep packed addressing emit neither: ragged, varlen,
    # paged and additive bias keep the per-row destination, and the fp8 K/V body
    # has no DMA.
    wave_s = b.to_sgpr_u32(wave) if STRIDED else None
    # Mask sentinel, written into RAW (unscaled) scores; it also seeds the running
    # max m (log2 units) when there are no sinks. It is a power of two so
    # sentinel * qk_scale is exact. A row fully masked in its first visited tile
    # then gets, exactly: P = exp2(0) = 1 when qk_scale <= 1 (m = sentinel *
    # qk_scale), or P = exp2(sentinel * (qk_scale - 1)) = 0 when qk_scale > 1
    # (m stays at the sentinel). Either way the next tile with a real key has
    # alpha = exp2(m_old - m_new) = 0, which clears it. A non-power-of-two
    # sentinel would instead leave a huge rounding residue whose sign depends on
    # the scale: exp2 of it is 0 when negative and inf (then NaN) when positive.
    # With bias on, the scores are already scaled (add_bias), so the sentinel goes
    # in unscaled and m seeds at it: a fully masked first tile gives P = exp2(0) = 1,
    # cleared by the next real tile the same way. _BIAS_FLOOR keeps every finite biased
    # score strictly above it; a -inf bias scores -inf, below it.
    neg_inf = b.const_f32(_MASK_SENTINEL)
    if use_sinks:
        rcp_ln2 = b.const_f32(LOG2E)
        one_f = b.const_f32(1.0)

    # NQB comes from the seqlen_q param. On the runtime-shape path the decode reads
    # the whole problem shape from kernargs (as gfx942 does): the head counts and
    # GQA ratio feed the head-major orders, and seqlen_kv feeds the causal balance
    # under a sliding window (W against the key count). None of them may be baked
    # there; baked specs keep the constants, so their IR is unchanged.
    grid_values = {"seqlen_q": seqlen_q_p}
    if spec.runtime_shape:
        grid_values.update(
            batch=batch_p,
            seqlen_kv=seqlen_kv_p,
            num_query_heads=hq_p,
            num_kv_heads=hkv_p,
            gqa=gqa_p,
        )
    grid_shape = DecodeShape(b, spec, grid_values)
    if KVS > 1:
        # The segment index is the fastest-varying part of grid x, so the decode
        # sees the unsplit grid unchanged.
        raw_x = b.block_id_x()
        seg = b.mod(raw_x, b.const_i32(KVS))
        qb, hq, bt, _ = NONPERSIST_DECODES[spec.resolved_nonpersist_decode].emit_decode(
            grid_shape, b.div(raw_x, b.const_i32(KVS)), b.block_id_y(), b.block_id_z()
        )
    else:
        qb, hq, bt, _ = NONPERSIST_DECODES[spec.resolved_nonpersist_decode].emit_decode(
            grid_shape, b.block_id_x(), b.block_id_y(), b.block_id_z()
        )
    hkv = b.div(hq, _gqa())
    q_tok0 = b.add(b.mul(qb, b.const_i32(BLOCK_M)), b.mul(wave, b.const_i32(32)))

    if STRIDED:
        # Per-tensor slab bases: the batch and head part of every address, one 64-bit
        # pointer add per workgroup (query head for Q and O, KV head for K and V).
        # Each tensor has its own token stride: V does not borrow K's, O not Q's.
        q_slab = emit_dense_slab_ptr(b, stride_args, q, bt, hq, "q")
        k_slab = emit_dense_slab_ptr(b, stride_args, k, bt, hkv, "k")
        v_slab = emit_dense_slab_ptr(b, stride_args, v, bt, hkv, "v")
        o_slab = emit_dense_slab_ptr(b, stride_args, o, bt, hq, "o")
        s_q = stride_args["stride_q_token"]
        s_k = stride_args["stride_k_token"]
        s_v = stride_args["stride_v_token"]
        s_o = stride_args["stride_o_token"]
    elif varlen:
        # Per-sequence token bases from cu_seqlens; early-exit q-blocks that fall
        # past this sequence's length (packed [total_tok, H, D] layout).
        q_seq0 = b.global_load_i32(cu_q, bt)
        q_seq1 = b.global_load_i32(cu_q, b.add(bt, b.const_i32(1)))
        seqlen_q_b = b.sub(q_seq1, q_seq0)
        if not spec.paged:
            kv_seq0 = b.global_load_i32(cu_kv, bt)
            kv_seq1 = b.global_load_i32(cu_kv, b.add(bt, b.const_i32(1)))
            seqlen_kv_b = b.sub(kv_seq1, kv_seq0)
        with b.scf_if(b.cmp_ge(b.mul(qb, b.const_i32(BLOCK_M)), seqlen_q_b)):
            b.ret()
        q_base = b.add(b.mul(q_seq0, _stride_q()), b.mul(hq, b.const_i32(D)))
        if spec.paged:
            # The block table places the sequence's keys; no batch term.
            k_base = b.mul(hkv, b.const_i32(D))
        else:
            k_base = b.add(b.mul(kv_seq0, _stride_k()), b.mul(hkv, b.const_i32(D)))
    else:
        q_base = b.add(
            b.mul(b.mul(bt, seqlen_q_p), _stride_q()),
            b.mul(hq, b.const_i32(D)),
        )
        if PAGED_I64:
            # The page base is in the resource; the voffset stays within the page.
            k_base = b.mul(hkv, b.const_i32(D))
        else:
            k_base = b.add(
                b.mul(b.mul(bt, seqlen_kv_p), _stride_k()),
                b.mul(hkv, b.const_i32(D)),
            )

    if USE_BIAS:
        # This lane's bias row base: the element index of key 0 for its query, which
        # is the lane's column of the QK output (the S tile is held transposed: keys
        # along C rows, queries along C columns), in sequence bt and head hq.
        # Loop-invariant, so it is computed once here. Varlen indexes by the
        # in-sequence position, so the bias is [B, Hq, max Sq, max Skv].
        bias_q_row = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
        bias_row = additive_bias_row(
            b, additive_bias, seq_idx=bt, q_head=hq, q_row=bias_q_row
        )
        bias_log2e = b.const_f32(LOG2E)
        bias_floor = make_bias_floor(b, _BIAS_FLOOR, LOG2E)
        # The bias load is masked only on the ragged body, the one body that visits
        # rows and keys past the real extents (the partial last query block and KV
        # tile). The others visit KV tiles below n_ktiles_val only: the loops stop
        # at n_upper, and a sliding window's first tile is clamped (see start_tile).
        bias_row_ok = b.cmp_lt(bias_q_row, b.const_i32(Sq)) if RAGGED else None

    # --- LDS allocation: PAD on K (bank-conflict fix), +PAD_V on V (transposed
    #     PV read bank-conflict pad). A per-ROW pad requires 1 row/instr (a
    #     padded row is not contiguous with the next), so the packed D<128 K
    #     loader pads between DMA row-GROUPS instead: the group stays contiguous
    #     for the multi-row DMA while the group pitch still breaks the QK read's
    #     bank pattern (see the ``lds_k_group_pad`` spec field). V keeps the
    #     unpadded packed pitch. ---
    if ROWS_PER_INSTR == 1:
        K_GROUP = 1
        K_ROWS_LDS = BN
        LDROW = D + PAD
    else:
        K_GROUP = ROWS_PER_INSTR
        K_ROWS_LDS = BN // K_GROUP
        LDROW = K_GROUP * D + spec.lds_k_group_pad
    VROW = D + spec.lds_v_row_pad if ROWS_PER_INSTR == 1 else D
    K_lds = b.smem_alloc(dtype, [NBUF, K_ROWS_LDS, LDROW], name_hint="Klds")
    V_lds = b.smem_alloc(dtype, [NBUF, BN, VROW], name_hint="Vlds")
    # Packed-K read decode, hoisted out of the KV loop: krow = nsub*32 + lane_m
    # with nsub*32 even, so the group/sub-row split is a shift+and on lane_m
    # plus a compile-time nsub scale.
    if K_GROUP > 1:
        k_lane_grp = b.div(lane_m, b.const_i32(K_GROUP))
        k_sub_col = b.mul(b.mod(lane_m, b.const_i32(K_GROUP)), b.const_i32(D))
    else:
        k_lane_grp = None
        k_sub_col = None

    # Q packs (B operand), loaded unscaled. qk_scale = softmax_scale * log2(e) is
    # applied in fp32 after the QK MFMA (softmax_max + the exp2 FMA below):
    # rounding Q * qk_scale back to bf16 costs up to 2^-8 relative error per
    # element, and the score error it causes grows with the scale.
    # ragged: a bounds-checked buffer load returns 0 for OOB query rows (the
    # partial last block), so padded rows are register-zero (their output is
    # dropped by the guarded store). Aligned: direct global load (unchanged IR).
    if STRIDED:
        # Q from its slab with its own token stride (never ragged): the wave's rows
        # and the lane's row stay in the lane offset, the query tile start is one
        # scalar added with a single vector add.
        q_lane = _dense_row_offset(b, s_q, lane_m, qb=qb, block_m=BLOCK_M, wave=wave)
        q_packs = [
            b.global_load_vN(
                q_slab,
                b.add(q_lane, b.add(b.const_i32(ks * 16), d_base)),
                dtype,
                8,
                align=16,
            )
            for ks in range(K_STEPS)
        ]
    else:
        # Paged varlen: the same, bounded by the packed total cu_seqlens_q[batch], so
        # a sequence's tail rows read the next sequence's queries or zeros.
        if RAGGED:
            q_rsrc = b.buffer_rsrc(q, b.const_i32(B * Sq * Hq * D * 2))
        elif PAGED_VARLEN:
            total_q = b.global_load_i32(cu_q, batch_p)
            q_rsrc = b.buffer_rsrc(
                q, b.mul(total_q, b.mul(_stride_q(), b.const_i32(2)))
            )
        else:
            q_rsrc = None
        q_tok = b.add(q_tok0, lane_m)
        q_packs = []
        for ks in range(K_STEPS):
            col = b.add(b.const_i32(ks * 16), d_base)
            addr = b.add(b.add(q_base, b.mul(q_tok, _stride_q())), col)
            if q_rsrc is not None:
                raw = b.buffer_load_vN(
                    q_rsrc, b.mul(addr, b.const_i32(2)), b.const_i32(0), dtype, 8
                )
            else:
                raw = b.global_load_vN(q, addr, dtype, 8, align=16)
            q_packs.append(raw)

    # ragged: ceil so the partial last KV tile is visited (its OOB keys load 0
    # into LDS and are masked out); aligned: exact.
    n_ktiles = ((Skv + BN - 1) // BN) if RAGGED else (Skv // BN)
    n_per = BLOCK_M // BN

    K_BYTES_PER_BUF = K_ROWS_LDS * LDROW * 2
    # Bytes per DMA destination group. ROWS_PER_INSTR==1 => one row, so this is
    # the row pitch and the D=128 emission is unchanged.
    K_GROUP_BYTES = LDROW * 2
    V_BYTES_PER_BUF = BN * VROW * 2
    # NOT a padded pitch: the DMA writes ROWS_PER_INSTR*D CONTIGUOUS elements, so
    # a padded V would need its second row at +D, not +D+pad. Padding V requires
    # a pad-aware transposed read, not a wider stride here.
    V_GROUP_BYTES = ROWS_PER_INSTR * VROW * 2
    ROWS_PER_WAVE = BN // WAVES
    # Group indexing uses floor division; keep it exact so a future head size or
    # tile width fails loudly instead of silently mis-addressing LDS.
    assert BN % K_GROUP == 0 and ROWS_PER_WAVE % ROWS_PER_INSTR == 0, (
        f"K row-group split must divide evenly: BN={BN} K_GROUP={K_GROUP} "
        f"ROWS_PER_WAVE={ROWS_PER_WAVE} ROWS_PER_INSTR={ROWS_PER_INSTR}"
    )
    V_DMA_PASSES = (BN * D) // (WAVES * 64 * 8)
    LOOP_VMCNT = V_DMA_PASSES if spec.partial_vmcnt_prefetch else 0
    zero_soff = b.const_i32(0)
    K_lds_addr = b.smem_addr_of(K_lds)
    V_lds_addr = b.smem_addr_of(V_lds)
    # Scalar LDS-DMA destination: the byte offset of the wave's first DMA group in a
    # K / V buffer is one SGPR value, computed once; group ``i`` of the wave sits at
    # that plus the constant ``i * group_bytes`` (the same offset as
    # ``(wave * groups_per_wave + i) * group_bytes``). Each DMA's M0 is then a scalar
    # add: no per-row VGPR and no per-row v_readfirstlane in the KV loop. Only the
    # strided bodies of this builder (grid and KV-segment, _async_load_strided below)
    # take this form. The packed-only bodies keep the per-row form, and so does the
    # non-wide strided persistent body (see its _async_load_strided); the wide-DMA
    # persistent body keeps its LDS line index in an SGPR of its own.
    _groups_per_wave = ROWS_PER_WAVE // ROWS_PER_INSTR
    lds_wave_bytes = {}
    if STRIDED:
        lds_wave_bytes[K_GROUP_BYTES] = b.mul(
            wave_s, b.const_i32(_groups_per_wave * K_GROUP_BYTES)
        )
        if V_GROUP_BYTES != K_GROUP_BYTES:
            lds_wave_bytes[V_GROUP_BYTES] = b.mul(
                wave_s, b.const_i32(_groups_per_wave * V_GROUP_BYTES)
            )

    def _lds_group_off(buf_off, group_bytes, i):
        """i64 LDS byte offset of the wave's DMA group ``i`` in the buffer at
        ``buf_off``. Strided bodies only: the others keep the per-row form."""
        assert STRIDED, "the scalar LDS-DMA destination is formed only when STRIDED"
        return b.add(
            buf_off,
            b.zext(
                b.add(lds_wave_bytes[group_bytes], b.const_i32(i * group_bytes)), I64
            ),
        )

    # Per-(batch, token) K/V byte stride = Hkv*D*2, shared by the packed and
    # contiguous bounds below. Runtime under runtime_shape (one binary serves every
    # head count), baked otherwise. Emitted fresh at each buffer_rsrc so the baked
    # case keeps its exact two-const node count.
    def _kv_elem_bytes_ir():
        return (
            b.mul(_stride_k(), b.const_i32(2))
            if spec.runtime_shape
            else b.const_i32(Hkv * D * 2)
        )

    # Emit a SEPARATE num_records IR node per buffer_rsrc (NOT one shared node):
    # develop emits two here, so sharing one silently breaks byte-identity (the
    # attention_dense representative-IR golden).
    #
    # Gated on ``spec.paged`` and ``varlen``, not on ``spec.runtime_shape``: the
    # branches bound DIFFERENT extents (the whole page cache, or one page past the
    # i32 range; the end of this workgroup's packed sequence; the contiguous
    # batch*seqlen_kv rows), so this is not the removable bookkeeping split that the
    # batch/seqlen param declaration was. Paged stays first among those, paged
    # varlen included: a page cache is addressed through block_tables, never through
    # packed K/V offsets. fp8 leads the chain only because the spec rejects it with
    # paged AND varlen, so it can never contend with either; it is also never a
    # strided body (_reads_dense_strides), so the strided branch follows it.
    if spec.paged:
        # The cache size is the num_kv_blocks kernarg; paged + ragged bakes the
        # shape, and with it the cache size (the nb name token).
        if spec.runtime_shape:
            page_bytes = paged_page_bytes_ir(b, spec.block_size, _kv_elem_bytes_ir())
            num_kv_blocks = num_kv_blocks_p
        else:
            page_bytes = b.const_i32(paged_page_bytes(spec))
            num_kv_blocks = b.const_i32(spec.num_kv_blocks)
    if KV_FP8:
        # The fp8 sync-dequant loader reads K/V with plain in-bounds global loads
        # (aligned KV only), so no bounds-checked buffer resource is built here.
        k_rsrc = v_rsrc = None
    elif STRIDED:
        # One buffer resource per (batch, KV head) slab, bounded by the contract's
        # one slab-bound function (the host predicate calls the same one) at the
        # slab's last valid row. K and V each use their own token stride.
        k_slab_bytes = dense_slab_bytes(
            seqlen_kv_p, s_k, head_size=D, elem_bytes=DENSE_ELEM_BYTES, b=b
        )
        if SCALAR_DMA_OFFSET:
            # Each DMA reads through its own rebased descriptor (_async_load_strided).
            k_rsrc = v_rsrc = None
            v_slab_bytes = dense_slab_bytes(
                seqlen_kv_p, s_v, head_size=D, elem_bytes=DENSE_ELEM_BYTES, b=b
            )
            # The lanes' voffsets within the wave's rows, computed once per workgroup;
            # the wave's rows go into each DMA's descriptor.
            kv_lane_k, kv_lane_v = _dense_kv_lane_voffsets_in_wave(
                b, s_k, s_v, lane=lane, rows_per_instr=ROWS_PER_INSTR, head_size=D
            )
        else:
            k_rsrc = b.buffer_rsrc(k_slab, k_slab_bytes)
            v_slab_bytes = dense_slab_bytes(
                seqlen_kv_p, s_v, head_size=D, elem_bytes=DENSE_ELEM_BYTES, b=b
            )
            v_rsrc = b.buffer_rsrc(v_slab, v_slab_bytes)
            # Lane parts of the K/V tile loads, computed once per workgroup.
            kv_lane_k, kv_lane_v = _dense_kv_lane_offsets(
                b,
                s_k,
                s_v,
                lane=lane,
                wave=wave,
                rows_per_wave=ROWS_PER_WAVE,
                rows_per_instr=ROWS_PER_INSTR,
                head_size=D,
            )
    elif spec.paged:
        k_rsrc, v_rsrc, page_bounds = paged_kv_rsrcs(
            b, k, v, num_kv_blocks, page_bytes, PAGED_I64
        )
    elif varlen:
        # Packed K/V: bound each workgroup by the end of ITS sequence,
        # cu_seqlens_kv[bt + 1] (kv_seq1, loaded above). The spec maxima
        # batch*seqlen_kv overshoot the packed rows whenever a sequence is shorter
        # than the maximum, so two loads read past the allocation under them: the
        # last sequence's one-tile-ahead prefetch and a sliding-window start tile
        # past a sequence's keys. The descriptor is raw (stride 0), so the hardware
        # range-checks each lane's byte voffset against num_records. Every K/V DMA
        # lane moves one dword; a lane at or past the bound reads no memory and
        # writes 0 into its LDS slot. The bound is a whole number of rows, so the cut
        # falls exactly at row kv_seq1, which also stops those loads from reading
        # the next sequence's rows. Rows that have keys never see a zeroed row: the
        # tiles they consume end at (seqlen_kv_b // BN) * BN <= seqlen_kv_b, the
        # prefetched tile is never consumed, and a window start tile past the keys
        # feeds only q-blocks that have no key (their P@V now runs over zero V
        # rows, not the next sequence's).
        #
        # kv_seq1 <= batch*seqlen_kv for a well-formed cu_seqlens_kv, and the preflight
        # keeps batch*seqlen_kv*Hkv*D*2 < 2**31, so the i32 product cannot overflow.
        k_row_bytes = _kv_elem_bytes_ir()
        k_num_records = b.mul(kv_seq1, k_row_bytes)
        k_rsrc = b.buffer_rsrc(k, k_num_records)
        v_row_bytes = _kv_elem_bytes_ir()
        v_num_records = b.mul(kv_seq1, v_row_bytes)
        v_rsrc = b.buffer_rsrc(v, v_num_records)
    else:
        # Contiguous K/V: num_records must track THIS launch's real extent, since
        # under runtime_shape one kernel serves every seqlen and a baked bound would
        # drop valid reads for a larger one. For the baked sub-modes the product is
        # exactly the B*Skv this used to bake -- run_attention_dense_torch fills the
        # params from the same spec -- so only the emitted IR changes.
        k_num_records = b.mul(b.mul(batch_p, seqlen_kv_p), _kv_elem_bytes_ir())
        k_rsrc = b.buffer_rsrc(k, k_num_records)
        v_num_records = b.mul(b.mul(batch_p, seqlen_kv_p), _kv_elem_bytes_ir())
        v_rsrc = b.buffer_rsrc(v, v_num_records)
    # Unused, but the lowering keeps dead ops, so dropping it moves every golden.
    b.zext(b.to_sgpr_u32(b.mul(wave, b.const_i32(64 * 16))), I64)
    if spec.paged:
        # The spec's paged validation keeps every wave's K/V rows in one page; the
        # per-wave block_tables hoist below relies on that.
        # Single-seq: seq_base folds to 0; the bt*bt_stride form keeps bt_stride
        # live and generalizes to multi-seq. kv_lens[bt] bounds the page index.
        _pg_seq_base, _pg_n_pages, _pg_kv_len = paged_seq_setup(
            b, bt, kv_lens, bt_stride, spec.block_size
        )
        if PAGED_VARLEN:
            seqlen_kv_b = _pg_kv_len

    def _async_load(
        rsrc,
        lds_base,
        buf_val,
        tile_key0,
        bytes_per_buf,
        group_bytes,
        base_ptr=None,
        num_records=None,
        tail_len=None,
    ):
        """Async DMA one K/V tile into its LDS layout. With ``tail_len``, keys at or
        past it copy zeros: they read stale page rows (or block 0), whose scores are
        masked, but P = 0 times a NaN V row is still NaN in P*V.

        ROWS_PER_INSTR==1 (D==128): one instr per padded row -- 64 lanes x 2 bf16
        fill exactly one D-wide row (the original byte-identical fast path), and
        a group IS a row.
        ROWS_PER_INSTR>1 (D<128): pack ROWS_PER_INSTR rows per instr into one
        contiguous group (lane l -> row l//(D/2), col 2*(l%(D/2))). The group is
        placed at group_bytes stride, which carries K's inter-group pad; V's
        group_bytes is the plain unpadded ROWS_PER_INSTR*D pitch, so its layout
        is unchanged."""
        buf_off = b.mul(b.zext(buf_val, I64), b.const_i64(bytes_per_buf))
        row_of = None
        if spec.paged:
            # All ROWS_PER_WAVE rows of this wave fall in ONE page (spec paged
            # validation), so the block_tables lookup is wave-uniform and hoisted out of
            # the row loop; per row it is then an and-mask + add. Every key here is
            # non-negative (start_tile is clamped at 0), so the page split is a
            # shift and a mask.
            rsrc, row_of = paged_wave_view(
                b,
                base_ptr,
                rsrc,
                block_tables,
                _pg_seq_base,
                _pg_n_pages,
                b.add(tile_key0, b.mul(wave, b.const_i32(ROWS_PER_WAVE))),
                spec.block_size,
                page_bounds,
            )
        if ROWS_PER_INSTR == 1:
            lane_pos = _narrow_dma_lane_position(
                b, lane, head_size=D, rows_per_instr=ROWS_PER_INSTR
            )
            if SCALAR_DMA_OFFSET:
                _wave_s = b.to_sgpr_u32(wave)
                voff_bytes = b.mul(lane_pos.column(), b.const_i32(2))
                wave_row0 = b.mul(_wave_s, b.const_i32(ROWS_PER_WAVE))
                stride_bytes = b.mul(_stride_k(), b.const_i32(2))
                soff_base = b.add(
                    b.mul(k_base, b.const_i32(2)),
                    b.mul(b.add(tile_key0, wave_row0), stride_bytes),
                )
                _rebased_dmas(
                    b,
                    n_issue=ROWS_PER_WAVE,
                    lds_destination_of_issue=_lds_group_destination(
                        b, lds_base, buf_off, wave_row0, group_bytes
                    ),
                    base_ptr=base_ptr,
                    num_records=num_records,
                    first_byte=soff_base,
                    issue_bytes=stride_bytes,
                    lane_voffset=voff_bytes,
                    zero_soffset=zero_soff,
                    dwords=_DMA_DWORDS,
                )
            else:
                for r in range(ROWS_PER_WAVE):
                    row = b.add(b.mul(wave, b.const_i32(ROWS_PER_WAVE)), b.const_i32(r))
                    row_lds_off = b.add(
                        buf_off, b.zext(b.mul(row, b.const_i32(group_bytes)), I64)
                    )
                    row_base = b.smem_ptr_add(lds_base, row_lds_off)
                    gkey = b.add(tile_key0, row)
                    gcol = lane_pos.column()
                    kv_row = row_of(gkey) if row_of else gkey
                    voff = b.add(b.add(k_base, b.mul(kv_row, _stride_k())), gcol)
                    voff_bytes = b.mul(voff, b.const_i32(2))
                    if tail_len is not None:
                        voff_bytes = buffer_offset_in_sequence(
                            b, voff_bytes, gkey, tail_len
                        )
                    b.async_buffer_load_lds_addr(
                        rsrc, row_base, voff_bytes, zero_soff, _DMA_DWORDS
                    )
        else:
            lane_pos = _narrow_dma_lane_position(
                b, lane, head_size=D, rows_per_instr=ROWS_PER_INSTR
            )
            sub_row = lane_pos.row()
            col = lane_pos.column()
            groups_per_wave = ROWS_PER_WAVE // ROWS_PER_INSTR
            if SCALAR_DMA_OFFSET:
                _wave_s = b.to_sgpr_u32(wave)
                voff_bytes = b.mul(
                    b.add(b.mul(sub_row, _stride_k()), col), b.const_i32(2)
                )
                wave_row0 = b.mul(_wave_s, b.const_i32(ROWS_PER_WAVE))
                wave_grp0 = b.mul(_wave_s, b.const_i32(groups_per_wave))
                stride_bytes = b.mul(_stride_k(), b.const_i32(2))
                grp_stride_bytes = b.mul(stride_bytes, b.const_i32(ROWS_PER_INSTR))
                soff_base = b.add(
                    b.mul(k_base, b.const_i32(2)),
                    b.mul(b.add(tile_key0, wave_row0), stride_bytes),
                )
                _rebased_dmas(
                    b,
                    n_issue=groups_per_wave,
                    lds_destination_of_issue=_lds_group_destination(
                        b, lds_base, buf_off, wave_grp0, group_bytes
                    ),
                    base_ptr=base_ptr,
                    num_records=num_records,
                    first_byte=soff_base,
                    issue_bytes=grp_stride_bytes,
                    lane_voffset=voff_bytes,
                    zero_soffset=zero_soff,
                    dwords=_DMA_DWORDS,
                )
            else:
                for it in range(groups_per_wave):
                    row0 = b.add(
                        b.mul(wave, b.const_i32(ROWS_PER_WAVE)),
                        b.const_i32(it * ROWS_PER_INSTR),
                    )
                    grp = b.add(
                        b.mul(wave, b.const_i32(groups_per_wave)), b.const_i32(it)
                    )
                    row_lds_off = b.add(
                        buf_off, b.zext(b.mul(grp, b.const_i32(group_bytes)), I64)
                    )
                    row_base = b.smem_ptr_add(lds_base, row_lds_off)
                    key = b.add(b.add(tile_key0, row0), sub_row)
                    # A group's rows are a subset of the wave's rows, so they stay
                    # in the wave's page.
                    gkey = row_of(key) if row_of else key
                    voff = b.add(b.add(k_base, b.mul(gkey, _stride_k())), col)
                    voff_bytes = b.mul(voff, b.const_i32(2))
                    if tail_len is not None:
                        voff_bytes = buffer_offset_in_sequence(
                            b, voff_bytes, key, tail_len
                        )
                    b.async_buffer_load_lds_addr(
                        rsrc, row_base, voff_bytes, zero_soff, _DMA_DWORDS
                    )

    def _async_load_strided(
        rsrc,
        lds_base,
        buf_val,
        tile_key0,
        bytes_per_buf,
        group_bytes,
        s_tok,
        lane_part,
        slab,
        slab_bytes,
    ):
        """Strided form of ``_async_load``: the same LDS destinations, with
        slab-relative global offsets and the tensor's own token stride ``s_tok``.
        The vector offset is the lane part (the wave's first row included) plus the
        wave-uniform row term, which goes through a scalar register and steps by
        one DMA issue's rows per issue. Under ``scalar_dma_offset`` the lane part
        is the lane's voffset (bytes) within the wave's rows, and the wave-uniform
        row term rebases each DMA's descriptor over ``slab`` instead
        (:func:`_strided_rebased_dmas`)."""
        buf_off = b.mul(b.zext(buf_val, I64), b.const_i64(bytes_per_buf))
        if ROWS_PER_INSTR == 1:
            n_issue, step = ROWS_PER_WAVE, 1
        else:
            n_issue, step = ROWS_PER_WAVE // ROWS_PER_INSTR, ROWS_PER_INSTR
        if SCALAR_DMA_OFFSET:
            _strided_rebased_dmas(
                b,
                n_issue=n_issue,
                lds_destination_of_issue=lambda i: b.smem_ptr_add(
                    lds_base, _lds_group_off(buf_off, group_bytes, i)
                ),
                slab=slab,
                slab_bytes=slab_bytes,
                token_stride=s_tok,
                first_row=b.add(tile_key0, b.mul(wave_s, b.const_i32(ROWS_PER_WAVE))),
                rows_per_issue=step,
                lane_voffset=lane_part,
                zero_soffset=zero_soff,
                dwords=_DMA_DWORDS,
            )
            return
        row_u = b.to_sgpr_u32(b.mul(tile_key0, s_tok))
        step_elems = s_tok if step == 1 else b.mul(s_tok, b.const_i32(step))
        for i in range(n_issue):
            row_base = b.smem_ptr_add(lds_base, _lds_group_off(buf_off, group_bytes, i))
            voff = b.add(lane_part, row_u)
            b.async_buffer_load_lds_addr(
                rsrc, row_base, b.mul(voff, b.const_i32(2)), zero_soff, _DMA_DWORDS
            )
            if i + 1 < n_issue:
                row_u = b.to_sgpr_u32(b.add(row_u, step_elems))

    def async_load_k(lds_base, buf_val, tile_key0):
        if STRIDED:
            _async_load_strided(
                k_rsrc,
                lds_base,
                buf_val,
                tile_key0,
                K_BYTES_PER_BUF,
                K_GROUP_BYTES,
                s_k,
                kv_lane_k,
                k_slab,
                k_slab_bytes,
            )
            return
        _async_load(
            k_rsrc,
            lds_base,
            buf_val,
            tile_key0,
            K_BYTES_PER_BUF,
            K_GROUP_BYTES,
            k,
            k_num_records if not spec.paged and not KV_FP8 else None,
        )

    def async_load_v(lds_base, buf_val, tile_key0):
        if STRIDED:
            _async_load_strided(
                v_rsrc,
                lds_base,
                buf_val,
                tile_key0,
                V_BYTES_PER_BUF,
                V_GROUP_BYTES,
                s_v,
                kv_lane_v,
                v_slab,
                v_slab_bytes,
            )
            return
        _async_load(
            v_rsrc,
            lds_base,
            buf_val,
            tile_key0,
            V_BYTES_PER_BUF,
            V_GROUP_BYTES,
            v,
            v_num_records if not spec.paged and not KV_FP8 else None,
            tail_len=_pg_kv_len if PAGED_VARLEN else None,
        )

    THREADS = WAVES * 64

    def _sync_fp8_load(ptr, lds, buf_val, tile_key0, scale_p, packed_k):
        """Aligned fp8 KV: flat n=8 global load -> unfused-scale dequant -> bf16 LDS
        store, into the same K_lds/V_lds layout the bf16 path fills.

        The loop itself is the shared loader in
        ``kernels.common._attention_fp8_kv_load``; this closure only binds the
        tile geometry and the addressing this kernel captures. The OOB clamp,
        the per-chunk ``_stride_k()`` call (runtime-shape cache-key safety) and
        the emission order all live with the helper, so the gfx942 dense call
        site cannot drift from this one."""
        issue_fp8_kv_dequant_tile_load(
            b,
            ptr=ptr,
            lds=lds,
            buf_val=buf_val,
            tile_key0=tile_key0,
            scale=scale_p,
            kv_base=k_base,
            kv_row_stride=_stride_k,
            seqlen_kv=seqlen_kv_p,
            tid=tid,
            threads=THREADS,
            block_n=BN,
            head_size=D,
            kv_dtype=kv_dtype,
            dtype=dtype,
            packed_group=K_GROUP if packed_k else 1,
        )

    def load_tile(buf_val, tile_idx):
        tk0 = b.mul(tile_idx, b.const_i32(BN))
        if KV_FP8:
            # Sync-dequant fp8: fill K_lds/V_lds with bf16, then drain the LDS stores
            # so the following barrier publishes them before the compute reads.
            _sync_fp8_load(k, K_lds, buf_val, tk0, k_scale, K_GROUP > 1)
            _sync_fp8_load(v, V_lds, buf_val, tk0, v_scale, False)
            b.s_waitcnt(lgkmcnt=0)
        else:
            async_load_k(K_lds_addr, buf_val, tk0)
            async_load_v(V_lds_addr, buf_val, tk0)

    # ---- per-tile compute closures ----

    def do_qk(kbuf):
        """QK MFMA: S^T = K@Q^T. mfma(a=K, bv=Q) => key on the 16 per-lane accumulator
        regs (+lane^32), query on lane%32 -- the layout that keeps softmax a cheap
        in-lane reduce + one lane^32 exchange, and lets CK-1's transposed PV consume P
        with no relayout shuffle."""
        s_reg = []
        for nsub in range(N_SUB):
            acc = b.zero_vec_f32(16)
            if K_GROUP == 1:
                krow = b.add(b.const_i32(nsub * 32), lane_m)
            else:
                krow = b.add(b.const_i32(nsub * (32 // K_GROUP)), k_lane_grp)
            for ks in range(K_STEPS):
                col = b.add(b.const_i32(ks * 16), d_base)
                if K_GROUP > 1:
                    col = b.add(k_sub_col, col)
                k_pack = b.smem_load_vN(K_lds, kbuf, krow, col, dtype=dtype, n=8)
                acc = mfma_32x32x16_for_dtype(b, dtype, k_pack, q_packs[ks], acc)
            # Raw (unscaled) scores. qk_scale is folded into softmax_max (one
            # multiply on the row max) and into the exp2 argument as one FMA,
            # so the scale adds no per-score instruction. Needs qk_scale > 0
            # (max commutes with the scale); the runner enforces the
            # [DENSE_MIN_SCALE, DENSE_MAX_SCALE] range.
            s_reg.append([b.vec_extract(acc, i) for i in range(16)])
        return s_reg

    def do_mask(s_reg, tile_idx, lower=False, upper=True):
        """Apply causal (upper: ktok<=q) and/or sliding-window (lower:
        ktok>q-W) masks in-place on the QK-output layout. W is compile-time so
        the lower threshold folds to an immediate. No relayout (reuses the same
        lane->ktok/query_tok maps as causal)."""
        if not causal and not lower:
            return
        tile_key0 = b.mul(tile_idx, b.const_i32(BN))
        query_tok = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
        if DIAG_OFF:
            query_tok = b.add(query_tok, b.const_i32(DIAG_OFF))
        elif BR_RUNTIME:
            query_tok = b.add(query_tok, diag_off_rt)
        if SCALAR_MASK_KEY:
            lane_row_off = _mfma_32x32_c_row(b, lane, 0)
            win_lo = (
                b.sub(b.sub(query_tok, b.const_i32(W)), lane_row_off) if lower else None
            )
            up_tok = (
                b.sub(
                    b.add(query_tok, b.const_i32(RIGHT)) if RIGHT else query_tok,
                    lane_row_off,
                )
                if (upper and causal)
                else None
            )
            for nsub in range(N_SUB):
                for i in range(16):
                    elem_off = _mfma_32x32_c_row_elem_offset(i)
                    ktok_s = b.add(tile_key0, b.const_i32(nsub * 32 + elem_off))
                    if upper and causal:
                        s_reg[nsub][i] = b.select(
                            b.cmp_le(ktok_s, up_tok), s_reg[nsub][i], neg_inf
                        )
                    if lower:
                        s_reg[nsub][i] = b.select(
                            b.cmp_gt(ktok_s, win_lo), s_reg[nsub][i], neg_inf
                        )
            return
        # lower bound key: q - W + 1  (keep iff ktok > q - W)
        win_lo = b.sub(query_tok, b.const_i32(W)) if lower else None
        # upper bound key: q + RIGHT (the window anchor above stays unshifted)
        up_tok = b.add(query_tok, b.const_i32(RIGHT)) if RIGHT else query_tok
        if KV_CLAMP:
            up_tok = b.smin(up_tok, b.sub(seqlen_kv_b, b.const_i32(1)))
        for nsub in range(N_SUB):
            sub_base = b.add(tile_key0, b.const_i32(nsub * 32))
            for i in range(16):
                ktok = b.add(sub_base, _mfma_32x32_c_row(b, lane, i))
                if upper and causal:
                    s_reg[nsub][i] = b.select(
                        b.cmp_le(ktok, up_tok), s_reg[nsub][i], neg_inf
                    )
                if lower:
                    s_reg[nsub][i] = b.select(
                        b.cmp_gt(ktok, win_lo), s_reg[nsub][i], neg_inf
                    )

    def do_kbound_mask(s_reg, tile_idx):
        """ragged non-causal: force scores of padded keys (ktok >= seqlen_kv, the
        OOB rows of the partial last KV tile) to -inf. Causal only needs this
        when seqlen_q > seqlen_kv (top-left): otherwise padded ktok >= seqlen_kv
        > every real query position, so causal already drops them. seqlen_kv
        is compile-time -> the bound folds to an immediate."""
        tile_key0 = b.mul(tile_idx, b.const_i32(BN))
        if SCALAR_MASK_KEY:
            skv_thresh = b.sub(b.const_i32(Skv), _mfma_32x32_c_row(b, lane, 0))
            for nsub in range(N_SUB):
                for i in range(16):
                    elem_off = _mfma_32x32_c_row_elem_offset(i)
                    ktok_s = b.add(tile_key0, b.const_i32(nsub * 32 + elem_off))
                    s_reg[nsub][i] = b.select(
                        b.cmp_lt(ktok_s, skv_thresh), s_reg[nsub][i], neg_inf
                    )
            return
        for nsub in range(N_SUB):
            sub_base = b.add(tile_key0, b.const_i32(nsub * 32))
            for i in range(16):
                ktok = b.add(sub_base, _mfma_32x32_c_row(b, lane, i))
                s_reg[nsub][i] = b.select(
                    b.cmp_lt(ktok, b.const_i32(Skv)), s_reg[nsub][i], neg_inf
                )

    def add_bias(s_reg, tile_idx):
        """Bias on: replace each raw score in-place by its log2-domain biased score
        ``s * qk_scale + bias * log2e``, before any mask. Same lane->ktok map as
        do_mask.

        Why the scale moves here: bias off, the row max is taken over raw scores and
        scaled afterwards (``max * qk_scale``, then ``exp2(s * qk_scale - m)``), which
        is right only while every element is ``raw * qk_scale``. A per-key bias in
        natural-log units breaks that: the max has to be over the biased scores, and
        exp2 needs the bias in log2 units. So each score is scaled and biased once,
        here, and softmax_max and _p_exp skip the scale on this path."""
        tile_key0 = b.mul(tile_idx, b.const_i32(BN))
        # The x4 bias loads lift the D128 LSE kernels past the 256-VGPR budget
        # (2 waves/SIMD) into a scratch spill; they keep the scalar loads.
        x4 = not RAGGED and not (spec.emit_lse and D == 128)
        if x4:
            # One bias pointer per KV tile, at the lane's first key; the x4 loads
            # below read at constant element offsets from it, which the backend
            # folds into their immediates instead of extending and scaling an i32
            # index per load.
            c_row_lane = _mfma_32x32_c_row(b, lane, 0)
            key0 = b.add(tile_key0, c_row_lane)
            tile_ptr = additive_bias_elem_ptr(b, additive_bias, row=bias_row, col=key0)
        for nsub in range(N_SUB):
            if x4:
                # C elements i0..i0+3 are keys c_row(i0)..c_row(i0)+3 of the
                # lane's bias row (_mfma_32x32_c_row: c_row(i) = (i//4)*8 +
                # (lane//32)*4 + i%4), so one 16-byte load per group replaces
                # four scalar ones, at nsub*32 + c_row(i0) - c_row(0) =
                # nsub*32 + (i0//4)*8 keys past the tile pointer. Every key is in
                # range here, so the scalar path's per-key mask is not needed.
                for i0 in range(0, 16, 4):
                    scaled = [b.fmul(s_reg[nsub][i0 + j], qk_scale) for j in range(4)]
                    s_reg[nsub][i0 : i0 + 4] = add_additive_bias_x4_at(
                        b,
                        scaled,
                        tile_ptr,
                        offset=nsub * 32 + (i0 // 4) * 8,
                        rcp_ln2=bias_log2e,
                        floor=bias_floor,
                    )
            else:
                sub_base = b.add(tile_key0, b.const_i32(nsub * 32))
                # Scalar loads: masked per key on the ragged body (the last tile
                # and padded query rows can be out of range), plain otherwise.
                for i in range(16):
                    ktok = b.add(sub_base, _mfma_32x32_c_row(b, lane, i))
                    in_range = None
                    if RAGGED:
                        skv_c = b.const_i32(Skv)
                        key_ok = b.cmp_lt(ktok, skv_c)
                        in_range = b.land(bias_row_ok, key_ok)
                    scaled = b.fmul(s_reg[nsub][i], qk_scale)
                    s_reg[nsub][i] = add_additive_bias_at(
                        b,
                        scaled,
                        additive_bias,
                        row=bias_row,
                        col=ktok,
                        mask=in_range,
                        rcp_ln2=bias_log2e,
                        floor=bias_floor,
                    )

    def _p_exp(s, neg_m):
        """P = exp2(s * qk_scale - m); bias-on scores already carry the scale."""
        if USE_BIAS:
            return _exp2(b.fadd(s, neg_m))
        return _exp2(b.fma(s, qk_scale, neg_m))

    def softmax_max(s_reg, m_i):
        local_max = neg_inf
        for nsub in range(N_SUB):
            for i in range(16):
                local_max = b.fmax(local_max, s_reg[nsub][i])
        tile_max_raw = b.fmax(local_max, b.warp_shuffle_xor(local_max, 32))
        # Into the log2 domain the running max, threshold, and sinks use (bias-on
        # scores are already there).
        tile_max = tile_max_raw if USE_BIAS else b.fmul(tile_max_raw, qk_scale)
        if LAZY_RESCALE:
            # Each row keeps or moves its max on its own scores only (rows stay
            # independent of the wave's other rows); the wave skips the O/l
            # rescale when every row keeps it.
            m_diff = b.fsub(tile_max, m_i)
            within = b.fcmp("ole", m_diff, b.const_f32(LAZY_THRESHOLD))
            below_i32 = b.select(within, b.const_i32(1), b.const_i32(0))
            skip = b.cmp_ne(b.wave_all(below_i32), b.const_i32(0))
            m_new = b.select(within, m_i, b.fmax(m_i, tile_max))
        else:
            within = skip = None
            m_new = b.fmax(m_i, tile_max)
        alpha = _exp2(b.fsub(m_i, m_new))
        if within is not None:
            # Exactly 1 for a row that kept its max, so the wave's rescale
            # leaves it unchanged.
            alpha = b.select(within, b.const_f32(1.0), alpha)
        return m_new, alpha, skip

    def relayout_p(p):
        """CK-1 half-local P feed: assemble the PV B-operand from lane-local P regs
        only (a bf16 cast + pack, NO cross-half warp_shuffle_xor/select). Pairs with
        the half-local V load in ``read_v`` so the K-axis stays aligned."""
        packs = []
        for kk_step in range(KK_STEPS):
            elems = []
            for kk in range(8):
                local_in_group = kk % 4
                band = kk // 4
                key_idx = kk_step * 16 + band * 8 + local_in_group
                p_tile = key_idx // 32
                row_static = key_idx % 32
                preg = (row_static // 8) * 4 + (row_static % 4)
                elems.append(b.cast_f32_to(p[p_tile][preg], dtype))
            packs.append(b.vec_pack(elems, dtype))
        return packs

    def read_v(dt, kk_step, vbuf):
        """CK-1 half-local transposed V A-operand (matches ``relayout_p``)."""
        return pv32_v_load_paired(
            b,
            V_lds=V_lds,
            v_buf=vbuf,
            n=dt,
            k=kk_step,
            lane_half32=lane_h,
            lane_col32=lane_m,
            dtype=dtype,
        )

    def do_pv(o_acc_in, p_packs, vbuf):
        out = list(o_acc_in)
        for dt, kk_step in PV_STEPS:
            out[dt] = mfma_32x32x16_for_dtype(
                b, dtype, read_v(dt, kk_step, vbuf), p_packs[kk_step], out[dt]
            )
        return out

    def rescale_o(o_acc, alpha):
        return [
            b.vec_pack(
                [b.fmul(b.vec_extract(o_acc[dt], i), alpha) for i in range(16)], F32
            )
            for dt in range(D_TILES)
        ]

    def pv_fused_exp(o_acc_in, p_packs, vbuf, s_reg, m_new):
        """Depth-1 cluster: interleave exp2(s * qk_scale - m_new) into the PV MFMA loop so the
        softmax VALU/TRANS co-executes in the MFMA shadow. The full per-step
        instruction population (DS_READ/MFMA/VALU/TRANS) is named to sched_group_barrier
        so the IGLP grouping matches the real stream. The VALU count is an upper
        bound: the compiler may pair two exp-argument FMAs into one v_pk_fma_f32, so a
        step can issue fewer VALU ops than named."""
        # fma(s, qk_scale, -m) is not bounded for huge scores: see the KNOWN
        # LIMITATION note above _EMPTY_ROW_MAX_GRID.
        neg_m = b.fneg(m_new)
        slots = [(nsub, i) for nsub in range(N_SUB) for i in range(16)]
        p_vals = [[None] * 16 for _ in range(N_SUB)]
        it = iter(slots)
        out = list(o_acc_in)
        for dt, kk_step in PV_STEPS:
            out[dt] = mfma_32x32x16_for_dtype(
                b, dtype, read_v(dt, kk_step, vbuf), p_packs[kk_step], out[dt]
            )
            n_emit = 0
            for _ in range(EXP_PER):
                slot = next(it, None)
                if slot is None:
                    break
                nsub, i = slot
                p_vals[nsub][i] = _p_exp(s_reg[nsub][i], neg_m)
                n_emit += 1
            if SCHED_GROUP:
                b.sched_group_barrier(DS_READ, SCHED_GROUP_DS_READ, 0)
                b.sched_group_barrier(MFMA, 1, 0)
                b.sched_group_barrier(VALU, max(1, n_emit), 0)
                b.sched_group_barrier(TRANS, max(1, n_emit), 0)
        for slot in it:
            nsub, i = slot
            p_vals[nsub][i] = _p_exp(s_reg[nsub][i], neg_m)
        l_local = b.const_f32(0.0)
        for nsub in range(N_SUB):
            for i in range(16):
                l_local = b.fadd(l_local, p_vals[nsub][i])
        l_tile = b.fadd(l_local, b.warp_shuffle_xor(l_local, 32))
        return out, p_vals, l_tile

    # The host checks q_len <= kv_len per sequence under bottom-right, so the
    # shift is non-negative and the div below rounds like a shift.
    diag_off_rt = b.sub(seqlen_kv_b, seqlen_q_b) if BR_RUNTIME else None
    if PAGED_VARLEN:
        n_ktiles_val = paged_ceil_tiles(b, seqlen_kv_b, BN)
    elif varlen:
        n_ktiles_val = b.div(seqlen_kv_b, b.const_i32(BN))
    elif spec.runtime_shape:
        n_ktiles_val = b.div(seqlen_kv_p, b.const_i32(BN))
    else:
        n_ktiles_val = b.const_i32(n_ktiles)
    if causal:
        # Ceil the final reachable key to a KV-tile count. block_m is a
        # per-spec geometry choice; supports_attention_dense enforces that BN
        # divides it, so the qb term can stay outside the ceil.
        if BR_RUNTIME:
            # (BLOCK_M - 1 + off) // BN + 1, with the +1 folded into the numerator.
            n_upper = b.add(
                b.mul(qb, b.const_i32(n_per)),
                b.div(
                    b.add(diag_off_rt, b.const_i32(spec.block_m - 1 + BN)),
                    b.const_i32(BN),
                ),
            )
        else:
            n_upper = b.add(
                b.mul(qb, b.const_i32(n_per)),
                b.const_i32((spec.block_m - 1 + DIAG_OFF + RIGHT) // BN + 1),
            )
        n_upper = b.select(b.cmp_lt(n_upper, n_ktiles_val), n_upper, n_ktiles_val)
    else:
        n_upper = n_ktiles_val

    def _below_kv_tail(tile):
        if not KV_CLAMP:
            return tile
        return paged_kv_tail_tile(b, tile, seqlen_kv_b, BN)

    # Sliding-window: first KV tile any row in this block attends to. Valid band
    # is [start_tile, n_upper); tiles < start_tile are fully outside the window
    # (all -inf) so they are never visited (the KV-loop prune). W==0 keeps
    # start_tile=0 -> full causal, byte-identical to the always-on path.
    if W > 0:
        _diag0 = b.mul(qb, b.const_i32(n_per))
        _lo_raw = b.sub(_diag0, b.const_i32(Wt))
        start_tile = b.select(
            b.cmp_gt(_lo_raw, b.const_i32(0)), _lo_raw, b.const_i32(0)
        )
        # A q-block that starts at or past Skv + W has every key behind its window,
        # so the unclamped start would point past the last KV tile and the prologue
        # would load and score another batch's tokens (and for the last batch,
        # whatever follows the buffer). Pin it to the last real tile: all of its
        # keys fail the window compare, so the rows stay at the mask sentinel and
        # the epilogue zeroes them. Blocks with any visible key keep their start.
        # Under runtime_shape the last real tile is the runtime n_ktiles_val-1 (baked
        # EMPTY_ROWS/n_ktiles belong to the compiling shape, not the run shape), and
        # the clamp must always be emitted since any windowed run shape can be empty.
        if spec.runtime_shape:
            _last_tile = b.sub(n_ktiles_val, b.const_i32(1))
            if KV_CLAMP:
                # A sequence without keys (kv_len 0) can still have query rows here;
                # its prologue loads tile 0, never buffer -1.
                _last_tile = b.select(
                    b.cmp_lt(_last_tile, b.const_i32(0)), b.const_i32(0), _last_tile
                )
            start_tile = b.select(
                b.cmp_lt(start_tile, _last_tile), start_tile, _last_tile
            )
        elif EMPTY_ROWS:
            start_tile = b.select(
                b.cmp_lt(start_tile, b.const_i32(n_ktiles - 1)),
                start_tile,
                b.const_i32(n_ktiles - 1),
            )
        elif USE_BIAS:
            # Same clamp wherever EMPTY_ROWS is off (LSE or varlen on). The bias is a
            # plain global load, so a start tile past the keys would read past the
            # bias. Pinned to the last real tile (n_ktiles_val, per sequence under
            # varlen; not below 0). The clamp only bites when q_block_start - W >=
            # seqlen_kv, so every key of that tile fails the window compare: the rows
            # stay dead and the epilogue zeroes them, and the loops after the prologue
            # run zero trips (start_tile + 1 == n_upper). K/V buffer loads are bounded
            # by batch * seqlen_kv, which is exact only without varlen.
            last_tile = b.sub(n_ktiles_val, b.const_i32(1))
            last_tile = b.select(
                b.cmp_lt(last_tile, b.const_i32(0)), b.const_i32(0), last_tile
            )
            start_tile = b.select(
                b.cmp_lt(start_tile, last_tile), start_tile, last_tile
            )
    elif KVS > 1:
        # This CTA's segment [start_tile, seg_hi) of [0, n_upper). The prologue
        # always computes start_tile; an empty segment's result is discarded at
        # the epilogue.
        start_tile, seg_hi = segment_tile_range(b, seg, b.const_i32(0), n_upper, KVS)
        seg_lo1 = b.add(start_tile, b.const_i32(1))
    else:
        start_tile = b.const_i32(0)
    start_buf = b.mod(start_tile, b.const_i32(NBUF))
    start_buf1 = b.mod(b.add(start_tile, b.const_i32(1)), b.const_i32(NBUF))

    # Prologue: prime the K/V double buffer and compute the first (start) tile.
    load_tile(start_buf, start_tile)
    load_tile(start_buf1, b.add(start_tile, b.const_i32(1)))
    b.s_waitcnt(vmcnt=0)
    b.s_barrier_bare()
    # ragged non-causal needs the key-pad mask (ktok<seqlen_kv) on any tile that
    # can hold padded keys; causal drops them for free (see do_kbound_mask).
    # The window loops below never mask it: ragged + sliding_window is rejected by
    # the spec, so they cannot see a partial last KV tile.
    RAG_KBOUND = RAGGED and (Skv % BN != 0) and ((not causal) or Sq + RIGHT > Skv)
    s0 = do_qk(start_buf)
    if USE_BIAS:
        add_bias(s0, start_tile)
    if W > 0:
        do_mask(s0, start_tile, lower=True, upper=causal)
    else:
        do_mask(s0, start_tile)
    if RAG_KBOUND:
        do_kbound_mask(s0, start_tile)

    if use_sinks:
        # Load sink value for this query head and convert to log2 domain
        sink_h = b.global_load(sinks, hq, dtype, align=2)
        sink_f = b.fmul(b.cast_to_f32(sink_h), rcp_ln2)
        m_init = sink_f
        l_init = one_f
    else:
        m_init = neg_inf

    m0, alpha0, _skip0 = softmax_max(s0, m_init)
    # tile-0 softmax exp + relayout only; PV lags by one tile (fused into the loop).
    neg_m0 = b.fneg(m0)  # unbounded-score limitation: see above _EMPTY_ROW_MAX_GRID
    p0_vals = [
        [_p_exp(s0[nsub][i], neg_m0) for i in range(16)] for nsub in range(N_SUB)
    ]
    l0_local = b.const_f32(0.0)
    for nsub in range(N_SUB):
        for i in range(16):
            l0_local = b.fadd(l0_local, p0_vals[nsub][i])
    l0 = b.fadd(l0_local, b.warp_shuffle_xor(l0_local, 32))
    if use_sinks:
        # Rescale l_init by alpha0: when m0 > m_init (sink), multiply by alpha0 to change
        # the sink's contribution from exp(sink - m_init) = 1.0 to exp(sink - m0).
        l0 = b.fadd(l0, b.fmul(l_init, alpha0))
    o0 = [b.zero_vec_f32(16) for _ in range(D_TILES)]
    pk0 = relayout_p(p0_vals)

    iter_args = (
        [("m", m0), ("l", l0)]
        + [(f"o{dt}", o0[dt]) for dt in range(D_TILES)]
        + [(f"pk{kk}", pk0[kk]) for kk in range(KK_STEPS)]
    )

    _rs_ctr = [0]

    def emit_loop_body(j, carry, mask_lower=False, mask_upper=False, mask_kbound=False):
        if IGLP != _IGLP_OFF:
            b.iglp_opt(IGLP)
        m_i = carry[0]
        l_i = carry[1]
        o_acc = list(carry[2 : 2 + D_TILES])
        p_prev = list(carry[2 + D_TILES : 2 + D_TILES + KK_STEPS])
        kbuf = b.mod(j, b.const_i32(NBUF))
        vbuf_prev = b.mod(b.add(j, b.const_i32(NBUF - 1)), b.const_i32(NBUF))
        pbuf = b.mod(b.add(j, b.const_i32(1)), b.const_i32(NBUF))

        # PF (partial-vmcnt prefetch): keep the freshest V(j) DMA in flight so it
        # overlaps compute instead of a full vmcnt(0) serialize (bit-identical).
        b.s_waitcnt(vmcnt=LOOP_VMCNT)
        b.s_barrier_bare()
        s = do_qk(kbuf)
        if USE_BIAS:
            add_bias(s, j)
        if mask_lower or mask_upper:
            do_mask(s, j, lower=mask_lower, upper=mask_upper)
        if mask_kbound:
            do_kbound_mask(s, j)
        m_new, alpha, skip = softmax_max(s, m_i)
        if PV_FENCE:
            b.sched_barrier(PV_FENCE_MASK)  # depth-1 fence: m_new region-live-in
        if PV_PRIORITY:
            b.s_setprio(PV_PRIORITY)  # PV-only s_setprio (paired with PF ~+3.5%)
        o_acc, p_vals, l_tile = pv_fused_exp(o_acc, p_prev, vbuf_prev, s, m_new)
        if PV_PRIORITY:
            b.s_setprio(0)
        if LAZY_RESCALE:
            _rs_ctr[0] += 1
            tg = _rs_ctr[0]
            trips = b.select(skip, b.const_i32(0), b.const_i32(1))
            rs_args = [(f"ro{dt}_rs{tg}", o_acc[dt]) for dt in range(D_TILES)]
            rs_args.append((f"rl_rs{tg}", l_i))
            rs = b.scf_for_iter(
                b.const_i32(0), trips, b.const_i32(1), rs_args, iv_name=f"rs{tg}"
            )
            with rs as (_iv, rc):
                o_sc = rescale_o(list(rc[:D_TILES]), alpha)
                b.scf_yield(*o_sc, b.fmul(rc[D_TILES], alpha))
            o_acc = list(rs.results[:D_TILES])
            l_new = b.fadd(rs.results[D_TILES], l_tile)
        else:
            l_new = b.fadd(b.fmul(l_i, alpha), l_tile)
            o_acc = rescale_o(o_acc, alpha)
        p_packs = relayout_p(p_vals)
        b.s_barrier_bare()
        load_tile(pbuf, b.add(j, b.const_i32(1)))
        b.scf_yield(m_new, l_new, *o_acc, *p_packs)

    if W > 0 and not causal:
        # Non-causal window (left-only band): no upper bound, so only the window-edge
        # tiles need a mask.
        #   L: [start+1, mid_lo)  window-edge tiles (lower-bound masked)
        #   M: [mid_lo, n_upper)  interior (mask-free: the lower bound holds for every
        #                         row, and there is no upper bound)
        diag_start = b.mul(qb, b.const_i32(n_per))
        a = b.add(start_tile, b.const_i32(1))
        left_end = b.add(diag_start, b.const_i32(n_per - Wt))

        def _clamp_nc(x, lo, hi):
            x = b.select(b.cmp_lt(x, lo), lo, x)  # max(x, lo)
            x = b.select(b.cmp_lt(x, hi), x, hi)  # min(x, hi)
            return x

        mid_lo = _clamp_nc(left_end, a, n_upper)
        phL = b.scf_for_iter(a, mid_lo, b.const_i32(1), iter_args, iv_name="swl")
        with phL as (j, carry):
            emit_loop_body(j, carry, mask_lower=True)
        mid_args = [
            (name + "_m", val) for (name, _), val in zip(iter_args, phL.results)
        ]
        loop = b.scf_for_iter(mid_lo, n_upper, b.const_i32(1), mid_args, iv_name="swm")
        with loop as (j, carry):
            emit_loop_body(j, carry)
    elif causal and W > 0:
        # Sliding-window three-phase band loop (prologue already did start_tile):
        #   L: [start+1, mid_lo)  window-edge tiles (masked)
        #   M: [mid_lo, mid_hi)   interior (mask-free: both bounds hold for all rows)
        #   R: [mid_hi, n_upper)  causal-edge tiles (masked)
        # Boundary phases apply BOTH bounds (robust for W<block_m overlap); the
        # redundant bound is a no-op compare. M is provably mask-free by geometry.
        diag_start = b.mul(qb, b.const_i32(n_per))
        a = b.add(start_tile, b.const_i32(1))
        left_end = b.add(diag_start, b.const_i32(n_per - Wt))  # start of mask-free M
        if DIAG_TILES:
            # Lookahead: tiles up to ``(q0 + RIGHT)`` are below every row's upper bound.
            diag_start = b.add(diag_start, b.const_i32(DIAG_TILES))

        def _clamp(x, lo, hi):
            x = b.select(b.cmp_lt(x, lo), lo, x)  # max(x, lo)
            x = b.select(b.cmp_lt(x, hi), x, hi)  # min(x, hi)
            return x

        mid_lo = _clamp(left_end, a, n_upper)
        mid_hi = _clamp(_below_kv_tail(diag_start), mid_lo, n_upper)

        phL = b.scf_for_iter(a, mid_lo, b.const_i32(1), iter_args, iv_name="swl")
        with phL as (j, carry):
            emit_loop_body(j, carry, mask_lower=True, mask_upper=True)
        mid_args = [
            (name + "_m", val) for (name, _), val in zip(iter_args, phL.results)
        ]
        phM = b.scf_for_iter(mid_lo, mid_hi, b.const_i32(1), mid_args, iv_name="swm")
        with phM as (j, carry):
            emit_loop_body(j, carry)
        rgt_args = [
            (name + "_r", val) for (name, _), val in zip(iter_args, phM.results)
        ]
        loop = b.scf_for_iter(mid_hi, n_upper, b.const_i32(1), rgt_args, iv_name="swr")
        with loop as (j, carry):
            emit_loop_body(j, carry, mask_lower=True, mask_upper=True)
    elif causal and spec.causal_diag_split:
        # Diagonal-only masking: below-diagonal tiles need no mask (~94% at Sq=8192).
        diag_start = b.mul(qb, b.const_i32(n_per))
        # The spec refuses right_bound with varlen, so the runtime shift is the
        # only term under BR_RUNTIME.
        assert not (BR_RUNTIME and DIAG_TILES), "right_bound with varlen bottom-right"
        if DIAG_TILES:
            diag_start = b.add(diag_start, b.const_i32(DIAG_TILES))
        elif BR_RUNTIME:
            # Floor: a tile holding the shifted diagonal stays in the masked tail.
            diag_start = b.add(diag_start, b.div(diag_off_rt, b.const_i32(BN)))
        diag_start = _below_kv_tail(diag_start)
        if KVS > 1:
            body_upper = b.select(b.cmp_lt(diag_start, seg_lo1), seg_lo1, diag_start)
            body_upper = b.select(b.cmp_lt(body_upper, seg_hi), body_upper, seg_hi)
        else:
            body_upper = b.select(b.cmp_lt(diag_start, n_upper), diag_start, n_upper)
        body = b.scf_for_iter(
            seg_lo1 if KVS > 1 else b.const_i32(1),
            body_upper,
            b.const_i32(1),
            iter_args,
            iv_name="nb",
        )
        with body as (j, carry):
            emit_loop_body(j, carry, mask_kbound=RAG_KBOUND)
        tail_args = [
            (name + "_t", val) for (name, _), val in zip(iter_args, body.results)
        ]
        if KVS > 1:
            tail_lo = body_upper
        else:
            tail_lo = b.select(
                b.cmp_lt(diag_start, b.const_i32(1)), b.const_i32(1), diag_start
            )
        loop = b.scf_for_iter(
            tail_lo,
            seg_hi if KVS > 1 else n_upper,
            b.const_i32(1),
            tail_args,
            iv_name="nt",
        )
        with loop as (j, carry):
            emit_loop_body(j, carry, mask_upper=True, mask_kbound=RAG_KBOUND)
    else:
        loop = b.scf_for_iter(
            seg_lo1 if KVS > 1 else b.const_i32(1),
            seg_hi if KVS > 1 else n_upper,
            b.const_i32(1),
            iter_args,
            iv_name="nkt",
        )
        with loop as (j, carry):
            emit_loop_body(j, carry, mask_upper=causal, mask_kbound=RAG_KBOUND)

    res = loop.results
    m_i = res[0]
    l_i = res[1]
    o_acc = list(res[2 : 2 + D_TILES])
    p_prev = list(res[2 + D_TILES : 2 + D_TILES + KK_STEPS])

    # PF: drain the last iter's in-flight V prefetch before the epilogue do_pv.
    b.s_waitcnt(vmcnt=0)
    b.s_barrier_bare()
    if KVS > 1:
        # The last computed tile is seg_hi - 1, or start_tile for an empty segment.
        seg_nonempty = b.cmp_lt(start_tile, seg_hi)
        last_end = b.select(seg_nonempty, seg_hi, seg_lo1)
    else:
        last_end = n_upper
    last_vbuf = b.mod(b.add(last_end, b.const_i32(NBUF - 1)), b.const_i32(NBUF))
    o_acc = do_pv(o_acc, p_prev, last_vbuf)
    if KVS > 1:
        qtok = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
        emit_segment_store(
            b,
            segment_params,
            token=b.add(b.mul(bt, seqlen_q_p), qtok),
            head=hq,
            num_heads=_hq_count(),
            seg=seg,
            segments=KVS,
            head_size=D,
            o_acc=o_acc,
            m=b.select(seg_nonempty, m_i, neg_inf),
            denom=b.select(seg_nonempty, l_i, b.const_f32(0.0)),
            lane_h=lane_h,
        )
        b.ret()
        return b.kernel

    # Epilogue: O = (P@V) / l, vectorized bf16 store.
    if spec.emit_lse:
        positive_l = b.fcmp("ogt", l_i, b.const_f32(0.0))
        rcp_l = b.rcp(b.select(positive_l, l_i, b.const_f32(1.0)))
    else:
        rcp_l = b.rcp(l_i)
    # Bias on, the live-row test below replaces this one: _EMPTY_ROW_MAX_GRID is a
    # threshold on unscaled maxima and would zero rows a large negative bias leaves live.
    if EMPTY_ROWS and not USE_BIAS and not spec.runtime_shape:
        # A row whose band holds no key never sees a real score, so its running max is
        # still at the mask sentinel and its P is the exp2(0) = 1 of a fully masked tile
        # (the mean of V), not zero. Real maxima are bounded far above the threshold
        # (see _EMPTY_ROW_MAX_GRID), so a max at the threshold means "no visible key":
        # store zeros.
        # Under runtime_shape the runtime band can bump an empty row's max, so this
        # heuristic is unreliable there -- those rows are zeroed in the O store instead
        # via row_has_key below, the integer bit-mask the LSE path uses.
        rcp_l = b.select(
            b.fcmp("ogt", m_i, b.const_f32(_EMPTY_ROW_MAX_GRID)),
            rcp_l,
            b.const_f32(0.0),
        )
    if USE_BIAS:
        # Bias on, a row with no live key (see _BIAS_LIVE_ROW_MIN) stores zeros, and
        # with LSE on its LSE is -inf. That covers a window row with no key too, the
        # case the EMPTY_ROWS test handles when bias is off. Without LSE the zeros
        # come from rcp_l here; with LSE they come from row_has_key, which gains
        # bias_row_live below and zeroes O in _emit_o_store.
        bias_row_live = b.fcmp("ogt", m_i, b.const_f32(_BIAS_LIVE_ROW_MIN))
        # A NaN bias on a visible key makes P and so l NaN, but the max ignores a NaN
        # score (maxnum), so a row of NaN keys alone keeps the sentinel as its max and
        # would read as dead: O = 0 and LSE = -inf with LSE on (without it O = NaN * 0
        # is NaN anyway). A NaN l keeps such a row live, and its output and LSE NaN.
        bias_row_live = b.lor(bias_row_live, b.fcmp("uno", l_i, l_i))
        if not spec.emit_lse:
            rcp_l = b.select(bias_row_live, rcp_l, b.const_f32(0.0))
    o_ptr = o
    if STRIDED:
        # O from its own slab with its own token stride; the row offset is slab
        # relative (qtok still names the row for the LSE and key predicates).
        o_row = _mfma_32x32_c_col(b, lane, 0)
        qtok = b.add(q_tok0, o_row)
        q_row_byte = _dense_row_offset(b, s_o, o_row, qb=qb, block_m=BLOCK_M, wave=wave)
        o_ptr = o_slab
    else:
        if varlen:
            o_base = b.add(b.mul(q_seq0, _stride_q()), b.mul(hq, b.const_i32(D)))
        else:
            o_base = b.add(
                b.mul(b.mul(bt, seqlen_q_p), _stride_q()),
                b.mul(hq, b.const_i32(D)),
            )
        qtok = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
        q_row_byte = b.add(o_base, b.mul(qtok, _stride_q()))
    d_half = b.mul(lane_h, b.const_i32(4))
    # The exact per-row "sees at least one key" predicate. LSE always needs it. A
    # runtime_shape window kernel also needs it for the O store: one binary serves
    # shapes with and without keyless rows (WINDOW_EMPTY, not baked EMPTY_ROWS), and
    # for a shape without them the predicate keeps every row. So does top-left paged
    # varlen, whose runtime lengths can leave a row without keys (kv_len 0, or a
    # window past the sequence's last key: SEM-010 wants O = 0); bottom-right has
    # q_len <= kv_len, so every row sees its diagonal key.
    row_has_key = None
    paged_keyless = PAGED_VARLEN and not spec.causal_bottom_right
    if spec.emit_lse or (WINDOW_EMPTY and spec.runtime_shape) or paged_keyless:
        row_has_key = dense_row_has_key(
            b,
            qtok,
            seqlen_kv_b if varlen else seqlen_kv_p,
            causal=causal,
            diagonal=diag_off_rt if BR_RUNTIME else DIAG_OFF,
            window=W,
            right_bound=RIGHT,
        )
        if USE_BIAS:
            row_has_key = b.land(row_has_key, bias_row_live)
    if spec.emit_lse:
        if varlen:
            lse_index = b.add(b.mul(b.add(q_seq0, qtok), _hq_count()), hq)
            row_exists = b.cmp_lt(qtok, seqlen_q_b)
        else:
            lse_index = b.add(
                b.mul(b.add(b.mul(bt, _hq_count()), hq), seqlen_q_p),
                qtok,
            )
            row_exists = b.cmp_lt(qtok, seqlen_q_p)
        _dense_lse_output(
            b,
            lse,
            lse_index,
            res[0],
            l_i,
            row_exists,
            row_has_key,
            lane_h,
            sinks=sinks if use_sinks else None,
            head=hq,
            dtype=dtype,
        )
    # ragged: drop padded query rows (qtok >= seqlen_q) via a per-lane guard so
    # they never write (and never clobber a neighbouring batch's real rows). A
    # buffer store's OOB-drop only protects the last batch's overflow, so use an
    # explicit predicate that is correct for any batch.
    o_store_ctx = (
        b.scf_if(b.cmp_lt(qtok, b.const_i32(Sq))) if RAGGED else _nullcontext()
    )
    if spec.emit_lse and varlen:
        o_store_ctx = b.scf_if(row_exists)
    if PAGED_VARLEN:
        # The sequence's partial last q-block: its tail rows are the next
        # sequence's tokens.
        o_store_ctx = b.scf_if(b.cmp_lt(qtok, seqlen_q_b))
    with o_store_ctx:
        _emit_o_store(
            b,
            o_ptr,
            q_row_byte,
            d_half,
            o_acc,
            rcp_l,
            dtype,
            D_TILES,
            spec.o_store_width,
            # Zeroes keyless rows on the LSE path and on runtime_shape window
            # kernels. None elsewhere, which keeps the baked store sequence.
            row_has_key=row_has_key,
        )
    b.ret()
    return b.kernel


def _emit_o_store(
    b, o, q_row_byte, d_half, o_acc, rcp_l, dtype, d_tiles, width, row_has_key=None
):
    """O = acc / l, ``width`` contiguous head-dim elements per global store.

    ``row_has_key`` zeroes rows that see no key (LSE path and runtime_shape window
    kernels). ``None`` emits the unchanged store sequence.
    """
    for dt in range(d_tiles):
        for g in range(4):
            for c in range(0, 4, width):
                d0 = b.add(b.const_i32(dt * 32 + g * 8 + c), d_half)
                addr = b.add(q_row_byte, d0)
                vals = [
                    b.cast_f32_to(
                        b.fmul(b.vec_extract(o_acc[dt], g * 4 + kk), rcp_l), dtype
                    )
                    for kk in range(c, c + width)
                ]
                packed = b.vec_pack(vals, dtype)
                if row_has_key is not None:
                    packed = zero_keyless_row(b, packed, row_has_key, dtype, width)
                b.global_store_vN(o, addr, packed, width, align=2 * width)


# --------------------------------------------------------------------------- #
# K/V LDS-DMA lane geometry (shared by the packed and strided tile loaders).
# --------------------------------------------------------------------------- #

# Elements one lane copies per LDS-DMA issue (2-byte elements, 4 bytes a dword).
_DMA_LANE_ELEMS = _DMA_DWORDS * 2
_WIDE_DMA_LANE_ELEMS = _WIDE_DMA_DWORDS * 2
# The wide layout's slab line holds 8 rows of 64 columns, and the tile's 8 lines
# (block_n 64, the only wide tile) interleave its rows: line ``l`` holds rows ``l``,
# ``l + 8``, ... So 8 lanes fill one row of a line, and a line's rows sit 8 apart.
_WIDE_DMA_LINE_COLUMNS = 64
_WIDE_DMA_LINES = 8


@dataclass(frozen=True)
class _DmaLanePosition:
    """Where one lane's elements sit within the K/V rows of one LDS-DMA issue.

    Lane ``l`` copies ``elements_per_lane`` consecutive elements starting at column
    ``(l % lanes_per_row) * elements_per_lane`` of the issue's row
    ``(l // lanes_per_row) * row_step``. The quotient (``lane_row``) and remainder
    (``lane_bucket``) are emitted once, by :func:`_dma_lane_position`; :meth:`row`
    and :meth:`column` emit their scaling multiply on every call, where the loader
    uses it, so each loader keeps its own op order. ``lane_row`` is None when the
    issue covers one row: every lane is in that row."""

    b: IRBuilder
    lane_row: Value | None
    lane_bucket: Value
    elements_per_lane: int
    row_step: int

    def row(self) -> Value:
        """The lane's row, relative to the issue's first row."""
        if self.lane_row is None:
            raise ValueError(
                "DMA lane row failed - rows in the issue=1, expected more than 1 "
                "(every lane is in the issue's first row; add no lane row term)"
            )
        if self.row_step == 1:
            return self.lane_row
        return self.b.mul(self.lane_row, self.b.const_i32(self.row_step))

    def column(self) -> Value:
        """The lane's first column (elements)."""
        return self.b.mul(self.lane_bucket, self.b.const_i32(self.elements_per_lane))


def _dma_lane_position(
    b: IRBuilder,
    lane: Value,
    *,
    lanes_per_row: int,
    elements_per_lane: int,
    row_step: int,
) -> _DmaLanePosition:
    """Split ``lane`` into its row (``lane // lanes_per_row``) and column bucket
    (``lane % lanes_per_row``) of a DMA issue that covers several rows."""
    lane_row = b.div(lane, b.const_i32(lanes_per_row))
    lane_bucket = b.mod(lane, b.const_i32(lanes_per_row))
    return _DmaLanePosition(b, lane_row, lane_bucket, elements_per_lane, row_step)


def _narrow_dma_lane_position(
    b: IRBuilder, lane: Value, *, head_size: int, rows_per_instr: int
) -> _DmaLanePosition:
    """The lane's place in a narrow (``_DMA_DWORDS``) K/V issue of
    ``rows_per_instr`` adjacent rows: one row at head size 128, where the wave's
    lanes span the row (no op is emitted: the lane is its own column bucket), and
    the rows of one LDS group below it."""
    if rows_per_instr == 1:
        return _DmaLanePosition(b, None, lane, _DMA_LANE_ELEMS, 1)
    return _dma_lane_position(
        b,
        lane,
        lanes_per_row=head_size // _DMA_LANE_ELEMS,
        elements_per_lane=_DMA_LANE_ELEMS,
        row_step=1,
    )


def _wide_dma_lane_position(b: IRBuilder, lane: Value) -> _DmaLanePosition:
    """The lane's place in a wide (``_WIDE_DMA_DWORDS``) K/V issue: its row in an
    8-row slab line (rows ``_WIDE_DMA_LINES`` apart in the tile) and its 8-element
    column bucket of the line's 64 columns."""
    return _dma_lane_position(
        b,
        lane,
        lanes_per_row=_WIDE_DMA_LINE_COLUMNS // _WIDE_DMA_LANE_ELEMS,
        elements_per_lane=_WIDE_DMA_LANE_ELEMS,
        row_step=_WIDE_DMA_LINES,
    )


# --------------------------------------------------------------------------- #
# Launch-time stride address helpers (shared by the grid and persistent bodies).
# --------------------------------------------------------------------------- #


def _dense_row_offset(b, token_stride, lane_row, *, qb, block_m, wave):
    """Element offset, within a Q or O slab, of row ``q_tile_start + 32 * wave +
    lane_row`` (column 0): the wave's rows and the lane's row stay in the per-lane
    offset, the query tile start (workgroup uniform) goes through a scalar
    register and is added with one vector add."""
    lane_part = b.mul(b.add(b.mul(wave, b.const_i32(32)), lane_row), token_stride)
    tile_u = b.to_sgpr_u32(b.mul(b.mul(qb, b.const_i32(block_m)), token_stride))
    return b.add(lane_part, tile_u)


def _dense_kv_lane_offsets(
    b,
    k_token_stride,
    v_token_stride,
    *,
    lane,
    wave,
    rows_per_wave,
    rows_per_instr,
    head_size,
):
    """Per-lane K and V offsets (elements, within the slab) of one workgroup's
    first DMA issue: the wave's first row and the lane's sub-row times the tensor's
    own token stride, plus the lane's column. They do not depend on the KV tile, so
    they are computed once; the tile and the issue number add a uniform row term."""
    lane_pos = _narrow_dma_lane_position(
        b, lane, head_size=head_size, rows_per_instr=rows_per_instr
    )
    if rows_per_instr == 1:
        row0 = b.mul(wave, b.const_i32(rows_per_wave))
        col = lane_pos.column()
    else:
        col = lane_pos.column()
        row0 = b.add(b.mul(wave, b.const_i32(rows_per_wave)), lane_pos.row())
    return (
        b.add(b.mul(row0, k_token_stride), col),
        b.add(b.mul(row0, v_token_stride), col),
    )


def _dense_kv_lane_voffsets_in_wave(
    b, k_token_stride, v_token_stride, *, lane, rows_per_instr, head_size
):
    """Per-lane K and V voffsets (bytes) of a ``scalar_dma_offset`` DMA issue: the
    lane's sub-row times the tensor's own token stride plus the lane's column,
    within the rows the issue's rebased descriptor starts at. They depend on
    neither the wave nor the KV tile, so they are computed once."""
    lane_pos = _narrow_dma_lane_position(
        b, lane, head_size=head_size, rows_per_instr=rows_per_instr
    )
    col = lane_pos.column()
    if rows_per_instr == 1:
        col_bytes = b.mul(col, b.const_i32(DENSE_ELEM_BYTES))
        return col_bytes, col_bytes
    row = lane_pos.row()
    return (
        b.mul(b.add(b.mul(row, k_token_stride), col), b.const_i32(DENSE_ELEM_BYTES)),
        b.mul(b.add(b.mul(row, v_token_stride), col), b.const_i32(DENSE_ELEM_BYTES)),
    )


def _rebased_dmas(
    b,
    *,
    n_issue,
    lds_destination_of_issue,
    base_ptr,
    num_records,
    first_byte,
    issue_bytes,
    lane_voffset,
    zero_soffset,
    dwords,
):
    """The DMA issues of one ``scalar_dma_offset`` K/V tile load: issue ``i`` of
    ``n_issue`` reads the wave-uniform bytes from ``first_byte + i * issue_bytes`` of
    ``base_ptr`` (the K or V tensor, or its slab) into LDS at
    ``lds_destination_of_issue(i)``, through a descriptor rebased to them and bounded
    by the ``num_records`` left past them (:func:`_rebased_dma_rsrc`). Each lane's
    voffset is its own loop-invariant ``lane_voffset``; the soffset stays 0, as the
    raw-buffer range check leaves it out."""
    for i in range(n_issue):
        lds_destination = lds_destination_of_issue(i)
        soff_bytes = (
            first_byte
            if i == 0
            else b.add(first_byte, b.mul(b.const_i32(i), issue_bytes))
        )
        b.async_buffer_load_lds_addr(
            _rebased_dma_rsrc(b, base_ptr, num_records, soff_bytes),
            lds_destination,
            lane_voffset,
            zero_soffset,
            dwords,
        )


def _strided_rebased_dmas(
    b,
    *,
    n_issue,
    lds_destination_of_issue,
    slab,
    slab_bytes,
    token_stride,
    first_row,
    rows_per_issue,
    lane_voffset,
    zero_soffset,
    dwords,
):
    """:func:`_rebased_dmas` over a strided K/V slab: issue ``i`` reads the rows from
    ``first_row + i * rows_per_issue``, ``token_stride`` elements apart, bounded by the
    ``slab_bytes`` left past them; ``lane_voffset`` is the lane's place within them
    (:func:`_dense_kv_lane_voffsets_in_wave`)."""
    row_bytes = b.mul(token_stride, b.const_i32(DENSE_ELEM_BYTES))
    issue_bytes = (
        row_bytes
        if rows_per_issue == 1
        else b.mul(row_bytes, b.const_i32(rows_per_issue))
    )
    _rebased_dmas(
        b,
        n_issue=n_issue,
        lds_destination_of_issue=lds_destination_of_issue,
        base_ptr=slab,
        num_records=slab_bytes,
        first_byte=b.mul(first_row, row_bytes),
        issue_bytes=issue_bytes,
        lane_voffset=lane_voffset,
        zero_soffset=zero_soffset,
        dwords=dwords,
    )


def _lds_group_destination(b, lds_base, buf_off, first_group, group_bytes):
    """``lds_destination_of_issue`` of :func:`_rebased_dmas` when issue ``i`` fills
    the LDS group ``first_group + i`` (``group_bytes`` each) of the buffer at
    ``buf_off``."""

    def destination(i):
        group = b.add(first_group, b.const_i32(i))
        return b.smem_ptr_add(
            lds_base,
            b.add(buf_off, b.zext(b.mul(group, b.const_i32(group_bytes)), I64)),
        )

    return destination


def _dense_kv_lane_offsets_wide(b, k_token_stride, v_token_stride, *, lane, wave_s):
    """Per-lane K and V offsets (elements, within the slab) of the wide-DMA body's
    first line pass: the lane's row in its 8-row line plus the wave's line (a scalar)
    times the tensor's own token stride, plus the lane's 8-element column. Computed
    once per workgroup; the tile and the pass add a uniform row term."""
    lane_pos = _wide_dma_lane_position(b, lane)
    col = lane_pos.column()
    row0 = b.add(lane_pos.row(), wave_s)
    return (
        b.add(b.mul(row0, k_token_stride), col),
        b.add(b.mul(row0, v_token_stride), col),
    )


def _build_attention_dense_persistent(spec: AttentionDenseSpec) -> KernelDef:
    """Persistent (grid-stride) variant of the dense flash-attention kernel.

    Launches a 1-D grid of ``spec.num_persistent`` long-lived CTAs; each CTA
    grid-strides over the flattened work-item space ``W = (Sq//BLOCK_M)*Hq*B`` and
    runs the byte-identical inner step-1 CK-1 pipeline per work item, so the per-CTA
    launch/dispatch + scalar setup + K/V-prime cold-start is amortized once per CU
    instead of once per query-block (see the ``persistent`` spec field). Every
    algorithmic lever is the same always-on set as the default build; the only
    differences are the outer work loop, the qb-major work decode (load-balances the
    causal triangle), the per-work-item state reset, and a default
    ``exp_per_pv_step`` of 1 (keeps the extra loop-carried index math within 256
    VGPR at 0 spill; numerically identical to the grid body's 2 — pure emission
    ordering)."""
    B = spec.batch
    Sq = spec.seqlen_q
    Skv = spec.seqlen_kv
    Hq = spec.num_query_heads
    Hkv = spec.num_kv_heads
    D = spec.head_size
    causal = spec.causal
    dtype = spec.dtype_ir

    BLOCK_M = spec.block_m
    WAVES = spec.num_waves
    BN = spec.block_n
    NBUF = spec.lds_num_buffers
    PAD = spec.lds_k_row_pad
    NP = spec.num_persistent

    K_STEPS = D // 16
    D_TILES = D // 32
    N_SUB = BN // 32
    KK_STEPS = BN // 16
    PV_STEPS = _pv_steps(spec.resolved_pv_loop_order(), D_TILES, KK_STEPS)
    EXP_PER = spec.resolved_exp_per_pv_step()
    SCHED_GROUP = spec.resolved_pv_sched_group_template()
    SCHED_GROUP_DS_READ = int(spec.pv_sched_group_ds_read)
    PV_FENCE = spec.resolved_pv_sched_fence()
    PV_FENCE_MASK = int(spec.pv_sched_fence_mask)
    PV_PRIORITY = int(spec.pv_priority)
    IGLP = spec.resolved_iglp_mode()
    SCALAR_DMA_OFFSET = spec.scalar_dma_offset
    SCALAR_MASK_KEY = spec.scalar_mask_key
    LAZY_THRESHOLD = float(spec.lazy_rescale_threshold)
    gqa = Hq // Hkv
    stride_q_tok = Hq * D
    stride_k_tok = Hkv * D
    # DMA row packing (see default builder): 1 row/instr for D==128 (padded fast
    # path), else pack 128//D rows/instr into one contiguous LDS group, with K's
    # groups at a padded pitch and V's at the plain packed pitch.
    ROWS_PER_INSTR = (64 * _DMA_DWORDS * 2) // D
    RAGGED = spec.ragged
    # ragged: ceil both the KV tiles and the query-block count so the partial
    # last block/tile is covered (padded rows/keys are handled on-chip).
    n_ktiles = ((Skv + BN - 1) // BN) if RAGGED else (Skv // BN)
    n_per = BLOCK_M // BN
    NQB = ((Sq + BLOCK_M - 1) // BLOCK_M) if RAGGED else (Sq // BLOCK_M)
    W = NQB * Hq * B  # total work items
    SW = spec.sliding_window  # sliding-window length (0 = disabled)
    SWt = SW // BN  # window length in KV tiles
    RIGHT = spec.right_bound  # keys visible ahead of the diagonal (causal only)
    # See the default builder: rows with no visible key output zeros. WINDOW_EMPTY is
    # the shape-independent part; EMPTY_ROWS adds the baked Sq/Skv test and applies
    # only off the runtime-shape path.
    WINDOW_EMPTY = SW > 0 and not spec.varlen and not spec.emit_lse
    EMPTY_ROWS = WINDOW_EMPTY and Sq > Skv + SW - 1
    LAZY_RESCALE = spec.lazy_rescale
    use_sinks = spec.use_sinks
    WIDE_DMA = spec.wide_lds_dma
    # Without a sliding window the softmax scale is folded into the exp2
    # argument, as on the grid body: the row max is taken on unscaled scores
    # and each probability is exp2(fma(s, qk_scale, -m)), one VALU op per score
    # instead of a multiply and a subtract. The row sum is a pairwise <2 x f32>
    # tree. Same unbounded-score limitation as the grid body (see the KNOWN LIMITATION
    # note above _EMPTY_ROW_MAX_GRID).
    # The window phases keep scaling each score before the max.
    FOLD_SCALE = SW == 0
    # Without a window, at D128, the next tile's K load is issued right after
    # this tile's QK reads instead of at the end of the iteration (see
    # emit_loop_body).
    EARLY_K = SW == 0 and D == 128

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = WAVES * 64
    b.kernel.attrs["waves_per_eu"] = int(spec.waves_per_eu)
    # D128 only (measured; D64 regressed): one LDS alias scope per allocation,
    # so a read of one allocation does not wait for an in-flight DMA into the
    # other. V(j+1) can then stay in flight across QK(j+1) and the softmax
    # instead of being drained at the first K read.
    if D == 128:
        b.kernel.attrs["lds_alias_scopes"] = True

    q = b.param(
        "q_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    k = b.param(
        "k_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    v = b.param(
        "v_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    o = b.param(
        "o_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    scale = b.param("scale", F32)
    # Runtime shape (every persistent spec but ragged and the gqa_pair orders, as on
    # gfx942): the shape and head counts are kernargs right after scale, then one
    # magic/shift pair per work-decode divisor (spec.runtime_kernarg_fields). The
    # strides and GQA ratio are CTA-uniform values computed once. A baked spec
    # declares none of these and keeps its exact IR: each helper below returns the
    # compile-time constant for it, emitted in place at its use.
    RT = spec.runtime_shape
    if RT:
        rt = {f: b.param(f, I32) for f in spec.runtime_kernarg_fields}
        batch_p, seqlen_q_p, seqlen_kv_p = rt["batch"], rt["seqlen_q"], rt["seqlen_kv"]
        hq_p, hkv_p = rt["num_query_heads"], rt["num_kv_heads"]
        gqa_p = b.div(hq_p, hkv_p)
        stride_q_p = b.mul(hq_p, b.const_i32(D))
        stride_k_p = b.mul(hkv_p, b.const_i32(D))

    def _sq():
        return seqlen_q_p if RT else b.const_i32(Sq)

    def _skv():
        return seqlen_kv_p if RT else b.const_i32(Skv)

    def _hq_count():
        return hq_p if RT else b.const_i32(Hq)

    def _stride_q():
        return stride_q_p if RT else b.const_i32(stride_q_tok)

    def _stride_k():
        return stride_k_p if RT else b.const_i32(stride_k_tok)

    if use_sinks:
        sinks = b.param(
            "sink_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
        )
    PAGED_I64 = spec.paged and spec.use_i64_kv_addr
    block_tables = kv_lens = bt_stride = None
    if spec.paged:
        block_tables, kv_lens, bt_stride = declare_paged_params(b)
    if spec.emit_lse:
        lse = b.param(
            "lse_ptr",
            PtrType(F32, "global"),
            noalias=True,
            writeonly=True,
            align=4,
        )
    # The 12 stride params, last (see build_attention_dense). Only the specs
    # _reads_dense_strides admits address through them (always the runtime-shape body).
    stride_args = declare_dense_stride_params(b)
    STRIDED = _reads_dense_strides(spec)
    assert not STRIDED or RT, "the strided persistent body is the runtime-shape body"
    qk_scale = b.fmul(scale, b.const_f32(LOG2E))
    _exp2 = b.exp2_fast if spec.use_exp2_fast else b.exp2

    # ----- CTA-invariant scalar setup (paid ONCE per persistent CTA) -----
    tid = b.thread_id_x()
    wave = b.div(tid, b.const_i32(64))
    lane = b.mod(tid, b.const_i32(64))
    lane_m = b.mod(lane, b.const_i32(32))
    lane_h = b.div(lane, b.const_i32(32))
    d_base = b.mul(lane_h, b.const_i32(8))
    neg_inf = b.const_f32(-1e30)
    if use_sinks:
        rcp_ln2 = b.const_f32(LOG2E)
        one_f = b.const_f32(1.0)

    # The wide gfx950 layout stores 8 rows x 64 columns in each 520-element
    # slab line. Two dwordx4 DMA instructions per wave fill the D=128 halves.
    if WIDE_DMA:
        K_GROUP = 1
        K_D_RPT = D // 64
        K_N_RPT = BN // 8
        K_LINE_STRIDE = 64 * 8 + PAD  # 520 half elements
        V_D_RPT = D // 64
        V_N_RPT = BN // 8
        V_LINE_STRIDE = 64 * 8 + spec.lds_v_row_pad
        WIDE_LINE_PASSES = 8 // WAVES
        assert 8 % WAVES == 0
        K_lds = b.smem_alloc(
            dtype,
            [NBUF, K_D_RPT, K_N_RPT, K_LINE_STRIDE],
            name_hint="Klds",
        )
        V_lds = b.smem_alloc(
            dtype,
            [NBUF, V_D_RPT, V_N_RPT, V_LINE_STRIDE],
            name_hint="Vlds",
        )
        k_lane_grp = None
        k_sub_col = None
    # 1 row/instr => per-row padded pitch (bank-conflict fix); packed D<128 =>
    # pad between DMA row-GROUPS on K, unpadded on V (see the default builder).
    elif ROWS_PER_INSTR == 1:
        K_GROUP = 1
        K_ROWS_LDS = BN
        LDROW = D + PAD
    else:
        K_GROUP = ROWS_PER_INSTR
        K_ROWS_LDS = BN // K_GROUP
        LDROW = K_GROUP * D + spec.lds_k_group_pad
    if not WIDE_DMA:
        K_lds = b.smem_alloc(dtype, [NBUF, K_ROWS_LDS, LDROW], name_hint="Klds")
        if K_GROUP > 1:
            k_lane_grp = b.div(lane_m, b.const_i32(K_GROUP))
            k_sub_col = b.mul(b.mod(lane_m, b.const_i32(K_GROUP)), b.const_i32(D))
        else:
            k_lane_grp = None
            k_sub_col = None
    if not WIDE_DMA:
        VROW = (D + spec.lds_v_row_pad) if ROWS_PER_INSTR == 1 else D
        V_lds = b.smem_alloc(dtype, [NBUF, BN, VROW], name_hint="Vlds")

    if WIDE_DMA:
        K_BYTES_PER_BUF = K_D_RPT * K_N_RPT * K_LINE_STRIDE * 2
        K_GROUP_BYTES = K_LINE_STRIDE * 2
    else:
        K_BYTES_PER_BUF = K_ROWS_LDS * LDROW * 2
        K_GROUP_BYTES = LDROW * 2
    if WIDE_DMA:
        V_BYTES_PER_BUF = V_D_RPT * V_N_RPT * V_LINE_STRIDE * 2
        V_GROUP_BYTES = V_LINE_STRIDE * 2
    else:
        V_BYTES_PER_BUF = BN * VROW * 2
        # Not a padded pitch -- see the default builder: the DMA writes contiguous
        # rows, so padding V needs a pad-aware transposed read, not a wider stride.
        V_GROUP_BYTES = ROWS_PER_INSTR * VROW * 2
    ROWS_PER_WAVE = BN // WAVES
    assert BN % K_GROUP == 0 and ROWS_PER_WAVE % ROWS_PER_INSTR == 0, (
        f"K row-group split must divide evenly: BN={BN} K_GROUP={K_GROUP} "
        f"ROWS_PER_WAVE={ROWS_PER_WAVE} ROWS_PER_INSTR={ROWS_PER_INSTR}"
    )
    V_DMA_PASSES = (BN * D) // (WAVES * 64 * 8)
    LOOP_VMCNT = V_DMA_PASSES if spec.partial_vmcnt_prefetch else 0
    zero_soff = b.const_i32(0)
    K_lds_addr = b.smem_addr_of(K_lds)
    V_lds_addr = b.smem_addr_of(V_lds)
    if spec.paged:
        # Bounded by the page cache, as on the grid body: the num_kv_blocks kernarg
        # on the runtime-shape path, baked where the spec bakes the shape.
        if RT:
            page_bytes = paged_page_bytes_ir(
                b, spec.block_size, b.mul(stride_k_p, b.const_i32(2))
            )
            num_kv_blocks = rt["num_kv_blocks"]
        else:
            page_bytes = b.const_i32(paged_page_bytes(spec))
            num_kv_blocks = b.const_i32(spec.num_kv_blocks)
    if STRIDED:
        # Each tensor's own token stride. K and V get one buffer resource per (batch,
        # KV head) slab, rebuilt per work item inside the loop (only its 64-bit base
        # moves); the bound is the contract's one slab-bound function and does not
        # depend on the work item, so it is computed once per workgroup.
        s_q = stride_args["stride_q_token"]
        s_k = stride_args["stride_k_token"]
        s_v = stride_args["stride_v_token"]
        s_o = stride_args["stride_o_token"]
        k_slab_bytes = dense_slab_bytes(
            seqlen_kv_p, s_k, head_size=D, elem_bytes=DENSE_ELEM_BYTES, b=b
        )
        v_slab_bytes = dense_slab_bytes(
            seqlen_kv_p, s_v, head_size=D, elem_bytes=DENSE_ELEM_BYTES, b=b
        )
        k_rsrc = v_rsrc = None
    elif spec.paged:
        k_rsrc, v_rsrc, page_bounds = paged_kv_rsrcs(
            b, k, v, num_kv_blocks, page_bytes, PAGED_I64
        )
        # The scalar-DMA-offset rebase is the only reader, and it refuses paged.
        k_num_records = v_num_records = None
    elif RT:
        # num_records must track THIS launch's extent: one binary serves every shape.
        k_num_records = b.mul(
            b.mul(batch_p, seqlen_kv_p), b.mul(stride_k_p, b.const_i32(2))
        )
        k_rsrc = b.buffer_rsrc(k, k_num_records)
        v_num_records = b.mul(
            b.mul(batch_p, seqlen_kv_p), b.mul(stride_k_p, b.const_i32(2))
        )
        v_rsrc = b.buffer_rsrc(v, v_num_records)
    else:
        k_num_records = b.const_i32(B * Skv * Hkv * D * 2)
        k_rsrc = b.buffer_rsrc(k, k_num_records)
        v_num_records = b.const_i32(B * Skv * Hkv * D * 2)
        v_rsrc = b.buffer_rsrc(v, v_num_records)
    # ragged: bounds-checked Q load (OOB partial-block rows -> 0 register pad).
    q_rsrc = b.buffer_rsrc(q, b.const_i32(B * Sq * Hq * D * 2)) if RAGGED else None
    # Unused, but the lowering keeps dead ops, so dropping it moves every golden.
    b.zext(b.to_sgpr_u32(b.mul(wave, b.const_i32(64 * 16))), I64)
    # The wide DMA's LDS line index is wave-uniform: keep it in an SGPR so each
    # tile's LDS destination is scalar math instead of VGPR math + readfirstlane.
    wave_s = b.to_sgpr_u32(wave) if WIDE_DMA else None
    if STRIDED:
        # Lane parts of the K/V tile loads. They do not depend on the work item or the
        # KV tile, so they are computed once per workgroup and stay loop-invariant.
        if WIDE_DMA:
            kv_lane_k, kv_lane_v = _dense_kv_lane_offsets_wide(
                b, s_k, s_v, lane=lane, wave_s=wave_s
            )
        elif SCALAR_DMA_OFFSET:
            # Within the wave's rows: the wave's rows go into each DMA's descriptor.
            kv_lane_k, kv_lane_v = _dense_kv_lane_voffsets_in_wave(
                b, s_k, s_v, lane=lane, rows_per_instr=ROWS_PER_INSTR, head_size=D
            )
        else:
            kv_lane_k, kv_lane_v = _dense_kv_lane_offsets(
                b,
                s_k,
                s_v,
                lane=lane,
                wave=wave,
                rows_per_wave=ROWS_PER_WAVE,
                rows_per_instr=ROWS_PER_INSTR,
                head_size=D,
            )

    if RT:
        # Work count and KV trip count from the params, once per CTA. Ragged is never
        # runtime-shape, so Sq % BLOCK_M == 0 and Skv % BN == 0: both divides are exact
        # and strength-reduce (the divisors are compile-time constants).
        nqb_p = b.div(seqlen_q_p, b.const_i32(BLOCK_M))
        w_p = b.mul(b.mul(nqb_p, hq_p), batch_p)
        n_ktiles_p = b.div(seqlen_kv_p, b.const_i32(BN))
        # The decodes divide by runtime B / Hq / gqa / NQB through the host-computed
        # fast-division pairs, so the grid-stride loop has no software division.
        work_shape = DecodeShape(
            b,
            spec,
            {
                "batch": batch_p,
                "seqlen_q": seqlen_q_p,
                "seqlen_kv": seqlen_kv_p,
                "num_query_heads": hq_p,
                "num_kv_heads": hkv_p,
                "gqa": gqa_p,
                "nqb": nqb_p,
                "w": w_p,
            },
            fastdiv=make_fastdiv(b, rt),
        )

    def _n_ktiles():
        return n_ktiles_p if RT else b.const_i32(n_ktiles)

    def _decode_shape():
        return work_shape if RT else DecodeShape(b, spec)

    # ----- persistent grid-stride loop over the flattened work-item space -----
    cta_id = b.block_id_x()
    outer = b.scf_for(
        cta_id, w_p if RT else b.const_i32(W), b.const_i32(NP), iv_name="wi"
    )
    with outer as wi:
        # Cross-work-item LDS reuse safety: drain the previous item's trailing DMA
        # and barrier so all waves finished the previous epilogue reads before we
        # reissue into the shared K/V buffers.
        b.s_waitcnt(vmcnt=0)
        b.s_barrier_bare()

        qb, hq, bt, hkv = PERSIST_DECODES[spec.resolved_persist_decode].emit_decode(
            _decode_shape(), wi
        )
        if hkv is None:
            # The kv head where the decode has it as a digit, else hq // gqa (through
            # the gqa fast-division pair on the runtime path).
            hkv = work_shape.div(hq, "gqa") if RT else b.div(hq, b.const_i32(gqa))

        q_tok0 = b.add(b.mul(qb, b.const_i32(BLOCK_M)), b.mul(wave, b.const_i32(32)))
        if STRIDED:
            # This work item's slabs: Q from its slab with its own token stride, K and V
            # buffer resources over their slabs (O's slab is rebuilt in the epilogue from
            # the re-decoded (batch, head), as the packed form does for its O base).
            q_slab = emit_dense_slab_ptr(b, stride_args, q, bt, hq, "q")
            k_slab = emit_dense_slab_ptr(b, stride_args, k, bt, hkv, "k")
            if not SCALAR_DMA_OFFSET:
                k_rsrc = b.buffer_rsrc(k_slab, k_slab_bytes)
            v_slab = emit_dense_slab_ptr(b, stride_args, v, bt, hkv, "v")
            if not SCALAR_DMA_OFFSET:
                v_rsrc = b.buffer_rsrc(v_slab, v_slab_bytes)
            # Everything that does not depend on the work item stays in the lane offset
            # (the loop-invariant part LLVM would otherwise hoist as one VGPR pair per
            # access); the query tile start is the one scalar term.
            q_lane = _dense_row_offset(
                b, s_q, lane_m, qb=qb, block_m=BLOCK_M, wave=wave
            )
            q_packs = [
                b.global_load_vN(
                    q_slab,
                    b.add(q_lane, b.add(b.const_i32(ks * 16), d_base)),
                    dtype,
                    8,
                    align=16,
                )
                for ks in range(K_STEPS)
            ]
        else:
            q_base = b.add(
                b.mul(b.mul(bt, _sq()), _stride_q()),
                b.mul(hq, b.const_i32(D)),
            )
            if spec.paged:
                # The block table places the sequence's keys, so no batch term. Set
                # up per work item: the sequence (bt) can change between items.
                k_base = b.mul(hkv, b.const_i32(D))
                _pg_seq_base, _pg_n_pages, _ = paged_seq_setup(
                    b, bt, kv_lens, bt_stride, spec.block_size
                )
            else:
                k_base = b.add(
                    b.mul(b.mul(bt, _skv()), _stride_k()),
                    b.mul(hkv, b.const_i32(D)),
                )

            q_tok = b.add(q_tok0, lane_m)
            q_packs = []
            for ks in range(K_STEPS):
                col = b.add(b.const_i32(ks * 16), d_base)
                addr = b.add(b.add(q_base, b.mul(q_tok, _stride_q())), col)
                if RAGGED:
                    raw = b.buffer_load_vN(
                        q_rsrc, b.mul(addr, b.const_i32(2)), b.const_i32(0), dtype, 8
                    )
                else:
                    raw = b.global_load_vN(q, addr, dtype, 8, align=16)
                q_packs.append(raw)

        def _async_load(
            rsrc,
            lds_base,
            buf_val,
            tile_key0,
            bytes_per_buf,
            group_bytes,
            base_ptr=None,
            num_records=None,
        ):
            """Async DMA one K/V tile (see default builder ``_async_load``).
            ROWS_PER_INSTR==1 (D==128): incremental one-instr-per-padded-row fast
            path (byte-identical), where a group IS a row.
            ROWS_PER_INSTR>1 (D<128): pack rows per instr into one contiguous
            group placed at ``group_bytes`` stride (K carries the inter-group pad,
            V's stride is the plain unpadded ROWS_PER_INSTR*D pitch)."""
            buf_off = b.mul(b.zext(buf_val, I64), b.const_i64(bytes_per_buf))

            def _kv_row(gkey):
                return gkey

            if spec.paged:
                # A wave's rows sit in one page (spec paged validation), so one
                # block-table lookup per wave and tile, as on the grid body.
                wave_key0 = b.add(tile_key0, b.mul(wave, b.const_i32(ROWS_PER_WAVE)))
                rsrc, _kv_row = paged_wave_view(
                    b,
                    base_ptr,
                    rsrc,
                    block_tables,
                    _pg_seq_base,
                    _pg_n_pages,
                    wave_key0,
                    spec.block_size,
                    page_bounds,
                )

            if ROWS_PER_INSTR == 1:
                lane_pos = _narrow_dma_lane_position(
                    b, lane, head_size=D, rows_per_instr=ROWS_PER_INSTR
                )
                if spec.paged:
                    # The wave's rows are consecutive rows of one page: the first
                    # row's cache row is wave-uniform (readfirstlane keeps it
                    # scalar, as on the runtime path below), the lane part is the
                    # column alone.
                    gcol = lane_pos.column()
                    row_lds_off = b.add(
                        buf_off,
                        b.zext(
                            b.mul(
                                b.mul(wave, b.const_i32(ROWS_PER_WAVE)),
                                b.const_i32(group_bytes),
                            ),
                            I64,
                        ),
                    )
                    row_u = b.to_sgpr_u32(
                        b.add(k_base, b.mul(_kv_row(wave_key0), _stride_k()))
                    )
                    for r in range(ROWS_PER_WAVE):
                        row_base = b.smem_ptr_add(lds_base, row_lds_off)
                        voff = b.add(gcol, row_u)
                        b.async_buffer_load_lds_addr(
                            rsrc,
                            row_base,
                            b.mul(voff, b.const_i32(2)),
                            zero_soff,
                            _DMA_DWORDS,
                        )
                        if r + 1 < ROWS_PER_WAVE:
                            row_lds_off = b.add(row_lds_off, b.const_i64(group_bytes))
                            row_u = b.to_sgpr_u32(b.add(row_u, _stride_k()))
                elif SCALAR_DMA_OFFSET:
                    _wave_s = b.to_sgpr_u32(wave)
                    voff_bytes = b.mul(lane_pos.column(), b.const_i32(2))
                    wave_row0 = b.mul(_wave_s, b.const_i32(ROWS_PER_WAVE))
                    stride_bytes = b.mul(_stride_k(), b.const_i32(2))
                    soff_base = b.add(
                        b.mul(k_base, b.const_i32(2)),
                        b.mul(b.add(tile_key0, wave_row0), stride_bytes),
                    )
                    _rebased_dmas(
                        b,
                        n_issue=ROWS_PER_WAVE,
                        lds_destination_of_issue=_lds_group_destination(
                            b, lds_base, buf_off, wave_row0, group_bytes
                        ),
                        base_ptr=base_ptr,
                        num_records=num_records,
                        first_byte=soff_base,
                        issue_bytes=stride_bytes,
                        lane_voffset=voff_bytes,
                        zero_soffset=zero_soff,
                        dwords=_DMA_DWORDS,
                    )
                else:
                    row0 = b.mul(wave, b.const_i32(ROWS_PER_WAVE))
                    row_lds_off = b.add(
                        buf_off, b.zext(b.mul(row0, b.const_i32(group_bytes)), I64)
                    )
                    gcol = lane_pos.column()
                    if RT:
                        # Runtime stride: the per-row step is no longer an immediate, and
                        # LLVM would hoist each row's loop-invariant lane offset out of the
                        # KV loop as its own VGPR, spilling the D128 causal body. So the
                        # lane part (one VGPR) is kept apart from the wave-uniform row part,
                        # which goes through readfirstlane to stay opaque to reassociation.
                        # Exact: k_base (from the work index) and tile_key0 (from the KV
                        # loop index) are uniform; row0 stays in the lane part.
                        lane_off = b.add(b.mul(row0, _stride_k()), gcol)
                        row_u = b.to_sgpr_u32(
                            b.add(k_base, b.mul(tile_key0, _stride_k()))
                        )
                        for r in range(ROWS_PER_WAVE):
                            row_base = b.smem_ptr_add(lds_base, row_lds_off)
                            voff = b.add(lane_off, row_u)
                            b.async_buffer_load_lds_addr(
                                rsrc,
                                row_base,
                                b.mul(voff, b.const_i32(2)),
                                zero_soff,
                                _DMA_DWORDS,
                            )
                            if r + 1 < ROWS_PER_WAVE:
                                row_lds_off = b.add(
                                    row_lds_off, b.const_i64(group_bytes)
                                )
                                row_u = b.to_sgpr_u32(b.add(row_u, _stride_k()))
                    else:
                        voff = b.add(
                            b.add(
                                k_base,
                                b.mul(b.add(tile_key0, row0), _stride_k()),
                            ),
                            gcol,
                        )
                        for r in range(ROWS_PER_WAVE):
                            row_base = b.smem_ptr_add(lds_base, row_lds_off)
                            b.async_buffer_load_lds_addr(
                                rsrc,
                                row_base,
                                b.mul(voff, b.const_i32(2)),
                                zero_soff,
                                _DMA_DWORDS,
                            )
                            if r + 1 < ROWS_PER_WAVE:
                                row_lds_off = b.add(
                                    row_lds_off, b.const_i64(group_bytes)
                                )
                                voff = b.add(voff, _stride_k())
            else:
                lane_pos = _narrow_dma_lane_position(
                    b, lane, head_size=D, rows_per_instr=ROWS_PER_INSTR
                )
                sub_row = lane_pos.row()
                col = lane_pos.column()
                groups_per_wave = ROWS_PER_WAVE // ROWS_PER_INSTR
                if SCALAR_DMA_OFFSET:
                    _wave_s = b.to_sgpr_u32(wave)
                    voff_bytes = b.mul(
                        b.add(b.mul(sub_row, _stride_k()), col), b.const_i32(2)
                    )
                    wave_row0 = b.mul(_wave_s, b.const_i32(ROWS_PER_WAVE))
                    wave_grp0 = b.mul(_wave_s, b.const_i32(groups_per_wave))
                    stride_bytes = b.mul(_stride_k(), b.const_i32(2))
                    grp_stride_bytes = b.mul(stride_bytes, b.const_i32(ROWS_PER_INSTR))
                    soff_base = b.add(
                        b.mul(k_base, b.const_i32(2)),
                        b.mul(b.add(tile_key0, wave_row0), stride_bytes),
                    )
                    _rebased_dmas(
                        b,
                        n_issue=groups_per_wave,
                        lds_destination_of_issue=_lds_group_destination(
                            b, lds_base, buf_off, wave_grp0, group_bytes
                        ),
                        base_ptr=base_ptr,
                        num_records=num_records,
                        first_byte=soff_base,
                        issue_bytes=grp_stride_bytes,
                        lane_voffset=voff_bytes,
                        zero_soffset=zero_soff,
                        dwords=_DMA_DWORDS,
                    )
                else:
                    for it in range(groups_per_wave):
                        row0 = b.add(
                            b.mul(wave, b.const_i32(ROWS_PER_WAVE)),
                            b.const_i32(it * ROWS_PER_INSTR),
                        )
                        grp = b.add(
                            b.mul(wave, b.const_i32(groups_per_wave)), b.const_i32(it)
                        )
                        row_lds_off = b.add(
                            buf_off, b.zext(b.mul(grp, b.const_i32(group_bytes)), I64)
                        )
                        row_base = b.smem_ptr_add(lds_base, row_lds_off)
                        gkey = _kv_row(b.add(b.add(tile_key0, row0), sub_row))
                        voff = b.add(b.add(k_base, b.mul(gkey, _stride_k())), col)
                        b.async_buffer_load_lds_addr(
                            rsrc,
                            row_base,
                            b.mul(voff, b.const_i32(2)),
                            zero_soff,
                            _DMA_DWORDS,
                        )

        def _wide_tile(src, rsrc, tile_key0):
            """``(rsrc, row0)``: the resource and cache row of the tile's first key.
            Paged: the whole tile sits in one page (spec), so one block-table
            lookup per tile serves every wave; the i64 form addresses rows
            within the page's own resource."""
            if spec.paged:
                rsrc, row_of = paged_wave_view(
                    b,
                    src,
                    rsrc,
                    block_tables,
                    _pg_seq_base,
                    _pg_n_pages,
                    tile_key0,
                    spec.block_size,
                    page_bounds,
                )
                return rsrc, row_of(tile_key0)
            return rsrc, tile_key0

        def _wide_src(row, tile_key0, lane_pos, line_id, row0=None):
            """Element offset of a wide-DMA lane's first K/V element. On the runtime
            path the wave-uniform part goes through readfirstlane, as in
            ``_async_load``, so the lane part stays one VGPR. Paged passes the
            tile's first cache row as ``row0``; the in-tile row stays lane-local."""
            if RT or row0 is not None:
                lane_part = b.add(
                    b.mul(b.add(lane_pos.row(), line_id), _stride_k()),
                    lane_pos.column(),
                )
                key0 = tile_key0 if row0 is None else row0
                return b.add(
                    lane_part,
                    b.to_sgpr_u32(b.add(k_base, b.mul(key0, _stride_k()))),
                )
            return b.add(b.add(k_base, b.mul(row, _stride_k())), lane_pos.column())

        def _async_load_k_wide(lds_base, buf_val, tile_key0):
            """Two 128-bit-per-lane DMAs fill one slab-padded K tile per wave."""
            buf_off = b.mul(
                b.zext(buf_val, I64),
                b.const_i64(K_BYTES_PER_BUF),
            )
            lane_pos = _wide_dma_lane_position(b, lane)
            rsrc, row0 = _wide_tile(k, k_rsrc, tile_key0)
            row0 = row0 if spec.paged else None
            for n_pass in range(WIDE_LINE_PASSES):
                line_id = b.add(wave_s, b.const_i32(n_pass * WAVES))
                krow = b.add(tile_key0, b.add(lane_pos.row(), line_id))
                src_base = _wide_src(krow, tile_key0, lane_pos, line_id, row0)
                for d_rpt in range(K_D_RPT):
                    line = b.add(
                        b.mul(line_id, b.const_i32(K_LINE_STRIDE * 2)),
                        b.const_i32(d_rpt * K_N_RPT * K_LINE_STRIDE * 2),
                    )
                    row_base = b.smem_ptr_add(
                        lds_base,
                        b.add(buf_off, b.zext(line, I64)),
                    )
                    voff = b.add(src_base, b.const_i32(d_rpt * 64))
                    b.async_buffer_load_lds_addr(
                        rsrc,
                        row_base,
                        b.mul(voff, b.const_i32(2)),
                        zero_soff,
                        _WIDE_DMA_DWORDS,
                    )

        def _async_load_v_wide(lds_base, buf_val, tile_key0):
            """Two 128-bit-per-lane DMAs fill one slab-padded V tile per wave."""
            buf_off = b.mul(
                b.zext(buf_val, I64),
                b.const_i64(V_BYTES_PER_BUF),
            )
            lane_pos = _wide_dma_lane_position(b, lane)
            rsrc, row0 = _wide_tile(v, v_rsrc, tile_key0)
            row0 = row0 if spec.paged else None
            for n_pass in range(WIDE_LINE_PASSES):
                line_id = b.add(wave_s, b.const_i32(n_pass * WAVES))
                vrow = b.add(tile_key0, b.add(lane_pos.row(), line_id))
                src_base = _wide_src(vrow, tile_key0, lane_pos, line_id, row0)
                for d_rpt in range(V_D_RPT):
                    line = b.add(
                        b.mul(line_id, b.const_i32(V_LINE_STRIDE * 2)),
                        b.const_i32(d_rpt * V_N_RPT * V_LINE_STRIDE * 2),
                    )
                    row_base = b.smem_ptr_add(
                        lds_base,
                        b.add(buf_off, b.zext(line, I64)),
                    )
                    voff = b.add(src_base, b.const_i32(d_rpt * 64))
                    b.async_buffer_load_lds_addr(
                        rsrc,
                        row_base,
                        b.mul(voff, b.const_i32(2)),
                        zero_soff,
                        _WIDE_DMA_DWORDS,
                    )

        def _async_load_strided(
            rsrc,
            lds_base,
            buf_val,
            tile_key0,
            bytes_per_buf,
            group_bytes,
            s_tok,
            lane_part,
            slab,
            slab_bytes,
        ):
            """Strided form of ``_async_load``: the same LDS destinations, slab-relative
            global offsets with the tensor's own token stride ``s_tok``. The vector
            offset is the workgroup-invariant lane part (the wave's first row
            included) plus the wave-uniform row term, which goes through a scalar
            register and steps by one DMA issue's rows per issue. Under
            ``scalar_dma_offset`` the lane part is the lane's voffset (bytes) within
            the wave's rows, and the wave-uniform row term rebases each DMA's descriptor
            over ``slab`` instead (:func:`_strided_rebased_dmas`).

            Without ``scalar_dma_offset`` the LDS destination keeps the per-row
            VGPR form of the packed body (a VGPR wave index, so M0 needs a
            readfirstlane per DMA), not the scalar destination of the grid body's
            loader. That was a choice of scope when this body learned the strides,
            not a measured one. How the persistent family (this body and the
            wide-DMA one) does against the speed bar without it is recorded in the
            launch-time strides case study, section 7.1, not here. With
            ``scalar_dma_offset`` it is the scalar destination of the packed
            scalar-offset loader, built from the SGPR wave index, not timed here."""
            buf_off = b.mul(b.zext(buf_val, I64), b.const_i64(bytes_per_buf))
            if ROWS_PER_INSTR == 1:
                n_issue, step = ROWS_PER_WAVE, 1
            else:
                n_issue, step = ROWS_PER_WAVE // ROWS_PER_INSTR, ROWS_PER_INSTR
            if SCALAR_DMA_OFFSET:
                # The wave's rows and LDS groups from the SGPR wave index, as the
                # packed scalar-offset loader forms them: the LDS destination is a
                # scalar too, so the issues hold no per-row VGPR.
                _wave_s = b.to_sgpr_u32(wave)
                wave_row0 = b.mul(_wave_s, b.const_i32(ROWS_PER_WAVE))
                wave_grp0 = (
                    wave_row0
                    if ROWS_PER_INSTR == 1
                    else b.mul(_wave_s, b.const_i32(n_issue))
                )
                _strided_rebased_dmas(
                    b,
                    n_issue=n_issue,
                    lds_destination_of_issue=_lds_group_destination(
                        b, lds_base, buf_off, wave_grp0, group_bytes
                    ),
                    slab=slab,
                    slab_bytes=slab_bytes,
                    token_stride=s_tok,
                    first_row=b.add(tile_key0, wave_row0),
                    rows_per_issue=step,
                    lane_voffset=lane_part,
                    zero_soffset=zero_soff,
                    dwords=_DMA_DWORDS,
                )
                return
            if ROWS_PER_INSTR == 1:
                row0 = b.mul(wave, b.const_i32(ROWS_PER_WAVE))
                row_lds_off = b.add(
                    buf_off, b.zext(b.mul(row0, b.const_i32(group_bytes)), I64)
                )
            row_u = b.to_sgpr_u32(b.mul(tile_key0, s_tok))
            step_elems = s_tok if step == 1 else b.mul(s_tok, b.const_i32(step))
            for it in range(n_issue):
                last = it + 1 == n_issue
                if ROWS_PER_INSTR == 1:
                    row_base = b.smem_ptr_add(lds_base, row_lds_off)
                else:
                    grp = b.add(b.mul(wave, b.const_i32(n_issue)), b.const_i32(it))
                    row_base = b.smem_ptr_add(
                        lds_base,
                        b.add(
                            buf_off, b.zext(b.mul(grp, b.const_i32(group_bytes)), I64)
                        ),
                    )
                voff = b.add(lane_part, row_u)
                b.async_buffer_load_lds_addr(
                    rsrc, row_base, b.mul(voff, b.const_i32(2)), zero_soff, _DMA_DWORDS
                )
                if not last:
                    row_u = b.to_sgpr_u32(b.add(row_u, step_elems))
                    if ROWS_PER_INSTR == 1:
                        row_lds_off = b.add(row_lds_off, b.const_i64(group_bytes))

        def _async_load_wide_strided(
            rsrc,
            lds_base,
            buf_val,
            tile_key0,
            bytes_per_buf,
            line_stride,
            d_rpt_n,
            n_rpt,
            s_tok,
            lane_part,
        ):
            """Strided form of the wide-DMA tile load: the same LDS lines, slab-relative
            global offsets with the tensor's own token stride. The vector offset is the
            workgroup-invariant lane part (the lane's row in its 8-row line, the wave's
            line and the lane's column) plus the tile and pass row term through a
            scalar register, plus 64 columns per repeat."""
            buf_off = b.mul(b.zext(buf_val, I64), b.const_i64(bytes_per_buf))
            for n_pass in range(WIDE_LINE_PASSES):
                line_id = b.add(wave_s, b.const_i32(n_pass * WAVES))
                src = b.add(
                    lane_part,
                    b.to_sgpr_u32(
                        b.mul(b.add(tile_key0, b.const_i32(n_pass * WAVES)), s_tok)
                    ),
                )
                for d_rpt in range(d_rpt_n):
                    line = b.add(
                        b.mul(line_id, b.const_i32(line_stride * 2)),
                        b.const_i32(d_rpt * n_rpt * line_stride * 2),
                    )
                    row_base = b.smem_ptr_add(
                        lds_base, b.add(buf_off, b.zext(line, I64))
                    )
                    voff = b.add(src, b.const_i32(d_rpt * 64))
                    b.async_buffer_load_lds_addr(
                        rsrc,
                        row_base,
                        b.mul(voff, b.const_i32(2)),
                        zero_soff,
                        _WIDE_DMA_DWORDS,
                    )

        def async_load_k(lds_base, buf_val, tile_key0):
            if STRIDED and WIDE_DMA:
                _async_load_wide_strided(
                    k_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    K_BYTES_PER_BUF,
                    K_LINE_STRIDE,
                    K_D_RPT,
                    K_N_RPT,
                    s_k,
                    kv_lane_k,
                )
            elif STRIDED:
                _async_load_strided(
                    k_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    K_BYTES_PER_BUF,
                    K_GROUP_BYTES,
                    s_k,
                    kv_lane_k,
                    k_slab,
                    k_slab_bytes,
                )
            elif WIDE_DMA:
                _async_load_k_wide(lds_base, buf_val, tile_key0)
            else:
                _async_load(
                    k_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    K_BYTES_PER_BUF,
                    K_GROUP_BYTES,
                    k,
                    k_num_records,
                )

        def async_load_v(lds_base, buf_val, tile_key0):
            if STRIDED and WIDE_DMA:
                _async_load_wide_strided(
                    v_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    V_BYTES_PER_BUF,
                    V_LINE_STRIDE,
                    V_D_RPT,
                    V_N_RPT,
                    s_v,
                    kv_lane_v,
                )
            elif STRIDED:
                _async_load_strided(
                    v_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    V_BYTES_PER_BUF,
                    V_GROUP_BYTES,
                    s_v,
                    kv_lane_v,
                    v_slab,
                    v_slab_bytes,
                )
            elif WIDE_DMA:
                _async_load_v_wide(lds_base, buf_val, tile_key0)
            else:
                _async_load(
                    v_rsrc,
                    lds_base,
                    buf_val,
                    tile_key0,
                    V_BYTES_PER_BUF,
                    V_GROUP_BYTES,
                    v,
                    v_num_records,
                )

        def load_tile(buf_val, tile_idx):
            tk0 = b.mul(tile_idx, b.const_i32(BN))
            async_load_k(K_lds_addr, buf_val, tk0)
            async_load_v(V_lds_addr, buf_val, tk0)

        def do_qk(kbuf):
            s_reg = []
            for nsub in range(N_SUB):
                acc = b.zero_vec_f32(16)
                if WIDE_DMA:
                    kline = b.mod(lane_m, b.const_i32(8))
                    kelem_base = b.add(
                        b.add(
                            b.mul(b.div(lane_m, b.const_i32(8)), b.const_i32(64)),
                            b.mul(lane_h, b.const_i32(8)),
                        ),
                        b.const_i32(nsub * 256),
                    )
                elif K_GROUP == 1:
                    krow = b.add(b.const_i32(nsub * 32), lane_m)
                else:
                    krow = b.add(b.const_i32(nsub * (32 // K_GROUP)), k_lane_grp)
                for ks in range(K_STEPS):
                    if WIDE_DMA:
                        kelem = b.add(
                            kelem_base,
                            b.const_i32((ks % 4) * 16),
                        )
                        k_pack = b.smem_load_vN(
                            K_lds,
                            kbuf,
                            b.const_i32(ks // 4),
                            kline,
                            kelem,
                            dtype=dtype,
                            n=8,
                        )
                    else:
                        col = b.add(b.const_i32(ks * 16), d_base)
                        if K_GROUP > 1:
                            col = b.add(k_sub_col, col)
                        k_pack = b.smem_load_vN(
                            K_lds, kbuf, krow, col, dtype=dtype, n=8
                        )
                    acc = mfma_32x32x16_for_dtype(b, dtype, k_pack, q_packs[ks], acc)
                if FOLD_SCALE:
                    s_reg.append([b.vec_extract(acc, i) for i in range(16)])
                else:
                    s_reg.append(
                        [b.fmul(b.vec_extract(acc, i), qk_scale) for i in range(16)]
                    )
            return s_reg

        def do_mask(s_reg, tile_idx, lower=False, upper=True):
            if not causal and not lower:
                return
            tile_key0 = b.mul(tile_idx, b.const_i32(BN))
            query_tok = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
            if SCALAR_MASK_KEY:
                lane_row_off = _mfma_32x32_c_row(b, lane, 0)
                win_lo = (
                    b.sub(b.sub(query_tok, b.const_i32(SW)), lane_row_off)
                    if lower
                    else None
                )
                up_tok = (
                    b.sub(
                        b.add(query_tok, b.const_i32(RIGHT)) if RIGHT else query_tok,
                        lane_row_off,
                    )
                    if (upper and causal)
                    else None
                )
                for nsub in range(N_SUB):
                    for i in range(16):
                        elem_off = _mfma_32x32_c_row_elem_offset(i)
                        ktok_s = b.add(tile_key0, b.const_i32(nsub * 32 + elem_off))
                        if upper and causal:
                            s_reg[nsub][i] = b.select(
                                b.cmp_le(ktok_s, up_tok), s_reg[nsub][i], neg_inf
                            )
                        if lower:
                            s_reg[nsub][i] = b.select(
                                b.cmp_gt(ktok_s, win_lo), s_reg[nsub][i], neg_inf
                            )
                return
            win_lo = b.sub(query_tok, b.const_i32(SW)) if lower else None
            up_tok = b.add(query_tok, b.const_i32(RIGHT)) if RIGHT else query_tok
            for nsub in range(N_SUB):
                sub_base = b.add(tile_key0, b.const_i32(nsub * 32))
                for i in range(16):
                    ktok = b.add(sub_base, _mfma_32x32_c_row(b, lane, i))
                    if upper and causal:
                        s_reg[nsub][i] = b.select(
                            b.cmp_le(ktok, up_tok), s_reg[nsub][i], neg_inf
                        )
                    if lower:
                        s_reg[nsub][i] = b.select(
                            b.cmp_gt(ktok, win_lo), s_reg[nsub][i], neg_inf
                        )

        def do_kbound_mask(s_reg, tile_idx):
            """ragged non-causal: -inf the padded keys (ktok >= seqlen_kv) of the
            partial last KV tile. Causal drops them for free unless
            seqlen_q > seqlen_kv (top-left)."""
            tile_key0 = b.mul(tile_idx, b.const_i32(BN))
            if SCALAR_MASK_KEY:
                skv_thresh = b.sub(b.const_i32(Skv), _mfma_32x32_c_row(b, lane, 0))
                for nsub in range(N_SUB):
                    for i in range(16):
                        elem_off = _mfma_32x32_c_row_elem_offset(i)
                        ktok_s = b.add(tile_key0, b.const_i32(nsub * 32 + elem_off))
                        s_reg[nsub][i] = b.select(
                            b.cmp_lt(ktok_s, skv_thresh), s_reg[nsub][i], neg_inf
                        )
                return
            for nsub in range(N_SUB):
                sub_base = b.add(tile_key0, b.const_i32(nsub * 32))
                for i in range(16):
                    ktok = b.add(sub_base, _mfma_32x32_c_row(b, lane, i))
                    s_reg[nsub][i] = b.select(
                        b.cmp_lt(ktok, b.const_i32(Skv)), s_reg[nsub][i], neg_inf
                    )

        # The window loops below never mask it: ragged + sliding_window is rejected by
        # the spec, so they cannot see a partial last KV tile.
        RAG_KBOUND = RAGGED and (Skv % BN != 0) and ((not causal) or Sq + RIGHT > Skv)

        def half_reduce(x, op):
            """op(x, x of lane ^ 32). With the folded scale this is one
            v_permlane32_swap instead of an LDS ds_bpermute round trip."""
            if not FOLD_SCALE:
                return op(x, b.warp_shuffle_xor(x, 32))
            lo, hi = b.permlane32_swap(b.bitcast(x, I32), b.bitcast(x, I32))
            return op(b.bitcast(lo, F32), b.bitcast(hi, F32))

        def softmax_max(s_reg, m_i):
            local_max = neg_inf
            for nsub in range(N_SUB):
                for i in range(16):
                    local_max = b.fmax(local_max, s_reg[nsub][i])
            tile_max = half_reduce(local_max, b.fmax)
            if FOLD_SCALE:
                # Max of the unscaled scores; scale > 0, so scaling it gives the
                # max of the scaled scores up to one rounding.
                tile_max = b.fmul(tile_max, qk_scale)
            if LAZY_RESCALE:
                # Lazy max, per row: a row re-anchors only when its own tile_max
                # exceeds its running max by > threshold, else keeps m_i (rows
                # stay independent of the wave's other rows). The wave skips the
                # O/l rescale when every row keeps its max.
                m_diff = b.fsub(tile_max, m_i)
                within = b.fcmp("ole", m_diff, b.const_f32(LAZY_THRESHOLD))
                below_i32 = b.select(within, b.const_i32(1), b.const_i32(0))
                skip = b.cmp_ne(b.wave_all(below_i32), b.const_i32(0))
                m_new = b.select(within, m_i, b.fmax(m_i, tile_max))
            else:
                within = skip = None
                m_new = b.fmax(m_i, tile_max)
            alpha = _exp2(b.fsub(m_i, m_new))
            if within is not None:
                # Exactly 1 for a row that kept its max, so the wave's rescale
                # leaves it unchanged.
                alpha = b.select(within, b.const_f32(1.0), alpha)
            return m_new, alpha, skip

        def exp_arg(s_val, m_new, neg_m):
            if FOLD_SCALE:
                return b.fma(s_val, qk_scale, neg_m)
            return b.fsub(s_val, m_new)

        def row_sum(p):
            if not FOLD_SCALE:
                l_local = b.const_f32(0.0)
                for nsub in range(N_SUB):
                    for i in range(16):
                        l_local = b.fadd(l_local, p[nsub][i])
                return l_local
            # Pairwise tree over <2 x f32> lanes (v_pk_add_f32).
            vals = [p[nsub][i] for nsub in range(N_SUB) for i in range(16)]
            pairs = [
                b.vec_pack([vals[2 * k], vals[2 * k + 1]], F32)
                for k in range(len(vals) // 2)
            ]
            while len(pairs) > 1:
                pairs = [
                    b.fadd(pairs[2 * k], pairs[2 * k + 1])
                    for k in range(len(pairs) // 2)
                ]
            return b.fadd(b.vec_extract(pairs[0], 0), b.vec_extract(pairs[0], 1))

        def softmax_stats(s_reg, m_i, l_i=None):
            m_new, alpha, _skip = softmax_max(s_reg, m_i)
            neg_m = b.fneg(m_new) if FOLD_SCALE else None
            p = [
                [_exp2(exp_arg(s_reg[nsub][i], m_new, neg_m)) for i in range(16)]
                for nsub in range(N_SUB)
            ]
            l_tile = half_reduce(row_sum(p), b.fadd)
            if use_sinks:
                # Rescale l_i by alpha: when m_new > m_i, multiply by alpha to change
                # the sink's contribution from exp(sink - m_i) to exp(sink - m_new).
                l_tile = b.fadd(l_tile, b.fmul(l_i, alpha))
            return m_new, alpha, p, l_tile

        def relayout_p(p):
            packs = []
            for kk_step in range(KK_STEPS):
                elems = []
                for kk in range(8):
                    local_in_group = kk % 4
                    band = kk // 4
                    key_idx = kk_step * 16 + band * 8 + local_in_group
                    p_tile = key_idx // 32
                    row_static = key_idx % 32
                    preg = (row_static // 8) * 4 + (row_static % 4)
                    elems.append(b.cast_f32_to(p[p_tile][preg], dtype))
                packs.append(b.vec_pack(elems, dtype))
            return packs

        if WIDE_DMA:
            vline = b.add(
                b.mul(lane_h, b.const_i32(4)),
                b.div(b.mod(lane, b.const_i32(16)), b.const_i32(4)),
            )
            velem_lane = b.add(
                b.mul(
                    b.mod(b.div(lane, b.const_i32(16)), b.const_i32(2)),
                    b.const_i32(16),
                ),
                b.mul(b.mod(lane, b.const_i32(4)), b.const_i32(4)),
            )

        def read_v(dt, kk_step, vbuf):
            if WIDE_DMA:
                velem = b.add(
                    velem_lane,
                    b.const_i32((dt % 2) * 32 + kk_step * 128),
                )
                a0 = b.ds_read_tr16_b64(
                    V_lds,
                    vbuf,
                    b.const_i32(dt // 2),
                    vline,
                    velem,
                    dtype=dtype,
                )
                a1 = b.ds_read_tr16_b64(
                    V_lds,
                    vbuf,
                    b.const_i32(dt // 2),
                    vline,
                    b.add(velem, b.const_i32(64)),
                    dtype=dtype,
                )
                return b.vec_concat(a0, a1)
            return pv32_v_load_paired(
                b,
                V_lds=V_lds,
                v_buf=vbuf,
                n=dt,
                k=kk_step,
                lane_half32=lane_h,
                lane_col32=lane_m,
                dtype=dtype,
            )

        def do_pv(o_acc_in, p_packs, vbuf):
            out = list(o_acc_in)
            for dt, kk_step in PV_STEPS:
                out[dt] = mfma_32x32x16_for_dtype(
                    b, dtype, read_v(dt, kk_step, vbuf), p_packs[kk_step], out[dt]
                )
            return out

        def rescale_o(o_acc, alpha):
            return [
                b.vec_pack(
                    [b.fmul(b.vec_extract(o_acc[dt], i), alpha) for i in range(16)],
                    F32,
                )
                for dt in range(D_TILES)
            ]

        def pv_fused_exp(o_acc_in, p_packs, vbuf, s_reg, m_new):
            neg_m = b.fneg(m_new) if FOLD_SCALE else None
            slots = [(nsub, i) for nsub in range(N_SUB) for i in range(16)]
            p_vals = [[None] * 16 for _ in range(N_SUB)]
            it = iter(slots)
            out = list(o_acc_in)
            for dt, kk_step in PV_STEPS:
                out[dt] = mfma_32x32x16_for_dtype(
                    b, dtype, read_v(dt, kk_step, vbuf), p_packs[kk_step], out[dt]
                )
                n_emit = 0
                for _ in range(EXP_PER):
                    slot = next(it, None)
                    if slot is None:
                        break
                    nsub, i = slot
                    p_vals[nsub][i] = _exp2(exp_arg(s_reg[nsub][i], m_new, neg_m))
                    n_emit += 1
                if SCHED_GROUP:
                    b.sched_group_barrier(DS_READ, SCHED_GROUP_DS_READ, 0)
                    b.sched_group_barrier(MFMA, 1, 0)
                    b.sched_group_barrier(VALU, max(1, n_emit), 0)
                    b.sched_group_barrier(TRANS, max(1, n_emit), 0)
            for slot in it:
                nsub, i = slot
                p_vals[nsub][i] = _exp2(exp_arg(s_reg[nsub][i], m_new, neg_m))
            l_tile = half_reduce(row_sum(p_vals), b.fadd)
            return out, p_vals, l_tile

        _rs_ctr = [0]

        def emit_loop_body(
            j, carry, mask_lower=False, mask_upper=False, mask_kbound=False
        ):
            if IGLP != _IGLP_OFF:
                # IGLP owns post-RA placement (the wide-DMA default); manual
                # scheduling barriers are mutually exclusive with it.
                b.iglp_opt(IGLP)
            m_i = carry[0]
            l_i = carry[1]
            o_acc = list(carry[2 : 2 + D_TILES])
            p_prev = list(carry[2 + D_TILES : 2 + D_TILES + KK_STEPS])
            pbuf = b.mod(b.add(j, b.const_i32(1)), b.const_i32(NBUF))
            kbuf = b.mod(j, b.const_i32(NBUF))
            vbuf_prev = b.mod(b.add(j, b.const_i32(NBUF - 1)), b.const_i32(NBUF))

            # PF (partial-vmcnt prefetch): keep the freshest V(j) DMA in flight
            # (drain only V(j-1)+K(j), both older) so DMA overlaps compute instead
            # of a full vmcnt(0) serialize. Bit-identical, raises MfmaUtil.
            b.s_waitcnt(vmcnt=LOOP_VMCNT)
            b.s_barrier_bare()
            s = do_qk(kbuf)
            if EARLY_K:
                next_key0 = b.mul(b.add(j, b.const_i32(1)), b.const_i32(BN))
                # This wave's K reads for the tile are done, and every wave read
                # the other K buffer before the loop-top barrier, so K(j+1) can
                # load during the softmax and PV (the LDS alias scopes keep the V
                # reads from waiting on it). V(j+1) still waits for PV(j-1).
                async_load_k(K_lds_addr, pbuf, next_key0)
            if mask_lower or mask_upper:
                do_mask(s, j, lower=mask_lower, upper=mask_upper)
            if mask_kbound:
                do_kbound_mask(s, j)
            m_new, alpha, skip = softmax_max(s, m_i)
            if PV_FENCE:
                b.sched_barrier(PV_FENCE_MASK)
            # PV-only s_setprio: the PV MFMA cluster wins issue slots; paired with
            # PF this converts to ~+3.5% (Sq=8192 causal, ~852 -> ~877 TFLOPS).
            if PV_PRIORITY:
                b.s_setprio(PV_PRIORITY)
            o_acc, p_vals, l_tile = pv_fused_exp(o_acc, p_prev, vbuf_prev, s, m_new)
            if PV_PRIORITY:
                b.s_setprio(0)
            if LAZY_RESCALE:
                # Skip the O/l rescale via a wave-uniform 0/1-trip loop when the
                # max didn't move (>threshold): 0 trips -> pass o_acc/l_i through
                # unscaled; 1 trip -> scale by alpha. Compiles to a scalar branch.
                # Unique names per emit (called once per KV-loop phase).
                _rs_ctr[0] += 1
                tg = _rs_ctr[0]
                trips = b.select(skip, b.const_i32(0), b.const_i32(1))
                rs_args = [(f"ro{dt}_rs{tg}", o_acc[dt]) for dt in range(D_TILES)]
                rs_args.append((f"rl_rs{tg}", l_i))
                rs = b.scf_for_iter(
                    b.const_i32(0), trips, b.const_i32(1), rs_args, iv_name=f"rs{tg}"
                )
                with rs as (_iv, rc):
                    o_sc = rescale_o(list(rc[:D_TILES]), alpha)
                    b.scf_yield(*o_sc, b.fmul(rc[D_TILES], alpha))
                o_acc = list(rs.results[:D_TILES])
                l_new = b.fadd(rs.results[D_TILES], l_tile)
            else:
                l_new = b.fadd(b.fmul(l_i, alpha), l_tile)
                o_acc = rescale_o(o_acc, alpha)
            p_packs = relayout_p(p_vals)
            b.s_barrier_bare()
            if EARLY_K:
                async_load_v(V_lds_addr, pbuf, next_key0)
            else:
                load_tile(pbuf, b.add(j, b.const_i32(1)))
            b.scf_yield(m_new, l_new, *o_acc, *p_packs)

        if causal:
            n_upper = b.add(
                b.mul(qb, b.const_i32(n_per)),
                b.const_i32((BLOCK_M - 1 + RIGHT) // BN + 1),
            )
            n_upper = b.select(
                b.cmp_lt(n_upper, _n_ktiles()),
                n_upper,
                _n_ktiles(),
            )
        else:
            n_upper = _n_ktiles()

        # Sliding-window start tile (see default builder). SW==0 -> start_tile=0.
        if SW > 0:
            _diag0 = b.mul(qb, b.const_i32(n_per))
            _lo_raw = b.sub(_diag0, b.const_i32(SWt))
            start_tile = b.select(
                b.cmp_gt(_lo_raw, b.const_i32(0)), _lo_raw, b.const_i32(0)
            )
            if RT:
                # As the grid builder: the last real tile is the runtime one, and the
                # clamp is always emitted since any windowed run shape can be empty.
                _last_tile = b.sub(n_ktiles_p, b.const_i32(1))
                start_tile = b.select(
                    b.cmp_lt(start_tile, _last_tile), start_tile, _last_tile
                )
            elif EMPTY_ROWS:
                # See the grid builder: pin a fully-past-the-keys block to the last
                # real tile instead of reading other batches' tokens.
                start_tile = b.select(
                    b.cmp_lt(start_tile, b.const_i32(n_ktiles - 1)),
                    start_tile,
                    b.const_i32(n_ktiles - 1),
                )
        else:
            start_tile = b.const_i32(0)
        start_buf = b.mod(start_tile, b.const_i32(NBUF))
        start_buf1 = b.mod(b.add(start_tile, b.const_i32(1)), b.const_i32(NBUF))

        load_tile(start_buf, start_tile)
        load_tile(start_buf1, b.add(start_tile, b.const_i32(1)))
        b.s_waitcnt(vmcnt=0)
        b.s_barrier_bare()
        s0 = do_qk(start_buf)
        if SW > 0:
            do_mask(s0, start_tile, lower=True, upper=causal)
        else:
            do_mask(s0, start_tile)
        if RAG_KBOUND:
            do_kbound_mask(s0, start_tile)

        if use_sinks:
            # Load sink value for this query head and convert to log2 domain
            sink_h = b.global_load(sinks, hq, dtype, align=2)
            sink_f = b.fmul(b.cast_to_f32(sink_h), rcp_ln2)
            m_init = sink_f
            l_init = one_f
            m0, _alpha0, p0, l0 = softmax_stats(s0, m_init, l_init)
        else:
            m0, _alpha0, p0, l0 = softmax_stats(s0, neg_inf)

        o0 = [b.zero_vec_f32(16) for _ in range(D_TILES)]
        pk0 = relayout_p(p0)

        iter_args = (
            [("m", m0), ("l", l0)]
            + [(f"o{dt}", o0[dt]) for dt in range(D_TILES)]
            + [(f"pk{kk}", pk0[kk]) for kk in range(KK_STEPS)]
        )

        if SW > 0 and not causal:
            # Non-causal window (left-only band): only the window-edge tiles need a
            # mask; see the default builder.
            diag_start = b.mul(qb, b.const_i32(n_per))
            a = b.add(start_tile, b.const_i32(1))
            left_end = b.add(diag_start, b.const_i32(n_per - SWt))

            def _clamp_nc(x, lo, hi):
                x = b.select(b.cmp_lt(x, lo), lo, x)
                x = b.select(b.cmp_lt(x, hi), x, hi)
                return x

            mid_lo = _clamp_nc(left_end, a, n_upper)
            phL = b.scf_for_iter(a, mid_lo, b.const_i32(1), iter_args, iv_name="swl")
            with phL as (j, carry):
                emit_loop_body(j, carry, mask_lower=True)
            mid_args = [
                (name + "_m", val) for (name, _), val in zip(iter_args, phL.results)
            ]
            loop = b.scf_for_iter(
                mid_lo, n_upper, b.const_i32(1), mid_args, iv_name="swm"
            )
            with loop as (j, carry):
                emit_loop_body(j, carry)
        elif causal and SW > 0:
            # Sliding-window three-phase band loop (prologue did start_tile).
            diag_start = b.mul(qb, b.const_i32(n_per))
            a = b.add(start_tile, b.const_i32(1))
            left_end = b.add(diag_start, b.const_i32(n_per - SWt))
            if RIGHT // BN:
                diag_start = b.add(diag_start, b.const_i32(RIGHT // BN))

            def _clamp(x, lo, hi):
                x = b.select(b.cmp_lt(x, lo), lo, x)
                x = b.select(b.cmp_lt(x, hi), x, hi)
                return x

            mid_lo = _clamp(left_end, a, n_upper)
            mid_hi = _clamp(diag_start, mid_lo, n_upper)

            phL = b.scf_for_iter(a, mid_lo, b.const_i32(1), iter_args, iv_name="swl")
            with phL as (j, carry):
                emit_loop_body(j, carry, mask_lower=True, mask_upper=True)
            mid_args = [
                (name + "_m", val) for (name, _), val in zip(iter_args, phL.results)
            ]
            phM = b.scf_for_iter(
                mid_lo, mid_hi, b.const_i32(1), mid_args, iv_name="swm"
            )
            with phM as (j, carry):
                emit_loop_body(j, carry)
            rgt_args = [
                (name + "_r", val) for (name, _), val in zip(iter_args, phM.results)
            ]
            loop = b.scf_for_iter(
                mid_hi, n_upper, b.const_i32(1), rgt_args, iv_name="swr"
            )
            with loop as (j, carry):
                emit_loop_body(j, carry, mask_lower=True, mask_upper=True)
        elif causal and spec.causal_diag_split:
            diag_start = b.mul(qb, b.const_i32(n_per))
            if RIGHT // BN:
                diag_start = b.add(diag_start, b.const_i32(RIGHT // BN))
            body_upper = b.select(b.cmp_lt(diag_start, n_upper), diag_start, n_upper)
            body = b.scf_for_iter(
                b.const_i32(1), body_upper, b.const_i32(1), iter_args, iv_name="nb"
            )
            with body as (j, carry):
                emit_loop_body(j, carry, mask_kbound=RAG_KBOUND)
            tail_args = [
                (name + "_t", val) for (name, _), val in zip(iter_args, body.results)
            ]
            tail_lo = b.select(
                b.cmp_lt(diag_start, b.const_i32(1)), b.const_i32(1), diag_start
            )
            loop = b.scf_for_iter(
                tail_lo, n_upper, b.const_i32(1), tail_args, iv_name="nt"
            )
            with loop as (j, carry):
                emit_loop_body(j, carry, mask_upper=True, mask_kbound=RAG_KBOUND)
        else:
            loop = b.scf_for_iter(
                b.const_i32(1), n_upper, b.const_i32(1), iter_args, iv_name="nkt"
            )
            with loop as (j, carry):
                emit_loop_body(j, carry, mask_upper=causal, mask_kbound=RAG_KBOUND)

        res = loop.results
        m_i = res[0]
        l_i = res[1]
        o_acc = list(res[2 : 2 + D_TILES])
        p_prev = list(res[2 + D_TILES : 2 + D_TILES + KK_STEPS])

        # PF: drain the last iter's in-flight V prefetch before the epilogue do_pv.
        b.s_waitcnt(vmcnt=0)
        b.s_barrier_bare()
        last_vbuf = b.mod(b.add(n_upper, b.const_i32(NBUF - 1)), b.const_i32(NBUF))
        o_acc = do_pv(o_acc, p_prev, last_vbuf)

        # Epilogue: recompute (bt, hq) from the live loop IV so they need not cross
        # the KV loop (keeps the loop-carried live set minimal -> 0 spill). Same
        # decode as the top of the loop; its unused outputs stay in the IR as dead
        # ops, which LLVM drops, so the code object does not change.
        if spec.emit_lse:
            positive_l = b.fcmp("ogt", l_i, b.const_f32(0.0))
            rcp_l = b.rcp(b.select(positive_l, l_i, b.const_f32(1.0)))
        else:
            rcp_l = b.rcp(l_i)
        if EMPTY_ROWS and not RT:
            # See the grid builder: a max still at the mask sentinel means no visible
            # key. Under runtime_shape those rows are zeroed by row_has_key below.
            rcp_l = b.select(
                b.fcmp("ogt", m_i, b.const_f32(_EMPTY_ROW_MAX_PERSIST)),
                rcp_l,
                b.const_f32(0.0),
            )
        _, hq_e, bt_e, _ = PERSIST_DECODES[spec.resolved_persist_decode].emit_decode(
            _decode_shape(), wi
        )
        o_ptr = o
        if STRIDED:
            # O from its own slab (the re-decoded batch and head) with its own token
            # stride; the row offset is slab relative.
            o_ptr = emit_dense_slab_ptr(b, stride_args, o, bt_e, hq_e, "o")
            o_row = _mfma_32x32_c_col(b, lane, 0)
            qtok = b.add(q_tok0, o_row)
            q_row_byte = _dense_row_offset(
                b, s_o, o_row, qb=qb, block_m=BLOCK_M, wave=wave
            )
        else:
            o_base = b.add(
                b.mul(b.mul(bt_e, _sq()), _stride_q()),
                b.mul(hq_e, b.const_i32(D)),
            )
            qtok = b.add(q_tok0, _mfma_32x32_c_col(b, lane, 0))
            q_row_byte = b.add(o_base, b.mul(qtok, _stride_q()))
        d_half = b.mul(lane_h, b.const_i32(4))
        # The exact per-row "sees at least one key" predicate. LSE always needs it. A
        # runtime_shape window kernel also needs it for the O store: one binary serves
        # shapes with and without keyless rows, and for a shape without them the
        # predicate keeps every row.
        row_has_key = None
        if spec.emit_lse or (WINDOW_EMPTY and RT):
            row_has_key = dense_row_has_key(
                b,
                qtok,
                _skv(),
                causal=causal,
                diagonal=0,
                window=SW,
                right_bound=RIGHT,
            )
        if spec.emit_lse:
            lse_index = b.add(
                b.mul(
                    b.add(b.mul(bt_e, _hq_count()), hq_e),
                    _sq(),
                ),
                qtok,
            )
            row_exists = b.cmp_lt(qtok, _sq())
            _dense_lse_output(
                b,
                lse,
                lse_index,
                res[0],
                l_i,
                row_exists,
                row_has_key,
                lane_h,
                sinks=sinks if use_sinks else None,
                head=hq_e,
                dtype=dtype,
            )
        # ragged: guard padded query rows (qtok >= seqlen_q) so they never write.
        o_store_ctx = (
            b.scf_if(b.cmp_lt(qtok, b.const_i32(Sq))) if RAGGED else _nullcontext()
        )
        with o_store_ctx:
            _emit_o_store(
                b,
                o_ptr,
                q_row_byte,
                d_half,
                o_acc,
                rcp_l,
                dtype,
                D_TILES,
                spec.o_store_width,
                row_has_key=row_has_key,
            )

    b.ret()
    return b.kernel


# --------------------------------------------------------------------------- #
# Public launch geometry + ABI (promoted from the prefill builder so the kernel
# is dispatchable / framework-callable without the host script).
# --------------------------------------------------------------------------- #


def attention_dense_grid(spec: AttentionDenseSpec) -> Tuple[int, int, int]:
    """Launch grid for ``spec``. Persistent = 1-D grid of ``num_persistent`` CTAs;
    default = one CTA per (query-block, query-head, batch), laid out by the
    nonpersist decode."""
    if spec.persistent:
        return (spec.num_persistent, 1, 1)
    gx, gy, gz = NONPERSIST_DECODES[spec.resolved_nonpersist_decode].grid(spec)
    return (gx * getattr(spec, "kv_segments", 1), gy, gz)


def attention_dense_block(spec: AttentionDenseSpec) -> Tuple[int, int, int]:
    """CTA block dims: ``num_waves`` wave64s (= 512 threads)."""
    return (spec.num_waves * 64, 1, 1)


def _has_shape_params(spec: AttentionDenseSpec) -> bool:
    """Whether the body for ``spec`` takes batch/seqlen_q/seqlen_kv as kernargs.

    ``build_attention_dense`` declares them unconditionally. The persistent body
    declares them only on the runtime-shape path; a baked persistent spec (ragged,
    or a ``gqa_pair`` order whose CTA count is a formula of the shape) declares none.

    This is the ABI question. ``spec.runtime_shape`` is the narrower cache-identity
    question (does the body bake the shape *anywhere*), and the two differ for
    paged / ragged / varlen / moving bottom-right causal on the grid body.
    """
    return not spec.persistent or spec.runtime_shape


def _shape_kernarg_fields(spec: AttentionDenseSpec) -> tuple[str, ...]:
    """The i32 scalar kernargs after ``scale``, in ABI order.

    Under ``runtime_shape``: ``spec.runtime_kernarg_fields``, the shape and head
    counts, then on the persistent body one magic/shift pair per work-decode
    divisor. A baked grid body still takes batch/seqlen_q/seqlen_kv
    (``_has_shape_params``); a baked persistent body takes none.
    """
    if spec.runtime_shape:
        return spec.runtime_kernarg_fields
    if _has_shape_params(spec):
        return ("batch", "seqlen_q", "seqlen_kv")
    return ()


def attention_dense_runtime_args(spec: AttentionDenseSpec) -> dict[str, int]:
    """Values for every :func:`_shape_kernarg_fields` entry: the shape fields read
    off the spec, then the persistent decode's fast-division pairs
    (:func:`~kernels.common.attention_dense_decode.fastdiv_kernargs`, which raises
    past the fast-division dividend limit).

    The single source for the scalar kernargs: :func:`attention_dense_signature`
    declares the same fields and every launcher (``run_attention_dense_torch``, the
    SDPA reference export) merges this into its pointer/scale args rather than
    listing the fields itself. Last come the 12 stride kernargs: the values of
    packed ``[B, S, H, D]`` tensors in canonical form
    (:func:`~kernels.common._attention_dense_strides.packed_launch_strides`) for a
    body that reads them (:func:`_reads_dense_strides`), else 0 (a packed batch
    stride of a large paged cache may not fit the i32 slot).
    """
    fields = (
        spec.runtime_param_fields if spec.runtime_shape else _shape_kernarg_fields(spec)
    )
    args = {f: int(getattr(spec, f)) for f in fields}
    args.update(fastdiv_kernargs(spec, "gfx950"))
    args.update(
        packed_launch_strides(spec)
        if _reads_dense_strides(spec)
        else unread_launch_strides()
    )
    return args


def attention_dense_signature(spec: AttentionDenseSpec):
    """ABI signature for :class:`KernelLauncher`. q/k/v/o pointers + f32 scale,
    plus optional sink_ptr when ``spec.use_sinks``, the two ``cu_seqlens``
    i32 pointers when ``spec.varlen`` (only ``cu_seqlens_q`` when also
    ``spec.paged``), and the additive-bias pointer and its three strides when
    ``spec.use_additive_bias`` (see :func:`build_attention_dense`). Every body ends
    with the 12 i32 stride scalars of
    :data:`~kernels.common._attention_dense_strides.DENSE_STRIDE_NAMES`."""
    from rocke.helpers.spec import SignatureBuilder

    kv_ptr_dtype = spec.kv_storage_dtype or spec.dtype
    sig = (
        SignatureBuilder()
        .ptr("q_ptr", spec.dtype)
        .ptr("k_ptr", kv_ptr_dtype)
        .ptr("v_ptr", kv_ptr_dtype)
        .ptr("o_ptr", spec.dtype)
        .scalar("scale", "f32")
    )
    if spec.kv_storage_dtype == "fp8e4m3":
        # Mirrors the k_scale/v_scale params declared right after scale in
        # build_attention_dense (fp8 KV only), ahead of the shape kernargs.
        sig = sig.scalar("k_scale", "f32").scalar("v_scale", "f32")
    # Mirrors the scalar params declared right after scale in build_attention_dense.
    for field in _shape_kernarg_fields(spec):
        sig = sig.scalar(field, "i32")
    if spec.use_sinks:
        sig = sig.ptr("sink_ptr", spec.dtype)
    if spec.varlen:
        sig = sig.ptr("cu_seqlens_q", "i32")
        if not spec.paged:
            sig = sig.ptr("cu_seqlens_kv", "i32")
    if spec.paged:
        sig = (
            sig.ptr("block_tables", "i32")
            .ptr("kv_lens", "i32")
            .scalar("block_table_stride", "i32")
        )
    if spec.emit_lse:
        sig = sig.ptr("lse_ptr", "f32")
    if getattr(spec, "kv_segments", 1) > 1:
        for name in SEGMENT_PARAMS:
            sig = sig.ptr(name, "f32")
    if spec.use_additive_bias:
        append_additive_bias_signature(sig)
    return append_dense_stride_signature(sig).build()


def _reads_dense_strides(spec: AttentionDenseSpec) -> bool:
    """Whether the body addresses Q, K, V and O through its 12 stride parameters.

    Every body declares the parameters
    (:data:`~kernels.common._attention_dense_strides.DENSE_STRIDE_NAMES`), so the
    kernel ABI is one. The one-workgroup-per-query-block grid body, its KV-segment
    form, the persistent body in every work order that decodes through the shape
    parameters, and the wide-DMA persistent body read them (D64 and D128, sinks,
    sliding window, bottom-right, with or without LSE). The other bodies keep packed
    ``[B, S, H, D]`` addressing and ignore them: the ``gqa_pair`` work orders (their
    workgroup count is a formula of the baked shape), ragged, varlen and paged
    specs, whose K/V extents are bounded by per-sequence offsets, partial tiles or a
    page cache instead of a dense slab (paged on every body, the runtime-shape
    persistent and wide-DMA ones included), the fp8 K/V-cache bodies, whose
    synchronous dequant loader reads K and V through plain packed pointers, and the
    additive-bias bodies. The additive-bias bodies index the bias read by the
    bias's own three strides only; the D128 LSE bias body sits at the 256-VGPR
    budget (it keeps its bias loads scalar because the 4-wide ones spill), so the
    extra stride arithmetic may not fit. ``scalar_dma_offset`` does not decide it:
    a strided body rebases its per-wave K/V descriptors per slab."""
    if spec.kv_storage_dtype is not None:
        return False
    if spec.use_additive_bias:
        return False
    if spec.paged:
        return False
    if spec.persistent:
        return spec.runtime_shape
    return not (spec.ragged or spec.varlen)


def body_serves_strides(spec: AttentionDenseSpec) -> bool:
    """Whether the body for ``spec`` reads its 12 stride kernargs
    (:func:`_reads_dense_strides`). ``run_attention_dense_torch`` admits any stride
    set the contract accepts for such a body; for the others (False) it admits
    packed ``[B, S, H, D]`` tensors only."""
    return _reads_dense_strides(spec)


_DENSE_LAUNCHER_CACHE: dict = {}


def align_up(n: int, mult: int) -> int:
    """Round ``n`` up to the next multiple of ``mult`` (kernel tile alignment;
    :func:`rocke.helpers.spec.align_up` of ``int(n)``). ``mult`` must be
    integer-like: a ``float`` raises ``TypeError``."""
    return _align_up(int(n), mult)


def run_attention_dense_torch(
    *,
    spec: AttentionDenseSpec,
    q,
    k,
    v,
    out,
    scale: float,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    stream: int = 0,
    arch: str = "gfx950",
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    block_tables=None,
    kv_lens=None,
    sinks=None,
    validate_paged: bool = True,
    unsafe_skip_varlen_validation: bool = False,
    lse=None,
    workspace_allocator=None,
    additive_bias=None,
):
    """High-level framework entry: compile (cached) + launch the dense prefill
    kernel on caller-owned device arrays: torch tensors or
    :class:`rocke.runtime.device_array.DeviceArray`, anything
    :func:`~rocke.runtime.device_array.array_info` describes (scratch, when the spec
    needs it, is allocated of the same kind as ``q``). ``q``/``k``/``v``/``out`` are
    ``[B, S, H, D]`` views for q/out and ``[B, Skv, Hkv, D]`` for k/v, held to the
    spec's shapes (:func:`kernels.common.attention_dense_spec.validate_dense_launch`),
    of any storage layout the stride predicate admits (head-dim stride 1); ``scale``
    is the softmax scale (1/sqrt(D)) and is supported in ``[2**-64, 2**4]`` (the
    ordinary kernel takes the row max on unscaled scores and folds the scale
    into an fma; see the scale-range note above ``_EMPTY_ROW_MAX_GRID``). A NaN
    or infinite scale raises ``ValueError``; a finite scale outside the range
    raises ``NotImplementedError``. Returns ``out``.
    The strides of q/k/v/out reach the kernel as kernargs. They are checked before
    launch by
    :func:`~kernels.common._attention_dense_strides.admit_dense_launch_strides`,
    which raises ``ValueError`` for a layout the contract declines, for a tensor
    that is not packed when the body does not serve strides
    (:func:`body_serves_strides`), for an ``out`` whose bytes meet those of
    ``q``, ``k`` or ``v``, and, on every body, for a base address that is not
    16-byte aligned, measured on the real address (a view's ``data_ptr()`` or
    ``ptr()``, or a raw address). A tensor without ``.stride()`` (a raw address,
    or an object with only ``data_ptr()`` or ``ptr()``) is taken as packed; one
    whose ``is_contiguous()`` is False is refused.

    ``spec.emit_lse=True`` requires a caller-owned contiguous FP32 ``lse`` array
    on the same GPU, separate from every input and output. Its layout is
    [B, Hq, Sq, 1], or [total_query_tokens, Hq, 1] for packed varlen. The kernel
    writes natural-log softmax normalization while still returning ``out``.
    Fully masked real rows write O=0 and LSE=-inf; with a finite attention sink,
    those rows instead write the sink logit as LSE. Invalid padded rows do not
    write. Supplying ``lse`` with ``emit_lse=False`` is an error.
    ``q``/``k``/``v``/``out`` are anything
    :func:`~rocke.runtime.device_array.array_info` describes, or, for a launch with
    no additive bias, no sinks, no LSE, no paged cache and no varlen offsets check, a
    raw device address (taken as packed). ``lse`` and every optional array are
    anything ``array_info`` describes.

    With ``kv_segments > 1`` the runner allocates the segment workspace of the same
    kind as ``q`` unless ``workspace_allocator`` is given:
    ``workspace_allocator(shape)`` returns an FP32 buffer with ``data_ptr()``.
    A varlen launch checks its cumulative offsets on the host
    (:func:`kernels.common._attention_dense_varlen.validate_varlen_offsets`): int32
    ``[batch+1]`` on q's device, each starts at 0, never decreases and ends at its
    packed tensor's token count; Q lengths are block_m multiples and KV lengths
    block_n multiples, within their spec maxima (``ValueError``). A sequence with
    queries and no keys is refused (a ``ValueError`` with LSE, a
    ``NotImplementedError`` without), and so, without LSE or an additive bias, is a
    sequence that a sliding window leaves with query rows without a key (only those
    epilogues zero such a row); with sinks neither is refused. Under
    ``causal_bottom_right`` every sequence needs ``q_len <= kv_len``
    (``ValueError``). A sequence with no queries may have no keys. A paged launch
    takes its lengths from ``kv_lens`` and is checked by the paged launch check
    instead. The check reads both offset tensors (a device->host sync): without LSE
    and without an additive bias, pass ``unsafe_skip_varlen_validation=True`` to
    skip it on a hot or graph-captured path; with either it always runs (the bias
    is loaded unmasked, by in-sequence position). The caller then guarantees what
    the check enforces: the kernel trusts the offsets, and lengths that are no tile
    multiples, past the maxima or out of order make it read and write rows outside
    their sequence, the last one past the end of ``out``.

    Arbitrary (non-256-multiple) sequence lengths are served WITHOUT host
    padding by the in-kernel ragged path: build ``spec`` with ``ragged=True``
    and the TRUE (un-rounded) ``seqlen_q``/``seqlen_kv`` and pass the true-length
    q/k/v/out tensors. The kernel pads the boundary tiles on-chip (register-zero
    OOB query rows, LDS-zero OOB keys) and drops the partial O rows; the grid is
    ceil-sized automatically. See the ``ragged`` spec field.

    Varlen (``spec.varlen``): q/k/v/o use packed [total_tok, H, D] storage.
    Pass both int32 ``cu_seqlens`` [batch+1]. The nonpersistent ABI also takes
    batch/seqlen_q/seqlen_kv scalars; optional LSE is the final pointer. Each
    sequence's Q length must be a block_m multiple and its KV length a block_n
    multiple, both within the spec maxima; with ``causal_bottom_right`` each
    sequence's diagonal is shifted by its own ``kv_len - q_len``, so
    ``q_len <= kv_len``. Which of these the host checks is described above.

    Paged (``spec.paged``): K/V are a PAGED CACHE, not dense tensors -- ``k``/``v``
    are ``[num_kv_blocks, block_size, Hkv, D]`` and are addressed through
    ``block_tables`` indirection. Pass ``block_tables`` (int32
    ``[num_seqs, max_blocks_per_seq]``) and ``kv_lens`` (int32 ``[num_seqs]``); a
    ``ValueError`` is raised if either is missing (or is supplied when
    ``spec.paged`` is False). ``q``/``out`` stay dense/contiguous: [1, S, H, D] for
    one sequence, or, with ``spec.varlen`` (any ``batch``), packed
    [total_q, Hq, D] with ``cu_seqlens_q`` only: each sequence's KV length is its
    ``kv_lens`` entry, any length under top-left, at least its query length under
    bottom-right. ``spec.block_size`` is the cache page size and
    ``spec.num_kv_blocks`` MUST equal ``k.shape[0]``. The
    structural checks always run; ``validate_paged=False`` skips only the
    synchronized checks of the table and length contents, whose contract then
    falls to the caller (see
    :func:`kernels.common._attention_dense_paged.validate_paged_launch`).

    Sinks (``spec.use_sinks``): Attention sinks -- learned scalar
    logits that participate in the softmax denominator but have no value vector.
    Pass ``sinks`` (``spec.dtype`` ``[num_query_heads]``); a ``ValueError`` is
    raised if ``sinks`` is ``None`` when ``spec.use_sinks`` is True, or if
    ``sinks`` is provided when ``spec.use_sinks`` is False.

    Additive bias (``spec.use_additive_bias``): pass ``additive_bias``, an fp32
    ``[B|1, Hq|1, Sq|1, Skv]`` tensor (``Sq``/``Skv`` the spec's, i.e. the maxima
    for varlen, which indexes it by in-sequence position) on q's device,
    contiguous along ``Skv``. It is added to the scaled scores before the mask,
    ``softmax(QK * scale + bias)``; a size-1 axis broadcasts. ``-inf`` masks a key.
    A row left with no unmasked key stores O = 0 and LSE = -inf (the sink logit with
    ``use_sinks``): the hipDNN reference's answer for a row whose every score is
    -inf. A finite bias is an ordinary score, with one exception: one below -2**97
    (about -1.6e29) is raised to that, which keeps it above the kernel's mask
    sentinel. A row whose every visible key is below it (e.g. ``finfo(float32).min``
    padding) therefore gets the uniform softmax over them, as in the reference and
    PyTorch, with an LSE of about -2**97 where the reference's is about the bias
    itself; keys whose biases differ below it are not told apart. A NaN bias on a
    visible key makes its row NaN (O and LSE), as in the reference; a NaN on a key
    the mask removes is ignored. A varlen bias launch always checks its offsets, as
    above. ``out`` may not overlap the bias or the sinks, and with LSE on the LSE
    buffer may not overlap the bias either. ``ValueError`` for
    a missing, unexpected or malformed bias, ``NotImplementedError`` when its
    largest element index reaches 2**31 (the kernel indexes it in i32)."""
    ok, why = supports_attention_dense(spec, arch=arch)
    if not ok:
        raise NotImplementedError(f"attention_dense unsupported for spec: {why}")
    check_dense_scale(scale)
    if spec.kv_storage_dtype == "fp8e4m3":
        # Validate here too, not only in the dispatch binding: direct callers of
        # this runner bypass that guard. Both call the same checker, so the two
        # entry points cannot drift apart.
        require_fp8_kv_dtype((("k", k), ("v", v)), arch=arch)
        # Same checker the dispatch binding uses, so a direct caller of this
        # runner gets the identical refusal rather than a second wording.
        # Keep the converted values, as gfx942 does: the source is read once.
        k_scale = require_fp8_kv_scale("k_scale", k_scale, "fp8 dense")
        v_scale = require_fp8_kv_scale("v_scale", v_scale, "fp8 dense")
    else:
        # The mirror case: fp8 bytes handed to a body that reads 2-byte KV.
        # The scale refusal below only sees a caller who passed scales, and one
        # who thinks the spec is already fp8 does not, so the width is checked
        # for itself. gfx942 refuses both the same way, through the same
        # checkers, and skips the same paged launches for the same reason:
        # there K/V are the paged cache, whose dtype rule belongs to
        # validate_paged_launch and names the resource bound that assumes its
        # element size. Keyed on ``spec.paged``, the same condition that
        # validator returns early on, so the two cannot disagree about who
        # owns the rule.
        if not spec.paged:
            refuse_kv_dtype_the_body_cannot_read((("k", k), ("v", v)), spec)
        if k_scale is not None or v_scale is not None:
            # A bf16 spec has no scale kernargs to pack these into, so dropping
            # them silently would hide the caller's mistake.
            raise ValueError(
                "k_scale / v_scale are fp8-KV arguments but spec.kv_storage_dtype "
                f"is {spec.kv_storage_dtype!r}; the kernel has no scale kernargs "
                "to pack them into"
            )
    # Q and O are checked on EVERY launch, outside the branch above: neither has
    # a storage knob, so ``spec.dtype`` is the only width either can be whether
    # or not the KV cache is fp8. gfx942 checks the same pair the same way.
    refuse_kv_dtype_the_body_cannot_read((("q", q), ("out", out)), spec, kv=False)
    if (
        spec.varlen
        and not spec.paged
        and (cu_seqlens_q is None or cu_seqlens_kv is None)
    ):
        raise ValueError(
            "varlen=True requires cu_seqlens_q and cu_seqlens_kv (int32 [batch+1]); "
            "packed attention cannot be launched without its offset pointers"
        )
    if not spec.varlen and (cu_seqlens_q is not None or cu_seqlens_kv is not None):
        raise ValueError("cu_seqlens_* provided but spec.varlen is False")
    bias_strides = validate_dense_launch(
        spec,
        q=q,
        k=k,
        v=v,
        out=out,
        lse=lse,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        block_tables=block_tables,
        kv_lens=kv_lens,
        sinks=sinks,
        additive_bias=additive_bias,
        validate_paged=validate_paged,
        unsafe_skip_varlen_validation=unsafe_skip_varlen_validation,
    )
    # The 12 stride kernargs, read off the views (packed for a tensor without
    # strides) and admitted before anything launches: a body that does not serve
    # strides takes packed [B, S, H, D] tensors only.
    strides = admit_dense_launch_strides(
        spec, q=q, k=k, v=v, o=out, serves_strides=body_serves_strides(spec)
    )

    from rocke.helpers.compile import compile_kernel
    from rocke.runtime import KernelLauncher, LaunchConfig

    # Cache identity is the spec minus the fields it declares in
    # runtime_param_fields, so every shape on the runtime path shares one
    # compiled binary. Every field the body still bakes participates, whether or
    # not kernel_name() remembered to append a token for it.
    key = attention_dense_cache_key(spec, arch=arch)
    launcher = _DENSE_LAUNCHER_CACHE.get(key)
    if launcher is None:
        art = compile_kernel(
            build_attention_dense(spec, arch=arch),
            arch=arch,
            backend="python",
            capture_ir_text=False,
        )
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=attention_dense_signature(spec),
        )
        _DENSE_LAUNCHER_CACHE[key] = launcher
    vals = {"q_ptr": q, "k_ptr": k, "v_ptr": v, "o_ptr": out, "scale": float(scale)}
    if spec.kv_storage_dtype == "fp8e4m3":
        vals["k_scale"] = k_scale
        vals["v_scale"] = v_scale
    vals.update(attention_dense_runtime_args(spec))
    vals.update(strides)
    if spec.varlen:
        vals["cu_seqlens_q"] = cu_seqlens_q
        if not spec.paged:
            vals["cu_seqlens_kv"] = cu_seqlens_kv
    if spec.paged:
        vals.update(paged_launch_args(block_tables, kv_lens))
    if spec.use_sinks:
        vals["sink_ptr"] = sinks
    if spec.emit_lse:
        vals["lse_ptr"] = lse
    if spec.kv_segments > 1:
        workspace = allocate_segment_workspace(spec, q, workspace_allocator)
        vals.update(workspace)
    if spec.use_additive_bias:
        vals.update(additive_bias_launch_values(additive_bias, bias_strides))
    launcher(
        vals,
        config=LaunchConfig(
            grid=attention_dense_grid(spec),
            block=attention_dense_block(spec),
            stream=int(stream),
        ),
    )
    if spec.kv_segments > 1:
        launch_segment_combine(spec, arch, out, workspace, stream)
    return out
