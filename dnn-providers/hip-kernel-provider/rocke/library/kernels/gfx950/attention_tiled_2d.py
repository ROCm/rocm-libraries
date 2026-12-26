# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tiled MFMA implementation of AITER's `kernel_unified_attention_2d`.

This kernel mirrors the Triton reference 1:1 in semantics while using AMD's
production-grade patterns from CK Tile's
`BlockFmhaPipelineQRKSVSAsync`:

  - Q is staged in LDS once at the start of the CTA.
  - K is loaded from cache to LDS each tile; we issue the global load early
    so the QK MFMA can begin as soon as the LDS write retires.
  - V is loaded from cache to LDS each tile; it is read again per PV atom.
  - Online softmax statistics (`m`, `l`) live in registers across the loop.
    The per-row max reduction uses `ds_bpermute` butterflies (4 stages on
    wave64), matching CK's `block_tile_reduce_xor_sync` pattern, and avoids
    any LDS round-trip.
  - The output accumulator `o_acc` is held in MFMA accumulator distribution
    (per-lane `<4 x float>` for each of the 8 N-tiles of the head dim) and
    truncated to fp16 via an LDS-staged shuffle epilogue (16-byte stores).

Scope (this revision):

  - `head_size = 128`
  - `dtype = fp16` (bf16 is a follow-up; the IR primitives are in place)
  - `block_size in {16, 64}` with `TILE_SIZE = block_size` (the AITER all-decode
    selector path used by the production decode workload)
  - `num_queries_per_kv in {1, 2, 4, 8, 16}` so `BLOCK_M = 16`

Correctness contract (validated against `aiter.op_tests.triton_tests.attention`
`ref_paged_attn` with `torch.float16` inputs sampled `N(0,1)`):

  - `max_abs` matches Triton bit-for-bit at fp16 ULP precision
    (~`1.83e-4` for d=128, ~`2.74e-4` with sliding window).
  - `max_abs` per the runbook target for fp32-accumulated fp16 attention
    with random N(0,1) inputs is well under one fp16 ULP at the output
    scale (~`5e-4` for outputs ~ 1.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Optional, Tuple

from kernels.common._fmha_common import check_head_counts, gqa_ratio
from kernels.common import _presence_gate as _pg
from kernels.common._attention_additive_bias import (
    add_additive_bias,
    declare_additive_bias_params,
)
from kernels.common._lse_store import (
    UNIFIED_LSE_LAYOUTS,
    lse_row_has_mass,
    lse_store,
    unified_lse_offset,
)
from kernels.common.attention_mask_type import (
    band_mask_type,
    is_unified_band_below_i32_far,
)
from kernels.common.attention_tiled_2d_rules import (
    validate_grouped_kv2_and_early_v,
    validate_skip_legacy_qreg,
    validate_transposed_softmax_valu_opts,
    validate_transposed_sub_knobs,
)

from rocke.core.ir import (
    BF16,
    CACHE_STREAM,
    F16,
    F32,
    FP8E4M3,
    I32,
    I64,
    IRBuilder,
    KernelDef,
    PtrType,
    Type,
    Value,
)
from rocke.helpers.atoms import MfmaAtom, make_c_warp_dstr_encoding
from rocke.helpers.attention import (
    apply_softcap_log2,
    binary_search_seq_idx,
    binary_search_seq_idx_trip_count,
    dequant_fp8x8_to_dtype,
    mfma_16x16x16_for_dtype,
    mfma_16x16x32_for_dtype,
    mfma_32x32x16_for_dtype,
    pv32_v_load_paired,
    warp_xor_reduce_max,
    warp_xor_reduce_max_32lane,
    warp_xor_reduce_sum,
    warp_xor_reduce_sum_32lane,
)
from rocke.helpers.attention_arch_caps import attn_arch_caps
from rocke.helpers.distribution import make_static_tile_distribution
from rocke.helpers.layouts import TransposeLdsReader
from rocke.helpers.spec import require_annotated_bool_fields
from rocke.helpers.runtime_params import (
    RuntimeFlags,
    index_switch,
    uniform_if,
    uniform_scope,
    unswitch,
)
from rocke.helpers.transforms import (
    DynamicTensorDescriptor,
    TensorDescriptor,
    embed,
    indirect,
    unmerge,
)

from kernels.common._attention_paged_kv_copies import PagedKVCopies
from kernels.common._attention_kv_seq_tail import (
    block_table_max_idx as block_table_max_idx_of,
    last_row_in_sequence,
    tile_page_id,
    VTileBound,
)


# Most pages per tile whose ids the KV loop carries (C twin: ROCKE_GFX950_ATTN2D_MAX_PREFETCH_PAGES).
MAX_PREFETCH_PAGES = 16
MFMA_M = 16
MFMA_N = 16

# Bytes one wave writes per async-DMA LDS copy: 64 lanes x the widest gfx950
# LDS-DMA width from the attention capability table (4 dwords = 16 B).
_ASYNC_DMA_WAVE_SLAB_BYTES = 64 * attn_arch_caps("gfx950").max_lds_dma_dwords * 4
# bf16 elements in one wave's async-DMA K slab (2 B per element). The KQ LDS
# pad goes between these slabs, so a padded K row never straddles one.
_KQ_PAD_SLAB_HALVES = _ASYNC_DMA_WAVE_SLAB_BYTES // 2


# CK-Tile C-accumulator warp distribution for the 32x32x16 MFMA atom. The
# hand-rolled ``mfma_32x32x16_c_row/col`` lane arithmetic (in
# ``helpers/attention.py``) is exactly the ``calculate_x`` of CK Tile's
# ``CWarpDstrEncoding`` (``warp_gemm_attribute_mfma.hpp``): for one wavefront
# the lane splits as ``(m_blk, n) = (lane // 32, lane % 32)`` and the per-lane
# ``<16 x f32>`` accumulator slot ``i`` splits row-major over the two M Y dims
# ``(kCM0PerLane, kCM1PerLane) = (4, 4)``. The distribution's ``calculate_x``
# then yields ``row = (i // 4) * 8 + m_blk * 4 + (i % 4)`` and ``col = n`` --
# the same mapping the scalar helpers produce, but emitted by the tile-
# distribution algebra instead of open-coded ``div``/``mul``/``add`` (Phase-C
# "adopt the vocabulary" adoption; the C layout is dtype-independent so the
# f16 atom drives it for both fp16 and bf16). The 3D tiled kernel still imports
# the scalar helpers from ``helpers/attention.py`` directly; this distribution-
# driven form is local to the 2D kernel.
_C32_DIST = make_static_tile_distribution(
    make_c_warp_dstr_encoding(MfmaAtom.f16_32x32x16())
)


def _mfma_32x32_c_row(b, lane, elem_idx: int):
    """MFMA-local output row for a ``32x32x16`` C element ``elem_idx`` (0..15).

    Drives CK Tile's C-warp ``TileDistribution.calculate_x`` instead of the
    hand-rolled ``row = (i//4)*8 + (lane//32)*4 + (i%4)`` lane arithmetic.
    """
    if not (0 <= elem_idx < 16):
        raise ValueError(f"mfma_32x32x16 elem_idx must be 0..15, got {elem_idx}")
    m_blk = b.div(lane, b.const_i32(32))
    n = b.mod(lane, b.const_i32(32))
    y0 = b.const_i32(elem_idx // 4)
    y1 = b.const_i32(elem_idx % 4)
    row, _col = _C32_DIST.calculate_x(b, ys=[y0, y1], ps=[[m_blk, n]])
    return row


def _mfma_32x32_c_row_elem_offset(elem_idx: int) -> int:
    """Lane-invariant MFMA-local output row offset for ``32x32x16`` C element ``elem_idx`` (0..15).

    Matches ``_mfma_32x32_c_row(b, lane, elem_idx) - _mfma_32x32_c_row(b, lane, 0)``.
    """
    if not (0 <= elem_idx < 16):
        raise ValueError(f"mfma_32x32x16 elem_idx must be 0..15, got {elem_idx}")
    return (elem_idx // 4) * 8 + (elem_idx % 4)


def _mfma_32x32_c_col(b, lane, n_tile32: int = 0):
    """MFMA-local output col for ``32x32x16`` C elements in N-tile ``n_tile32``.

    The per-lane column is the N coordinate of CK Tile's C-warp distribution
    (``lane % 32``); ``n_tile32 * 32`` is the 32-column tile base added on top.
    Every per-lane accumulator slot shares this column, so the element index
    does not enter the formula.
    """
    m_blk = b.div(lane, b.const_i32(32))
    n = b.mod(lane, b.const_i32(32))
    _row, col = _C32_DIST.calculate_x(
        b, ys=[b.const_i32(0), b.const_i32(0)], ps=[[m_blk, n]]
    )
    if n_tile32 == 0:
        return col
    return b.add(b.const_i32(n_tile32 * 32), col)


# Backwards-compatible aliases. The 3D tiled kernel currently imports these
# from this module; once that import is removed in a follow-up these aliases
# can go away too. Promoted helpers live in ``rocke.helpers.attention``.
_apply_softcap = apply_softcap_log2
_binary_search_seq_idx = binary_search_seq_idx
_mfma_16x16x16 = mfma_16x16x16_for_dtype
_mfma_16x16x32 = mfma_16x16x32_for_dtype
_mfma_32x32x16 = mfma_32x32x16_for_dtype
_warp_xor_reduce_max = warp_xor_reduce_max
_warp_xor_reduce_max_32lane = warp_xor_reduce_max_32lane
_warp_xor_reduce_sum = warp_xor_reduce_sum
_warp_xor_reduce_sum_32lane = warp_xor_reduce_sum_32lane

# Features a runtime flag can switch off, and the spec field that compiles each in.
RUNTIME_FLAG_FIELDS = {
    "sinks": "use_sinks",
    "emit_lse": "emit_lse",
    "softcap": "has_softcap",
    "additive_bias": "use_additive_bias",
    "alibi": "use_alibi",
    "qq_bias": "use_qq_bias",
}
RUNTIME_LOOP_FLAGS = ("softcap", "additive_bias", "alibi", "qq_bias")


# The additive-bias refusals of the spec, one per knob (the C++ validator,
# rocke_gfx950_attention_tiled_2d_validate_spec, has the same texts).
_BIAS_REFUSAL = "gfx950 tiled 2D additive bias failed"
_BIAS_SCORE_PATHS = (
    "the bias is added on the 16x16 and plain transposed 32x32 score paths only"
)


def score_path_adds_bias(
    *, use_mfma_32x32: bool, use_transposed_qk_32x32: bool
) -> bool:
    """Whether the QK score path these atom knobs select adds the additive bias.

    The 16x16 path and the transposed 32x32 path have a bias site; the
    non-transposed 32x32 path has none, so a bias there would be dropped. The
    spec refuses ``use_additive_bias`` where this is False (the C++ twin is the
    additive-bias check in ``rocke_gfx950_attention_tiled_2d_validate_spec``),
    and dispatch declares the ``attn_bias`` feature on a 2D geometry only where
    it is True.
    """
    return not use_mfma_32x32 or use_transposed_qk_32x32


@dataclass(frozen=True)
class UnifiedAttention2DTiledSpec:
    # Problem fields this body reads as trailing i32 kernargs instead of baking
    # them, in ABI order. The launch signature, the argument pack and the cache
    # key read the same tuple (``_runtime_kernarg_fields``).
    RUNTIME_KERNARG_FIELDS: ClassVar[Tuple[str, ...]] = (
        "num_query_heads",
        "num_kv_heads",
        "sliding_window",
    )
    # The cu_q search derives its trip count from the num_seqs kernarg, so
    # num_seqs never reaches the IR and one binary serves every batch.
    RUNTIME_SEARCH_ITERS: ClassVar[bool] = True

    head_size: int
    block_size: int
    num_query_heads: int
    num_kv_heads: int
    dtype: str
    use_sinks: bool
    sliding_window: int
    has_softcap: bool
    use_alibi: bool = False
    use_qq_bias: bool = False
    use_additive_bias: bool = False
    num_seqs: int = 0
    # Number of wave64 warps per CTA. `BLOCK_M = num_warps * 16` rows are
    # processed per CTA, with each warp owning its own 16-row slice. The
    # online softmax stays per-warp (no cross-warp reduction); the savings
    # come from amortising the Q load, async K/V loads, P_lds publish, and
    # cshuffle epilogue across more lanes. Default `1` preserves the
    # original single-warp behaviour bit-for-bit.
    num_warps: int = 1
    # AMDGPU occupancy hint (``"amdgpu-waves-per-eu"``). Attention is
    # register-pressure-bound; setting this to 2 or 3 forces the
    # backend to tighten VGPR allocation in exchange for higher
    # occupancy. ``None`` keeps the LLVM heuristic.
    waves_per_eu: Optional[int] = None
    # FP8 K/V cache. When ``"fp8e4m3"``, the kernel takes K/V cache
    # pointers as ``ptr<fp8e4m3, global>`` (1 byte/element), uses a
    # sync per-thread load that emits ``cvt_fp8_to_f32 -> fmul k_scale
    # -> cast_f32_to_bf16`` and writes the working dtype (bf16) into
    # LDS. The async DMA path is disabled on this lane because
    # ``raw_ptr_buffer_load_lds`` cannot intercept the scale step. Q is
    # still passed in the working dtype (``self.dtype``), and the rest
    # of the kernel (MFMA, softmax, epilogue) is unchanged.
    kv_storage_dtype: Optional[str] = None
    # FP8 K-in-LDS path (ULP-identical to default, faster). When True
    # (and ``kv_storage_dtype='fp8e4m3'``) the kernel stages K as raw
    # fp8 in LDS instead of dequant-then-store-bf16. Specifically:
    #   - K_lds is allocated as fp8 -> 8 KB instead of 16 KB at T=64/HD=64
    #     (frees 8 KB LDS per CTA; HBM->LDS DMA bytes are halved too).
    #   - The K loader uses async DMA fp8 bytes -> fp8 K_lds (skips the
    #     sync per-thread global_load + fp8->f32 + fmul k_scale + cast
    #     bf16 + smem_store chain we ran before).
    #   - The QK MFMA reads <8 x fp8> from K_lds per lane and dequants
    #     IN-REGISTER via ``cvt_pk_f32_fp8x4`` + ``fmul(k_scale)`` +
    #     ``cvt_pk_bf16_f32`` to produce the same <8 x bf16> B operand
    #     a bf16 K_lds load would have produced. The MFMA itself is still
    #     ``mfma_f32_16x16x32_bf16`` -- Q stays bf16, no Q quantisation.
    #
    # Bit-identical to:
    #   - Our current default path (it stores bf16 K_lds = bf16(fp8 *
    #     k_scale) and then reads bf16; the new path reads fp8 and
    #     applies the same dequant before MFMA -- the bf16 fed to MFMA
    #     is the same).
    #   - Triton's `unified_attention.py` fp8 path
    #     (``K = (K_load.to(tl.float32) * tl.load(k_scale)).to(Q.dtype);
    #     S = qk_scale * tl.dot(Q, K)``).
    # ULP-identical wrt Triton 2D fp8 by construction.
    #
    # A previous incarnation of this flag also cast Q to fp8 and used the
    # native fp8 MFMA. That was abandoned: fp8e4m3 has only 3 mantissa
    # bits, so Q quantisation produced max_abs 0.5-2.7 vs Triton's <0.02
    # baseline -- nowhere near ULP. The flag is retained for the LDS
    # win and the bf16 math is preserved.
    use_fp8_mfma_qk: bool = False
    # Native fp8 PV MFMA. When True, V remains in raw fp8 LDS and
    # softmax probabilities are quantised to fp8 (P*240) before PV.
    # This avoids quantising Q/K for the QK softmax path, so it is the
    # safer FlyDSL-inspired subset: exact bf16 QK logits, native fp8 PV.
    use_fp8_mfma_pv: bool = False
    # Deep-prefetch V: double-buffer V_lds [2,T,HD] and prefetch V[i+1] into
    # the alternate slot during iter i (reusing the K ``cur_buf`` carry), so V
    # gets the same 1-deep cross-iteration prefetch K already has. V was
    # single-buffered (zero V prefetch), exposing V's HBM load latency on the
    # latency-bound long-context no-SW path. Async DMA bypasses registers, so
    # the extra V slot costs only LDS (gfx950 has 160 KB, ~24 KB used), not
    # VGPR -> occupancy-neutral. Default off (golden-safe).
    use_v_double_buffer: bool = False
    # Deep K+V prefetch ring. ``kv_ring_depth`` N>2 allocates K_lds/V_lds as
    # [N,T,HD] and prefetches tile[i+N-1] each iter, so N-1 tiles are in flight.
    # The iter-start full drain s_waitcnt(vmcnt=0) is replaced by a TARGETED
    # partial wait that drains only tile[i] (the oldest), leaving N-2 tiles
    # pending -- this lets a single wave overlap its own KV-load latency across
    # iterations (the load-bearing latency-hide for the occupancy-bound,
    # VGPR-limited long-context path: async DMA bypasses VGPR so deeper rings
    # are occupancy-neutral; fp8 K/V halve LDS so N can grow). N==2 reproduces
    # the current double-buffer + full-drain schedule byte-for-byte (golden-safe
    # default). Supersedes use_v_double_buffer (which is N==2 with a V prefetch).
    kv_ring_depth: int = 2
    # CK-Tile-derived staggered iter-start wait (lever 1 from CK Tile ISA
    # analysis). The depth-2 V-double-buffer schedule issues the per-iter
    # prefetches as V[i+1] THEN K[i+1] into the alternate slot, so at the next
    # iter-start K[i] is the NEWEST in-flight op and making it LDS-visible for QK
    # requires draining V[i] too -> a FULL drain s_waitcnt(vmcnt=0,lgkmcnt=0)
    # that serializes the loop (CK Tile's QRKSVSAsync instead issues K first and
    # uses staggered partial lgkmcnt waits so the QK MFMA fires as soon as K's
    # ds-write retires, leaving V in flight). When set (V_DOUBLE_BUF only), the
    # per-iter prefetch order is flipped to K[i+1] THEN V[i+1] (K older), and the
    # iter-start full drain becomes a PARTIAL wait that drains only K[i]
    # (``kv_calls_per_tile`` pending) while leaving V[i] streaming -- V is
    # consumed later at the PV partial-wait. Occupancy-neutral (async DMA bypasses
    # VGPR). Default off (golden-safe); the dispatcher enables it for the
    # single-batch d128 short-prefill cohort where it measurably helps.
    use_staggered_iter_wait: bool = False
    # CK-Tile-derived sched_barrier steering (lever 3 from CK Tile). CK Tile places
    # ``__builtin_amdgcn_sched_barrier(mask)`` directives to fence the LLVM
    # post-RA scheduler so the QK MFMA cluster stays packed and the next-tile
    # async prefetch VMEM is not hoisted into the MFMA window. When set, a
    # ``sched_barrier`` is emitted between the QK MFMA cluster and the post-QK
    # K/V prefetch issue. The mask selects which instruction classes may still
    # reorder across the fence (``sched_barrier_mask``; 0 == hard barrier).
    # NOTE: prior gfx950 experiments with ``sched_group_barrier`` GROUPING hints
    # regressed prefill ~50% (the grouping over-constrains attention's
    # mask+softmax+PV pattern); this is the simpler ORDERING fence. Default off;
    # the dispatcher enables it only where it measurably helps. Golden-safe off.
    use_sched_barrier: bool = False
    # Mask passed to the lever-3 sched_barrier. 0 = full ordering barrier
    # (nothing reorders across). Bit flags follow the AMDGPU sched_barrier ABI
    # (e.g. allow VALU/SALU/MFMA/DS to move). Only consulted when
    # ``use_sched_barrier`` is set.
    sched_barrier_mask: int = 0
    # VGPR-reduction experiment [TESTED: dead end, kept gated]. Re-read Q from a
    # DEDICATED Q_lds inside the QK loop instead of holding the Q tile in
    # ``Q32_reg`` VGPRs. Hypothesis was that freeing ~32 archVGPR lifts the
    # archVGPR-limited occupancy. MEASURED (ns26 no-SW): archVGPR 128->127 only
    # (the Q hold is NOT the binding peak -- that's the PV accumulator + softmax
    # state during the PV phase, where Q32_reg isn't live), and the dedicated
    # Q_lds adds +16 KB -> LDS-limited at the same 4 wg/CU. Net: bit-identical
    # but ~9% SLOWER (extra per-iter Q LDS reads, no occupancy gain). The real
    # VGPR peak is the PV acc; only AGPR-form MFMA (inline-asm, scheduler-forfeit
    # slow) or an algorithmic redesign moves it. Default off (golden-safe).
    use_q_reread: bool = False
    # Experimental in-place improvement for the existing 16x16x32 path:
    # keep softmax P in registers and permute the MFMA-C distribution into
    # the PV MFMA-A distribution, instead of publishing P to P_lds and
    # reading it back. This targets the same fundamental hot-loop overhead
    # as the 32x32 rewrite, but applies to the current production geometry.
    # v1 is intentionally restricted to bf16/no-bias/no-window until parity
    # is proven broadly.
    use_register_pv: bool = False
    # Walk query blocks longest-first: grid row ``y`` computes query block
    # ``num_q_blocks - 1 - y``. Under causal masking a block's cost grows with
    # its index, so the dynamically scheduled grid starts the longest blocks
    # first and leaves the cheapest ones for the tail. The launch grid is
    # unchanged; the order is a bijection, so outputs are identical.
    use_qblock_reverse: bool = False
    # ``T`` (per-CTA-iter KV-tile size in tokens). When ``None``, the
    # kernel uses ``T = block_size`` (one paged-KV cache block per
    # iter, matching the AITER decode path). Setting ``tile_size > block_size``
    # makes each iter walk multiple consecutive ``block_table`` entries
    # and amortizes the outer loop overhead — this is what unlocks
    # Triton-class prefill throughput (Triton 2D uses ``TILE_SIZE=64``
    # with ``BLOCK_M=128``). ``tile_size`` must be a positive multiple
    # of ``block_size`` (so the descriptor's multi-block decomposition
    # is well-defined) and ``T * head_size >= num_warps * 64 * 8``
    # (the async-DMA call carries one wave's lane-contiguous payload).
    tile_size: Optional[int] = None
    # Per-warp M-dimension tile size. Default is one ``MFMA_M`` atom
    # (16 rows) per warp. Setting this to 32 stacks two ``MFMA_M=16``
    # atoms per warp so each warp's QK / PV phase processes twice the
    # rows -- matching Triton's prefill config (``BLOCK_M=128`` with
    # ``num_warps=4`` ⇒ each warp owns 32 rows). The accumulator,
    # ``m`` / ``l`` running stats, and mask/softmax loops then iterate
    # over ``REGS_PER_LANE = block_m_per_warp / 4`` register slots
    # per lane instead of 4. The LDS budget grows with ``BLOCK_M``
    # (``Q_lds``, ``P_lds``, ``Acc_lds``), so ``block_m_per_warp=32``
    # crosses gfx950's 3 → 2 WGs/CU threshold for the prefill workload.
    # Only ``{16, 32}`` are supported; 32 requires ``num_warps``
    # in ``{1, 2, 4}`` so total threads stay within the 1024 CTA cap.
    #
    # **Measured (gfx950, bf16, HD=64, BS=32, T=64)**: ``block_m_per_warp=32``
    # with ``num_warps=4`` (BLOCK_M=128) was 1.6-2.0× SLOWER than the
    # default on every prefill shape we tested, because the doubled
    # ``Q_lds`` + ``P_lds`` + ``Acc_lds`` push the kernel from 3 → 2
    # WGs/CU. The per-CTA throughput gain from bigger BLOCK_M is
    # cancelled by the occupancy loss. The knob is kept exposed for
    # future workloads (e.g. HD=128 or shapes with different LDS
    # budgets) where the trade-off might flip. See
    # the out-of-tree ``probe_blockm32_perf.py`` for the sweep.
    block_m_per_warp: int = 16
    # Migrate the in-place tiled 2D kernel from the old 16x16x32 MFMA
    # geometry to the CK Tile / Triton long-prefill geometry:
    #
    #   - per warp: M=32 rows, N=32 columns, K-step=16
    #   - accumulator: <16 x f32> per lane
    #   - row layout: rows are wholly contained within one 32-lane half
    #
    # This flag is deliberately in the main spec rather than a separate
    # "fast path" module. It lets us replace the existing QK -> softmax
    # -> PV pipeline in controlled stages while keeping the current
    # production kernel available until the new layout is fully parity-
    # clean. Once the migration is complete, this becomes the default for
    # long-prefill and the old 16x16x32 body can be removed.
    use_mfma_32x32: bool = False
    # Experimental orientation for the 32x32 migration. The first 32x32
    # prototype computed ``S = Q @ K^T`` and therefore still needed a
    # cross-lane reduction over K columns. Triton/CK Tile's efficient
    # shape is better understood as computing ``S^T = K @ Q^T``:
    # one lane owns one query column and 16 key positions, so the softmax
    # K-axis mostly lives in registers. This flag tracks that orientation
    # independently while it is brought up.
    use_transposed_qk_32x32: bool = False
    # Slab-granularity K_lds pad: pad the K_lds allocation once per 2-row
    # async-DMA slab (pad width ``kq_lds_pad_halves``) to break the row-aliased
    # bank conflict on the QK K read (drops ``SQ_LDS_BANK_CONFLICT``). DMA-safe
    # and numerics-preserving -- the async-DMA K write and the ``smem_load_vN``
    # read use the same padded addressing. The padded LDS stays within the
    # 2-WG/CU budget (<= 80 KB/WG). Enabled by the D256 gfx950 fast route
    # (``kq_lds_pad_halves=16``) for a ~25% Sq8192 latency win.
    use_kq_lds_pad: bool = False
    # Pad width in halves for the slab-granularity K_lds pad (must be a multiple
    # of 8 to keep ds_read/ds_write b128 16-byte alignment; 0 lays out no pad).
    # Only used when ``use_kq_lds_pad`` is set.
    kq_lds_pad_halves: int = 8
    # Transposed 32x32 softmax has one online-softmax state per query lane,
    # not one per output-dimension accumulator register. Keep a single m/l
    # loop-carried state and broadcast alpha across the 16 output regs.
    use_transposed_scalar_state: bool = False
    # Hoist query-row invariants used by the transposed 32x32 score/mask path
    # out of the per-reg/per-tile score loop.
    use_transposed_invariant_hoist: bool = False
    # Compute query-row mask invariants once per KV iteration for the
    # transposed 32x32 path, instead of once per score register.
    use_transposed_mask_once: bool = False
    # Experiment: orient PV so each 32-lane half consumes only P rows it owns
    # and read matching V rows through two half-local transpose LDS reads. This
    # targets the transposed path's lane^32 P fetches.
    use_transposed_half_local_pv: bool = False
    # Opt-in scheduling cleanup for the 32x32 path: skip the legacy 16x16 Q
    # register gather and its Q_ALIAS_K drain barrier. R4 consumes Q32_reg
    # exclusively, so the old Q_reg values are dead on that path.
    use_mfma32_skip_legacy_qreg: bool = False
    # No-SW/no-bias transposed-softmax experiment: collapse the causal and
    # prefix masks into one per-score compare against min(causal, prefix_tail)
    # and hoist the MFMA row base used by all 16 score registers in a lane.
    use_transposed_mask_limit: bool = False
    # Experimental two-KV-tile online-softmax group for the transposed 32x32 R4
    # path. The prototype computes S/P for two consecutive KV tiles against one
    # shared m_new, then runs PV for both tiles while scaling the loop-carried
    # output accumulator only once. Kept opt-in until parity/perf are proven.
    use_grouped_kv2_softmax: bool = False
    # Prototype fast path for the paged-KV byte descriptor on the hot R4 shape:
    # bf16, h64kv8, HD=64, BS=32, T=64, nw=4. In that geometry each async DMA
    # call covers exactly one 32-token cache block, so the K/V loaders can emit
    # two direct block-table loads per tile and simple shift/add byte arithmetic
    # instead of the generic TensorDescriptor transform DAG.
    use_fast_paged_kv_desc: bool = False
    # 64-bit paged-KV addressing. The default load path puts the full byte
    # offset (incl. ``physical_block * block_stride``) in a 32-bit buffer
    # voffset, which overflows for paged caches > 2 GiB (~65 K bf16 / ~131 K
    # fp8 blocks) and silently corrupts loads. When True, the per-block
    # ``physical_block`` offset is folded into a 64-bit buffer *base* (small
    # within-block voffset) so any cache size is addressable. It costs a
    # per-call ``make_buffer_rsrc`` so the dispatcher only enables it when the
    # cache actually exceeds the 2 GiB cap (see _enable_i64_kv_addr).
    use_i64_kv_addr: bool = False
    # Experimental schedule: issue the current V async copy immediately after
    # the iter-start K drain/barrier, before QK. This gives V the whole QK plus
    # softmax window to arrive; the next-K prefetch is still issued after QK so
    # the partial wait before PV can leave only next K pending.
    use_early_v_schedule: bool = False
    # Backend residency experiment for accumulator-touching 32x32 attention:
    # request zero AGPR allocation so LLVM selects VGPR-form MFMA and avoids
    # AGPR<->VGPR copies around the online-softmax/PV accumulator scaling.
    use_agpr_alloc_zero: bool = False
    # K single-buffer for the standard (V-single-buffer) d128 schedule.
    # K_lds collapses from 2 slots to 1, halving K LDS so a LARGER tile (T=64)
    # fits the 32 KB / 2-WG/CU budget at HD=128. The next-K prefetch is moved
    # to AFTER the PV-wait s_barrier (where all of QK[i]'s ds_reads are drained)
    # so writing K[i+1] into the single slot cannot WAR-race QK[i]'s reads --
    # this is the documented gfx942-naive-single-buffer race, avoided here by
    # the reorder. Scoped to the no-ring / no-grouped / no-fp8 / V-single-buffer
    # path (the S>=2048 single-batch d128 cohort). Default OFF (golden-safe).
    use_k_single_buffer: bool = False
    # VGPR-frugal BLOCK_M=128 transposed-2D prefill body. Gathers the
    # per-lane Q32 MFMA operand DIRECTLY from global memory into VGPRs (the
    # Triton ``unified_attention_2d`` choice) instead of bouncing Q through an
    # LDS staging slab (``Q_lds``). This (a) FREES the entire ``Q_lds``
    # allocation -- at BLOCK_M=128/HD=128 that is 32 KB of LDS -- and (b)
    # removes the cooperative Q->LDS store loop + its barrier. Combined with
    # ``use_k_single_buffer`` it lets the BLOCK_M=128/T=64 d128 body reach the
    # K(16 KB)+V(16 KB)=32 KB LDS budget that Triton runs at, WITHOUT the
    # ``block_m <= tile_size`` restriction (Q no longer needs to fit in the K
    # slot because it never touches LDS). The Q operand fed to the QK MFMA is
    # bit-identical to the LDS-staged path (same (token,head,dim) elements,
    # same <8 x dtype> packing) -- it is purely a load-source change. Requires
    # the transposed 32x32 path (use_mfma_32x32 + use_transposed_qk_32x32) and
    # is mutually exclusive with use_q_reread (which needs a surviving Q_lds)
    # and the fp8 KV / native-fp8 QK paths (Q stays in the working dtype).
    # Default OFF (golden-safe).
    use_q_direct_reg: bool = False
    # STEP 2 lever: MFMA<->softmax interleave hint for the transposed-32x32 d128
    # body. The diagnosed remaining gap vs Triton-2D on the d128 GQA-8 prefill
    # body is the MFMA SCHEDULE: a ~335-instruction inter-MFMA gap (vs Triton's
    # ~155) opens up in the softmax/mask VALU stretch that sits BETWEEN the QK
    # MFMA cluster (ST32) and the PV MFMA cluster -- it holds the causal-mask
    # cndmasks, the per-element scale fmul, the exp2 chain, and the max/sum
    # reductions, all MFMA-idle. Triton hides this window by interleaving QK/PV
    # MFMAs INTO it. When set, this flag asks the LLVM post-RA scheduler to do
    # the same via ``__builtin_amdgcn`` hints emitted around the QK/softmax/PV
    # clusters. The concrete hint is selected by ``softmax_interleave_mode``:
    #   0 = iglp_opt(0)  (canned GEMM MFMA interleave at loop top)
    #   1 = iglp_opt(1)  (canned attention-style interleave at loop top)
    #   2 = sched_group_barrier grouping: emit alternating
    #       (MFMA, VALU) sched_group_barrier groups across the softmax block so
    #       the scheduler is free to (and asked to) pull MFMA work into the VALU
    #       window. ``softmax_interleave_groups`` sets the group count.
    # Plain ``sched_barrier`` is known to make this WORSE (it FENCES rather than
    # interleaves) so it is intentionally not one of the modes. Requires the
    # transposed 32x32 path (use_mfma_32x32 + use_transposed_qk_32x32). Mutually
    # exclusive with use_sched_barrier (the two steer the scheduler in opposite
    # directions). Default OFF (golden-safe); the default build is byte-identical
    # to the pre-STEP-2 baseline.
    use_softmax_mfma_interleave: bool = False
    # Hint selector for ``use_softmax_mfma_interleave`` (see above). 0/1 select
    # iglp_opt level; 2 selects sched_group_barrier grouping. Only consulted when
    # ``use_softmax_mfma_interleave`` is set.
    softmax_interleave_mode: int = 1
    # Number of (MFMA, VALU) alternation groups for mode 2. Only consulted when
    # ``use_softmax_mfma_interleave`` is set and ``softmax_interleave_mode == 2``.
    softmax_interleave_groups: int = 4
    # STEP 2 lever (re-try of the reverted full-tile mask peel). Splits the KV
    # loop into a full-tile phase (causal mask elided -- provably a no-op since
    # ``select(true, s, -inf) == s``) followed by a masked boundary phase, so the
    # per-element causal-mask ``v_cndmask`` VALU is emitted only for the boundary
    # tiles. The reverted experiment was ~7% SLOWER at BLOCK_M=32 because the
    # kernel was occupancy-bound and the duplicated body cost more I-cache than
    # the masking VALU it saved. The VGPR-frugal BLOCK_M=128 body
    # (use_q_direct_reg + use_k_single_buffer) flips the kernel to VALU-bound at
    # matched occupancy, so the peel can finally pay off there. Requires the
    # no-SW transposed-32x32 combo (TRANSPOSED_MASK_LIMIT). Default OFF
    # (golden-safe; the single-loop body is byte-identical).
    use_mask_phase_split: bool = False
    # Top-left causal: the unshifted ``key_pos <= query_pos`` diagonal, with the
    # query position local to each sequence. Default (False) keeps the paged
    # bottom-right diagonal ``context_len = seq_len - q_len``; True pins
    # ``context_len = 0`` so every bound derived from it (per-element mask, tile
    # skip, peel split, sliding window, ALiBi/qq-bias offsets) follows.
    causal_top_left: bool = False
    # Right bound of the attention band: key ``k`` is visible to the query at
    # diagonal position ``d`` iff ``k <= d + right_bound``. 0 (default) is causal,
    # R > 0 lets a query see R keys ahead of its diagonal, -1 is unbounded (no
    # upper bound: with ``sliding_window == 0`` that is full attention). ``d`` is
    # ``context_len + query_pos`` and ``sliding_window`` still bounds ``d - k``, so
    # ``(sliding_window, right_bound)`` is the cuDNN ``(left, right)`` band relative
    # to the alignment chosen by ``causal_top_left``. Not combinable with ALiBi /
    # QQ-bias, whose offsets are defined on the causal diagonal.
    right_bound: int = 0
    # emit_lse: also write the natural-log softmax normalizer (LSE) as FP32
    #   [total_q, num_query_heads, 1] through a trailing ``lse_ptr`` argument.
    #   Off by default; off emits no new IR, so shipped kernels are unchanged.
    emit_lse: bool = field(default=False, kw_only=True)
    # lse_layout: "token_major" is the [total_q, num_query_heads, 1] order above.
    #   "head_major" stores each sequence as [num_query_heads, q_len] from element
    #   cu_q_start * num_query_heads, i.e. [B, Hq, S, 1] for equal-length
    #   sequences (the hipDNN SDPA stats tensor). Needs emit_lse.
    lse_layout: str = field(default="token_major", kw_only=True)
    # runtime_flags: compiled-in features whose code is switched on or off per launch
    #   by a bit of a trailing i32 ``runtime_flags`` kernarg (rocke.helpers.runtime_params).
    #   "sinks" and "emit_lse" gate a uniform branch in the prologue / epilogue;
    #   "softcap", "additive_bias", "alibi" and "qq_bias" are loop-unswitched above the
    #   KV loop (one loop copy per on/off combination). Each name needs its feature
    #   compiled in. Empty (the default) emits no flag kernarg and no gate IR.
    runtime_flags: tuple[str, ...] = field(default=(), kw_only=True)
    # runtime_profiles: k-way selection over the loop features in runtime_flags, instead of
    #   one loop copy per on/off combination. Each profile lists the loop features on in one
    #   loop copy; the launcher passes the exact flag word of a listed profile, and the last
    #   profile is the fallback arm. Default off.
    runtime_profiles: tuple[tuple[str, ...], ...] = field(default=(), kw_only=True)
    # runtime_branch_before_prefetch: emit the loop-unswitch branch before the first tile's
    #   K/V prefetch (inside each arm) instead of after it. Default off.
    runtime_branch_before_prefetch: bool = field(default=False, kw_only=True)
    # runtime_merged_score_bias: one loop copy holds the additive-bias, ALiBi and QQ-bias paths,
    #   each weighted by its flag bit (bias and QQ lane masks ANDed with the flag; the ALiBi slope
    #   is zero when its flag is clear), so the loop has two copies (off, merged). Default off.
    runtime_merged_score_bias: bool = field(default=False, kw_only=True)
    # runtime_mask_limit_split: the in-loop feature copies run the transposed path without the
    #   mask-limit / mask-once knobs (features reject them), while the all-OFF copy keeps the
    #   spec's own knobs. Feature code is compiled in only for those copies. Default off.
    runtime_mask_limit_split: bool = field(default=False, kw_only=True)
    # runtime_selector: how runtime_flags pick the KV-loop copy. "unswitch" (default): nested uniform
    #   branches, one per feature (2**n copies, n branches per request). "cjump": one scf.index_switch on
    #   the flags word, which the LLVM lowering emits as one switch. With runtime_cjump_profiles empty, a
    #   copy per flags word (2**n); with profiles, one copy per listed profile, the last one the fallback
    #   for any other word (the host passes a listed word, as runtime_profiles).
    runtime_selector: str = field(default="unswitch", kw_only=True)
    runtime_cjump_profiles: tuple[tuple[str, ...], ...] = field(
        default=(), kw_only=True
    )
    # presence_mode: run-time gate form for compiled-in presence
    # features. "static" is the shipped build (no gate IR). See _presence_gate.py.
    presence_mode: str = field(default="static", kw_only=True)

    def __post_init__(self):
        # Every flag changes the kernel or its ABI: a truthy non-bool such as
        # "false" must be refused, not read as True.
        require_annotated_bool_fields(self)
        if self.presence_mode not in _pg.MODES:
            raise ValueError(
                f"presence_mode must be one of {_pg.MODES}, got {self.presence_mode!r}"
            )
        if self.presence_mode != "static" and self.runtime_flags:
            raise ValueError(
                "presence_mode and runtime_flags are exclusive: a spec gates its features one way"
            )
        if self.lse_layout not in UNIFIED_LSE_LAYOUTS:
            raise ValueError(
                f"lse_layout must be one of {UNIFIED_LSE_LAYOUTS}, "
                f"got {self.lse_layout!r}"
            )
        if self.lse_layout != "token_major" and not self.emit_lse:
            raise ValueError(f"lse_layout={self.lse_layout!r} requires emit_lse")
        for name in self.runtime_flags:
            if name not in RUNTIME_FLAG_FIELDS:
                raise ValueError(
                    f"runtime_flags entry {name!r} is not runtime-switchable; "
                    f"one of {tuple(RUNTIME_FLAG_FIELDS)}"
                )
            if not getattr(self, RUNTIME_FLAG_FIELDS[name]):
                raise ValueError(
                    f"runtime_flags {name!r} needs {RUNTIME_FLAG_FIELDS[name]}=True: "
                    "the feature is compiled in and the flag switches it per launch"
                )
        RuntimeFlags(self.runtime_flags)
        if self.runtime_profiles:
            union = {n for prof in self.runtime_profiles for n in prof}
            if len(set(self.runtime_profiles)) != len(self.runtime_profiles) or (
                union != set(self.runtime_flags) or not union <= set(RUNTIME_LOOP_FLAGS)
            ):
                raise ValueError(
                    "runtime_profiles needs distinct profiles, and runtime_flags equal to "
                    "the loop features they name (softcap, additive_bias, alibi, qq_bias)"
                )
        if self.runtime_branch_before_prefetch and not (
            set(self.runtime_flags) & set(RUNTIME_LOOP_FLAGS)
        ):
            raise ValueError(
                "runtime_branch_before_prefetch needs a loop-unswitched runtime flag"
            )
        if self.runtime_merged_score_bias and (
            set(self.runtime_flags) != {"additive_bias", "alibi", "qq_bias"}
            or self.runtime_profiles
        ):
            raise ValueError(
                "runtime_merged_score_bias needs runtime_flags = additive_bias, alibi, qq_bias "
                "and no runtime_profiles"
            )
        if self.runtime_mask_limit_split:
            if not (
                self.use_transposed_mask_limit
                and not self.use_transposed_invariant_hoist
                and not self.use_mask_phase_split
                and self.runtime_flags
                and set(self.runtime_flags) <= set(RUNTIME_LOOP_FLAGS)
                and not self.runtime_profiles
                and not self.runtime_merged_score_bias
            ):
                raise ValueError(
                    "runtime_mask_limit_split needs use_transposed_mask_limit, no invariant hoist, "
                    "no mask-phase split, and runtime_flags of loop features only"
                )
        if self.runtime_selector not in ("unswitch", "cjump"):
            raise ValueError(
                "runtime_selector must be 'unswitch' or 'cjump', got "
                f"{self.runtime_selector!r}"
            )
        if self.runtime_selector == "cjump":
            if not (
                self.runtime_flags
                and set(self.runtime_flags) <= set(RUNTIME_LOOP_FLAGS)
            ):
                raise ValueError(
                    "runtime_selector='cjump' needs runtime_flags of loop features only"
                )
            if self.runtime_profiles or self.runtime_merged_score_bias:
                raise ValueError(
                    "runtime_selector='cjump' excludes runtime_profiles and runtime_merged_score_bias"
                )
            profiles = self.runtime_cjump_profiles
            if profiles and (
                len(set(profiles)) != len(profiles)
                or not all(set(p) <= set(self.runtime_flags) for p in profiles)
            ):
                raise ValueError(
                    "runtime_cjump_profiles needs distinct profiles of runtime_flags names"
                )
        elif self.runtime_cjump_profiles:
            raise ValueError("runtime_cjump_profiles needs runtime_selector='cjump'")
        if self.kq_lds_pad_halves < 0:
            raise ValueError(
                "KQ LDS pad width failed - "
                f"kq_lds_pad_halves={self.kq_lds_pad_halves}, expected >= 0 "
                "(0 lays out no pad)"
            )
        if self.right_bound < -1:
            raise ValueError(
                f"right_bound must be >= -1 (-1 = unbounded), got {self.right_bound}"
            )
        # Both band bounds stay below I32_FAR so every i32 band term fits: the
        # right side's _upper_lim/_upper_ok (causal_lim + RIGHT) and
        # const_i32(bm1_div_nqk + 1 + RIGHT), and the left side's window literal and
        # first_allowed_key. Relies on KV lengths < I32_FAR (unchecked).
        ok, why = is_unified_band_below_i32_far(
            sliding_window=self.sliding_window, right_bound=self.right_bound
        )
        if not ok:
            raise ValueError(why)
        if self.right_bound != 0 and (self.use_alibi or self.use_qq_bias):
            raise ValueError(
                "right_bound != 0 is incompatible with use_alibi / use_qq_bias "
                "(their offsets are defined on the causal diagonal)"
            )
        if self.num_warps not in (1, 2, 4, 8):
            raise ValueError(
                f"num_warps must be 1, 2, 4, or 8 (got {self.num_warps}). "
                f"Other counts would need new MFMA distribution logic. "
                f"num_warps=8 (BLOCK_M=128, THREADS=512) matches the BLOCK_M "
                f"the production Triton 2D kernel uses for high-q prefill "
                f"shapes; both are well within gfx950's 1024-thread CTA cap."
            )
        if self.block_m_per_warp not in (16, 32):
            raise ValueError(
                f"block_m_per_warp must be 16 or 32 (got {self.block_m_per_warp})."
            )
        if self.block_m_per_warp == 32 and self.num_warps not in (1, 2, 4):
            raise ValueError(
                f"block_m_per_warp=32 requires num_warps in {{1,2,4}} "
                f"(got {self.num_warps}); the 8-warp variant would exceed "
                f"the 1024-thread CTA cap with 32 rows per warp."
            )
        if self.use_mfma_32x32:
            if self.block_m_per_warp != 32:
                raise ValueError(
                    "use_mfma_32x32 requires one 32-row MFMA atom per warp - "
                    f"block_m_per_warp={self.block_m_per_warp}, expected 32"
                )
            if self.tile_size_eff % 32 != 0:
                raise ValueError(
                    "use_mfma_32x32 requires whole 32-row tiles - "
                    f"tile_size={self.tile_size_eff} (block_size when unset), "
                    "expected a multiple of 32"
                )
            if self.head_size % 16 != 0:
                raise ValueError(
                    "use_mfma_32x32 requires whole 16-element head steps - "
                    f"head_size={self.head_size}, expected a multiple of 16"
                )
        if self.use_transposed_qk_32x32 and not self.use_mfma_32x32:
            raise ValueError(
                "use_transposed_qk_32x32 requires the 32x32 MFMA atom - "
                "use_mfma_32x32=False, expected True"
            )
        ok, reason = validate_transposed_sub_knobs(self)
        if not ok:
            raise ValueError(reason)
        ok, reason = validate_skip_legacy_qreg(self)
        if not ok:
            raise ValueError(reason)
        ok, reason = validate_transposed_softmax_valu_opts(
            self, runtime_score_features=self.runtime_mask_limit_split
        )
        if not ok:
            raise ValueError(reason)
        # The additive bias is added only on the 16x16 and the plain transposed
        # 32x32 score paths, outside the transposed softmax VALU opts and the
        # grouped-KV2 softmax; one refusal per knob that leaves those paths.
        # A runtime mask-limit split gates the bias per launch and is exempt.
        if self.use_additive_bias and not self.runtime_mask_limit_split:
            for knob in (
                "use_transposed_mask_limit",
                "use_transposed_invariant_hoist",
                "use_transposed_mask_once",
            ):
                if getattr(self, knob):
                    raise ValueError(
                        f"{_BIAS_REFUSAL} - {knob}=True, expected False "
                        f"({_BIAS_SCORE_PATHS})"
                    )
            if not score_path_adds_bias(
                use_mfma_32x32=self.use_mfma_32x32,
                use_transposed_qk_32x32=self.use_transposed_qk_32x32,
            ):
                raise ValueError(
                    f"{_BIAS_REFUSAL} - use_transposed_qk_32x32=False with "
                    f"use_mfma_32x32=True, expected True ({_BIAS_SCORE_PATHS})"
                )
        ok, reason = validate_grouped_kv2_and_early_v(self)
        if not ok:
            raise ValueError(reason)
        if self.use_grouped_kv2_softmax and self.use_additive_bias:
            raise ValueError(
                f"{_BIAS_REFUSAL} - use_grouped_kv2_softmax=True, expected False "
                "(the grouped-KV2 softmax does not add the bias)"
            )
        if self.use_v_double_buffer:
            # v1 wires the V[i+1] prefetch through both the early-V and the
            # post-QK issue sites + the 2x partial-wait before PV. Grouped-KV2
            # and the FP8 sync loader (which has no in-flight async work) are
            # out of scope for v1.
            if self.use_grouped_kv2_softmax:
                raise ValueError("use_v_double_buffer does not support grouped_kv2")
            if self.kv_storage_dtype is not None:
                raise ValueError("use_v_double_buffer v1 does not support FP8 KV")
        if self.use_staggered_iter_wait:
            # Lever 1 is wired only on the V-double-buffer schedule (it flips
            # that path's per-iter K/V prefetch order and partial-waits the
            # iter-start drain). The early-V, grouped-KV2 and FP8 paths have
            # their own wait structure and are out of scope for v1.
            if not self.use_v_double_buffer:
                raise ValueError("use_staggered_iter_wait requires use_v_double_buffer")
            if self.use_grouped_kv2_softmax:
                raise ValueError("use_staggered_iter_wait does not support grouped_kv2")
            if self.kv_storage_dtype is not None:
                raise ValueError("use_staggered_iter_wait v1 does not support FP8 KV")
            if self.use_early_v_schedule:
                raise ValueError(
                    "use_staggered_iter_wait does not support use_early_v_schedule"
                )
        if self.use_q_reread:
            # The re-read path is wired only through the transposed-32x32 QK
            # MFMA (the combo). It reads Q from the dedicated Q_lds.
            if not (self.use_mfma_32x32 and self.use_transposed_qk_32x32):
                raise ValueError("use_q_reread requires the transposed-32x32 path")
            if self.kv_storage_dtype is not None:
                raise ValueError("use_q_reread v1 does not support FP8 KV")
        if self.use_q_direct_reg:
            # direct-to-register Q gather (Triton-style). Wired only on the
            # transposed-32x32 QK MFMA path (the only path that consumes Q32_reg).
            if not (self.use_mfma_32x32 and self.use_transposed_qk_32x32):
                raise ValueError(
                    "use_q_direct_reg requires the transposed-32x32 path "
                    "(use_mfma_32x32 + use_transposed_qk_32x32)"
                )
            if self.use_q_reread:
                raise ValueError(
                    "use_q_direct_reg is mutually exclusive with use_q_reread "
                    "(direct-reg never stages Q in LDS; re-read needs a Q_lds)"
                )
            if self.kv_storage_dtype is not None:
                raise ValueError("use_q_direct_reg v1 does not support FP8 KV")
            if self.use_fp8_mfma_qk:
                raise ValueError(
                    "use_q_direct_reg v1 does not support native-fp8 QK "
                    "(Q stays in the working dtype)"
                )
        if self.use_mask_phase_split:
            # The two-phase full-tile peel is wired only on the no-SW
            # transposed-32x32 combo (it relies on TRANSPOSED_MASK_LIMIT's
            # skip_mask path). The masked single-loop body remains the default.
            if not (
                self.use_mfma_32x32
                and self.use_transposed_qk_32x32
                and self.use_transposed_mask_limit
            ):
                raise ValueError(
                    "use_mask_phase_split requires the transposed-32x32 "
                    "mask_limit combo path"
                )
            if self.sliding_window > 0:
                raise ValueError(
                    "use_mask_phase_split requires no sliding window "
                    "(the peel assumes a monotone causal bound)"
                )
        if self.kv_ring_depth not in (2, 3):
            # Only the depth-2 (current double-buffer) and depth-3 (deep K
            # prefetch ring) schedules are wired. N>3 would need a wider
            # iter_arg carry + deeper staggered-wait accounting and is not built.
            raise NotImplementedError(
                f"kv_ring_depth must be 2 or 3 (got {self.kv_ring_depth})"
            )
        if self.kv_ring_depth == 3:
            # The depth-3 K ring is wired ONLY on the no-fp8, no-grouped,
            # V-single-buffer transposed-32x32 combo path -- the d128 prefill
            # cohort where it composes with the small-tile 2-WG/CU occupancy win
            # (K_lds[3] + V_lds[1] stays <= 32 KB at T=block_size). The ring
            # prefetches K[i], K[i+1], K[i+2] (3 slots) and uses a staggered
            # iter-start partial wait so QK fires as soon as K[i]'s ds-writes
            # retire while K[i+1]/K[i+2] stream. Reject the unsupported combos
            # loudly rather than silently emit a depth-2 schedule.
            if self.kv_storage_dtype is not None:
                raise ValueError("kv_ring_depth=3 does not support FP8 KV")
            if self.use_grouped_kv2_softmax:
                raise ValueError("kv_ring_depth=3 does not support grouped_kv2")
            if self.use_v_double_buffer:
                raise ValueError(
                    "kv_ring_depth=3 requires V single-buffer (keeps LDS <= 32 KB "
                    "for 2 WG/CU); V prefetch is the depth-2 use_v_double_buffer path"
                )
            if self.use_early_v_schedule:
                raise ValueError("kv_ring_depth=3 does not support early_v_schedule")
            if self.use_staggered_iter_wait:
                raise ValueError(
                    "kv_ring_depth=3 has its own staggered wait; "
                    "do not combine with use_staggered_iter_wait"
                )
            if not (self.use_mfma_32x32 and self.use_transposed_qk_32x32):
                raise ValueError(
                    "kv_ring_depth=3 requires the transposed-32x32 combo path"
                )
        if self.use_k_single_buffer:
            # K single-buffer is wired ONLY on the standard V-single-buffer
            # schedule (the `else` path). It collapses K_lds 2 slots -> 1 and
            # re-issues K[i+1] AFTER the PV-wait barrier (slot-free) to avoid the
            # WAR race. Reject combos that own the K buffer differently.
            if self.use_v_double_buffer:
                raise ValueError(
                    "use_k_single_buffer requires V single-buffer (it shares the "
                    "post-PV K re-issue point; V double-buffer uses a different "
                    "K/V prefetch schedule)"
                )
            if self.kv_ring_depth != 2:
                raise ValueError(
                    "use_k_single_buffer is incompatible with kv_ring_depth!=2 "
                    "(the ring owns >2 K slots)"
                )
            if self.use_grouped_kv2_softmax:
                raise ValueError(
                    "use_k_single_buffer does not support grouped_kv2 (needs 2 K "
                    "tiles resident for the dual-tile QK)"
                )
            if self.kv_storage_dtype is not None:
                raise ValueError("use_k_single_buffer v1 does not support FP8 KV")
            if self.use_early_v_schedule:
                raise ValueError(
                    "use_k_single_buffer does not support early_v_schedule"
                )
            if self.use_staggered_iter_wait:
                raise ValueError(
                    "use_k_single_buffer does not support staggered_iter_wait"
                )
            # With a single K slot, Q can still alias K_lds[0] but MUST fit in
            # that one slot (block_m <= tile_size) -- the dual-slot Q spill
            # (Q_USES_DUAL_SLOT) would write into the non-existent K_lds[1].
            # For the d128 cohort BLOCK_M = num_warps*16 (or 2x for mw32) == T.
            # EXCEPTION: with use_q_direct_reg, Q is gathered straight
            # from global into VGPRs and never aliases the K slot, so the
            # block_m <= tile_size constraint does not apply -- BLOCK_M=128
            # with T=64 is allowed (K_lds[1]=16 KB + V_lds[1]=16 KB = 32 KB).
            if self.block_m > self.tile_size_eff and not self.use_q_direct_reg:
                raise ValueError(
                    "use_k_single_buffer requires block_m <= tile_size (Q must "
                    f"fit in the single K slot; got block_m={self.block_m}, "
                    f"tile_size={self.tile_size_eff}). Set use_q_direct_reg to "
                    "lift this (Q is then gathered to VGPRs, never to the K slot)."
                )
            # Q staged in this K slot is written and read with unpadded
            # (row, col) addressing, which does not match a laid-out K slab
            # pad. A pad the kernel does not lay out is inert, so only a
            # laid-out one is refused.
            if self.kq_lds_pad_slab_rows and self.q_staged_in_k_lds:
                raise ValueError(
                    "KQ LDS pad failed - "
                    f"use_q_reread={self.use_q_reread}, "
                    f"use_q_direct_reg={self.use_q_direct_reg}, expected one "
                    "of them True (transposed 32x32 path) or use_kq_lds_pad=False "
                    "(Q staged in the padded single K slot is read unpadded)"
                )
        if self.use_fast_paged_kv_desc:
            if not (
                self.dtype == "bf16"
                and self.kv_storage_dtype is None
                and self.head_size == 64
                and self.block_size == 32
                and self.tile_size_eff == 64
                and self.num_query_heads == 64
                and self.num_kv_heads == 8
                and self.num_warps == 4
            ):
                raise ValueError(
                    "use_fast_paged_kv_desc is restricted to bf16 h64kv8 "
                    "HD=64 BS=32 T=64 num_warps=4"
                )
        if self.use_agpr_alloc_zero:
            if not (
                self.use_mfma_32x32
                and self.use_transposed_qk_32x32
                and self.use_transposed_scalar_state
                and self.use_transposed_mask_once
                and self.use_transposed_half_local_pv
            ):
                raise ValueError(
                    "use_agpr_alloc_zero currently targets the R4_s1mask_hlpv path"
                )
        if self.kv_storage_dtype is not None and self.kv_storage_dtype != "fp8e4m3":
            raise ValueError(
                f"kv_storage_dtype must be None or 'fp8e4m3' (got {self.kv_storage_dtype!r})"
            )
        if self.use_fp8_mfma_qk and self.kv_storage_dtype != "fp8e4m3":
            raise ValueError("use_fp8_mfma_qk requires kv_storage_dtype='fp8e4m3'")
        if self.use_fp8_mfma_pv and self.kv_storage_dtype != "fp8e4m3":
            raise ValueError("use_fp8_mfma_pv requires kv_storage_dtype='fp8e4m3'")
        if self.use_register_pv:
            if self.use_mfma_32x32:
                raise ValueError(
                    "use_register_pv currently targets the existing 16x16x32 path; "
                    "the 32x32 path has a separate register-P migration"
                )
            if self.dtype != "bf16":
                raise ValueError("use_register_pv v1 is restricted to dtype='bf16'")
            if self.kv_storage_dtype is not None:
                raise ValueError("use_register_pv v1 does not support fp8 K/V cache")
            if self.use_sinks or self.sliding_window > 0 or self.has_softcap:
                raise ValueError(
                    "use_register_pv v1 requires no sinks, no sliding window, and no softcap"
                )
            if self.use_alibi or self.use_qq_bias or self.use_additive_bias:
                raise ValueError(
                    "use_register_pv v1 does not support ALiBi, QQ bias, or additive bias"
                )
        if self.tile_size is not None:
            if self.tile_size <= 0 or self.tile_size % self.block_size != 0:
                raise ValueError(
                    f"tile_size must be a positive multiple of block_size "
                    f"(got tile_size={self.tile_size}, block_size={self.block_size})"
                )

    @property
    def num_queries_per_kv(self) -> int:
        return gqa_ratio(self.num_query_heads, self.num_kv_heads)

    @property
    def block_m(self) -> int:
        return self.block_m_per_warp * self.num_warps

    @property
    def regs_per_lane(self) -> int:
        """Number of accumulator register slots per lane per N-tile.

        For ``MFMA_M=16``, the 16x16 MFMA distribution gives each lane
        4 row slots (rows ``lane_rg*4..lane_rg*4+3`` within a 16-row
        atom). With ``block_m_per_warp=32``, we stack two MFMA atoms
        per warp ⇒ 8 row slots per lane.

        For the 32x32x16 migration, a single warp owns all 32 rows in
        one MFMA atom and each lane carries 16 accumulator elements in
        CK Tile's C distribution. Those 16 row slots are the state we
        need for ``m``/``l``/``P`` while we remove the old P_lds roundtrip.
        """
        if self.use_mfma_32x32:
            return 16
        return self.block_m_per_warp // 4  # 4 for M=16, 8 for M=32

    @property
    def block_q(self) -> int:
        return self.block_m // self.num_queries_per_kv

    @property
    def tile_size_eff(self) -> int:
        """Effective per-iter KV-tile size in tokens."""
        return self.tile_size if self.tile_size is not None else self.block_size

    @property
    def n_blocks_per_tile(self) -> int:
        """How many paged-KV cache blocks one kernel iter consumes."""
        return self.tile_size_eff // self.block_size

    @property
    def fp8_k_in_lds(self) -> bool:
        """True when K_lds holds raw fp8 K, dequantized in registers on read.

        ``__post_init__`` refuses ``use_fp8_mfma_qk`` without an fp8 KV cache,
        so the flag alone decides it.
        """
        return self.use_fp8_mfma_qk

    @property
    def q_staged_in_k_lds(self) -> bool:
        """True when Q is staged in K_lds instead of its own slab or registers.

        Q shares K_lds only when K_lds holds the kernel dtype (not raw fp8 K),
        Q is neither re-read from a dedicated Q_lds nor gathered straight to
        registers, and Q fits in the two K slots: rows 0..block_m of slot 0,
        spilling into slot 1 when block_m > tile size.
        """
        if self.fp8_k_in_lds or self.use_q_reread or self.use_q_direct_reg:
            return False
        q_bytes = self.block_m * self.head_size * 2
        k_slots_bytes = 2 * self.tile_size_eff * self.head_size * 2
        return q_bytes <= k_slots_bytes

    @property
    def _kq_pad_whole_slab_rows(self) -> int:
        """K rows per async-DMA slab, or 0 when a K row does not divide it."""
        if _KQ_PAD_SLAB_HALVES % self.head_size:
            return 0
        return _KQ_PAD_SLAB_HALVES // self.head_size

    @property
    def kq_lds_pad_off_reason(self) -> str | None:
        """Why a set ``use_kq_lds_pad`` would be laid out as no pad, or None
        when it would be laid out. It does not read ``use_kq_lds_pad`` itself:
        ``kq_lds_pad_slab_rows`` combines the two.

        The pad is laid out only for a bf16 K read from a single K slot, with
        whole async-DMA slabs tiling the KV tile and a nonzero pad width that
        keeps the 16-byte LDS access alignment.
        """
        if self.fp8_k_in_lds:
            return "the KQ LDS pad is off under native-FP8 K LDS"
        if self.kq_lds_pad_halves == 0:
            return "the KQ LDS pad width is 0"
        slab_rows = self._kq_pad_whole_slab_rows
        if not slab_rows:
            return "the KQ LDS pad needs a K row that divides the async-DMA slab"
        if self.tile_size_eff % slab_rows:
            return "the KQ LDS pad needs whole async-DMA slabs to tile the KV tile"
        if self.kq_lds_pad_halves % 8:
            return "the KQ LDS pad width needs to be a multiple of 8 halves (16 bytes)"
        if not self.use_k_single_buffer:
            return "the KQ LDS pad is only laid out for a single-K schedule"
        return None

    @property
    def kq_lds_pad_slab_rows(self) -> int:
        """K rows per padded K_lds slab when the KQ pad is laid out, else 0."""
        if not self.use_kq_lds_pad or self.kq_lds_pad_off_reason is not None:
            return 0
        return self._kq_pad_whole_slab_rows

    @property
    def dtype_ir(self) -> Type:
        return F16 if self.dtype == "fp16" else BF16

    def mask_type(self) -> int:
        """The band as one ``AttentionMaskType`` value
        (``kernels.common.attention_mask_type.band_mask_type``): 0 no mask, 1 top-left
        causal, 2 bottom-right causal, 3 any other band (a sliding window or a right bound
        above zero).

        A bound method rather than a property so ``hkp_pack`` can observe it as an
        effective accessor: a descriptor's metadata cannot carry ``right_bound``'s -1
        (the generator's unset sentinel), and this is what it carries instead.
        """
        return band_mask_type(
            sliding_window=self.sliding_window,
            right_bound=self.right_bound,
            causal_top_left=self.causal_top_left,
        )

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        # Value-carrying optionals (sw{N}, w{N}) become plain
        # conditional strings; kernel_name_join drops empty ones.
        # Value-less flags go through the `flags=` map so they get
        # rendered in iteration order with leading underscores.
        return kernel_name_join(
            "rocke_uattn2d_tiled",
            f"d{self.head_size}",
            f"b{self.block_size}",
            f"t{self.tile_size_eff}" if self.n_blocks_per_tile != 1 else "",
            # Head counts are kernargs; only the GQA ratio is baked.
            f"g{self.num_queries_per_kv}",
            # Except on the fast paged-KV descriptor path, whose shifts bake them.
            (
                f"h{self.num_query_heads}kv{self.num_kv_heads}"
                if self.use_fast_paged_kv_desc
                else ""
            ),
            self.dtype,
            f"kv{self.kv_storage_dtype}" if self.kv_storage_dtype else "",
            # i64 K/V addressing changes the loaders, so it is a distinct kernel.
            "i64" if self.use_i64_kv_addr else "",
            "" if not self.use_sinks else "sinks",
            # The window size is a kernarg; only whether the body masks one is baked.
            "sw" if self.sliding_window > 0 else "",
            "softcap" if self.has_softcap else "",
            "alibi" if self.use_alibi else "",
            "qqb" if self.use_qq_bias else "",
            "addb" if self.use_additive_bias else "",
            "tl" if self.causal_top_left else "",
            (
                ("rbu" if self.right_bound < 0 else f"rb{self.right_bound}")
                if self.right_bound != 0
                else ""
            ),
            f"w{self.num_warps}" if self.num_warps != 1 else "",
            f"mw{self.block_m_per_warp}" if self.block_m_per_warp != 16 else "",
            "mfma32" if self.use_mfma_32x32 else "",
            "stqk" if self.use_transposed_qk_32x32 else "",
            "s1" if self.use_transposed_scalar_state else "",
            "mask1" if self.use_transposed_mask_once else "",
            "hoist" if self.use_transposed_invariant_hoist else "",
            "hlpv" if self.use_transposed_half_local_pv else "",
            "skipqreg" if self.use_mfma32_skip_legacy_qreg else "",
            "mlim" if self.use_transposed_mask_limit else "",
            "gkv2" if self.use_grouped_kv2_softmax else "",
            "fastkvdesc" if self.use_fast_paged_kv_desc else "",
            "earlyv" if self.use_early_v_schedule else "",
            "vdbuf" if self.use_v_double_buffer else "",
            "ksb" if self.use_k_single_buffer else "",
            "mphsplit" if self.use_mask_phase_split else "",
            (f"ring{self.kv_ring_depth}" if self.kv_ring_depth != 2 else ""),
            "stgw" if self.use_staggered_iter_wait else "",
            (f"schedb{self.sched_barrier_mask}" if self.use_sched_barrier else ""),
            (
                f"smxil{self.softmax_interleave_mode}"
                + (
                    f"g{self.softmax_interleave_groups}"
                    if self.softmax_interleave_mode == 2
                    else ""
                )
                if self.use_softmax_mfma_interleave
                else ""
            ),
            "qrr" if self.use_q_reread else "",
            "qdreg" if self.use_q_direct_reg else "",
            "agpr0" if self.use_agpr_alloc_zero else "",
            "fp8mfma" if self.use_fp8_mfma_qk else "",
            "fp8pv" if self.use_fp8_mfma_pv else "",
            "regpv" if self.use_register_pv else "",
            "qrev" if self.use_qblock_reverse else "",
            (
                ("lsehm" if self.lse_layout == "head_major" else "lse")
                if self.emit_lse
                else ""
            ),
            (f"rtf_{'_'.join(self.runtime_flags)}" if self.runtime_flags else ""),
            (f"rtp{len(self.runtime_profiles)}" if self.runtime_profiles else ""),
            ("brpre" if self.runtime_branch_before_prefetch else ""),
            ("mls" if self.runtime_mask_limit_split else ""),
            ("cjump" if self.runtime_selector == "cjump" else ""),
            (
                f"cjp{len(self.runtime_cjump_profiles)}"
                if self.runtime_cjump_profiles
                else ""
            ),
            f"pm_{self.presence_mode}" if self.presence_mode != "static" else "",
        )


def supports_tiled_2d(
    *,
    head_size: int,
    block_size: int,
    dtype: str,
    num_queries_per_kv: int,
    use_alibi: bool,
    use_qq_bias: bool,
    use_fp8: bool = False,
    q_dtype=None,
    num_warps: int = 1,
    block_m_per_warp: int = 16,
    kv_storage_dtype: Optional[str] = None,
    tile_size: Optional[int] = None,
    arch: str = "gfx950",
    use_mfma_32x32x8: bool = False,
    use_transposed_qk_32x32: bool = False,
    use_k_single_buffer: bool = False,
    use_conflict_free_v_store: bool = False,
    use_k_sliced_ring: bool = False,
    use_d256_fast: bool = False,
) -> Tuple[bool, str]:
    # ``block_m_per_warp`` and the ``use_mfma_32x32x8`` /
    # ``use_transposed_qk_32x32`` / ``use_k_single_buffer`` /
    # ``use_conflict_free_v_store`` / ``use_k_sliced_ring`` flags are accepted
    # for signature parity with the shared dispatch caller
    # (``supports_native_unified_attention_tiled``) and the gfx942 gate; they
    # select the gfx942 flash pipeline, so the gfx950 path does not key
    # admission on them. The gate judges the problem; whether a geometry adds
    # an additive bias is the spec's rule (``score_path_adds_bias``).
    # The tiled 2D kernel's QK/PV math uses gfx950's wide-K MFMA atoms and
    # LDS transpose reads; reject other targets up front with a structured
    # reason rather than letting comgr abort at lower time. See
    # ``instances/common/attention_arch.py``.
    from ..common.attention_arch import validate_tiled_attention_arch

    arch_ok, arch_reason = validate_tiled_attention_arch(arch)
    if not arch_ok:
        return False, arch_reason
    if dtype not in ("fp16", "bf16"):
        return False, f"tiled 2D kernel currently supports fp16/bf16 (got {dtype!r})"
    if head_size not in (64, 128, 192, 256):
        return (
            False,
            f"tiled 2D kernel only supports head_size in {{64,128,192,256}} (got {head_size})",
        )
    if head_size % 32 != 0:
        return (
            False,
            f"tiled 2D kernel requires head_size divisible by 32 (got {head_size})",
        )
    if block_size not in (16, 32, 64):
        return (
            False,
            f"tiled 2D kernel only supports block_size in {{16,32,64}} (got {block_size})",
        )
    if num_queries_per_kv > 16 or num_queries_per_kv < 1:
        return (
            False,
            f"tiled 2D kernel needs 1<=num_queries_per_kv<=16 (got {num_queries_per_kv})",
        )
    if num_warps not in (1, 2, 4, 8):
        return (
            False,
            f"tiled 2D kernel requires num_warps in {{1,2,4,8}} (got {num_warps})",
        )
    if block_m_per_warp not in (16, 32):
        return (
            False,
            f"tiled 2D kernel requires block_m_per_warp in {{16,32}} (got {block_m_per_warp})",
        )
    if block_m_per_warp == 32 and num_warps not in (1, 2, 4):
        return (
            False,
            f"tiled 2D kernel: block_m_per_warp=32 requires num_warps in {{1,2,4}} "
            f"(got {num_warps}); 8 warps with 32 rows each would exceed the 1024-thread CTA cap",
        )
    # FP8 K/V cache is supported via ``kv_storage_dtype="fp8e4m3"`` plus
    # ``use_fp8=True`` (the latter is what the upstream selector flips on
    # for the FP8 path).
    if kv_storage_dtype is not None and kv_storage_dtype != "fp8e4m3":
        return (
            False,
            f"tiled 2D kernel: unsupported kv_storage_dtype {kv_storage_dtype!r}",
        )
    if use_fp8 and kv_storage_dtype is None:
        return (
            False,
            "tiled 2D kernel: use_fp8=True requires kv_storage_dtype='fp8e4m3'",
        )
    if q_dtype is not None and q_dtype not in ("fp16", "bf16"):
        return False, f"tiled 2D kernel: unsupported q_dtype {q_dtype!r}"
    if tile_size is not None:
        if tile_size <= 0 or tile_size % block_size != 0:
            return (
                False,
                f"tiled 2D kernel: tile_size={tile_size} must be a positive "
                f"multiple of block_size={block_size}",
            )
        # The async DMA call carries THREADS*8 lane-contiguous halves; the
        # per-tile KV slab must hold at least that much, otherwise the wave
        # under-fills the LDS slab and corrupts the partial buffer.
        threads = num_warps * 64
        if tile_size * head_size < threads * 8:
            return (
                False,
                f"tiled 2D kernel: tile_size*head_size={tile_size * head_size} too "
                f"small for num_warps={num_warps} (need >= {threads * 8})",
            )
        # Per-wave window must fit within one block. Each wave (64 lanes)
        # owns ``WAVE * 8 // head_size`` consecutive tokens within a call.
        # If a wave straddles two blocks, the per-lane block_table lookup
        # diverges within the wave -- the multi-block descriptor's
        # ``global_load_i32`` becomes lane-divergent (per-lane VMEM) and
        # the async DMA's lane-contiguous LDS layout no longer matches
        # the physical block, so the wave under-fills the slab. Per-WAVE
        # uniformity (waves land in different blocks but each wave is
        # entirely in one block) is allowed; this is the
        # ``num_warps=8, HD=64, BS=32, T=64`` Triton-class config.
        per_wave_tokens = (64 * 8) // head_size
        if per_wave_tokens > block_size:
            return (
                False,
                f"tiled 2D kernel: per-wave tokens {per_wave_tokens} exceeds "
                f"block_size={block_size}; would need lane-divergent block lookup",
            )
    return True, "supported"


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_unified_attention_2d_tiled(
    spec: UnifiedAttention2DTiledSpec, *, arch: str = "gfx950"
) -> KernelDef:
    """Emit the tiled MFMA fp16 2D unified-attention kernel.

    Algorithm (per CTA = 1 wave64 = 64 lanes):

    1. Find `seq_idx` via the AITER binary-search-on-`cu_q`.
    2. Compute Q-block-local index; early-exit if it's a padding block.
    3. Cooperatively stage Q[16, 128] from global to LDS (zero-fill for
       rows that map to padding queries or out-of-range heads).
    4. Loop over KV tiles (`tile_start..tile_end`):
       4a. Look up `physical_block = block_tables[seq_idx, tile_idx]`.
       4b. Cooperatively stage K, V (each [T, 128]) from cache to LDS,
           zero-filling per-tile rows outside `max_seq_prefix_len`.
       4c. Compute `S = Q @ K^T` via `v_mfma_f32_16x16x32_f16` (4 K-iters
           per N-tile, with `T/16` N-tiles).
       4d. Apply `qk_scale`, optional `softcap`, mask (causal, sliding
           window, padding rows, padding heads).
       4e. Online softmax: per-row max via `ds_bpermute` butterfly (lanes
           in 16-lane groups share their 4-row state). Compute P=exp2(S-m)
           in registers and stash it in LDS for the PV MFMA A operand.
       4f. `acc *= alpha`, `acc += P @ V` via MFMA (8 N-tiles, T/K_STEP
           K-iters). V is read scalar-by-scalar because its LDS layout is
           [T, HD] (the K dim is the outer stride). A transposed LDS is a
           planned follow-up.
    5. Normalise `acc /= L` per row, stage into Acc_lds, and store fp16
       output via 8-half vector writes.
    """

    # The QK/PV matmuls use gfx950's wide-K MFMA atoms (mfma_f32_16x16x32 /
    # mfma_f32_32x32x16) and LDS transpose reads (ds_read_b64_tr_b16); these
    # do not exist on gfx942 and would crash comgr with "LLVM ERROR: Cannot
    # select intrinsic". Reject unsupported targets cleanly here, before any
    # IR is emitted.
    from ..common.attention_arch import require_tiled_attention_arch

    require_tiled_attention_arch(arch)

    if spec.dtype not in ("fp16", "bf16"):
        raise NotImplementedError("tiled 2D kernel supports fp16/bf16")
    dtype = spec.dtype_ir

    HD = spec.head_size
    T = spec.tile_size_eff
    BS = spec.block_size
    N_BLOCKS_PER_TILE = spec.n_blocks_per_tile
    BLOCK_M = spec.block_m
    BLOCK_Q = spec.block_q
    NQK = spec.num_queries_per_kv
    VALID_ROWS = BLOCK_Q * NQK
    NUM_KV = spec.num_kv_heads
    SLIDING_WINDOW = spec.sliding_window
    USE_SOFTCAP = spec.has_softcap
    USE_SINKS = spec.use_sinks
    USE_ALIBI = spec.use_alibi
    USE_QQ_BIAS = spec.use_qq_bias
    USE_ADDITIVE_BIAS = spec.use_additive_bias
    TRANSPOSED_SCALAR_STATE = spec.use_transposed_scalar_state
    TRANSPOSED_INVARIANT_HOIST = spec.use_transposed_invariant_hoist
    TRANSPOSED_MASK_ONCE = spec.use_transposed_mask_once
    TRANSPOSED_HALF_LOCAL_PV = spec.use_transposed_half_local_pv
    SKIP_LEGACY_QREG = spec.use_mfma32_skip_legacy_qreg
    TRANSPOSED_MASK_LIMIT = spec.use_transposed_mask_limit
    GROUPED_KV2 = spec.use_grouped_kv2_softmax
    FAST_PAGED_KV_DESC = spec.use_fast_paged_kv_desc
    I64_KV_ADDR = spec.use_i64_kv_addr
    EARLY_V_SCHEDULE = spec.use_early_v_schedule
    # FP8 K/V cache: when set, K/V cache pointers are ``ptr<fp8e4m3, global>``
    # (one byte per element), the async DMA path is disabled, and a sync
    # per-thread load + ``cvt_fp8_to_f32 * k_scale -> cast<bf16>`` chain
    # populates the same LDS slabs as the bf16 path. ``KV_BYTES`` flips
    # the byte-stride math for the paged-KV descriptor.
    KV_FP8 = spec.kv_storage_dtype == "fp8e4m3"
    FP8_MFMA_QK = spec.fp8_k_in_lds
    FP8_MFMA_PV = KV_FP8 and spec.use_fp8_mfma_pv
    # Native fp8 QK (32x32 combo with raw fp8 K, fp8-quantized Q, native fp8
    # MFMA) was implemented and measured: a LOSE-LOSE here -- slower AND less
    # accurate. The kernel is HBM/latency-bound, so the fp8->bf16 dequant it
    # would eliminate is already hidden behind memory latency (removing hidden
    # VALU buys nothing, same lesson as the mask-skip and fp8-in-LDS probes),
    # and quantizing Q to fp8 costs accuracy. The accurate sync-dequant path
    # is optimal; native fp8 QK stays disabled.
    FP8_NATIVE_QK = False
    REGISTER_PV = spec.use_register_pv
    TRANSPOSED_QK_32X32 = spec.use_transposed_qk_32x32
    KQ_XOR_SWIZZLE = getattr(spec, "use_kq_xor_swizzle", False)
    # Slab-granularity K_lds pad. The async DMA writes one WAVE_BYTES (=1024 B =
    # SLAB_ROWS*HD*2) contiguous slab per wave per call, so padding BETWEEN slabs
    # keeps the write contiguous while breaking the row-aliased bank conflict on
    # the QK read. Correct (write+read consistent) -> numerics preserved.
    # SLAB_ROWS = rows filled by one wave's 1024-B (WAVE=64 lanes x 16 B) slab;
    # 0 when the spec does not lay the pad out (see kq_lds_pad_off_reason), so
    # the K write and every K read stay on the same layout.
    KQ_SLAB_ROWS = spec.kq_lds_pad_slab_rows
    KQ_LDS_PAD = int(spec.kq_lds_pad_halves) if KQ_SLAB_ROWS else 0
    KV_BYTES = 1 if KV_FP8 else 2
    kv_io_dtype = FP8E4M3 if KV_FP8 else dtype

    USE_MFMA_32X32 = spec.use_mfma_32x32
    # QK geometry. The existing kernel uses 16x16x32 atoms:
    #   - per-lane C: <4 x f32>
    #   - N tile: 16 columns
    #   - K step: 32 head-dim elements
    #
    # The CK Tile/Triton long-prefill geometry uses 32x32x16 atoms:
    #   - per-lane C: <16 x f32>
    #   - N tile: 32 columns
    #   - K step: 16 head-dim elements
    #
    # Keep this as explicit local geometry, rather than overloading the
    # module-wide MFMA_M/MFMA_N constants, because PV and epilogue still
    # use the old 16x16 geometry until the migration reaches those phases.
    QK_MFMA_N = 32 if USE_MFMA_32X32 else MFMA_N
    QK_K_STEP = 16 if USE_MFMA_32X32 else 32
    PV_K_STEP = 32 if T % 32 == 0 else 16
    QK_K_ITERS = HD // QK_K_STEP
    QK_N_TILES = T // QK_MFMA_N
    PV_K_ITERS = T // PV_K_STEP
    PV_N_TILES = HD // MFMA_N

    NUM_WARPS = spec.num_warps
    WAVE = 64
    THREADS = NUM_WARPS * WAVE
    BLOCK_M_PER_WARP = spec.block_m_per_warp
    # Number of stacked MFMA-M=16 atoms per warp's M dimension. For
    # ``block_m_per_warp=16`` this is 1 (the original kernel); for
    # ``block_m_per_warp=32`` it's 2, so each warp does two stacked
    # ``mfma_f32_16x16x*`` atoms per QK / PV step.
    M_ATOMS_PER_WARP = BLOCK_M_PER_WARP // MFMA_M
    # Per-lane accumulator register slot count per N-tile. The 16x16
    # MFMA distribution gives each lane 4 row slots within one 16-row
    # atom (rows ``lane_rg*4..lane_rg*4+3``); stacking ``M_ATOMS_PER_WARP``
    # atoms gives ``4 * M_ATOMS_PER_WARP`` slots per lane per N-tile.
    REGS_PER_LANE = spec.regs_per_lane  # 4 for M=16, 8 for M=32
    SOFTMAX_STATE_SLOTS = (
        1
        if USE_MFMA_32X32 and TRANSPOSED_QK_32X32 and TRANSPOSED_SCALAR_STATE
        else REGS_PER_LANE
    )

    name = spec.kernel_name()
    b = IRBuilder(name)
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = spec.waves_per_eu
    if spec.use_agpr_alloc_zero:
        b.kernel.attrs["agpr_alloc"] = (0, 0)

    # ---------------- parameter declarations ----------------
    output = b.param(
        "output_ptr", PtrType(dtype, "global"), noalias=True, writeonly=True, align=16
    )
    query = b.param(
        "query_ptr", PtrType(dtype, "global"), noalias=True, readonly=True, align=16
    )
    key = b.param(
        "key_cache_ptr",
        PtrType(kv_io_dtype, "global"),
        noalias=True,
        readonly=True,
        align=16,
    )
    value = b.param(
        "value_cache_ptr",
        PtrType(kv_io_dtype, "global"),
        noalias=True,
        readonly=True,
        align=16,
    )
    sinks = b.param("sink_ptr", PtrType(dtype, "global"), readonly=True, align=16)
    block_tables = b.param(
        "block_tables_ptr", PtrType(I32, "global"), readonly=True, align=4
    )
    seq_lens = b.param("seq_lens_ptr", PtrType(I32, "global"), readonly=True, align=4)
    alibi_slopes_ptr = b.param(
        "alibi_slopes_ptr", PtrType(F32, "global"), readonly=True, align=4
    )
    qq_bias_ptr = b.param("qq_bias_ptr", PtrType(F32, "global"), readonly=True, align=4)
    cu_q = b.param(
        "query_start_len_ptr", PtrType(I32, "global"), readonly=True, align=4
    )
    scale_p = b.param("scale", F32)
    k_scale_p = b.param("k_scale", F32)
    v_scale_p = b.param("v_scale", F32)
    _out_scale = b.param("out_scale", F32)
    softcap_p = b.param("softcap", F32)
    num_seqs_p = b.param("num_seqs", I32)
    bt_stride_p = b.param("block_table_stride", I32)
    qq_bias_stride0_p = b.param("qq_bias_stride0", I32)
    # Shape values this body reads as kernargs (``RUNTIME_KERNARG_FIELDS``),
    # after every fixed param so the shared launch signature can append them.
    rt = {f: b.param(f, I32) for f in spec.RUNTIME_KERNARG_FIELDS}
    num_qh_p = rt["num_query_heads"]
    num_kv_p = rt["num_kv_heads"]
    # Additive-bias params are appended only when the feature is on, so the
    # non-bias kernel ABI (and its IR) is unchanged.
    additive_bias = declare_additive_bias_params(b) if USE_ADDITIVE_BIAS else None
    lse = (
        b.param(
            "lse_ptr",
            PtrType(F32, "global"),
            noalias=True,
            writeonly=True,
            align=4,
        )
        if spec.emit_lse
        else None
    )

    # Run-time flags: one trailing i32 kernarg; each gate is computed here, once.
    rflags = RuntimeFlags(spec.runtime_flags)
    rflags.declare(b)

    def _rt_gate(name: str):
        return rflags.flag(name) if name in rflags else None

    def _gated(name, pg, n, defaults, body):
        # Prologue values of a gated feature: ``body()`` under its runtime-flag gate or presence gate.
        gate = _rt_gate(name)
        if gate is None:
            return _pg.values(b, pg, defaults, body)
        return uniform_if(b, gate, body, defaults, result_types=[F32] * n)

    def _and_w(mask, w):
        # A uniform flag weight ANDed into a lane mask (merged copies); None means no weight.
        if w is None:
            return mask
        return w if mask is None else b.land(mask, w)

    # Presence gates (presence_mode, see _presence_gate.py): None in static mode.
    pm = spec.presence_mode
    # placed = merged gates + early next-tile issue; merged = merged gates only; early = early issue, per-site gates
    EARLY_NEXT_LOADS = (
        pm in ("placed", "early")
        and USE_MFMA_32X32
        and TRANSPOSED_QK_32X32
        and not GROUPED_KV2
    )
    MERGED_GATES = pm in ("placed", "merged")
    pflags = _pg.declare_presence_flags(b, pm)
    pg_alibi = _pg.gate_cond(b, pm, "alibi", flags=pflags) if USE_ALIBI else None
    pg_qq = _pg.gate_cond(b, pm, "qq_bias", flags=pflags) if USE_QQ_BIAS else None
    pg_bias = (
        _pg.gate_cond(b, pm, "additive_bias", flags=pflags)
        if USE_ADDITIVE_BIAS
        else None
    )
    pg_sinks = _pg.gate_cond(b, pm, "sinks", flags=pflags) if USE_SINKS else None
    pg_softcap = _pg.gate_cond(b, pm, "softcap", flags=pflags) if USE_SOFTCAP else None
    pg_lse = _pg.gate_cond(b, pm, "emit_lse", flags=pflags) if spec.emit_lse else None

    kv_head_idx = b.block_id_x()
    q_block_global_idx = b.block_id_y()
    if spec.use_qblock_reverse:
        # Grid y extent, as the launcher sizes it: total_q // BLOCK_Q + num_seqs.
        total_q = b.global_load_i32(cu_q, num_seqs_p)
        num_q_blocks = b.add(b.div(total_q, b.const_i32(BLOCK_Q)), num_seqs_p)
        q_block_global_idx = b.sub(
            b.sub(num_q_blocks, b.const_i32(1)), q_block_global_idx
        )
    tid = b.thread_id_x()

    # Wave decomposition. For NUM_WARPS=1 this collapses to `wave_id=0,
    # lane=tid`, exactly the single-warp behaviour. For NUM_WARPS>1 each
    # wave owns rows `[wave_id*16, (wave_id+1)*16)` of the M dimension.
    if NUM_WARPS == 1:
        lane = tid
        wave_row_base = b.const_i32(0)
    else:
        lane = b.mod(tid, b.const_i32(WAVE))
        wave_id = b.div(tid, b.const_i32(WAVE))
        wave_row_base = b.mul(wave_id, b.const_i32(BLOCK_M_PER_WARP))

    # ---------------- seq lookup ----------------
    seq_idx = binary_search_seq_idx(
        b,
        cu_q,
        q_block_global_idx,
        num_seqs_p,
        block_q=BLOCK_Q,
        iterations=binary_search_seq_idx_trip_count(b, num_seqs_p),
    )
    cu_q_start = b.global_load_i32(cu_q, seq_idx)
    cu_q_stop = b.global_load_i32(cu_q, b.add(seq_idx, b.const_i32(1)))
    cur_batch_q_len = b.sub(cu_q_stop, cu_q_start)
    q_block_start_idx = b.add(b.div(cu_q_start, b.const_i32(BLOCK_Q)), seq_idx)
    q_block_local_idx = b.sub(q_block_global_idx, q_block_start_idx)
    seq_len = b.global_load_i32(seq_lens, seq_idx)
    if spec.causal_top_left:
        context_len = b.const_i32(0)
    else:
        context_len = b.sub(seq_len, cur_batch_q_len)

    # Right bound of the band (see the spec field). ``_upper_ok`` is the per-score
    # compare ``col <= d + right_bound`` (``None`` when unbounded); every site that
    # derived a causal limit from ``context_len`` adds ``RIGHT`` the same way. All
    # of them are identical to the pre-existing causal IR when ``RIGHT == 0``.
    RIGHT = spec.right_bound

    def _upper_lim(causal_lim):
        return causal_lim if RIGHT <= 0 else b.add(causal_lim, b.const_i32(RIGHT))

    def _upper_ok(col_abs, causal_lim):
        if RIGHT < 0:
            return None
        return b.cmp_le(col_abs, _upper_lim(causal_lim))

    def _band_row_mask(row_ok, upper_ok, in_prefix):
        if upper_ok is None:
            return b.land(row_ok, in_prefix)
        return b.land(b.land(row_ok, upper_ok), in_prefix)

    qb_start_pos = b.mul(q_block_local_idx, b.const_i32(BLOCK_Q))
    with b.scf_if(b.cmp_ge(qb_start_pos, cur_batch_q_len)):
        b.ret()

    # ---------------- LDS layout ----------------
    # Q is loaded once. K and V are double-buffered [2, T, HD] in natural
    # row-major layout (async DMA deposits lane-contiguous). The PV MFMA
    # B operand is fetched via `ds_read_b64_tr_b16` with per-lane addresses
    # following CK Tile's `TransposeLDSLayout<M=16,K=16,B=1>` (single read
    # for K=16, 2 reads for K=32). This collapses the 4-8 scalar
    # `ds_read_u16` per atom (16-way bank conflicted) into 1-2 wide
    # transpose reads with the MFMA B distribution baked in.
    # Epilogue staging buffer: ``Acc_lds`` re-uses LDS across multiple
    # ``OUT_STRIPE_COLS``-wide stripes (one stripe = ``OUT_STRIPE_COLS /
    # MFMA_N`` consecutive PV N-tiles). Two regimes:
    #
    # 1. ``HD <= 64``: use 32-col stripes. The big LDS savings (e.g. NW=4
    #    T=64 HD=64 drops 16 KiB → 2 KiB) crosses gfx950's 2 → 3 WGs/CU
    #    threshold and is worth a couple of extra sync barriers per CTA.
    #
    # 2. ``HD >= 128``: use full-HD stripes. The old F32 Acc_lds was
    #    ``BLOCK_M * HD * 4`` bytes; the new dtype-only Acc_lds is
    #    ``BLOCK_M * HD * 2`` (still a 2× LDS reduction, but inside the
    #    same WG/CU class). Splitting into 32-col stripes here would add
    #    3-7 extra sync barriers per CTA without an occupancy gain --
    #    that's a measurable regression for decode workloads (the
    #    HD=128 + BLOCK_M=16 NW=1 path takes only ~6 µs of MFMA + small
    #    amounts of LDS work, so a few hundred extra cycles of barrier
    #    is visible).
    if HD <= 64:
        OUT_STRIPE_COLS = 32
    else:
        OUT_STRIPE_COLS = HD
    OUT_STRIPES = HD // OUT_STRIPE_COLS
    assert (
        HD % OUT_STRIPE_COLS == 0
    ), f"HD={HD} must split evenly into {OUT_STRIPE_COLS}-col stripes"
    # ---- LDS pad swizzle (Q_lds, P_lds) ----
    # Q_lds and P_lds are read with a pattern where 16 lanes (one MFMA
    # 16x16 row-group) hit DIFFERENT rows but the SAME column. With a
    # natural [BLOCK_M, HD] row-major layout and row stride = HD halves
    # = HD*2 bytes, all 16 lanes land on the SAME 32-byte LDS bank cycle
    # → 16-way bank conflict.
    #
    # Padding each row by 8 halves (16 bytes) breaks the bank alignment:
    # row r now occupies bytes ``r * (HD*2 + 16)`` so the bank index
    # ``(r * (HD/2 + 4)) % 32`` cycles every ~8 rows instead of every 1.
    # That converts the worst case from 16-way to 2-way bank conflict.
    # An internal conv kernel optimization study measured +43% throughput on
    # gfx950 from this same trick.
    #
    # We pad by exactly 16 bytes (8 halves) -- not 4 -- to preserve
    # 16-byte alignment for ``ds_write_b128``/``ds_read_b128`` (vec8).
    # A 4-byte pad makes row 1's start at byte ``HD*2 + 4`` which is
    # only 4-byte aligned for HD=64, downgrading the vec8 store to
    # scalar and erasing the LDS savings.
    #
    # K_lds and V_lds cannot be padded the same way because the async
    # DMA (``raw_ptr_buffer_load_lds``) writes lane-contiguous bytes; a
    # padded row stride would corrupt the layout. V_lds reads use
    # ``ds_read_tr16_b64`` which is bank-conflict-free by design. K_lds
    # reads (in QK) still go through regular ``smem_load_vN`` — converting
    # them to ``ds_read_tr16`` is a follow-up.
    # ---- K/V LDS buffering ----
    # **K is double-buffered** (correctness requirement -- see note below).
    # **V is single-buffered** (safe because V[i+1] is issued in iter i+1
    # AFTER the iter-start ``vmcnt=0, lgkmcnt=0`` drain, which guarantees
    # PV[i]'s LDS reads have retired before V[i+1] can write the shared
    # slot. Saves 8 KiB LDS per CTA).
    #
    # **Q is held in per-lane VGPRs across the kvloop** when its size fits
    # in K_lds[0] (``BLOCK_M * HD <= T * HD`` i.e. ``BLOCK_M <= T``). The
    # prologue cooperatively writes Q into ``K_lds[0]`` (treating it as
    # scratch), syncs, then each lane gathers its MFMA A-operand into 16
    # VGPRs and the K[0] prefetch overwrites the K_lds[0] slot. This
    # eliminates Q's permanent LDS allocation entirely (saving another 8
    # KiB on the NW=4 prefill config). The QK MFMA reads Q from registers,
    # eliminating the per-iter 16-way bank-conflicted Q_lds reads.
    #
    # When ``BLOCK_M > T`` (only the NW=8, BLOCK_M=128 config in our
    # supported set) Q doesn't fit in K_lds[0] and we fall back to a
    # dedicated Q_lds allocation.
    #
    # The K single-buffer variant was tried (see git history) and silently
    # produced wrong results on prefill q>=1k: even with ``wait_K[i] →
    # QK[i] → issue V[i] → issue K[i+1] → softmax → wait_V[i] → PV[i]``,
    # the async-DMA write of ``K[i+1]`` to the shared K slot can race with
    # the tail end of QK[i]'s LDS reads through ``raw_ptr_buffer_load_lds``'s
    # lgkmcnt accounting, corrupting the working tile. K must stay
    # double-buffered.
    # K_lds dtype: bf16 for the standard path (sync FP8 dequant or
    # async bf16 DMA both target a bf16 working slab). When the FP8
    # native-MFMA mode is on (`use_fp8_mfma_qk`), K_lds holds raw fp8
    # bytes (no dequant); this halves the per-buffer footprint
    # (T*HD instead of T*HD*2 bytes) so the double-buffer fits in
    # 8 KB instead of 16 KB.
    K_LDS_DTYPE = FP8E4M3 if FP8_MFMA_QK else dtype
    V_LDS_DTYPE = FP8E4M3 if FP8_MFMA_PV else dtype
    P_LDS_DTYPE = FP8E4M3 if FP8_MFMA_PV else dtype
    # Whether Q is staged in K_lds is the spec's rule (q_staged_in_k_lds). When
    # ``BLOCK_M <= T`` Q fits in one slot (rows 0..BLOCK_M of K_lds[0]); when
    # ``BLOCK_M > T`` Q spills into K_lds[1] (rows T..2T map to
    # K_lds[1, row-T, :]). The gather + store use ``(buf, row, col)`` indexing
    # in both cases. The fp8-MFMA path, Q re-read and direct-to-register Q keep
    # Q out of K_lds.
    Q_ALIAS_K = spec.q_staged_in_k_lds
    Q_DIRECT_REG = bool(spec.use_q_direct_reg)
    Q_USES_DUAL_SLOT = Q_ALIAS_K and BLOCK_M > T
    # Deep K prefetch ring. kv_ring_depth=3 allocates K_lds as 3 slots
    # so K[i], K[i+1], K[i+2] are resident simultaneously (vs the depth-2
    # double-buffer's 2 slots). The extra slot adds T*HD*2 B of LDS; at the
    # small-tile d128 cohort (T=block_size=32) that is +8 KB -> K_lds[3]=24 KB,
    # which with V_lds[1]=8 KB still fits the 32 KB budget for 2 WG/CU.
    KV_RING_DEPTH = int(spec.kv_ring_depth)
    # K single-buffer collapses K_lds to ONE slot (halves K LDS so T=64
    # fits the 32 KB / 2-WG/CU budget at HD=128). Validated to be incompatible
    # with the ring (>2) and V-double-buffer paths in __post_init__.
    K_SINGLE_BUFFER = bool(spec.use_k_single_buffer)
    K_BUFS = 1 if K_SINGLE_BUFFER else (KV_RING_DEPTH if KV_RING_DEPTH > 2 else 2)
    if KQ_LDS_PAD:
        # Slab-granularity layout: [K_BUFS, T/SLAB_ROWS, SLAB_ROWS*HD + PAD].
        # Each DMA wave-slab (SLAB_ROWS contiguous rows) lands in one padded
        # slab; the read remaps (row,col) -> (slab, row%SLAB_ROWS*HD + col).
        _KQ_NSLAB = T // KQ_SLAB_ROWS
        _KQ_SLAB_COLS = KQ_SLAB_ROWS * HD + KQ_LDS_PAD
        K_lds = b.smem_alloc(
            K_LDS_DTYPE, [K_BUFS, _KQ_NSLAB, _KQ_SLAB_COLS], name_hint="Klds"
        )
    else:
        K_lds = b.smem_alloc(K_LDS_DTYPE, [K_BUFS, T, HD], name_hint="Klds")
    # V double-buffer: 2 slots let V[i+1] prefetch into the alternate slot
    # during iter i (reusing ``cur_buf``), giving V the same 1-deep prefetch
    # K has. Costs only LDS (async DMA bypasses VGPR), occupancy-neutral.
    V_DOUBLE_BUF = bool(spec.use_v_double_buffer)
    # Lever 2 (CK-Tile-derived): depth-3 deep K prefetch ring. Keeps 3 K tiles in flight
    # (cur, cur+1, cur+2) and uses a staggered iter-start partial wait so QK[i]
    # fires as soon as K[i]'s ds-writes retire, leaving K[i+1]/K[i+2] streaming.
    # V stays single-buffered (gated in __post_init__) so LDS stays in budget.
    RING3 = KV_RING_DEPTH == 3
    # Lever 1 (CK-Tile-derived): staggered iter-start partial wait + K-first per-iter
    # prefetch order on the V-double-buffer schedule.
    STAGGER_ITER_WAIT = bool(spec.use_staggered_iter_wait)
    # Lever 3 (CK-Tile-derived): sched_barrier ordering fence between QK and the post-QK
    # prefetch issue.
    USE_SCHED_BARRIER = bool(spec.use_sched_barrier)
    SCHED_BARRIER_MASK = int(spec.sched_barrier_mask)
    # STEP 2 lever: MFMA<->softmax interleave hint (see spec docstring).
    USE_SOFTMAX_INTERLEAVE = bool(spec.use_softmax_mfma_interleave)
    SOFTMAX_INTERLEAVE_MODE = int(spec.softmax_interleave_mode)
    SOFTMAX_INTERLEAVE_GROUPS = int(spec.softmax_interleave_groups)
    if USE_SOFTMAX_INTERLEAVE and USE_SCHED_BARRIER:
        raise ValueError(
            "use_softmax_mfma_interleave and use_sched_barrier are mutually "
            "exclusive (they steer the post-RA scheduler in opposite directions)"
        )
    V_BUFS = 2 if V_DOUBLE_BUF else 1
    if FP8_MFMA_PV:
        # Native-fp8 PV uses ds_read_b64_tr_b8. The validated lane mapping
        # (HIP probe in /tmp/probe_tr_b8_stripe.hip) is:
        #   for lane L in 16-lane group G = L/16, position l = L%16:
        #     - K-row picked per slot S = G*8 + S    (S in 0..7)
        #     - N-col picked            = l % 8       (lanes 8..15 of a group
        #                                              redundantly select N=0..7)
        #     - vaddr provided by lane L =
        #         (G*8 + (l/2)) * row_stride_bytes
        #   and the instruction requires LDS row_stride = 16 bytes.
        # So each call gives K=32 x N=8 (half of an MFMA f32_16x16x32_fp8
        # B operand). To get N=16, two calls + a per-lane select on
        # (lane%16 < 8) are needed. The natural V LDS layout for this is
        # [N_STRIPES = HD/16, T, 16] so each stripe is row-stride 16 and
        # the second read just adds +8 to the base address.
        N_STRIPES = HD // 16
        V_lds = b.smem_alloc(
            V_LDS_DTYPE, [V_BUFS, N_STRIPES, T, 16], name_hint="VldsStripe"
        )
    else:
        V_lds = b.smem_alloc(V_LDS_DTYPE, [V_BUFS, T, HD], name_hint="Vlds")
    # The transposed-32x32 path (``USE_MFMA_32X32 and TRANSPOSED_QK_32X32``)
    # keeps the softmax probabilities P entirely in registers: the softmax
    # publish takes the ``pass`` branch (no ``smem_store`` into ``P_lds``) and
    # the PV consumer reads ``PT32_n`` from registers via
    # ``_apply_transposed_pv_regs`` (no ``smem_load`` from ``P_lds``). In that
    # path ``P_lds`` was allocated but *never written or read* -- pure dead LDS
    # (~18 KiB at BLOCK_M=128/T=64). Dropping the allocation is byte-identical
    # for every non-P_lds instruction and frees LDS, which at HD=128 is the
    # occupancy-limiting resource (the d128 prefill tile is LDS-bound, not
    # VGPR-bound). Gate the allocation off there.
    #
    # NOTE: the legacy 16x16x32 path, the transitional non-transposed 32x32
    # consumer (the ``else:`` "logical P_lds bridge"), and the fp8-MFMA PV
    # quantised-P path all still publish/consume P through P_lds and MUST keep
    # the allocation. Only the fully-transposed register-P path is dead.
    P_LDS_DEAD = USE_MFMA_32X32 and TRANSPOSED_QK_32X32
    P_lds = None
    if not REGISTER_PV and not P_LDS_DEAD:
        # P_lds row stride padding (16 bytes = 8 halves) to eliminate 4-way
        # LDS bank conflict on the softmax `ds_write_b16` stores. With row
        # stride T*2 = 128 bytes = exactly 32 banks, lanes 0, 16, 32, 48
        # (same lane_col but different lane_rg → different rows) all hit
        # bank 0 because (row*128) % 128 == 0 for any row. Padding by
        # 8 halves shifts row-N bank to bank-(N*16)%32, breaking the
        # alias. Cost: +16 bytes per row × BLOCK_M rows = up to 2 KiB LDS
        # at BLOCK_M=128. Profiling (rocprofv2 SQ_LDS_BANK_CONFLICT) showed
        # ~12× LDS conflict cycles per LDS instruction on the FP8 mid-
        # prefill kernel (25.7M conflicts vs 2.0M LDS ops) before the
        # padding; the pad makes those writes single-cycle.
        # In native fp8-MFMA mode P_lds holds quantised fp8 probabilities.
        # Keep the same 16-byte row-padding distance by using 16 bytes / 1 byte.
        P_LDS_PAD = 16 if FP8_MFMA_PV else 8
        P_lds = b.smem_alloc(P_LDS_DTYPE, [BLOCK_M, T + P_LDS_PAD], name_hint="Plds")
    # ---- FP8 K/V staging (round-2 async-DMA path) ----
    # When KV_FP8, the loader is split into two phases:
    #   1. async-DMA raw fp8 bytes from HBM into the fp8 staging slab
    #      (K_fp8_lds / V_fp8_lds) — same hardware primitive as the bf16
    #      async load, just with fp8 byte-stride descriptors and one
    #      call/wave for T=64/HD=64 (fp8 is half the bytes of bf16 so we
    #      need half the calls).
    #   2. After ``s_waitcnt vmcnt=0; s_barrier``, sync dequant from the
    #      fp8 staging slab into the existing K_lds / V_lds (bf16) — each
    #      thread reads 8 fp8, applies ``cvt_fp8_to_f32 * scale -> bf16``,
    #      writes 8 bf16. The dequant is LDS-to-LDS (no HBM stall) and
    #      runs entirely from the same WG (no cross-WG synchronisation).
    #
    # The bf16 K_lds and V_lds layouts are unchanged so the rest of the
    # kernel (Q gather, QK MFMA, P_lds publish, PV MFMA, epilogue) doesn't
    # know about FP8. Only allocate the fp8 staging slabs when actually
    # using the async-FP8 path (round 2 v1) -- otherwise they'd waste LDS
    # and starve occupancy on the round-1 sync FP8 path.
    if FP8_MFMA_QK:
        K_fp8_lds = b.smem_alloc(FP8E4M3, [2, T, HD], name_hint="Kfp8lds")
        V_fp8_lds = b.smem_alloc(FP8E4M3, [1, T, HD], name_hint="Vfp8lds")
    if Q_DIRECT_REG:
        # Q is gathered straight from global into VGPRs -- there is NO
        # Q_lds slab at all (this is the LDS win that lets BLOCK_M=128/T=64
        # fit 32 KB with K-single-buffer + V-single-buffer).
        Q_lds = None
    elif Q_ALIAS_K:
        # Reuse K_lds[0] (and K_lds[1] if BLOCK_M > T) as Q-load scratch.
        # Q is gathered to VGPRs after, then the K-prefetch overwrites
        # the slot(s).
        Q_lds = K_lds
    else:
        Q_lds = b.smem_alloc(dtype, [BLOCK_M, HD], name_hint="Qlds")
    # NOTE: Acc_lds bank-conflict padding was tested (8 bytes = 4 halves
    # to break the 4-way conflict on the epilogue per-element stores)
    # but the bench showed mostly noise (-49% to +95% on the same bucket
    # depending on cu_seqlens variance, overall break-even on win count).
    # Acc_lds is used only in the epilogue (one set of writes/reads per
    # CTA, vs P_lds's per-iter writes), so the bank-conflict cost is a
    # one-shot overhead and the pad's LDS budget cost doesn't pay back.
    # Keep Acc_lds tight.
    Acc_lds = b.smem_alloc(dtype, [BLOCK_M, OUT_STRIPE_COLS], name_hint="Aclds")
    # NOTE: A staged Acc_lds epilogue for the transposed 32x32 path was
    # tested (one 32-d stripe per MFMA tile, bank-padded to 17 dwords/row
    # for HD>=128). It regressed on every tested shape (HD=64/128, single
    # and multi-batch) by 15-100% vs the per-lane direct global-store
    # epilogue, because the transposed accumulator already produces
    # 32 adjacent-token vec16-per-lane stores per cycle that the memory
    # subsystem coalesces well, and the LDS bounce + barrier added more
    # cost than the gather it saved. Keep the direct scalar epilogue.

    # ---- CK Tile `TransposeLDSLayout<M=16, K=*, B=1>` lane formulas ----
    # ``TransposeLdsReader`` materializes the per-lane row / col SSA
    # values once and exposes ``row(k_offset, read)`` for use inside
    # the PV K iteration loop. These are per-warp formulas, so the
    # bind site uses the in-warp ``lane`` id (not the global thread id).
    pv_tr_reader = TransposeLdsReader(K=PV_K_STEP, M=16).bind(b, lane)
    tr_col_lane = pv_tr_reader.col

    # ---------------- constants ----------------
    neg_inf = b.const_f32(float("-inf"))
    zero_f = b.const_f32(0.0)
    one_f = b.const_f32(1.0)
    rcp_ln2 = b.const_f32(1.4426950408889634)
    qk_scale = b.fmul(scale_p, rcp_ln2)
    if FP8_NATIVE_QK:
        # Native fp8 QK: K is RAW fp8 (k_scale NOT folded in LDS) and Q is
        # raw fp8, so the f32 accumulator is in fp8-code units. Fold k_scale
        # into qk_scale post-MFMA: S_phys = (Qfp8 . Kfp8) * k_scale, then
        # * softmax_scale / ln(2). (Q was quantized from a unit-scale bf16,
        # so it carries no separate scale.)
        qk_scale = b.fmul(qk_scale, k_scale_p)
    # In the fp8-K-LDS path the QK MFMA dequants K -> bf16 in register
    # using ``k_scale``; the MFMA accumulator is already in physical
    # units (Q is bf16, K is bf16 = fp8 * k_scale). qk_scale therefore
    # stays the same as the default bf16 path -- just softmax_scale /
    # ln(2) -- and we do NOT fold k_scale into qk_scale here.
    pv_fp8_scale = b.fdiv(v_scale_p, b.const_f32(240.0)) if FP8_MFMA_PV else None
    sw_const = rt["sliding_window"]
    z8 = b.zero_vec(dtype, 8)

    # ---------------- Q -> LDS (cooperative vec8 chunks) ----------------
    # General distribution:
    #   total vec8 chunks = BLOCK_M * HD / 8
    #   each wave64 lane handles (BLOCK_M * HD / 8) / 64 chunks.
    # This gives 4 chunks/thread for HD=128 and 8 chunks/thread for HD=256.
    Q_VECS_PER_ROW = HD // 8
    Q_VECS_PER_THREAD = (BLOCK_M * Q_VECS_PER_ROW) // THREADS
    # Coordinate transform for Q (and the symmetric output buffer):
    # ``(token, head, dim)`` packed contiguously. The element-unit
    # descriptor is reused below for the output store too.
    # The head count is a kernarg, so the token stride is too.
    q_desc = DynamicTensorDescriptor.create(
        "Q",
        coord_names=("token", "head", "dim"),
        strides=(b.mul(num_qh_p, b.const_i32(HD)), HD, 1),
    )
    # direct-reg: skip the cooperative Q->LDS staging store entirely.
    # The per-lane Q32 MFMA operand is gathered straight from global in the
    # QK-operand block below (Q_lds is None).
    for li in range(0) if Q_DIRECT_REG else range(Q_VECS_PER_THREAD):
        q_vid = b.add(b.mul(b.const_i32(li), b.const_i32(THREADS)), tid)
        Q_row = b.div(q_vid, b.const_i32(Q_VECS_PER_ROW))
        Q_col = b.mul(b.mod(q_vid, b.const_i32(Q_VECS_PER_ROW)), b.const_i32(8))
        q_pos_t = b.add(qb_start_pos, b.div(Q_row, b.const_i32(NQK)))
        qh_t = b.add(
            b.mul(kv_head_idx, b.const_i32(NQK)), b.mod(Q_row, b.const_i32(NQK))
        )
        _qmask_inner = b.land(
            b.cmp_lt(q_pos_t, cur_batch_q_len),
            b.cmp_lt(qh_t, num_qh_p),
        )
        qmask_t = (
            b.land(_qmask_inner, b.cmp_lt(Q_row, b.const_i32(VALID_ROWS)))
            if VALID_ROWS < BLOCK_M
            else _qmask_inner
        )
        q_pos_safe = b.select(qmask_t, q_pos_t, b.const_i32(0))
        qh_safe = b.select(qmask_t, qh_t, b.const_i32(0))
        q_off_base, _ = q_desc.offset(
            b,
            token=b.add(cu_q_start, q_pos_safe),
            head=qh_safe,
            dim=b.const_i32(0),
        )
        v8 = b.global_load_vN(query, b.add(q_off_base, Q_col), dtype, 8, align=16)
        # When Q is aliased to K_lds (single shared scratch), the store
        # goes through ``[buf, row_in_buf, col]`` indexing of the K_lds
        # 3D buffer. ``buf = Q_row // T`` selects which K_lds slot,
        # ``row_in_buf = Q_row % T`` is the row within that slot.
        # For single-slot (BLOCK_M <= T), buf is statically 0 and
        # row_in_buf == Q_row, so the div/mod fold to constants.
        if Q_ALIAS_K:
            if Q_USES_DUAL_SLOT:
                q_buf = b.div(Q_row, b.const_i32(T))
                q_row_in_buf = b.mod(Q_row, b.const_i32(T))
            else:
                q_buf = b.const_i32(0)
                q_row_in_buf = Q_row
            q_store_idx = [q_buf, q_row_in_buf, Q_col]
        else:
            q_store_idx = [Q_row, Q_col]
        b.smem_store_vN(
            Q_lds,
            q_store_idx,
            b.vector_select(b.vector_splat(qmask_t, 8), v8, z8),
            8,
        )
    b.sync()
    # The per-lane Q → VGPR gather is deferred until after ``lane_rg`` /
    # ``lane_col`` / ``wave_row_base`` are materialized below; see
    # the ``Q_reg`` block right after the softmax-state allocation.

    # ---------------- KV tile loop bounds ----------------
    bm1_div_nqk = (BLOCK_M - 1) // NQK
    if RIGHT < 0:
        max_seq_prefix_len = seq_len  # no upper bound: every key of the sequence
    else:
        msp_raw = b.add(
            b.add(context_len, qb_start_pos), b.const_i32(bm1_div_nqk + 1 + RIGHT)
        )
        max_seq_prefix_len = b.select(b.cmp_lt(msp_raw, seq_len), msp_raw, seq_len)
    num_tiles = b.div(b.add(max_seq_prefix_len, b.const_i32(T - 1)), b.const_i32(T))

    if SLIDING_WINDOW > 0:
        qpos_hi_raw = b.add(qb_start_pos, b.const_i32(bm1_div_nqk))
        cur_q_minus1 = b.sub(cur_batch_q_len, b.const_i32(1))
        qpos_hi = b.select(
            b.cmp_lt(qpos_hi_raw, cur_q_minus1), qpos_hi_raw, cur_q_minus1
        )
        first_allowed_key = b.add(
            b.sub(b.add(context_len, qb_start_pos), sw_const), b.const_i32(1)
        )
        if RIGHT < 0:
            last_allowed_key = b.sub(seq_len, b.const_i32(1))
        else:
            last_allowed_key = _upper_lim(b.add(context_len, qpos_hi))
        tile_start_raw = b.div(first_allowed_key, b.const_i32(T))
        tile_start = b.select(
            b.cmp_lt(tile_start_raw, b.const_i32(0)), b.const_i32(0), tile_start_raw
        )
        tile_end_raw = b.add(b.div(last_allowed_key, b.const_i32(T)), b.const_i32(1))
        tile_end = b.select(b.cmp_lt(tile_end_raw, num_tiles), tile_end_raw, num_tiles)
    else:
        tile_start = b.const_i32(0)
        tile_end = num_tiles

    # ---------------- online softmax registers ----------------
    # Each lane owns 4 row slots within its warp's BLOCK_M_PER_WARP=16 rows
    # (rows = wave_row_base + (lane/16)*4 + r for r in 0..3) when viewed
    # through the MFMA acc distribution. We keep `(m, l)` per row slot and
    # the 8 PV N-tile accumulators in iter_args of the KV loop. The MFMA
    # distribution is a per-warp construct, so the indexing uses `lane`
    # (== tid%64), not `tid`.
    lane_rg = b.div(lane, b.const_i32(16))
    lane_col = b.mod(lane, b.const_i32(16))
    lane_half32 = b.div(lane, b.const_i32(32))
    lane_col32 = b.mod(lane, b.const_i32(32))
    lane_col_div4 = b.div(lane_col, b.const_i32(4))
    lane_col_mod4 = b.mod(lane_col, b.const_i32(4))
    lane_rg_is0 = b.cmp_eq(lane_rg, b.const_i32(0))
    lane_rg_is1 = b.cmp_eq(lane_rg, b.const_i32(1))
    lane_rg_is2 = b.cmp_eq(lane_rg, b.const_i32(2))

    # ---- Per-lane row map ----
    # For ``block_m_per_warp=16`` the lane owns 4 row slots within one
    # 16-row atom (rows ``lane_rg*4 + r`` for ``r in 0..3``). For
    # ``block_m_per_warp=32`` the lane owns 8 row slots across 2
    # stacked atoms: reg ``r`` maps to ``(atom_idx, in_atom) =
    # (r // 4, r % 4)`` and the in-warp row is
    # ``atom_idx * 16 + lane_rg * 4 + in_atom``.
    def _in_warp_row(r: int) -> Value:
        atom_idx = r // 4
        in_atom = r % 4
        return b.add(
            b.mul(lane_rg, b.const_i32(4)),
            b.const_i32(atom_idx * 16 + in_atom),
        )

    def _state_row(r: int) -> Value:
        """Row represented by softmax state slot ``r`` in the active layout."""
        if USE_MFMA_32X32 and not TRANSPOSED_QK_32X32:
            return _mfma_32x32_c_row(b, lane, r)
        return _in_warp_row(r)

    def _bit2(v: Value, bit: int) -> Value:
        return b.land(b.lshr(v, b.const_i32(bit)), b.const_i32(1))

    def _select_lane_rg(v0: Value, v1: Value, v2: Value, v3: Value) -> Value:
        return b.select(
            lane_rg_is0, v0, b.select(lane_rg_is1, v1, b.select(lane_rg_is2, v2, v3))
        )

    def _permute_p_c_to_a16(p_regs_f32: list[Value]) -> list[Value]:
        """Convert one 16-col P tile from 16x16 MFMA-C regs to PV-A regs.

        Current production geometry (not the 32x32 migration) has QK C
        indexed by lane fields ``(A=lane/16, B=(lane%16)/4, C=lane%4)``
        and per-lane register ``R``:

            P[row=A*4+R, col=B*4+C]

        PV's A operand wants:

            P[row=B*4+C, col=A*4+R]

        so the transform is ``(A,B,C,R) -> (B,A,R,C)``. This is the same
        register-P idea CK Tile uses to avoid an LDS bridge between two
        GEMMs. Two bit-level transposes swap ``C`` with ``R`` inside a
        lane quad; then lane-field swaps exchange ``A`` and ``B``.
        """

        vals = p_regs_f32
        for bit in (0, 1):
            lane_bit = _bit2(lane_col_mod4, bit)
            reg_bit = 1 << bit  # 1 or 2: intra-quad -> dpp (quad_perm), no ds_swizzle
            old = vals
            vals = []
            for reg in range(4):
                partner = b.warp_shuffle_xor_dpp(old[reg ^ reg_bit], reg_bit)
                same_bit = b.cmp_eq(lane_bit, b.const_i32((reg >> bit) & 1))
                vals.append(b.select(same_bit, old[reg], partner))

        for bit, lane_xor in ((0, 20), (1, 40)):
            a_bit = _bit2(lane_rg, bit)
            b_bit = _bit2(lane_col_div4, bit)
            swap = b.cmp_ne(a_bit, b_bit)
            vals = [b.select(swap, b.warp_shuffle_xor(v, lane_xor), v) for v in vals]
        return vals

    def _pack_p_a16(p_regs_f32: list[Value]) -> Value:
        return b.vec_pack(
            [b.cast_f32_to(v, dtype) for v in _permute_p_c_to_a16(p_regs_f32)], dtype
        )

    def _pack_p_a32(p_regs0_f32: list[Value], p_regs1_f32: list[Value]) -> Value:
        vals0 = _permute_p_c_to_a16(p_regs0_f32)
        vals1 = _permute_p_c_to_a16(p_regs1_f32)
        lo: list[Value] = []
        hi: list[Value] = []
        for j in range(4):
            v0 = vals0[j]
            v1 = vals1[j]
            v0_x16 = b.warp_shuffle_xor(v0, 16)
            v0_x32 = b.warp_shuffle_xor(v0, 32)
            v0_x48 = b.warp_shuffle_xor(v0, 48)
            v1_x16 = b.warp_shuffle_xor(v1, 16)
            v1_x32 = b.warp_shuffle_xor(v1, 32)
            v1_x48 = b.warp_shuffle_xor(v1, 48)
            lo.append(_select_lane_rg(v0, v0_x48, v1_x32, v1_x16))
            hi.append(_select_lane_rg(v0_x16, v0_x32, v1_x48, v1))
        return b.vec_pack([b.cast_f32_to(v, dtype) for v in (lo + hi)], dtype)

    if USE_SINKS:

        def _sink_init():
            out = []
            if USE_MFMA_32X32 and TRANSPOSED_QK_32X32 and TRANSPOSED_SCALAR_STATE:
                row = b.add(wave_row_base, lane_col32)
                qh = b.add(
                    b.mul(kv_head_idx, b.const_i32(NQK)), b.mod(row, b.const_i32(NQK))
                )
                qh_in = b.cmp_lt(qh, num_qh_p)
                sink_h = b.global_load(sinks, qh, dtype, align=2)
                sink_f = b.fmul(b.cast_to_f32(sink_h), rcp_ln2)
                out.append(b.select(qh_in, sink_f, neg_inf))
            else:
                for r in range(REGS_PER_LANE):
                    row = b.add(wave_row_base, _state_row(r))
                    qh = b.add(
                        b.mul(kv_head_idx, b.const_i32(NQK)),
                        b.mod(row, b.const_i32(NQK)),
                    )
                    qh_in = b.cmp_lt(qh, num_qh_p)
                    sink_h = b.global_load(sinks, qh, dtype, align=2)
                    sink_f = b.fmul(b.cast_to_f32(sink_h), rcp_ln2)
                    out.append(b.select(qh_in, sink_f, neg_inf))
            return out

        m_inits = _gated(
            "sinks",
            pg_sinks,
            SOFTMAX_STATE_SLOTS,
            lambda: [neg_inf for _ in range(SOFTMAX_STATE_SLOTS)],
            _sink_init,
        )
    else:
        m_inits = [neg_inf for _ in range(SOFTMAX_STATE_SLOTS)]
    l_inits = [one_f for _ in range(SOFTMAX_STATE_SLOTS)]

    # Acc storage. Old path: one vec_f32(4) per (N-tile, M-atom).
    # 32x32 path: one vec_f32(16) per 32-column output N-tile; each warp
    # owns exactly one M=32 atom, matching CK Tile's M32N32K16 C layout.
    PV32_N_TILES = HD // 32
    ACC_N_TILES = PV32_N_TILES if USE_MFMA_32X32 else PV_N_TILES
    ACC_M_ATOMS = 1 if USE_MFMA_32X32 else M_ATOMS_PER_WARP
    acc_zero = b.zero_vec_f32(16) if USE_MFMA_32X32 else b.zero_vec_f32(4)
    acc_inits = [acc_zero for _ in range(ACC_N_TILES * ACC_M_ATOMS)]

    def _acc_idx(n: int, atom: int) -> int:
        return n * ACC_M_ATOMS + atom

    iter_args = []
    for r in range(SOFTMAX_STATE_SLOTS):
        iter_args.append((f"m{r}", m_inits[r]))
        iter_args.append((f"l{r}", l_inits[r]))
    for n in range(ACC_N_TILES):
        for atom in range(ACC_M_ATOMS):
            iter_args.append(
                (
                    f"acc{n}a{atom}" if ACC_M_ATOMS > 1 else f"acc{n}",
                    acc_inits[_acc_idx(n, atom)],
                )
            )

    # ---- Pre-loop: build K/V buffer descriptors and pre-fetch tile 0.
    # The buffer rsrc bounds OOB voffsets to return zero. We size it large
    # so valid block offsets never trip the check.
    big_bytes = b.const_i32(0x7FFF0000)
    key_rsrc = b.buffer_rsrc(key, big_bytes)
    value_rsrc = b.buffer_rsrc(value, big_bytes)

    # Async load contract (bf16 K/V path): each lane copies the widest gfx950
    # LDS-DMA width (from the attention capability table: 4 dwords), i.e.
    # writes 16 bytes lane-contiguous in LDS. One call writes 64 * 8 halfs =
    # 512 halfs = 1024 bytes, i.e. a contiguous slice of the natural [T, HD]
    # tile. This works for HD=128 and HD=256 without changing the LDS layout.
    KV_DMA_DWORDS = attn_arch_caps("gfx950").max_lds_dma_dwords
    # lane_half_base (tid * 8 halves) below is written for 4-dword lanes.
    if KV_DMA_DWORDS != 4:
        raise RuntimeError(
            "gfx950 tiled 2D attention lane addressing assumes a 4-dword LDS-DMA "
            f"width; the capability table gives {KV_DMA_DWORDS}"
        )
    KV_HALVES_PER_CALL = THREADS * KV_DMA_DWORDS * 2
    assert (T * HD) % KV_HALVES_PER_CALL == 0
    kv_calls_per_tile = (T * HD) // KV_HALVES_PER_CALL
    bytes_per_call = KV_HALVES_PER_CALL * 2
    # For fp8-MFMA mode K_lds is sized in fp8 (1 byte/element). The async
    # DMA writes 16 bytes/lane regardless of dtype; that maps to 16 fp8
    # elements per lane vs 8 bf16 halves per lane, so half the calls
    # cover the same tile.
    K_FP8_MFMA = FP8_MFMA_QK
    PV_FP8_MFMA = FP8_MFMA_PV
    if K_FP8_MFMA or PV_FP8_MFMA:
        # Pick the largest dwords (and therefore widest per-lane payload)
        # the tile bytes support. The AMDGPU async-DMA intrinsic
        # ``raw.ptr.buffer.load.lds`` accepts dwords in {1, 3, 4} =
        # {4, 12, 16} bytes/lane (a hardware quirk -- 2 is rejected).
        # For T*HD smaller than the widest payload (e.g. T=32 HD=64 with
        # nw=4 -> 2048 bytes/tile vs 4096 bytes/full-call), drop to a
        # narrower per-lane payload so the loader still tiles cleanly.
        tile_bytes = T * HD  # 1 byte per fp8 element
        for dwords_try in sorted(attn_arch_caps("gfx950").lds_dma_dwords, reverse=True):
            bytes_per_lane = dwords_try * 4
            payload = THREADS * bytes_per_lane
            if tile_bytes >= payload and tile_bytes % payload == 0:
                K_FP8_DWORDS = dwords_try
                K_BYTES_PER_LANE = bytes_per_lane
                break
        else:
            raise AssertionError(
                f"fp8-mfma K loader: T*HD={tile_bytes} cannot be covered by "
                f"any supported async-DMA payload (THREADS={THREADS})"
            )
        K_ELEMS_PER_CALL = THREADS * K_BYTES_PER_LANE
        K_BYTES_PER_CALL = K_ELEMS_PER_CALL  # 1 byte per fp8 element
        k_fp8_calls_per_tile = tile_bytes // K_ELEMS_PER_CALL
    else:
        K_FP8_DWORDS = KV_DMA_DWORDS
        K_BYTES_PER_LANE = KV_DMA_DWORDS * 4
        k_fp8_calls_per_tile = 0  # unused
    # Byte strides for the paged-KV cache. ``KV_BYTES`` is 2 for bf16, 1
    # for fp8e4m3. The async DMA reads bytes verbatim (no implicit cast),
    # so for the FP8 K/V path the loader switches to a sync per-thread
    # dequant chain below; the byte-stride math here is shared so the
    # paged_kv_desc compiles consistently in both branches.
    # The token and block strides scale with the runtime kv head count.
    kv_stride_tok_b = b.mul(num_kv_p, b.const_i32(HD * KV_BYTES))
    kv_stride_blk_b = b.mul(kv_stride_tok_b, b.const_i32(BS))
    kv_stride_h_b = HD * KV_BYTES
    kv_block_bytes_c = kv_stride_blk_b  # one-block buffer bound

    lane_half_base = b.mul(tid, b.const_i32(8))

    K_lds_addr = b.smem_addr_of(K_lds)
    V_lds_addr = b.smem_addr_of(V_lds)
    bytes_per_buf = T * HD * 2  # one [T, HD] *working-dtype* (bf16) slab

    zero_soff = b.const_i32(0)

    # Bytes one wave's lanes write per call. `raw.ptr.buffer.load.lds`
    # writes `dwords * 4` bytes per lane lane-contiguous starting at
    # the wave-uniform `lds_dst`. Each wave issues its own instruction
    # but they share the LDS pointer unless we add a wave offset; with
    # NUM_WARPS=1 this collapses to zero.
    WAVE_BYTES = _ASYNC_DMA_WAVE_SLAB_BYTES
    if NUM_WARPS == 1:
        wave_lds_offset_i64 = b.const_i64(0)
    else:
        # ``wave_lds_offset_i32`` is wave-uniform (it derives from ``wave_id``,
        # which is constant across a wave's lanes). Pin it to SGPR via
        # ``to_sgpr_u32`` so the register allocator doesn't re-materialise
        # it as a per-lane VGPR each time the unrolled K/V-load loops
        # consume it (saves a ``v_readfirstlane_b32`` per use). See
        # ``dsl_docs/primitives/wave_and_cross_lane.md`` ("Wave-uniform
        # LDS base hoist" section).
        wave_lds_offset_i32 = b.to_sgpr_u32(b.mul(wave_id, b.const_i32(WAVE_BYTES)))
        wave_lds_offset_i64 = b.zext(wave_lds_offset_i32, I64)

    # K-specific slab-padded strides. One wave-slab == WAVE_BYTES contiguous B;
    # inserting KQ_LDS_PAD*2 bytes between slabs shifts each slab's banks while
    # leaving the intra-slab write contiguous (DMA-safe). V is untouched.
    if KQ_LDS_PAD:
        _KQ_PAD_BYTES = KQ_LDS_PAD * 2
        WAVE_BYTES_K = WAVE_BYTES + _KQ_PAD_BYTES
        bytes_per_call_K = NUM_WARPS * WAVE_BYTES_K
        bytes_per_buf_K = (T // KQ_SLAB_ROWS) * WAVE_BYTES_K
        if NUM_WARPS == 1:
            wave_lds_offset_K_i64 = b.const_i64(0)
        else:
            wave_lds_offset_K_i64 = b.zext(
                b.to_sgpr_u32(b.mul(wave_id, b.const_i32(WAVE_BYTES_K))), I64
            )
    else:
        WAVE_BYTES_K = WAVE_BYTES
        bytes_per_call_K = bytes_per_call
        bytes_per_buf_K = bytes_per_buf
        wave_lds_offset_K_i64 = wave_lds_offset_i64

    # ---- Paged KV byte descriptor (full transform DAG) ----
    # The paged-KV cache is laid out ``[num_blocks, BS, NUM_KV, HD]`` with
    # *byte* strides. The kernel addresses it via a chain of coordinate
    # transforms.
    #
    # **Single-block tile** (``N_BLOCKS_PER_TILE == 1``, ``T == BS``):
    #
    #   1. ``indirect(tile_idx -> physical_block)`` does the
    #      ``physical_block = block_tables[seq_idx*bt_stride + tile_idx]``
    #      table lookup.
    #   2. ``unmerge(linear_half -> (token, dim))`` splits the
    #      cooperative ``THREADS*8`` half count into ``(token_in_tile,
    #      head_dim)`` (token range ``[0, BS)`` here).
    #
    # **Multi-block tile** (``N_BLOCKS_PER_TILE > 1``, ``T == N_B*BS``,
    # used for prefill workloads to match Triton's ``TILE_SIZE=64`` while
    # the paged cache still has ``BS=32``):
    #
    #   1. ``unmerge(linear_half -> (block_within_tile, token, dim))``
    #      where ``block_within_tile in [0, N_B)`` and ``token in [0, BS)``.
    #   2. ``embed((tile_idx, block_within_tile) -> linear_block_idx)``
    #      with strides ``(N_B, 1)`` so
    #      ``linear_block_idx = tile_idx * N_B + block_within_tile``.
    #   3. ``indirect(linear_block_idx -> physical_block)`` looks up
    #      ``block_tables[seq_base + linear_block_idx]`` once per
    #      sub-block (per-wave-uniform when ``per_call_tokens <= BS``;
    #      we enforce this in ``supports_tiled_2d``).
    #
    # In both cases the naive base ``(physical_block, token, kv_head, dim)``
    # with byte strides ``(BS*NUM_KV*HD, NUM_KV*HD, HD, 1) * KV_BYTES``
    # produces the final byte offset. Calling
    # ``paged_kv_desc.offset(b, tile_idx=, linear_half=, kv_head=)``
    # transparently picks up the multi-block lookup; loaders are unchanged.
    # ``seq_base`` indexes the per-sequence offset into the global
    # block_tables; it's CTA-wide-uniform (depends only on ``seq_idx`` and
    # ``bt_stride_p``, both CTA constants). Pin to SGPR so the per-iter
    # ``indirect()`` table lookup inside the paged-KV descriptor doesn't
    # re-materialise the base into a VGPR.
    seq_base = b.to_sgpr_u32(b.mul(seq_idx, bt_stride_p))
    # A tile's block-table entries past the sequence's own read block 0
    # (_attention_kv_seq_tail): with short sequences (decode, kv_len = 1,
    # T = 64) they lie past the table's end, where a stale id faulted.
    block_table_max_idx = block_table_max_idx_of(
        b, seq_base, seq_len, BS, num_seqs_p, bt_stride_p
    )
    # The loop carries the page ids of the current and the next tile and reads
    # the ids of the tile after next one iteration ahead, so no copy waits on a
    # table read issued just before it; with carried ids a copy's page base goes
    # in ``soffset`` (a 64-bit cache: one resource per page). Reading a
    # multi-page tile's ids in place instead keeps them live across the loop,
    # which spills on specs that also hold Q in registers. The schedules that
    # load two tiles ahead (the K ring, grouped KV2) and tiles of more than
    # MAX_PREFETCH_PAGES pages read in place, with the base in ``voffset``.
    page_copies = PagedKVCopies(
        b,
        block_size=BS,
        head_size=HD,
        halves_per_call=KV_HALVES_PER_CALL,
        num_warps=NUM_WARPS,
        blocks_per_tile=N_BLOCKS_PER_TILE,
        calls_per_tile=kv_calls_per_tile,
        kv_bytes=KV_BYTES,
        head_stride_b=kv_stride_h_b,
        lane_half_base=lane_half_base,
        wave_id=wave_id if NUM_WARPS > 1 else None,
        kv_head=kv_head_idx,
        token_stride_b=kv_stride_tok_b,
        page_stride_b=kv_stride_blk_b,
        page_bytes=kv_block_bytes_c,
        zero_soff=zero_soff,
        i64=I64_KV_ADDR,
        page_base_in_soffset=True,
    )
    # The bf16/fp16 loaders address a K/V copy by its page (_attention_paged_kv_copies)
    # when every wave's part of each copy lies in the same page; otherwise the
    # paged-KV descriptor addresses each lane's own row. Copies that span pages
    # stay on the descriptor: with the page taken from the wave they spilled more
    # (D192 with 16-token pages, the copies ending mid-row).
    PAGE_COPIES = (
        not FAST_PAGED_KV_DESC
        and not KV_FP8
        and page_copies.wave_part_in_page
        and page_copies.uniform_blocks
    )
    PAGE_PREFETCH = (
        PAGE_COPIES
        and not RING3
        and not GROUPED_KV2
        and N_BLOCKS_PER_TILE <= MAX_PREFETCH_PAGES
    )
    page_copies.page_base_in_soffset = PAGE_PREFETCH or N_BLOCKS_PER_TILE == 1
    # Page ids already read for a tile, by the tile index value.
    tile_pages = {}
    if FAST_PAGED_KV_DESC:
        assert (BS, T, HD, NUM_KV, KV_BYTES, NUM_WARPS, kv_calls_per_tile) == (
            32,
            64,
            64,
            8,
            2,
            4,
            2,
        )

        def _fast_paged_kv_blocks(kv_tile_idx: Value) -> tuple[Value, Value]:
            block0, block1 = (
                tile_page_id(
                    b,
                    block_tables,
                    seq_base,
                    block_table_max_idx,
                    kv_tile_idx,
                    blk,
                    2,
                )
                for blk in range(2)
            )
            return block0, block1

        def _fast_paged_kv_voff(call: int, block0: Value, block1: Value):
            # Each call covers one full block. ``physical`` is uniform.
            # Returns (i64 block base byte offset, within-block i32 voffset)
            # when I64_KV_ADDR (cache may exceed the 2 GiB i32-voffset cap),
            # else the legacy single i32 voffset (fast path, base = key).
            physical = block0 if call == 0 else block1
            token = b.lshr(lane_half_base, b.const_i32(6))  # lane_half_base / HD
            dim = b.land(lane_half_base, b.const_i32(63))  # lane_half_base % HD
            token_b = b.shl(token, b.const_i32(10))  # 8 * 64 * 2
            head_b = b.shl(kv_head_idx, b.const_i32(7))  # 64 * 2
            dim_b = b.shl(dim, b.const_i32(1))
            within = b.add(b.add(token_b, head_b), dim_b)  # < 32768
            if I64_KV_ADDR:
                base_i64 = b.shl(b.zext(physical, I64), b.const_i64(15))
                return base_i64, within
            block_b = b.shl(physical, b.const_i32(15))  # 32 * 8 * 64 * 2 (i32)
            return None, b.add(block_b, within)

    else:
        _kv_base = DynamicTensorDescriptor.create(
            "paged_kv_bytes",
            coord_names=("physical_block", "token", "kv_head", "dim"),
            strides=(kv_stride_blk_b, kv_stride_tok_b, kv_stride_h_b, KV_BYTES),
        )
        if N_BLOCKS_PER_TILE == 1:
            paged_kv_desc = _kv_base.transform(
                indirect(
                    "tile_idx",
                    into="physical_block",
                    table=block_tables,
                    base=seq_base,
                    max_idx=block_table_max_idx,
                ),
                unmerge("linear_half", into=("token", "dim"), dims=(T, HD)),
            )
        else:
            paged_kv_desc = _kv_base.transform(
                unmerge(
                    "linear_half",
                    into=("block_within_tile", "token", "dim"),
                    dims=(N_BLOCKS_PER_TILE, BS, HD),
                ),
                embed(
                    ("tile_idx", "block_within_tile"),
                    into="linear_block_idx",
                    strides=(N_BLOCKS_PER_TILE, 1),
                ),
                indirect(
                    "linear_block_idx",
                    into="physical_block",
                    table=block_tables,
                    base=seq_base,
                    max_idx=block_table_max_idx,
                ),
            )
        if PAGE_COPIES:
            page_copies.emit_offsets()

    def _tile_page_id(kv_tile_idx: Value, blk) -> Value:
        return tile_page_id(
            b,
            block_tables,
            seq_base,
            block_table_max_idx,
            kv_tile_idx,
            blk,
            N_BLOCKS_PER_TILE,
        )

    def _tile_page_ids(kv_tile_idx: Value) -> list:
        return [_tile_page_id(kv_tile_idx, j) for j in range(N_BLOCKS_PER_TILE)]

    def _tile_copy_pages(kv_tile_idx: Value):
        """Each copy's block and the tile's page ids: carried by the loop, or
        read once before the copies."""
        return page_copies.tile_pages(
            lambda blk: _tile_page_id(kv_tile_idx, blk),
            tile_pages.get(id(kv_tile_idx)),
        )

    def _issue_k_load_runtime(kv_tile_idx: Value, buf_idx: Value) -> None:
        """Issue async K loads for one tile into K_lds[buf_idx].

        CK's QRKSVSAsync pipeline deliberately makes K the early-prefetch
        stream: QK can start as soon as K is visible, while V is still not
        needed until after softmax. Keeping K and V as independent streams
        avoids waiting on V before QK.

        Multi-warp: each wave's `raw.ptr.buffer.load.lds` writes a
        lane-contiguous 1 KiB slab starting at `lds_dst`. To keep the
        waves from stomping on each other we offset `lds_dst` by
        `wave_id * WAVE_BYTES`; combined with each wave's natural voff
        offset (lanes 64..127 have `tid*8 / HD` advanced by T/NUM_WARPS),
        the cooperative load fills the full `[T, HD]` slab correctly.
        """
        buf_off_i32 = b.mul(buf_idx, b.const_i32(bytes_per_buf_K))
        buf_off_i64 = b.zext(buf_off_i32, I64)
        K_buf_base = b.smem_ptr_add(K_lds_addr, buf_off_i64)
        K_wave_base = b.smem_ptr_add(K_buf_base, wave_lds_offset_K_i64)
        if FAST_PAGED_KV_DESC:
            fast_block0, fast_block1 = _fast_paged_kv_blocks(kv_tile_idx)
        elif PAGE_COPIES:
            blocks, pages = _tile_copy_pages(kv_tile_idx)
        for call in range(kv_calls_per_tile):
            k_rsrc = key_rsrc
            soff = zero_soff
            if FAST_PAGED_KV_DESC:
                base_i64, voff = _fast_paged_kv_voff(call, fast_block0, fast_block1)
                if base_i64 is not None:  # I64_KV_ADDR: per-block 64-bit base
                    k_rsrc = b.buffer_rsrc(
                        b.global_ptr_add(key, base_i64), kv_block_bytes_c
                    )
            elif PAGE_COPIES:
                _, k_rsrc, voff, soff = page_copies.copy(
                    call, blocks, pages, key, key_rsrc
                )
            else:
                linear_half = b.add(
                    b.const_i32(call * KV_HALVES_PER_CALL), lane_half_base
                )
                if I64_KV_ADDR:
                    base_i64, voff, _ = paged_kv_desc.offset_i64_split(
                        b,
                        "physical_block",
                        tile_idx=kv_tile_idx,
                        linear_half=linear_half,
                        kv_head=kv_head_idx,
                    )
                    k_rsrc = b.buffer_rsrc(
                        b.global_ptr_add(key, base_i64), kv_block_bytes_c
                    )
                else:
                    voff, _ = paged_kv_desc.offset(
                        b,
                        tile_idx=kv_tile_idx,
                        linear_half=linear_half,
                        kv_head=kv_head_idx,
                    )
            k_dst = b.smem_ptr_add(K_wave_base, b.const_i64(call * bytes_per_call_K))
            # CACHE_STREAM (SLC): one-shot streaming load, never re-read
            # within this kernel. Documented in
            # ``dsl_docs/primitives/intrinsics_and_primitives.md`` as the
            # right hint for K-loop streaming tile loads.
            b.async_buffer_load_lds_addr(
                k_rsrc, k_dst, voff, soff, KV_DMA_DWORDS, coherency=CACHE_STREAM
            )

    def _issue_v_load_runtime(
        kv_tile_idx: Value, buf_idx: Value, v_tail: bool = True
    ) -> None:
        """Issue async V loads for one tile into V_lds[0] (single-buffered).

        When V is single-buffered, ``buf_idx`` is ignored (always slot 0):
        safe because PV[i] reads retire before V[i+1] is issued in iter i+1,
        after the iter-start full drain. When ``V_DOUBLE_BUF`` is set, V[i+1]
        is prefetched into the alternate slot during iter i, so ``buf_idx``
        selects the destination slot (T*HD*2 bytes apart).
        """
        if V_DOUBLE_BUF:
            v_buf_off_i64 = b.zext(b.mul(buf_idx, b.const_i32(T * HD * 2)), I64)
            V_wave_base = b.smem_ptr_add(
                b.smem_ptr_add(V_lds_addr, v_buf_off_i64), wave_lds_offset_i64
            )
        else:
            # V is single-buffered; ignore buf_idx, always write slot 0.
            V_wave_base = b.smem_ptr_add(V_lds_addr, wave_lds_offset_i64)
        if FAST_PAGED_KV_DESC:
            fast_block0, fast_block1 = _fast_paged_kv_blocks(kv_tile_idx)
        elif PAGE_COPIES:
            blocks, pages = _tile_copy_pages(kv_tile_idx)
        # Rows past the sequence load zero: see _attention_kv_seq_tail.
        v_bound = (
            VTileBound(
                b, seq_len, kv_tile_idx, T, HD, KV_HALVES_PER_CALL, lane_half_base
            )
            if v_tail
            else None
        )
        for call in range(kv_calls_per_tile):
            v_rsrc = value_rsrc
            soff = zero_soff
            linear_half = None
            if FAST_PAGED_KV_DESC:
                base_i64, voff = _fast_paged_kv_voff(call, fast_block0, fast_block1)
                if base_i64 is not None:
                    v_rsrc = b.buffer_rsrc(
                        b.global_ptr_add(value, base_i64), kv_block_bytes_c
                    )
            elif PAGE_COPIES:
                _, v_rsrc, voff, soff = page_copies.copy(
                    call, blocks, pages, value, value_rsrc
                )
            else:
                linear_half = b.add(
                    b.const_i32(call * KV_HALVES_PER_CALL), lane_half_base
                )
                if I64_KV_ADDR:
                    base_i64, voff, _ = paged_kv_desc.offset_i64_split(
                        b,
                        "physical_block",
                        tile_idx=kv_tile_idx,
                        linear_half=linear_half,
                        kv_head=kv_head_idx,
                    )
                    v_rsrc = b.buffer_rsrc(
                        b.global_ptr_add(value, base_i64), kv_block_bytes_c
                    )
                else:
                    voff, _ = paged_kv_desc.offset(
                        b,
                        tile_idx=kv_tile_idx,
                        linear_half=linear_half,
                        kv_head=kv_head_idx,
                    )
            if v_bound is not None:
                voff = v_bound(voff, call, linear_half=linear_half)
            v_dst = b.smem_ptr_add(V_wave_base, b.const_i64(call * bytes_per_call))
            # CACHE_STREAM (SLC): V is consumed once per iter and never
            # re-read within this kernel; see _issue_k_load_runtime for
            # the rationale.
            b.async_buffer_load_lds_addr(
                v_rsrc, v_dst, voff, soff, KV_DMA_DWORDS, coherency=CACHE_STREAM
            )

    # ---------------- FP8 K/V cache: async DMA loader (round 2) ----------------
    # Two-phase split that mirrors the bf16 path's HW DMA pipeline:
    #   1. `_issue_kv_fp8_async_load` issues `raw.ptr.buffer.load.lds`
    #      writing fp8 bytes directly into K_fp8_lds / V_fp8_lds. Same
    #      dwords=4 (16 bytes/lane) as the bf16 path; one wave covers
    #      16 fp8 elements per lane vs 8 bf16 halves per lane, so fp8
    #      needs half the calls per tile (1 call vs 2 for T=64 HD=64
    #      THREADS=256).
    #   2. `_dequant_fp8_lds_to_bf16` runs in the kv loop, after the
    #      ``s_waitcnt vmcnt=0; s_barrier`` that publishes the fp8
    #      bytes. Each thread reads 8 fp8 from the fp8 slab, applies
    #      ``cvt_fp8_to_f32 * scale -> bf16``, writes 8 bf16 to the
    #      regular K_lds / V_lds slab. The dequant is LDS-to-LDS so it
    #      runs at LDS throughput (no HBM stall).
    #
    # This replaces the round-1 sync path (`_issue_fp8_dequant_loads`)
    # which issued `global_load_vN(FP8, n=8)` per chunk and blocked the
    # wave on every load. For long-prefill no-SW shapes that visit
    # 9-17 kv-tiles per CTA, the sync stall was the dominant cost
    # (5000 µs vs Triton's 50 µs measured on
    # `n254q5880k10999_fp8kv` in round 1).
    if FP8_MFMA_QK:
        # The async FP8 loader is gated on use_fp8_mfma_qk. We pick the
        # largest dwords (and per-lane payload) that the tile bytes
        # support, mirroring the K_FP8_DWORDS / K_BYTES_PER_LANE pick
        # we did for `_issue_k_fp8_mfma_async` above. This lets the
        # selector enable use_fp8_mfma_qk for small-T shapes (e.g. the
        # FP8 SW long-prefill choice T=BS=32) without an assert trip.
        FP8_DWORDS_PER_LANE = K_FP8_DWORDS
        FP8_BYTES_PER_LANE = K_BYTES_PER_LANE
        FP8_ELEMS_PER_LANE = FP8_BYTES_PER_LANE  # 1 byte per fp8 element
        FP8_ELEMS_PER_CALL = THREADS * FP8_ELEMS_PER_LANE
        FP8_CALLS_PER_TILE = (T * HD) // FP8_ELEMS_PER_CALL
        assert FP8_CALLS_PER_TILE >= 1 and (T * HD) % FP8_ELEMS_PER_CALL == 0, (
            f"fp8 async loader: T*HD={T * HD} not coverable by THREADS*{FP8_BYTES_PER_LANE}"
            f"={FP8_ELEMS_PER_CALL} (T={T}, HD={HD}, THREADS={THREADS})"
        )
        # Wave-uniform LDS offset (same idea as the bf16 path); each
        # wave's lanes write a contiguous WAVE*16-byte slab in LDS.
        FP8_WAVE_BYTES = WAVE * FP8_BYTES_PER_LANE
        FP8_BYTES_PER_CALL = FP8_ELEMS_PER_CALL  # 1 byte per fp8 element
        FP8_BYTES_PER_BUF = T * HD  # 1 byte per fp8 element

        # Lane base in ELEMENTS (== bytes for fp8) for this wave's call.
        lane_fp8_base = b.mul(tid, b.const_i32(FP8_ELEMS_PER_LANE))

        if NUM_WARPS == 1:
            wave_fp8_offset_i64 = b.const_i64(0)
        else:
            wave_fp8_offset_i32 = b.to_sgpr_u32(
                b.mul(wave_id, b.const_i32(FP8_WAVE_BYTES))
            )
            wave_fp8_offset_i64 = b.zext(wave_fp8_offset_i32, I64)

        K_fp8_lds_addr = b.smem_addr_of(K_fp8_lds)
        V_fp8_lds_addr = b.smem_addr_of(V_fp8_lds)

        def _issue_kv_fp8_async_load(
            kv_tile_idx: Value, buf_idx: Value, slot: str
        ) -> None:
            """Issue async DMA of fp8 K or V bytes into the staging slab.

            `slot` is ``"K"`` (uses K_fp8_lds[buf_idx]) or ``"V"`` (uses
            V_fp8_lds[0]; V is single-buffered, buf_idx ignored).
            """
            if slot == "K":
                rsrc = key_rsrc
                buf_off_i32 = b.mul(buf_idx, b.const_i32(FP8_BYTES_PER_BUF))
                buf_off_i64 = b.zext(buf_off_i32, I64)
                buf_base = b.smem_ptr_add(K_fp8_lds_addr, buf_off_i64)
            else:
                rsrc = value_rsrc
                # V is single-buffered; ignore buf_idx
                buf_base = V_fp8_lds_addr
            wave_base = b.smem_ptr_add(buf_base, wave_fp8_offset_i64)
            for call in range(FP8_CALLS_PER_TILE):
                # paged_kv_desc returns a BYTE offset; for fp8, linear_half
                # is interpreted as fp8-ELEMENT index (KV_BYTES=1 so element
                # offset == byte offset within a tile).
                linear_elem = b.add(
                    b.const_i32(call * FP8_ELEMS_PER_CALL), lane_fp8_base
                )
                call_rsrc = rsrc
                if I64_KV_ADDR:
                    base_i64, voff, _ = paged_kv_desc.offset_i64_split(
                        b,
                        "physical_block",
                        tile_idx=kv_tile_idx,
                        linear_half=linear_elem,
                        kv_head=kv_head_idx,
                    )
                    src_ptr = key if slot == "K" else value
                    call_rsrc = b.buffer_rsrc(
                        b.global_ptr_add(src_ptr, base_i64), kv_block_bytes_c
                    )
                else:
                    voff, _ = paged_kv_desc.offset(
                        b,
                        tile_idx=kv_tile_idx,
                        linear_half=linear_elem,
                        kv_head=kv_head_idx,
                    )
                lds_dst = b.smem_ptr_add(
                    wave_base, b.const_i64(call * FP8_BYTES_PER_CALL)
                )
                b.async_buffer_load_lds_addr(
                    call_rsrc,
                    lds_dst,
                    voff,
                    zero_soff,
                    FP8_DWORDS_PER_LANE,
                    coherency=CACHE_STREAM,
                )

        # The dequant step distributes T*HD elements across THREADS in
        # 8-element chunks (matches the existing fp8_chunks_per_thread
        # layout). Each thread reads 8 fp8 from K_fp8_lds, applies the
        # dequant chain, and writes 8 bf16 to K_lds. The K_lds layout is
        # exactly what the bf16 async DMA produces, so the rest of the
        # kernel (Q gather, QK MFMA, PV MFMA) is identical to bf16.
        fp8_dequant_elems_per_chunk = 8
        fp8_dequant_total_chunks = (T * HD) // fp8_dequant_elems_per_chunk
        assert fp8_dequant_total_chunks % THREADS == 0, (
            f"fp8 dequant: total chunks {fp8_dequant_total_chunks} must be "
            f"divisible by THREADS={THREADS}"
        )
        fp8_dequant_chunks_per_thread = fp8_dequant_total_chunks // THREADS
        fp8_cols_per_row = HD // fp8_dequant_elems_per_chunk

        def _dequant_fp8_lds_to_bf16(
            buf_idx: Value, scale: Value, fp8_lds, bf16_lds, bf16_buf: Value
        ) -> None:
            """LDS->LDS dequant: fp8 -> f32 * scale -> bf16.

            `buf_idx` selects the fp8 source buffer (for K, the active
            double-buffer slot; for V, always 0).
            `bf16_buf` selects the bf16 destination buffer (for K, always
            0 since FP8 path single-buffers the bf16 K_lds; for V, 0).
            """
            for c in range(fp8_dequant_chunks_per_thread):
                chunk_id = b.add(b.mul(b.const_i32(c), b.const_i32(THREADS)), tid)
                row = b.div(chunk_id, b.const_i32(fp8_cols_per_row))
                col = b.mul(
                    b.mod(chunk_id, b.const_i32(fp8_cols_per_row)),
                    b.const_i32(fp8_dequant_elems_per_chunk),
                )
                fp8_vec = b.smem_load_vN(
                    fp8_lds,
                    buf_idx,
                    row,
                    col,
                    dtype=FP8E4M3,
                    n=fp8_dequant_elems_per_chunk,
                )
                dequanted = []
                for i in range(fp8_dequant_elems_per_chunk):
                    fp8_v = b.vec_extract(fp8_vec, i)
                    f32_v = b.fmul(b.cvt_fp8_to_f32(fp8_v), scale)
                    dequanted.append(b.cast_f32_to(f32_v, dtype))
                packed = b.vec_pack(dequanted, dtype)
                b.smem_store_vN(
                    bf16_lds,
                    [bf16_buf, row, col],
                    packed,
                    fp8_dequant_elems_per_chunk,
                )

    # ---------------- FP8 K/V cache: sync dequant loader (round 1, kept as fallback) ----------------
    # Each thread loads one byte per fp8 element from HBM, dequantises
    # (cvt_fp8_to_f32 * scale), casts to the working bf16/fp16 dtype, and
    # stores 8 elements at a time to LDS. The total bytes per tile match
    # the async path's working-dtype LDS layout, so the rest of the
    # kernel reads K_lds / V_lds in the working dtype unchanged.
    #
    # Layout: distribute T*HD elements across THREADS threads such that
    # each thread processes a contiguous run of ``elems_per_thread`` fp8
    # bytes from HBM, lane-contiguous, then writes them as bf16 to LDS at
    # the same linear offset. We pick the chunk size to be 8 so the LDS
    # store is one ``smem_store_vN(..., n=8)``.
    fp8_elems_per_chunk = 8
    fp8_total_chunks = (T * HD) // fp8_elems_per_chunk
    if KV_FP8:
        assert fp8_total_chunks % THREADS == 0, (
            f"fp8 loader: total chunks {fp8_total_chunks} must be divisible by "
            f"THREADS={THREADS} (T={T}, HD={HD})"
        )
    fp8_chunks_per_thread = fp8_total_chunks // THREADS if KV_FP8 else 0

    def _issue_fp8_dequant_loads(
        kv_tile_idx: Value, buf_idx: Value, lds_token: str
    ) -> None:
        """Sync per-thread fp8 -> f32 -> *scale -> bf16/fp16 -> LDS.

        ``lds_token`` is either ``"K"`` or ``"V"``; selects the LDS slab
        and the per-tensor scale parameter.

        Per-chunk serial structure: each iteration issues one VMEM load,
        does the dequant chain, then publishes to LDS. The AMDGPU
        compiler's instruction scheduler interleaves the back-to-back
        chunks' loads, dequant, and stores.

        Cvt chain: uses ``cvt_pk_f32_fp8x4`` (lowers to two packed
        ``v_cvt_pk_f32_fp8`` instructions per 4 fp8 inputs) instead of
        the per-element ``cvt_fp8_to_f32`` (which the compiler does NOT
        fuse into the packed variant on its own — ISA inspection of the
        round-1 sync loader showed 48 separate ``v_cvt_f32_fp8_e32``
        instructions instead of 24 ``v_cvt_pk_f32_fp8`` for the same
        kernel). The packed primitive matches AITER's ``to_float_fp8x4``
        helper in ``csrc/include/attention_common.cuh`` which is what
        AITER's production paged-attention FP8 K/V path uses.

        For each ``fp8_elems_per_chunk = 8``-fp8 chunk we issue two
        packed cvts (4 fp8 each) — 4 ``v_cvt_pk_f32_fp8`` total per
        chunk vs the previous 8 scalar ``v_cvt_f32_fp8`` (50% fewer
        cvt-class instructions).
        """
        scale = k_scale_p if lds_token == "K" else v_scale_p
        lds = K_lds if lds_token == "K" else V_lds
        src = key if lds_token == "K" else value
        assert fp8_elems_per_chunk == 8, (
            f"FP8 dequant loader expects 8-elem chunks (got "
            f"{fp8_elems_per_chunk}); the packed-cvt path needs the chunk "
            f"to split cleanly into 2× <4 x fp8> sub-chunks."
        )
        if lds_token == "V":  # V rows past the sequence read its last row instead
            v_last_row = last_row_in_sequence(b, seq_len, kv_tile_idx, T)
        for call in range(fp8_chunks_per_thread):
            chunk_id = b.add(
                b.mul(b.const_i32(call), b.const_i32(THREADS)),
                tid,
            )
            row = b.div(chunk_id, b.const_i32(HD // fp8_elems_per_chunk))
            col = b.mul(
                b.mod(chunk_id, b.const_i32(HD // fp8_elems_per_chunk)),
                b.const_i32(fp8_elems_per_chunk),
            )
            # V: the global row it is read from; the LDS row stays ``row``.
            src_row = b.smin(row, v_last_row) if lds_token == "V" else row
            linear_half_first = b.add(
                b.mul(src_row, b.const_i32(HD)),
                col,
            )
            if I64_KV_ADDR:
                # Flat per-lane global load: full i64 byte/element offset so
                # the per-thread physical_block * stride cannot overflow the
                # cache addressing for paged caches > 2 GiB.
                voff, _ = paged_kv_desc.offset_i64(
                    b,
                    "physical_block",
                    tile_idx=kv_tile_idx,
                    linear_half=linear_half_first,
                    kv_head=kv_head_idx,
                )
            else:
                voff, _ = paged_kv_desc.offset(
                    b,
                    tile_idx=kv_tile_idx,
                    linear_half=linear_half_first,
                    kv_head=kv_head_idx,
                )
            fp8_vec = b.global_load_vN(
                src, voff, FP8E4M3, n=fp8_elems_per_chunk, align=fp8_elems_per_chunk
            )
            # Split <8 x fp8> into 2x <4 x fp8> via extract+pack so we
            # can apply the packed cvt (the LLVM backend collapses the
            # extract+pack chain back into a bitcast-equivalent shuffle
            # once it sees the cvt.pk.f32.fp8 operand is whole-i32).
            lo_quad = b.vec_pack(
                [b.vec_extract(fp8_vec, i) for i in range(4)],
                FP8E4M3,
            )
            hi_quad = b.vec_pack(
                [b.vec_extract(fp8_vec, i) for i in range(4, 8)],
                FP8E4M3,
            )
            # CORRECTNESS: ``v_cvt_scalef32_pk_f32_fp8`` interprets its
            # ``scale`` operand as an E8M0 microscaling factor (only the
            # f32 exponent bits matter, mantissa is discarded). For
            # arbitrary per-tensor scales like ``k_scale = max_abs/448 ≈
            # 0.011`` the hardware silently rounds to the nearest
            # power-of-two (0.0078 instead of 0.011), giving outputs
            # ~0.71x of expected. Power-of-two scales happen to work
            # bit-correctly by coincidence, which is why the original
            # bench-driven "win" measurement looked correct on shapes
            # whose extracted ``k_scale`` rounded toward the right
            # exponent.
            #
            # The correct sequence is unfused: ``cvt_pk_f32_fp8`` (no
            # scaling) followed by a regular ``v_pk_mul`` against the
            # f32 scale. We pay ~4 extra packed muls per inner-loop
            # iter; that's the cost of being correct for non-pow2
            # scales. A future fast path can detect pow2 scales and
            # opt into the fused intrinsic, but the production trace
            # has only non-pow2 scales.
            lo_f32x4 = b.cvt_pk_f32_fp8x4(lo_quad)
            hi_f32x4 = b.cvt_pk_f32_fp8x4(hi_quad)
            lo_scaled = []
            hi_scaled = []
            for i in range(4):
                lo_scaled.append(b.fmul(b.vec_extract(lo_f32x4, i), scale))
                hi_scaled.append(b.fmul(b.vec_extract(hi_f32x4, i), scale))
            lo_f32x4 = b.vec_pack(lo_scaled, F32)
            hi_f32x4 = b.vec_pack(hi_scaled, F32)
            dequanted = []
            for i in range(4):
                dequanted.append(b.cast_f32_to(b.vec_extract(lo_f32x4, i), dtype))
            for i in range(4):
                dequanted.append(b.cast_f32_to(b.vec_extract(hi_f32x4, i), dtype))
            packed = b.vec_pack(dequanted, dtype)
            b.smem_store_vN(lds, [buf_idx, row, col], packed, fp8_elems_per_chunk)
        # Caller is expected to issue a `b.sync()` (LDS visibility) when
        # appropriate. The sync loader has no in-flight async work, so the
        # consumer side only needs the LDS barrier, not VMEM waitcnt.

    def _issue_k_fp8_mfma_async(kv_tile_idx: Value, buf_idx: Value) -> None:
        """fp8-K-LDS path: async DMA raw fp8 K bytes into fp8 K_lds.

        K_lds is allocated as fp8 (8 KB for double-buf at T=64 HD=64 vs
        16 KB bf16). The async DMA writes ``K_BYTES_PER_LANE`` bytes per
        lane per call; the dwords selector is picked at build time from
        {1, 2, 4} = {4, 8, 16} bytes/lane based on T*HD so the loader
        works for both T=64 (16 B/lane) and T=32 (8 B/lane) tiles. QK
        reads K_lds as fp8 and dequants in-register with k_scale to the
        bf16 input the standard bf16 MFMA expects.
        """
        buf_off_i32 = b.mul(buf_idx, b.const_i32(T * HD))  # fp8: 1 byte/elem
        buf_off_i64 = b.zext(buf_off_i32, I64)
        K_buf_base = b.smem_ptr_add(K_lds_addr, buf_off_i64)
        # Per-wave LDS offset in BYTES.
        if NUM_WARPS == 1:
            wave_fp8_off_i64 = b.const_i64(0)
        else:
            wave_fp8_off_i32 = b.to_sgpr_u32(
                b.mul(wave_id, b.const_i32(WAVE * K_BYTES_PER_LANE))
            )
            wave_fp8_off_i64 = b.zext(wave_fp8_off_i32, I64)
        K_wave_base = b.smem_ptr_add(K_buf_base, wave_fp8_off_i64)
        # Lane base in fp8 ELEMENTS (== bytes for fp8).
        lane_fp8_base = b.mul(tid, b.const_i32(K_BYTES_PER_LANE))
        for call in range(k_fp8_calls_per_tile):
            linear_elem = b.add(b.const_i32(call * K_ELEMS_PER_CALL), lane_fp8_base)
            k_rsrc = key_rsrc
            if I64_KV_ADDR:
                base_i64, voff, _ = paged_kv_desc.offset_i64_split(
                    b,
                    "physical_block",
                    tile_idx=kv_tile_idx,
                    linear_half=linear_elem,
                    kv_head=kv_head_idx,
                )
                k_rsrc = b.buffer_rsrc(
                    b.global_ptr_add(key, base_i64), kv_block_bytes_c
                )
            else:
                voff, _ = paged_kv_desc.offset(
                    b,
                    tile_idx=kv_tile_idx,
                    linear_half=linear_elem,
                    kv_head=kv_head_idx,
                )
            k_dst = b.smem_ptr_add(K_wave_base, b.const_i64(call * K_BYTES_PER_CALL))
            b.async_buffer_load_lds_addr(
                k_rsrc,
                k_dst,
                voff,
                zero_soff,
                K_FP8_DWORDS,
                coherency=CACHE_STREAM,
            )

    def _issue_v_fp8_mfma_async(kv_tile_idx: Value) -> None:
        """Native-fp8 PV path: async DMA raw fp8 V bytes into V_lds[0].

        This mirrors `_issue_k_fp8_mfma_async` but V is single-buffered.
        V is consumed once by PV after the softmax/P publish phase; the
        loop's existing `s_waitcnt(vmcnt=0, lgkmcnt=0); sync` before PV
        makes the raw fp8 bytes visible before the `ds_read_b64_tr_b8`
        transpose reads.
        """
        V_buf_base = V_lds_addr
        if NUM_WARPS == 1:
            wave_fp8_off_i64 = b.const_i64(0)
        else:
            wave_fp8_off_i32 = b.to_sgpr_u32(
                b.mul(wave_id, b.const_i32(WAVE * K_BYTES_PER_LANE))
            )
            wave_fp8_off_i64 = b.zext(wave_fp8_off_i32, I64)
        V_wave_base = b.smem_ptr_add(V_buf_base, wave_fp8_off_i64)
        lane_fp8_base = b.mul(tid, b.const_i32(K_BYTES_PER_LANE))
        for call in range(k_fp8_calls_per_tile):
            linear_elem = b.add(b.const_i32(call * K_ELEMS_PER_CALL), lane_fp8_base)
            voff, _ = paged_kv_desc.offset(
                b,
                tile_idx=kv_tile_idx,
                linear_half=linear_elem,
                kv_head=kv_head_idx,
            )
            v_dst = b.smem_ptr_add(V_wave_base, b.const_i64(call * K_BYTES_PER_CALL))
            b.async_buffer_load_lds_addr(
                value_rsrc,
                v_dst,
                voff,
                zero_soff,
                K_FP8_DWORDS,
                coherency=CACHE_STREAM,
            )

    def _issue_v_fp8_mfma_stripe(kv_tile_idx: Value) -> None:
        """Load raw fp8 V and store it into V_lds as
        [V_BUFS=1, N_STRIPES=HD/16, T, 16].

        Each thread loads 8 contiguous fp8 values from V[token, col..col+7]
        in HBM, then writes them as one 8-byte LDS vec store into the
        owning stripe at V_lds[0, col/16, token, col%16].

        Because our chunk size is exactly 8 fp8 (= half a 16-byte stripe
        row), col%16 is always 0 or 8 — both 8-byte-aligned, so the LDS
        vec store stays b64 and there is no scalar-byte regression.
        """
        # Rows past the sequence read its last row instead.
        last_row = last_row_in_sequence(b, seq_len, kv_tile_idx, T)
        for call in range(fp8_chunks_per_thread):
            chunk_id = b.add(
                b.mul(b.const_i32(call), b.const_i32(THREADS)),
                tid,
            )
            token = b.div(chunk_id, b.const_i32(HD // fp8_elems_per_chunk))
            col = b.mul(
                b.mod(chunk_id, b.const_i32(HD // fp8_elems_per_chunk)),
                b.const_i32(fp8_elems_per_chunk),
            )
            # The global row it is read from; the LDS row stays ``token``.
            src_token = b.smin(token, last_row)
            linear_first = b.add(b.mul(src_token, b.const_i32(HD)), col)
            voff, _ = paged_kv_desc.offset(
                b,
                tile_idx=kv_tile_idx,
                linear_half=linear_first,
                kv_head=kv_head_idx,
            )
            fp8_vec = b.global_load_vN(
                value, voff, FP8E4M3, n=fp8_elems_per_chunk, align=fp8_elems_per_chunk
            )
            stripe_idx = b.div(col, b.const_i32(16))
            col_in_stripe = b.mod(col, b.const_i32(16))
            b.smem_store_vN(
                V_lds,
                [b.const_i32(0), stripe_idx, token, col_in_stripe],
                fp8_vec,
                fp8_elems_per_chunk,
            )

    def _issue_k(tile_idx: Value, buf_idx: Value) -> None:
        """Issue a K load into the appropriate LDS slab.

        Three paths:
        - bf16: async DMA to bf16 K_lds.
        - FP8 sync dequant (round 1): per-thread `global_load_vN(FP8)` +
          dequant chain + LDS store to bf16 K_lds. Implicitly pipelined
          across chunks by the AMDGPU backend.
        - FP8 native MFMA (round 2 v2, `use_fp8_mfma_qk=True`): async DMA
          of raw fp8 bytes to fp8 K_lds. No dequant; the MFMA op reads
          fp8 directly and the k_scale is applied to the f32 accumulator
          via the folded post-MFMA `qk_scale` constant.
        """
        if K_FP8_MFMA:
            _issue_k_fp8_mfma_async(tile_idx, buf_idx)
        elif KV_FP8:
            _issue_fp8_dequant_loads(tile_idx, buf_idx, "K")
        else:
            _issue_k_load_runtime(tile_idx, buf_idx)

    def _issue_v(tile_idx: Value, buf_idx: Value, v_tail: bool = True) -> None:
        """Issue a V load (single-buffered). See `_issue_k` for FP8 notes.

        ``V_lds`` is allocated with ``V_BUFS=1`` so only slot 0 is valid.
        The caller passes ``cur_buf`` (which alternates 0/1 across iters
        for the K double-buffer), but for V we MUST pin it to slot 0 --
        passing ``buf_idx=1`` into the FP8 sync loader produces an OOB
        LDS store at ``V_lds[1, ...]`` which lands on top of the
        subsequent LDS slabs (P_lds, Acc_lds). For BLOCK_M=64 T=64 the
        clobber happens to land exactly on P_lds and is overwritten by
        the softmax publish before PV reads it (so the bug is invisible).
        For BLOCK_M in {16, 32} P_lds is smaller (2 KB or 4 KB), the OOB
        write extends past P_lds into Acc_lds (and whatever follows),
        and the kernel produces large output errors (max_abs ~9-11 vs
        the FP8 noise floor of ~0.3). The bf16 path is unaffected
        because ``_issue_v_load_runtime`` ignores ``buf_idx`` and uses
        ``V_lds_addr`` directly. Fix: always pin slot 0 for V.
        """
        if PV_FP8_MFMA:
            _issue_v_fp8_mfma_stripe(tile_idx)
        elif KV_FP8:
            _issue_fp8_dequant_loads(tile_idx, b.const_i32(0), "V")
        else:
            _issue_v_load_runtime(tile_idx, buf_idx, v_tail)

    def _read_k8_mfma_operand(buf_idx: Value, k_row: Value, k_off: Value) -> Value:
        """Read 8 K elements from K_lds as the bf16 MFMA operand.

        For the fp8-in-LDS path (``K_FP8_MFMA``) K_lds holds raw fp8 bytes
        (half the LDS of bf16 -> higher occupancy). Dequant in register --
        ``cvt_pk_f32_fp8`` + ``* k_scale`` + cast -- to the exact 8 bf16 the
        bf16 K_lds path would have held (bit-identical), then feed the
        standard bf16 MFMA. (Unfused cvt + explicit f32 multiply: the fused
        ``cvt_scalef32`` truncates non-pow2 scales; see
        ``dequant_fp8x8_to_dtype``.) Otherwise read bf16 directly. Every QK
        path (16x16, 32x32 and transposed 32x32) reads K through here, so
        each reads K in the type and layout the K copy wrote.
        """
        if KQ_XOR_SWIZZLE:
            # Measurement-only vanilla XOR swizzle: permute the read column by
            # the low 3 bits of the row so 8 consecutive rows land on distinct
            # banks (col ^= (row & 7) << 3, i.e. (row%8)*8 halves; stays 8-half
            # aligned + in [0, HD)). Read-only -> numerically wrong; used solely
            # to measure the SQ_LDS_BANK_CONFLICT delta.
            k_off = b.xor(k_off, b.mul(b.mod(k_row, b.const_i32(8)), b.const_i32(8)))
        if KQ_LDS_PAD:
            # Slab-granularity padded layout: K_lds is
            # [K_BUFS, T/SLAB_ROWS, SLAB_ROWS*HD + PAD]. Map the logical
            # (row, col) to (slab, row_in_slab*HD + col) so the read hits the
            # same padded slot the DMA wrote (write+read consistent).
            slab = b.div(k_row, b.const_i32(KQ_SLAB_ROWS))
            col_in_slab = b.add(
                b.mul(b.mod(k_row, b.const_i32(KQ_SLAB_ROWS)), b.const_i32(HD)),
                k_off,
            )
            return b.smem_load_vN(K_lds, buf_idx, slab, col_in_slab, dtype=dtype, n=8)
        if not K_FP8_MFMA:
            return b.smem_load_vN(K_lds, buf_idx, k_row, k_off, dtype=dtype, n=8)
        if FP8_NATIVE_QK:
            # Native fp8 QK: hand the raw fp8 K straight to the fp8 MFMA --
            # no dequant. (k_scale is folded into qk_scale post-MFMA.)
            return b.smem_load_vN(K_lds, buf_idx, k_row, k_off, dtype=FP8E4M3, n=8)
        k_fp8 = b.smem_load_vN(K_lds, buf_idx, k_row, k_off, dtype=FP8E4M3, n=8)
        return dequant_fp8x8_to_dtype(b, k_fp8, k_scale_p, dtype)

    # ---- Per-lane Q → VGPR gather (eliminates per-iter Q LDS reads) ----
    # Each lane reads its MFMA-A operand slice of Q (16 halves per atom)
    # into VGPRs ONCE per CTA. Subsequent QK iterations use ``Q_reg``
    # directly instead of paying the 16-way bank-conflicted Q_lds read
    # ``num_tiles`` times. Per lane VGPR cost: 8 halves × QK_K_ITERS ×
    # M_ATOMS_PER_WARP = up to 32 halves = 16 VGPRs for
    # ``BLOCK_M_PER_WARP=32``.
    Q_reg = [[None] * QK_K_ITERS for _ in range(M_ATOMS_PER_WARP)]
    if not (USE_MFMA_32X32 and SKIP_LEGACY_QREG) and not Q_DIRECT_REG:
        for atom in range(M_ATOMS_PER_WARP):
            q_row_atom = b.add(wave_row_base, b.add(b.const_i32(atom * 16), lane_col))
            # Map Q_row → (buf, row_in_buf) for the K_lds-aliased case.
            if Q_ALIAS_K:
                if Q_USES_DUAL_SLOT:
                    q_buf_atom = b.div(q_row_atom, b.const_i32(T))
                    q_row_in_buf_atom = b.mod(q_row_atom, b.const_i32(T))
                else:
                    q_buf_atom = b.const_i32(0)
                    q_row_in_buf_atom = q_row_atom
            for k in range(QK_K_ITERS):
                q_col_off = b.add(b.const_i32(k * 32), b.mul(lane_rg, b.const_i32(8)))
                q_load_idx_args = (
                    (q_buf_atom, q_row_in_buf_atom, q_col_off)
                    if Q_ALIAS_K
                    else (q_row_atom, q_col_off)
                )
                # Always gather as bf16; the fp8 cast (if needed) happens
                # AFTER the dynamic q_scale reduction so we have the right
                # scale to use. For non-fp8-MFMA paths this is just the
                # original Q register.
                Q_reg[atom][k] = b.smem_load_vN(
                    Q_lds, *q_load_idx_args, dtype=dtype, n=8
                )

        if Q_ALIAS_K:
            # Drain the per-lane Q-gather LDS reads BEFORE issuing K[0] async
            # write to the same K_lds[0] slot. Without this, the async DMA's
            # LDS write can race with the in-flight ds_read, corrupting Q
            # for the first QK iter. One-time cost at kernel start.
            b.s_waitcnt(lgkmcnt=0)
            b.sync()

    # ---- Per-lane Q gather for CK Tile/Triton 32x32x16 QK geometry ----
    #
    # This is the main-kernel migration path for long-prefill. It is not a
    # separate fallback kernel. Once the downstream mask/softmax/PV sections
    # consume the 32x32 accumulator layout, this replaces the 16x16x32
    # QK body above for long-prefill shapes.
    #
    # CK Tile traits for M32N32K16:
    #   A (Q) per lane: <8 x dtype>
    #     row = wave_row_base + (lane % 32)
    #     k   = k_iter*16 + (lane/32)*8 + [0..7]
    #   B (K^T) per lane: <8 x dtype>
    #     n   = n_tile*32 + (lane % 32)
    #     k   = k_iter*16 + (lane/32)*8 + [0..7]
    #   C per lane: <16 x f32>
    #     row = wave_row_base + ((elem//4)*8 + (lane/32)*4 + elem%4)
    #     col = tile_off + n_tile*32 + (lane % 32)
    #
    # The key structural win is that each lane owns 16 scores in one column
    # rather than 4 scores. Softmax can reduce most values in-lane with
    # chained v_max3 and only then use 32-lane-half shuffles. The old
    # layout needed 4-stage row-group shuffles for every row slot.
    if USE_MFMA_32X32:
        # K: both fp8 modes are supported now -- the sync-dequant loader
        # writes bf16 K_lds (read directly), and the fp8-in-LDS loader
        # (``use_fp8_mfma_qk``) keeps raw fp8 in K_lds, which
        # ``_read_k8_mfma_operand`` dequants in-register to bf16 before the
        # 32x32 MFMA (half the K LDS footprint -> higher occupancy).
        # V: the 32x32 PV reads V_lds as bf16, so native-fp8 PV (V kept fp8
        # in LDS) is not wired into the transposed PV yet.
        if FP8_MFMA_PV:
            raise NotImplementedError(
                "32x32x16 PV needs bf16 V in LDS; disable use_fp8_mfma_pv "
                "(it is broken / slower anyway) for the fp8 combo"
            )
        Q32_reg = [None] * QK_K_ITERS
        lane_half = b.div(lane, b.const_i32(32))
        lane_col32 = b.mod(lane, b.const_i32(32))
        q32_row = b.add(wave_row_base, lane_col32)
        if Q_ALIAS_K:
            if Q_USES_DUAL_SLOT:
                q32_buf = b.div(q32_row, b.const_i32(T))
                q32_row_in_buf = b.mod(q32_row, b.const_i32(T))
            else:
                q32_buf = b.const_i32(0)
                q32_row_in_buf = q32_row

        # Q re-read: read Q from the dedicated Q_lds inside the QK loop instead
        # of holding the whole Q tile in VGPRs (frees ~32 archVGPR). Q_REREAD
        # forces Q_ALIAS_K=False so Q_lds is dedicated and survives K prefetch.
        Q_REREAD = bool(spec.use_q_reread)

        def _read_q32(k: int) -> Value:
            q32_col = b.add(b.const_i32(k * 16), b.mul(lane_half, b.const_i32(8)))
            return b.smem_load_vN(Q_lds, q32_row, q32_col, dtype=dtype, n=8)

        # direct-to-register Q gather (Triton-style): compute the global
        # (token, head, dim) of this lane's 8-element Q operand and load it
        # straight from HBM into VGPRs. (q32_row, q32_col) index the BLOCK_M x
        # HD Q tile EXACTLY as the LDS-staged path would have read from Q_lds,
        # so the <8 x dtype> operand is bit-identical to the staged path.
        #   row -> q_pos = qb_start_pos + row // NQK ; qh = kv_head*NQK + row%NQK
        #   col -> dim
        # Out-of-range (token >= q_len or head >= num_query_heads) lanes read 0 (masked),
        # matching the staging store's zero-fill.
        def _read_q32_global(k: int) -> Value:
            q32_col = b.add(b.const_i32(k * 16), b.mul(lane_half, b.const_i32(8)))
            qg_pos = b.add(qb_start_pos, b.div(q32_row, b.const_i32(NQK)))
            qg_h = b.add(
                b.mul(kv_head_idx, b.const_i32(NQK)),
                b.mod(q32_row, b.const_i32(NQK)),
            )
            qg_mask = b.land(
                b.cmp_lt(qg_pos, cur_batch_q_len),
                b.cmp_lt(qg_h, num_qh_p),
            )
            qg_pos_safe = b.select(qg_mask, qg_pos, b.const_i32(0))
            qg_h_safe = b.select(qg_mask, qg_h, b.const_i32(0))
            qg_off, _ = q_desc.offset(
                b,
                token=b.add(cu_q_start, qg_pos_safe),
                head=qg_h_safe,
                dim=b.const_i32(0),
            )
            v8 = b.global_load_vN(query, b.add(qg_off, q32_col), dtype, 8, align=16)
            return b.vector_select(b.vector_splat(qg_mask, 8), v8, z8)

        if Q_DIRECT_REG:
            for k in range(QK_K_ITERS):
                Q32_reg[k] = _read_q32_global(k)
            # No Q_lds round-trip, so no LDS drain/barrier needed before K[0].
        for k in range(0) if (Q_REREAD or Q_DIRECT_REG) else range(QK_K_ITERS):
            q32_col = b.add(b.const_i32(k * 16), b.mul(lane_half, b.const_i32(8)))
            q32_idx_args = (
                (q32_buf, q32_row_in_buf, q32_col) if Q_ALIAS_K else (q32_row, q32_col)
            )
            q32 = b.smem_load_vN(Q_lds, *q32_idx_args, dtype=dtype, n=8)
            if FP8_NATIVE_QK:
                # Quantize the Q operand to fp8 once so the QK MFMA can run
                # native fp8xfp8 (no per-tile K dequant). Q values are unit-
                # scale bf16, well within fp8 e4m3 range.
                q32 = b.vec_pack(
                    [
                        b.cvt_f32_to_fp8(b.cast_to_f32(b.vec_extract(q32, i)))
                        for i in range(8)
                    ],
                    FP8E4M3,
                )
            Q32_reg[k] = q32
        if Q_ALIAS_K:
            # Q32_reg was gathered AFTER the original Q_reg drain above.
            # When Q_lds aliases K_lds, the upcoming K[0] async prefetch
            # writes into the same LDS slabs. Drain these 32x32 Q reads too
            # before issuing K[0], otherwise random Q (but not all-zero Q)
            # suffers sparse large errors from read/write races.
            b.s_waitcnt(lgkmcnt=0)
            b.sync()

    # ULP-correct fp8-K LDS path -- NO Q quantisation, Q stays bf16.
    # K_FP8_MFMA is True iff K_lds holds raw fp8 bytes (saving 8 KB of
    # LDS at T=64/HD=64 and halving the K HBM->LDS DMA). The QK MFMA
    # dequants K fp8 -> bf16 IN-REGISTER and runs the standard bf16
    # ``mfma_f32_16x16x32_bf16``. The bf16 fed to MFMA is bit-identical
    # to the bf16 the current default path stores in bf16 K_lds, so
    # outputs are ULP-identical to default and to Triton's fp8 path
    # (which also stays in bf16 for ``S = qk_scale * tl.dot(Q, K_bf16)``).
    # An earlier variant of this flag also quantised Q to fp8 and used
    # the native fp8 MFMA; that variant lost ULP correctness and was
    # dropped. See the spec docstring for the history.
    # NOTE: above re-cast also requires Q_lds to still hold the bf16
    # Q. For Q_ALIAS_K the K[0] prefetch (issued below) would
    # overwrite Q_lds, so we DELAY the K issue until after this cast.
    # The Q_ALIAS_K drain barrier above already ran; the K issue is
    # the next thing scheduled, so this ordering is naturally
    # correct in the IR.

    if PAGE_PREFETCH:
        # Page ids of the first tile and of the one after it, carried into the
        # loop; iteration i then reads the ids of tile i + 2.
        start_next_raw = b.add(tile_start, b.const_i32(1))
        start_next = b.select(
            b.cmp_lt(start_next_raw, tile_end), start_next_raw, tile_start
        )
        start_pages = _tile_page_ids(tile_start)
        start_next_pages = _tile_page_ids(start_next)
        tile_pages[id(tile_start)] = start_pages

    # Prefetch tile_start's K into buffer 0 BEFORE the loop (and V, and the deep-ring slot 1).
    # Emitted here by default; with runtime_branch_before_prefetch it is emitted inside each
    # unswitch arm instead, so the branch sits before these loads.
    def _pre_loop_issue():
        _issue_k(tile_start, b.const_i32(0))
        if RING3:
            # Deep ring: also pre-issue K[start+1] into slot 1 so the ring is
            # primed with 2 tiles before the loop. Iter 0 then prefetches K[start+2]
            # into slot 2, keeping 3 K tiles resident. The clamp keeps the index in
            # range when the loop has fewer than 2 tiles (then this duplicates the
            # last tile into slot 1; QK on it is masked out / never consumed because
            # the loop trip count is < ring depth, so it is a harmless prefetch).
            tile_start1_raw = b.add(tile_start, b.const_i32(1))
            tile_start1 = b.select(
                b.cmp_lt(tile_start1_raw, tile_end), tile_start1_raw, tile_start
            )
            _issue_k(tile_start1, b.const_i32(1))
        # V double-buffer: also prefetch tile_start's V into slot 0 before the loop
        # so iter 0 finds V ready (mirrors the K prologue). Each iter then prefetches
        # V[i+1] into the alternate slot instead of issuing V[i] in-iter.
        if V_DOUBLE_BUF:
            _issue_v(tile_start, b.const_i32(0))

    pre_loop = _pre_loop_issue if spec.runtime_branch_before_prefetch else None
    if pre_loop is None:
        _pre_loop_issue()

    # ---------------- KV tile loop ----------------
    # Double-buffered: we carry ``cur_buf`` (the buffer that holds tile i's
    # data) through the loop. At iter i we:
    #   1. Wait for current K (prefetched by the previous iteration, or the
    #      pre-loop prologue).
    #   2. Compute QK.
    #   3. Issue current V, then next K, and run softmax while both are in
    #      flight. Since current V is older than next K in the VMEM/LGKM
    #      queues, a partial wait with ``kv_calls_per_tile`` pending leaves
    #      next K in flight while making current V visible for PV.
    #   4. ``s_barrier`` to make tile i's data visible to all reads.
    #   5. Wait for current V, publish P_lds, then run PV.
    #   6. Yield ``(m, l, acc, nxt_buf)`` so the next iter consumes nxt_buf.
    cur_buf_init = b.const_i32(0)
    iter_args.append(("cur_buf", cur_buf_init))
    if PAGE_PREFETCH:
        for j in range(N_BLOCKS_PER_TILE):
            iter_args.append((f"page_cur{j}", start_pages[j]))
        for j in range(N_BLOCKS_PER_TILE):
            iter_args.append((f"page_next{j}", start_next_pages[j]))

    # ---------------- LICM hoist: per-reg invariants ----------------
    # ``qp_r``, ``qh_r``, ``row_ok``, ``causal_lim``, and ``alibi_per_row``
    # depend only on CTA-level constants (``wave_row_base``, ``lane_rg``,
    # ``qb_start_pos``, ``kv_head_idx``, ``cur_batch_q_len``, ``context_len``,
    # ``num_qh_p``, ``NQK``). Computing them BEFORE the kvloop avoids paying
    # them per kv tile. LLVM LICM should hoist them automatically, but
    # explicit hoisting makes the IR's hot path leaner and eliminates a
    # source of compiler-scheduling variability. The per-reg arrays
    # ``hoist_*[reg]`` for ``reg in range(REGS_PER_LANE)`` are indexed by
    # the per-lane row slot.
    hoist_row = []
    hoist_qp_r = []
    hoist_qh_r = []
    hoist_row_ok = []
    hoist_causal_lim = []
    for reg in range(REGS_PER_LANE):
        if USE_MFMA_32X32:
            row = b.add(wave_row_base, _mfma_32x32_c_row(b, lane, reg))
        else:
            row = b.add(wave_row_base, _in_warp_row(reg))
        qp_r = b.add(qb_start_pos, b.div(row, b.const_i32(NQK)))
        qh_r = b.add(b.mul(kv_head_idx, b.const_i32(NQK)), b.mod(row, b.const_i32(NQK)))
        _row_ok_inner = b.land(
            b.cmp_lt(qp_r, cur_batch_q_len),
            b.cmp_lt(qh_r, num_qh_p),
        )
        row_ok = (
            b.land(_row_ok_inner, b.cmp_lt(row, b.const_i32(VALID_ROWS)))
            if VALID_ROWS < BLOCK_M
            else _row_ok_inner
        )
        causal_lim = b.add(context_len, qp_r)
        hoist_row.append(row)
        hoist_qp_r.append(qp_r)
        hoist_qh_r.append(qh_r)
        hoist_row_ok.append(row_ok)
        hoist_causal_lim.append(causal_lim)

    if USE_ALIBI:

        def _alibi_hoist():
            slopes = []
            for reg in range(REGS_PER_LANE):
                qh_r = hoist_qh_r[reg]
                qh_ok = b.cmp_lt(qh_r, num_qh_p)
                slopes.append(
                    b.masked_global_load(
                        alibi_slopes_ptr,
                        qh_r,
                        qh_ok,
                        b.const_f32(0.0),
                        dtype=F32,
                        align=4,
                    )
                )
            return slopes

        hoist_alibi = _gated(
            "alibi",
            pg_alibi,
            REGS_PER_LANE,
            lambda: [b.const_f32(0.0) for _ in range(REGS_PER_LANE)],
            _alibi_hoist,
        )
    else:
        hoist_alibi = None

    if USE_MFMA_32X32 and TRANSPOSED_QK_32X32 and TRANSPOSED_INVARIANT_HOIST:
        st_q_row = b.add(wave_row_base, _mfma_32x32_c_col(b, lane, 0))
        st_qp = b.add(qb_start_pos, b.div(st_q_row, b.const_i32(NQK)))
        st_qh = b.add(
            b.mul(kv_head_idx, b.const_i32(NQK)), b.mod(st_q_row, b.const_i32(NQK))
        )
        _st_row_ok_inner = b.land(
            b.cmp_lt(st_qp, cur_batch_q_len),
            b.cmp_lt(st_qh, num_qh_p),
        )
        st_row_ok = (
            b.land(_st_row_ok_inner, b.cmp_lt(st_q_row, b.const_i32(VALID_ROWS)))
            if VALID_ROWS < BLOCK_M
            else _st_row_ok_inner
        )
        st_causal_lim = b.add(context_len, st_qp)
    else:
        st_q_row = None
        st_qp = None
        st_qh = None
        st_row_ok = None
        st_causal_lim = None

    # Transposed-32x32 ALiBi slope hoist. ``st_qh`` is per-lane (constant
    # across reg/n), so the slope is per-lane too. We load it once outside
    # the kvloop and reuse it for every (reg, n) inside the
    # transposed-softmax block. When ``TRANSPOSED_INVARIANT_HOIST`` is
    # off and ``TRANSPOSED_MASK_ONCE`` is on we recompute per-iter
    # inside the kvloop instead.
    if (
        USE_ALIBI
        and USE_MFMA_32X32
        and TRANSPOSED_QK_32X32
        and TRANSPOSED_INVARIANT_HOIST
    ):

        def _st_slope():
            st_qh_ok = b.cmp_lt(st_qh, num_qh_p)
            return [
                b.masked_global_load(
                    alibi_slopes_ptr,
                    st_qh,
                    st_qh_ok,
                    b.const_f32(0.0),
                    dtype=F32,
                    align=4,
                )
            ]

        st_alibi_slope = _gated(
            "alibi", pg_alibi, 1, lambda: [b.const_f32(0.0)], _st_slope
        )[0]
    else:
        st_alibi_slope = None

    kv_step = b.const_i32(2 if GROUPED_KV2 else 1)

    # NOTE: the per-tile body lives in a local ``_emit_kv_body`` closure. An
    # earlier experiment drove it from TWO phases (a "full tile" phase with
    # the causal mask elided -- provably a no-op since ``select(true, s, -inf)
    # == s`` -- and a masked boundary phase) to cut the per-element mask VALU.
    # It was bit-exact but ~7% SLOWER: this kernel is latency/occupancy-bound,
    # not VALU-throughput-bound, so duplicating the ~1100-line body across two
    # loops cost more in I-cache / code size than the masking VALU it saved.
    # Kept as a single masked loop. ``skip_mask`` is wired through (always
    # False here) so the experiment can be re-tried behind a flag if a future
    # change makes the kernel throughput-bound.
    def _emit_kv_body(
        kv_tile_iv,
        carry,
        skip_mask,
        *,
        softcap_on,
        bias_on,
        alibi_on,
        qq_on,
        w_bias=None,
        w_qq=None,
        v_tail=True,
        TRANSPOSED_MASK_LIMIT=TRANSPOSED_MASK_LIMIT,
        TRANSPOSED_INVARIANT_HOIST=TRANSPOSED_INVARIANT_HOIST,
        TRANSPOSED_MASK_ONCE=TRANSPOSED_MASK_ONCE,
    ):
        m_vals = [carry[2 * r] for r in range(SOFTMAX_STATE_SLOTS)]
        l_vals = [carry[2 * r + 1] for r in range(SOFTMAX_STATE_SLOTS)]
        ml_count = 2 * SOFTMAX_STATE_SLOTS
        acc_vals = [
            carry[ml_count + n * ACC_M_ATOMS + a]
            for n in range(ACC_N_TILES)
            for a in range(ACC_M_ATOMS)
        ]

        # acc_vals is flat indexed by (n * M_ATOMS_PER_WARP + atom).
        def _acc_get(n: int, atom: int) -> Value:
            return acc_vals[n * ACC_M_ATOMS + atom]

        cur_buf = carry[ml_count + ACC_N_TILES * ACC_M_ATOMS]
        if PAGE_PREFETCH:
            pages_at = ml_count + ACC_N_TILES * ACC_M_ATOMS + 1
            cur_pages = list(carry[pages_at : pages_at + N_BLOCKS_PER_TILE])
            next_pages = list(
                carry[pages_at + N_BLOCKS_PER_TILE : pages_at + 2 * N_BLOCKS_PER_TILE]
            )
            tile_pages[id(kv_tile_iv)] = cur_pages
        if RING3:
            # 3-slot ring: cur_buf holds K[i]; (cur_buf+1)%3 holds K[i+1]
            # (prefetched last iter / prologue); the prefetch target for K[i+2]
            # is (cur_buf+2)%3 == ``ring_pf_buf``. Modular arithmetic via select
            # (N==3, so at most one wrap subtraction).
            def _mod3_add(x, c):
                s = b.add(x, b.const_i32(c))
                return b.select(
                    b.cmp_ge(s, b.const_i32(3)), b.sub(s, b.const_i32(3)), s
                )

            ring_pf_buf = _mod3_add(cur_buf, 2)
            ring_next_cur = _mod3_add(cur_buf, 1)
            # nxt_buf is the K[i+2] prefetch slot on the ring path.
            nxt_buf = ring_pf_buf
        else:
            ring_pf_buf = None
            ring_next_cur = None
            if K_SINGLE_BUFFER:
                # Single K slot: cur_buf is always 0 and the next-K prefetch
                # re-uses the SAME slot (deferred to after the PV-wait barrier).
                nxt_buf = b.const_i32(0)
            else:
                nxt_buf = b.sub(b.const_i32(1), cur_buf)
        tile_off = b.mul(kv_tile_iv, b.const_i32(T))
        if GROUPED_KV2:
            tile1_iv_raw = b.add(kv_tile_iv, b.const_i32(1))
            tile1_in_range = b.cmp_lt(tile1_iv_raw, tile_end)
            safe_tile1 = b.select(tile1_in_range, tile1_iv_raw, kv_tile_iv)
            tile_off_g1 = b.add(tile_off, b.const_i32(T))
        else:
            tile1_iv_raw = None
            tile1_in_range = None
            safe_tile1 = None
            tile_off_g1 = None

        if USE_MFMA_32X32 and TRANSPOSED_QK_32X32 and TRANSPOSED_MASK_ONCE:
            st_q_row_iter = b.add(wave_row_base, _mfma_32x32_c_col(b, lane, 0))
            st_qp_iter = b.add(qb_start_pos, b.div(st_q_row_iter, b.const_i32(NQK)))
            st_qh_iter = b.add(
                b.mul(kv_head_idx, b.const_i32(NQK)),
                b.mod(st_q_row_iter, b.const_i32(NQK)),
            )
            _st_row_ok_iter_inner = b.land(
                b.cmp_lt(st_qp_iter, cur_batch_q_len),
                b.cmp_lt(st_qh_iter, num_qh_p),
            )
            st_row_ok_iter = (
                b.land(
                    _st_row_ok_iter_inner,
                    b.cmp_lt(st_q_row_iter, b.const_i32(VALID_ROWS)),
                )
                if VALID_ROWS < BLOCK_M
                else _st_row_ok_iter_inner
            )
            st_causal_lim_iter = b.add(context_len, st_qp_iter)
            if alibi_on:

                def _st_iter_slope():
                    st_qh_iter_ok = b.cmp_lt(st_qh_iter, num_qh_p)
                    return [
                        b.masked_global_load(
                            alibi_slopes_ptr,
                            st_qh_iter,
                            st_qh_iter_ok,
                            b.const_f32(0.0),
                            dtype=F32,
                            align=4,
                        )
                    ]

                st_alibi_slope_iter = _pg.values(
                    b, pg_alibi, lambda: [b.const_f32(0.0)], _st_iter_slope
                )[0]
            else:
                st_alibi_slope_iter = None
        else:
            st_qp_iter = None
            st_row_ok_iter = None
            st_causal_lim_iter = None
            st_alibi_slope_iter = None

        # Prepare the clamped tile index for the next-K prefetch we will issue
        # after QK. The final iteration intentionally prefetches the current
        # tile again into the alternate buffer; this keeps the schedule uniform.
        if GROUPED_KV2:
            next_tile_iv_raw = b.add(kv_tile_iv, b.const_i32(2))
        else:
            next_tile_iv_raw = b.add(kv_tile_iv, b.const_i32(1))
        in_range_next = b.cmp_lt(next_tile_iv_raw, tile_end)
        safe_next_tile = b.select(in_range_next, next_tile_iv_raw, kv_tile_iv)
        if PAGE_PREFETCH:
            tile_pages[id(safe_next_tile)] = next_pages
        if RING3:
            # Ring depth 3 prefetches K[i+2] (two tiles ahead) into ring_pf_buf.
            ring_pf_tile_raw = b.add(kv_tile_iv, b.const_i32(2))
            ring_pf_tile = b.select(
                b.cmp_lt(ring_pf_tile_raw, tile_end), ring_pf_tile_raw, kv_tile_iv
            )
        else:
            ring_pf_tile = None

        # Wait for current K. There should be no in-flight next-K work here;
        # the previous iteration waited all async loads before PV.
        if RING3:
            # Deep ring staggered iter-start wait. Outstanding async loads
            # at iter-start: K[i+1] and K[i+2] prefetches (2 tiles, 2*kv_calls)
            # PLUS V[i] if it was issued (single-buffer V is issued post-QK, so
            # at iter-start only the two K prefetches are pending). Drain down to
            # kv_calls_per_tile pending: that retires the OLDEST in-flight K
            # (== K[i+1]'s predecessor, i.e. K[i] which the previous iter's
            # prefetch wrote) while leaving the newest K prefetch streaming. QK[i]
            # reads cur_buf (K[i]), whose ds-writes are guaranteed retired once
            # the wait drops below 2*kv_calls. lgkmcnt counts the LDS writes of
            # the async DMA; vmcnt counts the global reads.
            b.s_waitcnt(vmcnt=kv_calls_per_tile, lgkmcnt=kv_calls_per_tile)
        elif STAGGER_ITER_WAIT:
            # Lever 1 (CK-Tile-derived): the previous iter prefetched K[i] THEN V[i] into
            # cur_buf (K older, V newer -- see the K-first issue below), and the
            # PV partial-wait left BOTH pending (2*kv_calls). Drain only the
            # oldest kv_calls (== K[i]) so QK can start as soon as K's ds-write
            # retires; V[i] (the newer kv_calls) stays in flight and is consumed
            # at the PV partial-wait. This is CK Tile's staggered partial-barrier
            # schedule -- no full drain, MFMA fires off the next ds_read.
            b.s_waitcnt(vmcnt=kv_calls_per_tile, lgkmcnt=kv_calls_per_tile)
        else:
            b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.sync()
        # STEP 2 lever (modes 0/1): canned iglp interleave for the whole loop
        # body. Placed once at the top of the main loop body (after the iter-start
        # K drain) per the iglp_opt contract; it owns the schedule, so the manual
        # sched_barrier site below is suppressed when this is active. Level 0 =
        # GEMM MFMA-interleave, level 1 = attention-style interleave.
        if USE_SOFTMAX_INTERLEAVE and SOFTMAX_INTERLEAVE_MODE in (0, 1):
            b.iglp_opt(SOFTMAX_INTERLEAVE_MODE)
        if PAGE_PREFETCH:
            # Read the page ids of the tile after next now, right after the
            # iter-start drain, so they arrive long before next iteration's
            # copies need them. That tile is next iteration's safe_next_tile.
            after_next_raw = b.add(kv_tile_iv, b.const_i32(2))
            after_next = b.select(
                b.cmp_lt(after_next_raw, tile_end), after_next_raw, next_tile_iv_raw
            )
            after_next_pages = _tile_page_ids(after_next)
        if EARLY_V_SCHEDULE:
            if V_DOUBLE_BUF:
                # V[i] (cur_buf) was prefetched in the previous iter / prologue
                # and is now drained-ready by the iter-start wait above. Prefetch
                # V[i+1] into the alternate slot so it overlaps this whole iter
                # (QK + softmax + PV) and is ready at the next iter-start drain.
                _issue_v(safe_next_tile, nxt_buf, v_tail)
            else:
                # V_lds is single-buffered. The iter-start full drain guarantees
                # the previous PV's V reads retired, so current V can be issued
                # before QK and overlap with QK + softmax.
                _issue_v(kv_tile_iv, cur_buf, v_tail)
        if GROUPED_KV2:
            # Prototype schedule: while QK0 reads cur_buf, prefetch QK1 into
            # nxt_buf. This keeps the two K tiles resident simultaneously but
            # intentionally preserves the existing single-buffered V path.
            _issue_k(safe_tile1, nxt_buf)

        # ---- FP8 path: dequant placeholder (reverted in round-2) ----
        # Round-2 v1 attempted async DMA fp8 -> LDS dequant -> K_lds here
        # but the extra barriers regressed perf by ~10%. The sync FP8
        # loader (`_issue_fp8_dequant_loads`) is dispatched directly via
        # `_issue_k`/`_issue_v` and handles its own VMEM + dequant + LDS
        # in one chunk-pipelined sequence, so no extra work is needed at
        # this point in the loop for FP8.

        def _emit_next_loads() -> None:
            # Lever 3 (CK-Tile-derived): fence the just-emitted QK MFMA cluster from the post-QK
            # async prefetch VMEM below, so the LLVM post-RA scheduler keeps the QK
            # MFMAs packed instead of interleaving the next-tile buffer_load_lds into
            # the MFMA window (CK Tile places sched_barrier here for the same reason).
            if USE_SCHED_BARRIER:
                b.sched_barrier(mask=SCHED_BARRIER_MASK)

            # Now that QK no longer needs VMEM, start current V first and next K
            # second. This ordering is what lets the partial wait before PV leave
            # only next K pending.
            if RING3:
                # Deep ring: V is single-buffered (slot 0). Issue V[i] for this
                # iter's PV, then prefetch K[i+2] into the freed ring slot
                # (ring_pf_buf == (cur_buf+2)%3) so 3 K tiles stay resident. V[i] is
                # issued BEFORE the K prefetch so it is the older op in the queue and
                # the PV partial-wait can drain it while K[i+2] streams.
                _issue_v(kv_tile_iv, cur_buf)
                _issue_k(ring_pf_tile, ring_pf_buf)
            elif GROUPED_KV2:
                _issue_v(kv_tile_iv, cur_buf)
                # Both K buffers have been consumed by QK0/QK1. Refill cur_buf
                # with the next group's first K tile and carry cur_buf forward.
                _issue_k(safe_next_tile, cur_buf)
            elif EARLY_V_SCHEDULE:
                _issue_k(safe_next_tile, nxt_buf)
            elif V_DOUBLE_BUF and STAGGER_ITER_WAIT:
                # Lever 1 (CK-Tile-derived): K-FIRST prefetch so K[i+1] is the OLDER outstanding
                # op at the next iter-start (lets the staggered partial wait drain
                # only K and leave V streaming). PV reads V[i] from cur_buf.
                _issue_k(safe_next_tile, nxt_buf)
                _issue_v(safe_next_tile, nxt_buf)
            elif V_DOUBLE_BUF:
                # V[i] (cur_buf) already prefetched; prefetch V[i+1] + K[i+1] into
                # the alternate slot to overlap this iter (PV reads V[i] from cur_buf).
                _issue_v(safe_next_tile, nxt_buf)
                _issue_k(safe_next_tile, nxt_buf)
            elif K_SINGLE_BUFFER:
                # single K slot: issue V[i] now (overlaps softmax), but DEFER the
                # next-K prefetch -- writing K[i+1] into the single slot here would
                # WAR-race QK[i]'s ds_reads (the documented gfx942 naive-single-buffer
                # race). K[i+1] is re-issued after the PV-wait s_barrier below, where
                # all QK[i] reads are guaranteed retired. K[i+1] then overlaps PV[i].
                _issue_v(kv_tile_iv, cur_buf)
            else:
                _issue_v(kv_tile_iv, cur_buf)
                _issue_k(safe_next_tile, nxt_buf)

        # ---- S = Q @ K^T (per-warp MFMA) ----
        # Q is in LDS only; we re-read it per iter -- the compiler hoists the
        # LDS reads across iterations when alignment lets it (Q never changes
        # after the prelude). Each warp reads its own ``BLOCK_M_PER_WARP``-row
        # slice of Q[BLOCK_M, HD] at rows
        # ``[wave_row_base, wave_row_base + BLOCK_M_PER_WARP)``.
        # For ``BLOCK_M_PER_WARP=32`` we read Q for both atoms (rows
        # ``wave_row_base + lane_col`` for atom 0 and ``wave_row_base + 16 +
        # lane_col`` for atom 1), then run the inner MFMA loop twice -- once
        # per atom -- sharing the same K read across both atoms.
        # Q comes from pre-loop VGPR gather (``Q_reg[atom][k]``); no per-iter
        # Q_lds reads, no per-iter Q LDS bank conflict.
        A_kits = Q_reg
        # S_n[atom][n] = vec_f32(4) -- per-atom, per-N-tile accumulator.
        # ``sched_group_barrier`` hints were tried here (mirroring the CK
        # Tile ``compv4`` GEMM pattern) but **regressed prefill_q64 by
        # ~50%** -- the hints constrain the scheduler in a way that doesn't
        # fit attention's mask + softmax + PV pattern, where the post-RA
        # scheduler's default heuristics already produce good interleave.
        # Consistent with the conv-kernel optimization study finding that
        # "compiler scheduling hints don't work on gfx950" (per an
        # internal conv kernel optimization study). Leaving them out.
        if USE_MFMA_32X32:
            if TRANSPOSED_QK_32X32:
                # Transposed-score orientation: compute S^T = K @ Q^T.
                #
                # A operand = K tile rows (KV tokens), B operand = Q rows
                # (queries). The resulting C tile has:
                #   row = KV position inside the tile
                #   col = query row inside the warp's 32-row Q tile
                #
                # This orientation matches the Triton/CK Tile efficient
                # reduction shape: softmax over K for one query column can
                # be reduced mostly in-lane across the 16 C registers.
                # B operand of the transposed MFMA wants Q[q_row=L%32,
                # k_dim=(L/32)*8 + i + k*16]. This is the SAME per-lane
                # layout that ``Q32_reg[k]`` already holds (loaded in the
                # pre-loop Q gather above) -- the K-axis distribution is
                # identical between the non-transposed and transposed
                # operands of M32N32K16 MFMA. We MUST consume Q32_reg
                # rather than re-reading ``Q_lds`` here: when
                # ``Q_ALIAS_K`` is true (the bf16 path always sets it),
                # the K[0] async prefetch issued before the kvloop has
                # already overwritten Q_lds with K data. Reading Q_lds
                # would silently feed K values into the B operand and
                # silently corrupt every transposed S^T.
                ST32_n = [None] * QK_N_TILES
                for n in range(QK_N_TILES):
                    acc32 = b.zero_vec_f32(16)
                    # K row becomes the M dimension of the transposed score
                    # tile. K_lds layout is [T, HD], so A is K_lds[row, k].
                    k_row_t = b.add(b.const_i32(n * 32), lane_col32)
                    for k in range(QK_K_ITERS):
                        k_off_t = b.add(
                            b.const_i32(k * 16), b.mul(lane_half32, b.const_i32(8))
                        )
                        A_k_t = _read_k8_mfma_operand(cur_buf, k_row_t, k_off_t)
                        B_q_t = _read_q32(k) if Q_REREAD else Q32_reg[k]
                        acc32 = _mfma_32x32x16(b, dtype, A_k_t, B_q_t, acc32)
                    ST32_n[n] = acc32
                if EARLY_NEXT_LOADS:
                    _emit_next_loads()
                # STEP 2 lever (mode 2): sched_group_barrier grouping to pull
                # MFMA work INTO the softmax/mask VALU window that follows. We
                # emit ``softmax_interleave_groups`` alternating (MFMA, VALU)
                # group barriers at the QK->softmax boundary. The scheduler is
                # told to place ``mfma_per_group`` MFMAs then a slab of VALU per
                # group, repeated -- so instead of one dense QK MFMA cluster then
                # a long MFMA-idle softmax stretch, the MFMAs get spread across
                # the VALU. The MFMAs available to schedule here are the QK
                # cluster above plus (within this loop region) the PV cluster
                # below. 0x008 = MFMA, 0x002 = VALU.
                if USE_SOFTMAX_INTERLEAVE and SOFTMAX_INTERLEAVE_MODE == 2:
                    _G = max(1, SOFTMAX_INTERLEAVE_GROUPS)
                    _total_mfma = QK_N_TILES * QK_K_ITERS
                    _mfma_per_group = max(1, _total_mfma // _G)
                    for _gi in range(_G):
                        b.sched_group_barrier(0x008, _mfma_per_group, 0)
                        b.sched_group_barrier(0x002, 100, 0)
                if GROUPED_KV2:
                    # Second score tile for the opt-in grouped online-softmax
                    # experiment. For an odd tile count, safe_tile1 duplicates
                    # tile0 but tile_off_g1 is still beyond max_seq_prefix_len,
                    # so the mask below turns every tile1 probability into zero.
                    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    b.sync()
                    ST32_n_g1 = [None] * QK_N_TILES
                    for n in range(QK_N_TILES):
                        acc32 = b.zero_vec_f32(16)
                        k_row_t = b.add(b.const_i32(n * 32), lane_col32)
                        for k in range(QK_K_ITERS):
                            k_off_t = b.add(
                                b.const_i32(k * 16), b.mul(lane_half32, b.const_i32(8))
                            )
                            A_k_t = _read_k8_mfma_operand(nxt_buf, k_row_t, k_off_t)
                            B_q_t = _read_q32(k) if Q_REREAD else Q32_reg[k]
                            acc32 = _mfma_32x32x16(b, dtype, A_k_t, B_q_t, acc32)
                        ST32_n_g1[n] = acc32

                # Transposed softmax scaffold. ST32_n[n][reg] holds
                # S^T[k, q] for one query column (lane_col32) and 16 K
                # positions per lane. The counterpart lane (lane ^ 32)
                # owns the complementary 16 K positions for the same
                # query column. Therefore row-wise softmax over K needs:
                #
                #   1. local max/sum over all regs and all N-tiles
                #   2. one cross-half exchange with lane^32
                #
                # This is the Triton-like reduction shape; it replaces the
                # previous 5-stage per-row 32-lane butterfly.
                st_local_max = neg_inf
                st_scores = {}
                st_groups = [(ST32_n, tile_off)]
                if GROUPED_KV2:
                    st_groups.append((ST32_n_g1, tile_off_g1))
                if TRANSPOSED_MASK_LIMIT and not skip_mask:
                    row_ok = st_row_ok if TRANSPOSED_INVARIANT_HOIST else st_row_ok_iter
                    causal_lim = (
                        st_causal_lim
                        if TRANSPOSED_INVARIANT_HOIST
                        else st_causal_lim_iter
                    )
                    prefix_tail = b.sub(max_seq_prefix_len, b.const_i32(1))
                    if RIGHT < 0:
                        valid_tail = prefix_tail
                    else:
                        upper_lim = _upper_lim(causal_lim)
                        valid_tail = b.select(
                            b.cmp_lt(upper_lim, prefix_tail), upper_lim, prefix_tail
                        )
                    st_row_half_base = b.mul(lane_half32, b.const_i32(4))
                    # VALU reduction for the per-element mask (algebraically
                    # identical to ``land(row_ok, col_abs <= valid_tail)``):
                    #   * Fold the per-lane ``row_ok`` into the threshold once
                    #     (row invalid -> threshold = -BIG -> always masked),
                    #     dropping a per-element ``v_and``.
                    #   * Pre-subtract the compile-time ``row_off`` from the
                    #     threshold per reg so the per-element ``col_abs`` add
                    #     folds away: ``col_abs_base + row_off <= valid_tail``
                    #     becomes ``col_abs_base <= valid_tail - row_off``.
                    # Net: per element drops from {v_add, v_cmp, v_and} to a
                    # single {v_cmp}; the row_off rows are 16 constants so the
                    # pre-subtract is 16 v_sub / tile (hoisted out of the n loop).
                    _NEG_BIG = b.const_i32(-(1 << 30))
                    valid_tail_eff = b.select(row_ok, valid_tail, _NEG_BIG)
                    st_mask_thresh = [
                        b.sub(valid_tail_eff, b.const_i32((reg // 4) * 8 + (reg % 4)))
                        for reg in range(16)
                    ]
                else:
                    valid_tail = None
                    st_mask_thresh = None
                    st_row_half_base = None

                # merged/placed forms: every softcap site of this tile behind ONE uniform gate, emitted after
                # the next-tile K/V issue (EARLY_NEXT_LOADS) so VMEM is in flight.
                _sc_iter = None
                _bias_defer = []
                # merged forms: alibi, qq-bias and additive-bias sites of this tile are deferred, then each
                # feature is gated once after the score loop instead of per site.
                _defer_on = MERGED_GATES and (alibi_on or qq_on or bias_on)

                def _alibi_site(s, col_abs):
                    pos_f = b.sitofp_f32(b.sub(col_abs, context_len))
                    return b.fadd(s, b.fmul(b.fmul(slope_for_lane, pos_f), rcp_ln2))

                def _qq_site(s, d):
                    _, _, _, _, _, qp_r, _, col_abs, row_ok = d
                    krp = b.sub(col_abs, context_len)
                    krp_ok = b.land(
                        b.cmp_ge(krp, b.const_i32(0)), b.cmp_lt(krp, qq_bias_stride0_p)
                    )
                    qq_ok = b.land(row_ok, krp_ok)
                    qp_safe = b.select(row_ok, qp_r, b.const_i32(0))
                    qq_idx = b.add(b.mul(qp_safe, qq_bias_stride0_p), krp)
                    qq_v = b.masked_global_load(
                        qq_bias_ptr, qq_idx, qq_ok, b.const_f32(0.0), dtype=F32, align=4
                    )
                    return b.fadd(s, b.fmul(qq_v, rcp_ln2))

                if MERGED_GATES and softcap_on:
                    _sc_raw = [
                        b.fmul(b.vec_extract(st_regs[n], reg), qk_scale)
                        for st_regs, _gt in st_groups
                        for n in range(QK_N_TILES)
                        for reg in range(16)
                    ]
                    _sc_iter = iter(
                        _pg.values(
                            b,
                            pg_softcap,
                            _sc_raw,
                            lambda: [
                                b.fmul(_apply_softcap(b, s, softcap_p), rcp_ln2)
                                for s in _sc_raw
                            ],
                        )
                    )
                # Transposed-32x32 ALiBi/QQ-bias plumbing. ``slope`` is
                # per-lane (depends on ``st_qh`` / ``st_qh_iter`` which is
                # already invariant across (n, reg) in this lane); we reuse
                # the hoisted ``st_alibi_slope`` (or the per-iter
                # ``st_alibi_slope_iter``) so the computation is a single
                # ``v_pk_mul_f32`` chain per (n, reg).
                if alibi_on:
                    if TRANSPOSED_INVARIANT_HOIST:
                        slope_for_lane = st_alibi_slope
                    elif TRANSPOSED_MASK_ONCE:
                        slope_for_lane = st_alibi_slope_iter
                    else:
                        # Fallback: load per-lane slope inline. Same shape
                        # as the hoisted versions above; matches AITER
                        # ``unified_attention.py:317``.
                        q_row_t_alibi = b.add(
                            wave_row_base, _mfma_32x32_c_col(b, lane, 0)
                        )
                        qh_t_alibi = b.add(
                            b.mul(kv_head_idx, b.const_i32(NQK)),
                            b.mod(q_row_t_alibi, b.const_i32(NQK)),
                        )
                        slope_for_lane = _pg.values(
                            b,
                            pg_alibi,
                            lambda: [b.const_f32(0.0)],
                            lambda: [
                                b.masked_global_load(
                                    alibi_slopes_ptr,
                                    qh_t_alibi,
                                    b.cmp_lt(qh_t_alibi, num_qh_p),
                                    b.const_f32(0.0),
                                    dtype=F32,
                                    align=4,
                                )
                            ],
                        )[0]
                else:
                    slope_for_lane = None

                for group_idx, (st_regs, group_tile_off) in enumerate(st_groups):
                    for n in range(QK_N_TILES):
                        if TRANSPOSED_MASK_LIMIT and not skip_mask:
                            col_abs_base = b.add(
                                b.add(group_tile_off, b.const_i32(n * 32)),
                                st_row_half_base,
                            )
                        else:
                            col_abs_base = None
                        for reg in range(16):
                            if TRANSPOSED_MASK_LIMIT and skip_mask:
                                # Causal full-tile peel: this tile is entirely
                                # within the causal+prefix bound for every row,
                                # so no per-element masking is needed (the select
                                # would be select(true, s, -inf) == s).
                                m_ok = None
                            elif TRANSPOSED_MASK_LIMIT:
                                # col_abs_base + row_off <= valid_tail  <=>
                                # col_abs_base <= (valid_tail_eff - row_off),
                                # with row_ok already folded into the threshold.
                                m_ok = b.cmp_le(col_abs_base, st_mask_thresh[reg])
                            else:
                                k_local = b.add(
                                    b.const_i32(n * 32),
                                    _mfma_32x32_c_row(b, lane, reg),
                                )
                                if TRANSPOSED_INVARIANT_HOIST:
                                    qp_r = st_qp
                                    row_ok = st_row_ok
                                    causal_lim = st_causal_lim
                                elif TRANSPOSED_MASK_ONCE:
                                    qp_r = st_qp_iter
                                    row_ok = st_row_ok_iter
                                    causal_lim = st_causal_lim_iter
                                else:
                                    q_row_t = b.add(
                                        wave_row_base, _mfma_32x32_c_col(b, lane, 0)
                                    )
                                    qp_r = b.add(
                                        qb_start_pos, b.div(q_row_t, b.const_i32(NQK))
                                    )
                                    qh_r = b.add(
                                        b.mul(kv_head_idx, b.const_i32(NQK)),
                                        b.mod(q_row_t, b.const_i32(NQK)),
                                    )
                                    _row_ok_inner_t = b.land(
                                        b.cmp_lt(qp_r, cur_batch_q_len),
                                        b.cmp_lt(qh_r, num_qh_p),
                                    )
                                    row_ok = (
                                        b.land(
                                            _row_ok_inner_t,
                                            b.cmp_lt(q_row_t, b.const_i32(VALID_ROWS)),
                                        )
                                        if VALID_ROWS < BLOCK_M
                                        else _row_ok_inner_t
                                    )
                                col_abs = b.add(group_tile_off, k_local)
                                if not (
                                    TRANSPOSED_INVARIANT_HOIST or TRANSPOSED_MASK_ONCE
                                ):
                                    causal_lim = b.add(context_len, qp_r)
                                causal_ok = _upper_ok(col_abs, causal_lim)
                                in_prefix = b.cmp_lt(col_abs, max_seq_prefix_len)
                                m_ok = _band_row_mask(row_ok, causal_ok, in_prefix)
                                if SLIDING_WINDOW > 0:
                                    dist = b.sub(causal_lim, col_abs)
                                    m_ok = b.land(m_ok, b.cmp_lt(dist, sw_const))
                            s_raw = b.vec_extract(st_regs[n], reg)
                            s_scaled = b.fmul(s_raw, qk_scale)
                            if _sc_iter is not None:
                                s_scaled = next(_sc_iter)
                            elif softcap_on:
                                s_scaled = _pg.apply(
                                    b,
                                    pg_softcap,
                                    s_scaled,
                                    lambda s: b.fmul(
                                        _apply_softcap(b, s, softcap_p), rcp_ln2
                                    ),
                                )
                            # ``m_ok is None`` => causal full-tile peel: no mask.
                            score = (
                                s_scaled
                                if m_ok is None
                                else b.select(m_ok, s_scaled, neg_inf)
                            )
                            if alibi_on and not MERGED_GATES:
                                # ``slope * (key_pos - context_len) * RCP_LN2``;
                                # mirrors AITER ``unified_attention.py:317``.
                                def _alibi_add(s):
                                    pos_off = b.sub(col_abs, context_len)
                                    pos_f = b.sitofp_f32(pos_off)
                                    add_term = b.fmul(
                                        b.fmul(slope_for_lane, pos_f), rcp_ln2
                                    )
                                    return b.fadd(s, add_term)

                                score = _pg.apply(b, pg_alibi, score, _alibi_add)
                            if qq_on and not MERGED_GATES:
                                # ``qq_bias[qp_r, key_pos - context_len]``;
                                # mirrors AITER ``unified_attention.py:319-330``.
                                def _qq_add(s):
                                    krp = b.sub(col_abs, context_len)
                                    krp_ok = b.land(
                                        b.cmp_ge(krp, b.const_i32(0)),
                                        b.cmp_lt(krp, qq_bias_stride0_p),
                                    )
                                    qq_ok = _and_w(b.land(row_ok, krp_ok), w_qq)
                                    qp_safe = b.select(row_ok, qp_r, b.const_i32(0))
                                    qq_idx = b.add(
                                        b.mul(qp_safe, qq_bias_stride0_p), krp
                                    )
                                    qq_v = b.masked_global_load(
                                        qq_bias_ptr,
                                        qq_idx,
                                        qq_ok,
                                        b.const_f32(0.0),
                                        dtype=F32,
                                        align=4,
                                    )
                                    return b.fadd(s, b.fmul(qq_v, rcp_ln2))

                                score = _pg.apply(b, pg_qq, score, _qq_add)
                            if _defer_on:
                                _bias_defer.append(
                                    (
                                        group_idx,
                                        n,
                                        reg,
                                        score,
                                        m_ok,
                                        qp_r,
                                        qh_r,
                                        col_abs,
                                        row_ok if qq_on else None,
                                    )
                                )
                            elif bias_on:
                                # additive_bias[seq_idx*batch_stride + q_head*head_stride
                                #               + qp_r*sq_stride + col_abs]
                                # stride=0 broadcasts that dimension. The head is
                                # the per-row *query* head (GQA-correct; the spec
                                # rejects bias with the hoist / mask-once variants,
                                # so ``qh_r`` is always set here). Under ``m_ok``,
                                # padding rows and tail columns (col_abs >= seq_len)
                                # load element 0 instead of an out-of-range index.
                                score = _pg.apply(
                                    b,
                                    pg_bias,
                                    score,
                                    lambda s: add_additive_bias(
                                        b,
                                        s,
                                        additive_bias,
                                        seq_idx=seq_idx,
                                        q_head=qh_r,
                                        q_row=qp_r,
                                        col=col_abs,
                                        mask=_and_w(m_ok, w_bias),
                                        rcp_ln2=rcp_ln2,
                                    ),
                                )
                            st_scores[(group_idx, n, reg)] = score
                            if not _defer_on:
                                st_local_max = b.fmax(st_local_max, score)
                if _bias_defer:
                    # merged form: one uniform gate per deferred feature, in site order (alibi, qq-bias, additive bias)
                    _vals = [d[3] for d in _bias_defer]
                    if alibi_on:
                        _vals = _pg.values(
                            b,
                            pg_alibi,
                            _vals,
                            lambda: [
                                _alibi_site(s, d[7]) for d, s in zip(_bias_defer, _vals)
                            ],
                        )
                    if qq_on:
                        _vals = _pg.values(
                            b,
                            pg_qq,
                            _vals,
                            lambda: [
                                _qq_site(s, d) for d, s in zip(_bias_defer, _vals)
                            ],
                        )
                    if bias_on:
                        _vals = _pg.values(
                            b,
                            pg_bias,
                            _vals,
                            lambda: [
                                add_additive_bias(
                                    b,
                                    s,
                                    additive_bias,
                                    seq_idx=seq_idx,
                                    q_head=d[6],
                                    q_row=d[5],
                                    col=d[7],
                                    mask=d[4],
                                    rcp_ln2=rcp_ln2,
                                )
                                for d, s in zip(_bias_defer, _vals)
                            ],
                        )
                    st_local_max = neg_inf
                    for d, v in zip(_bias_defer, _vals):
                        st_scores[(d[0], d[1], d[2])] = v
                        st_local_max = b.fmax(st_local_max, v)
                st_remote_max = b.warp_shuffle_xor(st_local_max, 32)
                st_tile_max = b.fmax(st_local_max, st_remote_max)
                st_m_raw = b.fmax(m_vals[0], st_tile_max)
                st_ok = b.fcmp("ogt", st_m_raw, neg_inf)
                st_m_new = b.select(st_ok, st_m_raw, zero_f)
                PT32_groups = [
                    [[None] * 16 for _ in range(QK_N_TILES)]
                    for _ in range(len(st_groups))
                ]
                st_l_local = zero_f
                for group_idx in range(len(st_groups)):
                    for n in range(QK_N_TILES):
                        for reg in range(16):
                            p_t = b.exp2(
                                b.fsub(st_scores[(group_idx, n, reg)], st_m_new)
                            )
                            PT32_groups[group_idx][n][reg] = p_t
                            st_l_local = b.fadd(st_l_local, p_t)
                PT32_n = PT32_groups[0]
                if GROUPED_KV2:
                    PT32_n_g1 = PT32_groups[1]
                st_l_remote = b.warp_shuffle_xor(st_l_local, 32)
                st_l_sum = b.fadd(st_l_local, st_l_remote)
                # The transposed orientation has one softmax state per query
                # column/lane, shared across all 16 output-dimension regs.
                # ``m_new`` / ``l_local`` are intentionally broadcast across
                # ``REGS_PER_LANE`` so the downstream alpha/L-update code
                # (shared with the non-transposed path) keeps producing one
                # state per query column. The alpha = exp2(m_old - m_new) and
                # full ``l_new = alpha * l_old + l_sum`` updates are applied
                # by that shared downstream block, not here.
                m_new = [st_m_new for _ in range(SOFTMAX_STATE_SLOTS)]
                m_carry = [st_m_raw for _ in range(SOFTMAX_STATE_SLOTS)]
                l_local = [st_l_sum for _ in range(SOFTMAX_STATE_SLOTS)]
                # In the transposed orientation we already have masked /
                # scaled / softcapped scores in ``st_scores`` and softmax
                # probabilities in ``PT32_n``. We must NOT recompute
                # ``S32_n`` and run the non-transposed mask + softmax
                # block below: it would (1) duplicate compute, and (2)
                # overwrite the transposed ``m_new`` / ``l_local`` /
                # ``masked`` with values keyed on the non-transposed
                # (row=q, col=k) layout. The downstream alpha + l + PV
                # code then expects the transposed layout, so leaving the
                # non-transposed softmax in would silently scramble alpha
                # and the running L per query column.
                S32_n = None
            else:
                # Non-transposed 32x32 QK: ``S32_n[n] = vec_f32(16)``,
                # one 32x32x16 C tile per warp. Downstream softmax/PV
                # consume this via the non-transposed mask block below.
                # K goes through the shared K reader, like the transposed
                # path: when K_lds holds raw fp8 bytes it reads them as fp8
                # and dequantizes with k_scale before the bf16 MFMA.
                S32_n = [None] * QK_N_TILES
                for n in range(QK_N_TILES):
                    acc32 = b.zero_vec_f32(16)
                    k_row32 = b.add(b.const_i32(n * 32), lane_col32)
                    for k in range(QK_K_ITERS):
                        kc_off32 = b.add(
                            b.const_i32(k * 16), b.mul(lane_half, b.const_i32(8))
                        )
                        B32_v = _read_k8_mfma_operand(cur_buf, k_row32, kc_off32)
                        q32_op = _read_q32(k) if Q_REREAD else Q32_reg[k]
                        acc32 = _mfma_32x32x16(b, dtype, q32_op, B32_v, acc32)
                    S32_n[n] = acc32
        else:
            S_n = [[None] * QK_N_TILES for _ in range(M_ATOMS_PER_WARP)]
            for n in range(QK_N_TILES):
                acc_per_atom = [b.zero_vec_f32(4) for _ in range(M_ATOMS_PER_WARP)]
                for k in range(QK_K_ITERS):
                    kc_off = b.add(b.const_i32(k * 32), b.mul(lane_rg, b.const_i32(8)))
                    k_row = b.add(b.const_i32(n * 16), lane_col)
                    # The shared K reader, as on the 32x32 paths: fp8 K in
                    # K_lds is read as fp8 and dequantized with k_scale.
                    B_v = _read_k8_mfma_operand(cur_buf, k_row, kc_off)
                    for atom in range(M_ATOMS_PER_WARP):
                        acc_per_atom[atom] = _mfma_16x16x32(
                            b, dtype, A_kits[atom][k], B_v, acc_per_atom[atom]
                        )
                for atom in range(M_ATOMS_PER_WARP):
                    S_n[atom][n] = acc_per_atom[atom]

        # Lever 3 (CK-Tile-derived): fence the just-emitted QK MFMA cluster from the post-QK
        # async prefetch VMEM below, so the LLVM post-RA scheduler keeps the QK
        # MFMAs packed instead of interleaving the next-tile buffer_load_lds into
        # the MFMA window (CK Tile places sched_barrier here for the same reason).
        if USE_SCHED_BARRIER:
            b.sched_barrier(mask=SCHED_BARRIER_MASK)

        # Now that QK no longer needs VMEM, start current V first and next K
        # second. This ordering is what lets the partial wait before PV leave
        # only next K pending.
        if RING3:
            # Deep ring: V is single-buffered (slot 0). Issue V[i] for this
            # iter's PV, then prefetch K[i+2] into the freed ring slot
            # (ring_pf_buf == (cur_buf+2)%3) so 3 K tiles stay resident. V[i] is
            # issued BEFORE the K prefetch so it is the older op in the queue and
            # the PV partial-wait can drain it while K[i+2] streams.
            _issue_v(kv_tile_iv, cur_buf, v_tail)
            _issue_k(ring_pf_tile, ring_pf_buf)
        elif GROUPED_KV2:
            _issue_v(kv_tile_iv, cur_buf, v_tail)
            # Both K buffers have been consumed by QK0/QK1. Refill cur_buf
            # with the next group's first K tile and carry cur_buf forward.
            _issue_k(safe_next_tile, cur_buf)
        elif EARLY_V_SCHEDULE:
            _issue_k(safe_next_tile, nxt_buf)
        elif V_DOUBLE_BUF and STAGGER_ITER_WAIT:
            # Lever 1 (CK-Tile-derived): K-FIRST prefetch so K[i+1] is the OLDER outstanding
            # op at the next iter-start (lets the staggered partial wait drain
            # only K and leave V streaming). PV reads V[i] from cur_buf.
            _issue_k(safe_next_tile, nxt_buf)
            _issue_v(safe_next_tile, nxt_buf, v_tail)
        elif V_DOUBLE_BUF:
            # V[i] (cur_buf) already prefetched; prefetch V[i+1] + K[i+1] into
            # the alternate slot to overlap this iter (PV reads V[i] from cur_buf).
            _issue_v(safe_next_tile, nxt_buf, v_tail)
            _issue_k(safe_next_tile, nxt_buf)
        elif K_SINGLE_BUFFER:
            # single K slot: issue V[i] now (overlaps softmax), but DEFER the
            # next-K prefetch -- writing K[i+1] into the single slot here would
            # WAR-race QK[i]'s ds_reads (the documented gfx942 naive-single-buffer
            # race). K[i+1] is re-issued after the PV-wait s_barrier below, where
            # all QK[i] reads are guaranteed retired. K[i+1] then overlaps PV[i].
            _issue_v(kv_tile_iv, cur_buf, v_tail)
        else:
            _issue_v(kv_tile_iv, cur_buf, v_tail)
            _issue_k(safe_next_tile, nxt_buf)

        # ---- mask / scale / softcap / alibi / qq-bias ----
        # ALiBi and QQ-bias mirror Triton's apply-before-mask-result semantics:
        # we fold them into the unmasked S, then the select-with-(-inf) below
        # zeroes them out for invalid cells (finite + (-inf) = (-inf) in IEEE
        # for the mask path so result is identical to Triton's
        # "S = where(mask, S, -inf); S += bias" formulation).
        # All per-reg loops iterate over REGS_PER_LANE = 4 (block_m_per_warp=16)
        # or 8 (block_m_per_warp=32); reg `r` maps to in-warp-row
        # `(r // 4) * 16 + lane_rg * 4 + (r % 4)` and to the QK acc atom
        # ``S_n[r // 4][n]``.
        # ``alibi_per_row``, ``qp_r``, ``qh_r``, ``row_ok``, ``causal_lim``
        # are all CTA-constants -- pulled in from the pre-loop hoist above.
        alibi_per_row = hoist_alibi if alibi_on else None
        if USE_MFMA_32X32 and TRANSPOSED_QK_32X32:
            # Transposed orientation: ``masked`` / ``m_new`` / ``l_local``
            # were already produced by the in-place transposed softmax
            # above. The downstream alpha + l + PV update uses them
            # directly. ``P_lds`` is intentionally not written because the
            # transposed PV consumes ``PT32_n`` from registers.
            pass
        elif USE_MFMA_32X32:
            masked = {}
            for reg in range(REGS_PER_LANE):
                qp_r = hoist_qp_r[reg]
                row_ok = hoist_row_ok[reg]
                causal_lim = hoist_causal_lim[reg]
                for n in range(QK_N_TILES):
                    col_abs = b.add(tile_off, _mfma_32x32_c_col(b, lane, n))
                    causal_ok = _upper_ok(col_abs, causal_lim)
                    in_prefix = b.cmp_lt(col_abs, max_seq_prefix_len)
                    m_ok = _band_row_mask(row_ok, causal_ok, in_prefix)
                    if SLIDING_WINDOW > 0:
                        dist = b.sub(causal_lim, col_abs)
                        m_ok = b.land(m_ok, b.cmp_lt(dist, sw_const))
                    s_raw = b.vec_extract(S32_n[n], reg)
                    s_scaled = b.fmul(s_raw, qk_scale)
                    if softcap_on:
                        s_scaled = _pg.apply(
                            b,
                            pg_softcap,
                            s_scaled,
                            lambda s: b.fmul(_apply_softcap(b, s, softcap_p), rcp_ln2),
                        )
                    score = b.select(m_ok, s_scaled, neg_inf)
                    if alibi_on:

                        def _alibi_add(s):
                            pos_off = b.sub(col_abs, context_len)
                            pos_f = b.sitofp_f32(pos_off)
                            add_term = b.fmul(
                                b.fmul(alibi_per_row[reg], pos_f), rcp_ln2
                            )
                            return b.fadd(s, add_term)

                        score = _pg.apply(b, pg_alibi, score, _alibi_add)
                    if qq_on:

                        def _qq_add(s):
                            krp = b.sub(col_abs, context_len)
                            krp_ok = b.land(
                                b.cmp_ge(krp, b.const_i32(0)),
                                b.cmp_lt(krp, qq_bias_stride0_p),
                            )
                            qq_ok = _and_w(b.land(row_ok, krp_ok), w_qq)
                            qp_safe = b.select(row_ok, qp_r, b.const_i32(0))
                            qq_idx = b.add(b.mul(qp_safe, qq_bias_stride0_p), krp)
                            qq_v = b.masked_global_load(
                                qq_bias_ptr,
                                qq_idx,
                                qq_ok,
                                b.const_f32(0.0),
                                dtype=F32,
                                align=4,
                            )
                            return b.fadd(s, b.fmul(qq_v, rcp_ln2))

                        score = _pg.apply(b, pg_qq, score, _qq_add)
                    masked[(n, reg)] = score

            m_new = []
            m_carry = []
            s_local = {}
            for reg in range(REGS_PER_LANE):
                local_max = neg_inf
                for n in range(QK_N_TILES):
                    v = masked[(n, reg)]
                    s_local[(reg, n)] = v
                    local_max = b.fmax(local_max, v)
                tile_max = _warp_xor_reduce_max_32lane(b, local_max)
                full_max_raw = b.fmax(m_vals[reg], tile_max)
                ok = b.fcmp("ogt", full_max_raw, neg_inf)
                m_new.append(b.select(ok, full_max_raw, zero_f))
                m_carry.append(full_max_raw)

            l_local = []
            for reg in range(REGS_PER_LANE):
                row = hoist_row[reg]
                sum_p = zero_f
                for n in range(QK_N_TILES):
                    p = b.exp2(b.fsub(s_local[(reg, n)], m_new[reg]))
                    col = _mfma_32x32_c_col(b, lane, n)
                    b.smem_store_vN(P_lds, [row, col], b.cast_f32_to(p, dtype), 1)
                    sum_p = b.fadd(sum_p, p)
                l_local.append(_warp_xor_reduce_sum_32lane(b, sum_p))

        else:
            masked = {}
            for reg in range(REGS_PER_LANE):
                atom = reg // 4
                in_atom = reg % 4
                qp_r = hoist_qp_r[reg]
                row_ok = hoist_row_ok[reg]
                causal_lim = hoist_causal_lim[reg]
                for n in range(QK_N_TILES):
                    col_abs = b.add(
                        b.add(tile_off, b.mul(b.const_i32(n), b.const_i32(16))),
                        lane_col,
                    )
                    causal_ok = _upper_ok(col_abs, causal_lim)
                    in_prefix = b.cmp_lt(col_abs, max_seq_prefix_len)
                    m_ok = _band_row_mask(row_ok, causal_ok, in_prefix)
                    if SLIDING_WINDOW > 0:
                        dist = b.sub(causal_lim, col_abs)
                        m_ok = b.land(m_ok, b.cmp_lt(dist, sw_const))
                    s_raw = b.vec_extract(S_n[atom][n], in_atom)
                    s_scaled = b.fmul(s_raw, qk_scale)
                    if softcap_on:
                        s_scaled = _pg.apply(
                            b,
                            pg_softcap,
                            s_scaled,
                            lambda s: b.fmul(_apply_softcap(b, s, softcap_p), rcp_ln2),
                        )
                    score = b.select(m_ok, s_scaled, neg_inf)
                    if alibi_on:
                        # Triton order: mask first, then add ALiBi. For invalid
                        # cells this is `-inf + finite == -inf`, avoiding any
                        # pre-mask finite arithmetic from leaking into reductions.
                        def _alibi_add(s):
                            pos_off = b.sub(col_abs, context_len)
                            pos_f = b.sitofp_f32(pos_off)
                            add_term = b.fmul(
                                b.fmul(alibi_per_row[reg], pos_f), rcp_ln2
                            )
                            return b.fadd(s, add_term)

                        score = _pg.apply(b, pg_alibi, score, _alibi_add)
                    if qq_on:
                        # qq_bias[qp_r, key_rel_pos] with key_rel_pos = col - ctx.
                        # Valid range 0 <= key_rel_pos < qq_bias_stride0 AND
                        # qp_r is a non-padding query position. The padding-row
                        # guard is required because qb_start_pos can exceed
                        # cur_batch_query_len for the last Q-block of a sequence;
                        # without it `qq_bias_ptr + qp_r*stride0 + krp` can run
                        # off the end of the tensor for tail blocks.
                        def _qq_add(s):
                            krp = b.sub(col_abs, context_len)
                            krp_ok = b.land(
                                b.cmp_ge(krp, b.const_i32(0)),
                                b.cmp_lt(krp, qq_bias_stride0_p),
                            )
                            qq_ok = _and_w(b.land(row_ok, krp_ok), w_qq)
                            qp_safe = b.select(row_ok, qp_r, b.const_i32(0))
                            qq_idx = b.add(b.mul(qp_safe, qq_bias_stride0_p), krp)
                            qq_v = b.masked_global_load(
                                qq_bias_ptr,
                                qq_idx,
                                qq_ok,
                                b.const_f32(0.0),
                                dtype=F32,
                                align=4,
                            )
                            return b.fadd(s, b.fmul(qq_v, rcp_ln2))

                        score = _pg.apply(b, pg_qq, score, _qq_add)
                    if bias_on:
                        # Per-row query head; ``m_ok`` guards the load (see
                        # the transposed path above).
                        score = _pg.apply(
                            b,
                            pg_bias,
                            score,
                            lambda s: add_additive_bias(
                                b,
                                s,
                                additive_bias,
                                seq_idx=seq_idx,
                                q_head=hoist_qh_r[reg],
                                q_row=qp_r,
                                col=col_abs,
                                mask=_and_w(m_ok, w_bias),
                                rcp_ln2=rcp_ln2,
                            ),
                        )
                    masked[(n, reg)] = score

            # ---- per-row max via cross-lane butterfly ----
            # Each lane has REGS_PER_LANE floats (one per row in its row-group(s)),
            # repeated for every N-tile. Local lane-max across N-tiles, then 4-stage
            # XOR butterfly across the 16 lanes in the row-group.
            m_new = []
            m_carry = []
            s_local = {}  # (reg, n) -> the lane's masked score (still owned per-lane)
            for reg in range(REGS_PER_LANE):
                local_max = neg_inf
                for n in range(QK_N_TILES):
                    v = masked[(n, reg)]
                    s_local[(reg, n)] = v
                    local_max = b.fmax(local_max, v)
                tile_max = _warp_xor_reduce_max(b, local_max)
                # Online softmax update (FlashAttention/Triton): see docstring.
                full_max_raw = b.fmax(m_vals[reg], tile_max)
                ok = b.fcmp("ogt", full_max_raw, neg_inf)
                m_new.append(b.select(ok, full_max_raw, zero_f))
                m_carry.append(full_max_raw)

            # ---- compute P = exp2(S - m_new) and l_local = sum(P) per row ----
            # P_lds[row, col] = exp2(S[row, col] - m_new[row]). Each warp publishes
            # its own BLOCK_M_PER_WARP-row slice (16 or 32 rows). Row coords come
            # from the pre-loop hoist.
            p_regs_f32 = [[None] * QK_N_TILES for _ in range(REGS_PER_LANE)]
            l_local = []
            for reg in range(REGS_PER_LANE):
                sum_p = zero_f
                for n in range(QK_N_TILES):
                    p = b.exp2(b.fsub(s_local[(reg, n)], m_new[reg]))
                    p_regs_f32[reg][n] = p
                    if not REGISTER_PV:
                        row = hoist_row[reg]
                        col = b.add(b.mul(b.const_i32(n), b.const_i32(16)), lane_col)
                        if PV_FP8_MFMA:
                            # FlyDSL pa_decode_fp8 pattern: quantise probabilities
                            # into fp8 with a fixed 240x scale, then fold the
                            # reciprocal plus v_scale into the PV result.
                            p_q = b.cvt_f32_to_fp8(b.fmul(p, b.const_f32(240.0)))
                            b.smem_store_vN(P_lds, [row, col], p_q, 1)
                        else:
                            b.smem_store_vN(
                                P_lds, [row, col], b.cast_f32_to(p, dtype), 1
                            )
                    sum_p = b.fadd(sum_p, p)
                l_local.append(_warp_xor_reduce_sum(b, sum_p))

        # alpha and L update (still per-lane registers; matches FA-2 paper)
        alpha_regs = [
            b.exp2(b.fsub(m_vals[r], m_new[r])) for r in range(SOFTMAX_STATE_SLOTS)
        ]
        new_l_vals = [
            b.fadd(b.fmul(l_vals[r], alpha_regs[r]), l_local[r])
            for r in range(SOFTMAX_STATE_SLOTS)
        ]
        if RING3:
            # Deep ring PV wait. Post-QK we issued V[i] (oldest of this
            # iter) then K[i+2] (newest). Together with the still-in-flight K[i+1]
            # from the iter-start window, the pending ops oldest->newest are:
            # K[i+1], V[i], K[i+2]. PV reads V[i] (slot 0), so drain down to
            # kv_calls_per_tile pending: that retires K[i+1] and V[i] (making V[i]
            # LDS-visible) while leaving the newest K[i+2] prefetch streaming into
            # its ring slot. The s_barrier then publishes V[i] to all PV reads.
            b.s_waitcnt(vmcnt=kv_calls_per_tile, lgkmcnt=kv_calls_per_tile)
            b.sync()
        elif GROUPED_KV2:
            # Simplicity-first prototype: wait for V0 and the next group's K
            # prefetch together. This proves the grouped softmax/PV dataflow;
            # a later performance pass can restore the one-tile partial wait.
            b.s_waitcnt(vmcnt=0, lgkmcnt=0)
            b.sync()
        elif KV_FP8:
            # FP8 sync loader has no in-flight async work (the sync loader
            # completes before returning). The full LDS-visibility sync
            # below ensures PV's V_lds reads see the just-loaded V bytes.
            b.s_waitcnt(vmcnt=0, lgkmcnt=0)
            b.sync()
        elif V_DOUBLE_BUF and STAGGER_ITER_WAIT:
            # Lever 1 (CK-Tile-derived): the staggered iter-start wait drained only K[i],
            # leaving V[i] in flight. Entering PV the outstanding ops are, oldest
            # -> newest: V[i] (1x, from last iter), then this iter's K[i+1] +
            # V[i+1] (K-first, 2x). PV reads V[i] from cur_buf, so drain V[i]
            # while leaving the two next-tile prefetches (2x) pending.
            b.s_waitcnt(vmcnt=2 * kv_calls_per_tile, lgkmcnt=2 * kv_calls_per_tile)
            b.sync()
        elif V_DOUBLE_BUF:
            # Double-buffered V: current V[i] (cur_buf) was prefetched last iter
            # and is already drained-ready by the iter-start wait. The only
            # in-flight async work is the two prefetches issued this iter --
            # V[i+1] (before QK) and K[i+1] (after QK), kv_calls_per_tile each --
            # so leave BOTH pending (2x) and do NOT stall PV on them. PV reads
            # V[i] from cur_buf, already visible from the iter-start sync.
            b.s_waitcnt(vmcnt=2 * kv_calls_per_tile, lgkmcnt=2 * kv_calls_per_tile)
            b.sync()
        elif K_SINGLE_BUFFER:
            # single K slot. The only in-flight async op here is V[i] (issued
            # before QK; the next-K prefetch was DEFERRED). Fully drain it so PV's
            # V_lds reads are valid, then s_barrier. After this barrier ALL of
            # QK[i]'s K_lds ds_reads are retired, so the single K slot is free --
            # K[i+1] is re-issued immediately below (overlaps the PV MFMA).
            b.s_waitcnt(vmcnt=0, lgkmcnt=0)
            b.sync()
            # Re-issue the next-K prefetch into the single slot. The above
            # s_barrier guarantees no QK[i] read can still touch K_lds, so this
            # write cannot WAR-race. K[i+1]'s DMA streams during PV[i]; the next
            # iter-start full drain makes it visible before QK[i+1].
            _issue_k(safe_next_tile, nxt_buf)
        else:
            # Wait for current V while leaving next K pending. Current V was
            # issued before next K, so `kv_calls_per_tile` pending operations are
            # exactly the next-K stream. Apply the same idea to lgkmcnt so we do
            # not wait for the next-K LDS writes before PV.
            b.s_waitcnt(vmcnt=kv_calls_per_tile, lgkmcnt=kv_calls_per_tile)
            b.sync()

        # ---- acc *= alpha, acc += P @ V ----
        # For ``M_ATOMS_PER_WARP=2`` we stack two MFMAs in M per (n, k) atom:
        # both atoms share the same B (V) operand, but read different P rows
        # (atom 0: rows wave_row_base..wave_row_base+15; atom 1: rows
        # wave_row_base+16..wave_row_base+31). Each atom has its own
        # accumulator + per-reg alpha.
        #
        # NOTE: an ``s_setprio(1)`` wrap around this cluster was tested
        # (a warp-specialized design),
        # which raises this wave's instruction-issue priority so the SIMD
        # scheduler favours us through the MFMA-dominated PV section. On
        # multi-seq bf16 prefill (n>=100 q=1000) this caused CATASTROPHIC
        # regressions (up to +1282% / 12.8x slower) — priority inversion
        # starved the other waves competing for the same SIMD. That reference
        # gets away with this on its hand-unrolled single-batch kernel
        # because it tightly controls inter-wave interleaving via the
        # cluster pattern + stagger barriers; our DSL-lowered loop has
        # different scheduling pressure. Disabled.
        new_acc = [None] * (ACC_N_TILES * ACC_M_ATOMS)
        if USE_MFMA_32X32:
            if TRANSPOSED_QK_32X32:
                # Transposed PV: O^T = V^T @ P^T.
                #
                # A operand = V^T[M=d, K=kv-token]
                # B operand = P^T[K=kv-token, N=query]
                # C output = O^T[d, query]
                #
                # The P^T register layout from ST32 is cheap to consume:
                # for each needed K row, the value is either local
                # PT32_n[p_tile][reg] or the same register in lane^32.
                v_buf = cur_buf if V_DOUBLE_BUF else b.const_i32(0)
                use_hi = b.cmp_eq(lane_half32, b.const_i32(1))

                def _apply_transposed_pv_regs(acc32: Value, n: int, p_regs) -> Value:
                    v_dim32 = b.add(b.const_i32(n * 32), lane_col32)
                    for k in range(T // 16):
                        if TRANSPOSED_HALF_LOCAL_PV:
                            # Half-local K orientation. Each 32-lane half
                            # consumes only the P rows already local to that
                            # half: half0 -> {0..3, 8..11}, half1 ->
                            # {4..7, 12..15}. Use matching half-local
                            # transpose LDS reads for V so V and P share the
                            # same permuted K order.
                            A_v_t = pv32_v_load_paired(
                                b,
                                V_lds=V_lds,
                                v_buf=v_buf,
                                n=n,
                                k=k,
                                lane_half32=lane_half32,
                                lane_col32=lane_col32,
                                dtype=dtype,
                            )
                            b_p_elems = []
                            for kk in range(8):
                                local_in_group = kk % 4
                                band = kk // 4
                                p_tile = (k * 16 + band * 8 + local_in_group) // 32
                                row_static = (k * 16 + band * 8 + local_in_group) % 32
                                preg = (row_static // 8) * 4 + (row_static % 4)
                                b_p_elems.append(
                                    b.cast_f32_to(p_regs[p_tile][preg], dtype)
                                )
                            B_p_t = b.vec_pack(b_p_elems, dtype)
                            acc32 = _mfma_32x32x16(b, dtype, A_v_t, B_p_t, acc32)
                        else:
                            # Issue all 8 V scalar loads first so the LDS port
                            # can pipeline them back-to-back (the compiler is
                            # free to interleave the address compute, but the
                            # data dependencies don't force serialisation).
                            a_v_elems = []
                            for kk in range(8):
                                k_static = k * 16 + kk
                                v_row = b.add(
                                    b.const_i32(k_static),
                                    b.mul(lane_half32, b.const_i32(8)),
                                )
                                v1 = b.smem_load_vN(
                                    V_lds, v_buf, v_row, v_dim32, dtype=dtype, n=1
                                )
                                a_v_elems.append(b.vec_extract(v1, 0))
                            # Then assemble the P operand. Each kk picks (k0,
                            # k1) and may xor to fetch the cross-half register.
                            # All xors are independent and can issue in
                            # parallel with the V loads.
                            b_p_elems = []
                            for kk in range(8):
                                k_static = k * 16 + kk
                                k0 = k_static
                                k1 = k_static + 8
                                p_tile0 = k0 // 32
                                p_tile1 = k1 // 32
                                row0 = k0 % 32
                                row1 = k1 % 32
                                owner_half0 = (row0 % 8) // 4
                                owner_half1 = (row1 % 8) // 4
                                reg0 = (row0 // 8) * 4 + (row0 % 4)
                                reg1 = (row1 // 8) * 4 + (row1 % 4)
                                p0 = p_regs[p_tile0][reg0]
                                p1 = p_regs[p_tile1][reg1]
                                # PT32 registers store P^T[k, q] in lanes whose
                                # column is the query row q. The K row only
                                # selects which 32-lane half/register owns the
                                # value; it does NOT change the source column.
                                if owner_half0 == 1:
                                    p0 = b.warp_shuffle_xor(p0, 32)
                                if owner_half1 == 0:
                                    p1 = b.warp_shuffle_xor(p1, 32)
                                p_val = b.select(use_hi, p1, p0)
                                b_p_elems.append(b.cast_f32_to(p_val, dtype))
                            A_v_t = b.vec_pack(a_v_elems, dtype)
                            B_p_t = b.vec_pack(b_p_elems, dtype)
                            acc32 = _mfma_32x32x16(b, dtype, A_v_t, B_p_t, acc32)
                    return acc32

                for n in range(ACC_N_TILES):
                    scaled = []
                    old_acc = _acc_get(n, 0)
                    alpha_t = alpha_regs[0]
                    for reg in range(REGS_PER_LANE):
                        e = b.vec_extract(old_acc, reg)
                        scaled.append(
                            b.fmul(
                                e,
                                alpha_t if TRANSPOSED_SCALAR_STATE else alpha_regs[reg],
                            )
                        )
                    acc32 = b.vec_pack(scaled, F32)
                    acc32 = _apply_transposed_pv_regs(acc32, n, PT32_n)
                    new_acc[n] = acc32
                if GROUPED_KV2:
                    # V_lds is intentionally still single-buffered. Finish the
                    # tile0 LDS reads before overwriting it with tile1's V, then
                    # accumulate tile1's PV into the already scaled block acc.
                    b.s_waitcnt(lgkmcnt=0)
                    b.sync()
                    _issue_v(safe_tile1, nxt_buf, v_tail)
                    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
                    b.sync()
                    for n in range(ACC_N_TILES):
                        new_acc[n] = _apply_transposed_pv_regs(new_acc[n], n, PT32_n_g1)
            else:
                # Transitional 32x32 PV consumer. This still reads P from the
                # logical P_lds bridge written above, but it consumes and produces
                # the new vec_f32(16) accumulator state with M32N32K16 MFMA.
                #
                # PV32 operand layouts:
                #   A = P[M,K] per lane:
                #       row = wave_row_base + lane%32
                #       k   = k_iter*16 + (lane/32)*8 + [0..7]
                #   B = V[K,N] per lane:
                #       k   = k_iter*16 + (lane/32)*8 + [0..7]
                #       col = n_tile*32 + lane%32
                #
                # V is intentionally loaded with scalar strided LDS loads for this
                # milestone. Once parity is clean, replace with CK Tile's 32x32
                # swizzled/transposed LDS access so this path is fast as well as
                # structurally correct.
                v_buf = cur_buf if V_DOUBLE_BUF else b.const_i32(0)
                for n in range(ACC_N_TILES):
                    scaled = []
                    old_acc = _acc_get(n, 0)
                    for reg in range(REGS_PER_LANE):
                        e = b.vec_extract(old_acc, reg)
                        scaled.append(b.fmul(e, alpha_regs[reg]))
                    acc32 = b.vec_pack(scaled, F32)
                    for k in range(T // 16):
                        p_off32 = b.add(
                            b.const_i32(k * 16), b.mul(lane_half32, b.const_i32(8))
                        )
                        p_row32 = b.add(wave_row_base, lane_col32)
                        A_p32 = b.smem_load_vN(
                            P_lds, p_row32, p_off32, dtype=dtype, n=8
                        )
                        # M32N32K16 B operand from row-major V_lds[T, HD].
                        # One 32-column MFMA tile is two 16-column transpose-read
                        # groups. For each lane:
                        #   - lane_col32 % 32 is the output column
                        #   - lane_half32 selects K rows 0..7 or 8..15
                        #   - ds_read_tr16 gives 4 consecutive K rows, so two
                        #     reads compose the required <8 x dtype> B operand.
                        col_group16 = b.mul(
                            b.div(lane_col32, b.const_i32(16)), b.const_i32(16)
                        )
                        tr_col32 = b.add(
                            col_group16,
                            b.mul(b.mod(lane_col32, b.const_i32(4)), b.const_i32(4)),
                        )
                        tr_row_base32 = b.add(
                            b.add(
                                b.const_i32(k * 16),
                                b.mul(lane_half32, b.const_i32(8)),
                            ),
                            b.mod(b.div(lane_col32, b.const_i32(4)), b.const_i32(4)),
                        )
                        B32_r0 = b.ds_read_tr16_b64(
                            V_lds,
                            v_buf,
                            tr_row_base32,
                            b.add(b.const_i32(n * 32), tr_col32),
                            dtype=dtype,
                        )
                        B32_r1 = b.ds_read_tr16_b64(
                            V_lds,
                            v_buf,
                            b.add(tr_row_base32, b.const_i32(4)),
                            b.add(b.const_i32(n * 32), tr_col32),
                            dtype=dtype,
                        )
                        B_v32 = b.vec_concat(B32_r0, B32_r1)
                        acc32 = _mfma_32x32x16(b, dtype, A_p32, B_v32, acc32)
                    new_acc[n] = acc32
        for n in range(0 if USE_MFMA_32X32 else PV_N_TILES):
            # Per-atom: scale the inherited acc by per-row alpha, then add P @ V.
            acc_per_atom: list[Value] = []
            for atom in range(M_ATOMS_PER_WARP):
                scaled_comps = []
                for in_atom in range(4):
                    reg = atom * 4 + in_atom
                    e = b.vec_extract(_acc_get(n, atom), in_atom)
                    scaled_comps.append(b.fmul(e, alpha_regs[reg]))
                acc_per_atom.append(b.vec_pack(scaled_comps, F32))

            # PV's K-direction TransposeLDSLayout row/col addresses are
            # produced by ``pv_tr_reader`` -- :meth:`row(k_offset, read)`
            # computes ``(lane/16)*K_L + read*4 + (lane/4)%4 + k_offset``
            # for one ds_read_b64_tr_b16. ``tr_col_lane`` is the cached
            # ``(lane%4)*4`` column component.
            n_col_base = b.add(b.mul(b.const_i32(n), b.const_i32(16)), tr_col_lane)

            # V is single-buffered; the V_lds buffer index is always 0.
            v_buf = cur_buf if V_DOUBLE_BUF else b.const_i32(0)
            for k in range(PV_K_ITERS):
                if PV_K_STEP == 32:
                    # K=32: P operand 8 halves, V via 2 ds_read_b64_tr_b16 reads.
                    p_off = b.add(b.const_i32(k * 32), b.mul(lane_rg, b.const_i32(8)))
                    row_r0 = pv_tr_reader.row(b, k_offset=k * 32, read=0)
                    row_r1 = pv_tr_reader.row(b, k_offset=k * 32, read=1)
                    if PV_FP8_MFMA:
                        # Native-fp8 PV path with stripe LDS layout.
                        # Two ds_read_b64_tr_b8 calls compose the MFMA B
                        # operand (each call gives K=32 x N=8 lane-tile;
                        # second call targets cols 8..15 of the stripe).
                        # The result is then a per-lane select on
                        # lane_col < 8 to assemble the K=32 x N=16
                        # operand. vaddr per lane has the (g, l/2) form
                        # validated by the HIP probe.
                        stripe_const = b.const_i32(n)
                        # `lane_rg = lane/16` already exists; we re-use it
                        # as the K-chunk group selector.
                        # The b8 transpose-read takes a single (smem,
                        # indices) tuple and emits the inline-asm op; per
                        # lane the address is computed from the indices
                        # the same way smem_load_vN does, so we point at
                        # V_lds[buf=0, stripe=n, k_start=lane_rg*8 +
                        # (lane_col/2), col=0] for read0, and col=8 for
                        # read1.
                        k_row_per_lane = b.add(
                            b.mul(lane_rg, b.const_i32(8)),
                            b.div(lane_col, b.const_i32(2)),
                        )
                        # The actual K row the lane references is
                        # (k_outer * 32) + (lane_rg * 8 + lane_col/2).
                        # We bake k_outer into the literal stride.
                        k_row_for_iter = b.add(
                            b.const_i32(k * 32),
                            k_row_per_lane,
                        )
                        B_v8_lo = b.ds_read_tr_b8(
                            V_lds,
                            v_buf,
                            stripe_const,
                            k_row_for_iter,
                            b.const_i32(0),
                            dtype=FP8E4M3,
                        )
                        B_v8_hi = b.ds_read_tr_b8(
                            V_lds,
                            v_buf,
                            stripe_const,
                            k_row_for_iter,
                            b.const_i32(8),
                            dtype=FP8E4M3,
                        )
                        # Per-lane select on (lane_col < 8): low-half
                        # lanes keep B_v8_lo (N = 0..7), high-half lanes
                        # keep B_v8_hi (N = 8..15).
                        lo_mask = b.cmp_lt(lane_col, b.const_i32(8))
                        B_v8 = b.vector_select(
                            b.vector_splat(lo_mask, 8),
                            B_v8_lo,
                            B_v8_hi,
                        )
                        for atom in range(M_ATOMS_PER_WARP):
                            p_row = b.add(
                                wave_row_base, b.add(b.const_i32(atom * 16), lane_col)
                            )
                            A_p8 = b.smem_load_vN(
                                P_lds, p_row, p_off, dtype=FP8E4M3, n=8
                            )
                            raw = b.mfma_f32_16x16x32_fp8(A_p8, B_v8, b.zero_vec_f32(4))
                            comps = []
                            for ii in range(4):
                                old = b.vec_extract(acc_per_atom[atom], ii)
                                add = b.fmul(b.vec_extract(raw, ii), pv_fp8_scale)
                                comps.append(b.fadd(old, add))
                            acc_per_atom[atom] = b.vec_pack(comps, F32)
                    else:
                        B_r0 = b.ds_read_tr16_b64(
                            V_lds, v_buf, row_r0, n_col_base, dtype=dtype
                        )
                        B_r1 = b.ds_read_tr16_b64(
                            V_lds, v_buf, row_r1, n_col_base, dtype=dtype
                        )
                        B_v = b.vec_concat(B_r0, B_r1)
                        for atom in range(M_ATOMS_PER_WARP):
                            if REGISTER_PV:
                                A_p = _pack_p_a32(
                                    [p_regs_f32[atom * 4 + r][2 * k] for r in range(4)],
                                    [
                                        p_regs_f32[atom * 4 + r][2 * k + 1]
                                        for r in range(4)
                                    ],
                                )
                            else:
                                # P_lds row for this atom: each warp's atom_idx slice
                                # of P_lds[BLOCK_M_PER_WARP, T] -- the in-warp row is
                                # ``atom * 16 + lane_col``.
                                p_row = b.add(
                                    wave_row_base,
                                    b.add(b.const_i32(atom * 16), lane_col),
                                )
                                A_p = b.smem_load_vN(
                                    P_lds, p_row, p_off, dtype=dtype, n=8
                                )
                            acc_per_atom[atom] = _mfma_16x16x32(
                                b, dtype, A_p, B_v, acc_per_atom[atom]
                            )
                else:
                    # K=16: single ds_read_b64_tr_b16 returns the full B operand.
                    if PV_FP8_MFMA:
                        raise NotImplementedError("native fp8 PV requires PV_K_STEP=32")
                    p_off = b.add(b.const_i32(k * 16), b.mul(lane_rg, b.const_i32(4)))
                    row_lane = pv_tr_reader.row(b, k_offset=k * 16, read=0)
                    B_v = b.ds_read_tr16_b64(
                        V_lds, v_buf, row_lane, n_col_base, dtype=dtype
                    )
                    for atom in range(M_ATOMS_PER_WARP):
                        if REGISTER_PV:
                            A_p = _pack_p_a16(
                                [p_regs_f32[atom * 4 + r][k] for r in range(4)]
                            )
                        else:
                            p_row = b.add(
                                wave_row_base, b.add(b.const_i32(atom * 16), lane_col)
                            )
                            A_p = b.smem_load_vN(P_lds, p_row, p_off, dtype=dtype, n=4)
                        acc_per_atom[atom] = _mfma_16x16x16(
                            b, dtype, A_p, B_v, acc_per_atom[atom]
                        )
            for atom in range(M_ATOMS_PER_WARP):
                new_acc[n * M_ATOMS_PER_WARP + atom] = acc_per_atom[atom]

        # Carry the unclamped running max: it stays -inf until the row has seen a
        # key. ``m_new`` (-inf replaced by 0) is only the exponent reference for
        # P and alpha. Carrying the clamped 0 instead pins m at 0 when a row's
        # first tile is fully masked (sliding window), and exp2(s - 0) then
        # underflows P for very negative scores so the row's O collapses.
        yields = []
        for r in range(SOFTMAX_STATE_SLOTS):
            yields.append(m_carry[r])
            yields.append(new_l_vals[r])
        for n in range(ACC_N_TILES):
            for atom in range(ACC_M_ATOMS):
                yields.append(new_acc[n * ACC_M_ATOMS + atom])
        if RING3:
            # Advance the ring cursor by 1 (mod 3): next iter reads K[i+1] from
            # (cur_buf+1)%3, which this iter's prologue/prefetch already filled.
            yields.append(ring_next_cur)
        else:
            yields.append(cur_buf if GROUPED_KV2 else nxt_buf)
        if PAGE_PREFETCH:
            yields.extend(next_pages)
            yields.extend(after_next_pages)
        b.scf_yield(*yields)

    # ---- drive the (one or two) KV-loop phases ----
    # ``_phases`` is a single (tile_start, tile_end, skip_mask=False) entry for
    # every path except the no-SW transposed combo, which splits into a
    # full-tile phase (skip_mask=True) followed by a boundary phase. The
    # softmax/acc/buffer carry is threaded from one phase into the next via
    # ``scf_for_iter`` results so the second loop resumes exactly where the
    # first left off (same K/V double-buffer slot, same online-softmax state).
    # 1 when the body also loads the next tile's V, which may reach past the sequence.
    v_lookahead = 1 if (GROUPED_KV2 or V_DOUBLE_BUF) else 0
    MASK_PHASE_SPLIT = (
        bool(spec.use_mask_phase_split)
        and TRANSPOSED_MASK_LIMIT
        and SLIDING_WINDOW == 0
    )

    def _emit_kv_loops(
        softcap_on, bias_on, alibi_on, qq_on, tag, w_bias=None, w_qq=None, knobs=None
    ):
        # One copy of the KV-loop phases with the in-loop features bound as given.
        # ``tag`` suffixes this copy's loop and carry names: unswitched copies share
        # one function, and the default (empty) tag leaves the names unchanged.
        tagged = [(nm + tag, v) for nm, v in iter_args]
        on = dict(
            softcap_on=softcap_on,
            bias_on=bias_on,
            alibi_on=alibi_on,
            qq_on=qq_on,
            w_bias=w_bias,
            w_qq=w_qq,
        )
        if knobs is not None:
            on.update(
                TRANSPOSED_MASK_LIMIT=knobs[0],
                TRANSPOSED_INVARIANT_HOIST=knobs[1],
                TRANSPOSED_MASK_ONCE=knobs[2],
            )
        if MASK_PHASE_SPLIT:
            # Full-tile peel: a tile j (keys [j*T, (j+1)*T)) needs NO causal/prefix
            # masking iff its last key is within the bound for EVERY row in the
            # block. The minimum causal limit over the block's rows is
            # ``context_len + qb_start_pos`` (the first query position), and every
            # key must also be < max_seq_prefix_len. So the first masked tile is
            #   split = min((min_causal_lim+1)//T, max_seq_prefix_len//T)
            # clamped to [tile_start, tile_end]. Phase 1 (tile_start..split) elides
            # the mask; phase 2 (split..tile_end) is the masked boundary.
            if RIGHT < 0:
                # no upper bound: only the prefix ends a full tile
                split_raw = b.div(max_seq_prefix_len, b.const_i32(T))
            else:
                min_causal_lim = _upper_lim(b.add(context_len, qb_start_pos))
                full_by_causal = b.div(
                    b.add(min_causal_lim, b.const_i32(1)), b.const_i32(T)
                )
                full_by_prefix = b.div(max_seq_prefix_len, b.const_i32(T))
                split_raw = b.select(
                    b.cmp_lt(full_by_causal, full_by_prefix),
                    full_by_causal,
                    full_by_prefix,
                )
            # clamp into [tile_start, tile_end]
            split_lo = b.select(b.cmp_lt(split_raw, tile_start), tile_start, split_raw)
            split = b.select(b.cmp_lt(split_lo, tile_end), split_lo, tile_end)
            loop1 = b.scf_for_iter(
                tile_start, split, kv_step, tagged, iv_name="kv_tile_f" + tag
            )
            with loop1 as (kv_tile_iv, carry):
                # Its tiles lie inside the sequence: V needs no tail handling there
                # unless the body also loads the next tile's V.
                _emit_kv_body(kv_tile_iv, carry, True, v_tail=v_lookahead > 0, **on)
            # thread loop1 results into loop2's iter_args. The iter_arg NAMES seed the
            # minted SSA value names, so loop2 MUST use distinct names or the two
            # loops collide ("multiple definition of local value 'm0'"). Suffix them.
            r1 = loop1.results
            iter_args2 = [(tagged[i][0] + "_b", r1[i]) for i in range(len(tagged))]
            loop2 = b.scf_for_iter(
                split, tile_end, kv_step, iter_args2, iv_name="kv_tile_b" + tag
            )
            with loop2 as (kv_tile_iv, carry):
                _emit_kv_body(kv_tile_iv, carry, False, **on)
            return loop2.results
        kvloop = b.scf_for_iter(
            tile_start, tile_end, kv_step, tagged, iv_name="kv_tile" + tag
        )
        with kvloop as (kv_tile_iv, carry):
            _emit_kv_body(kv_tile_iv, carry, False, **on)
        return kvloop.results

    # In-loop features the launcher can switch off: one uniform branch above the KV
    # loop per feature (nested for several), each copy bound on or off. A feature
    # that is not runtime-gated keeps its compile-time value and emits no branch.
    uw_types = [v.type for _, v in iter_args]
    runtime_loop_features = tuple(
        f for f in ("softcap", "additive_bias", "alibi", "qq_bias") if f in rflags
    )

    def _split_knobs(bound):
        # Feature copies of a runtime_mask_limit_split kernel run the pinned transposed path.
        if spec.runtime_mask_limit_split and any(bound.values()):
            return (False, TRANSPOSED_INVARIANT_HOIST, False)
        return None

    def _kv_copies(pending, bound, tag):
        if not pending:
            if pre_loop is not None:
                pre_loop()
            return _emit_kv_loops(
                bound["softcap"],
                bound["additive_bias"],
                bound["alibi"],
                bound["qq_bias"],
                tag,
                knobs=_split_knobs(bound),
            )
        feat = pending[0]
        return unswitch(
            b,
            rflags.flag(feat),
            lambda on: _kv_copies(
                pending[1:], {**bound, feat: on}, tag + ("_on" if on else "_off")
            ),
            result_types=uw_types,
        )

    FEAT_COMPILE = {
        "softcap": USE_SOFTCAP,
        "additive_bias": USE_ADDITIVE_BIAS,
        "alibi": USE_ALIBI,
        "qq_bias": USE_QQ_BIAS,
    }

    def _profile_copies(i, tag):
        # k-way: profile i is one loop copy with exactly its features on; the last profile
        # is the fallback arm (no compare), so the flag word must name a listed profile.
        enabled = spec.runtime_profiles[i]
        bound = {
            f: ((f in enabled) if f in rflags else FEAT_COMPILE[f])
            for f in FEAT_COMPILE
        }

        def copy_i():
            if pre_loop is not None:
                pre_loop()
            return _emit_kv_loops(
                bound["softcap"],
                bound["additive_bias"],
                bound["alibi"],
                bound["qq_bias"],
                tag,
            )

        if i == len(spec.runtime_profiles) - 1:
            return copy_i()
        return uniform_if(
            b,
            rflags.profile(b, enabled),
            copy_i,
            lambda: _profile_copies(i + 1, tag + f"_p{i + 1}"),
            result_types=uw_types,
        )

    def _cjump_copies():
        # Computed jump (runtime_selector="cjump"): one scf.index_switch picks the KV-loop copy. Without
        # profiles the flags word is the index and case j binds each feature on iff its bit is set in j.
        # With profiles the index is the listed profile the word holds, and the last profile is the fallback.
        def copy_for(bound, tag):
            def emit():
                if pre_loop is not None:
                    pre_loop()
                return _emit_kv_loops(
                    bound["softcap"],
                    bound["additive_bias"],
                    bound["alibi"],
                    bound["qq_bias"],
                    tag,
                    knobs=_split_knobs(bound),
                )

            return emit

        if spec.runtime_cjump_profiles:
            index = rflags.profile_index(b, spec.runtime_cjump_profiles)
            bounds = [
                {
                    f: ((f in p) if f in rflags else FEAT_COMPILE[f])
                    for f in FEAT_COMPILE
                }
                for p in spec.runtime_cjump_profiles
            ]
        else:
            index = rflags.word()
            bounds = [
                {
                    f: (((j & rflags.bits[f]) != 0) if f in rflags else FEAT_COMPILE[f])
                    for f in FEAT_COMPILE
                }
                for j in range(1 << len(rflags.names))
            ]
        return index_switch(
            b,
            index,
            [copy_for(bound, f"_c{i}") for i, bound in enumerate(bounds)],
            result_types=uw_types,
        )

    if spec.runtime_selector == "cjump":
        kv_results = _cjump_copies()
    elif spec.runtime_merged_score_bias:
        # One merged copy (its three features weighted by their flags) and the compiled-out copy.
        kv_results = unswitch(
            b,
            rflags.any_of(b, ("additive_bias", "alibi", "qq_bias")),
            lambda on: (
                _emit_kv_loops(
                    USE_SOFTCAP,
                    True,
                    True,
                    True,
                    "_mg",
                    w_bias=_rt_gate("additive_bias"),
                    w_qq=_rt_gate("qq_bias"),
                )
                if on
                else _emit_kv_loops(USE_SOFTCAP, False, False, False, "_mg_off")
            ),
            result_types=uw_types,
        )
    elif spec.runtime_profiles:
        kv_results = _profile_copies(0, "")
    else:
        kv_results = _kv_copies(
            runtime_loop_features,
            FEAT_COMPILE,
            "",
        )

    # ---------------- epilogue ----------------
    # The loop issues a uniform "next K" async load every iteration, including
    # the final iteration where that load is intentionally never consumed. The
    # partial wait before PV leaves that final prefetch in flight. CK Tile
    # kernels always close outstanding async-copy groups before the CTA exits;
    # do the same here so no raw global->LDS operation can outlive the kernel
    # and corrupt later launches in the same process.
    b.s_waitcnt(vmcnt=0, lgkmcnt=0)
    b.sync()

    final = kv_results
    l_final = [final[2 * r + 1] for r in range(SOFTMAX_STATE_SLOTS)]
    if spec.emit_lse:
        # m is in log2 units (scores carry scale*log2e), reduced across lanes.
        m_final = [final[2 * r] for r in range(SOFTMAX_STATE_SLOTS)]
    ml_count_final = 2 * SOFTMAX_STATE_SLOTS
    # acc_final indexed by (n * ACC_M_ATOMS + atom)
    acc_final = [
        final[ml_count_final + n * ACC_M_ATOMS + atom]
        for n in range(ACC_N_TILES)
        for atom in range(ACC_M_ATOMS)
    ]

    def _acc_final_get(n: int, atom: int) -> Value:
        return acc_final[n * ACC_M_ATOMS + atom]

    # Per-row reciprocal of L (computed once, reused across stripes). Only an
    # exact-zero L marks a keyless row (stored as 0); a NaN L stays NaN in O.
    rcp_l = [b.rcp(l_final[r]) for r in range(SOFTMAX_STATE_SLOTS)]
    l_zero = [b.fcmp("oeq", l_final[r], zero_f) for r in range(SOFTMAX_STATE_SLOTS)]

    if USE_MFMA_32X32:
        if TRANSPOSED_QK_32X32:
            # Per-lane direct scalar global stores. Tested both this and a
            # coalesced Acc_lds-staged variant; the scalar form was
            # consistently faster on bf16 hd64/hd128 prefill (1.05-1.36x).
            # Why: each lane already owns 16 d positions at one fixed
            # q_row, so the 32 lanes in a half-wave naturally produce 32
            # adjacent-token, 16-element stores per cycle. Hardware
            # already coalesces those into ~32 transactions per CTA. The
            # staged form added an LDS bounce plus barriers that cost
            # more than the (now redundant) gather it saved.
            q_row_t = b.add(wave_row_base, lane_col32)
            op_pos_t = b.add(qb_start_pos, b.div(q_row_t, b.const_i32(NQK)))
            op_qh_t = b.add(
                b.mul(kv_head_idx, b.const_i32(NQK)),
                b.mod(q_row_t, b.const_i32(NQK)),
            )
            _op_mask_t_inner = b.land(
                b.cmp_lt(op_pos_t, cur_batch_q_len),
                b.cmp_lt(op_qh_t, num_qh_p),
            )
            op_mask_t = (
                b.land(_op_mask_t_inner, b.cmp_lt(q_row_t, b.const_i32(VALID_ROWS)))
                if VALID_ROWS < BLOCK_M
                else _op_mask_t_inner
            )
            out_base_t, _ = q_desc.offset(
                b,
                token=b.add(cu_q_start, op_pos_t),
                head=op_qh_t,
                dim=b.const_i32(0),
            )
            inv_l_t = b.rcp(l_final[0])
            l_zero_t = b.fcmp("oeq", l_final[0], zero_f)
            if spec.emit_lse:
                # One row per lane; lanes l and l^32 hold the same (m, l), so
                # only the low half writes. Emitted once, outside the n-loop.
                with uniform_scope(b, _rt_gate("emit_lse")), _pg.lse_gate(b, pg_lse):
                    with b.scf_if(
                        b.land(op_mask_t, b.cmp_eq(lane_half32, b.const_i32(0)))
                    ):
                        lse_store(
                            b,
                            lse,
                            unified_lse_offset(
                                b,
                                spec.lse_layout,
                                cu_q_start=cu_q_start,
                                q_len=cur_batch_q_len,
                                pos=op_pos_t,
                                head=op_qh_t,
                                num_heads=num_qh_p,
                            ),
                            m_final[0],
                            l_final[0],
                            row_has_mass=lse_row_has_mass(b, l_final[0]),
                        )
            for n in range(ACC_N_TILES):
                acc32 = _acc_final_get(n, 0)
                for reg in range(REGS_PER_LANE):
                    out_col_t = b.add(
                        b.const_i32(n * 32), _mfma_32x32_c_row(b, lane, reg)
                    )
                    v = b.vec_extract(acc32, reg)
                    normalized = b.fmul(v, inv_l_t)
                    final_h = b.cast_f32_to(
                        b.select(l_zero_t, zero_f, normalized), dtype
                    )
                    with b.scf_if(op_mask_t):
                        b.global_store(
                            output, b.add(out_base_t, out_col_t), final_h, align=2
                        )
            return b.kernel

        # Coalesced correctness-first epilogue for the M32N32K16 accumulator
        # layout. Stage one 32-column stripe into Acc_lds, then reuse the
        # vec8 cooperative global-store pattern. This avoids the very slow
        # scalar global stores from the first end-to-end scaffold.
        OUT_VEC32 = 8
        OUT_PER_THREAD_HALVES32 = (BLOCK_M * 32) // THREADS
        assert OUT_PER_THREAD_HALVES32 % OUT_VEC32 == 0
        OUT_CHUNKS_PER_THREAD32 = OUT_PER_THREAD_HALVES32 // OUT_VEC32
        OUT_THREADS_PER_ROW32 = 32 // (OUT_CHUNKS_PER_THREAD32 * OUT_VEC32)
        OUT_ROW_BASE32 = b.div(tid, b.const_i32(OUT_THREADS_PER_ROW32))
        OUT_col_base32 = b.mul(
            b.mod(tid, b.const_i32(OUT_THREADS_PER_ROW32)),
            b.const_i32(OUT_CHUNKS_PER_THREAD32 * OUT_VEC32),
        )
        op_pos32_base = b.add(qb_start_pos, b.div(OUT_ROW_BASE32, b.const_i32(NQK)))
        op_qh32_base = b.add(
            b.mul(kv_head_idx, b.const_i32(NQK)),
            b.mod(OUT_ROW_BASE32, b.const_i32(NQK)),
        )
        _op_mask32_inner = b.land(
            b.cmp_lt(op_pos32_base, cur_batch_q_len),
            b.cmp_lt(op_qh32_base, num_qh_p),
        )
        op_mask32_base = (
            b.land(_op_mask32_inner, b.cmp_lt(OUT_ROW_BASE32, b.const_i32(VALID_ROWS)))
            if VALID_ROWS < BLOCK_M
            else _op_mask32_inner
        )
        out_base32_base, _ = q_desc.offset(
            b,
            token=b.add(cu_q_start, op_pos32_base),
            head=op_qh32_base,
            dim=b.const_i32(0),
        )
        if spec.emit_lse:
            with uniform_scope(b, _rt_gate("emit_lse")), _pg.lse_gate(b, pg_lse):
                # State slot reg's row is wave_row_base + _mfma_32x32_c_row(lane, reg)
                # (= hoist_row[reg]); all 32 lanes of a half agree, lane_col32 == 0
                # (lanes 0 and 32) writes.
                lse_writer32 = b.cmp_eq(lane_col32, b.const_i32(0))
                for reg in range(REGS_PER_LANE):
                    with b.scf_if(b.land(lse_writer32, hoist_row_ok[reg])):
                        lse_store(
                            b,
                            lse,
                            unified_lse_offset(
                                b,
                                spec.lse_layout,
                                cu_q_start=cu_q_start,
                                q_len=cur_batch_q_len,
                                pos=hoist_qp_r[reg],
                                head=hoist_qh_r[reg],
                                num_heads=num_qh_p,
                            ),
                            m_final[reg],
                            l_final[reg],
                            row_has_mass=lse_row_has_mass(b, l_final[reg]),
                        )
        for n in range(ACC_N_TILES):
            acc32 = _acc_final_get(n, 0)
            for reg in range(REGS_PER_LANE):
                row = b.add(wave_row_base, _mfma_32x32_c_row(b, lane, reg))
                col_in_stripe = lane_col32
                v = b.vec_extract(acc32, reg)
                normalized = b.fmul(v, rcp_l[reg])
                final_h = b.cast_f32_to(
                    b.select(l_zero[reg], zero_f, normalized), dtype
                )
                b.smem_store_vN(Acc_lds, [row, col_in_stripe], final_h, 1)
            b.sync()
            for chunk in range(OUT_CHUNKS_PER_THREAD32):
                col_in_stripe = b.add(OUT_col_base32, b.const_i32(chunk * OUT_VEC32))
                v8h = b.smem_load_vN(
                    Acc_lds, OUT_ROW_BASE32, col_in_stripe, dtype=dtype, n=OUT_VEC32
                )
                out_col = b.add(b.const_i32(n * 32), col_in_stripe)
                with b.scf_if(op_mask32_base):
                    b.global_store_vN(
                        output,
                        b.add(out_base32_base, out_col),
                        v8h,
                        OUT_VEC32,
                        align=16,
                    )
            if n + 1 < ACC_N_TILES:
                b.sync()
        return b.kernel

    # ---------------- striped epilogue ----------------
    # Loop in ``OUT_STRIPES`` stripes, each covering ``OUT_STRIPE_COLS = 32``
    # consecutive output columns (= 2 PV N-tiles). For each stripe we:
    #   1. Cast and normalise each warp's MFMA acc slice (4 floats per
    #      N-tile per lane), store as the working dtype into Acc_lds.
    #   2. Sync so the cooperative output store sees every warp's writes.
    #   3. Cooperative vec8 output store from Acc_lds into the global
    #      output buffer at the right stripe column base.
    #   4. Sync so the next stripe can safely overwrite Acc_lds.
    #
    # ``Acc_lds`` is only [BLOCK_M, OUT_STRIPE_COLS] of the working dtype,
    # so the per-CTA epilogue LDS is ``BLOCK_M * 32 * 2`` bytes -- a 75-87%
    # reduction vs the previous ``BLOCK_M * HD * 4`` F32 buffer. That LDS
    # savings is what gives gfx950 room for 3 WGs/CU on prefill workloads
    # (the documented Triton ``num_warps=4`` BLOCK_M=128 configuration runs
    # at 3-4 WGs/CU; we now match that occupancy class).
    N_TILES_PER_STRIPE = OUT_STRIPE_COLS // MFMA_N
    assert PV_N_TILES % N_TILES_PER_STRIPE == 0
    # Cooperative store distribution for one stripe ([BLOCK_M, OUT_STRIPE_COLS]
    # of dtype). Per stripe: total halves = BLOCK_M * OUT_STRIPE_COLS; per
    # thread = BLOCK_M * OUT_STRIPE_COLS / THREADS. We unroll
    # ``OUT_CHUNKS_PER_THREAD`` consecutive 16-byte ``vec8`` stores per thread
    # so each thread always writes one row's slice of the stripe contiguously.
    # For BLOCK_M=16 NW=1 HD=128 (decode) THREADS=64, full-HD stripe:
    #   16*128/64 = 32 halves/thread = 4 vec8 chunks per thread per stripe.
    # For BLOCK_M=64 NW=4 HD=64 (prefill) THREADS=256, 32-col stripe:
    #   64*32/256 = 8 halves/thread = 1 vec8 chunk per thread per stripe.
    OUT_VEC = 8
    OUT_PER_THREAD_HALVES = (BLOCK_M * OUT_STRIPE_COLS) // THREADS
    assert OUT_PER_THREAD_HALVES % OUT_VEC == 0 and OUT_PER_THREAD_HALVES > 0, (
        f"Expected a positive multiple of vec{OUT_VEC} halves per thread per "
        f"stripe (got {OUT_PER_THREAD_HALVES} for BLOCK_M={BLOCK_M} "
        f"STRIPE_COLS={OUT_STRIPE_COLS} THREADS={THREADS})"
    )
    OUT_CHUNKS_PER_THREAD = OUT_PER_THREAD_HALVES // OUT_VEC
    OUT_THREADS_PER_ROW = OUT_STRIPE_COLS // (OUT_CHUNKS_PER_THREAD * OUT_VEC)
    OUT_ROWS_PER_ITER = THREADS // OUT_THREADS_PER_ROW
    assert OUT_ROWS_PER_ITER == BLOCK_M, (
        f"Stripe cooperative-store assumes one row per thread group "
        f"(got OUT_ROWS_PER_ITER={OUT_ROWS_PER_ITER}, BLOCK_M={BLOCK_M})"
    )
    OUT_ROW_BASE = b.div(tid, b.const_i32(OUT_THREADS_PER_ROW))
    OUT_col_base_in_stripe = b.mul(
        b.mod(tid, b.const_i32(OUT_THREADS_PER_ROW)),
        b.const_i32(OUT_CHUNKS_PER_THREAD * OUT_VEC),
    )

    # Compute (op_pos, op_qh, op_mask, out_base) once per CTA -- these
    # depend only on OUT_row, which is loop-invariant across stripes.
    op_pos = b.add(qb_start_pos, b.div(OUT_ROW_BASE, b.const_i32(NQK)))
    op_qh = b.add(
        b.mul(kv_head_idx, b.const_i32(NQK)),
        b.mod(OUT_ROW_BASE, b.const_i32(NQK)),
    )
    _op_mask_inner = b.land(
        b.cmp_lt(op_pos, cur_batch_q_len),
        b.cmp_lt(op_qh, num_qh_p),
    )
    op_mask = (
        b.land(_op_mask_inner, b.cmp_lt(OUT_ROW_BASE, b.const_i32(VALID_ROWS)))
        if VALID_ROWS < BLOCK_M
        else _op_mask_inner
    )
    out_base, _ = q_desc.offset(
        b,
        token=b.add(cu_q_start, op_pos),
        head=op_qh,
        dim=b.const_i32(0),
    )
    for stripe in range(OUT_STRIPES):
        n_start = stripe * N_TILES_PER_STRIPE
        # ---- stage 1: write this stripe's N-tiles into Acc_lds ----
        # For ``M_ATOMS_PER_WARP=2`` each warp writes 2 stacked 16-row tiles
        # per N-tile. The reg loop iterates over all REGS_PER_LANE = 4*M_ATOMS
        # row slots; reg ``r`` decomposes into ``(atom=r//4, in_atom=r%4)``
        # for both the row offset and the per-atom accumulator pick.
        for n_local in range(N_TILES_PER_STRIPE):
            n = n_start + n_local
            for reg in range(REGS_PER_LANE):
                atom = reg // 4
                in_atom = reg % 4
                row = b.add(wave_row_base, _in_warp_row(reg))
                # Column within the stripe = n_local*16 + lane_col
                col_in_stripe = b.add(b.const_i32(n_local * MFMA_N), lane_col)
                v = b.vec_extract(_acc_final_get(n, atom), in_atom)
                normalized = b.fmul(v, rcp_l[reg])
                final_h = b.cast_f32_to(
                    b.select(l_zero[reg], zero_f, normalized), dtype
                )
                b.smem_store_vN(Acc_lds, [row, col_in_stripe], final_h, 1)
        b.sync()
        # ---- stage 2: cooperative vec8 store(s) from Acc_lds to global ----
        for chunk in range(OUT_CHUNKS_PER_THREAD):
            col_in_stripe = b.add(OUT_col_base_in_stripe, b.const_i32(chunk * OUT_VEC))
            v8h = b.smem_load_vN(
                Acc_lds, OUT_ROW_BASE, col_in_stripe, dtype=dtype, n=OUT_VEC
            )
            out_col = b.add(b.const_i32(stripe * OUT_STRIPE_COLS), col_in_stripe)
            with b.scf_if(op_mask):
                b.global_store_vN(
                    output, b.add(out_base, out_col), v8h, OUT_VEC, align=16
                )
        # ---- stage 3: sync so the next stripe can overwrite Acc_lds ----
        if stripe + 1 < OUT_STRIPES:
            b.sync()

    if spec.emit_lse:
        # After the O stripes, not before: emitted ahead of them, the LSE store
        # let LLVM fuse the O multiply and FP16 convert into v_fma_mixlo_f16
        # (one rounding; LSE-off rounds twice), moving FP16 O by 1 ulp versus
        # LSE-off on gfx942 / gfx950 (ROCm 10). Here the O ISA matches LSE-off.
        # Slot r's row is wave_row_base + _in_warp_row(r) (= hoist_row[r]); the
        # 16 lanes of a row group agree, lane_col == 0 (one per lane_rg) writes.
        lse_writer16 = b.cmp_eq(lane_col, b.const_i32(0))
        with uniform_scope(b, _rt_gate("emit_lse")), _pg.lse_gate(b, pg_lse):
            for reg in range(REGS_PER_LANE):
                with b.scf_if(b.land(lse_writer16, hoist_row_ok[reg])):
                    lse_store(
                        b,
                        lse,
                        unified_lse_offset(
                            b,
                            spec.lse_layout,
                            cu_q_start=cu_q_start,
                            q_len=cur_batch_q_len,
                            pos=hoist_qp_r[reg],
                            head=hoist_qh_r[reg],
                            num_heads=num_qh_p,
                        ),
                        m_final[reg],
                        l_final[reg],
                        row_has_mass=lse_row_has_mass(b, l_final[reg]),
                    )

    return b.kernel


def supports_tiled_2d_spec(
    spec: UnifiedAttention2DTiledSpec, *, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Spec-shaped wrapper for ``supports_tiled_2d``.

    ``supports_tiled_2d`` takes its parameters as keyword-only arguments, so
    ``hkp_pack``'s ``_check_support_predicate`` cannot call it with a spec instance.
    This wrapper reads every parameter the predicate has off the spec and
    delegates, making the 2D unified builder validatable at pack time. The
    gfx950 predicate accepts the gfx942 pipeline flags without keying admission
    on them; the ones the spec carries are forwarded anyway so a later rule on
    them judges the spec, not the defaults. ``use_mfma_32x32x8``,
    ``use_conflict_free_v_store``, ``use_k_sliced_ring`` and ``use_d256_fast`` are
    not gfx950 spec fields.
    """
    ok, reason = check_head_counts(spec.num_query_heads, spec.num_kv_heads)
    if not ok:
        return False, reason
    use_fp8 = spec.kv_storage_dtype is not None
    return supports_tiled_2d(
        head_size=spec.head_size,
        block_size=spec.block_size,
        dtype=spec.dtype,
        num_queries_per_kv=spec.num_queries_per_kv,
        use_alibi=spec.use_alibi,
        use_qq_bias=spec.use_qq_bias,
        use_fp8=use_fp8,
        q_dtype=spec.dtype,
        num_warps=spec.num_warps,
        block_m_per_warp=spec.block_m_per_warp,
        kv_storage_dtype=spec.kv_storage_dtype,
        tile_size=spec.tile_size,
        arch=arch,
        use_transposed_qk_32x32=spec.use_transposed_qk_32x32,
        use_k_single_buffer=spec.use_k_single_buffer,
    )
