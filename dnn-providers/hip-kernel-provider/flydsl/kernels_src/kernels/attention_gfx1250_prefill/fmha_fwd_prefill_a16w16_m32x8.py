# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Vendored from ROCm/aiter @ 88f8a553860199ee1194e6d92a5fb547417ab861
# Source: aiter/ops/flydsl/kernels/fmha_gfx1250/fmha_fwd_prefill_a16w16_m32x8.py
# Local modifications: AOT-only compute core; removed torch/launch/paged entries; local services; f32 score scaling; strided f32 sink; pre-PV workgroup-visible V fragment zeroing and keyless-row output guard.

"""AITER gfx1250 ``m32x8`` TDM/WMMA forward-attention compute core.

Eight wave32 waves cooperate over one packed Q tile. Each wave owns one or
two adjacent 16-row WMMA tiles; the workgroup has 256 threads and 128 or
256 packed query rows. LO/HI waves retain the source's anti-phase fused PV/QK
pipeline, LDS ring, scheduling hints and deferred online-softmax rescaling.

The raw-pointer fast50 device entry and launcher live in ``aot.py`` rather
than the upstream framework wrappers. Dense, compact and padded valid-row
bounds share this compute core. Exact QK dimensions are64/128/192/256, V
dimensions64/128/256, BF16 or FP16; the source's GQA packing and per-wave LDS
fit constraints still apply. Runtime scaling now operates on Float32 WMMA
scores, with natural-unit running maxima and LSE, not rounded 16-bit Q fragments.
"""

import functools
from enum import IntEnum

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, gpu, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.utils.arith import _to_raw as _raw

from .kernels_common import get_lds_capacity_bytes
from . import buffer_ops

from .kernels_common import LOG2E

# Q/K/V staging managers (own their LDS swizzles + async copy schedules). They are
# self-contained: this kernel maintains its own arch constants below and passes the
# config each manager needs through its constructor.
#
# Single source of truth for gfx1250 Expert Scheduling Mode 2 (DEP_MODE=2). Lives
# in fmha_buffer_managers. Under mode 2 the LLVM setreg (via the
# amdgpu-expert-scheduling-mode hint, set in _ensure_*_kernel) makes LLVM insert all
# depctr covers itself for the plain intrinsics the kernel emits.
from .fmha_buffer_managers import (
    ENABLE_SCHED_MODE2,
    KManagerV1,
    KManagerV2,
    ProducerCtx,
    QManagerV1,
    QManagerV2,
    VManagerV1,
    VManagerV2,
    _ir,
)
from .fmha_utils import (
    BLOCK_SIZE,
    DTYPE_MAP,
    LDS_CHUNK_BYTES,
    LDS_QO_BYTES,
    NUM_Q_TILES_CHOICES,
    NUM_WAVES,
    WAVE_SIZE,
    WMMA_M,
    _alloc_lds,
    _bare_barrier,
    _block_m,
    _concat,
    _ContiguousKVPolicy,
    _copy_fence,
    _copy_wait,
    _epi_state,
    _keepalive,
    _keepalive_sgpr,
    _kv_drain_depths,
    _lane_id,
    _load_seqlen_pair,
    _load_sink_logit,
    _m_tile_idx,
    _o_manager,
    _o_pack,
    _o_unpack,
    _packed_tile_indices,
    _ring_drive,
    _ring_num_prefetch,
    _tree_reduce_multi,
    _warp_id,
    _wg_kv_span,
    _wg_visible_kv_span,
    _zero_slot,
    exp2_fastmath,
    fadd_fastmath,
    fadd_no_reassoc,
    fmax_fastmath,
    fmul_fastmath,
    fsub_fastmath,
    s_buffer_load,
    schedule_bank,
    supports_gqa_ratio,
)

# ============================================================================
# Threadgroup / arch constants
# ============================================================================


# "m32x8": each wave owns WMMA_ROW_PER_WAVE adjacent 16-row (WMMA M) Q sub-tiles →
# BLOCK_M = 16 * 2 * 8 = 256 Q rows per threadgroup. Each wave's 2 tiles are
# contiguous: warp i owns rows [i*32, i*32+32) = tiles 2i, 2i+1.
WMMA_N = 16  # kv rows per WMMA tile (the S^T=K@Q^T output's n_block-direction axis)
WMMA_K = 32  # WMMA contraction depth (bf16 v_wmma_f32_16x16x32); d-tile width
WMMA_ROW_PER_WAVE = 2  # Q WMMA tiles per wave (the "x2" step from m16x8 to m32x8)
BLOCK_M = WMMA_M * WMMA_ROW_PER_WAVE * NUM_WAVES  # 256
# 1 => BLOCK_M 128 ("m16x8"), 2 => BLOCK_M 256. Chosen per call by _pick_num_q_tiles.


# A wave owns WMMA_M * num_q_tiles contiguous packed (seq, q_head_in_group) rows, and Q/O
# describe that tile with ONE rectangular TDM box. That only works when a head group is
# never split across waves: either a wave holds whole groups, or it sits inside one.


# Causal work grows with the M index, so dispatch the heavy tiles first.


class WarpType(IntEnum):
    """Warp-specialization role (compile-time). gfx1250 pairs wave i with wave i+4 on
    one SIMD; the low half (waves 0..3) and high half (waves 4..7) run different
    main-loop preamble orderings so one wave drives memory while its SIMD-mate computes.

    SIMD parity (wave w -> SIMD w%4) is NOT a role: the swapped KV-half read order
    carries it as a runtime term instead, so the body stays 2-way.
    """

    LO = 0
    HI = 1

    @property
    def is_lo(self):
        return self is WarpType.LO


DEFAULT_QK_HDIM = 128
DEFAULT_V_HDIM = 128
DEFAULT_DTYPE = "bf16"
# What THIS kernel serves. DTYPE_MAP is shared with the 8-bit sibling and names every
# dtype, so validation must gate on this, never on the map's keys.
SUPPORTED_DTYPES = ("bf16", "fp16")
SUPPORTED_QK_HDIM = (64, 128, 192, 256)
SUPPORTED_V_HDIM = (64, 128, 256)

# KV sequence block (columns of one QK GEMM tile). Configurable; 64 for now.
N_BLOCK_CHOICES = (32, 64, 128, 256)
# ---- LDS chunk layout: 12 x 26 KB = 312 KB of the 320 KB budget. ----
# Chunk i sits at LDS_CHUNK_BYTES * i. Every K|V tile is split 2-way along n_block, the
# halves 6 chunks apart so they land in different 64 KB LDS segments:
#
#   K[0][0]   0..26  seg 0      K[0][1] 156..182  seg 2
#   V[0][0]  26..52  seg 0      V[0][1] 182..208  seg 2,3
#   K[1][0]  52..78  seg 0,1    K[1][1] 208..234  seg 3
#   V[1][0]  78..104 seg 1      V[1][1] 234..260  seg 3,4
#   K[2][0] 104..130 seg 1,2    K[2][1] 260..286  seg 4
#   V[2][0] 130..156 seg 2      V[2][1] 286..312  seg 4
#
# Q and O own no LDS -- they time-share KV chunks (see _q_wave_base / _o_wave_base).
KV_LDS_SPLITS = 2  # halves one K (or V) tile is split into along n_block
# Per-wave Q / O region inside a chunk pair. 17 KB covers 32 rows x 256 hdim + pad.

DEFAULT_N_BLOCK = 64
# Auto-picked n_block, widest first: a wider tile must still fit one chunk per split half
# and the register file (128 doubles the live fragment state, spilling above this hdim).
N_BLOCK_PREF = (128, 64)
N_BLOCK_WIDE_MAX_QK_HDIM = 128

# K|V LDS slots the main loop rotates through. 3 is the minimum for the software-pipelined
# body: it reads V(tile_idx-1) from slot 0 and K(tile_idx) from slot 1 while tile_idx+1 is
# written into slot 2. Two slots would need V written into the slot this body still reads,
# which also races the carried ring head.
N_KV_PP = 3

# Softmax scores, maxima and sink logits stay in natural units. exp2 receives
# LOG2E only after subtracting the maximum, avoiding absolute-score overflow.

# Deferred oaccu rescale (FAv4, hk_mla spec §9.1.1): corr == 1 when the running max does
# not move, so keep m STALE while the row max stays within RESCALE_THRESHOLD natural
# logits of it and skip the full-width multiply. False (or threshold < 0) always rescales.
ENABLE_DEFER_RESCALE = True
RESCALE_THRESHOLD = 8.0

# Running-max seed: finite big-negative, not -inf, so a fully-masked row keeps m finite
# and softmax's (m_prev - m_new) / fma(s, .., -m) never do -inf arithmetic (NaN).
# exp2_fastmath(big_neg - real) still underflows to 0. Masked scores themselves stay -inf.
BIG_NEG = -1.0e30

# Compile-time Q/K/V loader select. False = V1 (cluster_load_async), True = V2 (TDM,
# HW OOB, far fewer address VGPRs). The two differ only in transport, so this picks a
# class pair and no call site branches on it. O is selected separately by O_VARIANT.
USE_TDM_LOADER = True

# K/V producer specialization: LO issues every K copy, HI every V copy, each wave taking
# one dense n_block/KV_PRODUCER_WARPS row band, so a half's counter tracks one operand.
KV_PRODUCER_WARPS = NUM_WAVES // 2

# LO/HI anti-phase (FA3 ping-pong). Same tile stream, same barrier count, opposite phase:
#   LO body tile_idx:  gemm(tile_idx)                 | BAR | softmax(tile_idx)
#   HI body tile_idx:  softmax(tile_idx-1) + rescale  | BAR | gemm(tile_idx)
# so one half is in the WMMA stream while the other is in the softmax VALU stream. HI
# carries s_acc instead of P, seeded to -inf so its dead leading softmax is a no-op.
# O writer variant (decoupled from USE_TDM_LOADER): "v1" swizzled LDS + buffer_store (fastest so
# far), "v2" TDM store (padding ignored -> contiguous LDS -> bank conflict, slow), "v3" padded LDS +
# global_store_async_from_lds_b128.

# LDS->VGPR ring for the fused PV+QK WMMA stream (``_pv_qk_gemm``). Holds only RING loads
# live at 4 VGPR each, num_prefetch = RING - 2*LAG in flight, instead of bursting a whole
# tile before the first wmma. Keep RING a multiple of 4 -- an odd wrap flips slot parity,
# costing a cycle on half the wmma.
PVQK_RING = 24
PVQK_LAG = 2
# Ring-head loads issued at the END of a body (under the softmax VALU) and carried across
# the back edge, instead of at the top of the body that consumes them. Clamped to
# num_prefetch; 0 restores the un-carried head. Costs 4 VGPR per carried load.
PVQK_HEAD_CARRY = 20

# NOTE: the remaining tiling constants (chunk sizes, K/V write-tile + V swizzle
# granularity) live inside fmha_buffer_managers.py — they are intrinsic to the
# managers' LDS layouts, so the kernel no longer declares them here.


# ============================================================================
# Small device helpers
# ============================================================================


# ============================================================================
# Compute stages
# ============================================================================


def _wmma(a, b, c):
    """v_wmma_f32_16x16x32_{bf16,f16} (gfx1250, wave32): C[16x16 f32] = A[16x32] @
    B[32x16] + C, with operand reuse off. ``a``/``b`` are v16 16-bit fragments, ``c`` a
    v8 f32 accumulator; returns the raw v8 f32 result, feedable straight back as ``c``.
    """
    v8f32 = fx.Vector.make_type(8, fx.Float32)
    wmma = (
        rocdl.wmma_f32_16x16x32_f16
        if a.dtype is fx.Float16
        else rocdl.wmma_f32_16x16x32_bf16
    )
    # modC defaults to WMMACModifier::none (== the old modC=0); omit it.
    return wmma(v8f32, _ir(a), _ir(b), _ir(c), reuseA=False, reuseB=False).result


def _convert_vectors(vec_lists, dtype):
    """Convert a list of lists of vectors to ``dtype``."""
    return [[v.to(dtype) for v in row] for row in vec_lists]


def _softmax(
    *,
    s_list,
    softmax_scale,
    m_prev_list,
    d_prev_list,
    lane_idx,
    n_block,
    kv_swap_delta,
    kv_pos_base=None,
    q_max_list=None,
    q_min_list=None,
    kv_len=None,
    score_valid=None,
):
    """Online-softmax update for one KV tile, for ALL num_q_tiles q-WMMA-tiles this wave owns.

    Every ``*_list`` argument and return is length num_q_tiles (= num_q_tiles_per_wave). The num_q_tiles rows are
    independent (each owns its S, running m/d and mask bounds) but share the tile's K/V,
    so processing them together lets ``_tree_reduce_multi`` interleave their max/sum trees
    and dual-issue the combines, hiding each other's permlanex16 latency. ``s_list`` is
    raw WMMA scores; scale is applied in Float32 before masking.

    Layout (from ``_pv_qk_gemm``): ``s_list[r]`` is ``num_kv_frags = n_block//WMMA_N`` v8-f32
    accumulators; this lane owns query ``q = warp*16 + l%16`` and, in tile ``kv_frag_idx``, kv rows
    ``kv_frag_idx*16 + (l//16)*8 + [0..8)``. The peer lane ``l^16`` holds the other 8-row half of
    the same q, so rows reduce locally over (kv_frag_idx, i) then across ``shuffle_xor(16)``.

    ``kv_swap_delta`` corrects the swapped half-order read: when the wave takes the tile's
    two halves in the other order, slot ``kv_frag_idx`` holds physical kv-tile ``kv_frag_idx ^ (num_kv_frags/2)``,
    so its absolute offset moves by +/- ``n_block/2``. A runtime Int32 (0 on even SIMDs)
    folded into two per-body mask bases rather than into the num_kv_frags per-slot constants.

    Masking (per element, sequence-relative ``kv_pos = kv_pos_base + (l//16)*8 + kv_frag_idx*16 +
    i``; a None bound is skipped): ``q_max_list[r]`` masks ``kv_pos > q_max`` (band upper
    edge ``q_seq + (kv_len-q_len) + window_right``, clamped to ``kv_len-1`` on the last
    tile to fold the tail); ``q_min_list[r]`` masks ``kv_pos < q_min`` (lower edge, minus
    ``window_left``); ``kv_len`` masks ``kv_pos >= kv_len`` and applies only when q_max is
    None (the standalone non-causal tail).

    Returns ``(p, m_new, d_new, corr)`` plus ``rescale_masks``. p is num_kv_frags v8 **f32** P^T =
    exp(S^T - m_new), NOT narrowed to the wmma element type -- the caller places that with
    ``_convert_vectors``. m_new is STALE (== m_prev) when that row's ballot did not fire (FAv4
    §9.1.1), with corr == 1 and d_new = corr*d_prev + rowsum(p). ``rescale_masks`` is the num_q_tiles
    raw ballots (None when deferral is compiled out), for the caller to fold into its one
    branch condition at the use site.
    """
    num_kv_frags = n_block // WMMA_N
    f32 = T.f32
    neg_inf = fx.Float32(float("-inf"))
    _defer = ENABLE_DEFER_RESCALE and RESCALE_THRESHOLD >= 0.0

    # permlanex16 selectors: identity cross-16 gather (nibbles 0..15) => lane l<->l^16.
    sel_lo, sel_hi = _raw(fx.Int32(0x76543210)), _raw(fx.Int32(0xFEDCBA98))

    def peer(v):  # cross-lane reduce partner: lane l <-> l^16 (the other kv half)
        return fx.Float32(
            rocdl.permlanex16(
                f32,
                _raw(v),
                _raw(v),
                sel_lo,
                sel_hi,
                fi=False,
                bound_control=False,
            )
        )

    kv_half_idx = lane_idx // fx.Int32(
        WMMA_M
    )  # 0/1: which 8-row kv half this lane owns

    # Mask base: swapped reads move the low num_kv_frags/2 slots up by n_block/2 and the high slots
    # down, so one base per half absorbs the whole correction and the per-slot term stays
    # the compile-time kv_frag_idx*WMMA_N + i.
    if kv_pos_base is not None:
        _kv_pos_half_base = kv_pos_base + kv_half_idx * fx.Int32(8)
        _kv_pos_halves = [
            _kv_pos_half_base + kv_swap_delta,
            _kv_pos_half_base - kv_swap_delta,
        ]

    num_q_tiles = len(s_list)
    q_max_list = q_max_list if q_max_list is not None else [None] * num_q_tiles
    q_min_list = q_min_list if q_min_list is not None else [None] * num_q_tiles

    # ---- Pass 1: masked S, flattened (kv_frag_idx, i) order. Built for every row first so the
    # max-trees below emit INTERLEAVED. ----
    s_masked_list = []
    for r in range(num_q_tiles):
        s = s_list[r]
        q_max, q_min = q_max_list[r], q_min_list[r]
        s_masked = []
        for kv_frag_idx in range(num_kv_frags):
            svec = fx.Vector(_ir(s[kv_frag_idx]))
            for i in range(8):
                sval = fx.Float32(svec[i]) * softmax_scale
                if score_valid is not None:
                    # HI's first pipeline half has no QK tile. Mask that
                    # state after scaling, including scale zero or negative.
                    sval = score_valid.select(sval, neg_inf)
                if q_max is not None or q_min is not None or kv_len is not None:
                    kv_pos = _kv_pos_halves[
                        kv_frag_idx >= num_kv_frags // 2
                    ] + fx.Int32(kv_frag_idx * WMMA_N + i)
                    if q_max is not None:
                        ubound = (
                            q_max
                            if kv_len is None
                            else fx.min(q_max, kv_len - fx.Int32(1))
                        )
                        sval = (kv_pos > ubound).select(neg_inf, sval)
                    if q_min is not None:
                        sval = (kv_pos < q_min).select(neg_inf, sval)
                    if kv_len is not None and q_max is None:
                        sval = (kv_pos >= kv_len).select(neg_inf, sval)
                s_masked.append(sval)
        s_masked_list.append(s_masked)

    # ---- Row max: balanced max-trees, interleaved across rows. ----
    max3 = lambda a, b, c: fmax_fastmath(fmax_fastmath(a, b), c)
    local_max_list = _tree_reduce_multi(s_masked_list, max3, fmax_fastmath)

    # ---- Per row: peer reduce + deferred-rescale decision + corr. ----
    m_new_list, corr_list = [], []
    rescale_masks = None if not _defer else []
    for r in range(num_q_tiles):
        m_prev, q_min = m_prev_list[r], q_min_list[r]
        row_max = fmax_fastmath(local_max_list[r], peer(local_max_list[r]))
        first_valid = (d_prev_list[r] == fx.Float32(0.0)) & (row_max > neg_inf)
        # BIG_NEG protects empty rows, but must not bound a real negative
        # logit: the first visible tile adopts its own max at any finite scale.
        m_full = first_valid.select(row_max, fmax_fastmath(m_prev, row_max))

        # Deferred oaccu rescale: keep m STALE while the running max barely moves, so the
        # caller SKIPS the wide `o_acc *= corr`. The ballot promotes the test to
        # wave-uniform for that branch. `>` lowers to ordered OGT, so a fully-masked
        # lane's -inf - -inf = NaN compares false and never forces a rescale.
        if _defer:
            need = first_valid | (
                fsub_fastmath(row_max, m_prev) > fx.Float32(RESCALE_THRESHOLD)
            )
            # Select on the per-lane `need`, not the ballot: every lane owns its own q row
            # (the l<->l^16 pair agrees after the peer reduce), so staleness is per-lane
            # and the ballot is only the caller's branch condition. That leaves the branch
            # as the compare's only other consumer, so the fold sinks to the s_cbranch
            # instead of sitting between the max tree and the exp chain.
            m_new = need.select(m_full, m_prev)
            rescale_masks.append(fx.Int32(rocdl.ballot(fx.Int32.ir_type, need)))
        else:
            m_new = m_full

        # Natural-unit differences are formed before LOG2E, so a large finite
        # score never overflows merely from converting its absolute max.
        correction = exp2_fastmath(fsub_fastmath(m_prev, m_new) * fx.Float32(LOG2E))
        correction = (m_prev == m_new).select(fx.Float32(1.0), correction)
        corr = first_valid.select(fx.Float32(0.0), correction)
        m_new_list.append(m_new)
        corr_list.append(corr)

    # ---- Pass 2: p = exp2_fastmath(S - m_new), every row's subs before any exp. The subs pair
    # into v_dual_sub_f32 against their row's shared m_new, and the exp run stays pure
    # TRANS -- the coexecution hazard is TRANS followed by non-TRANS VALU, so an
    # uninterrupted run needs none of the v_nop padding an interleaved one does. ----
    # Raw subf, no ninf fast-math: masked s is -inf and must stay -inf.
    diff_list = [
        [
            fx.Float32(arith.subf(_raw(sv), _raw(m_new_list[r]))) * fx.Float32(LOG2E)
            for sv in s_masked_list[r]
        ]
        for r in range(num_q_tiles)
    ]
    p_flat_list = [[exp2_fastmath(d) for d in diff] for diff in diff_list]
    p_list = [
        [
            fx.Vector.from_elements(
                p_flat[kv_frag_idx * 8 : (kv_frag_idx + 1) * 8], fx.Float32
            )
            for kv_frag_idx in range(num_kv_frags)
        ]
        for p_flat in p_flat_list
    ]

    # ---- Row sum: interleaved balanced sum-trees. fadd_t drops reassoc so LLVM's
    # Reassociate does not re-linearize the tree into a serial chain. ----
    add3 = lambda a, b, c: fadd_no_reassoc(fadd_no_reassoc(a, b), c)
    local_sum_list = _tree_reduce_multi(p_flat_list, add3, fadd_no_reassoc)

    d_new_list = []
    for r in range(num_q_tiles):
        d_new_list.append(
            fadd_fastmath(
                fmul_fastmath(corr_list[r], d_prev_list[r]),
                fadd_fastmath(local_sum_list[r], peer(local_sum_list[r])),
            )
        )
    return p_list, m_new_list, d_new_list, corr_list, rescale_masks


def _pv_qk_gemm(
    *,
    v_emit,
    k_emit,
    p_list,
    q_frags_list,
    v_hdim,
    n_block,
    warp_type,
    o_acc_list=None,
    head=None,
    ring=PVQK_RING,
    ring_lag=PVQK_LAG,
    vld_per_frag=2,
    phase="pvqk",
    tap=None,
):
    """GEMM2(u-1) then GEMM1(u) driven by ONE ring over the concatenated V-then-K
    fragment streams, for all num_q_tiles q-WMMA-tiles this wave owns.

    V and K are shared across the q-tiles, so each fragment is shuffled once and fed into
    num_q_tiles independent WMMA chains. Consumption stays strictly sequential -- a full PV pass
    then a full QK pass -- so P dies before the first QK wmma and the two accumulator sets
    are never co-live. What the single ring buys is the refill window: the K loads for
    QK(u) issue ~NP/2 fragments before the transition, while PV's wmma stream still runs.

    GEMM2, O^T = V^T @ P^T, D[M=d, N=q]: **A = V^T** (src_a, transpose-loaded via
    ds_load_tr16_b128, two V-tiles (kv, kv+16) shuffled) and **B = P^T** (src_b, two
    softmax tiles p[2*k_tile_idx], p[2*k_tile_idx+1]). Contracts kv in ``num_contract_tiles = n_block//WMMA_K`` tiles and
    produces ``d_tiles = v_hdim//WMMA_M`` d-tiles on the M axis. Lane ``l`` element ``si``
    of tile ``d_tile_idx`` holds O[q = l%16, d = d_tile_idx*WMMA_M + (l//16)*8 + si] -- the OManager
    fragment layout.

    GEMM1, S^T = K @ Q^T: **K = A-operand**, **Q = B-operand**. Contracts d in
    ``num_k_tiles = qk_hdim//WMMA_K`` tiles and produces ``num_kv_frags = n_block//WMMA_N`` kv-tiles. Lane
    ``l`` element ``si`` holds S^T[kv = kv_tile*WMMA_N + (l//16)*8 + si, q = l%16] (kv on
    the C-row / M axis, q on the C-col / N axis; GPU-verified). Each K fragment is the two
    16-col halves of a d-tile shuffled into a v16 matching the Q frag layout.

    ``p_list``/``q_frags_list``/``o_acc_list`` are length-num_q_tiles lists: per q-tile its bf16 P^T
    B-operands, its num_k_tiles v16-bf16 Q fragments, and (or None) its running ``d_tiles`` v8-f32
    O accumulator, already rescaled by ``corr``, which PV accumulates onto online.
    ``v_emit(j)``/``k_emit(j)`` emit the j-th V transpose-load / K ds_load of the resident
    block in flat ``(d_tile_idx, k_tile_idx, half)`` and ``(kv, d_tile_idx, half)`` order; ``_ring_drive`` calls
    them on demand. ``head`` adopts the NP-deep prefetch the caller issued before softmax,
    so that latency still hides under the softmax VALU.

    Returns ``(out_list, s_acc_list)``: the updated O accumulators, and per q-tile num_kv_frags
    v8-f32 S^T accumulators.
    """
    num_q_tiles = len(p_list)
    d_tiles = v_hdim // WMMA_M
    # Contraction depth follows the V load width: each tile is one WMMA's worth of kv,
    # vld_per_frag transpose loads of 16 rows each (32 kv at 16-bit, 64 at 8-bit).
    num_contract_tiles = n_block // (vld_per_frag * WMMA_N)
    num_kv_frags = n_block // WMMA_N
    num_k_tiles = len(q_frags_list[0])
    # softmax tiles per PV B operand: one per 16 kv rows of the contraction
    num_p_parts = num_kv_frags // num_contract_tiles

    # ``phase`` drops one half of the stream when the caller knows it is dead (the
    # single-KV-tile core runs QK and PV as separate passes around softmax).
    do_pv = phase != "qk"
    do_qk = phase != "pv"
    num_v_frags = d_tiles * num_contract_tiles if do_pv else 0
    num_k_frags = num_kv_frags * num_k_tiles if do_qk else 0
    num_vld = vld_per_frag * num_v_frags

    out_list = [[None] * d_tiles for _ in range(num_q_tiles)]
    if not do_pv:
        out_list = [list(row) for row in o_acc_list]
    s_acc_list = [[None] * num_kv_frags for _ in range(num_q_tiles)]
    p_frags = (
        {}
    )  # (q_tile_idx, k_tile_idx) -> B operand, handed to _ring_drive on its last fragment

    def emit(j):
        return v_emit(j) if j < num_vld else k_emit(j - num_vld)

    def consume(i, *parts):
        if i < num_v_frags:
            d_tile_idx, k_tile_idx = divmod(i, num_contract_tiles)
            v_frag = _concat(parts)
            for q_tile_idx in range(num_q_tiles):
                acc = out_list[q_tile_idx][d_tile_idx]
                if acc is None:
                    acc = (
                        o_acc_list[q_tile_idx][d_tile_idx]
                        if o_acc_list is not None
                        else fx.full(8, 0.0, fx.Float32)
                    )
                p = p_list[q_tile_idx]
                p_frag = _concat(
                    [p[num_p_parts * k_tile_idx + t] for t in range(num_p_parts)]
                )
                p_frags[(q_tile_idx, k_tile_idx)] = p_frag
                out_list[q_tile_idx][d_tile_idx] = _wmma(v_frag, p_frag, acc)
                rocdl.sched_barrier(0)
            return
        kv, d_tile_idx = divmod(i - num_v_frags, num_k_tiles)
        k_frag = _concat(parts)
        for q_tile_idx in range(num_q_tiles):
            acc = (
                s_acc_list[q_tile_idx][kv]
                if d_tile_idx > 0
                else fx.full(8, 0.0, fx.Float32)
            )
            s_acc_list[q_tile_idx][kv] = _wmma(
                k_frag, q_frags_list[q_tile_idx][d_tile_idx], acc
            )
            rocdl.sched_barrier(0)

    def dies(i):
        # The PV half's B operands die on the final d-tile row, which is where the ring is
        # already refilling for QK. Release them through the ring so the refill sees one
        # WAR distance, not two.
        if i >= num_v_frags:
            return ()
        d_tile_idx, k_tile_idx = divmod(i, num_contract_tiles)
        if d_tile_idx != d_tiles - 1:
            return ()
        return [
            p_frags.pop((q_tile_idx, k_tile_idx)) for q_tile_idx in range(num_q_tiles)
        ]

    # Raise wave priority for the whole WMMA stream: under anti-phase the other half is
    # in its softmax VALU here, and the gemm half must win issue arbitration.
    rocdl.s_setprio(2)
    _ring_drive(
        widths=[vld_per_frag] * num_v_frags + [2] * num_k_frags,
        emit=emit,
        consume=consume,
        ring=ring,
        ring_lag=ring_lag,
        head=head,
        dies=dies,
        tap=tap,
    )
    rocdl.s_setprio(0 if warp_type.is_lo else 1)
    return out_list, s_acc_list


# ============================================================================
# Shared, layout-agnostic compute core
# ============================================================================


# Keys ``_attention_prologue`` shares with the compute cores' kwarg dict.
_PROLOGUE_KEYS = (
    "qk_hdim",
    "v_hdim",
    "n_block",
    "mask_left",
    "mask_right",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "m_tile_idx",
    "ptr_Q",
    "ptr_K",
    "ptr_V",
    "softmax_scale",
    "stride_q_seq",
    "stride_k_seq",
    "stride_v_seq",
    "stride_q_head",
    "stride_k_head",
    "stride_v_head",
    "q_start",
    "q_len",
    "kv_start",
    "kv_len",
    "window_left",
    "window_right",
    "elem_dtype",
)


def _build_managers(
    *,
    qk_hdim,
    v_hdim,
    n_block,
    gqa_ratio,
    num_q_tiles_per_wave,
    elem_dtype,
):
    """The Q/K/V staging managers both cores use; USE_TDM_LOADER picks the transport.

    Pure object construction -- no IR is emitted until a manager method is called, so
    sharing this between the cores cannot move the generated code.
    """
    if USE_TDM_LOADER:
        return (
            QManagerV2(
                qk_hdim=qk_hdim,
                gqa_ratio=gqa_ratio,
                num_waves=NUM_WAVES,
                q_tiles_per_wave=num_q_tiles_per_wave,
                elem_dtype=elem_dtype,
            ),
            KManagerV2(
                qk_hdim=qk_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
            VManagerV2(
                v_hdim=v_hdim,
                n_block=n_block,
                elem_dtype=elem_dtype,
            ),
        )
    return (
        QManagerV1(
            qk_hdim=qk_hdim,
            gqa_ratio=gqa_ratio,
            num_waves=NUM_WAVES,
            q_tiles_per_wave=num_q_tiles_per_wave,
            elem_dtype=elem_dtype,
        ),
        KManagerV1(
            qk_hdim=qk_hdim,
            n_block=n_block,
            elem_dtype=elem_dtype,
        ),
        VManagerV1(
            v_hdim=v_hdim,
            n_block=n_block,
            elem_dtype=elem_dtype,
        ),
    )


def _load_visible_v(
    v_mgr, bases, j, row0, visible_lo, visible_hi, swap_delta, lane_idx, *,
    aligned_causal=False,
):
    """Zero keys invisible to every valid query in this workgroup before PV.

    Apply this to both transports: neither a clamped global load nor a partially
    out-of-bounds TDM copy is the source of truth for these register values.
    """
    value = v_mgr.load_one_to_reg(bases, j)
    # Each transpose load returns one column's eight consecutive KV rows. j's
    # contraction/half axes are the fast axes; odd waves exchange the LDS splits.
    kv_frag = j % (v_mgr.n_block // WMMA_M)
    first = fx.Int32(kv_frag * WMMA_M) + (lane_idx // fx.Int32(WMMA_M)) * fx.Int32(8)
    if aligned_causal:
        # The visible prefix ends at a multiple of 32, and both the 8-row
        # fragment and the possible 32-row split swap preserve that alignment.
        row = row0 + (first + swap_delta) % fx.Int32(v_mgr.n_block)
        return (row < visible_hi).select(value, fx.full(8, 0.0, v_mgr.elem_dtype))
    elements = []
    for i in range(8):
        row = row0 + (first + fx.Int32(i) + swap_delta) % fx.Int32(v_mgr.n_block)
        elements.append(
            ((row >= visible_lo) & (row < visible_hi)).select(
                value[i], v_mgr.elem_dtype(0.0)
            )
        )
    return fx.Vector.from_elements(elements, v_mgr.elem_dtype)


def _attention_prologue(
    *,
    qk_hdim,
    v_hdim,
    n_block,
    mask_left,
    mask_right,
    gqa_ratio,
    num_q_tiles_per_wave,
    m_tile_idx,
    ptr_Q,
    ptr_K,
    ptr_V,
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    q_start,
    q_len,
    kv_start,
    kv_len,
    window_left,
    window_right,
    elem_dtype,
    warp_idx,  # runtime fx.Int32 wave index
    lds_base,  # LDS base (fx.Int32), allocated once by the caller (_alloc_lds)
    aligned_causal=False,
):
    """Everything both halves do before the first body, traced once per build.

    The halves differ in four things only: which band they copy (LO K, HI V), which
    slot their second copy fills, how many copies fit in Q's global-load shadow, and
    HI's resting priority. All four ride two runtime warp-type branches here, both
    inside Q's global load; everything else -- the managers, the LDS map, Q's own
    load, and this WG's KV span -- is identical and reaches the binary once.
    """
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave, m_tile_idx
    )

    # Q stays unscaled; _softmax applies the runtime scale in Float32.
    _q_scale = None

    # K/V staging: N_KV_PP slots of 2 LDS_CHUNK_BYTES chunks each, every tile split 2-way
    # along n_block into chunks 6 apart (different 64 KB segments). Q time-shares slot 1's
    # chunks, O the two slots the loop has finished with -- see the 12-chunk map up top.
    q_mgr, k_mgr, v_mgr = _build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles_per_wave,
        elem_dtype=elem_dtype,
    )
    k_blk_bytes = k_mgr.get_lds_size_in_byte()
    v_blk_bytes = v_mgr.get_lds_size_in_byte()
    assert k_blk_bytes % KV_LDS_SPLITS == 0 and v_blk_bytes % KV_LDS_SPLITS == 0
    # Chunk stride between a tile's two n_block halves (K[slot_idx][0] -> K[slot_idx][1]) and between
    # consecutive slots. Slot slot_idx occupies chunks 2pp, 2pp+1 low and 2pp+6, 2pp+7 high.
    _SPLIT_STRIDE = 6 * LDS_CHUNK_BYTES  # 156 KB
    slot_bytes = 2 * LDS_CHUNK_BYTES  # 52 KB: one slot's K|V pair in one half
    for _label, _bytes in (("K", k_blk_bytes), ("V", v_blk_bytes)):
        assert _bytes // KV_LDS_SPLITS <= LDS_CHUNK_BYTES, (
            f"{_label} split {_bytes // KV_LDS_SPLITS}B exceeds the {LDS_CHUNK_BYTES}B chunk "
            f"(qk_hdim={qk_hdim}, v_hdim={v_hdim}, n_block={n_block})"
        )
    assert 2 * N_KV_PP * slot_bytes <= get_lds_capacity_bytes(
        "gfx1250"
    ), "12-chunk K|V layout over LDS capacity"

    def _k_lds_buf(
        slot_idx,
    ):  # slot ``pp``'s low-half base == K[slot_idx][0] (int or fx.Int32; folds when const)
        if isinstance(slot_idx, int):
            slot_idx = fx.Int32(slot_idx)
        return lds_base + slot_idx * fx.Int32(slot_bytes)

    def _v_lds_buf(slot_idx):  # V[slot_idx][0] == the slot base one chunk in
        return _k_lds_buf(slot_idx) + fx.Int32(LDS_CHUNK_BYTES)

    # Logical slot -> physical chunk pair. Q covers all of physical slot 1 and the low
    # 17 KB of slot 2's K chunks, so physical slot 0 is the only Q-disjoint one; putting
    # the first tile (logical slot 1) there lets the prologue issue it before Q is read.
    _PHYSICAL_SLOT = [2, 0, 1]

    def _k_bufs_at(
        slot,
    ):  # K[.][0], K[.][1] of the slot whose low-half base is ``slot``
        return [slot, slot + fx.Int32(_SPLIT_STRIDE)]

    def _v_bufs_at(slot):
        v_start_desc = slot + fx.Int32(LDS_CHUNK_BYTES)
        return [v_start_desc, v_start_desc + fx.Int32(_SPLIT_STRIDE)]

    # READ side only -- the producer keeps writing split s to chunk s. Odd SIMDs take the
    # two bases in the other order, so the parities are never in the same 64 KB segment
    # set at the same point of a gemm. _split_bufs runs only in the prologue and its
    # results are carried as ds pointers, so this costs a few adds and nothing in-loop.
    assert KV_LDS_SPLITS == 2, "parity order needs a 2-way split"
    _is_odd_warp = warp_idx & fx.Int32(1)
    _read_order_lo = _is_odd_warp * fx.Int32(_SPLIT_STRIDE)
    _read_order = [_read_order_lo, fx.Int32(_SPLIT_STRIDE) - _read_order_lo]
    # Slot kv_frag_idx then holds physical kv-tile kv_frag_idx ^ (num_kv_frags/2); the mask is the only consumer
    # of the absolute index, and it takes the correction as +/- this delta.
    _kv_swap_delta = _is_odd_warp * fx.Int32(n_block // 2)

    def _split_bufs(b):
        return [b + o for o in _read_order]

    def _k_lds_bufs(slot_idx):
        return _split_bufs(_k_lds_buf(slot_idx))

    def _v_lds_bufs(slot_idx):
        return _split_bufs(_v_lds_buf(slot_idx))

    # ---- Q and O own no LDS: both time-share KV chunks in LDS_QO_BYTES per-wave slices.
    # Q sits in the K[1][0] / K[1][1] chunk pairs (52 KB and 208 KB, 4 waves x 17 KB each);
    # it is drained into VGPR and dead before the prologue issues a tile into slot 1 or 2
    # (s_wait_dscnt + barrier below). Wave w -> chunk B iff (w&1) ^ ((w>>2)&1), so the two
    # waves sharing a SIMD (w and w+4) always land in different chunks. ----
    for _label, _bytes in (("Q", q_mgr.warp_lds_size_in_byte()),):
        assert (
            _bytes <= LDS_QO_BYTES
        ), f"{_label} per-wave {_bytes}B over the {LDS_QO_BYTES}B slice"
    _q_chunk_sel = (warp_idx & fx.Int32(1)) ^ ((warp_idx >> fx.Int32(2)) & fx.Int32(1))
    q_lds_warp = (
        _k_lds_buf(1)
        + _q_chunk_sel * fx.Int32(_SPLIT_STRIDE)
        + (warp_idx >> fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
    )

    q_mgr.load_q_to_vgpr_part1(
        ptr_Q=ptr_Q,
        stride_q_seq=stride_q_seq,
        stride_q_head=stride_q_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        block_x=m_tile_idx,
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        ptr_lds_warp=q_lds_warp,
    )

    # ---- This WG's KV tiles span relative kv [start_tile_idx*n_block, kv_len_wg); mask_left
    # moves start_tile_idx past whole tiles before the WG's min query's band start. The
    # defensive min() keeps start_tile_idx a valid buffer index even for an over-launched WG
    # whose whole band is empty (its per-element masks zero the work anyway).
    if aligned_causal:
        # GQA4 packs four Q heads per token: each CTA covers 32 positions.
        # Equal Q/K lengths in whole query tiles keep the clipped prefix
        # 32-aligned; the last N64 tile is then either half or fully visible.
        assert qk_hdim == v_hdim == 256 and gqa_ratio == 4
        assert n_block == 64 and num_q_tiles_per_wave == 1 and not mask_left and mask_right
        start_tile_idx = causal_off = v_visible_lo = fx.Int32(0)
        v_visible_hi = fx.min((m_tile_idx + fx.Int32(1)) * fx.Int32(32), kv_len)
        last_tile_idx = (v_visible_hi - fx.Int32(1)) // fx.Int32(n_block)
        num_tiles = last_tile_idx + fx.Int32(1)
        tail_valid = v_visible_hi - last_tile_idx * fx.Int32(n_block)
    else:
        m_tile_idx, causal_off, kv_len_wg, num_tiles = _wg_kv_span(
            n_block=n_block,
            mask_right=mask_right,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles_per_wave,
            q_len=q_len,
            kv_len=kv_len,
            window_right=window_right,
            m_tile_idx=m_tile_idx,
        )
        v_visible_lo, v_visible_hi = _wg_visible_kv_span(
            mask_left=mask_left,
            mask_right=mask_right,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles_per_wave,
            m_tile_idx=m_tile_idx,
            q_len=q_len,
            kv_len=kv_len,
            window_left=window_left,
            window_right=window_right,
        )
        last_tile_idx = num_tiles - fx.Int32(1)  # always carries the kv_len tail
        if mask_left:
            wg_min_seq = (m_tile_idx * fx.Int32(BLOCK_M)) // fx.Int32(gqa_ratio)
            kv_lo = fx.max(wg_min_seq + causal_off - window_left, fx.Int32(0))
            start_tile_idx = kv_lo // fx.Int32(n_block)
            start_tile_idx = fx.min(start_tile_idx, last_tile_idx)
        else:
            start_tile_idx = fx.Int32(0)
        tail_valid = kv_len_wg - last_tile_idx * fx.Int32(n_block)

    def _tile_row0(t):  # clamped to the last tile, never guarded off the end
        return fx.min(t, last_tile_idx) * fx.Int32(n_block)

    # How many rows of tile t are in-bounds: n_block for every tile but the last, whose
    # tail is loop-invariant. Tiles past last_tile_idx read as the last one, matching
    # _tile_row0's clamp. A scalar select keeps this out of the VALU -- the min/max form
    # folds to v_med3_i32, which has no scalar counterpart, so a uniform value would go
    # out to a VGPR and come back through v_readfirstlane_b32 on every body.
    def _kv_valid(t):
        return (t < last_tile_idx).select(fx.Int32(n_block), tail_valid)

    # ---- Prologue. All K/V address arithmetic is pure (no memory op until
    # ``.async_load()``), so it is hoisted into the Q global-load shadow and the copies
    # themselves issue last, leaving nothing between them and the prologue barrier.
    #
    # Slot rotation is local to this WG's tile stream, so start_tile_idx never enters the
    # placement. Body tile_idx reads K from slot 1 and V from slot 0, so the first body needs tile
    # start_tile_idx's K AND V in slot 1 (K for QK(start_tile_idx), V for the next body's PV) and
    # only zero data in slot 0's V region -- its PV is the dead leading one, p == 0,
    # and even a visible NaN/Inf from start_tile_idx would poison that filler.
    start_row0 = start_tile_idx * fx.Int32(n_block)
    # This wave's slot among its half's producers; it owns one dense
    # n_block/KV_PRODUCER_WARPS row band and copies it alone.
    _producer_warp = warp_idx % fx.Int32(KV_PRODUCER_WARPS)
    _kv_ctx = ProducerCtx(
        producer_warp=_producer_warp,
        num_producer_warps=KV_PRODUCER_WARPS,
        lane_idx=lane_idx,
    )

    _kv_policy = _ContiguousKVPolicy(
        tile_row0=_tile_row0, kv_valid=_kv_valid, row_base=kv_start
    )

    def _k_desc(slot, row0, valid, page_indices=None):
        """Pure K descriptor; the manager issues its TDM copy later."""
        return k_mgr.load_descriptor(
            ptr_lds=_k_bufs_at(slot),
            ptr_src=ptr_K,
            stride_seq=stride_k_seq,
            stride_head=stride_k_head,
            head=kv_head,
            row0=_kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            **_kv_policy.desc_kwargs(page_indices),
        )

    def _v_desc(slot, row0, valid, page_indices=None):
        return v_mgr.load_descriptor(
            ptr_lds=_v_bufs_at(slot),
            ptr_src=ptr_V,
            stride_seq=stride_v_seq,
            stride_head=stride_v_head,
            head=kv_head,
            row0=_kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            **_kv_policy.desc_kwargs(page_indices),
        )

    # LO copies K and HI copies V of tile start into slot 1. Both descriptors are
    # pure address math; only their ``.async_load()``s go under the warp-type branch.
    # Slot 0's dead leading PV filler is zeroed separately below.
    _start_valid = _kv_valid(start_tile_idx)
    _start_pages = _kv_policy.indices_for(start_tile_idx)
    k_start_desc = _k_desc(
        _k_lds_buf(_PHYSICAL_SLOT[1]), start_row0, _start_valid, _start_pages
    )
    v_start_desc = _v_desc(
        _k_lds_buf(_PHYSICAL_SLOT[1]), start_row0, _start_valid, _start_pages
    )

    # Per-half counter usage, off the descriptors' declared counts. A counter this half
    # never touches gets -1 ("do not wait on it"), NOT 0.
    kv_counts = {
        WarpType.LO: (k_start_desc.tensorcnt or -1, k_start_desc.asynccnt or -1),
        WarpType.HI: (v_start_desc.tensorcnt or -1, v_start_desc.asynccnt or -1),
    }
    _drains = {w: _kv_drain_depths(*c) for w, c in kv_counts.items()}
    # Fully-drained depths name only WHICH counters are live, and both bands live on the
    # same one, so one prologue fence serves both halves.
    assert _drains[WarpType.LO] == _drains[WarpType.HI], "prologue fence is per-WG"
    _kv_drain = _drains[WarpType.LO]

    # Under V2 no prologue copy lands on Q's chunks, so all go out before Q is read and
    # overlap its latency. Under V1 Q's own stage shares asynccnt and part2 waits a depth
    # counted over Q's loads alone, so every copy must go after part2.
    if USE_TDM_LOADER:
        _early = {
            WarpType.LO: [k_start_desc],
            WarpType.HI: [v_start_desc],
        }
        _late = {WarpType.LO: [], WarpType.HI: []}
    else:
        _early = {WarpType.LO: [], WarpType.HI: []}
        _late = {WarpType.LO: [k_start_desc], WarpType.HI: [v_start_desc]}

    # Body start reads V(start-1) from logical slot 0 against a zero P. Zero the slot
    # rather than refetching V(start) into it: stale LDS can decode to NaN, and 0*NaN is
    # NaN. Sits in Q's global-load shadow, between its part1 and part2.
    _zero_slot(
        _v_lds_buf(_PHYSICAL_SLOT[0]),
        v_blk_bytes,
        KV_LDS_SPLITS,
        _SPLIT_STRIDE,
        warp_idx * fx.Int32(WAVE_SIZE) + lane_idx,
    )

    _is_lo = warp_idx < fx.Int32(NUM_WAVES // 2)
    if USE_TDM_LOADER:
        # The halves issue different numbers of copies here, so the drain immediate is
        # per-half and rides the same branch. Both sit inside Q's global load.
        @flyc.jit
        def _issue_early(is_lo):
            if is_lo:
                for _desc in _early[WarpType.LO]:
                    _desc.async_load()
                tdm_ops.tensor_wait(sum(d.tensorcnt for d in _early[WarpType.LO]))
            else:
                for _desc in _early[WarpType.HI]:
                    _desc.async_load()
                tdm_ops.tensor_wait(sum(d.tensorcnt for d in _early[WarpType.HI]))

        _issue_early(_is_lo)
    q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)

    @flyc.jit
    def _issue_late(is_lo):
        if is_lo:
            for _desc in _late[WarpType.LO]:
                _desc.async_load()
        else:
            rocdl.s_setprio(1)
            for _desc in _late[WarpType.HI]:
                _desc.async_load()

    _issue_late(_is_lo)
    rocdl.sched_barrier(0)
    _copy_fence(*_kv_drain)

    return {
        "lane_idx": lane_idx,
        "kv_head": kv_head,
        "q_head_idx": q_head_idx,
        "seq_idx": seq_idx,
        "k_mgr": k_mgr,
        "v_mgr": v_mgr,
        "kv_ctx": _kv_ctx,
        "k_lds_buf": _k_lds_buf,
        "k_bufs_at": _k_bufs_at,
        "v_bufs_at": _v_bufs_at,
        "k_lds_bufs": _k_lds_bufs,
        "v_lds_bufs": _v_lds_bufs,
        "kv_swap_delta": _kv_swap_delta,
        "split_stride": _SPLIT_STRIDE,
        "physical_slot": _PHYSICAL_SLOT,
        "m_tile_idx": m_tile_idx,
        "causal_off": causal_off,
        "num_tiles": num_tiles,
        "last_tile_idx": last_tile_idx,
        "start_tile_idx": start_tile_idx,
        "v_visible_lo": v_visible_lo,
        "v_visible_hi": v_visible_hi,
        "kv_policy": _kv_policy,
        "kv_counts": kv_counts,
        "kv_drain": _kv_drain,
        "q_frags": q_frags,
    }


schedule_bank.initialized = False
schedule_bank.func = None


# Ring fragment that issues TDM copy k. A fragment is one refill (2 ds_load) plus the
# wmma it feeds, so copies 0..2 land one per fragment and the last one trails further
# back, where the stream has no issue of its own left to overlap.
_TDM_TAP_FRAG = (0, 1, 2, 6)


# sched_group_barrier masks. TDM sets TENSOR_CNT, which puts it in LDSDMA and NOT in
# DS_READ, so it stays separable from ds_load_tr16.
_SG_VALU, _SG_TDM = 0x002, 0x800
# VALU run to place between consecutive TDM issues in the lagging half's softmax.
_SG_HI_VALU_GAPS = (8, 8, 40)


def _hi_tdm_pipeline(tensorcnt):
    """Ask the scheduler to thread the lagging half's TDM issues through softmax's max
    tree instead of leaving them clumped ahead of it. Advisory, unlike the leading half's
    tap -- softmax has no hand-computed wait depth riding on the order here."""
    if tensorcnt < 2:
        # One group is not inert: any SCHED_GROUP_BARRIER hands the region to IGroupLP,
        # which then schedules it bottom-up and reorders everything for no gain.
        return []
    groups = []
    for k in range(tensorcnt):
        groups.append((_SG_TDM, 1))
        if k < tensorcnt - 1:
            groups.append(
                (_SG_VALU, _SG_HI_VALU_GAPS[min(k, len(_SG_HI_VALU_GAPS) - 1)])
            )
    return groups


def _tdm_tap(desc):
    """How this descriptor should issue: ``(tap, issue_now)``, exactly one of them set.

    ``tap`` spreads the copies across the ring per _TDM_TAP_FRAG, so a multi-issue batch
    runs through the stream instead of clumping ahead of it; placement is by source
    order, so the scheduler is not involved. A lone copy gets ``issue_now`` instead --
    moving it past the gemm's s_setprio costs +0.3..+0.6% on the configs that have one.
    """
    if desc.tensorcnt < 2:
        return None, desc.async_load
    assert desc.tensorcnt <= len(
        _TDM_TAP_FRAG
    ), f"{desc.tensorcnt} TDM copies but only {len(_TDM_TAP_FRAG)} tap slots"
    at = {_TDM_TAP_FRAG[k]: k for k in range(desc.tensorcnt)}

    def tap(i):
        if i in at:
            desc.async_load_one(at[i])

    return tap, None


def _attention_core_multi_kv_tiles(
    *,
    qk_hdim,
    v_hdim,
    n_block,  # compile-time KV block width (columns of one QK GEMM tile)
    mask_left,  # compile-time: bound the left band edge (finite window_left)
    mask_right,  # compile-time: bound the right band edge (causal or finite window_right)
    return_lse,
    has_sink,  # compile-time: fold a per-head sink logit into the softmax denom
    gqa_ratio,  # compile-time GQA group size = nheads_q // nheads_kv
    num_q_tiles_per_wave,  # compile-time q-WMMA tiles per wave; BLOCK_M = 16*this*8
    m_tile_idx,
    ptr_O,
    ptr_Q,
    ptr_K,
    ptr_V,
    ptr_LSE,
    ptr_sink,
    sink_stride,  # [nheads_q] fp32 per-head sink logits; read only when has_sink
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_o_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_o_head,
    # LSE addressing (element strides + per-batch bound), resolved by the caller.
    # Only consumed when return_lse; the caller may pass anything otherwise.
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,  # first element offset of this batch's LSE slab
    lse_num_records_bytes,  # buffer-resource bound (below the 0x7FFFFFFF drop)
    # Per-batch token ranges (fx.Int32), resolved by the caller:
    q_start,  # first Q token index of this batch in the global tensor
    q_len,  # valid Q tokens in this batch
    kv_start,  # first K/V token index of this batch
    kv_len,  # valid K/V tokens in this batch
    # Sliding-window bounds (runtime fx.Int32, >= 0). window_left read only when
    # mask_left, window_right only when mask_right. Causal == mask_right, window_right=0.
    window_left,
    window_right,
    warp_idx,  # runtime fx.Int32 wave index
    warp_type,  # compile-time WarpType (LO/HI x SIMD parity)
    lds_base,  # LDS base (fx.Int32), allocated once by the caller (_alloc_lds)
    prologue,  # dict from _attention_prologue: managers, LDS map, KV span, Q fragments
    elem_dtype,  # compile-time fx.BFloat16 / fx.Float16 for Q/K/V/P/O fragments
    aligned_causal=False,
    ring_head_carry=None,
):
    """Layout-agnostic m32x8 compute, shared by the THD and BSHD kernel entries.

    Takes over from ``_attention_prologue`` (Q already in VGPR, the first tiles already
    in flight) and hands ``_attention_epilogue`` the finished softmax/O state. The caller
    dispatches on runtime ``warp_type``, tracing this body once per compile-time value;
    the two instantiations differ only in their main-loop phase ordering (LO drives the
    K load, HI shadows it), which is why only this middle part is duplicated.
    """
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    lane_idx = prologue["lane_idx"]
    kv_head = prologue["kv_head"]
    q_head_idx = prologue["q_head_idx"]
    seq_idx = prologue["seq_idx"]
    k_mgr = prologue["k_mgr"]
    v_mgr = prologue["v_mgr"]
    _kv_ctx = prologue["kv_ctx"]
    _k_lds_buf = prologue["k_lds_buf"]
    _k_bufs_at = prologue["k_bufs_at"]
    _v_bufs_at = prologue["v_bufs_at"]
    _k_lds_bufs = prologue["k_lds_bufs"]
    _v_lds_bufs = prologue["v_lds_bufs"]
    _kv_swap_delta = prologue["kv_swap_delta"]
    _SPLIT_STRIDE = prologue["split_stride"]
    _PHYSICAL_SLOT = prologue["physical_slot"]
    m_tile_idx = prologue["m_tile_idx"]
    causal_off = prologue["causal_off"]
    num_tiles = prologue["num_tiles"]
    last_tile_idx = prologue["last_tile_idx"]
    start_tile_idx = prologue["start_tile_idx"]
    v_visible_lo = prologue["v_visible_lo"]
    v_visible_hi = prologue["v_visible_hi"]
    kv_policy = prologue["kv_policy"]
    _tile_row0 = kv_policy.tile_row0
    _kv_valid = kv_policy.kv_valid
    _kv_drain = prologue["kv_drain"]
    q_frags = prologue["q_frags"]

    def _get_kv_desc(slot, row0, valid, page_indices=None):
        """This half's BufferOpDescriptor for one tile: LO issues every K copy, HI every
        V copy. Pure until ``.async_load()``; which transport it carries (async vs TDM) is
        the manager's business, not this call site's."""
        _extra = kv_policy.desc_kwargs(page_indices)
        if warp_type.is_lo:
            return k_mgr.load_descriptor(
                ptr_lds=_k_bufs_at(slot),
                ptr_src=ptr_K,
                stride_seq=stride_k_seq,
                stride_head=stride_k_head,
                head=kv_head,
                row0=kv_policy.row_base + row0,
                valid=valid,
                ctx=_kv_ctx,
                **_extra,
            )
        return v_mgr.load_descriptor(
            ptr_lds=_v_bufs_at(slot),
            ptr_src=ptr_V,
            stride_seq=stride_v_seq,
            stride_head=stride_v_head,
            head=kv_head,
            row0=kv_policy.row_base + row0,
            valid=valid,
            ctx=_kv_ctx,
            **_extra,
        )

    # ---- Loop init: the online-softmax seed and the O accumulators, all iter_args.
    #
    # Seeding m=-inf, d=0, O=0 makes the first tile's corr = exp2_fastmath(m_prev-m_new) = 0 zero
    # the (already-zero) O before its PV adds in — the standard flash seed.
    #
    # Attention sink (compile-time) is one extra ``exp(sink)`` term in the softmax denom.
    # Seed m = sink[q_head] in natural units and d = 1. A negative-infinite
    # sink contributes no mass: it uses the same finite empty-row seed as
    # no sink, and the first visible QK tile adopts its own real maximum.
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    num_kv_frags = n_block // WMMA_N
    # Per-q-tile carried state: [m, d, O, P_0 .. P_{num_kv_frags-1}]. The lagging half
    # carries the f32 s_acc in the P slots instead of bf16 P; the slot count is the same.
    # O travels the back edge as ONE tuple (see _o_pack); the P slots do not, because the
    # gemm ring produces and consumes them one at a time.
    _q_state_slots = 2 + 1 + num_kv_frags
    _is_lagging_softmax = not warp_type.is_lo
    if _is_lagging_softmax:
        # Barrier-count filler: re-pairs the two halves' barrier streams.
        _copy_fence(*_kv_drain)
    if has_sink:
        m_init = [
            _load_sink_logit(ptr_sink, q_head_idx[q_tile_idx], sink_stride)
            for q_tile_idx in range(num_q_tiles)
        ]
        sink_present = [m != fx.Float32(float("-inf")) for m in m_init]
        d_init = [
            present.select(fx.Float32(1.0), fx.Float32(0.0)) for present in sink_present
        ]
        m_init = [
            present.select(m, fx.Float32(BIG_NEG))
            for m, present in zip(m_init, sink_present)
        ]
    else:
        m_init = [fx.Float32(BIG_NEG) for _ in range(num_q_tiles)]
        d_init = [fx.Float32(0.0) for _ in range(num_q_tiles)]
    _init = []
    for q_tile_idx in range(num_q_tiles):
        _init += (
            [
                _raw(m_init[q_tile_idx]),
                _raw(d_init[q_tile_idx]),
            ]
            + [_raw(fx.full(8 * d_tiles, 0.0, fx.Float32))]
            + [
                _raw(
                    fx.full(
                        8, float("-inf") if _is_lagging_softmax else 0.0, fx.Float32
                    )
                )
                for _ in range(num_kv_frags)
            ]
        )

    # ---- One ds_load base-pointer set per slot plus the slot's byte base, carried as
    # iter_args and LEFT-ROTATED in the yield, so no runtime "% N_KV_PP" is evaluated. ----
    k_lds_ld = [
        k_mgr.ds_load_ptrs(ptr_lds=_k_lds_bufs(_PHYSICAL_SLOT[i]), lane_idx=lane_idx)
        for i in range(N_KV_PP)
    ]
    v_lds_ld = [
        v_mgr.ds_load_ptrs(ptr_lds=_v_lds_bufs(_PHYSICAL_SLOT[i]), lane_idx=lane_idx)
        for i in range(N_KV_PP)
    ]
    _num_k_bases = len(k_lds_ld[0])  # ds bases per K buffer (one per LDS split)
    _num_v_bases = len(v_lds_ld[0])
    _k_bases_idx = len(_init)
    for i in range(N_KV_PP):
        _init = _init + k_lds_ld[i]
    _v_bases_idx = len(_init)
    for i in range(N_KV_PP):
        _init = _init + v_lds_ld[i]
    _slot_bases_idx = len(_init)
    _init = _init + [_raw(_k_lds_buf(_PHYSICAL_SLOT[i])) for i in range(N_KV_PP)]

    # Carried ring head: _num_head_carry of the first body's V loads, issued here (slot 0 is resident
    # -- the prologue fence just drained it) and thereafter at the end of each body.
    _num_k_frags = k_mgr.num_ds_loads() // k_mgr.loads_per_frag
    _num_v_frags = v_mgr.num_ds_loads() // v_mgr.loads_per_frag
    _num_vld = v_mgr.num_ds_loads()
    _vld_group = v_mgr.loads_per_frag  # pin the head in whole V fragments
    _num_prefetch = _ring_num_prefetch(
        _num_vld + k_mgr.num_ds_loads(), PVQK_RING, PVQK_LAG
    )
    # The lagging half opens its body with softmax, so its ring head is issued there and
    # consumed after the barrier -- within one body, nothing to carry.
    # The carry is issued a body early, where only V is resident, so it cannot run past V.
    carry_depth = PVQK_HEAD_CARRY if ring_head_carry is None else ring_head_carry
    _num_head_carry = (
        0 if _is_lagging_softmax else min(carry_depth, _num_prefetch, _num_vld)
    )
    assert _num_head_carry <= _num_vld, "carried head must be V loads only"
    _head_carry_idx = len(_init)
    _seed_head = []
    for j in range(_num_head_carry):
        # Same per-pair pin as ``_issue_head`` in the body.
        if aligned_causal:
            # The prologue zeroed this dummy slot before the copy fence.
            _seed_head.append(_raw(v_mgr.load_one_to_reg(v_lds_ld[0], j)))
        else:
            _seed_head.append(
                _raw(
                    _load_visible_v(
                        v_mgr,
                        v_lds_ld[0],
                        j,
                        (start_tile_idx - fx.Int32(1)) * fx.Int32(n_block),
                        v_visible_lo,
                        v_visible_hi,
                        _kv_swap_delta,
                        lane_idx,
                    )
                )
            )
        if len(_seed_head) % _vld_group == 0:
            rocdl.sched_barrier(0)
    _init = _init + _seed_head

    _kv_state_idx = len(_init)
    _init = _init + [
        _raw(v) for v in kv_policy.init_state(start_tile_idx + fx.Int32(1))
    ]

    # ========================================================================
    # Main KV loop -- SOFTWARE-PIPELINED by one tile. The loop variable ``u`` is the
    # SOFTMAX tile, and body tile_idx runs
    #
    #     PV(tile_idx-1)  ->  QK(tile_idx)  ->  softmax(tile_idx)  ->  rescale O by corr(tile_idx)
    #
    # carrying P across the back edge. That puts the two gemms back to back (a shared
    # ring feeds both) and leaves exactly three live slots: V(tile_idx-1) in slot 0, K(tile_idx) in
    # slot 1, tile tile_idx+1's copy landing in slot 2. Slots are selected by the carried ds
    # pointers / bases, left-rotated at the end of each `main_loop`.
    #
    # tile_idx runs [start_tile_idx, num_tiles] -- ONE body more than there are tiles. Both extra
    # half-bodies are dead rather than peeled, an extra trace costing far more than an
    # extra iteration: body start_tile_idx's PV multiplies the seeded P == 0, and body
    # num_tiles' QK/softmax sits at kv_pos_base >= kv_len so every element masks to -inf
    # (m unchanged, corr == 1, P == 0, d unchanged).
    # ========================================================================
    def main_loop(tile_idx, state, *, mask_left, mask_right, kv_len):
        # mask_left/mask_right/kv_len shadow the closure flags: the caller splits the
        # tile stream into a mask-free clean region + boundary loops and passes None for
        # any edge this sub-loop provably doesn't cross. The split points are already
        # expressed in SOFTMAX tiles, so they carry over unchanged. The lagging half runs
        # softmax one tile behind its gemm, hence tile_idx-1.
        softmax_tile_idx = tile_idx - fx.Int32(1) if _is_lagging_softmax else tile_idx
        kv_tile_start = softmax_tile_idx * fx.Int32(
            n_block
        )  # softmax tile's first (batch-relative) kv row

        # Unpack: num_q_tiles independent per-q-tile (m, d, O, P) groups, then the shared ds state.
        m_prev = [
            fx.Float32(state[q_tile_idx * _q_state_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ]
        d_prev = [
            fx.Float32(state[q_tile_idx * _q_state_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ]
        o_acc = [
            _o_unpack(fx.Vector(state[q_tile_idx * _q_state_slots + 2]), d_tiles)
            for q_tile_idx in range(num_q_tiles)
        ]
        # Carried gemm/softmax hand-off: P(tile_idx-1) on the leading half, S(tile_idx-1) on the
        # lagging one (same slot count, different element type).
        carry_prev = [
            [
                fx.Vector(state[q_tile_idx * _q_state_slots + 3 + kv_frag_idx])
                for kv_frag_idx in range(num_kv_frags)
            ]
            for q_tile_idx in range(num_q_tiles)
        ]
        k_slots = [
            list(
                state[
                    _k_bases_idx
                    + i * _num_k_bases : _k_bases_idx
                    + (i + 1) * _num_k_bases
                ]
            )
            for i in range(N_KV_PP)
        ]
        v_slots = [
            list(
                state[
                    _v_bases_idx
                    + i * _num_v_bases : _v_bases_idx
                    + (i + 1) * _num_v_bases
                ]
            )
            for i in range(N_KV_PP)
        ]
        slot_of = [fx.Int32(state[_slot_bases_idx + i]) for i in range(N_KV_PP)]
        head_carry = [
            fx.Vector(state[_head_carry_idx + i]) for i in range(_num_head_carry)
        ]
        kv_state_prev = list(
            state[_kv_state_idx : _kv_state_idx + kv_policy.num_state_slots]
        )
        # The ring's LDS base pointers: banked with the fragments they feed.
        v_curr = [
            schedule_bank(p, bank=1, reason="ring_lds_addr") for p in v_slots[0]
        ]  # tile tile_idx-1: this body's PV
        k_curr = [
            schedule_bank(p, bank=1, reason="ring_lds_addr") for p in k_slots[1]
        ]  # tile tile_idx:   this body's QK

        # Tile prefetched by this body, CLAMPED to the last tile rather than guarded off
        # past the end. Every body then issues exactly one tile's copies, so the fence
        # count is uniform and the last iteration needs no peel -- cheaper than the extra
        # trace a peel costs, against ~2 dead L2-resident tile loads per workgroup. The
        # clamped re-load lands in the slot body num_tiles reads as its dead K, and O
        # stages past all the slots. Both halves copy tile tile_idx+1 into slot 2 -- K and V
        # occupy disjoint chunks of it, and the slot last held tile tile_idx-2, dead since body
        # tile_idx-2 -- so the distance is the same on both and the slot arithmetic has no half
        # to branch on.
        write_slot = slot_of[N_KV_PP - 1]
        prefetch_tile_idx = tile_idx + fx.Int32(1)
        prefetch_row0 = _tile_row0(prefetch_tile_idx)
        prefetch_valid = _kv_valid(prefetch_tile_idx)
        prefetch_page_indices = kv_policy.indices(kv_state_prev)

        # This half's descriptor for the prefetched tile's K (LO) or V (HI) into the
        # oldest slot.
        # Built up front: pure, so its address VALU overlaps the drain; only the copy
        # itself must stay after the barrier.
        prefetch_desc = _get_kv_desc(
            write_slot, prefetch_row0, prefetch_valid, prefetch_page_indices
        )

        def _k_emit(j):
            return k_mgr.load_one_to_reg(k_curr, j)

        def _v_emit(j):
            if aligned_causal and not mask_right:
                return v_mgr.load_one_to_reg(v_curr, j)
            return _load_visible_v(
                v_mgr,
                v_curr,
                j,
                (tile_idx - fx.Int32(1)) * fx.Int32(n_block),
                v_visible_lo,
                v_visible_hi,
                _kv_swap_delta,
                lane_idx,
                aligned_causal=aligned_causal,
            )

        def _issue_head(emit, first, last, carried=()):
            # Pin every fragment's loads in place. The ring consumes one group per
            # fragment, but the scheduler scatters the 20-deep burst freely --
            # in the dumps a partner load drifted 12+ slots back, so the wmma waited on
            # most of the burst (s_wait_dscnt 0x9 / 0x7) instead of the ring's 0x12.
            # NOT _keepalive -- that is a USE, so it drags an s_wait_dscnt 0x0 in with it.
            out = list(carried)
            for j in range(first, last):
                out.append(emit(j))
                if len(out) % _vld_group == 0:
                    rocdl.sched_barrier(0)
            return out

        def _vk_emit(j):
            # The ring runs V then K; past the V loads the head continues into K, matching
            # ``_pv_qk_gemm``'s emit. Both slots are resident, so either is issuable here.
            return _v_emit(j) if j < _num_vld else _k_emit(j - _num_vld)

        def _pvqk_head():
            # The first _num_head_carry loads came from the previous body (issued under its softmax);
            # only the remainder is issued here.
            return _issue_head(_vk_emit, _num_head_carry, _num_prefetch, head_carry)

        def _softmax_phase(s_in, o_in, anchor=()):
            # This lane's query (tile q_tile_idx) attends [q_min, q_max] in batch-relative kv.
            # None bounds are skipped, so a clean-region tile passes all-None and does
            # zero per-element masking. kv_len is passed only on the right-boundary
            # sub-loop, which is also what neutralizes the dead trailing softmax. All num_q_tiles
            # q-tiles go in ONE call so their tree reductions emit interleaved.
            q_max_list = [
                seq_idx[q_tile_idx] + causal_off + window_right if mask_right else None
                for q_tile_idx in range(num_q_tiles)
            ]
            q_min_list = [
                seq_idx[q_tile_idx] + causal_off - window_left if mask_left else None
                for q_tile_idx in range(num_q_tiles)
            ]
            p_list, m_new_list, d_new_list, corr_list, rescale_masks = _softmax(
                softmax_scale=softmax_scale,
                s_list=s_in,
                m_prev_list=m_prev,
                d_prev_list=d_prev,
                lane_idx=lane_idx,
                n_block=n_block,
                kv_pos_base=kv_tile_start,
                kv_swap_delta=_kv_swap_delta,
                q_max_list=q_max_list,
                q_min_list=q_min_list,
                kv_len=kv_len,
                score_valid=(
                    softmax_tile_idx >= start_tile_idx if _is_lagging_softmax else None
                ),
            )

            # Uniform values whose s_wait_kmcnt belongs HERE -- at the end of softmax
            # main, still ahead of the deferred-rescale branch. The wait binds to the
            # use, and MachineSink chases the use, so this placement is the whole point.
            if anchor:
                rocdl.sched_barrier(0)
                _keepalive_sgpr(anchor)
                rocdl.sched_barrier(0)

            # Rescale each q-tile's running O by this tile's corr. The leading half
            # rescales at the END of the body and the next body's PV accumulates onto the
            # result; the lagging half rescales before its own PV. Same product either way.
            # Under deferral the wide multiply is gated behind a non-divergent scf.if that
            # fires only when a running max actually moved, with ONE branch covering all num_q_tiles
            # rows -- neither row moves in the common case, so the steady state is a single
            # not-taken s_cbranch_vccz, and a row that stayed stale has corr == 1 exactly,
            # making its rescale inside the taken branch the identity.
            corr_vecs = [
                fx.full(8, fx.Float32(corr_list[q_tile_idx]), fx.Float32)
                for q_tile_idx in range(num_q_tiles)
            ]
            o_vecs = [
                [
                    fx.Vector(_ir(o_in[q_tile_idx][d_tile_idx]))
                    for d_tile_idx in range(d_tiles)
                ]
                for q_tile_idx in range(num_q_tiles)
            ]
            if rescale_masks is None:
                o_resc_list = [
                    [ov * corr_vecs[q_tile_idx] for ov in o_vecs[q_tile_idx]]
                    for q_tile_idx in range(num_q_tiles)
                ]
            else:
                # Folded HERE, not in _softmax: the ballots are VALU-produced SGPRs, so
                # keeping the s_or/s_cmp at the use site leaves the whole row-max chain
                # between the v_cmp and the turnaround. OR the raw masks, not the per-row
                # booleans -- one s_or_b32 covers all num_q_tiles rows.
                mask_any = rescale_masks[0]
                for _mask in rescale_masks[1:]:
                    mask_any = mask_any | _mask

                @flyc.jit
                def _maybe_rescale_all(o_flat_in, corr_flat, do_rescale):
                    result = o_flat_in
                    if do_rescale:
                        result = [ov * cv for ov, cv in zip(o_flat_in, corr_flat)]
                    return result

                # One flat list: the num_q_tiles rows share the folded condition, so they rescale
                # (or pass through) together.
                o_flat = list(
                    _maybe_rescale_all(
                        [v for row in o_vecs for v in row],
                        [
                            corr_vecs[q_tile_idx]
                            for q_tile_idx in range(num_q_tiles)
                            for _ in range(d_tiles)
                        ],
                        mask_any != fx.Int32(0),
                    )
                )
                o_resc_list = [
                    o_flat[q_tile_idx * d_tiles : (q_tile_idx + 1) * d_tiles]
                    for q_tile_idx in range(num_q_tiles)
                ]
            return p_list, m_new_list, d_new_list, o_resc_list

        # Only the drain barrier (the one before tensor_load_to_lds) is required; the wall
        # is pure scheduling. Dropping it halves the in-loop barriers and wins everywhere
        # except non-window-masked qk_hdim 256 (n_block 64), which regresses ~4%.
        # Compile-time constant, so both halves still agree on the barrier count.
        _keep_phase_wall = qk_hdim >= 256 and not (
            mask_right and (mask_left or aligned_causal)
        )

        def _phase_barrier():
            # One half leaves the WMMA stream here as the other enters it; the
            # sched_barriers pin that split even when the s_barrier itself is gone.
            rocdl.sched_barrier(0)
            if _keep_phase_wall:
                _bare_barrier()
            rocdl.sched_barrier(0)

        # GEMM2(tile_idx-1) then GEMM1(tile_idx) on one ring: O += P^T(tile_idx-1) @ V(tile_idx-1), then
        # S^T = K(tile_idx) @ Q^T. The ring issues the per-fragment s_wait_dscnt.
        if _is_lagging_softmax:
            kv_state_next = kv_policy.advance(prefetch_tile_idx)
            prefetch_desc.async_load()
            for _mask, _count in _hi_tdm_pipeline(prefetch_desc.tensorcnt):
                rocdl.sched_group_barrier(_mask, _count, 0)
            p_f32, m_new_list, d_new_list, o_resc = _softmax_phase(carry_prev, o_acc)
            # Head out BEFORE P is narrowed: it is ds_loads with no dependence on P, so
            # issuing it first puts the conversion in its shadow rather than behind it.
            pvqk_head = _pvqk_head()
            p_list = _convert_vectors(p_f32, elem_dtype)
            # Anchor the conversion in THIS block. Its only real use is past the barrier,
            # so MachineSink (which ignores sched_barrier) would otherwise sink every
            # v_cvt_pk_bf16_f32 into the gemm and interleave it with the WMMA.
            _keepalive([v for pt in p_list for v in pt])
            _phase_barrier()
            o_out, s_acc = _pv_qk_gemm(
                v_emit=_v_emit,
                k_emit=_k_emit,
                vld_per_frag=v_mgr.loads_per_frag,
                p_list=p_list,
                q_frags_list=q_frags,
                v_hdim=v_hdim,
                n_block=n_block,
                warp_type=warp_type,
                o_acc_list=o_resc,
                head=pvqk_head,
            )
            carry_next = s_acc
            _copy_fence(*_kv_drain, num_dscnt=_num_head_carry)
            head_next = []
        else:
            # Past the latch: the carry crosses the back edge as f32, so the exit test
            # sits between the producing softmax and this narrowing. _keepalive anchors
            # it ahead of the drain -- MachineSink would otherwise push it into the gemm.
            carry_prev = _convert_vectors(carry_prev, elem_dtype)
            _keepalive([v for pt in carry_prev for v in pt])
            rocdl.sched_barrier(0)
            _copy_fence(*_kv_drain, num_dscnt=_num_head_carry)
            pvqk_head = _pvqk_head()
            _tap, _issue_now = _tdm_tap(prefetch_desc)
            if _issue_now is not None:
                _issue_now()
            o_acc, s_list = _pv_qk_gemm(
                v_emit=_v_emit,
                k_emit=_k_emit,
                vld_per_frag=v_mgr.loads_per_frag,
                p_list=carry_prev,
                q_frags_list=q_frags,
                v_hdim=v_hdim,
                n_block=n_block,
                warp_type=warp_type,
                o_acc_list=o_acc,
                head=pvqk_head,
                tap=_tap,
            )
            _phase_barrier()
            # Ahead of softmax: nothing here consumes it, so the whole softmax covers
            # the kmcnt wait the next body's descriptor build opens with.
            kv_state_next = kv_policy.advance(prefetch_tile_idx)
            if kv_state_next:
                rocdl.sched_barrier(0)
            carry_f32, m_new_list, d_new_list, o_out = _softmax_phase(
                s_list, o_acc, anchor=kv_state_next
            )
            # Next body's ring head: V(tile_idx) from the slot this body read K from, resident
            # and already fenced. Mirrors the lagging half -- both issue the head just
            # before the barrier preceding the gemm that consumes it, ahead of the
            # narrowing for the same reason.
            def _next_v_emit(j):
                if aligned_causal and not mask_right:
                    return v_mgr.load_one_to_reg(v_slots[1], j)
                return _load_visible_v(
                    v_mgr,
                    v_slots[1],
                    j,
                    tile_idx * fx.Int32(n_block),
                    v_visible_lo,
                    v_visible_hi,
                    _kv_swap_delta,
                    lane_idx,
                    aligned_causal=aligned_causal,
                )

            head_next = _issue_head(
                _next_v_emit,
                0,
                _num_head_carry,
            )
            carry_next = carry_f32

        # Yield: num_q_tiles updated (m, d, O, P) groups, then the ds pointers and slot bases
        # left-rotated by one so slot 0 holds tile tile_idx (next body's PV) and the oldest
        # rotates into the write position.
        out = []
        for q_tile_idx in range(num_q_tiles):
            out += (
                [_raw(m_new_list[q_tile_idx]), _raw(d_new_list[q_tile_idx])]
                + [_raw(_o_pack(o_out[q_tile_idx]))]
                + [_raw(cv) for cv in carry_next[q_tile_idx]]
            )
        rotation = list(range(1, N_KV_PP)) + [0]
        for i in rotation:
            out += k_slots[i]
        for i in rotation:
            out += v_slots[i]
        out += [_raw(slot_of[i]) for i in rotation]
        out += [_raw(h) for h in head_next]
        out += [_raw(v) for v in kv_state_next]
        return out

    # ---- Stream softmax tiles [start_tile_idx, num_tiles] through 3 sub-loops split by the
    # attention band, so interior tiles fully inside the band skip masking. clean_lo_idx /
    # clean_hi_idx are runtime split points, but each sub-loop's mask on/off is COMPILE-TIME.
    # The rotation state threads continuously through all three, leaving the slot
    # assignment intact, and the bounds are already softmax-tile indices, so the pipeline
    # shift only extends the last loop by one body (the dead-QK one).
    #   [start_tile_idx, clean_lo_idx)    left boundary   (emitted only when mask_left)
    #   [clean_lo_idx,   clean_hi_idx)    clean, no mask
    #   [clean_hi_idx,   num_tiles+1) right boundary + kv_len tail + the dead trailing body
    # clean_hi_idx = first tile that could need RIGHT masking = the WG's earliest query's
    # diagonal tile ((min q_max + 1)//n_block). Kept <= last_tile_idx so the tail tile stays in
    # the right loop, and >= start_tile_idx for a valid partition.
    if aligned_causal:
        clean_hi_idx = last_tile_idx
    else:
        if mask_right:
            wg_min_seq = (m_tile_idx * fx.Int32(BLOCK_M)) // fx.Int32(gqa_ratio)
            qmax_min = fx.max(wg_min_seq + causal_off + window_right, fx.Int32(0))
            clean_hi_idx = (qmax_min + fx.Int32(1)) // fx.Int32(n_block)
        else:
            clean_hi_idx = fx.Int32(num_tiles)
        clean_hi_idx = fx.max(fx.min(clean_hi_idx, last_tile_idx), start_tile_idx)

    # clean_lo_idx = first tile fully at/above the WG's latest query's window start
    # (ceildiv(max q_min, n_block)); clamped into [start_tile_idx, clean_hi_idx].
    if mask_left:
        wg_max_seq = fx.min(
            (m_tile_idx * fx.Int32(BLOCK_M) + fx.Int32(BLOCK_M - 1))
            // fx.Int32(gqa_ratio),
            q_len - fx.Int32(1),
        )
        qmin_max = fx.max(wg_max_seq + causal_off - window_left, fx.Int32(0))
        clean_lo_idx = (qmin_max + fx.Int32(n_block - 1)) // fx.Int32(n_block)
    else:
        clean_lo_idx = start_tile_idx
    clean_lo_idx = fx.min(fx.max(clean_lo_idx, start_tile_idx), clean_hi_idx)
    if mask_left:
        # The lagging half's softmax tile is tile_idx-1, so the clean loop must start one body
        # later or tile clean_lo_idx-1 would cross the left edge unmasked. The left loop
        # absorbs the extra body; over-masking a clean tile is a no-op. Only needed when
        # a left loop exists at all -- with mask_left off, clean_lo_idx == start_tile_idx and
        # shifting would drop the first body entirely.
        clean_lo_idx = fx.min(clean_lo_idx + fx.Int32(1), clean_hi_idx)

    @flyc.jit
    def _run_tiles(state, lo_i32, hi_i32, *, mask_left, mask_right, kv_len):
        final_state = state
        for tile, carried in range(fx.Index(lo_i32), fx.Index(hi_i32), 1, init=state):
            next_state = main_loop(
                fx.Int32(tile),
                list(carried),
                mask_left=mask_left,
                mask_right=mask_right,
                kv_len=kv_len,
            )
            final_state = yield next_state
        return final_state

    state = _init
    if mask_left:
        state = _run_tiles(
            state,
            start_tile_idx,
            clean_lo_idx,
            mask_left=mask_left,
            mask_right=mask_right,
            kv_len=None,
        )
    state = _run_tiles(
        state, clean_lo_idx, clean_hi_idx, mask_left=None, mask_right=None, kv_len=None
    )
    state = _run_tiles(
        state,
        clean_hi_idx,
        fx.Int32(num_tiles) + 1,
        mask_left=mask_left,
        mask_right=mask_right,
        kv_len=kv_len,
    )
    final = state
    if not _is_lagging_softmax:
        # Partner for the lagging half's prologue filler -- without it the two halves
        # disagree on the barrier count. It also orders this half's O stores against its
        # OWN last K reads: this half's last in-loop barrier is the PHASE one, which sits
        # BEFORE the gemm, so wave 1 could otherwise store O into final[0]'s K chunk while
        # wave 0 is still reading K out of it.
        _bare_barrier()

    _o_free_slots = [
        fx.Int32(final[_slot_bases_idx + 2]),
        fx.Int32(final[_slot_bases_idx + 0]),
    ]
    o_lds_warp = (
        ((warp_idx & fx.Int32(1)) > fx.Int32(0)).select(
            _o_free_slots[1], _o_free_slots[0]
        )
        + ((warp_idx >> fx.Int32(1)) & fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
        + (warp_idx >> fx.Int32(2)) * fx.Int32(_SPLIT_STRIDE)
    )
    # The trailing body's dead clamped tile copies are still in flight. HI's targets
    # final[1], a V chunk O never touches; LO's two K copies land in final[2] and final[1],
    # and final[2] IS an O chunk -- so the drain needs a rendezvous behind it, which
    # ``_attention_epilogue`` supplies, since a wave only retires its own copies and O's
    # chunk halves are shared by wave pairs.
    _copy_wait(*_kv_drain)
    return _epi_state(
        m_list=[
            fx.Float32(final[q_tile_idx * _q_state_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ],
        d_list=[
            fx.Float32(final[q_tile_idx * _q_state_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ],
        o_list=[
            _o_unpack(fx.Vector(final[q_tile_idx * _q_state_slots + 2]), d_tiles)
            for q_tile_idx in range(num_q_tiles)
        ],
        o_lds_warp=o_lds_warp,
    )


def _attention_core_one_kv_tile(
    *,
    qk_hdim,
    v_hdim,
    n_block,
    mask_left,
    mask_right,
    return_lse,
    has_sink,
    gqa_ratio,
    num_q_tiles_per_wave,
    m_tile_idx,
    ptr_O,
    ptr_Q,
    ptr_K,
    ptr_V,
    ptr_LSE,
    ptr_sink,
    sink_stride,
    softmax_scale,
    stride_q_seq,
    stride_k_seq,
    stride_v_seq,
    stride_o_seq,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,
    lse_num_records_bytes,
    q_start,
    q_len,
    kv_start,
    kv_len,
    window_left,
    window_right,
    warp_idx,
    lds_base,
    elem_dtype,
):
    """Whole-attention compute for a workgroup whose band fits in ONE KV tile.

    Warp specialization buys nothing here: with a single tile there is no next tile to
    prefetch, so there is nothing for a producer half to run ahead on and no PV/QK
    ping-pong to anti-phase. All 8 waves run this one trace -- QK, softmax, PV -- and the
    only thing the wave's half still decides is which of K or V it copies from VRAM, a
    runtime branch rather than a second trace.

    Everything the pipelined core needs for a tile stream is gone: no loop, no slot
    rotation, no carried P/S hand-off, no clamped prefetch, no dead half-bodies. The one
    tile lands in physical slot 0 while Q sits in slot 1 and O stages through slots 1|2,
    so the tile is never overwritten and the whole body needs exactly ONE barrier -- the
    fence that publishes the tile.
    """
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles_per_wave, m_tile_idx
    )
    _q_scale = None
    num_q_tiles = num_q_tiles_per_wave

    q_mgr, k_mgr, v_mgr = _build_managers(
        qk_hdim=qk_hdim,
        v_hdim=v_hdim,
        n_block=n_block,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        elem_dtype=elem_dtype,
    )
    _SPLIT_STRIDE = 6 * LDS_CHUNK_BYTES
    slot_bytes = 2 * LDS_CHUNK_BYTES
    for _label, _bytes in (
        ("K", k_mgr.get_lds_size_in_byte()),
        ("V", v_mgr.get_lds_size_in_byte()),
    ):
        assert (
            _bytes % KV_LDS_SPLITS == 0 and _bytes // KV_LDS_SPLITS <= LDS_CHUNK_BYTES
        ), (
            f"{_label} split {_bytes // KV_LDS_SPLITS}B exceeds the {LDS_CHUNK_BYTES}B chunk "
            f"(qk_hdim={qk_hdim}, v_hdim={v_hdim}, n_block={n_block})"
        )
    assert q_mgr.warp_lds_size_in_byte() <= LDS_QO_BYTES

    # The tile is physical slot 0: K at chunks 0|6, V at 1|7.
    k_buf = lds_base
    v_buf = lds_base + fx.Int32(LDS_CHUNK_BYTES)
    assert KV_LDS_SPLITS == 2, "parity order needs a 2-way split"
    _is_odd_warp = warp_idx & fx.Int32(1)
    _read_order_lo = _is_odd_warp * fx.Int32(_SPLIT_STRIDE)
    _read_order = [_read_order_lo, fx.Int32(_SPLIT_STRIDE) - _read_order_lo]
    _kv_swap_delta = _is_odd_warp * fx.Int32(n_block // 2)

    def _split_bufs(b):
        return [b + o for o in _read_order]

    _q_chunk_sel = (warp_idx & fx.Int32(1)) ^ ((warp_idx >> fx.Int32(2)) & fx.Int32(1))
    q_lds_warp = (
        lds_base
        + fx.Int32(slot_bytes)
        + _q_chunk_sel * fx.Int32(_SPLIT_STRIDE)
        + (warp_idx >> fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
    )
    q_mgr.load_q_to_vgpr_part1(
        ptr_Q=ptr_Q,
        stride_q_seq=stride_q_seq,
        stride_q_head=stride_q_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        block_x=m_tile_idx,
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        ptr_lds_warp=q_lds_warp,
    )

    _, causal_off, kv_len_wg, _ = _wg_kv_span(
        n_block=n_block,
        mask_right=mask_right,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        q_len=q_len,
        kv_len=kv_len,
        window_right=window_right,
        m_tile_idx=m_tile_idx,
    )
    v_visible_lo, v_visible_hi = _wg_visible_kv_span(
        mask_left=mask_left,
        mask_right=mask_right,
        gqa_ratio=gqa_ratio,
        num_q_tiles_per_wave=num_q_tiles,
        m_tile_idx=m_tile_idx,
        q_len=q_len,
        kv_len=kv_len,
        window_left=window_left,
        window_right=window_right,
    )

    # Both descriptors are pure; only the copy one of them issues is warp-dependent.
    _kv_ctx = ProducerCtx(
        producer_warp=warp_idx % fx.Int32(KV_PRODUCER_WARPS),
        num_producer_warps=KV_PRODUCER_WARPS,
        lane_idx=lane_idx,
    )
    k_desc = k_mgr.load_descriptor(
        ptr_lds=[k_buf, k_buf + fx.Int32(_SPLIT_STRIDE)],
        ptr_src=ptr_K,
        stride_seq=stride_k_seq,
        stride_head=stride_k_head,
        head=kv_head,
        row0=kv_start,
        valid=kv_len_wg,
        ctx=_kv_ctx,
    )
    v_desc = v_mgr.load_descriptor(
        ptr_lds=[v_buf, v_buf + fx.Int32(_SPLIT_STRIDE)],
        ptr_src=ptr_V,
        stride_seq=stride_v_seq,
        stride_head=stride_v_head,
        head=kv_head,
        row0=kv_start,
        valid=kv_len_wg,
        ctx=_kv_ctx,
    )

    @flyc.jit
    def _issue_kv(is_lo):
        if is_lo:
            k_desc.async_load()
        else:
            v_desc.async_load()

    _is_lo = warp_idx < fx.Int32(NUM_WAVES // 2)
    _num_tdm_copies = max(k_desc.tensorcnt, v_desc.tensorcnt) or -1
    _num_async_copies = max(k_desc.asynccnt, v_desc.asynccnt) or -1
    if USE_TDM_LOADER:
        # The tile misses Q's chunks entirely, so it goes out before Q is read and its
        # global latency overlaps Q's. Waves differ in how many copies they issued, so
        # part2 drains only down to the count EVERY wave has in flight.
        _issue_kv(_is_lo)
        tdm_ops.tensor_wait(min(k_desc.tensorcnt, v_desc.tensorcnt))
        q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)
    else:
        # V1 puts Q's own stage on asynccnt and part2 waits a depth counted over Q alone.
        q_frags = q_mgr.load_q_to_vgpr_part2(scale=_q_scale)
        _issue_kv(_is_lo)
    # The only barrier in the body: a wave's counters bound its own copies, so this is
    # what publishes the tile to the other seven.
    _copy_fence(*_kv_drain_depths(_num_tdm_copies, _num_async_copies))

    k_lds = k_mgr.ds_load_ptrs(ptr_lds=_split_bufs(k_buf), lane_idx=lane_idx)
    v_lds = v_mgr.ds_load_ptrs(ptr_lds=_split_bufs(v_buf), lane_idx=lane_idx)

    def _k_emit(j):
        return k_mgr.load_one_to_reg(k_lds, j)

    def _v_emit(j):
        return _load_visible_v(
            v_mgr,
            v_lds,
            j,
            fx.Int32(0),
            v_visible_lo,
            v_visible_hi,
            _kv_swap_delta,
            lane_idx,
        )

    _, s_list = _pv_qk_gemm(
        v_emit=None,
        k_emit=_k_emit,
        vld_per_frag=v_mgr.loads_per_frag,
        p_list=[[] for _ in range(num_q_tiles)],
        q_frags_list=q_frags,
        v_hdim=v_hdim,
        n_block=n_block,
        warp_type=WarpType.LO,
        o_acc_list=[[] for _ in range(num_q_tiles)],
        phase="qk",
    )

    # PV's ring head goes out before softmax so its LDS latency hides under the VALU.
    _num_prefetch = _ring_num_prefetch(v_mgr.num_ds_loads(), PVQK_RING, PVQK_LAG)
    rocdl.sched_barrier(0)
    pv_head = []
    for j in range(_num_prefetch):
        pv_head.append(_v_emit(j))
        if len(pv_head) % v_mgr.loads_per_frag == 0:
            rocdl.sched_barrier(0)
    rocdl.sched_barrier(0)

    if has_sink:
        m_prev = [
            _load_sink_logit(ptr_sink, q_head_idx[q_tile_idx], sink_stride)
            for q_tile_idx in range(num_q_tiles)
        ]
        sink_present = [m != fx.Float32(float("-inf")) for m in m_prev]
        d_prev = [
            present.select(fx.Float32(1.0), fx.Float32(0.0)) for present in sink_present
        ]
        m_prev = [
            present.select(m, fx.Float32(BIG_NEG))
            for m, present in zip(m_prev, sink_present)
        ]
    else:
        m_prev = [fx.Float32(BIG_NEG) for _ in range(num_q_tiles)]
        d_prev = [fx.Float32(0.0) for _ in range(num_q_tiles)]
    # This tile is both the first and the last, so it always carries the kv_len tail and
    # O needs no rescale: the seed is 0 and corr*0 == 0 whatever the running max does.
    p_f32, m_new_list, d_new_list, _corr, _masks = _softmax(
        softmax_scale=softmax_scale,
        s_list=s_list,
        m_prev_list=m_prev,
        d_prev_list=d_prev,
        lane_idx=lane_idx,
        n_block=n_block,
        kv_pos_base=fx.Int32(0),
        kv_swap_delta=_kv_swap_delta,
        q_max_list=[
            seq_idx[q_tile_idx] + causal_off + window_right if mask_right else None
            for q_tile_idx in range(num_q_tiles)
        ],
        q_min_list=[
            seq_idx[q_tile_idx] + causal_off - window_left if mask_left else None
            for q_tile_idx in range(num_q_tiles)
        ],
        kv_len=kv_len,
    )
    p_list = _convert_vectors(p_f32, elem_dtype)
    _keepalive([v for pt in p_list for v in pt])
    o_list, _ = _pv_qk_gemm(
        v_emit=_v_emit,
        k_emit=None,
        vld_per_frag=v_mgr.loads_per_frag,
        p_list=p_list,
        q_frags_list=q_frags,
        v_hdim=v_hdim,
        n_block=n_block,
        warp_type=WarpType.LO,
        o_acc_list=None,
        head=pv_head,
        phase="pv",
    )

    # O stages through physical slots 1 and 2 -- Q's chunks, dead since the prologue, and
    # never touched by the tile in slot 0. Nothing is in flight and no wave can still be
    # reading them, so the epilogue needs neither a drain nor a rendezvous.
    o_lds_warp = (
        (_is_odd_warp > fx.Int32(0)).select(
            lds_base + fx.Int32(2 * slot_bytes), lds_base + fx.Int32(slot_bytes)
        )
        + ((warp_idx >> fx.Int32(1)) & fx.Int32(1)) * fx.Int32(LDS_QO_BYTES)
        + (warp_idx >> fx.Int32(2)) * fx.Int32(_SPLIT_STRIDE)
    )
    return _epi_state(
        m_list=m_new_list, d_list=d_new_list, o_list=o_list, o_lds_warp=o_lds_warp
    )


def _store_o_lse(
    *,
    o_mgr,
    m_list,
    d_list,
    o_list,
    d_tiles,
    num_q_tiles,
    ptr_O,
    stride_o_seq,
    stride_o_head,
    q_start,
    q_len,
    kv_head,
    m_tile_idx,
    warp_idx,
    lane_idx,
    o_lds_warp,
    seq_idx,
    q_head_idx,
    return_lse,
    ptr_LSE,
    lse_base_elems,
    lse_num_records_bytes,
    stride_lse_seq,
    stride_lse_head,
    row_has_keys,
):
    """Normalize, stage and store O (and optionally LSE) for this wave's num_q_tiles q-tiles.

    Shared tail of both compute cores; ``o_lds_warp`` is the caller's choice of which
    finished KV chunk this wave stages through."""
    for q_tile_idx in range(num_q_tiles):
        # Normalize this q-tile's O by its running denom d, then reshape+store to VRAM.
        # o_final[d_tile_idx] lane l elem si = sum_kv P[q,kv] V[kv, d_tile_idx*16+(l//16)*8+si]
        # (unnormalized); divide by the per-query denom d (peer-consistent across the
        # lane pair) to finish softmax. OManager masks rows with seq >= q_len.
        d_final = d_list[q_tile_idx]
        o_final = o_list[q_tile_idx]
        # An empty row may have a NaN accumulator from V visible to another query.
        # Multiplying by a zero reciprocal is not sufficient: select exact O=0.
        inv_denom = (d_final > fx.Float32(0.0)).select(
            fx.Float32(1.0) / d_final, fx.Float32(0.0)
        )
        inv_denom_vec = fx.full(8, fx.Float32(inv_denom), fx.Float32)
        o_norm = [
            (row_has_keys[q_tile_idx] & (d_final != fx.Float32(0.0))).select(
                o_final[d_tile_idx] * inv_denom_vec, fx.full(8, 0.0, fx.Float32)
            )
            for d_tile_idx in range(d_tiles)
        ]
        if q_tile_idx > 0:
            rocdl.s_wait_dscnt(0)  # drain prev q-tile's O ring/DS ops before reuse
        o_mgr.store_o_to_vram(
            ptr_O=ptr_O,
            o_base_elems=fx.Int32(0),
            stride_o_seq=stride_o_seq,
            stride_o_head=stride_o_head,
            q_start=q_start,
            q_len=q_len,
            kv_head=kv_head,
            block_x=m_tile_idx,
            warp_idx=warp_idx,
            lane_idx=lane_idx,
            ptr_lds_warp=o_lds_warp,
            o_frags=o_norm,
            qtile=q_tile_idx,
        )

    # ---- Natural-log LSE = m_final + log(d_final). Only the hardware log2(d)
    # needs conversion; m already holds a naturally scaled score. The lane pair
    # (l, l^16) holds each query identically, so store once from khalf0 lanes.
    # Mask absent/padded rows and a null LSE output to byte0x7FFFFFFF.
    if return_lse:
        khalf0 = (lane_idx // fx.Int32(WMMA_M)) == fx.Int32(0)
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        for q_tile_idx in range(num_q_tiles):
            m_final = m_list[q_tile_idx]
            d_final = d_list[q_tile_idx]
            # Maxima and sink logits stay in natural units; only log2(d) needs
            # conversion from the hardware base-2 logarithm.
            lse_val = m_final + fx.log2(d_final) * fx.Float32(1.0 / LOG2E)
            lse_mask = (
                khalf0
                & (seq_idx[q_tile_idx] < q_len)
                & (fx.ptrtoint(ptr_LSE) != fx.Int64(0))
            )
            lse_off_el = (
                lse_base_elems
                + seq_idx[q_tile_idx] * stride_lse_seq
                + q_head_idx[q_tile_idx] * stride_lse_head
            )
            # Pre-mask the offset (OOB rows -> 0x7fffffff) and pass mask=None so the
            # store maps 1:1 to a single buffer_store with masking already SSA-visible.
            lse_off_masked = lse_mask.select(
                lse_off_el * fx.Int32(4), fx.Int32(0x7FFFFFFF)
            )
            buffer_ops.buffer_store(
                lse_val, lse_rsrc, lse_off_masked, mask=None, offset_is_bytes=True
            )


# Keys ``_attention_epilogue`` shares with the compute cores' kwarg dict.
_EPILOGUE_KEYS = (
    "v_hdim",
    "gqa_ratio",
    "num_q_tiles_per_wave",
    "m_tile_idx",
    "return_lse",
    "elem_dtype",
    "ptr_O",
    "ptr_LSE",
    "stride_o_seq",
    "stride_o_head",
    "stride_lse_seq",
    "stride_lse_head",
    "lse_base_elems",
    "lse_num_records_bytes",
    "q_start",
    "q_len",
    "kv_len",
    "mask_left",
    "mask_right",
    "window_left",
    "window_right",
)


def _epi_state_zeros(*, num_q_tiles_per_wave, v_hdim):
    """Type exemplar for the warp-type scf.if. Both branches overwrite it, so the
    constants are dead; the rewriter needs the names bound before the branch."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    return _epi_state(
        m_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        d_list=[fx.Float32(0.0) for _ in range(num_q_tiles)],
        o_list=[
            [fx.full(8, 0.0, fx.Float32) for _ in range(d_tiles)]
            for _ in range(num_q_tiles)
        ],
        o_lds_warp=fx.Int32(0),
    )


def _attention_epilogue(
    *,
    epi_state,
    rendezvous,  # compile-time: the multi core leaves KV copies in O's chunk
    warp_idx,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    m_tile_idx,
    return_lse,
    elem_dtype,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_base_elems,
    lse_num_records_bytes,
    q_start,
    q_len,
    kv_len,
    mask_left,
    mask_right,
    window_left,
    window_right,
):
    """The O/LSE tail, traced once per build instead of once per warp type.

    Every core hands back the same flat state -- [m, d, O_0..O_{d_tiles-1}] per q-tile
    plus the LDS chunk this wave stages O through -- and everything else here is a pure
    function of the launch, so the warp-type scf.if can close before it."""
    d_tiles = v_hdim // WMMA_M
    num_q_tiles = num_q_tiles_per_wave
    _q_epi_slots = 2 + d_tiles
    lane_idx = _lane_id()
    kv_head, q_head_idx, seq_idx = _packed_tile_indices(
        gqa_ratio, warp_idx, lane_idx, num_q_tiles, m_tile_idx
    )
    row_has_keys = []
    offset = fx.Int64(kv_len) - fx.Int64(q_len)
    for seq in seq_idx:
        lo = (
            fx.max(fx.Int64(seq) + offset - fx.Int64(window_left), fx.Int64(0))
            if mask_left
            else fx.Int64(0)
        )
        hi = (
            fx.min(
                fx.Int64(seq) + offset + fx.Int64(window_right) + fx.Int64(1),
                fx.Int64(kv_len),
            )
            if mask_right
            else fx.Int64(kv_len)
        )
        row_has_keys.append((lo < hi) & (seq < q_len))
    if rendezvous:
        # O's chunk halves are shared by wave pairs and still hold the trailing dead KV
        # copies; each half drained only its own, so the pair meets before the ds_writes.
        _bare_barrier()
    _store_o_lse(
        o_mgr=_o_manager(
            v_hdim=v_hdim,
            gqa_ratio=gqa_ratio,
            num_q_tiles_per_wave=num_q_tiles,
            elem_dtype=elem_dtype,
        ),
        m_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 0])
            for q_tile_idx in range(num_q_tiles)
        ],
        d_list=[
            fx.Float32(epi_state[q_tile_idx * _q_epi_slots + 1])
            for q_tile_idx in range(num_q_tiles)
        ],
        o_list=[
            [
                fx.Vector(epi_state[q_tile_idx * _q_epi_slots + 2 + d_tile_idx])
                for d_tile_idx in range(d_tiles)
            ]
            for q_tile_idx in range(num_q_tiles)
        ],
        d_tiles=d_tiles,
        num_q_tiles=num_q_tiles,
        ptr_O=ptr_O,
        stride_o_seq=stride_o_seq,
        stride_o_head=stride_o_head,
        q_start=q_start,
        q_len=q_len,
        kv_head=kv_head,
        m_tile_idx=m_tile_idx,
        warp_idx=warp_idx,
        lane_idx=lane_idx,
        o_lds_warp=fx.Int32(epi_state[num_q_tiles * _q_epi_slots]),
        seq_idx=seq_idx,
        q_head_idx=q_head_idx,
        return_lse=return_lse,
        ptr_LSE=ptr_LSE,
        lse_base_elems=lse_base_elems,
        lse_num_records_bytes=lse_num_records_bytes,
        stride_lse_seq=stride_lse_seq,
        stride_lse_head=stride_lse_head,
        row_has_keys=row_has_keys,
    )


def _zero_fill_attention(
    *,
    v_hdim,
    gqa_ratio,
    num_q_tiles_per_wave,
    m_tile_idx,
    num_heads_q,
    return_lse,
    has_sink,
    ptr_sink,
    sink_stride,
    ptr_O,
    ptr_LSE,
    stride_o_seq,
    stride_o_head,
    stride_lse_seq,
    stride_lse_head,
    lse_num_records_bytes,
    q_start,
    q_len,
    elem_dtype,
):
    """q_len>0 with kv_len==0 (cross-attention): softmax over an empty KV set, so O=0 for
    this WG's valid query rows and LSE=-inf -- or LSE=sink[head] with a sink, exp(sink)
    being the only surviving term. Flat coalesced b128 write, no WMMA layout."""
    BLOCK_M = _block_m(num_q_tiles_per_wave)
    thread_idx = _warp_id() * fx.Int32(WAVE_SIZE) + _lane_id()
    kv_head = fx.Int32(gpu.block_id("y"))
    row0 = m_tile_idx * fx.Int32(BLOCK_M)
    g = fx.Int32(gqa_ratio)
    _chunk_elems = 8  # bf16 per b128 store
    num_chunks_per_row = v_hdim // _chunk_elems  # b128 chunks per O row

    # i64: an i32 product (large total_q * stride) can overflow negative, then the
    # descriptor sign-extends it to a huge bound, defeating the 0x7FFFFFFF OOB drop.
    o_num_records_bytes = (
        fx.Int64(q_start + q_len - fx.Int32(1)) * fx.Int64(stride_o_seq)
        + fx.Int64(num_heads_q - fx.Int32(1)) * fx.Int64(stride_o_head)
        + fx.Int64(v_hdim)
    ) * fx.Int64(2)
    o_rsrc = buffer_ops.create_buffer_resource(
        ptr_O, num_records_bytes=o_num_records_bytes
    )
    zero_o = fx.full(_chunk_elems, 0.0, elem_dtype)
    for r in range(BLOCK_M * num_chunks_per_row // BLOCK_SIZE):
        chunk_idx = (
            fx.Int32(r * BLOCK_SIZE) + thread_idx
        )  # flat b128-chunk index this round
        packed_row_idx = row0 + chunk_idx // fx.Int32(num_chunks_per_row)
        d = (chunk_idx % fx.Int32(num_chunks_per_row)) * fx.Int32(_chunk_elems)
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        off = (q_start + seq) * stride_o_seq + head * stride_o_head + d
        off_masked = (seq < q_len).select(off * fx.Int32(2), fx.Int32(0x7FFFFFFF))
        buffer_ops.buffer_store(
            zero_o, o_rsrc, off_masked, mask=None, offset_is_bytes=True
        )

    if return_lse:
        lse_rsrc = buffer_ops.create_buffer_resource(
            ptr_LSE, num_records_bytes=lse_num_records_bytes
        )
        packed_row_idx = row0 + thread_idx  # one LSE per packed row, one row per thread
        seq = packed_row_idx // g
        head = kv_head * g + packed_row_idx % g
        if has_sink:
            lse_val = _load_sink_logit(ptr_sink, head, sink_stride)
        else:
            lse_val = fx.Float32(float("-inf"))
        off = (q_start + seq) * stride_lse_seq + head * stride_lse_head
        lse_valid = (seq < q_len) & (fx.ptrtoint(ptr_LSE) != fx.Int64(0))
        off_masked = lse_valid.select(off * fx.Int32(4), fx.Int32(0x7FFFFFFF))
        if BLOCK_M < BLOCK_SIZE:
            off_masked = (thread_idx < fx.Int32(BLOCK_M)).select(
                off_masked, fx.Int32(0x7FFFFFFF)
            )
        buffer_ops.buffer_store(
            lse_val, lse_rsrc, off_masked, mask=None, offset_is_bytes=True
        )


# ============================================================================
# Builder — one device kernel per (layout, config)
# ============================================================================


def kv_split_bytes(qk_hdim, v_hdim, n_block, elem_dtype):
    """Bytes one half of a 2-way-split K and V tile occupies, straight from the active
    managers -- n_block//KV_LDS_SPLITS rows of hdim*sizeof(elem) plus their per-row pad
    (16 B for K, 32 B for V)."""
    k_cls = KManagerV2 if USE_TDM_LOADER else KManagerV1
    v_cls = VManagerV2 if USE_TDM_LOADER else VManagerV1
    k_mgr = k_cls(qk_hdim=qk_hdim, n_block=n_block, elem_dtype=elem_dtype)
    v_mgr = v_cls(v_hdim=v_hdim, n_block=n_block, elem_dtype=elem_dtype)
    return (
        k_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
        v_mgr.get_lds_size_in_byte() // KV_LDS_SPLITS,
    )


def pick_n_block(qk_hdim, v_hdim, elem_dtype):
    """Widest n_block from N_BLOCK_PREF whose split K and V tiles each still fit one
    LDS_CHUNK_BYTES chunk and whose hdim is within N_BLOCK_WIDE_MAX_QK_HDIM. At bf16 that
    is 128 for qk_hdim 128 and 64 for 192/256."""
    for candidate_n_block in N_BLOCK_PREF:
        if candidate_n_block > DEFAULT_N_BLOCK and qk_hdim > N_BLOCK_WIDE_MAX_QK_HDIM:
            continue
        if (
            max(kv_split_bytes(qk_hdim, v_hdim, candidate_n_block, elem_dtype))
            <= LDS_CHUNK_BYTES
        ):
            return candidate_n_block
    raise ValueError(
        f"no n_block in {N_BLOCK_PREF} fits the {LDS_CHUNK_BYTES}B chunk "
        f"(qk_hdim={qk_hdim}, v_hdim={v_hdim})"
    )
