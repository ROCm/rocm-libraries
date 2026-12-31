# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The direct convolution AOT grid: which kernels the cache builds, and how one
of them is built.

:data:`DIRECT_CAPABILITIES` (what each binary is baked for) times the tuning
grids (what it is tuned with) is every direct kernel the cache holds;
:func:`direct_job_for_identity` reads the job back off one identity and
:func:`direct_kernel_for_job` turns it into kernel IR. Enumerating in parallel,
compiling and planning launches is :mod:`benchmarks.common.direct_kernel_sweep`;
this module sits below ``dispatch`` so the dispatcher can build a registered
instance itself.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from kernels.conv.aot_jobs import BuildJob
from kernels.conv.direct_variants import (
    DIRECT_DEPTHWISE_WIN_FWD as _DW_WIN_FWD,
    DIRECT_DGRAD_PATCH_WMMA as _DGRAD_PATCH,
    DIRECT_DGRAD_PP_MFMA as _DGRAD_PP_MFMA,
    DIRECT_DGRAD_SMALLC_WMMA as _DGRAD_SMALLC,
    DIRECT_DGRAD_SMALLC_MFMA as _DGRAD_SMALLC_MFMA,
    DIRECT_DGRAD_WMMA as _DGRAD_WMMA,
    DIRECT_DEPTHWISE_TILED_DGRAD as _DW_TILED_DGRAD,
    DIRECT_DEPTHWISE_SPATIAL_DGRAD as _DW_SPATIAL_DGRAD,
    DIRECT_DW_FWD_WMMA as _DW_FWD_WMMA,
    DIRECT_FWD_GSTREAM_WMMA as _FWD_GSTREAM,
    DIRECT_FWD_TAPOUTER_WMMA as _FWD_TAPOUTER,
    DIRECT_FWD_SMALLC_WMMA as _FWD_SMALLC,
    DIRECT_FWD_SMALLC_MFMA as _FWD_SMALLC_MFMA,
    DIRECT_FWD_SMALLK_MFMA as _FWD_SMALLK_MFMA,
    DIRECT_FWD_FLEX_MFMA as _FWD_FLEX_MFMA,
    DIRECT_DGRAD_FLEX_MFMA as _DGRAD_FLEX_MFMA,
    DIRECT_DGRAD_TRANSPOSE_RTC as _TRANSPOSE_RTC,
    DIRECT_FWD_PP_MFMA as _FWD_PP_MFMA,
    DIRECT_FWD_SMALLK_WMMA as _FWD_SMALLK,
    DIRECT_FWD_WMMA as _FWD_WMMA,
    DIRECT_GROUPED_HALO as _GROUPED_HALO,
    DIRECT_HALO_VARIANTS as _HALO_VARIANTS,
    DIRECT_MFMA_DGRAD as _MFMA_DGRAD,
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_WGRAD,
    DIRECT_NCHW_DW_FWD,
    DIRECT_NCHW_DW_DGRAD,
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
    check_direct_layout,
    variant_layout,
    DIRECT_SPLIT_REDUCE as _SPLIT_REDUCE,
    DIRECT_FWD_RR_MFMA as _FWD_RR_MFMA,
    DIRECT_FWD_RR_WFMT as _RR_WFMT,
    DIRECT_FWD_TAP1D_MFMA as _FWD_TAP1D_MFMA,
    DIRECT_FWD_ROWSTREAM_MFMA as _FWD_ROWSTREAM_MFMA,
    direct_spec_takes_target_wave,
    DIRECT_WGRAD_FOLD as _WGRAD_FOLD,
    DIRECT_WGRAD_SLAB_FOLD as _WGRAD_SLAB_FOLD,
    DIRECT_WGRAD_FOLDED as _WGRAD_FOLDED,
    PER_AXIS_PAD_VARIANTS,
    direct_wgrad_fold_knobs,
    dgrad_rtc_vgprs,
    DIRECT_WGRAD_REDUCE,
    DIRECT_WGRAD_WS_REDUCE,
    DIRECT_WGRAD_TWO_STAGE as _WGRAD_TWO_STAGE,
    direct_dgrad_weight_transforms,
    direct_mfma_knobs_reason as _mfma_knobs_reason,
    make_direct_spec as make_spec,
    select_direct_kernel_builder as _build_kernel,
    validate_direct_spec as validate_spec,
    direct_wgrad_replicas,
)
from kernels.conv.kernel_identity import DIRECTIONS, KernelIdentity

# Direction name of the forward helper kernels (shape-independent passes like
# the split-C reduction) -- found by exact identity, not by capability match.
_FWD_HELPER = "direct_fwd_helper"


# Operand dtypes the direct kernels build for. The cache is filled for one at a
# time (--compile-all --dtype); each binary records its dtype and is only
# offered to problems of that dtype. Variants without a kernel for a dtype
# (the 4c atom is fp16-only) are dropped by their spec validators.
#
# "fp32" and "tf32" both store fp32 tensors: "fp32" runs the MFMA kernels on
# the exact fp32 atoms, "tf32" feeds them TF32 operands (native XF32 on gfx942,
# BF16x3 emulation on gfx950). The scalar-FMA kernels serve both in fp32.
DIRECT_DTYPES = ("fp16", "bf16", "fp32", "tf32")
# What --compile-all builds when --dtype names none; fp32/tf32 are opt-in
# (--dtype fp32 / --dtype tf32), as for implicit GEMM.
DIRECT_COMPILE_DTYPES = ("fp16", "bf16")
DIRECT_DTYPE = "fp16"  # the default dtype
# Convolution directions the direct cache holds kernels for: all of them.
DIRECT_DIRECTIONS = DIRECTIONS


def direct_storage_dtype(dtype: str) -> str:
    """The element type of a direct problem's tensors: ``fp32`` for tf32.

    The kernels' own rule (``conv_direct_grouped._storage_dtype``), so the
    cache and the builders cannot disagree on how a dtype is stored; an
    unknown dtype raises ``ValueError``.
    """
    from kernels.common.conv_direct_grouped import _storage_dtype

    return _storage_dtype(dtype)


def direct_dtype_triple(dtype: str) -> Tuple[str, str, str]:
    """``(dtype_a, dtype_b, dtype_d)`` of a direct kernel's cache identity.

    TF32 is fp32 storage with TF32 operands at the MMA, so its triple is
    ``("tf32", "tf32", "fp32")`` -- the implicit-GEMM cache's spelling. Every
    other dtype is all three, which keeps the fp16/bf16 identities (and their
    cache hashes) exactly as they were.
    """
    direct_storage_dtype(dtype)  # reject an unknown dtype
    return ("tf32", "tf32", "fp32") if dtype == "tf32" else (dtype,) * 3


@lru_cache(maxsize=None)
def tf32_is_emulated(arch: str) -> bool:
    """Does ``arch`` run TF32 as BF16x3 emulation (gfx950) rather than as
    native XF32 (gfx942)? Asked of the catalog's 16x16 TF32 atom; an arch with
    no TF32 atom counts as native (the looser bound)."""
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
    except Exception:  # noqa: BLE001 - unknown arch: no catalog to ask
        return False
    family = "wmma" if target.wave_size == 32 else "mma"
    op = target.mma.select_largest_k(
        family=family, a_dtype="tf32", b_dtype="tf32", c_dtype="fp32", m=16, n=16
    )
    return op is not None and not op.is_native


# ---------------------------------------------------------------------------
# Tuning grids -- shared with benchmark_direct_conv's JIT sweep so the cache
# and the sweep explore the same configurations.
# ---------------------------------------------------------------------------

# Grouped forward (DirectConvSpec) and the MFMA dgrad's fprop pass.
BLOCK_Q = (16, 32)
BLOCK_GROUPS = (1, 2, 4, 8, 16)
DOUBLE_BUFFER = (True, False)
# Grouped forward K-atom width for fp32-storage problems only (fp32/tf32):
# fold_k32 reduces 32 channels per atom (cpg % 32 == 0), else 16.
GROUPED_FOLD_K32 = (False, True)
# Depthwise (cpg == 1) forward and dgrad.
# block_w=32 is omitted from both directions: across the depthwise corpus, at
# both dtypes, it never won a single geometry -- every shape whose best config
# used a wide block_w landed on 8 or 16 -- while still costing a quarter of the
# candidate builds and tuning launches.
#
# The surviving values differ by direction, because the two directions do not
# have the same fallback.  Forward is overwhelmingly a block_w=4 story: the
# column-streamed variant (its own grid below) covers the wide-block cases, so
# the preloading kernel rarely needs to go wide, and the few shapes that do go
# wide land on 16 rather than 8.  Dropping 8 from the forward grid is therefore
# free, while dropping 16 is not.  Dgrad has no second variant to fall back on,
# so its tail keeps both 8 and 16 -- dropping either regresses small-spatial /
# large-filter shapes, 8 the more severely of the two.  Dgrad also carries 7:
# it tiles the 7- and 14-wide maps of the 7x7 depthwise stages without a
# ragged edge, and on those it beats every power of two (14 never did).
# Neither tuple is reducible further without giving up a shape's best config.
DW_BLOCK_W_FWD = (4, 16)
DW_BLOCK_W_DGRAD = (4, 7, 8, 16)
# Channel-packed depthwise dgrad: (cpl, block_w values, block_waves values).
# Two channels per lane win on most layers; the wider packs only on a few.
DW_DGRAD_CPL_GRID = (
    (2, (4, 7, 8), (1, 2, 4)),
    (4, (4,), (1, 2)),
    (8, (4, 8), (1, 4)),
)
# Spill gate of the channel-packed depthwise dgrad grid (see
# _dw_dgrad_packed_spills): the live-register estimate past which the compiled
# grid spills. Calibrated by compiling every cpl > 1 entry: on gfx942 / gfx950
# each entry estimated past 288 overflows the 256 architectural VGPRs (most of
# them to scratch), and on gfx1151 / gfx1201 each one spills to scratch, while
# the entries at or below it compile spill-free bar a single register on a few.
# gfx1250 gives a lane of a block of up to two waves far more registers and
# spills only in four-wave blocks, past 448.
DW_DGRAD_PACKED_LIVE_BUDGET = 288
DW_DGRAD_PACKED_LIVE_BUDGET_GFX1250 = 448
# Rotated-filter depthwise dgrad through the output-stationary kernel: wide
# tiles amortize the KW-1 column halo of the large filters it serves.
DW_TILED_DGRAD_BLOCK_W = (4, 8, 16, 32)
DW_TILED_DGRAD_BLOCK_H = (1, 2, 3, 4, 7)
DW_TILED_DGRAD_BLOCK_WAVES = (1,)
DW_BLOCK_WAVES = (1, 2, 4)
# Row tiles of the small-group spatial forward (0 = whole image per block):
# few-channel maps with a small batch (C3 480x640, N 7) put < 1 wave per CU
# on the whole-image walk.
DW_SPATIAL_BLOCK_H = (16, 32, 64)
# Row tiles of the small-group spatial kernel on grid y (row_tile output rows
# per block; the alternative to block_h's grid-z tiles): a few-image launch of
# whole-image blocks leaves most SIMDs idle (C=3 640-wide, N7: 112 blocks); the
# KH - stride halo rows each block re-reads cost ~(KH - 1) / row_tile more
# input traffic.
DW_SPATIAL_ROW_TILE = (128, 160)
# Output-stationary depthwise forward. Widths and heights of 7 and 14 tile the
# 7/14/28/56-wide feature maps of the common CNN stages without a ragged edge;
# the spec validator drops the tiles that overflow the register budget and the
# unrolled loops that would take long to compile.
DW_TILED_BLOCK_W = (4, 7, 8, 14, 16)
DW_TILED_BLOCK_H = (1, 2, 4, 7)
DW_TILED_BLOCK_WAVES = (1, 2)
DW_TILED_UNROLL = (False, True)
# Channel-packed depthwise forward (cpl > 1: every lane owns cpl adjacent
# channels, vector loads/stores and packed f32 FMAs): (cpl, block_w values,
# block_waves values) for the weight-preloading kernel, and the tiles of the
# output-stationary kernel (cpl 2; its tiles shrink with the packed registers).
# The packed row-streaming kernel wins the large-batch layers, the tiled one
# the stride-2 layers.
DW_FWD_CPL_GRID = (
    (2, (2, 4, 7, 8), (1, 2, 4)),
    (4, (4,), (1, 2)),
)
DW_TILED_CPL = 2
# Packed row-streaming forward with stride_skip (stride > 1 only): output-row
# accumulators only, so the wider tiles that cut the column halo re-read fit.
DW_FWD_SS_GRID = (
    (2, (2, 4, 7), (1, 2, 4)),
    (4, (4,), (1, 2)),
)
# Packed row-streaming forward in row blocks (cpl 2; stride_skip at stride >
# 1): (block_h values, block_w values, block_waves values). Few-image or
# short-map launches of whole-image blocks hide too little of the row
# stream's latency.
DW_FWD_ROWBLOCK_GRID = ((14,), (4,), (1,))

# Column-streamed depthwise forward. It keeps only ``block_h*block_w + KH`` f32
# live per lane instead of ``KH*KW + KH*block_w``, so its sweet spot sits at far
# smaller block_w than the weight-preloading kernel's. block_h is the output-row
# tile: the row loop is unrolled at build time, so the tile height is a
# capability while the image height stays a kernarg. Pairs whose band does not
# fit the arch's live-f32 budget are dropped by the spec validator.
#
# Measured on gfx950 over 15 depthwise shapes (3x3..11x11, stride 1 and 2,
# 7x7..112x112 images, large enough batches to clear launch latency): block_w
# 8/16/32 never won a shape, and this 3x3x3 grid matches the best of the full
# 3x6x3 grid on every one. All three block_h values are needed -- dropping 32
# costs up to 16% on a shape, dropping 8 up to 74%.
DW_COL_BLOCK_W = (1, 2, 4)
DW_COL_BLOCK_H = (8, 16, 32)
# Windowed depthwise dgrad (direct_depthwise_dgrad_win, stride 1). Its row
# loop is unrolled over a tile of block_h dX rows, so the tile is a knob while
# the image height stays a kernarg. The cache carries the image of the tile
# policy rather than a product: a tile that keeps a small feature map whole
# (block_w == block_h, the 7..16-wide maps of the late CNN stages), and
# narrower column tiles over row chunks for taller maps. block_waves covers
# small channel counts (1) and the 256-channel block (4 waves of single
# channels, 2 of channel pairs). Small filters (KW == 3) also get packed
# channel pairs; wider ones pair their taps on fdot2 where the arch has it.
DW_WIN_TILES = (
    (7, 7),
    (8, 8),
    (12, 12),
    (14, 14),
    (16, 16),
    (7, 14),
    (8, 14),
    (8, 16),
    (7, 28),
)
DW_WIN_WAVES = (1, 4)
DW_WIN_PAIR_WAVES = (2,)
# Statically unrolled FMAs per lane the cache builds at most (the validator
# allows more; past this the compile time grows without a matching win).
DW_WIN_UNROLL_BUDGET = 1 << 14
# Toeplitz MFMA form: "same"-padded filters, images folded 1/2/4 per tile,
# 4- and 8-wave blocks, and row tiles that keep up to 16-row maps whole or
# chunk taller ones. The wave32 WMMA form also takes 3x3, for the narrow
# (16-channel) and 30x30 depthwise dgrad layers where the scalar windowed form
# loses to it (see _dw_win_policy_reason).
DW_WIN_MFMA_FILTERS = (5, 7, 9)
DW_WIN_MFMA_FOLDS = (1, 2, 4)
DW_WIN_MFMA_WAVES = (4, 8)
DW_WIN_MFMA_BLOCK_H = (4, 7, 8, 12, 14, 16)
# Taller row tiles for the wave32 WMMA form only (gfx1250): they keep 28- and
# 32-row maps whole or chunk the large ones in fewer tiles. The gfx950 MFMA
# grid stays at DW_WIN_MFMA_BLOCK_H.
DW_WIN_WMMA_BLOCK_H = (28, 32)
DW_WIN_MFMA_PREFETCH = 2
# ... and the "valid" 7x7 (the late-stage 7x7-map layers, a 1x1 dY): (KH, PAD).
DW_WIN_MFMA_VALID_CAPS = ((7, 0),)
# WIP: depthwise (cpg 1) 3x3 / 5x5 blocks of 2, 6, 12 and
# 16 waves (channel blocks that divide 48- and 96-channel multiples) and a
# third prefetched row on the 4- and 8-wave blocks.
DW_WIN_MFMA_EXTRA_FILTERS = (3, 5)
DW_WIN_MFMA_EXTRA_WAVES = (2, 6, 12, 16)
DW_WIN_MFMA_EXTRA_PREFETCH = 3
# WIP: tall row tiles (whole 24..32-row maps, half a 56/60-row one; 56 rows
# for 3x3 only, the unroll budget) on the same blocks.
DW_WIN_MFMA_TALL_BLOCK_H = (24, 28, 30, 32, 56)
DW_WIN_MFMA_TALL_WAVES = (4, 6, 8, 12, 16)


def _dw_win_mfma_extra(caps) -> tuple:
    """(block_waves, prefetch_rows) pairs the WIP extends the depthwise
    Toeplitz grid with (none for grouped or other filters)."""
    if caps is None or caps.cpg > 1 or caps.KH not in DW_WIN_MFMA_EXTRA_FILTERS:
        return ()
    if caps.PAD != _same_pad(caps.KH):
        return ()
    return tuple((w, DW_WIN_MFMA_PREFETCH) for w in DW_WIN_MFMA_EXTRA_WAVES) + tuple(
        (w, DW_WIN_MFMA_EXTRA_PREFETCH) for w in DW_WIN_MFMA_WAVES
    )


def _dw_win_mfma_tall(caps) -> tuple:
    """(block_waves, block_h) pairs of the WIP tall row tiles."""
    if not _dw_win_mfma_extra(caps):
        return ()
    return tuple(
        (w, h)
        for w in DW_WIN_MFMA_TALL_WAVES
        for h in DW_WIN_MFMA_TALL_BLOCK_H
        if h % caps.stride == 0 and (h < 56 or caps.KH == 3)
    )


# WIP: grouped (cpg > 1) stride-1 row tiles that split small odd images
# (25x25: 13 + 12, or the whole image) instead of 14 + 11 of 14.
DW_WIN_GRP_EXTRA_BLOCK_H = (5, 9, 13, 25)
# The forward pass on the same Toeplitz MFMA kernel (rotated filter,
# direct_depthwise_win): "same"-padded square filters, stride 1.
DW_WIN_FWD_FILTERS = (3, 5, 7, 9)
# ... and its grouped form (cpg = kpg, the ResNeXt 3x3 layers).
DW_WIN_FWD_G8_FILTERS = (3,)
DW_WIN_FWD_GROUP_CH = (8, 16, 24, 32, 40, 48, 56, 64)
# ... and with 4 channels per group (2 groups per 8-channel chunk, the
# block-diagonal A rows); stride 1 only (the corpus' cpg 4 rows).
DW_WIN_FWD_SUB_GROUP_CH = (4,)
# WIP: dense channel form (``dense``) twins of the grouped fwd / dgrad cells
# for these group sizes (16 channels per wave, a wave pair per group).
DW_WIN_DENSE_CPG = (32,)
DW_WIN_DENSE_WAVES = (2, 4, 8)
# Toeplitz WMMA depthwise forward (direct_dw_fwd_wmma, stride 1, wave32):
# "same"-padded 3x3..7x7 plus "valid" 7x7 (a 9x9's register-resident
# fragments overflow the budget). Tiles from 1 row (small maps, many blocks)
# to a whole 56/64-row map.
DW_FWD_WMMA_CAPS = ((3, 1), (5, 2), (7, 3), (7, 0))
DW_FWD_WMMA_FOLDS = (1, 2, 4)
DW_FWD_WMMA_WAVES = (2, 4, 8, 16)
DW_FWD_WMMA_BLOCK_H = (1, 2, 4, 7, 8, 12, 14, 16, 28, 32, 56, 64)
DW_FWD_WMMA_PREFETCH = (2, 3, 4)
# 4c dgrad (direct_grouped_dgrad_4c, cpg = kpg = 4): the 4x4x4 MFMA kernel on
# the transposed problem with fused weights. The cache carries the image of
# the 4c dispatch policy -- the (4, 16) tile with gathered weights, LDS-staged
# weights (gfx950) and the row-staged form (gfx950) -- plus a small
# neighbourhood of wider column and group tiles. The row-staged form takes one
# q wave per 4 columns (waves_q = block_q / 4).
DGRAD_4C_BLOCK_Q = (4, 8, 16)
DGRAD_4C_BLOCK_GROUPS = (16, 32, 64)
# (dgrad_weights_lds, stage_rows); the validator drops the LDS forms on
# targets without transpose LDS reads.
DGRAD_4C_FORMS = ((False, False), (True, False), (True, True))
# Fused-weight generic dgrad (direct_grouped_dgrad_fused): the generic
# forward row stream on the transposed problem reading the original weights
# in its prologue (gathered, or LDS-staged transpose reads on gfx950). The
# cache carries the image of the generic direct dgrad policy per capability
# (see _dgrad_fused_policy_reason) rather than a product: 16-column strips
# (32 on H-tiled images with wide channel groups), block_groups at or below
# the policy's per-channel row (halved for 5x5/7x7), and the tile heights a
# tiled or whole-image pick maps to -- a pick that streamed the whole image
# takes the smallest tile at least as tall, and the row guard skips the MFMA
# work of the rows past it.
DGRAD_FUSED_FILTERS = (1, 3, 5, 7)
DGRAD_FUSED_CHANNELS = (4, 8, 12, 16, 20, 24, 28, 32)
DGRAD_FUSED_BLOCK_Q = (16, 32)
DGRAD_FUSED_BLOCK_GROUPS = (1, 2, 4)
DGRAD_FUSED_BLOCK_H = (4, 8, 16, 32)
# Tile heights of 5x5 / 7x7 filters: the policy always tiles them by 4 rows
# (8 covers a whole image of up to 8 rows).
DGRAD_FUSED_BLOCK_H_LARGE = (4, 8)
# Preloaded weight registers up to which the policy adds the waves_per_eu
# hint (16-wide atoms only).
DGRAD_FUSED_WPE = 4
DGRAD_FUSED_WPE_MAX_VGPRS = 36
# The policy's row-stream stack (square channel groups, 16-column strips,
# waves_m = 2 not valid): the two-row prefetch with the LDS-only row barrier
# and the XCD row-band order, plus (lds_pad, stage_out) -- the policy tries
# (pad, staged), (pad, unstaged), (0, unstaged) and keeps the first that
# does not add launch rounds, a shape-dependent choice, so all three are
# cached. ``pad`` is DGRAD_FUSED_LDS_PAD when a staged input column is an
# even number of 16-byte units, else 0. None is the spec without the stack.
DGRAD_FUSED_PREFETCH_ROWS = 2
# Tile heights the policy only reaches through whole-image picks (it tiles
# with 4 and 8 rows): those entries also leave the workgroup once the image
# is done (row_exit), so a short image skips the tile's dead rows.
DGRAD_FUSED_EXIT_BLOCK_H = (16, 32)
DGRAD_FUSED_LDS_PAD = 8
DGRAD_FUSED_STREAM = (None, (0, False), (0, True), (8, False), (8, True))
_DGRAD_FUSED_STREAM_KEYS = (
    "prefetch_rows",
    "lds_only_sync",
    "xcd_tiles",
    "lds_pad",
    "stage_out",
)
# Grouped scalar-FMA dgrad.
DGRAD_BLOCK_Q = (4, 8, 16, 32)
# MFMA dgrad fprop pass: output rows per block, then
# (waves_q, waves_k, runtime_k_loop, persistent_grid, fold_k32).
DGRAD_BLOCK_H = (8, 16)
DGRAD_WAVES = (
    (1, 1, False, False, False),
    (1, 4, False, False, False),
    # A 2-way split of the 16-channel atoms: even atom counts 4 does not
    # divide (kpg 96, 160, 224, ...) get a preloading config too.
    (1, 2, False, False, False),
    # runtime_k_loop: one K-atom at a time -> low VGPR use, more blocks/CU.
    (1, 4, True, False, False),
    (1, 2, False, False, True),
    (1, 6, False, False, True),
)


def dgrad_waves(dtype: str) -> Tuple[Tuple[int, int, bool, bool, bool], ...]:
    """The MFMA dgrad fprop-pass waves grid for problem dtype ``dtype``.

    fp16/bf16 get :data:`DGRAD_WAVES` as is. fp32-storage problems (fp32 and
    tf32) also get the K-32 fold of every unfolded entry: gfx950's emulated
    TF32 atom is K-32 wide, so an unfolded (16-channel) atom is zero-padded to
    it, and :func:`tf32_narrow_reason` keeps the padded one only where the
    fold cannot run the shape.
    """
    if direct_storage_dtype(dtype) != "fp32":
        return DGRAD_WAVES
    out = list(DGRAD_WAVES)
    for wq, wk, rk, pg, k32 in DGRAD_WAVES:
        if not k32 and (wq, wk, rk, pg, True) not in out:
            out.append((wq, wk, rk, pg, True))
    return tuple(out)


# Direct wgrad (DirectConvWgradSpec): (waves_k, waves_c, waves_q). The JIT
# sweep tries waves_c in {1, 2, ceil(cpg/16)}; with runtime channels the cache
# cannot know cpg, so it carries the ceil(cpg/16) values of the common channel
# counts and plan_for drops the ones wider than a problem's channel tiles.
WGRAD_WAVES_FIXED = (
    (1, 1, 1),
    (2, 1, 1),
    (4, 1, 1),
    (6, 1, 1),
    (8, 1, 1),
    (2, 1, 2),
    (4, 1, 2),
    (1, 2, 1),
    (2, 2, 1),
    (4, 2, 1),
)
WGRAD_WAVES_C_WIDE = (3, 4, 6, 8, 12, 16)
WGRAD_WAVES_K_WIDE = (1, 2, 4)
WGRAD_HPB = (30, 60, 120)
# Stem dgrad (direct_dgrad_patch_wmma / direct_dgrad_smallc_wmma): the patch
# sizes of the patch embeddings the cache serves.
DGRAD_PATCH_SIZES = (4, 14, 16)
# (filter, pad, stride, C) of the overlapping stems the cache serves.
DGRAD_SMALLC_STEMS = ((3, 1, 1, 4), (3, 1, 2, 3), (7, 3, 2, 3))
# dgrad_patch_wmma: (waves_c, waves_p, tiles_c, tiles_p, tile_w, r_blk, ck,
# prefetch). Each tuple fits one block_c = r_blk*P*C (validated per patch
# size; the rest drop out): the best few per patch size of a tuning sweep.
DGRAD_PATCH_KNOBS = (
    (1, 2, 3, 4, 32, 4, 32, True),
    (1, 2, 3, 4, 32, 4, 64, True),
    (1, 4, 3, 2, 32, 4, 64, True),
    (2, 1, 3, 8, 16, 2, 64, True),
    (2, 2, 3, 8, 16, 2, 64, True),
    (2, 4, 3, 4, 16, 2, 64, True),
    (3, 1, 1, 8, 16, 4, 32, True),
    (3, 1, 1, 8, 32, 4, 32, False),
    (3, 1, 1, 8, 32, 4, 32, True),
    (3, 4, 1, 2, 16, 4, 64, True),
    (4, 2, 5, 4, 32, 7, 32, False),
    (4, 2, 6, 4, 8, 8, 32, False),
    (4, 2, 6, 4, 16, 8, 32, False),
    (4, 4, 6, 4, 16, 8, 32, False),
    (8, 2, 5, 4, 32, 14, 32, False),
    (8, 2, 5, 4, 32, 14, 32, True),
)
# dgrad_smallc_mfma (gfx950): (filter, pad, C) of the small-C stride-1 dgrad
# layers it serves, and its (waves, out_h, out_w, ck) tiles.
DGRAD_SMALLC_MFMA_CAPS = ((3, 1, 4), (3, 1, 8), (3, 1, 16))
DGRAD_SMALLC_MFMA_KNOBS = (
    (4, 4, 16, 64),
    (4, 8, 16, 64),
    (4, 4, 32, 64),
    (4, 8, 8, 64),
    (8, 8, 32, 64),
    (2, 4, 16, 64),
    (4, 8, 8, 128),
)
# dgrad_smallc_wmma: (waves_c, waves_p, tiles_c, tiles_p, out_h, out_w, ck,
# prefetch); the best few per stem of a tuning sweep.
DGRAD_SMALLC_KNOBS = (
    (1, 3, 3, 8, 8, 32, 64, True),
    (1, 4, 3, 6, 8, 32, 64, True),
    (1, 5, 3, 5, 8, 32, 64, True),
    (1, 7, 3, 3, 16, 16, 64, True),
    (2, 4, 1, 5, 32, 32, 32, False),
    (2, 4, 1, 5, 32, 32, 32, True),
    (2, 4, 5, 6, 32, 32, 32, True),
    (2, 4, 5, 6, 32, 32, 64, True),
    (2, 6, 1, 6, 32, 64, 32, True),
    (2, 6, 5, 4, 32, 32, 64, True),
    (3, 3, 1, 8, 16, 16, 64, True),
    (3, 5, 1, 5, 8, 32, 64, True),
)
# Wave32 WMMA direct dgrad (direct_dgrad_wmma): (waves_c, waves_p, tiles_c,
# tiles_p, tile_w, tile_n, ck, stages, prefetch), prefetch builds with the
# iterative-ilp scheduler. The union of the five best configurations per
# shape of a tuning sweep over the dense and grouped (cpg >= 8) stride-1 3x3
# dgrad layers of the reference workloads; each binary serves any extent and
# channel count, and the per-problem tile-efficiency check
# (direct_spec_for_problem) drops the ones a shape would mostly pad.
DGRAD_WMMA_KNOBS = (
    (1, 2, 1, 4, 8, 1, 32, 3, True),
    (1, 2, 1, 4, 16, 1, 32, 3, True),
    (1, 2, 1, 4, 32, 1, 32, 3, True),
    (1, 2, 4, 4, 8, 1, 64, 3, True),
    (1, 2, 4, 4, 16, 1, 64, 2, True),
    (1, 2, 4, 4, 16, 1, 64, 3, True),
    (1, 4, 1, 4, 16, 1, 32, 2, True),
    (1, 4, 1, 4, 16, 2, 32, 3, True),
    (1, 4, 1, 4, 32, 1, 32, 3, True),
    (1, 4, 1, 8, 16, 2, 32, 2, False),
    (1, 4, 1, 8, 16, 2, 32, 2, True),
    (1, 4, 2, 2, 8, 2, 32, 2, True),
    (1, 4, 2, 4, 16, 1, 32, 2, False),
    (1, 4, 2, 8, 16, 2, 32, 2, False),
    (1, 4, 2, 8, 16, 2, 32, 2, True),
    (1, 4, 4, 4, 16, 1, 32, 2, True),
    (1, 4, 4, 4, 16, 1, 64, 2, True),
    (1, 4, 4, 4, 16, 2, 64, 2, True),
    (1, 4, 4, 4, 32, 1, 32, 2, True),
    (1, 4, 4, 4, 32, 2, 32, 2, True),
    (1, 4, 4, 6, 16, 1, 32, 2, False),
    (1, 4, 4, 6, 16, 1, 32, 2, True),
    (1, 4, 4, 6, 16, 1, 64, 2, True),
    (1, 4, 4, 6, 16, 2, 32, 2, True),
    (1, 4, 4, 6, 16, 2, 64, 2, True),
    (1, 4, 4, 6, 32, 1, 32, 2, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True),
    (1, 4, 4, 6, 32, 1, 64, 2, True),
    (1, 4, 4, 6, 32, 2, 64, 2, True),
    (1, 4, 8, 4, 16, 1, 32, 2, True),
    (1, 4, 8, 4, 32, 1, 32, 2, True),
    (1, 4, 8, 4, 64, 1, 32, 2, True),
    (1, 7, 2, 7, 28, 1, 32, 2, False),
    (1, 8, 1, 2, 8, 4, 32, 2, False),
    (1, 8, 1, 2, 8, 4, 32, 2, True),
    (1, 8, 1, 2, 8, 4, 32, 3, False),
    (1, 8, 1, 2, 8, 4, 32, 3, True),
    (1, 8, 1, 4, 16, 2, 32, 2, False),
    (1, 8, 1, 4, 16, 2, 32, 2, True),
    (1, 8, 2, 2, 8, 4, 32, 2, True),
    (1, 8, 2, 4, 16, 2, 32, 2, False),
    (1, 8, 2, 4, 16, 2, 32, 2, True),
    (2, 2, 2, 4, 16, 1, 64, 2, True),
    (2, 2, 2, 4, 16, 1, 64, 3, True),
    (2, 2, 4, 4, 8, 2, 32, 3, True),
    (2, 2, 4, 4, 16, 1, 32, 3, True),
    (2, 2, 4, 6, 16, 1, 32, 2, True),
    (2, 2, 4, 6, 16, 1, 32, 3, True),
    (2, 2, 4, 6, 32, 1, 32, 2, True),
    (2, 2, 4, 8, 32, 1, 32, 2, True),
    (2, 2, 4, 8, 64, 1, 32, 2, True),
    (2, 4, 2, 4, 16, 1, 64, 2, True),
    (2, 4, 2, 4, 16, 2, 64, 2, True),
    (2, 4, 2, 8, 32, 1, 32, 2, True),
    (2, 4, 4, 6, 4, 4, 32, 2, True),
    (2, 4, 4, 6, 8, 2, 32, 2, False),
    (2, 4, 4, 6, 8, 2, 32, 2, True),
    (2, 4, 4, 6, 8, 4, 32, 2, True),
    (2, 4, 4, 6, 16, 1, 32, 2, True),
    (2, 4, 4, 6, 64, 1, 32, 2, True),
    (2, 4, 4, 8, 16, 1, 32, 2, True),
    (2, 4, 4, 8, 16, 2, 32, 2, True),
    (2, 4, 4, 8, 16, 4, 32, 2, True),
    (2, 4, 4, 8, 32, 1, 32, 2, True),
    (2, 4, 4, 8, 32, 2, 32, 2, True),
    (2, 4, 4, 8, 32, 4, 32, 2, True),
    (2, 4, 4, 8, 64, 1, 32, 2, True),
    (2, 4, 6, 4, 16, 1, 32, 2, True),
    (2, 4, 6, 4, 16, 2, 32, 2, True),
    (2, 4, 6, 4, 32, 1, 32, 2, True),
    (4, 2, 2, 8, 16, 1, 32, 2, True),
    (4, 2, 2, 8, 16, 1, 32, 3, False),
    (4, 2, 2, 8, 16, 1, 32, 3, True),
    (4, 2, 2, 8, 32, 1, 32, 2, True),
)

# Split-barrier configurations of direct_dgrad_wmma: (waves_c, waves_p,
# tiles_c, tiles_p, tile_w, tile_n, ck, stages, prefetch, wave_epilogue), all
# with split_barrier=True; prefetch builds with the iterative-ilp scheduler.
# The best configurations per shape of a tuning sweep over the dense stride-1
# 3x3 dgrad layers, including tiles whose width is not a power of two (24, 28,
# 40, 56: whole rows of the 24/28/40/56-wide maps, no padded columns).
DGRAD_WMMA_SB_KNOBS = (
    (1, 2, 1, 4, 16, 1, 32, 3, True, True),
    (1, 4, 3, 7, 16, 2, 32, 2, True, True),
    (1, 4, 3, 7, 32, 1, 32, 2, True, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, True),
    (1, 4, 4, 6, 16, 1, 32, 2, True, False),
    (1, 4, 4, 6, 16, 1, 32, 2, True, True),
    (1, 4, 4, 6, 16, 2, 32, 2, True, True),
    (1, 4, 4, 6, 32, 1, 32, 2, True, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True, True),
    (1, 4, 8, 4, 16, 1, 32, 2, True, True),
    (1, 5, 4, 5, 40, 1, 32, 2, True, True),
    (1, 7, 3, 7, 16, 1, 32, 2, True, True),
    (1, 7, 4, 7, 14, 1, 32, 2, True, True),
    (1, 7, 4, 7, 28, 1, 32, 2, True, False),
    (1, 7, 4, 7, 28, 1, 32, 2, True, True),
    (1, 7, 4, 10, 56, 1, 32, 2, False, False),
    (1, 8, 3, 9, 32, 2, 32, 2, True, False),
    (1, 8, 4, 6, 24, 4, 32, 2, True, False),
    (1, 8, 4, 6, 24, 4, 32, 2, True, True),
    (1, 8, 4, 6, 32, 1, 32, 2, True, True),
    (1, 8, 4, 8, 16, 1, 32, 2, True, True),
    (1, 8, 4, 8, 32, 1, 32, 2, True, True),
    (1, 8, 4, 8, 64, 1, 32, 2, True, True),
    (1, 8, 4, 9, 24, 1, 32, 2, False, True),
    (1, 8, 8, 5, 16, 1, 32, 2, False, False),
    (1, 8, 8, 5, 16, 1, 32, 2, False, True),
    (1, 8, 8, 5, 64, 1, 32, 2, False, False),
    (2, 2, 2, 4, 16, 1, 64, 3, True, False),
    (2, 2, 4, 4, 8, 2, 32, 3, True, False),
    (2, 2, 4, 4, 8, 2, 32, 3, True, True),
    (2, 2, 4, 6, 16, 1, 32, 2, True, False),
    (2, 2, 4, 6, 16, 1, 32, 2, True, True),
    (2, 2, 4, 8, 16, 1, 32, 2, True, False),
    (2, 2, 4, 8, 16, 1, 32, 2, True, True),
    (2, 2, 4, 8, 32, 1, 32, 2, True, True),
    (2, 4, 4, 8, 16, 1, 32, 2, True, False),
    (2, 4, 4, 8, 16, 1, 32, 2, True, True),
    (2, 4, 4, 8, 32, 1, 32, 2, True, True),
    (2, 4, 4, 10, 16, 1, 32, 2, False, True),
    (2, 4, 4, 10, 64, 1, 32, 2, False, False),
    (2, 4, 6, 4, 16, 1, 32, 2, True, False),
    (2, 4, 6, 4, 16, 1, 32, 2, True, True),
)
# Ping-pong configurations of direct_dgrad_wmma (two wave ranks a barrier
# apart, as FWD_WMMA_PP_KNOBS): (waves_c, waves_p, tiles_c, tiles_p, tile_w,
# tile_n, ck, stages, pp_group, sched), all with pingpong=True, for the dense
# stride-1 3x3 grid: the 128 x 128 block of 16- and 32-wide tiles (two images
# on the latter) and tile_w 28 / 48 tiles for maps that are not a multiple of
# 16 columns wide. Rows trimmed to measured winners.
DGRAD_WMMA_PP_KNOBS = (
    (2, 4, 4, 8, 16, 1, 32, 2, 1, "iterative-ilp"),
    (2, 4, 4, 8, 16, 1, 32, 2, 1, None),
    (2, 4, 4, 8, 32, 2, 32, 2, 1, "iterative-ilp"),
    (2, 4, 4, 7, 28, 1, 32, 2, 2, "iterative-ilp"),
    (2, 4, 4, 6, 48, 1, 32, 2, 1, "iterative-ilp"),
)
# Ping-pong with a weight ring (direct_dgrad_wmma row_ring / tap_ring) on the
# dense stride-1 3x3 grid: (waves_c, waves_p, tiles_c, tiles_p, tile_w, ck,
# stages, ring, pp_group), ring 1 = row_ring, 2 = tap_ring, all with the
# iterative-ilp scheduler: 128 x 128 blocks with 64-channel chunks in a
# 3-deep one-tap ring. Rows trimmed to measured winners.
DGRAD_WMMA_PP_RING_KNOBS = (
    (2, 4, 4, 8, 16, 64, 3, 2, 2),
    (2, 4, 4, 8, 32, 64, 3, 2, 2),
)
# 3x1 / 1x3 "same" dgrad of direct_dgrad_wmma (8x8 maps, 384 channels):
# whole 8x8 images per block, the DGRAD_WMMA_KNOBS layout. Rows trimmed to
# measured winners.
DGRAD_WMMA_RECT_LAYERS = ((3, 1, 1, 0), (1, 3, 0, 1))
DGRAD_WMMA_RECT_KNOBS = ((2, 1, 4, 4, 8, 1, 32, 3, True),)

# Grouped layers with fewer than 8 channels per group (or 16): direct_dgrad_wmma
# packs 32 // cpg groups into one block-diagonal super-group, one dY chunk.
DGRAD_WMMA_PACKED_CHANNELS = (4, 8, 16)
DGRAD_WMMA_PACKED_KNOBS = (
    (1, 4, 2, 8, 16, 2, 32, 2, True),
    (1, 4, 2, 8, 32, 2, 32, 2, True),
    (1, 8, 2, 4, 16, 2, 32, 2, True),
    (1, 8, 2, 4, 16, 4, 32, 2, True),
    (1, 8, 2, 4, 32, 2, 32, 2, True),
    (2, 4, 1, 8, 16, 2, 32, 2, True),
)
# Small groups at stride 2 (ResNeXt / RegNet downsampling 3x3 at 8 or 16
# channels per group): the packed super-group of DGRAD_WMMA_PACKED_KNOBS under
# the stride-2 phase decomposition, so every block holds 4 x tiles_c x tiles_p
# accumulators: fewer pixel tiles per wave than the stride-1 packed rows.
DGRAD_WMMA_PACKED_STRIDED_KNOBS = (
    (1, 4, 2, 2, 16, 1, 32, 2, False),
    (1, 4, 2, 4, 8, 1, 32, 2, False),
    (1, 4, 2, 4, 16, 1, 32, 2, False),
    (1, 4, 2, 4, 16, 2, 32, 2, False),
    (1, 4, 2, 4, 16, 1, 32, 2, True),
    (1, 8, 2, 2, 16, 1, 32, 2, False),
    (1, 8, 2, 4, 8, 1, 32, 2, False),
    (1, 8, 2, 4, 16, 1, 32, 2, False),
    (2, 4, 1, 4, 16, 1, 32, 2, False),
    (2, 4, 1, 4, 16, 2, 32, 2, False),
    (1, 2, 2, 4, 16, 1, 32, 2, False),
    (1, 4, 2, 3, 16, 1, 32, 2, False),
)
# Stride 2 (phase decomposition: every block computes all four output phases
# from one dY halo, so it holds 4 x tiles_c x tiles_p accumulators).
DGRAD_WMMA_STRIDED_KNOBS = (
    (1, 4, 2, 4, 8, 1, 32, 2, False),
    (1, 4, 2, 4, 16, 1, 32, 2, False),
    (1, 4, 2, 4, 16, 1, 32, 2, True),
    (1, 4, 2, 4, 16, 2, 32, 2, False),
    (1, 4, 4, 3, 8, 1, 32, 2, False),
    (1, 4, 4, 3, 16, 1, 32, 2, False),
    (2, 4, 2, 4, 4, 2, 64, 2, True),
    (2, 4, 2, 4, 8, 1, 64, 2, True),
    (2, 4, 2, 4, 8, 2, 64, 2, True),
    (2, 4, 2, 4, 16, 1, 64, 2, True),
    (2, 4, 2, 4, 16, 2, 64, 2, True),
    (1, 8, 3, 4, 16, 1, 64, 2, False),
    (2, 2, 2, 6, 8, 2, 64, 2, False),
    (2, 2, 2, 6, 16, 1, 32, 2, False),
    (2, 2, 2, 6, 16, 2, 32, 2, False),
    (2, 2, 2, 6, 16, 2, 64, 2, False),
    (2, 4, 2, 6, 16, 2, 64, 2, False),
    (4, 2, 2, 6, 16, 1, 32, 2, False),
    (1, 4, 2, 2, 8, 2, 32, 2, False),
    (1, 4, 2, 2, 8, 2, 32, 2, True),
)
# 2x2 stride 2 (patch merge): every phase is a 1x1, all four share one B
# fragment, so wider channel blocks pay off.
DGRAD_WMMA_PATCH2_KNOBS = (
    (1, 4, 2, 2, 8, 2, 64, 2, False),
    (2, 4, 2, 2, 8, 2, 64, 2, False),
    (2, 4, 2, 4, 8, 2, 64, 2, True),
    (2, 4, 2, 4, 16, 1, 64, 2, False),
    (2, 4, 2, 4, 16, 1, 64, 2, True),
    (4, 2, 2, 2, 8, 1, 64, 2, False),
)
# Dilated 3x3 rows the cache carries: (PAD, dil_h, dil_w). The symmetric
# "same" layers of the reference workloads: DeepLabv3 ASPP / dilated ResNet
# backbones (2, 4) and SSD300 fc6 (6). Dilation 12 and up does not fit the
# dY halo in LDS with these tiles.
DGRAD_WMMA_DILATIONS = ((2, 2, 2), (4, 4, 4), (6, 6, 6))
DGRAD_WMMA_DILATED_KNOBS = (
    (1, 4, 4, 4, 16, 1, 32, 2, True),
    (1, 4, 4, 4, 16, 1, 64, 2, True),
    (1, 4, 4, 4, 32, 1, 32, 2, True),
    (1, 4, 4, 4, 32, 2, 32, 2, True),
    (2, 4, 4, 6, 64, 1, 32, 2, True),
    (2, 4, 4, 8, 16, 1, 32, 2, True),
    (2, 4, 4, 8, 32, 1, 32, 2, True),
    (2, 4, 4, 8, 64, 1, 32, 2, True),
)
# LDS-DMA ping-pong MFMA dgrad (direct_dgrad_pp_mfma, gfx950): "same"-padded
# square filters (the output-channel blocks are the kernel module's BLOCK_K).
# 7x7 fits LDS only below the 128-channel block its transposing weight reads
# need.
DGRAD_PP_MFMA_FILTERS = (3, 5)
# Grouped cells (one group per block, per-group channels baked): the
# reference workloads' 56-channel 3x3 groups.
DGRAD_PP_MFMA_GROUPED_CHANNELS = (56,)
WGRAD_MFMA_K = (32,)
# Wave32 WMMA direct forward (direct_fwd_wmma): (waves_k, waves_p, tiles_k,
# tiles_p, tile_w, tile_n, ck, stages, prefetch, split_barrier,
# wave_epilogue, phase_split, row_ring); prefetch builds with the
# iterative-ilp scheduler. Each table is the union of the best configurations
# per shape of a tuning sweep over the reference forward layers of its
# capability cell; every binary serves any extent and channel count, and the
# per-problem tile-efficiency check (direct_spec_for_problem) drops the ones a
# shape would mostly pad.
FWD_WMMA_PACKED_CHANNELS = (4, 8, 16)
# Dilated 3x3 rows the cache carries: (PAD, stride, dil_h, dil_w).
FWD_WMMA_DILATIONS = ((2, 1, 1, 2), (4, 1, 1, 4), (1, 1, 3, 1), (1, 2, 3, 1))
FWD_WMMA_KNOBS = (
    (1, 2, 1, 4, 16, 1, 32, 3, True, False, False, False, False),
    (1, 2, 1, 4, 16, 1, 32, 3, True, True, True, False, False),
    (1, 2, 1, 4, 32, 1, 32, 3, True, False, False, False, False),
    (1, 4, 1, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 1, 4, 32, 1, 32, 3, True, False, False, False, False),
    (1, 4, 2, 2, 8, 2, 32, 2, False, False, False, False, False),
    (1, 4, 2, 2, 8, 2, 32, 2, True, False, False, False, False),
    (1, 4, 2, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 4, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, True, False, False, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, True, True, False, False),
    (1, 4, 4, 4, 32, 1, 32, 2, True, False, False, False, False),
    (1, 4, 4, 4, 32, 2, 32, 2, True, False, False, False, False),
    (1, 4, 4, 6, 16, 1, 32, 2, True, True, False, False, False),
    (1, 4, 4, 6, 16, 1, 32, 2, True, True, True, False, False),
    (1, 4, 4, 6, 16, 2, 32, 2, True, True, True, False, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True, True, False, False, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True, True, True, False, False),
    (1, 5, 4, 5, 40, 1, 32, 2, True, True, True, False, False),
    (1, 7, 2, 7, 28, 1, 32, 2, True, False, False, False, False),
    (1, 8, 2, 2, 8, 4, 32, 2, True, False, False, False, False),
    (1, 8, 4, 6, 24, 4, 32, 2, True, True, True, False, False),
    (1, 8, 4, 6, 32, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 8, 16, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 8, 32, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 8, 64, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 9, 24, 1, 32, 2, False, True, True, False, False),
    (1, 8, 6, 8, 32, 1, 32, 3, False, False, False, False, True),
    (1, 8, 8, 6, 32, 1, 32, 2, False, False, False, False, True),
    (1, 8, 8, 6, 32, 1, 32, 3, False, False, False, False, True),
    (2, 2, 2, 4, 16, 1, 64, 2, True, False, False, False, False),
    (2, 2, 2, 4, 16, 1, 64, 3, True, False, False, False, False),
    (2, 2, 2, 4, 16, 1, 64, 3, True, True, False, False, False),
    (2, 4, 2, 6, 16, 2, 64, 2, False, False, False, False, False),
    (2, 4, 2, 8, 32, 1, 32, 2, True, False, False, False, False),
    (2, 4, 4, 6, 16, 1, 32, 2, True, False, False, False, False),
    (2, 4, 4, 8, 16, 1, 64, 2, True, False, False, False, True),
    (2, 4, 4, 8, 32, 1, 64, 2, True, False, False, False, True),
    (2, 4, 4, 10, 16, 1, 32, 2, False, True, True, False, False),
    (2, 4, 6, 8, 16, 1, 32, 2, False, False, False, False, True),
    (2, 4, 8, 6, 16, 1, 32, 2, False, False, False, False, True),
)
# Ping-pong with a tap_ring on the dense stride-1 3x3 grid: (waves_k,
# waves_p, tiles_k, tiles_p, tile_w, ck, stages, ring, pp_group), ring 2 =
# tap_ring, all with the iterative-ilp scheduler. Rows trimmed to measured
# winners on gfx1250.
FWD_WMMA_PP_RING_KNOBS = (
    # wk  wp  tk  tp  tw   ck  st  ring pg
    (4, 2, 4, 8, 16, 128, 2, 2, 2),
    (4, 2, 4, 8, 32, 128, 2, 2, 2),
    (4, 2, 4, 4, 16, 128, 2, 2, 1),
    (2, 4, 4, 8, 16, 64, 3, 2, 2),
    (2, 4, 4, 8, 32, 64, 3, 2, 2),
    (1, 8, 8, 4, 16, 64, 3, 2, 2),
    (1, 8, 8, 4, 32, 64, 3, 2, 2),
)
# Ping-pong (two wave ranks a barrier apart) on the dense stride-1 grid:
# (waves_k, waves_p, tiles_k, tiles_p, tile_w, tile_n, ck, pp_group, sched).
# Measured winners on gfx1250: the 240-block SDXL 40x40 layer (c#122) and the
# deep-C 48x48 layer (c#129), plus the 64x64 / 384x384 SD and Flux layers.
FWD_WMMA_PP_KNOBS = (
    (2, 4, 4, 10, 16, 1, 32, 1, None),
    (2, 4, 4, 10, 16, 1, 32, 1, "iterative-ilp"),
    (2, 4, 4, 6, 16, 1, 32, 3, "iterative-ilp"),
    (2, 4, 4, 6, 16, 1, 32, 1, None),
    (1, 8, 4, 6, 32, 1, 32, 3, "iterative-ilp"),
    (1, 8, 4, 6, 32, 1, 32, 2, "iterative-ilp"),
    (1, 8, 4, 8, 16, 1, 32, 2, "iterative-ilp"),
    (1, 8, 2, 8, 32, 1, 32, 3, None),
)
FWD_WMMA_PACKED_KNOBS = (
    (1, 2, 2, 2, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 2, 32, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 4, 32, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 6, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 6, 32, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 8, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 8, 16, 2, 32, 2, True, False, False, False, False),
    (1, 4, 2, 8, 32, 2, 32, 2, True, False, False, False, False),
    (1, 8, 2, 2, 16, 1, 32, 2, True, False, False, False, False),
    (1, 8, 2, 4, 16, 2, 32, 2, True, False, False, False, False),
    (1, 8, 2, 4, 16, 4, 32, 2, True, False, False, False, False),
    (1, 8, 2, 4, 32, 2, 32, 2, True, False, False, False, False),
    (1, 8, 2, 8, 16, 4, 32, 2, True, False, False, False, False),
    (2, 2, 1, 4, 32, 1, 32, 2, True, False, False, False, False),
    (2, 4, 1, 2, 8, 1, 32, 2, True, False, False, False, False),
)
FWD_WMMA_PACKED_STRIDED_KNOBS = (
    (1, 8, 2, 1, 32, 1, 32, 2, True, False, False, True, False),
    (1, 8, 2, 1, 32, 2, 32, 2, True, False, False, True, False),
    (1, 8, 2, 2, 16, 1, 32, 2, True, False, False, False, False),
    (1, 8, 2, 2, 16, 1, 32, 2, True, False, False, True, False),
    (2, 4, 1, 2, 32, 2, 32, 2, True, False, False, True, False),
    (2, 4, 1, 4, 16, 1, 32, 2, True, False, False, True, False),
)
# direct_fwd_gstream_wmma (small groups, row-band walk): channels per group
# baked (cpg == kpg) and its knob rows (waves_k, waves_p, tiles_k, tiles_p,
# tile_w, walk, stages, phase_split, pf_depth). phase_split rows build at
# stride 2 only; tile_w 8 with short walks serves the 7x7 / 8x8 maps. Blocks
# of 128 output channels read 256-byte runs of each NHWC pixel (wide layers).
FWD_GSTREAM_CHANNELS = (8, 16, 32, 64)
FWD_GSTREAM_KNOBS = (
    (1, 2, 2, 2, 8, 2, 2, False, 1),
    (1, 2, 2, 2, 16, 4, 2, True, 1),
    (2, 1, 2, 4, 16, 4, 2, False, 1),
    (2, 1, 2, 4, 16, 4, 2, True, 1),
    (2, 2, 2, 1, 16, 8, 2, False, 2),
    (2, 2, 2, 1, 16, 8, 2, True, 2),
    (2, 2, 2, 2, 8, 1, 2, False, 1),
    (2, 2, 2, 2, 8, 2, 2, False, 1),
    (2, 2, 2, 2, 8, 4, 2, False, 1),
    (2, 2, 2, 2, 8, 4, 2, True, 1),
    (2, 2, 2, 2, 16, 4, 2, False, 1),
    (2, 2, 2, 2, 16, 4, 2, True, 1),
    (2, 2, 2, 2, 16, 4, 2, True, 2),
    (2, 2, 2, 2, 16, 8, 2, False, 2),
    (2, 2, 2, 2, 16, 12, 2, True, 1),
    (2, 2, 2, 2, 32, 4, 2, False, 1),
    (2, 2, 4, 1, 8, 1, 2, False, 1),
    (2, 2, 4, 1, 8, 2, 2, False, 1),
    (2, 2, 4, 1, 8, 4, 2, False, 1),
    (2, 2, 4, 1, 16, 4, 2, False, 1),
    (2, 2, 4, 1, 16, 12, 2, False, 1),
    (2, 2, 4, 1, 16, 12, 2, True, 1),
    (2, 2, 4, 1, 16, 24, 2, True, 1),
    (2, 2, 4, 1, 32, 12, 2, False, 1),
    (4, 1, 2, 2, 16, 12, 2, True, 1),
    (4, 1, 2, 4, 16, 4, 2, False, 1),
    (4, 2, 2, 1, 8, 2, 2, False, 1),
    (4, 2, 2, 1, 16, 12, 2, False, 1),
    (4, 2, 2, 2, 16, 4, 2, False, 1),
    (4, 2, 2, 2, 16, 12, 2, True, 1),
)
# Groups whose channels are not whole 32-channel k-steps / 16-row M tiles
# (RegNet's 56): the last k-step and M tile are padded with zero weights, and
# the padding output rows are not stored. Their own rows (all-K-wave blocks of
# two groups hold the weights of one tile column in VGPRs).
FWD_GSTREAM_PADG_CHANNELS = (56,)
FWD_GSTREAM_PADG_KNOBS = (
    (4, 1, 2, 4, 16, 4, 2, False, 1),
    (4, 1, 2, 4, 16, 4, 2, True, 1),
    (4, 1, 2, 4, 32, 4, 2, True, 1),
    (8, 1, 2, 4, 16, 4, 2, False, 1),
    (8, 1, 2, 4, 16, 4, 2, True, 1),
    (8, 1, 2, 4, 32, 4, 2, False, 1),
    (8, 1, 2, 4, 32, 4, 2, True, 1),
    (8, 1, 2, 4, 32, 8, 2, True, 1),
)
# Register-staged (gfx12 RDNA, no TDM) rows, the only ones those targets
# build: the rows above and smaller register blocks (the weights of 64-channel
# groups and the staged halo share 256 VGPRs; at most two halo slots in 64 KB
# of LDS) that won a gfx1201 forward benchmark row or were among its
# finalists.
FWD_GSTREAM_RDNA_KNOBS = (
    (1, 2, 2, 2, 8, 2, 2, False, 1),
    (2, 2, 2, 1, 16, 8, 2, False, 2),
    (2, 2, 2, 2, 8, 1, 2, False, 1),
    (2, 2, 2, 2, 8, 2, 2, False, 1),
    (2, 2, 2, 2, 8, 4, 2, False, 1),
    (2, 2, 2, 2, 16, 4, 2, False, 1),
    (2, 2, 2, 2, 32, 4, 2, False, 1),
    (4, 2, 2, 1, 8, 2, 2, False, 1),
    (4, 2, 2, 1, 16, 12, 2, False, 1),
    (4, 2, 2, 2, 16, 4, 2, False, 1),
    (1, 4, 1, 2, 16, 4, 2, False, 1),
    (1, 4, 1, 1, 16, 8, 2, False, 1),
    (1, 8, 1, 1, 16, 4, 2, False, 1),
    (2, 2, 1, 2, 8, 4, 2, False, 1),
    (2, 2, 1, 2, 16, 4, 2, False, 1),
    (2, 4, 1, 1, 16, 8, 2, False, 1),
    (2, 4, 1, 2, 16, 4, 2, False, 1),
    (4, 2, 1, 2, 16, 4, 2, False, 1),
    (4, 2, 2, 1, 16, 8, 2, False, 1),
    (2, 4, 2, 1, 16, 4, 1, False, 1),
    (4, 1, 2, 2, 16, 4, 1, False, 1),
    (8, 1, 1, 2, 16, 4, 2, False, 1),
)
FWD_WMMA_STRIDED_KNOBS = (
    (1, 4, 2, 2, 16, 1, 64, 2, True, False, False, True, False),
    (1, 4, 2, 2, 32, 1, 64, 2, True, False, False, True, False),
    (1, 4, 6, 2, 8, 1, 32, 2, True, False, False, False, False),
    (1, 4, 6, 2, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 6, 2, 16, 1, 32, 2, True, False, False, True, False),
    (1, 8, 2, 1, 16, 1, 64, 2, True, False, False, True, False),
    (1, 8, 2, 1, 32, 1, 64, 2, True, False, False, True, False),
    (1, 8, 6, 2, 16, 1, 32, 2, True, False, False, True, False),
    (1, 8, 6, 2, 32, 1, 32, 2, True, False, False, True, False),
    (2, 2, 1, 4, 16, 1, 64, 2, True, False, False, True, False),
    (2, 2, 1, 4, 32, 1, 64, 2, True, False, False, True, False),
    (2, 2, 2, 2, 8, 1, 64, 2, True, False, False, True, False),
    (2, 2, 2, 2, 16, 1, 64, 2, True, False, False, True, False),
    (2, 2, 2, 4, 16, 1, 32, 2, True, False, False, True, False),
    (2, 4, 1, 2, 16, 1, 64, 2, True, False, False, True, False),
    (2, 4, 2, 2, 8, 1, 32, 2, True, False, False, False, False),
    # Phase-split halo with weights streamed per filter row (row_ring): the
    # smaller weight slots leave room for 128-channel blocks and three
    # stages. 256-pixel blocks fill whole waves of 256 on 32x32 outputs; the
    # 40-wide tiles fit the 40x40 outputs of 80x80 layers exactly.
    (1, 8, 8, 2, 32, 1, 32, 3, False, False, False, True, True),
    (1, 8, 8, 2, 32, 1, 32, 3, True, False, False, True, True),
    (2, 4, 4, 2, 16, 1, 32, 3, False, False, False, True, True),
    (2, 4, 4, 4, 16, 1, 32, 3, False, False, False, True, True),
    (2, 4, 4, 4, 32, 1, 32, 3, False, False, False, True, True),
    (2, 5, 4, 2, 40, 1, 32, 3, False, False, False, True, True),
    (2, 5, 4, 4, 40, 1, 32, 3, False, False, False, True, True),
    (2, 4, 4, 4, 16, 1, 32, 3, True, False, False, True, True),
    (2, 4, 4, 4, 32, 1, 32, 3, True, False, False, True, True),
    (2, 5, 4, 4, 40, 1, 32, 3, True, False, False, True, True),
    # Four images of 8x8 outputs per block (no phase split): the 16x16 and
    # 14x14 stride-2 inputs of the deep ResNet stages fill 256-pixel blocks.
    (2, 4, 4, 4, 8, 4, 32, 3, False, False, False, False, True),
    (2, 4, 4, 4, 8, 4, 32, 3, True, False, False, False, True),
    (1, 8, 8, 2, 8, 4, 32, 3, False, False, False, False, True),
)
FWD_WMMA_PATCH2_KNOBS = (
    (1, 2, 1, 4, 16, 1, 32, 3, True, True, True, False, False),
    (1, 4, 2, 2, 16, 1, 64, 2, True, False, False, True, False),
    (1, 4, 8, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 8, 2, 1, 16, 1, 64, 2, True, False, False, True, False),
    (2, 4, 4, 6, 8, 2, 32, 2, True, False, False, False, False),
    (2, 4, 6, 4, 16, 2, 32, 2, True, False, False, False, False),
)
FWD_WMMA_DILATED_KNOBS = (
    (1, 2, 1, 1, 16, 1, 64, 2, True, False, False, False, False),
    (1, 2, 1, 4, 16, 1, 64, 2, True, False, False, False, False),
    (1, 2, 1, 4, 32, 1, 32, 3, True, False, False, False, False),
    (1, 2, 4, 2, 8, 1, 64, 2, True, False, False, False, False),
    (1, 2, 4, 4, 16, 1, 64, 2, True, False, False, False, False),
    (1, 4, 1, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 1, 4, 32, 1, 32, 3, True, False, False, False, False),
    (1, 4, 2, 2, 16, 1, 64, 2, True, False, False, False, False),
    (1, 4, 2, 2, 32, 1, 64, 2, True, False, False, False, False),
    (1, 4, 2, 4, 16, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 6, 16, 1, 64, 2, True, False, False, False, False),
    (1, 4, 2, 6, 32, 1, 64, 2, True, False, False, False, False),
    (1, 4, 2, 6, 32, 2, 64, 2, True, False, False, False, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, False, False, False, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, True, False, False, False),
    (1, 4, 4, 4, 16, 1, 64, 2, True, True, True, False, False),
    (1, 4, 4, 4, 32, 1, 32, 2, True, False, False, False, False),
    (1, 4, 4, 6, 16, 1, 32, 2, True, True, True, False, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True, True, False, False, False),
    (1, 4, 4, 6, 32, 1, 32, 2, True, True, True, False, False),
    (1, 7, 4, 7, 14, 1, 32, 2, True, True, True, False, False),
    (1, 7, 4, 7, 28, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 6, 32, 1, 32, 2, True, True, True, False, False),
    (1, 8, 4, 8, 64, 1, 32, 2, True, True, True, False, False),
    (2, 1, 1, 1, 8, 1, 64, 2, True, False, False, False, False),
    (2, 2, 1, 1, 16, 1, 64, 2, True, False, False, False, False),
    (2, 2, 2, 2, 8, 1, 64, 2, True, False, False, False, False),
    (2, 2, 4, 8, 16, 1, 32, 2, True, True, False, False, False),
    (2, 2, 4, 8, 16, 1, 32, 2, True, True, True, False, False),
    (2, 4, 1, 2, 16, 4, 64, 2, True, False, False, False, False),
    (2, 4, 2, 8, 32, 1, 32, 2, True, False, False, False, False),
)
FWD_WMMA_DILATED_STRIDED_KNOBS = (
    (1, 2, 2, 1, 8, 1, 32, 2, True, False, False, False, False),
    (1, 4, 2, 1, 8, 2, 64, 2, True, False, False, False, False),
    (1, 4, 2, 2, 32, 2, 32, 2, True, False, False, False, False),
    (1, 4, 4, 1, 8, 2, 64, 2, True, False, False, False, False),
    (2, 1, 1, 4, 16, 1, 64, 2, True, False, False, False, False),
    (4, 1, 1, 4, 16, 2, 32, 2, True, False, False, False, False),
)
# 3x3 stride 2 "valid" (PAD 0; the Inception-v3 reduction layers 35x35 ->
# 17x17 and 17x17 -> 8x8): tiles that fit the odd output maps. Two images of
# 4x20 (17x17 maps: 72% of the padded grid real, against 38% for the 16- and
# 32-wide tiles) or 8x8 per block, 128 K.
FWD_WMMA_S2V_KNOBS = (
    (2, 2, 2, 4, 8, 2, 32, 2, True, False, False, False, False),
    (2, 2, 2, 5, 20, 2, 32, 2, True, False, False, False, False),
    (2, 2, 4, 4, 8, 2, 32, 2, True, False, False, False, False),
    (2, 2, 4, 5, 20, 2, 32, 2, True, False, False, False, False),
    (2, 2, 4, 6, 24, 2, 32, 2, True, False, False, False, False),
    (4, 2, 2, 5, 20, 2, 32, 2, True, False, False, True, False),
)
# 7x1 / 1x7 "same" (the Inception-v3 17x17 factorized layers): two images of
# 4x20 per block, as for the 17x17 stride-2 maps; 3x1 / 1x3 "same" (its 8x8
# blocks).
FWD_WMMA_RECT_LAYERS = ((7, 1, 3, 0), (1, 7, 0, 3), (3, 1, 1, 0), (1, 3, 0, 1))
FWD_WMMA_RECT_KNOBS = (
    (1, 4, 4, 5, 20, 2, 32, 2, True, False, False, False, False),
    # 32-channel K blocks: 200-240 blocks at n16 (the n16 17x17 layers)
    (2, 2, 1, 5, 20, 2, 32, 3, True, False, False, False, False),
    (2, 2, 2, 5, 20, 2, 32, 2, True, False, False, False, False),
    (2, 2, 3, 5, 20, 2, 32, 2, True, False, False, False, False),
    (2, 2, 4, 6, 24, 2, 32, 2, True, False, False, False, False),
)
# 3x1 / 1x3 "same" (the Inception-v3 8x8 blocks, c384 -> 384): one or two
# 8x8 images per block and 32-64 channel K blocks, so n16-n128 fill the CUs.
FWD_WMMA_RECT3_KNOBS = (
    (4, 2, 2, 2, 8, 1, 32, 3, True, False, False, False, False),
    (4, 2, 1, 2, 8, 1, 32, 3, True, False, False, False, False),
    (2, 2, 2, 4, 8, 2, 32, 2, True, False, False, False, False),
    (4, 2, 2, 4, 8, 2, 32, 3, True, False, False, False, False),
)
# 1 x R filters on 1-D signals, (R, dilation), "same" padding: the HiFi-GAN
# resblock / generator layers.
FWD_WMMA_1D_FILTERS = tuple((r, d) for r in (3, 7, 11) for d in (1, 3, 5))
# (waves_k, waves_p, tiles_k, tiles_p, ck, stages, mode): tile_h = 1, tile_w =
# the block's pixels. 32-64 channels: small K blocks over long strips (memory
# bound); 128-256 channels: the dense 3x3 schedules.
FWD_WMMA_1D_KNOBS = (
    (1, 4, 2, 4, 32, 2, ""),
    (1, 8, 2, 4, 32, 2, ""),
    (1, 4, 2, 8, 32, 2, ""),
    (1, 4, 4, 4, 32, 2, ""),
    (2, 4, 4, 4, 32, 3, "pfsb"),
    (2, 4, 4, 4, 64, 2, ""),
    (1, 8, 8, 4, 32, 2, "pfsb"),
    (2, 4, 4, 8, 32, 2, "pp"),
    (2, 4, 4, 10, 32, 2, "pp"),
)
# Strided GEMM (strided_view) rows of the stride-2 filters without overlap,
# 1x1 s2 and 2x2 s2: (waves_k, waves_p, tiles_k, tiles_p, tile_w, ck, stages,
# prefetch, fold_n); prefetch builds with the iterative-ilp scheduler.
FWD_WMMA_SV_KNOBS = (
    # 32-channel x 64-pixel blocks with 64-128 channel chunks: the n1 deep
    # downsamples (c896 -> 2016 at 16x16 / 14x14) launch 252 blocks.
    (2, 1, 1, 1, 8, 128, 3, True, False),
    (2, 1, 1, 1, 8, 64, 3, True, False),
    (1, 2, 4, 4, 32, 64, 2, True, True),
    (2, 1, 4, 4, 8, 64, 2, True, True),
    (2, 1, 4, 4, 8, 64, 3, True, False),
    (2, 1, 4, 4, 8, 64, 3, True, True),
    (2, 1, 4, 4, 32, 32, 2, True, True),
    (2, 2, 2, 4, 8, 64, 3, True, True),
    (2, 2, 2, 4, 16, 64, 3, True, True),
    (2, 2, 4, 2, 8, 64, 3, True, True),
    (2, 2, 4, 4, 8, 64, 2, False, False),
    (2, 2, 4, 4, 8, 64, 2, False, True),
    (2, 2, 4, 4, 8, 64, 3, True, True),
    (2, 2, 4, 4, 16, 64, 3, True, True),
    (2, 2, 4, 8, 8, 64, 2, True, True),
    (2, 2, 4, 8, 16, 64, 2, True, True),
    (2, 2, 4, 8, 16, 64, 3, True, True),
    (2, 2, 8, 4, 8, 64, 2, True, True),
    (2, 2, 8, 4, 8, 64, 3, True, True),
    (2, 4, 4, 4, 8, 64, 3, True, True),
)
# 1-D strided filters as a 1 x m stride-1 conv over a polyphase view
# (poly_view): (R, stride, column padding) of the vocoder upsampling-style
# layers, and (waves_k, waves_p, tiles_k, tiles_p, tile_w, ck, stages,
# prefetch) rows (one output row: tile_w == block_p).
FWD_WMMA_POLY_LAYERS = ((16, 8, 4), (4, 2, 1))
FWD_WMMA_POLY_KNOBS = (
    (1, 4, 4, 4, 256, 64, 2, True),
    (2, 2, 2, 4, 128, 32, 3, False),
    (2, 2, 2, 4, 128, 32, 3, True),
    (2, 2, 4, 4, 128, 64, 2, True),
    (2, 2, 4, 8, 256, 64, 2, False),
    (2, 2, 4, 8, 256, 64, 2, True),
    (2, 4, 4, 4, 256, 64, 2, False),
    (2, 4, 4, 4, 256, 64, 2, True),
)
# direct_fwd_wmma without TDM (gfx12 RDNA): chunks of 16 input
# channels staged through registers, the 16x16x16 atom, 64 KB of LDS and 256
# VGPRs. Same columns as FWD_WMMA_KNOBS (no split barrier, per-wave
# epilogue, phase split or ring variants: those need TDM); stages is 1 or 2
# LDS slots. Eight-wave blocks with up to 6 x 3 tiles per wave (96-channel
# layers fill tiles_k = 6); the validator drops what a capability cell does
# not fit. Here and in the other *_RDNA_* tables of the forward WMMA
# families, a row is kept when one of its kernels won a gfx1201 forward
# benchmark row or was among its finalists.
FWD_WMMA_RDNA_KNOBS = (
    (1, 8, 6, 3, 16, 1, 16, 1, False, False, False, False, False),
    (1, 8, 6, 2, 32, 1, 16, 1, False, False, False, False, False),
    (1, 8, 4, 4, 16, 1, 16, 1, False, False, False, False, False),
    (1, 8, 4, 4, 32, 1, 16, 1, False, False, False, False, False),
    (1, 8, 4, 4, 8, 4, 16, 1, False, False, False, False, False),
    (1, 8, 4, 2, 16, 1, 16, 2, False, False, False, False, False),
    (1, 8, 2, 4, 16, 1, 16, 2, False, False, False, False, False),
    (1, 8, 2, 2, 8, 2, 16, 2, False, False, False, False, False),
    (1, 8, 2, 2, 8, 4, 16, 2, False, False, False, False, False),
    (2, 4, 4, 4, 16, 1, 16, 1, False, False, False, False, False),
    (1, 4, 2, 2, 8, 1, 16, 2, False, False, False, False, False),
    # Small maps (7..35 pixels), as in DGRAD_WMMA_RDNA_KNOBS.
    (1, 4, 2, 2, 8, 2, 16, 2, False, False, False, False, False),
    (2, 4, 1, 2, 8, 2, 16, 2, False, False, False, False, False),
    (1, 8, 1, 2, 16, 1, 16, 2, False, False, False, False, False),
    (1, 7, 2, 2, 14, 1, 16, 2, False, False, False, False, False),
    (1, 7, 4, 2, 28, 1, 16, 1, False, False, False, False, False),
    (1, 7, 2, 4, 28, 1, 16, 2, False, False, False, False, False),
    (1, 5, 2, 7, 35, 1, 16, 2, False, False, False, False, False),
    (1, 7, 6, 2, 28, 1, 16, 1, False, False, False, False, False),
)
# 1 x R stride-1 rows on RDNA: (waves_k, waves_p, tiles_k, tiles_p, stages),
# one output row per block (tile_w = block_p), 16-channel staged chunks, for
# the 1-D signal layers.
FWD_WMMA_RDNA_1D_KNOBS = (
    (1, 4, 2, 4, 2),
    (1, 4, 4, 4, 2),
)
# Packed small groups on RDNA: one 32-channel input chunk.
FWD_WMMA_RDNA_PACKED_KNOBS = (
    (1, 8, 2, 2, 16, 2, 32, 1, False, False, False, False, False),
    (2, 4, 1, 4, 16, 1, 32, 1, False, False, False, False, False),
)
# END FWD_WMMA TABLES
# Wave32 (gfx1250) wgrad runs the image-per-block kernel: one block per image
# and k x c tile, KH rows staged per LDS sync. (waves_k, waves_c) and
# (wave_tiles_k, wave_tiles_c); the spec's register estimate drops the
# combinations that would spill, and _wgrad_image_spills the register-staged
# multi-tile bodies a block of more than 8 waves cannot hold.
WGRAD_W32_WAVES = (
    (1, 1),
    (2, 1),
    (1, 2),
    (2, 2),
    (4, 1),
    (4, 2),
    (2, 4),
    (4, 4),
    (8, 1),
    (8, 2),
)
WGRAD_W32_TILES = ((1, 1), (2, 1), (1, 2))
WGRAD_W32_ROWS_PER_SYNC = (1, 3)
# Its two-stage reduction: every block adds into one of WGRAD_W32_WS_REPLICAS
# fp32 scratch slabs (spreading the atomics over them takes the same-line
# contention off), staged channel-fastest through LDS where the block's dW
# tile fits (lds_epilogue; the job falls back to the direct epilogue where it
# does not). row_blocks splits the rows of an image over grid y for shapes
# whose k x c tiling leaves few workgroups; tdm_stages=3 stages the rows
# through a 3-deep TDM ring instead of registers.
WGRAD_W32_ROW_BLOCKS = (1, 2, 4, 16)
WGRAD_W32_TDM_STAGES = (0, 3)
WGRAD_W32_WS_REPLICAS = 8
# Past this many waves per block the compiler caps a wave32 wave at 256 VGPRs.
WGRAD_W32_UNCAPPED_WAVES = 8
# Small-channel wgrad (C=3 / C=4 stems; wave32). ((waves_k, waves_c, wave_tiles_k,
# wave_tiles_c, vec_x, sub_steps, ws_replicas, uniform_wave), row_blocks):
# the winners of the stem sweeps, from a narrow 3x3/s2 stem (one 16-wide K
# tile) to the wide patchify stems (K up to 1152), each with the pixel-range
# splits over grid y it won with. A narrow K tile leaves few dW tiles, so it
# wins with a deep split; the wide patchify tiles with a shallow one.
WGRAD_SMALL_C_CONFIGS = (
    ((1, 1, 2, 2, 0, 2, 8, False), (512, 2048)),
    ((8, 1, 1, 3, 4, 4, 32, True), (256, 512)),
    ((8, 1, 1, 3, 4, 2, 32, False), (256, 512)),
    ((2, 4, 2, 3, 8, 1, 32, False), (256, 512)),
    ((4, 4, 2, 2, 8, 4, 4, True), (8, 16, 32)),
    ((4, 4, 2, 2, 8, 2, 4, True), (8, 16, 32)),
    ((4, 4, 2, 2, 4, 2, 4, True), (8, 16, 32)),
    # uniform_wave=False here: with it on, this 16-wave vec_x=4 / sub_steps=4
    # tile spills SGPRs into VGPR lanes at the 128-VGPR cap and the binary
    # returns an all-zero dW, so both validators refuse it. Off, it verifies.
    ((4, 4, 2, 2, 4, 4, 4, False), (8, 16, 32)),
)
# Depthwise wgrad, VALU kernel (wave32). (chan_per_lane, waves, rows_per_wave,
# wo_chunk, r_split, ws_replicas, prefetch, carry): the winners of the
# depthwise sweeps over 3x3 (stride 1 and 2) and 7x7 layers. r_split > 1
# splits the filter rows of a 7x7 over wave groups to keep its accumulators
# in registers; the validator drops the splits a filter cannot take.
DW_WGRAD_CONFIGS = (
    (2, 4, 1, 8, 1, 32, True, False),
    (2, 8, 1, 8, 1, 32, True, True),
    (2, 8, 1, 8, 1, 16, True, True),
    (2, 8, 1, 8, 1, 16, True, False),
    (2, 8, 4, 8, 1, 16, False, True),
    (2, 4, 4, 8, 1, 16, False, True),
    (4, 8, 4, 8, 1, 16, False, False),
    (4, 8, 4, 8, 1, 16, False, True),
    (4, 8, 1, 8, 1, 16, True, False),
    (4, 8, 2, 8, 1, 16, True, True),
    (2, 8, 8, 8, 2, 16, False, True),
    (2, 4, 8, 8, 2, 16, False, True),
    (2, 8, 8, 8, 2, 16, True, True),
    (2, 8, 8, 16, 4, 16, False, True),
    (2, 8, 4, 8, 2, 16, False, True),
)
# Depthwise wgrad on WMMA through one-hot Toeplitz operands (wave32, stride
# 1): many channels over large images (ConvNeXt 7x7). Waves (channel groups
# of 8), dY columns and rows per work item, workgroups, register prefetch.
DW_WGRAD_WMMA_WAVES = (4, 8)
DW_WGRAD_WMMA_TILE_Q = (8, 16, 32)
DW_WGRAD_WMMA_ROWS = (4, 8)
# Single-row filters (1xK) take one output row per item, two per staged pair.
DW_WGRAD_WMMA_ROWS_1XK = (2,)
DW_WGRAD_WMMA_WAVES_1XK = (2, 4)
DW_WGRAD_WMMA_TARGET_BLOCKS = (512, 1024)
DW_WGRAD_WMMA_PREFETCH = (True, False)
# Scratch replicas its atomics spread over (folded by the wgrad reduce).
DW_WGRAD_WMMA_WS_REPLICAS = 64
# The 1xK filters also cache a single-replica form that adds straight into
# dW: a batch run as several chunks needs a kernel whose launches sum (the
# two-stage form's reduce overwrites dW). Prefetching variants only.

# Tiled direct wgrad (DirectWgradTiledSpec): (wave_k16, wave_c16, waves_k,
# waves_c) arrangements, (prefetch, row_unroll) pipelines, rows per segment,
# workgroups launched, images packed per strip. Measured on gfx950 bf16 over
# 3x3 C = K = 128 layers: 32x32 wave tiles in four-wave blocks (two per CU)
# lead; eight-wave blocks are kept for the shapes that fill few channel tiles;
# unfold_n = 4 is what a 40-wide image needs (Wo % 32 != 0).
WGRAD_TILED_WAVES = ((2, 2, 2, 2), (2, 2, 4, 2), (2, 1, 2, 2))
WGRAD_TILED_PIPE = ((2, 0), (5, 6))
WGRAD_TILED_RPS = (15, 30)
WGRAD_TILED_BLOCKS = (256, 512)
WGRAD_TILED_UNFOLD = (1, 4)
# Eight-wave blocks of two ping-ponged wave groups, on
# the plain two-row prefetch of four-wave 32x32 tiles.
WGRAD_TILED_PINGPONG = ((2, 2, 2, 2), (2, 0), (30,), (256,), (1,))
# Eight-wave blocks ping-ponged in halves on one row stream (q_groups 1),
# one block per CU: wave tile, (prefetch, row_unroll), rows_per_seg, unfold_n.
# Only the points that win a dense 3x3 layer.
WGRAD_TILED_PP_HALVES_BLOCKS = 256
WGRAD_TILED_PP_HALVES = (
    ((2, 2, 4, 2), (2, 4), 32, 1),
    ((2, 2, 4, 2), (2, 4), 64, 1),
    ((2, 2, 4, 2), (2, 0), 48, 1),
    ((2, 2, 4, 2), (2, 0), 48, 4),
    ((2, 2, 4, 2), (2, 0), 96, 1),
    ((2, 2, 4, 2), (2, 0), 96, 4),
    ((2, 2, 2, 4), (2, 4), 64, 1),
)
# Auto launch (rows_per_seg 0: whole strips, one-round grid) at
# target_blocks 512 (two blocks per CU of a 256-CU part): wave tile,
# (prefetch, row_unroll), unfold_n. Only the points that win a dense 3x3 row.
WGRAD_TILED_AUTO_BLOCKS = 512
WGRAD_TILED_AUTO = (
    ((2, 1, 2, 2), (2, 0), 1),
    ((2, 1, 2, 2), (2, 0), 4),
    ((2, 1, 2, 2), (3, 0), 1),
    ((2, 1, 2, 2), (3, 0), 4),
    ((2, 1, 2, 2), (3, 4), 4),
    ((2, 1, 2, 2), (5, 6), 1),
    ((2, 1, 2, 2), (5, 6), 4),
    ((2, 2, 2, 2), (3, 4), 1),
    ((2, 2, 2, 2), (3, 4), 4),
)
# Tiled wgrad knob sets the AOT grid builds beyond the 3x3 base grid, as label
# knob strings (name=value-...), and per layer cell
# "<dtype>-f<KH>x<KW>-p<PAD>x<PAD_W>" the indices of the ones it is offered. They are
# the points a wider search found to win a layer: four-group / two-group
# ping-pong at the one-round row fills, one-split dW tiles storing the 16-bit
# dW, packed fp16 atomics (pk16), fp32 slabs folded by a second launch (slab),
# the 64-bit rebased batch (l64), packed groups (gpack), 5x5 and 1xN / Nx1
# filters. The 3x3 base grid above is kept whole.
WGRAD_TILED_KEPT = (
    "dw16=true-one_split=true-pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "dw16=true-one_split=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "dw16=true-one_split=true-pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=1-waves_c=1-waves_k=2",
    "dw16=true-one_split=true-pingpong=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "dw16=true-one_split=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "gpack=true-pk16=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=4",
    "gpack=true-pk16=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=4",
    "gpack=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=1-waves_k=4",
    "gpack=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=4",
    "gpack=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=1-waves_k=4",
    "l64=true-pingpong=true-pk16=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=32-wave_c16=2-wave_k16=4-waves_c=4-waves_k=2",
    "l64=true-pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=4-waves_k=2",
    "l64=true-pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "l64=true-pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "l64=true-pingpong=true-prefetch=2-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "l64=true-pingpong=true-prefetch=2-row_unroll=4-rows_per_seg=164-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=4-waves_k=2",
    "l64=true-pingpong=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=32-wave_c16=2-wave_k16=4-waves_c=4-waves_k=2",
    "l64=true-pingpong=true-prefetch=3-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=32-wave_c16=2-wave_k16=4-waves_c=4-waves_k=2",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=1-waves_c=1-waves_k=2",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=129-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=21-target_blocks=252-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pk16=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=66-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pk16=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=1024-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "pingpong=true-pk16=true-prefetch=2-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-pk16=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=1-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-pp_sched=true-prefetch=2-q_groups=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "pingpong=true-pp_sched=true-prefetch=3-q_groups=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=1-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-slab=true-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=1-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=30-slab=true-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=33-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=33-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=39-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=39-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=48-target_blocks=252-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=60-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=66-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=1-waves_k=2",
    "pingpong=true-pp_tight=true-prefetch=2-q_groups=4-row_unroll=0-rows_per_seg=66-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=1",
    "pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=4-waves_k=2",
    "pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=4-waves_k=2",
    "pingpong=true-prefetch=2-row_tail=true-row_unroll=4-rows_per_seg=0-target_blocks=256-unfold_n=4-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-prefetch=2-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=2-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-prefetch=2-row_unroll=0-rows_per_seg=96-slab=true-target_blocks=256-unfold_n=32-wave_c16=4-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-prefetch=2-row_unroll=4-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=4",
    "pingpong=true-prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=256-unfold_n=32-wave_c16=2-wave_k16=4-waves_c=4-waves_k=2",
    "pk16=true-prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-target_blocks=512-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "pk16=true-prefetch=3-row_unroll=4-rows_per_seg=0-target_blocks=512-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=1024-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=1024-unfold_n=4-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=4-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=4-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=2-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=4-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=2-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=1024-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=3-row_tail=true-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=3-row_unroll=0-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=3-row_unroll=0-rows_per_seg=0-target_blocks=512-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=3-row_unroll=0-rows_per_seg=120-slab=true-target_blocks=256-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=3-row_unroll=0-rows_per_seg=48-slab=true-target_blocks=1024-unfold_n=2-wave_c16=1-wave_k16=1-waves_c=2-waves_k=2",
    "prefetch=3-row_unroll=4-rows_per_seg=0-slab=true-target_blocks=512-unfold_n=1-wave_c16=2-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=5-row_unroll=6-rows_per_seg=30-slab=true-target_blocks=1024-unfold_n=4-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=5-row_unroll=6-rows_per_seg=30-slab=true-target_blocks=256-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=5-row_unroll=6-rows_per_seg=30-slab=true-target_blocks=512-unfold_n=4-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
    "prefetch=5-row_unroll=6-rows_per_seg=60-target_blocks=510-unfold_n=1-wave_c16=1-wave_k16=2-waves_c=2-waves_k=2",
)
WGRAD_TILED_CELL_KEPT = {
    "bf16-f1x3-p0x0": "76 81 82 85 86 87 88",
    "bf16-f1x3-p0x1": "76 81 82 85 86 87 88",
    "bf16-f3x1-p0x0": "22 64 76 81 82 85 86 87 88",
    "bf16-f3x1-p1x0": "23 64 76 81 82 85 86 87 88",
    "bf16-f3x3-p0x0": (
        "4 5 6 7 8 9 13 14 15 17 19 20 21 39 40 41 44 45 46 54 57 58 59 "
        "60 61 63 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 85 86 87 "
        "88"
    ),
    "bf16-f3x3-p1x1": (
        "4 5 6 7 8 9 13 14 15 38 39 40 41 44 45 46 51 52 54 55 56 57 58 "
        "59 60 61 63 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 85 86 "
        "87 88 89"
    ),
    "bf16-f5x5-p0x0": "10 71",
    "bf16-f5x5-p2x2": "10 71",
    "fp16-f1x3-p0x0": "66 76 81 82 85 86 87 88",
    "fp16-f1x3-p0x1": "28 63 66 76 81 82 85 86 87 88",
    "fp16-f3x1-p0x0": "16 64 66 76 81 82 85 86 87 88",
    "fp16-f3x1-p1x0": "22 23 43 62 64 66 76 81 82 85 86 87 88",
    "fp16-f3x3-p0x0": (
        "4 5 6 7 8 9 11 12 13 14 15 17 18 19 20 21 24 25 26 28 31 32 34 "
        "35 36 39 40 41 44 45 46 47 54 57 58 59 60 61 63 65 66 67 68 69 "
        "70 71 72 73 74 75 76 77 78 79 80 81 85 86 87 88"
    ),
    "fp16-f3x3-p1x1": (
        "0 1 2 3 4 5 6 7 8 9 11 12 13 14 15 24 25 26 27 29 30 31 32 33 "
        "34 35 36 37 38 39 40 41 42 43 44 45 46 48 49 50 51 53 54 55 56 "
        "57 58 59 60 61 63 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 "
        "80 81 83 84 85 86 87 88 89"
    ),
    "fp16-f5x5-p0x0": "10 71",
    "fp16-f5x5-p2x2": "10 71",
}


def _wgrad_tiled_knobs(spec: str) -> dict:
    """The knob dict of a ``name=value-name=value`` knob string."""
    return {
        k: True if v == "true" else int(v)
        for k, v in (part.split("=") for part in spec.split("-"))
    }


def _wgrad_tiled_kept(dtype: str, caps: Optional[DirectCaps]) -> Iterator[dict]:
    """The tiled wgrad knob sets ``WGRAD_TILED_KEPT`` offers this layer cell."""
    if caps is None:  # every layer cell
        ids = " ".join(
            v for k, v in WGRAD_TILED_CELL_KEPT.items() if k.startswith(dtype)
        )
        ids = sorted(set(ids.split()), key=int)
    else:
        ids = WGRAD_TILED_CELL_KEPT.get(
            f"{dtype}-f{caps.KH}x{caps.KW}-p{caps.PAD}x{caps.PAD_W}", ""
        ).split()
    for i in ids:
        yield _wgrad_tiled_knobs(WGRAD_TILED_KEPT[int(i)])


# Depthwise LDS-ring wgrad (DwWgradLdsSpec): lanes along columns, prefetch,
# output rows per segment, workgroups.
WGRAD_DW_LANES_W = (8, 16, 32)
WGRAD_DW_PREFETCH = (1, 2)
WGRAD_DW_RPS = (8, 16, 32, 64, 128)
WGRAD_DW_BLOCKS = (512, 1024, 2048, 4096)
# Small-C depthwise (DwWgradColsSpec): channel counts it bakes, strip widths,
# threads, workgroups.
WGRAD_DW_COLS_CHANNELS = (1, 2, 3, 4, 8)
WGRAD_DW_COLS_STRIP = (8, 16)
WGRAD_DW_COLS_THREADS = (128, 256)
WGRAD_DW_COLS_BLOCKS = (2048, 4096)
# Dense small-C gather wgrad (WgradGatherSpec): (wave_k16, waves_k), prefetch,
# output rows per segment, workgroups.
WGRAD_GATHER_WAVES = ((2, 1), (1, 3), (2, 3), (1, 6), (2, 2))
WGRAD_GATHER_PREFETCH = (1, 2)
WGRAD_GATHER_RPS = (8, 16)
WGRAD_GATHER_BLOCKS = (256, 1024, 2048)
# Grouped mode (WgradGatherSpec.grouped, cpg == kpg in 8/16, any stride),
# measured on g32 3x3 s2 wgrads: the (wave_k16, waves_k, prefetch,
# rows_per_seg, target_blocks) cells that won a layer.
WGRAD_GATHER_GRP_CPG = (8, 16)
WGRAD_GATHER_GRP = (
    (1, 4, 2, 32, 256),
    (1, 4, 2, 16, 256),
    (1, 4, 3, 16, 256),
    (1, 4, 3, 32, 256),
    (1, 4, 3, 16, 512),
    (1, 4, 2, 16, 1024),
    (2, 2, 2, 32, 512),
    (1, 4, 2, 32, 512),
)
# Depthwise wgrad on the batched 4x4x4 MFMA (DwWgradMfmaSpec): (4-column
# tiles per block, images packed per tile), input rows per unit, staging
# buffers, workgroups. Measured on gfx950 bf16 7x7 layers (ConvNeXt):
# 16-wide tiles lead below 32 columns, 32-wide on 56x56; 7x7 images pack 2 to
# a 20-wide or 3 to a 32-wide tile.
WGRAD_DW_MFMA_TILES = ((4, 1), (8, 1), (5, 2), (8, 3))
WGRAD_DW_MFMA_RPC = (7, 8, 14, 16, 28, 32, 56)
WGRAD_DW_MFMA_PREFETCH = (1, 2)
WGRAD_DW_MFMA_BLOCKS = (512, 1024, 2048, 4096)
# Stride 2: filters, (q_tiles, unfold_n), rows per unit, workgroups per phase.
WGRAD_DW_MFMA_S2_FILTERS = (3, 5)
WGRAD_DW_MFMA_S2_TILES = ((4, 1), (8, 1))
WGRAD_DW_MFMA_S2_RPC = (8, 16, 32)
WGRAD_DW_MFMA_S2_BLOCKS = (256, 512, 1024)
# Grouped wgrad, 4 or 8 channels per group, on the batched 4x4x4 MFMA
# (GroupedWgradMfmaSpec): (waves_q, wave_q4), rows per unit, staging
# buffers, workgroups.
WGRAD_GROUPED_MFMA_WAVES = ((4, 2), (4, 1), (2, 1), (2, 2))
WGRAD_GROUPED_MFMA_RPC = (28, 56)
WGRAD_GROUPED_MFMA_PREFETCH = (2, 3)
WGRAD_GROUPED_MFMA_BLOCKS = (1024, 2048)
# The same layers on wave32 WMMA, groups packed block-diagonally
# (GroupedWgradWmmaSpec, gfx1250): waves along the channels (16 each),
# 32-column WMMA steps per block, input rows per unit, workgroups, LDS row
# buffers. Measured on the ResNeXt g32 layers: 8 waves and short units lead.
WGRAD_GROUPED_WMMA_WAVES_C = (4, 8)
WGRAD_GROUPED_WMMA_Q_STEPS = (1, 2)
WGRAD_GROUPED_WMMA_RPC = (8, 16, 32)
WGRAD_GROUPED_WMMA_BLOCKS = (1024, 2048)
WGRAD_GROUPED_WMMA_STAGES = (2, 3, 4)
# Dense direct wgrad on wave32 WMMA (DirectWgradWmmaSpec, gfx1250), streamed
# row by row: 8 waves of 2x2 tiles per tap, 4 row buffers of 2 rows, TDM
# copies spread over the waves, next-row fragment prefetch, runs grouped per
# XCD. (waves_k, waves_c), target blocks.
WGRAD_WMMA_WAVES = ((4, 2), (2, 4))
WGRAD_WMMA_BLOCKS = (256, 512)

# Runtime-channel MFMA dgrad (direct_dgrad_mfma_rtc). Its compute pass is the
# forward kernel on the transposed problem, whose K reduction runs over the
# dgrad's kpg (dY channels) and whose M-tiles cover its cpg (dX channels).
# A binary bakes the tile counts, so the cache holds one per count:
#   m_tiles: 16-channel tiles of cpg -- dX channels per group up to 64.
DGRAD_RTC_M_TILES = (1, 2, 3, 4)
#   k_atoms: K-atoms of kpg, up to this many dY channels per group, in steps
#   of waves_k atoms (each wave preloads an equal slice).
DGRAD_RTC_MAX_KPG = 512
#   The plain-weight loop (waves_k == 1) re-reads its weights every row and
#   only wins for a few K-atoms; past that the preloading configs take over.
#   (Odd atom counts above it -- kpg 80, 112, ... -- have no binary: no split
#   divides them, and longer plain loops with wide block_groups overflow the
#   backend's LDS limit.)
DGRAD_RTC_LOOP_MAX_ATOMS = 4
#   Share of a wave's register budget the weights and accumulators of a
#   binary may fill (dgrad_rtc_vgprs; the budget shrinks as more waves of a
#   block share a SIMD). The estimate leaves out addresses and loop state;
#   calibrated on gfx950 builds, configs past it spill to scratch, so they
#   are not cached.
DGRAD_RTC_VGPR_FILL = 0.875
# Wave32 WMMA forward of tiny channel counts (direct_fwd_smallc_wmma /
# direct_fwd_smallk_wmma): (filter, pad, stride, C) of the stems and
# (filter, pad, stride, K) of the few-output-channel layers the cache serves.
FWD_SMALLC_STEMS = (
    (3, 1, 1, 3),
    (3, 1, 1, 4),
    (3, 1, 2, 3),
    (3, 0, 2, 3),  # Inception-v3 stem: 299x299 -> 149x149, "valid"
    (7, 3, 2, 3),
    (4, 0, 4, 3),
    (14, 0, 14, 3),
    (16, 0, 16, 3),
)
# direct_fwd_smallc_wmma only, register-staged (gfx12 RDNA) only: tap-major
# small C (C a multiple of 8), the 3x3 C=16 layers of VAE decoders; refused on
# TDM targets. Same columns.
FWD_SMALLC_RDNA_STEMS = ((3, 1, 1, 16),)
# Small-K rows: (KH, KW, PAD, PAD_W, stride, K). 3x3 K=4: the SD VAE
# quant_conv; 3x3 K=3: RGB output layers (SD VAE conv_out, Real-ESRGAN);
# 3x3 K=1: single-channel heads (the Adobe denoiser's 32 -> 1 output conv);
# 1x7 K=1 with "same" column padding: the HiFi-GAN conv_post on a 1-D signal.
FWD_SMALLK_LAYERS = (
    (3, 3, 1, 1, 1, 4),
    (3, 3, 1, 1, 1, 3),
    (3, 3, 1, 1, 1, 1),
    (1, 7, 0, 3, 1, 1),
)
# Flattened-pixel implicit-GEMM forward (direct_fwd_flex_mfma, gfx950): the
# dense layers it serves, (KH, KW, PAD, pad_w, stride, dil_h, dil_w), and its
# (tile K, split_c) knobs.
FWD_FLEX_LAYERS = (
    (3, 3, 1, 1, 2, 1, 1),
    # WIP: the dense stride-1 3x3 "same" / "valid" and
    # 3x1 "valid" layers and the "valid" stride-2 3x3.
    (3, 3, 1, 1, 1, 1, 1),
    (3, 3, 0, 0, 1, 1, 1),
    (3, 1, 0, 0, 1, 1, 1),
    (3, 1, 1, 0, 1, 1, 1),
    (1, 3, 0, 0, 1, 1, 1),
    (3, 3, 0, 0, 2, 1, 1),
    # ... and the forwards stride-1 "valid" dgrads run as (dgrad via forward)
    (3, 3, 2, 2, 1, 1, 1),
    (1, 3, 0, 2, 1, 1, 1),
    (3, 1, 2, 0, 1, 1, 1),
    (1, 1, 0, 0, 2, 1, 1),
    (2, 2, 0, 0, 2, 1, 1),
    (3, 3, 24, 24, 1, 24, 24),
    (3, 3, 36, 36, 1, 36, 36),
    (3, 3, 12, 12, 1, 12, 12),
    (3, 3, 2, 2, 1, 2, 2),
    (1, 3, 0, 1, 1, 1, 1),
    (1, 3, 0, 3, 1, 1, 3),
    (1, 3, 0, 5, 1, 1, 5),
    (1, 7, 0, 3, 1, 1, 1),
    (1, 7, 0, 9, 1, 1, 3),
    (1, 7, 0, 15, 1, 1, 5),
    (1, 11, 0, 5, 1, 1, 1),
    (1, 11, 0, 15, 1, 1, 3),
    (1, 11, 0, 25, 1, 1, 5),
    (7, 1, 3, 0, 1, 1, 1),
    # ... the dilation-4 3x3 and the 5x5 forwards of "same" / "valid" 5x5
    # dgrads
    (3, 3, 4, 4, 1, 4, 4),
    (5, 5, 0, 0, 1, 1, 1),
    (5, 5, 2, 2, 1, 1, 1),
    (5, 5, 4, 4, 1, 1, 1),
    # WIP: the 1-D 1 x 16 stride-8 forward (H = 1: the row stride is moot)
    (1, 16, 0, 4, 8, 1, 1),
)
# WIP: the strided dense dgrads of direct_dgrad_flex_mfma, (KH, KW, PAD,
# pad_w, stride) (h1, the 1 x S one-row form, is not cached: no A/B win), and
# its (bk, split_c, bx, wt) knobs, the A/B winners (wt: the dgrad's own
# filter, else the transposed one)
DGRAD_FLEX_LAYERS = (
    (3, 3, 1, 1, 2),
    (3, 3, 0, 0, 2),
    (2, 2, 0, 0, 2),
    # WIP: the 1-D 1 x 16 stride-8 dgrad (h1) and the 1 x 1 stride-2 one (zf:
    # dX's odd rows / columns are zeros the epilogue stores)
    (1, 16, 0, 4, 8),
    (1, 1, 0, 0, 2),
)
# WIP: (bk, bx, c_tail) of the zf tiles (on the dgrad's own filter, split_c
# 1; the A/B winners)
DGRAD_FLEX_ZF_KNOBS = ((256, 128, False), (256, 128, True), (192, 256, False))
# WIP: (bk, bx) of the h1 tiles (on the dgrad's own filter, split_c 1; the
# A/B winners)
DGRAD_FLEX_H1_KNOBS = ((256, 256), (128, 256), (128, 128))
# WIP: the knobs of the 1 x 16 stride-8 forward cell (the A/B winners)
FWD_FLEX_1D_S8_KNOBS = (
    dict(bk=256, split_c=1),
    dict(bk=128, split_c=1, xcd=True),
    dict(bk=128, split_c=1, bx=128, cs=4, xcd=True),
    dict(bk=128, split_c=2, bx=128, cs=4, xcd=True),
)
DGRAD_FLEX_KNOBS = (
    (256, 1, 256, False),
    (256, 1, 256, True),
    (128, 1, 128, True),
    (128, 4, 128, True),
    (128, 1, 256, True),
    (256, 1, 128, True),
    (256, 1, 128, False),
    (128, 1, 256, False),
)
# WIP: split_c of the 4-way in-block split tiles (cs=4, X128 x K128)
FWD_FLEX_CS4_SPLITS = (1, 2, 3, 4)
# WIP: split_c of the 2-way in-block split tiles (cs=2, X128 x K256; tap
# counts that are a multiple of 3)
FWD_FLEX_CS2_SPLITS = (1, 2, 3, 4)
# WIP: (bk, split_c) of the flattened-reduction (flat) tiles, C % 64 != 0
# (the A/B winners of a 23-point grid)
FWD_FLEX_FLAT_KNOBS = ((256, 1), (192, 1), (128, 4))
# WIP: (bk, split_c) of the K % 8 != 0 tiles (k_tail), 3x3 pad 1 stride 1 only
FWD_FLEX_KTAIL_KNOBS = ((64, 1), (64, 2), (64, 4))
# WIP: grouped forwards (and stride-1 grouped dgrads via forward) on the
# dense 3x3 "same" layer, fp16: (bk, bx, c_tail, wt) of the cpg / kpg the
# grouped layers have (56 = channel tail, 64, 128, 256, 512)
FWD_FLEX_GRP = True
FWD_FLEX_GRP_KNOBS = (
    (64, 256, False, False),
    (64, 256, True, False),
    (128, 256, False, False),
    (128, 256, True, False),
    (128, 128, False, False),
    (256, 256, False, False),
    (256, 128, False, False),
    (128, 256, False, True),
    (128, 256, True, True),
    (128, 128, False, True),
    (256, 128, False, True),
)  # (bk 256 bx 256 wt: VGPR spills, scratch)
FWD_FLEX_KNOBS = tuple(
    (bk, sc) for bk in (256, 128, 64) for sc in (1, 2, 3, 4, 6, 8, 12, 16)
)  # WIP: split-K pieces sized to fill the CUs
# WIP: the flex grids trimmed to the measured winners. Knob sets of the flex
# grids as label knob strings (name=value-...), and per
# layer cell "<dtype>-f<KH>x<KW>-p<PAD>x<PAD_W>-s<stride>-d<dil_h>x<dil_w>" the
# indices of the ones it is offered. The knobs: tile K (bk) and pixels (bx),
# split_c, the in-block split (cs 2 / 4), the XCD walk (xcd, kmaj, sw: taps
# swept at compile time), a channel tail (c_tail) or flattened reduction
# (flat), k_tail, grouped (grp), the dgrad's own filter (wt, else the
# transposed one), the zero-phase and one-row dgrad forms (zf, zl, h1).
FWD_FLEX_KEPT = (
    "bk=128-bx=128-cs=4-kmaj=true-split_c=1-wt=true-xcd=true",
    "bk=128-bx=128-cs=4-kmaj=true-split_c=1-xcd=true",
    "bk=128-bx=128-cs=4-kmaj=true-split_c=3-xcd=true",
    "bk=128-bx=128-cs=4-split_c=1",
    "bk=128-bx=128-cs=4-split_c=1-wt=true",
    "bk=128-bx=128-cs=4-split_c=1-wt=true-xcd=true",
    "bk=128-bx=128-cs=4-split_c=1-xcd=true",
    "bk=128-bx=128-cs=4-split_c=2",
    "bk=128-bx=128-cs=4-split_c=2-wt=true",
    "bk=128-bx=128-cs=4-split_c=2-wt=true-xcd=true",
    "bk=128-bx=128-cs=4-split_c=2-xcd=true",
    "bk=128-bx=128-cs=4-split_c=3",
    "bk=128-bx=128-cs=4-split_c=3-xcd=true",
    "bk=128-bx=128-cs=4-split_c=4",
    "bk=128-bx=128-cs=4-split_c=4-wt=true",
    "bk=128-bx=128-cs=4-split_c=4-wt=true-xcd=true",
    "bk=128-bx=128-split_c=1",
    "bk=128-bx=128-split_c=1-wt=true",
    "bk=128-bx=128-split_c=12-wt=true",
    "bk=128-bx=128-split_c=8-wt=true",
    "bk=128-c_tail=true-split_c=1-sw=true-xcd=2",
    "bk=128-c_tail=true-split_c=1-sw=true-xcd=true",
    "bk=128-flat=true-split_c=4",
    "bk=128-kmaj=true-split_c=1-sw=true-xcd=2",
    "bk=128-kmaj=true-split_c=1-sw=true-xcd=true",
    "bk=128-kmaj=true-split_c=1-wt=true-xcd=true",
    "bk=128-kmaj=true-split_c=6-sw=true-xcd=true",
    "bk=128-split_c=1",
    "bk=128-split_c=1-sw=true",
    "bk=128-split_c=1-sw=true-xcd=true",
    "bk=128-split_c=1-wt=true",
    "bk=128-split_c=1-wt=true-xcd=true",
    "bk=128-split_c=1-xcd=true",
    "bk=128-split_c=12-sw=true",
    "bk=128-split_c=12-wt=true-xcd=true",
    "bk=128-split_c=2",
    "bk=128-split_c=4",
    "bk=128-split_c=6",
    "bk=128-split_c=6-xcd=true",
    "bk=192-c_tail=true-split_c=1-sw=true-xcd=true",
    "bk=192-flat=true-split_c=1",
    "bk=192-split_c=1",
    "bk=192-split_c=1-sw=true",
    "bk=192-split_c=1-wt=true",
    "bk=192-split_c=4-sw=true",
    "bk=256-bx=128-c_tail=true-split_c=16-sw=true-wt=true",
    "bk=256-bx=128-cs=2-kmaj=true-split_c=1-wt=true-xcd=true",
    "bk=256-bx=128-cs=2-kmaj=true-split_c=1-xcd=true",
    "bk=256-bx=128-cs=2-split_c=1",
    "bk=256-bx=128-cs=2-split_c=1-xcd=true",
    "bk=256-bx=128-cs=2-split_c=3",
    "bk=256-bx=128-cs=2-split_c=3-xcd=true",
    "bk=256-bx=128-grp=true-split_c=1-sw=true",
    "bk=256-bx=128-grp=true-split_c=1-sw=true-wt=true",
    "bk=256-bx=128-grp=true-split_c=1-wt=true",
    "bk=256-bx=128-split_c=1",
    "bk=256-bx=128-split_c=1-wt=true",
    "bk=256-bx=128-split_c=8-wt=true",
    "bk=256-c_tail=true-kmaj=true-split_c=1-xcd=true",
    "bk=256-c_tail=true-split_c=1",
    "bk=256-c_tail=true-split_c=1-sw=true-wt=true-xt8=true",
    "bk=256-c_tail=true-split_c=1-xcd=true",
    "bk=256-c_tail=true-split_c=3-sw=true-wt=true-xt8=true",
    "bk=256-c_tail=true-split_c=3-wt=true-xt8=true",
    "bk=256-c_tail=true-split_c=8-wt=true-xt8=true",
    "bk=256-flat=true-split_c=1",
    "bk=256-kmaj=true-split_c=1-sw=true-xcd=2",
    "bk=256-kmaj=true-split_c=1-sw=true-xcd=true",
    "bk=256-kmaj=true-split_c=1-wt=true-xcd=true",
    "bk=256-kmaj=true-split_c=1-xcd=true",
    "bk=256-split_c=1",
    "bk=256-split_c=1-sw=true",
    "bk=256-split_c=1-sw=true-wt=true-xcd=true-xt8=true",
    "bk=256-split_c=1-sw=true-wt=true-xt8=true",
    "bk=256-split_c=1-sw=true-xcd=2",
    "bk=256-split_c=1-sw=true-xcd=true",
    "bk=256-split_c=1-wt=true",
    "bk=256-split_c=1-wt=true-xt8=true",
    "bk=256-split_c=1-xcd=true",
    "bk=256-split_c=2",
    "bk=256-split_c=3",
    "bk=256-split_c=3-xcd=true",
    "bk=256-split_c=4",
    "bk=256-split_c=4-xcd=true",
    "bk=64-c_tail=true-grp=true-split_c=1",
    "bk=64-c_tail=true-grp=true-split_c=1-sw=true",
    "bk=64-grp=true-split_c=1",
    "bk=64-k_tail=true-split_c=1",
    "bk=64-k_tail=true-split_c=2",
    "bk=64-k_tail=true-split_c=4",
    "bk=64-split_c=1",
    "bk=64-split_c=1-sw=true",
    "bk=64-split_c=1-sw=true-xcd=true",
    "bk=64-split_c=1-xcd=true",
)
FWD_FLEX_CELL_KEPT = {
    "bf16-f1x1-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 22 27 32 35 36 37 38 40 41 55 59 65 70 78 "
        "79 80 81 82 83 90 93"
    ),
    "bf16-f1x11-p0x15-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x11-p0x25-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x11-p0x5-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x16-p0x4-s8-d1x1": "6 10 32 70",
    "bf16-f1x3-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f1x3-p0x1-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 "
        "64 65 70 71 72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x3-p0x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f1x3-p0x3-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x3-p0x5-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x7-p0x15-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x7-p0x3-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f1x7-p0x9-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f2x2-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 22 27 28 29 32 33 35 36 37 38 40 41 55 59 "
        "65 70 71 75 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x1-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x1-p1x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x1-p2x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x3-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 67 "
        "70 71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x3-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 22 28 29 32 33 37 38 40 41 48 49 50 51 55 "
        "59 65 70 71 75 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x3-p12x12-s1-d12x12": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x3-p1x1-s1-d1x1": (
        "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 26 28 29 30 "
        "31 32 33 34 37 38 40 41 42 43 44 45 47 48 49 50 51 55 56 57 59 "
        "60 62 63 64 65 66 67 70 71 72 73 75 76 77 78 80 81 83 87 88 89 "
        "90 91 92 93"
    ),
    "bf16-f3x3-p1x1-s2-d1x1": (
        "1 3 6 7 10 11 12 13 16 22 27 28 29 32 33 35 36 37 38 40 41 48 49 "
        "50 51 55 59 65 70 71 75 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x3-p24x24-s1-d24x24": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x3-p2x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f3x3-p2x2-s1-d2x2": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x3-p36x36-s1-d36x36": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "bf16-f3x3-p4x4-s1-d4x4": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f5x5-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f5x5-p2x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f5x5-p4x4-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "bf16-f7x1-p3x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x1-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 22 27 32 35 36 37 38 40 41 55 58 59 61 65 "
        "70 78 79 80 81 82 83 90 93"
    ),
    "fp16-f1x11-p0x15-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x11-p0x25-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 76 "
        "77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x11-p0x5-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x16-p0x4-s8-d1x1": "6 10 32 70",
    "fp16-f1x3-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f1x3-p0x1-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 "
        "64 65 70 71 72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x3-p0x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f1x3-p0x3-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x3-p0x5-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x7-p0x15-s1-d1x5": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 25 27 28 29 30 31 "
        "32 33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 "
        "76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x7-p0x3-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 24 27 28 29 30 31 "
        "32 33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 "
        "76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f1x7-p0x9-s1-d1x3": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 25 27 28 29 30 31 "
        "32 33 34 35 36 37 38 40 41 43 45 55 56 57 59 65 70 71 72 73 75 "
        "76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f2x2-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 22 27 28 29 32 33 35 36 37 38 40 41 55 59 "
        "65 70 71 75 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f3x1-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 74 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x1-p1x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x1-p2x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x3-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 67 "
        "70 71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x3-p0x0-s2-d1x1": (
        "3 6 7 10 11 12 13 16 20 21 22 28 29 32 33 37 38 39 40 41 47 48 "
        "49 50 51 55 59 65 70 71 75 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x3-p12x12-s1-d12x12": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 69 70 "
        "71 72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f3x3-p1x1-s1-d1x1": (
        "0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 "
        "32 33 34 37 38 40 41 42 43 44 45 46 48 49 50 51 52 53 54 55 56 "
        "57 59 60 62 63 64 65 66 67 70 71 72 73 75 76 77 78 80 81 83 84 "
        "85 86 87 88 89 90 91 92 93"
    ),
    "fp16-f3x3-p1x1-s2-d1x1": (
        "1 3 6 7 10 11 12 13 16 22 23 24 27 28 29 32 33 35 36 37 38 40 41 "
        "47 48 49 50 51 55 59 65 67 70 71 75 78 79 80 81 82 83 90 91 92 "
        "93"
    ),
    "fp16-f3x3-p24x24-s1-d24x24": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 69 70 "
        "71 72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f3x3-p2x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 60 62 63 64 65 70 "
        "71 72 73 75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f3x3-p2x2-s1-d2x2": (
        "1 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 "
        "32 33 34 35 36 37 38 40 41 43 45 47 48 49 50 51 55 56 57 59 65 "
        "67 70 71 72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f3x3-p36x36-s1-d36x36": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
    "fp16-f3x3-p4x4-s1-d4x4": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 48 49 50 51 55 56 57 59 65 68 70 71 72 73 "
        "75 76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f5x5-p0x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f5x5-p2x2-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f5x5-p4x4-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 28 29 30 31 32 33 "
        "34 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 72 73 75 "
        "76 77 78 80 81 83 90 91 92 93"
    ),
    "fp16-f7x1-p3x0-s1-d1x1": (
        "3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 22 27 28 29 30 31 32 "
        "33 34 35 36 37 38 40 41 43 45 55 56 57 59 60 62 63 64 65 70 71 "
        "72 73 75 76 77 78 79 80 81 82 83 90 91 92 93"
    ),
}
DGRAD_FLEX_KEPT = (
    "bk=128-bx=128-h1=true-split_c=1-wt=true",
    "bk=128-bx=128-split_c=1-wt=true",
    "bk=128-bx=128-split_c=1-wt=true-zf=true-zl=8",
    "bk=128-bx=128-split_c=4-wt=true",
    "bk=128-h1=true-split_c=1-wt=true",
    "bk=128-split_c=1",
    "bk=128-split_c=1-wt=true",
    "bk=192-split_c=1-wt=true-zf=true",
    "bk=256-bx=128-c_tail=true-split_c=1-wt=true-zf=true-zl=8",
    "bk=256-bx=128-split_c=1-wt=true",
    "bk=256-bx=128-split_c=1-wt=true-zf=true",
    "bk=256-bx=128-split_c=1-wt=true-zf=true-zl=8",
    "bk=256-h1=true-split_c=1-wt=true",
    "bk=256-split_c=1",
    "bk=256-split_c=1-wt=true",
)
DGRAD_FLEX_CELL_KEPT = {
    "bf16-f1x1-p0x0-s2-d1x1": "7 10 11",
    "bf16-f1x16-p0x4-s8-d1x1": "0 4 12",
    "bf16-f2x2-p0x0-s2-d1x1": "1 3 5 6 9 13 14",
    "bf16-f3x3-p0x0-s2-d1x1": "1 3 5 6 9 13 14",
    "bf16-f3x3-p1x1-s2-d1x1": "1 3 5 6 9 13 14",
    "fp16-f1x1-p0x0-s2-d1x1": "2 7 8 10 11",
    "fp16-f1x16-p0x4-s8-d1x1": "0 4 12",
    "fp16-f2x2-p0x0-s2-d1x1": "1 3 5 6 9 13 14",
    "fp16-f3x3-p0x0-s2-d1x1": "1 3 5 6 9 13 14",
    "fp16-f3x3-p1x1-s2-d1x1": "1 3 5 6 9 13 14",
}


def _flex_knobs(spec: str) -> dict:
    """The knob dict of a ``name=value-name=value`` knob string."""
    return {
        k: True if v == "true" else int(v)
        for k, v in (part.split("=") for part in spec.split("-"))
    }


def _flex_cell(dtype: str, caps: DirectCaps) -> str:
    """The ``*_FLEX_CELL_KEPT`` key of a layer cell."""
    return (
        f"{dtype}-f{caps.KH}x{caps.KW}-p{caps.PAD}x{caps.PAD_W}"
        f"-s{caps.stride}-d{caps.dil_h}x{caps.dil_w}"
    )


def _flex_trimmed(variant: str, dtype: str, caps: Optional[DirectCaps]) -> bool:
    """Whether the kept tables cover this flex cell (``caps`` None: every
    cell): its knob sets are then the kept ones alone, and the generic flex
    grid and the extra cells do not add to them."""
    cell_kept = {
        _FWD_FLEX_MFMA: FWD_FLEX_CELL_KEPT,
        _DGRAD_FLEX_MFMA: DGRAD_FLEX_CELL_KEPT,
    }.get(variant)
    if cell_kept is None:
        return False
    return caps is None or _flex_cell(dtype, caps) in cell_kept


def _flex_kept(
    kept: Tuple[str, ...],
    cell_kept: Dict[str, str],
    dtype: str,
    caps: Optional[DirectCaps],
) -> Iterator[dict]:
    """The flex knob sets ``kept`` offers this layer cell (every one for
    ``caps`` None)."""
    if caps is None:
        ids = sorted(
            {i for k, v in cell_kept.items() if k.startswith(dtype) for i in v.split()},
            key=int,
        )
    else:
        ids = cell_kept.get(_flex_cell(dtype, caps), "").split()
    for i in ids:
        yield _flex_knobs(kept[int(i)])


# 1-D tap-reuse forward (direct_fwd_tap1d_mfma, gfx950): 1 x S filters, stride
# 1, any width dilation and padding; (KW, pad_w, dil_w) rows.  The kernel bakes
# filter width, padding, dilation, bk, nwv, seg, ck and the single-chunk flag;
# N, H, W, C and K are kernargs.  "Same"-padded rows (pad_w = dil_w * (S-1)/2)
# and "valid" rows (pad_w = 0) for the HiFi-GAN resblock and generator layers.
FWD_TAP1D_LAYERS = (
    # 1 x 3: "same"-padded at dilation 1, 3, 5; "valid" at dilation 1.
    (3, 1, 1),
    (3, 3, 3),
    (3, 5, 5),
    (3, 0, 1),
    # 1 x 7: "same"-padded at dilation 1, 3, 5; "valid" at dilation 1.
    (7, 3, 1),
    (7, 9, 3),
    (7, 15, 5),
    (7, 0, 1),
    # 1 x 11: "same"-padded at dilation 1, 3, 5.
    (11, 5, 1),
    (11, 15, 3),
    (11, 25, 5),
)
# (bk, nwv, ck, one) knobs of every tap1d row; seg is fixed at 9 (the spec
# default). ck and one depend on C (ck 32 for C % 64 != 0; one when C == ck),
# so they are knobs.
FWD_TAP1D_KNOBS = (
    (128, 8, 64, False),
    (128, 4, 64, False),
    (128, 4, 32, False),
    (64, 4, 64, False),
    (64, 4, 32, False),
    (64, 4, 64, True),
    (32, 4, 64, True),
    (32, 4, 32, True),
)
# Rows-in-registers forward (direct_fwd_rr_mfma, gfx950): knobs offered per
# (filter width, padding) cell of its capabilities, plain walk; both dtypes.
# kw16: K block (4 -> 128, 3 -> 96, 2 -> 64 output channels), k4w: 4 waves
# along K (K256), odd_c: odd number of 64-channel chunks, c_tail: C not a
# multiple of 64, c64 / one_c: one step per filter column / one 64-channel
# chunk per tile, grp: grouped rows, unfold: 32 images per tile (width 1).
FWD_RR_KNOBS = {
    (3, 1): (
        {},
        dict(grp=True),
        dict(k4w=True),
        dict(kw16=3),
        dict(one_c=True),
        dict(c64=True, kw16=2),
        dict(c_tail=True, k4w=True),
        dict(grp=True, kw16=2),
        dict(k4w=True, one_c=True),
        dict(kw16=2, odd_c=True),
        dict(kw16=2, one_c=True),
        dict(c64=True, kw16=2, odd_c=True),
        dict(c64=True, kw16=2, one_c=True),
        dict(grp=True, kw16=2, one_c=True),
    ),
    (3, 0): (
        {},
        dict(k4w=True),
        dict(kw16=3),
        dict(one_c=True),
        dict(c64=True, kw16=2),
        dict(c_tail=True, k4w=True),
        dict(k4w=True, one_c=True),
        dict(kw16=2, odd_c=True),
        dict(kw16=2, one_c=True),
        dict(c64=True, kw16=2, odd_c=True),
        dict(c64=True, kw16=2, one_c=True),
    ),
    (3, 2): (
        {},
        dict(k4w=True),
        dict(kw16=3),
        dict(c64=True, kw16=2),
        dict(c_tail=True, k4w=True),
        dict(kw16=2, odd_c=True),
        dict(c64=True, kw16=2, odd_c=True),
    ),
    (1, 0): (
        {},
        dict(k4w=True),
        dict(kw16=3),
        dict(unfold=True),
        dict(k4w=True, unfold=True),
        dict(kw16=2, odd_c=True),
    ),
    (1, 1): (
        {},
        dict(k4w=True),
        dict(kw16=3),
        dict(unfold=True),
        dict(k4w=True, unfold=True),
        dict(kw16=2, odd_c=True),
        dict(kw16=2, one_c=True, unfold=True),
    ),
    (1, 2): (
        {},
        dict(k4w=True),
        dict(kw16=3),
        dict(unfold=True),
        dict(k4w=True, unfold=True),
        dict(kw16=2, odd_c=True),
    ),
}
# Row-streaming forward (direct_fwd_rowstream_mfma, gfx950): dense 3x3, pad 1,
# stride 1. The weights live in VGPRs, so C and K are baked and travel as
# knobs (c, k) next to the strip width pw and the strip height hs.
FWD_ROWSTREAM_CK = tuple((c, k) for c in (32, 64, 96, 128, 160, 192) for k in (32, 64))
FWD_ROWSTREAM_PW_HS = tuple((32, hs) for hs in (2, 4, 8, 16, 32, 64)) + tuple(
    (64, hs) for hs in (16, 32, 64)
)
FWD_ROWSTREAM_KNOBS = tuple(
    (c, k, pw, hs) for c, k in FWD_ROWSTREAM_CK for pw, hs in FWD_ROWSTREAM_PW_HS
)
# Tap-outer WMMA forward (direct_fwd_tapouter_wmma): the "same"-padded dilated
# 3x3 rows of atrous / ASPP layers it serves, (PAD, dil); stride 1.
FWD_TAPOUTER_DILATIONS = (
    (2, 2),
    (4, 4),
    (6, 6),
    (12, 12),
    (18, 18),
    (24, 24),
    (36, 36),
)
# (waves_k, waves_p, tiles_k, tiles_p, tile_w, ck, stages): the best few per
# shape of a tuning sweep over dilated 3x3 layers of 2048 -> 256 channels.
FWD_TAPOUTER_KNOBS = (
    (1, 4, 8, 2, 16, 64, 2),
    (1, 4, 8, 2, 16, 128, 2),
    (2, 2, 4, 2, 16, 128, 2),
    (2, 2, 4, 4, 8, 128, 2),
    (2, 2, 4, 4, 16, 64, 2),
    (2, 2, 4, 4, 16, 128, 2),
    (2, 2, 4, 4, 32, 128, 2),
    (2, 4, 4, 2, 16, 64, 2),
    (4, 1, 4, 4, 16, 128, 2),
    (4, 2, 4, 4, 16, 64, 2),
)
# Tap-outer without TDM (gfx12 RDNA, 64 KB LDS): eight-wave blocks whose two
# step slots (window + weights) and staged Y tile fit.
FWD_TAPOUTER_RDNA_KNOBS = (
    (1, 8, 4, 2, 32, 32, 2),
    (2, 4, 4, 2, 16, 32, 2),
    (2, 4, 4, 2, 8, 32, 2),
)
# fwd_smallc_wmma: (waves_k, waves_p, tiles_k, tiles_p, out_h, out_w,
# tiles_per_block, tdm_store); the best few per stem of a tuning sweep.
FWD_SMALLC_KNOBS = (
    (1, 1, 2, 4, 4, 16, 8, 1),
    (1, 1, 2, 8, 8, 16, 1, 1),
    (1, 1, 2, 8, 8, 16, 2, 1),
    (1, 1, 2, 8, 8, 16, 4, 1),
    (1, 1, 2, 8, 8, 16, 8, 1),
    (1, 1, 4, 4, 2, 32, 1, 1),
    (1, 1, 4, 4, 4, 16, 1, 1),
    (1, 1, 4, 8, 8, 16, 1, 1),
    (1, 1, 4, 8, 8, 16, 2, 1),
    (1, 2, 4, 4, 8, 16, 4, 1),
    (1, 2, 4, 4, 8, 16, 8, 1),
    (1, 2, 8, 4, 2, 64, 8, 1),
    (1, 2, 8, 4, 4, 32, 4, 1),
    (1, 2, 8, 4, 4, 32, 8, 1),
    (1, 4, 8, 4, 4, 64, 4, 1),
    (2, 1, 2, 2, 2, 16, 1, 1),
    (2, 1, 2, 4, 4, 16, 1, 1),
    (2, 1, 2, 8, 8, 16, 1, 1),
    (2, 2, 2, 2, 4, 16, 1, 1),
    (2, 2, 2, 4, 4, 32, 1, 1),
    (2, 2, 2, 4, 8, 16, 1, 1),
    (2, 4, 2, 4, 4, 64, 2, 1),
    (2, 8, 2, 2, 8, 32, 4, 1),
    (2, 8, 2, 4, 8, 64, 2, 1),
)
# fwd_smallc_mfma (gfx950): (waves_k, waves_p, tiles_k, tiles_p, out_h, out_w,
# tiles_per_block, prefetch); the best few per stem of a tuning sweep.
FWD_SMALLC_MFMA_KNOBS = (
    (1, 4, 1, 4, 4, 64, 1, False),
    (1, 4, 1, 4, 8, 32, 1, False),
    (1, 4, 1, 4, 8, 32, 4, False),
    (1, 4, 1, 4, 8, 32, 4, True),
    (1, 4, 1, 4, 16, 16, 1, False),
    (1, 4, 2, 2, 1, 128, 1, False),
    (1, 4, 2, 2, 4, 32, 1, False),
    (1, 4, 2, 2, 4, 32, 4, True),
    (1, 4, 2, 2, 4, 32, 8, True),
    (1, 4, 2, 2, 8, 16, 1, False),
    (1, 4, 2, 4, 2, 128, 1, False),
    (1, 4, 2, 4, 2, 128, 4, True),
    (1, 4, 2, 4, 2, 128, 8, True),
    (1, 4, 2, 4, 4, 64, 1, False),
    (1, 4, 2, 4, 4, 64, 4, True),
    (1, 4, 2, 4, 8, 32, 1, False),
    (1, 4, 2, 4, 8, 32, 4, False),
    (1, 4, 2, 4, 8, 32, 4, True),
    (1, 4, 2, 4, 16, 16, 1, False),
    (1, 4, 2, 4, 16, 16, 4, True),
    (1, 4, 4, 1, 8, 8, 8, True),
    (1, 4, 4, 2, 2, 64, 4, True),
    (1, 4, 4, 2, 2, 64, 8, False),
    (1, 4, 4, 4, 4, 64, 1, False),
    (1, 4, 4, 4, 4, 64, 4, True),
    (1, 4, 4, 4, 4, 64, 8, True),
    (1, 4, 4, 4, 8, 32, 4, True),
    (1, 4, 4, 4, 8, 32, 8, True),
    (1, 4, 4, 4, 16, 16, 8, True),
    (1, 8, 4, 2, 8, 32, 4, True),
    (2, 2, 2, 2, 1, 64, 1, False),
    (2, 2, 2, 2, 2, 32, 1, False),
    (2, 2, 2, 2, 2, 32, 4, True),
    (2, 2, 2, 2, 4, 16, 1, False),
    (2, 2, 2, 2, 4, 16, 4, True),
    (2, 2, 2, 2, 8, 8, 1, False),
    (2, 4, 2, 2, 2, 64, 1, False),
)
# LDS-DMA ping-pong MFMA forward (direct_fwd_pp_mfma, gfx950): "same"-padded
# square filters (the output-channel blocks are the kernel module's BLOCK_K).
FWD_PP_MFMA_FILTERS = (3,)
# fwd_smallk_mfma (gfx950): (waves, out_h, out_w); a first grid of 4 / 8 waves
# over 8..32-pixel square-ish output tiles and full-width 1-row strips.
FWD_SMALLK_MFMA_KNOBS = tuple(
    (w, oh, ow)
    for w in (4, 8)
    for oh, ow in (
        (8, 8),
        (8, 16),
        (16, 16),
        (16, 32),
        (32, 32),
        (4, 64),
        (1, 128),
        (2, 128),
    )
)
# fwd_smallc_wmma without TDM (gfx12 RDNA): (waves_k, waves_p, tiles_k,
# tiles_p, out_h, out_w, tiles_per_block, k_fast). Every lane stores its own
# output runs (no tdm_store). k_fast walks the output-channel blocks of a tile
# group next to each other in the grid, so the blocks in flight write whole
# NHWC pixel rows; its wide-block / long-walk rows come from a sweep over the
# C=4 stems with several channel blocks.
FWD_SMALLC_RDNA_KNOBS = (
    (1, 1, 2, 4, 4, 16, 8, False),
    (1, 1, 2, 4, 4, 16, 8, True),
    (1, 1, 2, 8, 8, 16, 1, False),
    (1, 1, 2, 8, 8, 16, 1, True),
    (1, 1, 2, 8, 8, 16, 2, False),
    (1, 1, 2, 8, 8, 16, 2, True),
    (1, 1, 2, 8, 8, 16, 4, False),
    (1, 1, 4, 4, 2, 32, 1, False),
    (1, 1, 4, 4, 2, 32, 1, True),
    (1, 1, 4, 4, 4, 16, 1, False),
    (1, 1, 4, 4, 4, 16, 1, True),
    (1, 2, 4, 4, 8, 16, 4, False),
    (1, 2, 4, 4, 8, 16, 4, True),
    (2, 1, 2, 2, 2, 16, 1, False),
    (2, 1, 2, 2, 2, 16, 1, True),
    (2, 1, 2, 4, 4, 16, 1, False),
    (2, 1, 2, 4, 4, 16, 1, True),
    (2, 1, 2, 8, 8, 16, 1, False),
    (2, 1, 2, 8, 8, 16, 1, True),
    (2, 2, 2, 2, 4, 16, 1, False),
    (2, 2, 2, 2, 4, 16, 1, True),
    (2, 2, 2, 4, 4, 32, 1, False),
    (2, 2, 2, 4, 4, 32, 1, True),
    (2, 2, 2, 4, 8, 16, 1, False),
    (2, 2, 2, 4, 8, 16, 1, True),
    (2, 4, 2, 4, 4, 64, 2, False),
    (2, 4, 2, 4, 4, 64, 2, True),
    (2, 8, 2, 2, 8, 32, 4, False),
    (2, 8, 2, 2, 8, 32, 4, True),
    (2, 8, 2, 4, 8, 64, 2, False),
    (2, 8, 2, 4, 8, 64, 2, True),
    (2, 8, 2, 2, 8, 32, 8, True),
    (4, 4, 2, 2, 4, 32, 4, True),
    (2, 4, 2, 4, 8, 32, 4, True),
    (4, 2, 4, 2, 4, 16, 4, True),
    (8, 1, 2, 4, 4, 16, 4, True),
    (2, 8, 2, 2, 2, 128, 4, True),
    (2, 8, 2, 2, 2, 128, 8, True),
)
# fwd_smallc_wmma, tap-major gfx12 RDNA path (C a multiple of 8), same
# columns, all k_fast: the best rows of a sweep over the C=16 VAE layers.
FWD_SMALLC_RDNA_VEC_KNOBS = (
    (2, 2, 2, 2, 4, 16, 4, True),
    (2, 2, 2, 2, 4, 16, 8, True),
    (2, 2, 2, 2, 4, 16, 2, True),
    (4, 2, 2, 2, 4, 16, 4, True),
    (4, 1, 2, 4, 4, 16, 4, True),
    (2, 2, 4, 2, 4, 16, 4, True),
    (2, 1, 2, 4, 4, 16, 4, True),
    (2, 1, 2, 2, 2, 16, 4, True),
)
# fwd_smallk_wmma: (waves_c, waves_p, tiles_c, tiles_p, out_h, out_w, ck,
# stages, prefetch); prefetch builds with the iterative-ilp scheduler.
FWD_SMALLK_KNOBS = (
    (1, 4, 3, 3, 6, 16, 64, 2, True),
    (1, 4, 3, 3, 6, 16, 64, 3, True),
    (1, 4, 3, 4, 12, 12, 64, 3, True),
    (3, 2, 1, 5, 10, 10, 64, 3, True),
    (3, 4, 1, 4, 12, 12, 64, 3, False),
    (3, 4, 1, 4, 12, 12, 64, 3, True),
)
# Per-layer knob rows where the K=4 rows above do not fit: the GEMM column
# block is R*S*K rounded up to 16 (32 for 3x3 K=3, 16 for 1x7 K=1).
FWD_SMALLK_KNOBS_BY_LAYER = {
    (3, 3, 3): (
        (1, 3, 2, 3, 6, 16, 32, 2, True),
        (1, 3, 2, 3, 6, 16, 32, 3, True),
        (1, 3, 2, 3, 6, 16, 64, 2, False),
        (1, 3, 2, 3, 6, 16, 64, 2, True),
        (1, 2, 2, 4, 6, 14, 32, 2, True),
        (1, 2, 2, 4, 6, 14, 64, 2, True),
        (1, 4, 2, 3, 4, 30, 64, 2, True),
        (1, 4, 2, 3, 10, 14, 64, 2, True),
        (1, 4, 2, 3, 6, 16, 32, 2, True),
        (1, 4, 2, 3, 6, 16, 64, 2, True),
        (1, 4, 2, 4, 6, 30, 32, 3, True),
        (1, 4, 2, 4, 6, 30, 64, 2, True),
        (1, 4, 2, 4, 14, 14, 64, 2, True),
        (2, 4, 1, 4, 14, 14, 64, 2, True),
        (1, 2, 2, 4, 2, 30, 64, 2, True),
        (1, 4, 2, 2, 2, 30, 64, 2, True),
        (1, 8, 2, 4, 14, 30, 64, 2, True),
        (1, 4, 2, 8, 14, 30, 64, 2, False),
    ),
    (1, 7, 1): (
        (1, 2, 1, 2, 1, 58, 32, 2, True),
        (1, 2, 1, 4, 1, 122, 32, 2, False),
        (1, 2, 1, 8, 1, 250, 32, 2, True),
        (1, 2, 1, 4, 1, 122, 32, 2, True),
        (1, 4, 1, 2, 1, 122, 32, 2, True),
        (1, 4, 1, 4, 1, 250, 32, 2, False),
        (1, 4, 1, 4, 1, 250, 32, 2, True),
        (1, 8, 1, 2, 1, 250, 32, 2, True),
        (1, 4, 1, 8, 1, 506, 32, 2, True),
        (1, 8, 1, 4, 1, 506, 32, 2, True),
    ),
    # 3x3 K=1: 9 GEMM columns in one 16-wide tile; windows fill block_p.
    (3, 3, 1): (
        (1, 2, 1, 4, 6, 14, 32, 2, True),
        (1, 2, 1, 8, 14, 14, 32, 2, True),
        (1, 4, 1, 4, 14, 14, 32, 2, True),
        (1, 4, 1, 4, 6, 30, 32, 2, False),
        (1, 4, 1, 4, 6, 30, 32, 2, True),
        (1, 4, 1, 8, 14, 30, 32, 2, True),
        (1, 4, 1, 8, 2, 126, 32, 2, True),
        (1, 8, 1, 4, 14, 30, 32, 2, True),
        (1, 8, 1, 8, 30, 30, 32, 2, True),
        (1, 8, 1, 8, 14, 62, 32, 2, True),
    ),
}
# fwd_smallk_wmma without TDM (gfx12 RDNA), same columns: at most two LDS
# slots, the rows of the tables above that serve those targets, by layer.
FWD_SMALLK_RDNA_KNOBS = ((3, 2, 1, 5, 10, 10, 64, 2, True),)
FWD_SMALLK_RDNA_KNOBS_BY_LAYER = {
    (3, 3, 3): (
        (1, 3, 2, 3, 6, 16, 32, 2, True),
        (1, 3, 2, 3, 6, 16, 64, 2, False),
        (1, 3, 2, 3, 6, 16, 64, 2, True),
        (1, 2, 2, 4, 6, 14, 32, 2, True),
        (1, 4, 2, 3, 4, 30, 64, 2, True),
        (1, 4, 2, 3, 10, 14, 64, 2, True),
        (1, 4, 2, 3, 6, 16, 32, 2, True),
        (1, 4, 2, 3, 6, 16, 64, 2, True),
        (1, 4, 2, 4, 6, 30, 32, 2, True),
    ),
    (1, 7, 1): (
        (1, 2, 1, 2, 1, 58, 32, 2, True),
        (1, 2, 1, 4, 1, 122, 32, 2, False),
        (1, 2, 1, 8, 1, 250, 32, 2, True),
        (1, 2, 1, 4, 1, 122, 32, 2, True),
        (1, 4, 1, 2, 1, 122, 32, 2, True),
        (1, 4, 1, 4, 1, 250, 32, 2, False),
        (1, 4, 1, 4, 1, 250, 32, 2, True),
        (1, 8, 1, 2, 1, 250, 32, 2, True),
    ),
}


def wgrad_waves() -> Tuple[Tuple[int, int, int], ...]:
    """Every (waves_k, waves_c, waves_q) the wgrad cache builds."""
    out = set(WGRAD_WAVES_FIXED)
    out.update((wk, wc, 1) for wk in WGRAD_WAVES_K_WIDE for wc in WGRAD_WAVES_C_WIDE)
    return tuple(
        sorted(w for w in out if w[0] * w[1] <= 16 and w[0] * w[1] * w[2] * 64 <= 1024)
    )


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectCaps:
    """What one binary is baked for; everything else about a shape is runtime.

    ``cpg = kpg = 0`` means the channel counts are runtime too (the non-grouped
    kernel).
    """

    KH: int
    PAD: int
    stride: int
    cpg: int
    kpg: int
    # Filter dilation per axis; only the variants that compute a dilated
    # convolution (direct_nongrouped, direct_fwd_wmma, direct_fwd_tapouter_wmma
    # and direct_dgrad_wmma) have rows with dilation.
    dil_h: int = 1
    dil_w: int = 1
    # Filter width and column padding where they differ from KH / PAD (0 and
    # -1: the same); only the rows of PER_AXIS_PAD_VARIANTS
    # (kernels.conv.direct_variants) use them.
    kw: int = 0
    pad_w: int = -1

    @property
    def KW(self) -> int:
        return self.kw or self.KH

    @property
    def PAD_W(self) -> int:
        return self.PAD if self.pad_w < 0 else self.pad_w


def _grouped_channels() -> Tuple[int, ...]:
    # The reference library covers cpg == kpg in {4, 8, 16, 32}.
    return (4, 8, 16, 32)


# (cpg, kpg) of the dense (groups == 1) 3x3 convolutions whose dgrad the MFMA
# direct pipeline serves. Implicit GEMM maps dX channels to its N tile, so a
# narrow C (4, 24, 48) leaves most of every MFMA idle there, while the direct
# kernel reduces over K instead: on these shapes it runs up to twice as fast.
_DENSE_MFMA_DGRAD_CHANNELS = ((4, 320), (24, 24), (48, 192))


_DEPTHWISE_FILTERS = (3, 5, 7, 9, 11)
# Large-kernel depthwise forward (RepLKNet/ConvNeXt-style 13x13 and 31x31):
# stride 1, "same" padding only -- the layers that use them -- so they add a
# handful of capabilities rather than a full padding/stride range each.
_DEPTHWISE_FILTERS_LARGE = (13, 31)
# The output-stationary depthwise kernel keeps one filter row in registers, so
# large filters (RepLKNet-style 13x13 .. 31x31) build quickly; it covers
# every odd filter up to the depthwise limit.
_DEPTHWISE_TILED_FILTERS = tuple(range(3, 32, 2))
# Non-square depthwise filters the rotated-filter dgrad kernel caches.
_DEPTHWISE_TILED_DGRAD_RECT = ((51, 5), (5, 51))
_STRIDES = (1, 2)
# The non-grouped kernel exists for 3x3: its LDS halo reuse is what lets it beat
# implicit GEMM there. A 1x1 has no halo to share and is a plain GEMM.
_NONGROUPED_FILTERS = (3,)
# Wgrad filters the cache carries. The kernel takes any KH, KW <= 8; a 1x1
# wgrad is a plain GEMM with no halo to reuse, so it is left to implicit GEMM.
_WGRAD_FILTERS = (3, 5, 7)
# Input channel counts the dense small-C gather wgrad bakes (KW * C <= 96).
_GATHER_CHANNELS = (3, 4, 8, 16, 24, 32)
# Channels per group (= filters per group) the 4x4x4 MFMA grouped wgrad bakes.
_GROUPED_MFMA_CHANNELS = (4, 8)
# Small-channel (C=3) stems: (filter, stride, padding, output channels). The
# kernel bakes the channel counts, so each stem a network uses is a row: the
# 3x3/s2 and 7x7/s2 convolutional stems and the patchify stems of the
# transformer-style networks (4x4/s4, 14x14/s14, 16x16/s16).
_SMALL_C_STEMS = (
    (3, 2, 1, (16, 24, 32, 48, 64)),
    # The stride-1 3x3 input layers of the UNet / VAE / super-resolution
    # networks and the unpadded 3x3/s2 Inception stem.
    (3, 1, 1, (32, 64)),
    (3, 2, 0, (32,)),
    (7, 2, 3, (64,)),
    (4, 4, 0, (96, 128, 192)),
    (14, 14, 0, (1024, 1152, 1280)),
    (16, 16, 0, (768, 1024)),
)
# Stems with 4 input channels (filter, stride, padding, output channels): the
# latent-space input convolution of the latent diffusion UNets (4 latent
# channels -> 320, and the 512-wide variant).
_SMALL_C4_STEMS = ((3, 1, 1, (320, 512)),)
# Narrow stride-2 3x3 layers of the small classifiers and detectors
# ((filter, stride, padding, ((cpg, kpg), ...))): too few pixels and
# channels to fill an implicit-GEMM grid, so the small_c GEMM (any channel
# count a multiple of 8, the (s, c) runs loaded as 16 B vectors) serves them.
_SMALL_C_NARROW = ((3, 2, 1, ((64, 128),)),)
_SMALL_C_NARROW_CAPS = tuple(
    DirectCaps(KH=k, PAD=pad, stride=s, cpg=cpg, kpg=kpg)
    for k, s, pad, chans in _SMALL_C_NARROW
    for cpg, kpg in chans
)
# Their configs, per (dtype, cpg, kpg): (small_c tile, row_blocks) as in
# WGRAD_SMALL_C_CONFIGS, only the measured winners (few pixels, a short
# pixel split).
WGRAD_SMALL_C_NARROW_CONFIGS = {
    ("fp16", 64, 128): (((8, 1, 1, 3, 4, 2, 32, False), (32,)),),
}
# Small-K output convolutions (filter, padding, ((cpg, kpg), ...)), stride 1:
# the 3-channel image outputs of the VAE decoders and super-resolution nets
# and the 4-channel latent output of the diffusion UNets. They run the
# small_c kernel on the swapped problem (direct_wgrad_small_k).
_SMALL_K_OUTS = ((3, 1, ((64, 3), (128, 3), (320, 4))),)
# Their configs, per (dtype, cpg, kpg): the small_c tiles (the GEMM is the
# same shape, with C = kpg), split deeper over the pixels -- an output layer
# runs at full resolution. Only the measured winners.
_SMALL_K_WIDE = (
    ((8, 1, 1, 3, 4, 2, 32, False), (512,)),
    ((8, 1, 1, 3, 4, 4, 32, True), (512,)),
)
WGRAD_SMALL_K_CONFIGS = {
    ("fp16", 64, 3): (((1, 1, 2, 2, 0, 2, 8, False), (512, 2048)),),
    ("bf16", 128, 3): _SMALL_K_WIDE,
    ("bf16", 320, 4): _SMALL_K_WIDE,
}


def _small_c_tiles(table, dtype: str, caps):
    """The (tile, row_blocks) configs of a per-(dtype, cpg, kpg) table for
    ``caps``; every one of ``dtype``'s when ``caps`` is None."""
    if caps is not None:
        return table.get((dtype, caps.cpg, caps.kpg), ())
    return tuple(c for key, cfgs in table.items() if key[0] == dtype for c in cfgs)


# Depthwise wgrad filters (VALU kernel), stride 1 and 2.
_DW_WGRAD_FILTERS = (3, 5, 7)
# Depthwise filters of the Toeplitz WMMA wgrad kernel, stride 1.
_DW_WGRAD_WMMA_FILTERS = (7,)
# Its 1xK filters with "same" column padding (Conformer convolution module).
_DW_WGRAD_WMMA_1XK = (31,)
# Dilated 3x3 rows of the non-grouped kernel: (PAD, stride, dil_h, dil_w). The
# kernel bounds its rows and columns by the runtime output extents, so any
# padding works; the rows bake the "same" padding of the symmetric dilations
# and the asymmetric ones the reference workloads use (DeepLab-style row/column
# dilation with the padding of the undilated axis).
_NONGROUPED_DILATED = (
    (2, 1, 2, 2),
    (3, 1, 3, 3),
    (4, 1, 4, 4),
    (1, 1, 3, 1),
    (1, 2, 3, 1),
    (2, 1, 1, 2),
    (4, 1, 1, 4),
)


def _same_pad(kh: int) -> int:
    return (kh - 1) // 2


def _dgrad_fused_weights_fit(kh: int, cpg: int, kpg: int) -> bool:
    """Do the fused dgrad's preloaded weights fit their register budget?

    The kernel runs the transposed problem: its K-atoms cover the dgrad's
    ``kpg`` and its 16-row M-tiles the dgrad's ``cpg``; each (tap, atom,
    M-tile) fragment holds 2 VGPRs per 16-wide atom (4 per 32-wide one, at
    half the atoms), so the count does not depend on fold_k32.
    """
    from kernels.common.conv_direct_grouped import PRELOAD_WEIGHT_VGPR_BUDGET

    return kh * kh * -(-kpg // 16) * -(-cpg // 16) * 2 <= PRELOAD_WEIGHT_VGPR_BUDGET


def _large_depthwise_fwd_caps(max_kh: int = 31) -> Tuple["DirectCaps", ...]:
    return tuple(
        DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=1, kpg=1)
        for k in _DEPTHWISE_FILTERS_LARGE
        if k <= max_kh
    )


def _all_pads(kh: int) -> range:
    # The reference library takes the padding as a runtime value in [0, KH-1].
    return range(kh)


def _col_pads(kh: int) -> Tuple[int, ...]:
    # The column-streamed kernel can compute any PAD in [0, KH-1] (bar stride-1
    # over-padding, which its validator rejects), but every padding is its own
    # binary. The cache carries the two networks actually use -- "valid"
    # (PAD=0) and "same" -- rather than the whole range: the intermediate ones
    # would be two thirds of the variant's entries for shapes that are rare in
    # practice. Other paddings still build on demand (the JIT sweep).
    return tuple(sorted({0, _same_pad(kh)}))


# The native-NCHW forward and dgrad rows beyond the square "same"-padded 3x3 /
# 5x5: the filters of the shipped networks with a stride-2 pointwise or 2x2
# "valid" conv, 1 x R / R x 1 filters with their own column padding, and the
# "valid" 3x3 / 5x5 (Inception-style; the spec bounds rows and columns by the
# problem's output extents, so these need no "same" padding). Each takes the
# small lever grid only (_knob_grid), never the searched 3x3 geometries.
_NCHW_EXTRA_FILTER_CAPS: Tuple["DirectCaps", ...] = (
    DirectCaps(KH=1, PAD=0, stride=2, cpg=0, kpg=0),
    DirectCaps(KH=2, PAD=0, stride=2, cpg=0, kpg=0),
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=3, pad_w=1),
    DirectCaps(KH=1, PAD=0, stride=2, cpg=0, kpg=0, kw=4, pad_w=1),
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=7, pad_w=3),
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=11, pad_w=5),
    DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0, kw=1, pad_w=0),
    DirectCaps(KH=7, PAD=3, stride=1, cpg=0, kpg=0, kw=1, pad_w=0),
    DirectCaps(KH=5, PAD=0, stride=1, cpg=0, kpg=0),
    DirectCaps(KH=3, PAD=0, stride=1, cpg=0, kpg=0),
    DirectCaps(KH=3, PAD=0, stride=2, cpg=0, kpg=0),
)

# Native-NCHW wgrad rows that only carry ``w_tail`` binaries (_knob_grid):
# the "valid" 3x3 and 5x5 the corpus has only at W % 8 != 0 (no aligned grid
# there; the 5x5 on 5x5 maps, Wo 1).
_NCHW_WGRAD_TAIL_ONLY_CAPS: Tuple["DirectCaps", ...] = (
    DirectCaps(KH=3, PAD=0, stride=1, cpg=0, kpg=0),
    DirectCaps(KH=3, PAD=0, stride=2, cpg=0, kpg=0),
    DirectCaps(KH=5, PAD=0, stride=1, cpg=0, kpg=0),
)

# Native-NCHW wgrad rows with a padding of their own per axis (undilated):
# the 1 x R / R x 1 filters of _NCHW_EXTRA_FILTER_CAPS but the 1 x 4 stride-2
# one's 2-D form (its corpus rows are 1-D: H = 1, the row stride folded into
# the column one by the front end). The row padding offsets the window's
# rows, the column padding its halo columns (DirectNchwWgradSpec.halo_l), so
# the kernel is unchanged. Each row carries only its own knobs
# (_NCHW_WGRAD_PER_AXIS_KNOBS), for the shapes the corpus has on it: 1-D
# signals (H = 1, one-row tiles as the dilated 1 x R rows, the c_tail /
# c_mask forms for C 80 / K 1), the 17x17 Inception maps (w_tail, 32-wide
# channel tiles for C / K 160) and the 8x8 ones (8-wide tiles).
_NCHW_WGRAD_PER_AXIS_CAPS: Tuple["DirectCaps", ...] = (
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=3, pad_w=1),
    DirectCaps(KH=1, PAD=0, stride=2, cpg=0, kpg=0, kw=4, pad_w=1),
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=7, pad_w=3),
    DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0, kw=11, pad_w=5),
    DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0, kw=1, pad_w=0),
    DirectCaps(KH=7, PAD=3, stride=1, cpg=0, kpg=0, kw=1, pad_w=0),
)
_WG_1D = dict(tile_m=32, tile_c=32, waves_m=2, waves_c=2, tile_h=1)
_WG_1D_KNOBS = tuple(dict(_WG_1D, tile_w=tw) for tw in (64, 128))
_WG_17 = tuple(
    dict(tile_m=32, tile_c=32, waves_m=2, waves_c=2, tile_h=th, tile_w=tw, w_tail=True)
    for th, tw in ((2, 16), (4, 32))
)
_WG_8X8 = tuple(dict(tile_h=th, tile_w=8) for th in (4, 8))
_NCHW_WGRAD_PER_AXIS_KNOBS: Dict[Tuple[int, ...], tuple] = {
    (1, 3, 0, 1, 1): _WG_1D_KNOBS + _WG_8X8,
    (1, 4, 0, 1, 2): _WG_1D_KNOBS,
    (1, 7, 0, 3, 1): _WG_1D_KNOBS
    + (
        dict(_WG_1D, tile_w=64, c_tail=True),
        dict(_WG_1D, tile_m=16, waves_m=1, tile_w=64, c_mask=True),
    )
    + _WG_17,
    (1, 11, 0, 5, 1): _WG_1D_KNOBS,
    (3, 1, 1, 0, 1): _WG_8X8,
    (7, 1, 3, 0, 1): _WG_17,
}

# W / Wo tails of the native-NCHW families: per caps row (KH, KW, PAD, PAD_W,
# stride), the knobs built a second time with ``w_tail`` (binaries that serve
# W % 8 != 0 -- dgrad Wo, wgrad W or Wo -- and only those). A small set per
# row: the lever settings / searched 3x3 geometries that win most often on
# the row's aligned shapes (the narrow ones for the 3x3, as the tail widths
# are), no persistent geometries (w_tail does not take persist). Rows not
# listed get no tail binaries. The forward's searched 3x3 geometries are
# rows of conv_direct_nchw_fwd._AOT_GEOMS (decoded by nchw_fwd_knobs).
_FWD_LEVER_TAIL = (
    dict(lds_pad=8, waves_per_eu=0, pin_prefetch=True),
    dict(lds_pad=8, waves_per_eu=2, pin_prefetch=True),
)
_FWD_LEVER_TAIL_S2 = (
    dict(lds_pad=8, waves_per_eu=0, pin_prefetch=True, col_split=True),
    dict(lds_pad=8, waves_per_eu=2, pin_prefetch=False, col_split=True),
)
_FWD_TAIL_GEOMS = (
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 2, 16, 8, 0, 0, 8, ""),
    (2, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 8, 4, 64, 5, 8, "cs"),
    (2, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 4, 0, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 8, 0, 8, 1, 0, 0, 0, "cs"),
)
# Searched w_tail geometries of the 3x3 stride-1 rows (rows of
# conv_direct_nchw_fwd._AOT_GEOMS, decoded by nchw_fwd_knobs; "wt" = w_tail,
# "ct" = c_tail). The tail widths (35, 65, 73, 147, 149 ...) leave the 32 / 64
# column tiles part empty, so each table adds the column tiles (16 / 48 / 80 /
# 160 wide) and the waves / tile settings that win the corpus' tail shapes:
# _FWD_TAIL_S12_P1 / _DGRAD_FPROP_S12_P1 for the "same" 3x3 (forward and its
# dgrad-via-forward transpose), the _P0 tables for the "valid" 3x3 (whose
# dgrad transpose has padding 2), _FWD_CTAIL_S12_P0 for the valid 3x3 with C % 32
# != 0. The ps<N> rows are persistent (persist N; "pe" persist_ep), w_tail ones
# included.
_FWD_TAIL_S12_P1 = (
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, "wt"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 0, "wh+wt"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, "wt"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 1, 64, 2, 4, "wt"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, "wt"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 80, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 80, 64, 32, 2, 2, 2, 0, 0, 1, 64, 7, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 0, 0, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 4, 0, 5, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "wt"),
    (1, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 2, 2, 24, 1, 64, 2, 4, "wt"),
    (1, 0, "16x16x32", 8, 16, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 64, 32, 2, 4, 2, 2, 16, 1, 0, 0, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 8, 4, 2, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 0, 5, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "wt"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 0, "wt"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, "wt"),
    (1, 0, "16x16x32", 8, 48, 64, 32, 2, 2, 4, 0, 0, 1, 64, 3, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 80, 64, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
    (1, 0, "16x16x32", 16, 16, 32, 64, 1, 4, 4, 0, 8, 1, 64, 1, 8, "wh+wt"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 4, "wh+wt"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh+wt"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 4, "wh+wt"),
)
_FWD_TAIL_S12_P0 = (
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 80, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 80, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
)
_FWD_CTAIL_S12_P0 = (
    (1, 0, "16x16x32", 4, 48, 32, 32, 1, 4, 8, 2, 16, 1, 64, 2, 4, "wh+ct+wt"),
    (1, 0, "16x16x32", 8, 80, 64, 32, 1, 8, 4, 0, 0, 1, 64, 3, 8, "wh+ct+wt"),
)
_DGRAD_FPROP_S12_P1 = (
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, "wt"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 1, 64, 2, 4, "wt"),
    (1, 0, "16x16x32", 4, 48, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 48, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
    (1, 0, "16x16x32", 4, 80, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 4, 80, 64, 32, 2, 2, 2, 0, 0, 1, 64, 7, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 0, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 4, 0, 5, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "wt"),
    (1, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 4, 2, 8, 1, 0, 0, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 16, 64, 32, 2, 2, 4, 2, 0, 1, 64, 3, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 8, 4, 2, 16, 1, 64, 5, 4, "wh+wt"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "wt"),
    (1, 0, "16x16x32", 8, 48, 64, 32, 2, 2, 4, 0, 0, 1, 64, 3, 0, "wh+wt"),
    (1, 0, "16x16x32", 8, 80, 64, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 160, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 4, "wh+wt"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 4, "wh+wt"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh+wt"),
)
_DGRAD_FPROP_S12_P0 = (
    (1, 0, "16x16x32", 4, 80, 32, 32, 1, 4, 4, 2, 0, 1, 64, 2, 4, "wt"),
    (1, 0, "16x16x32", 8, 160, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
    (1, 0, "16x16x32", 16, 80, 32, 32, 1, 8, 4, 2, 0, 1, 64, 3, 8, "wh+wt"),
)
_WG_TAPS3 = dict(
    tile_m=32, tile_c=32, waves_m=1, waves_c=1, waves_t=3, tile_h=8, tile_w=16
)
_WG_2ROW = dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2)
# Dense "same" 3x3 stride-1 wgrad, row-pipelined (DirectNchwWgradSpec.pp):
# 32 x 32 wave tiles on 4 x 2 waves (512 threads) and, for K or C 64, on
# 2 x 2 waves; the rows per segment picked at run time.
_WG_PP = dict(pp=True, tile_w=32, tile_h=0)
_NCHW_WGRAD_PP_KNOBS: Dict[Tuple[int, ...], tuple] = {
    (3, 3, 1, 1, 1): (
        dict(_WG_PP, tile_m=128, tile_c=64, waves_m=4, waves_c=2),
        dict(_WG_PP, tile_m=64, tile_c=64, waves_m=2, waves_c=2),
    ),
}
_NCHW_TAIL_KNOBS: Dict[str, Dict[Tuple[int, ...], tuple]] = {
    DIRECT_NCHW_FWD: {
        (3, 3, 1, 1, 1): _FWD_TAIL_GEOMS + _FWD_TAIL_S12_P1,
        (3, 3, 1, 1, 2): _FWD_TAIL_GEOMS,
        (1, 1, 0, 0, 2): _FWD_LEVER_TAIL_S2,
        (2, 2, 0, 0, 2): (
            dict(lds_pad=8, waves_per_eu=2, pin_prefetch=True, col_split=True),
            dict(lds_pad=8, waves_per_eu=2, pin_prefetch=False, col_split=True),
        ),
        (3, 3, 0, 0, 2): _FWD_LEVER_TAIL_S2,
        (1, 7, 0, 3, 1): _FWD_LEVER_TAIL,
        (7, 1, 3, 0, 1): _FWD_LEVER_TAIL,
        (3, 3, 0, 0, 1): _FWD_LEVER_TAIL + _FWD_TAIL_S12_P0,
        (5, 5, 0, 0, 1): _FWD_LEVER_TAIL,
    },
    # (lds_pad, stage_group)
    DIRECT_NCHW_DGRAD: {
        (3, 3, 1, 1, 1): ((8, 4), (8, 8)),
        # (8, 4) / (0, 8) win more aligned rows but spill with the tail masks.
        (3, 3, 1, 1, 2): ((0, 4), (8, 1)),
        (1, 1, 0, 0, 2): ((8, 8), (0, 8)),
        (2, 2, 0, 0, 2): ((8, 8), (8, 4)),
        (1, 7, 0, 3, 1): ((8, 2), (8, 1)),
        (7, 1, 3, 0, 1): ((8, 8), (8, 4)),
        (3, 3, 0, 0, 2): ((8, 1), (8, 4)),
        (3, 3, 0, 0, 1): ((8, 4), (8, 8)),
        (5, 5, 0, 0, 1): ((8, 4), (8, 8)),
        (5, 5, 2, 2, 1): ((8, 4), (8, 8)),
    },
    DIRECT_NCHW_WGRAD: {
        (3, 3, 1, 1, 1): (_WG_TAPS3, dict(prefetch=False)),
        (3, 3, 0, 0, 1): (_WG_TAPS3, dict(prefetch=False)),
        (3, 3, 1, 1, 2): (_WG_TAPS3, _WG_2ROW),
        (3, 3, 0, 0, 2): (_WG_TAPS3, _WG_2ROW),
        (1, 1, 0, 0, 2): (_WG_2ROW, dict()),
        (2, 2, 0, 0, 2): (_WG_2ROW, dict(lds_buffers=2, tile_h=2)),
        # 25 taps: 16-wide channel tiles (C 48) or 5 tap waves keep the
        # accumulators within 256 registers.
        (5, 5, 2, 2, 1): (
            dict(tile_c=16, waves_c=1, waves_t=5),
            dict(tile_c=16, waves_c=1),
        ),
        # The 5x5 maps (Wo 1): one-row tiles, 32-wide channel tiles.
        (5, 5, 0, 0, 1): (
            dict(_WG_1D, tile_w=32),
            dict(_WG_1D, waves_c=1, waves_t=5, tile_w=32),
        ),
    },
}


# Channel tails of the native-NCHW families: per caps row, the knobs built a
# second time with ``c_tail`` (binaries that serve C % ck != 0 -- dgrad
# K % ck, wgrad K % tile_m or C % tile_c -- and only those, C and K multiples
# of 8). As _NCHW_TAIL_KNOBS: the settings that win most often on the row's
# aligned shapes, the small-channel ones first (the tail rows are C/K 16..80),
# no persistent or split-C geometries (c_tail takes neither). Rows whose
# corpus tail shapes also have a W / Wo tail carry ``w_tail`` too.
_FWD_CTAIL_GEOMS_S1 = (
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
)
_FWD_CTAIL_GEOMS_S2 = (
    (2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 8, 0, 8, 1, 0, 0, 0, "cs"),
    (2, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 4, 0, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
)
_NCHW_CTAIL_KNOBS: Dict[str, Dict[Tuple[int, ...], tuple]] = {
    DIRECT_NCHW_FWD: {
        (3, 3, 1, 1, 1): _FWD_CTAIL_GEOMS_S1,
        (3, 3, 1, 1, 2): _FWD_CTAIL_GEOMS_S2,
        (1, 7, 0, 3, 1): _FWD_LEVER_TAIL,
        (3, 3, 0, 0, 1): tuple(dict(k, w_tail=True) for k in _FWD_LEVER_TAIL)
        + _FWD_CTAIL_S12_P0,
        (5, 5, 2, 2, 1): tuple(dict(k, w_tail=True) for k in _FWD_LEVER_TAIL),
    },
    DIRECT_NCHW_DGRAD: {
        (3, 3, 1, 1, 1): (
            dict(lds_pad=8, stage_group=4),
            dict(lds_pad=8, stage_group=8),
        ),
    },
    DIRECT_NCHW_WGRAD: {
        (3, 3, 1, 1, 1): (
            _WG_TAPS3,
            dict(lds_pad=8, stage_group=4),
            dict(prefetch=False),
        ),
        (3, 3, 1, 1, 2): (_WG_TAPS3, _WG_2ROW, dict(_WG_TAPS3, w_tail=True)),
        (3, 3, 0, 0, 1): (dict(_WG_TAPS3, w_tail=True),),
        # K 2016 / 448 / 224 with C 896 / 224 / 32 (K or C % 64): the default
        # tiles, 32-wide channel tiles (whole C 32 / 896), and the W 14 / 56
        # maps' w_tail.
        (1, 1, 0, 0, 2): (dict(), dict(tile_c=32), dict(w_tail=True)),
    },
}


# Small channel counts of the native-NCHW families (C or K < 8: the stems and
# heads): per caps row, whole knob dicts. ``c_mask`` binaries serve C % 8 != 0
# (fwd), K % 8 != 0 (dgrad), C or K % 8 != 0 (wgrad) and only those: per
# channel masked loads with the narrow 32x32x8 MFMA (ck 8) where the small
# count is the reduction (fwd C, dgrad K), a 16-wide channel tile where it is
# an output (wgrad C / K; "direct" epilogue for an odd C * KH * KW). The dgrad
# needs nothing for a small C (its output, the C tile is masked): its 7x7
# stem row gets plain 16-channel tiles, its stride-2 3x3 stem rows (K 16 / 24)
# ``c_tail`` ones. _NCHW_SMALL_CH_CAPS rows (the 7x7 stride-2 stem) carry
# only these knobs. The forward's lds_pad 0 keeps its X reads conflict free at
# ck 8 (x_read_conflict_ways), at a smaller LDS footprint.
_FWD_CM = dict(atom="32x32x8", ck=8, stage_group=4, lds_pad=0, c_mask=True)
_FWD_CM_K32 = dict(_FWD_CM, tile_k=32, waves_m=1, waves_n=4)
_DG_CM = dict(atom="32x32x8", ck=8, lds_pad=8, c_mask=True)
_DG_C16 = dict(atom="16x16x32", tile_c=16, waves_m=1, waves_n=4, lds_pad=8)
# The stride-2 stems' tap-GEMM dgrad (C 3 baked, DirectNchwDgradSpec.tap_gemm).
_DG_TG = dict(atom="16x16x32", waves_m=1, waves_n=4, ck=32, tap_gemm=3)
_WG_CM_K = dict(tile_m=16, waves_m=1, c_mask=True)
_WG_CM_C = dict(tile_c=16, waves_c=1, epilogue="direct", c_mask=True)
_WG_CM_C3 = dict(_WG_CM_C, tile_m=32, waves_m=1, waves_t=3, tile_h=8, tile_w=16)
_NCHW_SMALL_CH_CAPS: Dict[str, Tuple["DirectCaps", ...]] = {
    v: (DirectCaps(KH=7, PAD=3, stride=2, cpg=0, kpg=0),)
    for v in (DIRECT_NCHW_FWD, DIRECT_NCHW_DGRAD, DIRECT_NCHW_WGRAD)
}
_NCHW_SMALL_KNOBS: Dict[str, Dict[Tuple[int, ...], tuple]] = {
    DIRECT_NCHW_FWD: {
        (7, 7, 3, 3, 2): (
            dict(_FWD_CM, col_split=True),
            dict(_FWD_CM_K32, col_split=True),
            _FWD_CM,
        ),
        (3, 3, 1, 1, 2): (
            dict(_FWD_CM, col_split=True),
            dict(_FWD_CM_K32, col_split=True),
            _FWD_CM,
        ),
        (3, 3, 1, 1, 1): (_FWD_CM, dict(_FWD_CM, pin_prefetch=True, waves_per_eu=2)),
        (3, 3, 0, 0, 2): (
            dict(_FWD_CM, col_split=True, w_tail=True),
            dict(_FWD_CM, w_tail=True),
        ),
    },
    DIRECT_NCHW_DGRAD: {
        # The 299-wide stride-2 "valid" stem (Wo 149): tap-GEMM w_tail.
        (3, 3, 0, 0, 2): (dict(_DG_TG, tile_i=4, tile_j=64, w_tail=True),),
        (7, 7, 3, 3, 2): (
            dict(_DG_C16, stage_group=8),
            dict(_DG_C16, waves_n=2, stage_group=8),
            dict(_DG_C16, tile_c=32, waves_m=2, waves_n=2, stage_group=8),
            # Wo % 8 != 0 (the 520-wide stem: Wo 260).
            dict(_DG_C16, stage_group=8, w_tail=True),
            dict(_DG_TG, tile_i=4, tile_j=64, tg_ng=1, tg_kchunks=2),
            dict(_DG_TG, tile_i=8, tile_j=32, tg_ng=1, tg_kchunks=2),
        ),
        (3, 3, 1, 1, 1): (
            dict(_DG_CM, stage_group=4),
            dict(_DG_CM, lds_pad=0, stage_group=8),
        ),
        (3, 3, 1, 1, 2): (
            dict(_DG_C16, stage_group=8, c_tail=True),
            dict(_DG_C16, stage_group=4, c_tail=True),
            dict(_DG_TG, tile_i=4, tile_j=64),
            dict(_DG_TG, tile_i=8, tile_j=64, waves_n=8, tg_ng=1, tg_kchunks=2),
            dict(_DG_TG, tile_i=8, tile_j=64, waves_n=8, tg_ng=1),
        ),
        (1, 7, 0, 3, 1): (
            dict(_DG_CM, tile_i=1, tile_j=128, tile_c=32, waves_m=1, waves_n=1),
            dict(_DG_CM, tile_i=2, tile_j=64, tile_c=32, waves_m=1, waves_n=2),
        ),
    },
    DIRECT_NCHW_WGRAD: {
        (7, 7, 3, 3, 2): (
            dict(_WG_CM_C, tile_m=32, waves_m=1, waves_t=7),
            dict(_WG_CM_C, waves_m=1, waves_t=7),
            dict(_WG_CM_C, y_groups=7),
            dict(_WG_CM_C, tile_m=32, waves_m=1, waves_t=7, w_tail=True),
        ),
        (3, 3, 1, 1, 1): (
            _WG_CM_K,
            dict(_WG_CM_K, tile_c=32, waves_c=1, waves_t=3, tile_h=8, tile_w=16),
            _WG_CM_C,
            _WG_CM_C3,
        ),
        (3, 3, 1, 1, 2): (_WG_CM_C, _WG_CM_C3),
        (3, 3, 0, 0, 2): (dict(_WG_CM_C3, w_tail=True),),
    },
}


# Grouped convolution (groups > 1, not depthwise) of the native-NCHW families:
# per caps row, whole knob dicts (``grouped`` binaries serve groups > 1 and
# only those; the group count and the per-group channel counts are runtime).
# The corpus' grouped layers are 3x3 "same" s1 / s2 with cpg == kpg in
# {4, 8, 16, 32, 56, 64, 128, 256, 512}: narrow channel tiles (16) with
# ``c_tail`` serve the channel counts off the chunk / tile (8, 16, 56), 32-wide
# ones the multiples of 32, ``c_mask`` the 4-channel groups (stride 1 only),
# each again with ``w_tail`` for the W / Wo tails the grouped rows have.
_FWD_GR16 = dict(
    atom="16x16x32",
    tile_i=8,
    tile_j=32,
    tile_k=16,
    ck=32,
    waves_m=1,
    waves_n=4,
    stage_group=8,
    lds_pad=16,  # conflict-free X reads (x_read_conflict_ways)
    grouped=True,
)
_FWD_GR32 = dict(_FWD_GR16, tile_k=32)
_FWD_GR16_S2 = dict(_FWD_GR16, tile_i=4, tile_j=16, col_split=True)
_FWD_GR32_S2 = dict(_FWD_GR16_S2, tile_k=32)
_DG_GR16 = dict(_DG_C16, stage_group=8, grouped=True)
_DG_GR32 = dict(_DG_GR16, tile_c=32, waves_m=2, waves_n=2)
_WG_GR16 = dict(_WG_TAPS3, tile_m=16, tile_c=16, grouped=True)
_WG_GR32 = dict(_WG_TAPS3, grouped=True)


def _with_w_tail(*knobs: dict) -> Tuple[dict, ...]:
    return tuple(k for kn in knobs for k in (kn, dict(kn, w_tail=True)))


# Small-grid grouped rows (batch 1, 4x4 .. 16x16 maps, 512 channels per group:
# 32 workgroups on 256 CUs): the channel loop split over 4 / 8 workgroups
# per output tile (fp32 slab workspace + direct_split_reduce, as the dense
# split_c; degrees 4 and 8, 16- and 32-wide k tiles). Only C % 32 == 0 forms.
_FWD_GR_SPLITC = tuple(
    dict(g, split_c=sc) for g in (_FWD_GR16, _FWD_GR32) for sc in (4, 8)
)

# Channel counts off the chunk (the 56-channel groups, c_tail): one 64-wide k
# tile per group, so every staged X window feeds 4x the
# MFMAs of the 16-wide tile and is fetched once per group instead of once per
# k tile (the 16-wide cell spends about half of a workgroup's life waiting for
# its first chunk). Stride 1, W % 8 == 0 forms only.
_FWD_GR_WIDE_CT = tuple(
    dict(_FWD_GR16, c_tail=True, **kw)
    for kw in (
        dict(tile_k=64),
        dict(tile_k=64, waves_m=2, waves_n=2),
    )
)

_NCHW_GROUPED_KNOBS: Dict[str, Dict[Tuple[int, ...], tuple]] = {
    DIRECT_NCHW_FWD: {
        (3, 3, 1, 1, 1): _with_w_tail(dict(_FWD_GR16, c_tail=True), _FWD_GR32)
        + (dict(_FWD_CM_K32, grouped=True),)
        + _with_w_tail(*_FWD_GR_SPLITC)
        + _FWD_GR_WIDE_CT,
        (3, 3, 1, 1, 2): _with_w_tail(dict(_FWD_GR16_S2, c_tail=True), _FWD_GR32_S2),
    },
    DIRECT_NCHW_DGRAD: {
        (3, 3, 1, 1, 1): _with_w_tail(dict(_DG_GR16, c_tail=True), _DG_GR32)
        + (dict(_DG_CM, tile_c=32, waves_m=1, waves_n=4, grouped=True),),
        (3, 3, 1, 1, 2): _with_w_tail(dict(_DG_GR16, c_tail=True), _DG_GR32),
    },
    DIRECT_NCHW_WGRAD: {
        (3, 3, 1, 1, 1): _with_w_tail(dict(_WG_GR16, c_tail=True), _WG_GR16, _WG_GR32)
        + (dict(_WG_GR16, c_mask=True),),
        (3, 3, 1, 1, 2): _with_w_tail(dict(_WG_GR16, c_tail=True), _WG_GR16, _WG_GR32),
    },
}


# The stride-1 native-NCHW dgrad through the forward kernel
# (DIRECT_NCHW_DGRAD_FPROP; dense and grouped, dilation 1): per dgrad caps row
# (KH, KW, PAD, PAD_W) forward knobs of the transposed row (padding KH-1-PAD,
# KW-1-PAD_W), no tuning of their own. The "same" 3x3: the forward geometries
# that win the corpus' forward rows of the same math (C <-> K swapped), or of
# the nearest forward shape with the same W / C tails
# (_DGRAD_FPROP_GEOMS, in the forward table's format), plus the forward
# row's small-channel and grouped knobs. The 1 x R / R x 1 rows: the forward
# lever grid at lds_pad 8, with its w_tail forms where the corpus' widths
# need them; the "full"-padded transposes (the "valid" 3x3 / 5x5 and the 5x5
# "same" rows, all on W % 8 != 0 maps): the w_tail forms only.
_DGRAD_FPROP_GEOMS = (
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 0, 0, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, ""),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh+ct"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+ps2"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 8, 0, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, "wt"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 0, 0, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "ps2"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 8, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 0, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+wt"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+ps2"),
    (1, 0, "16x16x32", 8, 32, 128, 32, 2, 4, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, ""),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 0, "ps2"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "ps1"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "ps1+pe"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 2, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 0, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 8, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 8, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 4, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "32x32x16", 4, 32, 32, 32, 1, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 4, 64, 32, 32, 1, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 4, 64, 32, 32, 1, 4, 8, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 8, 32, 32, 32, 1, 8, 4, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps1"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps1+pe"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps2+pe"),
)
_FWD_LEVER_8 = tuple(
    dict(lds_pad=8, waves_per_eu=wpe, pin_prefetch=pin)
    for wpe, pin in itertools.product((0, 2), (False, True))
)
_FWD_LEVER_WT = tuple(dict(k, w_tail=True) for k in _FWD_LEVER_TAIL)
_NCHW_DGRAD_FPROP_KNOBS: Dict[Tuple[int, ...], tuple] = {
    (3, 3, 1, 1): (),  # _DGRAD_FPROP_GEOMS + the forward row's own (below)
    (1, 7, 0, 3): _FWD_LEVER_8 + _FWD_LEVER_WT,
    (7, 1, 3, 0): _FWD_LEVER_8 + _FWD_LEVER_WT,
    (1, 3, 0, 1): _FWD_LEVER_8,
    (1, 11, 0, 5): _FWD_LEVER_8,
    (3, 1, 1, 0): _FWD_LEVER_8,
    (3, 3, 0, 0): _FWD_LEVER_WT,
    (5, 5, 0, 0): _FWD_LEVER_WT,
    (5, 5, 2, 2): _FWD_LEVER_WT,
}
_NCHW_DGRAD_FPROP_CAPS: Tuple["DirectCaps", ...] = tuple(
    DirectCaps(
        KH=kh,
        PAD=p,
        stride=1,
        cpg=0,
        kpg=0,
        kw=kw if kw != kh else 0,
        pad_w=pw if pw != p else -1,
    )
    for kh, kw, p, pw in _NCHW_DGRAD_FPROP_KNOBS
)


def _nchw_dgrad_fprop_knobs(caps: Optional["DirectCaps"]) -> Iterator[dict]:
    """The knobs of a DIRECT_NCHW_DGRAD_FPROP caps row (_NCHW_DGRAD_FPROP_KNOBS);
    no row: the "same" 3x3's."""
    key = (3, 3, 1, 1) if caps is None else (caps.KH, caps.KW, caps.PAD, caps.PAD_W)
    if key == (3, 3, 1, 1):
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        # The persistent-epilogue 8x64x128 chiplet-swizzled forms spill (scratch
        # 12-68 B at their waves_per_eu): no row of this grid has one.
        yield from itertools.chain(
            nchw_fwd_knobs(1, rows=_DGRAD_FPROP_GEOMS + _DGRAD_FPROP_S12_P1),
            nchw_fwd_knobs(1, rows=_DGRAD_FPROP_TAIL_PERSIST_GEOMS),
            _NCHW_SMALL_KNOBS[DIRECT_NCHW_FWD][(3, 3, 1, 1, 1)],
            _NCHW_GROUPED_KNOBS[DIRECT_NCHW_FWD][(3, 3, 1, 1, 1)],
        )
        yield from _RG_DGRAD_FPROP[key]
        return
    yield from _NCHW_DGRAD_FPROP_KNOBS.get(key, ())
    if key == (3, 3, 0, 0):
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        yield from nchw_fwd_knobs(1, rows=_DGRAD_FPROP_S12_P0)
        yield from _RG_DGRAD_FPROP[key]


# Dilated filters of the native-NCHW families (dilation as tap-offset scaling,
# stride 1): the corpus' dilated layers whose dilated halo is at most 8
# columns per side -- the DeepLab-style "same" 3x3 at dilation 2 / 4 and the
# 1-D 1 x 3 at column dilation 3 / 5 (forward and dgrad; the dense wgrad takes
# no column padding of its own). Each row carries only its own knobs
# (_NCHW_DILATED_KNOBS): a dilated filter reads the same number of taps as the
# undilated one, so the 3x3 rows take two of the 3x3 winners plus their
# ``w_tail`` forms (the 65-wide maps); the 1-D rows (H = 1) take one-row tiles
# (tile_i 1), as the 8-row default would leave 7 of 8 MFMA rows idle. The
# larger dilations have halos past 8 columns, staged as several aligned runs
# per side: the ASPP-style "same" 3x3 at dilation 12 / 24 / 36 (2048 -> 256
# channels on 65..128-wide maps; forward / dgrad stage only the 3 row bands the
# filter rows read, ``row_bands``, the wgrad takes one filter row per workgroup,
# ``y_groups`` 3) and the 1 x 7 / 1 x 11 at column dilation 3 / 5. The 1-D rows
# of the wgrad (every 1 x R here) take its column padding of their own.
_NCHW_DIL_1D = ((3, 3), (3, 5), (7, 3), (7, 5), (11, 3), (11, 5))


def _nchw_dilated_caps(variant: str) -> Tuple["DirectCaps", ...]:
    rows = tuple(
        DirectCaps(KH=3, PAD=d, stride=1, cpg=0, kpg=0, dil_h=d, dil_w=d)
        for d in (2, 4, 12, 24, 36)
    )
    return rows + tuple(
        DirectCaps(
            KH=1, PAD=0, stride=1, cpg=0, kpg=0, dil_w=d, kw=kw, pad_w=(kw - 1) * d // 2
        )
        for kw, d in _NCHW_DIL_1D
    )


# Two searched 3x3 geometries with few rows per wave (a dilated tap column
# reads up to 2 * dil more window rows per wave than the undilated one): no
# spill at dilation 4, no persist (w_tail does not take it).
_FWD_DIL3 = (
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 8, 4, 0, 0, 1, 64, 3, 4, "wh"),
)
_FWD_DIL1D = dict(atom="16x16x32", tile_i=1, ck=32, waves_n=1, stage_group=8)
_DG_DIL1D = dict(tile_i=1, tile_j=128, waves_n=1, lds_pad=8)
_FWD_DIL1D_KNOBS = (
    dict(_FWD_DIL1D, tile_j=128, tile_k=64, waves_m=4, lds_pad=16),
    dict(_FWD_DIL1D, tile_j=64, tile_k=128, waves_m=4, lds_pad=16),
    dict(_FWD_DIL1D, tile_j=128, tile_k=32, waves_m=2, lds_pad=16),
    dict(_FWD_DIL1D, atom="32x32x16", tile_j=128, tile_k=64, waves_m=2),
)
# The large dilated 3x3 (12 / 24 / 36): two row-band geometries of 128 output
# channels at ck 16 (the dilated column window is up to 72 columns wider than
# the tile), lds_pad 8 (conflict-free model), each with its w_tail form; the
# forward takes whole_halo (its halo runs past 8 columns). No spill at 36.
_DIL_RB = dict(atom="32x32x16", ck=16, stage_group=8, lds_pad=8, row_bands=True)
_DIL_RB_GEOMS = (
    dict(tile_i=2, tile_j=128, waves_m=2, waves_n=2),
    dict(tile_i=2, tile_j=64, waves_m=4, waves_n=1),
)
_WG_DIL_YG = dict(epilogue="direct", y_groups=3, tile_h=2)
_NCHW_DILATED_KNOBS: Dict[str, Dict[str, tuple]] = {
    DIRECT_NCHW_FWD: {
        "3x3": _FWD_DIL3 + tuple(g[:-1] + (g[-1] + "+wt",) for g in _FWD_DIL3),
        "big": _with_w_tail(
            *(dict(_DIL_RB, tile_k=128, whole_halo=True, **g) for g in _DIL_RB_GEOMS)
        ),
        "1d": _FWD_DIL1D_KNOBS,
        # 1 x 7 / 1 x 11 at dilation 3 / 5: the same tiles, halos past 8
        # columns as whole runs (whole_halo).
        "1dw": tuple(dict(k, whole_halo=True) for k in _FWD_DIL1D_KNOBS),
    },
    DIRECT_NCHW_DGRAD: {
        "3x3": _with_w_tail(
            dict(lds_pad=8, stage_group=4), dict(lds_pad=8, stage_group=8)
        ),
        "big": _with_w_tail(*(dict(_DIL_RB, tile_c=128, **g) for g in _DIL_RB_GEOMS)),
        "1d": (
            dict(_DG_DIL1D, tile_c=64, waves_m=2, stage_group=4),
            dict(_DG_DIL1D, atom="16x16x32", tile_c=64, waves_m=4, stage_group=8),
            dict(_DG_DIL1D, atom="16x16x32", tile_c=32, waves_m=2, stage_group=8),
            dict(
                _DG_DIL1D,
                atom="16x16x32",
                tile_j=64,
                tile_c=128,
                waves_m=4,
                stage_group=8,
            ),
        ),
    },
    DIRECT_NCHW_WGRAD: {
        "3x3": _with_w_tail(dict(prefetch=False), _WG_TAPS3),
        # One filter row per workgroup (no dilated row span), 2-row tiles.
        "big": _with_w_tail(dict(_WG_DIL_YG, tile_w=64), dict(_WG_DIL_YG, tile_w=32)),
        # 1 x R (H = 1): one-row tiles of 32 x 32 channels, 2 x 2 waves.
        "1d": tuple(
            dict(tile_m=32, tile_c=32, waves_m=2, waves_c=2, tile_h=1, tile_w=tw)
            for tw in (64, 128)
        ),
    },
}


def _nchw_dilated_knobs(variant: str, caps: "DirectCaps") -> Iterator[dict]:
    """The knobs of a dilated native-NCHW caps row (_NCHW_DILATED_KNOBS)."""
    if caps.KH == 1:
        wide = variant == DIRECT_NCHW_FWD and caps.PAD_W > 8
        kind = "1dw" if wide else "1d"
    else:
        kind = "big" if caps.PAD_W > 8 else "3x3"
    rows = _NCHW_DILATED_KNOBS[variant][kind]
    for knobs in rows:
        if isinstance(knobs, dict):
            yield knobs
            continue
        # A forward geometry row; "wt" in its flags: the w_tail form.
        flags = knobs[-1].split("+")
        row = knobs[:-1] + ("+".join(f for f in flags if f != "wt"),)
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        for kn in nchw_fwd_knobs(caps.stride, rows=(row,)):
            yield dict(kn, w_tail=True) if "wt" in flags else kn


# Depthwise forward of the native-NCHW layout (direct_nchw_dw_fwd: one
# channel per group, every (n, c) plane contiguous, VALU). Its binaries serve
# any extent, batch, channel count and alignment, so a caps row carries only a
# few workgroup geometries -- (tile_h, tile_w, rows, vec, planes) -- for the
# plane sizes of the corpus: one big tile for the 48..128-wide planes, then
# 4 / 8 / 32 planes of a 16x32 / 16x16 / 8x8 tile for the 24..32, 14..16 and
# 7..8 ones. The rarer rows ("valid" 7x7 on 7x7 planes, 11x11, the 1-D 1x31
# with its column padding) take the one or two geometries their shapes fit.
_DW_GEOMS = {
    "big": (32, 64, 2, 4, 1),
    "mid": (16, 32, 2, 4, 4),
    "small": (16, 16, 2, 4, 8),
    "tiny": (8, 8, 2, 4, 32),
    "dot": (1, 4, 1, 4, 64),
    "row256": (1, 256, 1, 4, 4),
    "row128": (1, 128, 1, 4, 8),
}
_DW_MAIN = ("big", "mid", "small", "tiny")
_NCHW_DW_CAPS: Tuple[Tuple["DirectCaps", Tuple[str, ...]], ...] = tuple(
    (DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1), _DW_MAIN)
    for k, s in ((3, 1), (3, 2), (5, 1), (5, 2), (7, 1))
) + (
    (DirectCaps(KH=7, PAD=0, stride=1, cpg=1, kpg=1), ("tiny", "dot")),
    (DirectCaps(KH=11, PAD=5, stride=1, cpg=1, kpg=1), ("big", "mid")),
    (
        DirectCaps(KH=1, PAD=0, stride=1, cpg=1, kpg=1, kw=31, pad_w=15),
        ("row256", "row128"),
    ),
)


# Its backward pair (conv_direct_nchw_dw_bwd), on the corpus' depthwise
# backward filters. The dgrad tiles dX: stride 1 takes the forward's
# geometries; stride 2 needs vec 8 (the dY window advances vec / 2 columns
# per thread, a whole 16-byte LDS read), hence its own 8-wide geometries for
# 112..160 / 48..64 / 24..32 / 14..16-wide dX planes. The wgrad tiles dY
# (planes = images of one channel) and fixes the partition target at 2048
# workgroups (about eight per CU); the 11x11 and 1x31 rows have wgrad rows
# only.
_DW_GEOMS.update(
    {
        "huge8": (32, 128, 2, 8, 1),
        "big8": (32, 64, 2, 8, 2),
        "mid8": (16, 32, 2, 8, 8),
        "small8": (16, 16, 2, 8, 16),
    }
)
_DW_WGRAD_TARGET_BLOCKS = 2048
_NCHW_DW_BWD_CAPS: Dict[str, Tuple[Tuple["DirectCaps", Tuple[str, ...]], ...]] = {
    DIRECT_NCHW_DW_DGRAD: tuple(
        (
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1),
            _DW_MAIN if s == 1 else ("huge8", "big8", "mid8", "small8"),
        )
        for k, s in ((3, 1), (3, 2), (5, 1), (5, 2), (7, 1))
    )
    + ((DirectCaps(KH=7, PAD=0, stride=1, cpg=1, kpg=1), ("tiny", "small")),),
    DIRECT_NCHW_DW_WGRAD: _NCHW_DW_CAPS,
}


# The packed (dot2) binaries, per "same"-padded row whose shapes lose to the
# reference: exact-cover tiles for the 56 / 112-wide planes (8 x 56 or
# 16 x 56, 4 x 8 outputs per thread) and the 28-wide ones (28 x 32), an
# 8-plane 8 x 8 tile for the 7 x 7 outputs, and the main geometries the
# smaller planes take.
_DW_GEOMS.update(
    {
        "h28": (28, 32, 4, 4, 8),
        "w56v8": (8, 56, 4, 8, 32),
        "w56v8h16": (16, 56, 4, 8, 16),
        "t8p8": (8, 8, 2, 4, 8),
        "w56v8r2": (8, 56, 2, 8, 16),
        "w64v8r2": (16, 64, 2, 8, 8),
    }
)
_NCHW_DW_DOT2: Dict[str, Dict[Tuple[int, int], Tuple[str, ...]]] = {
    DIRECT_NCHW_DW_FWD: {
        (3, 1): ("big", "mid", "small", "w56v8", "w56v8h16"),
        (3, 2): ("big", "w56v8r2", "w64v8r2"),
        (5, 2): ("mid", "t8p8"),
        (7, 1): ("small", "h28", "w56v8"),
    },
    DIRECT_NCHW_DW_DGRAD: {
        (3, 1): ("w56v8",),
        (7, 1): ("small", "h28", "w56v8"),
    },
}

# The Toeplitz MFMA binaries (stride 1, 7 x 7 "same"): 16 x 16 sub-tiles,
# ``rows`` waves per plane; tiles 32 / 64 rows x 64 columns for the 56 / 112-
# wide maps, 32 x 32 for the 24-wide ones; on the fwd / dgrad 3x3 and 7x7 s1
# rows they win.
_DW_GEOMS.update(
    {
        "mf32": (32, 64, 1, 4, 4),
        "mf64r2": (64, 64, 2, 4, 2),
        "mf32x32": (32, 32, 1, 4, 4),
    }
)
_NCHW_DW_MFMA: Dict[str, Dict[Tuple[int, int], Tuple[str, ...]]] = {
    DIRECT_NCHW_DW_FWD: {
        (3, 1): ("mf64r2", "mf32x32"),
        (7, 1): ("mf32", "mf64r2"),
    },
    DIRECT_NCHW_DW_DGRAD: {
        (3, 1): ("mf32", "mf64r2", "mf32x32"),
        (7, 1): ("mf32", "mf64r2"),
    },
}


def _nchw_dw_knobs(
    caps: Optional["DirectCaps"], variant: str = DIRECT_NCHW_DW_FWD
) -> Iterator[dict]:
    """The workgroup geometries of a direct_nchw_dw_{fwd,dgrad,wgrad} caps
    row."""
    table = _NCHW_DW_BWD_CAPS.get(variant, _NCHW_DW_CAPS)
    names = next((g for row, g in table if row == caps), _DW_MAIN)
    for name in names:
        th, tw, rows, vec, planes = _DW_GEOMS[name]
        knobs = dict(tile_h=th, tile_w=tw, rows=rows, vec=vec, planes=planes)
        if variant == DIRECT_NCHW_DW_WGRAD:
            knobs["target_blocks"] = _DW_WGRAD_TARGET_BLOCKS
        yield knobs
    # The packed (dot2) binaries of the row (_NCHW_DW_DOT2).
    d2 = _NCHW_DW_DOT2.get(variant, {})
    if caps is not None and (caps.KH, caps.stride) in d2:
        if caps == DirectCaps(
            KH=caps.KH, PAD=_same_pad(caps.KH), stride=caps.stride, cpg=1, kpg=1
        ):
            for name in d2[(caps.KH, caps.stride)]:
                th, tw, rows, vec, planes = _DW_GEOMS[name]
                yield dict(
                    tile_h=th, tile_w=tw, rows=rows, vec=vec, planes=planes, dot2=True
                )
    # The Toeplitz MFMA binaries of the row (_NCHW_DW_MFMA).
    mf = _NCHW_DW_MFMA.get(variant, {})
    if caps is not None and (caps.KH, caps.stride) in mf:
        if caps == DirectCaps(
            KH=caps.KH, PAD=_same_pad(caps.KH), stride=caps.stride, cpg=1, kpg=1
        ):
            for name in mf[(caps.KH, caps.stride)]:
                th, tw, rows, vec, planes = _DW_GEOMS[name]
                yield dict(
                    tile_h=th, tile_w=tw, rows=rows, vec=vec, planes=planes, mfma=True
                )


# Native-NCHW patch family (conv_direct_nchw_patch): the filters that tile the
# input in whole stride steps -- the 4x4 s4 and 16x16 s16 stems (C3) and the
# 1 x 16 stride-8 audio layers (column padding 4; the front end folds their
# (1, 8) stride into 8). Two GEMM tilings per row: 128 x 128 (2 x 2 waves of
# 2 x 2 MFMA tiles) and 64 x 64 (2 x 2 waves of one tile) for the small grids
# (the N = 1 rows). ``ku`` = reduction steps of 8 per loop iteration: the C3
# 4x4 forward reduction (48) in three iterations, 4 for the other fwd / dgrad
# rows (K is a multiple of 32 on every corpus row); the wgrad walks output
# columns: 1 step on the stems (Wo 14 .. 64), 2 on the audio rows. The wgrad
# bakes C (its fold bakes C * KH * KW).
_NCHW_PATCH_VARIANTS = (
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
)
#: The native-NCHW families an arch of NCHW_ARCH_ATOMS caches: forward, dgrad
#: and wgrad. direct_nchw_wgrad has no atom knob: on gfx942 it runs its
#: 16x16x32 steps as two 16x16x16 MFMAs and reads its X fragments without
#: the transpose read (conv_direct_nchw_wgrad.K32Mfma); the depthwise wgrad
#: is VALU and the patch wgrad's 32x32x8 atom is gfx942's too.
_NCHW_ARCH_PORTED = (
    DIRECT_NCHW_FWD,
    DIRECT_NCHW_DGRAD,
    DIRECT_NCHW_DGRAD_FPROP,
    DIRECT_NCHW_DW_FWD,
    DIRECT_NCHW_DW_DGRAD,
    DIRECT_NCHW_PATCH_FWD,
    DIRECT_NCHW_PATCH_DGRAD,
    DIRECT_NCHW_WGRAD,
    DIRECT_NCHW_DW_WGRAD,
    DIRECT_NCHW_PATCH_WGRAD,
)
_PATCH_TILES = (
    dict(tm=2, tn=2, waves_m=2, waves_n=2),
    dict(tm=1, tn=1, waves_m=2, waves_n=2),
)
# (KH, KW, stride, PAD_W, wgrad C, fwd ku, wgrad ku)
_PATCH_ROWS = (
    (4, 4, 4, 0, (3,), 2, 1),
    (16, 16, 16, 0, (3,), 4, 1),
    (1, 16, 8, 4, (128, 256), 4, 2),
)
_PATCH_WGRAD_TARGET_BLOCKS = 1024


def _nchw_patch_caps(variant: str) -> Tuple["DirectCaps", ...]:
    out = []
    for kh, kw, s, pw, cs, _fku, _wku in _PATCH_ROWS:
        for c in cs if variant == DIRECT_NCHW_PATCH_WGRAD else (0,):
            out.append(
                DirectCaps(
                    KH=kh,
                    PAD=0,
                    stride=s,
                    cpg=c,
                    kpg=0,
                    kw=0 if kw == kh else kw,
                    pad_w=pw if pw else -1,
                )
            )
    return tuple(out)


def _nchw_patch_knobs(variant: str, caps: Optional["DirectCaps"]) -> Iterator[dict]:
    """The GEMM tilings of a direct_nchw_patch_{fwd,dgrad,wgrad} caps row."""
    row = next(
        (
            r
            for r in _PATCH_ROWS
            if caps is not None and r[:3] == (caps.KH, caps.KW, caps.stride)
        ),
        _PATCH_ROWS[0],
    )
    ku = {DIRECT_NCHW_PATCH_FWD: row[5], DIRECT_NCHW_PATCH_DGRAD: 4}.get(
        variant, row[6]
    )
    for tiles in _PATCH_TILES:
        knobs = dict(tiles, ku=ku)
        if variant == DIRECT_NCHW_PATCH_WGRAD:
            knobs["target_blocks"] = _PATCH_WGRAD_TARGET_BLOCKS
        yield knobs


# Persistent forms of the "same" 3x3 W-tail geometries (w_tail + persist):
# the persistent workgroups walk (tile, channel chunk) with the tile's tail
# column mask carried per tile, so a tile's prologue overlaps the previous
# tile's last chunk. Only the forms that win the corpus' W % 8 != 0 3x3 rows
# (35 / 65 / 130 / 147 wide, large N) over the non-persistent geometries.
_FWD_TAIL_PERSIST_GEOMS = (
    (1, 0, "16x16x32", 4, 80, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 4, "wt+wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 8, 0, 0, 1, 64, 2, 8, "wt+wh+ps2+pe"),
    (1, 0, "16x16x32", 4, 48, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wt+wh+ps2"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 0, 1, 64, 3, 4, "wt+wh+ps2"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, "wt+ps2+pe"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, "wt+ps2"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 0, "wt+ps2"),
)
_DGRAD_FPROP_TAIL_PERSIST_GEOMS = (
    (1, 0, "16x16x32", 8, 160, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 4, "wt+wh+ps2"),
    (1, 0, "16x16x32", 4, 48, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wt+wh+ps2"),
    (1, 0, "16x16x32", 4, 80, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "wt+wh+ps2"),
    (1, 0, "16x16x32", 8, 48, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "wt+ps2"),
)


def _decode_geom_rows(stride: int, rows: tuple) -> tuple:
    """A forward tail table's rows as knob dicts: geometry rows (tuples in the
    _AOT_GEOMS format) are decoded, knob dicts are kept."""
    from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

    out: list = []
    for row in rows:
        out.extend(
            nchw_fwd_knobs(stride, rows=(row,)) if isinstance(row, tuple) else (row,)
        )
    return tuple(out)


# RG: aligned (W % 8 == 0) 3x3 s1 rows (small channel counts, 40-wide c512) and the 65 / 149-wide
# stragglers that the geometry tables above lack: persistent forms of the 32x32x8 narrow-chunk atom
# (C 24: ck 8, no c_tail), persist 4 on a reduced grid (num_cus 128), pinned prefetch / lds_wpad on
# the p0 rows. Whole knob dicts, per caps row.
_RG_FWD_P1 = (
    dict(
        atom="16x16x32",
        chiplet_chunk=16,
        ck=32,
        commit_skew=2,
        lds_pad=0,
        load_spread=16,
        num_cus=128,
        persist=4,
        stage_group=8,
        tile_i=3,
        tile_j=80,
        tile_k=64,
        w_tail=True,
        waves_m=4,
        waves_n=1,
        waves_per_eu=1,
        whole_halo=True,
    ),
    dict(
        atom="32x32x8",
        chiplet_chunk=32,
        chiplet_swizzle=True,
        ck=8,
        commit_skew=7,
        lds_pad=0,
        load_spread=8,
        persist=2,
        persist_ep=1,
        stage_group=4,
        tile_i=8,
        tile_j=128,
        tile_k=32,
        waves_m=1,
        waves_n=4,
        waves_per_eu=1,
        whole_halo=True,
    ),
    dict(
        atom="16x16x32",
        chiplet_swizzle=True,
        ck=64,
        commit_skew=5,
        lds_pad=16,
        load_spread=8,
        stage_group=4,
        tile_i=12,
        tile_j=16,
        tile_k=32,
        w_tail=True,
        waves_m=2,
        waves_n=2,
        waves_per_eu=0,
        whole_halo=True,
    ),
    dict(
        atom="32x32x8",
        chiplet_chunk=32,
        chiplet_swizzle=True,
        ck=8,
        commit_skew=7,
        lds_pad=8,
        load_spread=16,
        persist=1,
        stage_group=4,
        tile_i=16,
        tile_j=96,
        tile_k=32,
        waves_m=1,
        waves_n=8,
        waves_per_eu=3,
        whole_halo=True,
    ),
    dict(
        atom="16x16x32",
        chiplet_chunk=16,
        chiplet_swizzle=True,
        ck=64,
        commit_skew=3,
        lds_pad=8,
        load_spread=16,
        pin_prefetch=True,
        stage_group=4,
        swizzle_wgm=16,
        tile_i=6,
        tile_j=48,
        tile_k=32,
        waves_m=2,
        waves_n=2,
        waves_per_eu=1,
        whole_halo=True,
    ),
    dict(
        atom="16x16x32",
        chiplet_chunk=32,
        chiplet_swizzle=True,
        ck=32,
        commit_skew=2,
        lds_pad=0,
        num_cus=128,
        stage_group=8,
        tile_i=3,
        tile_j=80,
        tile_k=64,
        w_tail=True,
        waves_m=4,
        waves_n=1,
        waves_per_eu=1,
        whole_halo=True,
    ),
)
_RG_FWD_P0 = (
    dict(
        atom="32x32x16",
        chiplet_chunk=16,
        chiplet_swizzle=True,
        ck=16,
        commit_skew=7,
        lds_pad=0,
        lds_wpad=1,
        load_spread=16,
        persist=4,
        pin_prefetch=True,
        stage_group=8,
        tile_i=4,
        tile_j=160,
        tile_k=32,
        w_tail=True,
        waves_m=1,
        waves_n=4,
        waves_per_eu=3,
        whole_halo=True,
    ),
    dict(
        atom="32x32x16",
        chiplet_chunk=128,
        chiplet_swizzle=True,
        ck=16,
        commit_skew=5,
        lds_pad=0,
        load_spread=16,
        num_cus=256,
        persist=3,
        stage_group=8,
        swizzle_wgm=8,
        tile_i=4,
        tile_j=160,
        tile_k=32,
        w_tail=True,
        waves_m=1,
        waves_n=4,
        waves_per_eu=3,
        whole_halo=True,
    ),
)
_RG_DGRAD_FPROP_P1 = (
    dict(
        atom="32x32x8",
        chiplet_chunk=32,
        chiplet_swizzle=True,
        ck=8,
        commit_skew=7,
        lds_pad=0,
        load_spread=8,
        persist=2,
        persist_ep=1,
        stage_group=4,
        tile_i=12,
        tile_j=96,
        tile_k=32,
        waves_m=1,
        waves_n=4,
        waves_per_eu=1,
        whole_halo=True,
    ),
    dict(
        atom="16x16x32",
        ck=32,
        commit_skew=2,
        lds_pad=0,
        load_spread=16,
        num_cus=128,
        persist=4,
        stage_group=8,
        tile_i=3,
        tile_j=80,
        tile_k=64,
        w_tail=True,
        waves_m=4,
        waves_n=1,
        waves_per_eu=1,
        whole_halo=True,
    ),
)
_RG_DGRAD_FPROP_P0 = (
    dict(
        atom="32x32x16",
        chiplet_chunk=32,
        chiplet_swizzle=True,
        ck=16,
        commit_skew=3,
        lds_pad=8,
        lds_wpad=1,
        load_spread=4,
        persist=4,
        pin_prefetch=True,
        stage_group=8,
        tile_i=4,
        tile_j=160,
        tile_k=32,
        w_tail=True,
        waves_m=1,
        waves_n=4,
        waves_per_eu=1,
        whole_halo=True,
    ),
)
_RG_DGRAD = {
    (3, 3, 1, 1, 1): (
        dict(
            atom="32x32x8",
            c_mask=True,
            ck=8,
            lds_pad=0,
            stage_group=4,
            tile_c=64,
            tile_i=3,
            tile_j=64,
            waves_m=2,
            waves_n=1,
        ),
    ),
}
_RG_FWD = {(3, 3, 1, 1, 1): _RG_FWD_P1, (3, 3, 0, 0, 1): _RG_FWD_P0}
_RG_DGRAD_FPROP = {(3, 3, 1, 1): _RG_DGRAD_FPROP_P1, (3, 3, 0, 0): _RG_DGRAD_FPROP_P0}


def _nchw_tail_knobs(variant: str, caps: Optional["DirectCaps"]) -> Iterator[dict]:
    """The ``w_tail``, the ``c_tail``, the small-channel then the grouped
    knobs of a native-NCHW caps row (see _NCHW_TAIL_KNOBS, _NCHW_CTAIL_KNOBS,
    _NCHW_SMALL_KNOBS, _NCHW_GROUPED_KNOBS)."""
    if caps is None or caps.cpg or caps.kpg:
        return
    key = (caps.KH, caps.KW, caps.PAD, caps.PAD_W, caps.stride)
    rows = _NCHW_TAIL_KNOBS[variant].get(key, ())
    if variant == DIRECT_NCHW_DGRAD:
        rows = tuple(dict(lds_pad=lp, stage_group=sg) for lp, sg in rows)
    if variant == DIRECT_NCHW_FWD:
        rows = _decode_geom_rows(caps.stride, rows)
    if variant == DIRECT_NCHW_FWD and key == (3, 3, 1, 1, 1):
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        rows = tuple(rows) + tuple(nchw_fwd_knobs(1, rows=_FWD_TAIL_PERSIST_GEOMS))
    for knobs in rows:
        yield dict(knobs, w_tail=True)
    rows = _NCHW_CTAIL_KNOBS[variant].get(key, ())
    if variant == DIRECT_NCHW_FWD:
        rows = _decode_geom_rows(caps.stride, rows)
    for knobs in rows:
        yield dict(knobs, c_tail=True)
    yield from _NCHW_SMALL_KNOBS[variant].get(key, ())
    yield from _NCHW_GROUPED_KNOBS[variant].get(key, ())
    if variant == DIRECT_NCHW_FWD:
        yield from _RG_FWD.get(key, ())
    if variant == DIRECT_NCHW_DGRAD:
        yield from _RG_DGRAD.get(key, ())


# variant -> (direction, capability list). Forward rows only list "same"
# padding: every forward direct kernel streams input rows and flushes output
# rows by input-row index, which is only right for PAD == (KH-1)/2 (see
# kernels.common.conv_direct_grouped.forward_padding_reason). Dgrad kernels
# bound their rows by p_Ho and are padding-generic, so they get the full
# [0, KH-1] range like the reference.
DIRECT_CAPABILITIES: Dict[str, Tuple[str, Tuple[DirectCaps, ...]]] = {
    # Grouped forward, 3x3. The reference also serves stride 2; rocke's
    # grouped forward kernels are stride-1 only, so that row is absent.
    "direct_grouped": (
        "fwd",
        tuple(
            DirectCaps(KH=3, PAD=1, stride=1, cpg=c, kpg=c) for c in _grouped_channels()
        ),
    ),
    # Non-grouped forward (groups == 1), C and K runtime. The kernel bounds
    # rows and columns against the runtime output extents, so it is not tied
    # to "same" padding the way the row-streaming kernels are; the cache bakes
    # the "same" padding the forward rows here share.
    "direct_nongrouped": (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=0, kpg=0)
            for k, s in itertools.product(_NONGROUPED_FILTERS, _STRIDES)
        )
        + tuple(
            DirectCaps(KH=3, PAD=pad, stride=s, cpg=0, kpg=0, dil_h=dh, dil_w=dw)
            for pad, s, dh, dw in _NONGROUPED_DILATED
        ),
    ),
    # Grouped forward through the non-grouped kernel's LDS-halo pipeline:
    # groups and per-group channels runtime, small cpg merged into one MFMA
    # problem with block-diagonal weights (knob group_merge).
    _GROUPED_HALO: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=0, kpg=0)
            for k, s in itertools.product(_NONGROUPED_FILTERS, _STRIDES)
        ),
    ),
    # Depthwise forward: square odd filters 3..11, stride 1 and 2, plus the
    # large stride-1 filters.
    # The weight-preloading kernel holds KH*KW taps per lane, so 31x31 does
    # not fit it; the column-streamed and spatial kernels cover that one.
    "direct_depthwise": (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_FILTERS, _STRIDES)
        )
        + _large_depthwise_fwd_caps(max_kh=13),
    ),
    # Output-stationary depthwise forward: every odd filter up to 31x31.
    "direct_depthwise_tiled": (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_TILED_FILTERS, _STRIDES)
        ),
    ),
    # Depthwise forward for groups < wave_size: lanes split over channels and
    # output columns. Same capabilities; the spec validator offers it only to
    # problems with fewer groups than a wave.
    "direct_depthwise_spatial": (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_FILTERS, _STRIDES)
        )
        + _large_depthwise_fwd_caps(),
    ),
    # Column-streamed depthwise forward: same filters and strides. It bounds
    # its output rows against p_Ho rather than streaming them by input row, so
    # unlike the other forward kernels it also serves "valid" padding.
    "direct_depthwise_col": (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_FILTERS, _STRIDES)
            for pad in _col_pads(k)
        )
        + _large_depthwise_fwd_caps(),
    ),
    # Depthwise dgrad (row-streaming kernel): same filters and strides.
    "direct_depthwise_dgrad": (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_FILTERS, _STRIDES)
            for pad in _all_pads(k)
        ),
    ),
    # Depthwise forward on the windowed dgrad kernel's MFMA form (rotated
    # filter over its stride-1 grid): stride 1 and 2, "same" padding; and its
    # grouped form with 8..64 channels per group.
    _DW_WIN_FWD: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=1, kpg=1)
            for k in DW_WIN_FWD_FILTERS
            for s in _STRIDES
        )
        + tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=c, kpg=c)
            for k in DW_WIN_FWD_G8_FILTERS
            for c in DW_WIN_FWD_GROUP_CH
            for s in _STRIDES
        )
        + tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=c, kpg=c)
            for k in DW_WIN_FWD_G8_FILTERS
            for c in DW_WIN_FWD_SUB_GROUP_CH
        ),
    ),
    # Depthwise dgrad, windowed kernel: stride 1, the same filters, every
    # padding (it bounds its rows by p_Ho and its columns by p_Wo).
    "direct_depthwise_dgrad_win": (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=1, kpg=1)
            for k in _DEPTHWISE_FILTERS
            for pad in _all_pads(k)
        )
        # WIP: the MFMA form's stride-2 grouped dgrad
        # over the zero-upsampled dY ("same" 3x3).
        + tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=c, kpg=c)
            for k in DW_WIN_FWD_G8_FILTERS
            for c in DW_WIN_FWD_GROUP_CH
            for s in (2, 1)  # WIP: stride 1 too (native filter, no transpose)
        )
        # WIP: depthwise stride-2 dgrad on the MFMA form (zero-upsampled dY).
        + tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=2, cpg=1, kpg=1)
            for k in (3, 5, 7)
        ),
    ),
    # Small-group stride-1 depthwise dgrad as a rotated-filter forward pass on
    # the spatial kernel (lanes over channels x columns, groups <= wave size):
    # the few-channel layers the one-channel-per-lane kernels leave idle.
    _DW_SPATIAL_DGRAD: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=1, kpg=1)
            for k in _DEPTHWISE_FILTERS
        ),
    ),
    # Large-filter stride-1 depthwise dgrad as a rotated-filter forward pass
    # (13x13 .. 31x31, "same" padding); the row-streaming kernel
    # (direct_depthwise_dgrad) preloads every tap and stops at 11x11.
    _DW_TILED_DGRAD: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=1, kpg=1)
            for k in _DEPTHWISE_TILED_FILTERS
            if k > max(_DEPTHWISE_FILTERS)
        )
        # SLaK-style decomposed large kernels (51x5 and 5x51, "same" padding).
        + tuple(
            DirectCaps(
                KH=kh,
                kw=kw,
                PAD=_same_pad(kh),
                pad_w=_same_pad(kw),
                stride=1,
                cpg=1,
                kpg=1,
            )
            for kh, kw in _DEPTHWISE_TILED_DGRAD_RECT
        ),
    ),
    # Grouped dgrad, scalar FMA: any stride and padding the reference covers.
    "direct_grouped_dgrad": (
        "dgrad",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=s, cpg=c, kpg=c)
            for c, s, pad in itertools.product(
                _grouped_channels(), _STRIDES, _all_pads(3)
            )
        ),
    ),
    # Grouped dgrad, MFMA pipeline (weight transpose -> reorganize -> fprop).
    # Its last pass is a forward kernel on the transposed problem, so it
    # inherits the forward limits: stride 1 and "same" padding. Besides the
    # grouped channel counts it carries the dense ones it wins on.
    "direct_grouped_dgrad_mfma": (
        "dgrad",
        tuple(
            DirectCaps(KH=3, PAD=1, stride=1, cpg=c, kpg=c) for c in _grouped_channels()
        )
        + tuple(
            DirectCaps(KH=3, PAD=1, stride=1, cpg=c, kpg=k)
            for c, k in _DENSE_MFMA_DGRAD_CHANNELS
        ),
    ),
    # 4c dgrad: one fused-weight kernel, a forward 4c kernel on the
    # transposed problem, so stride 1 and "same" padding; 1x1 and 3x3.
    "direct_grouped_dgrad_4c": (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=4, kpg=4) for k in (1, 3)
        ),
    ),
    # Generic dgrad with the weight transform fused into the kernel (one
    # forward-ABI kernel over the transposed problem, no pre-pass): stride 1,
    # "same"-padded square filters up to 7x7 and per-group channel counts in
    # 4-channel steps up to 32 on either side, including cpg != kpg.
    # (A 5x5 / 7x7 filter whose fused weights do not fit the preload register
    # budget at any knob has no row: the pre-pass pipeline serves it.)
    "direct_grouped_dgrad_fused": (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=c, kpg=kk)
            for k in DGRAD_FUSED_FILTERS
            for c in DGRAD_FUSED_CHANNELS
            for kk in DGRAD_FUSED_CHANNELS
            if _dgrad_fused_weights_fit(k, c, kk)
        ),
    ),
    # The same pipeline with runtime channels: dense (groups == 1) and any
    # cpg/kpg whose tile counts a cached binary has (knobs k_atoms/m_tiles).
    "direct_dgrad_mfma_rtc": (
        "dgrad",
        (DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0),),
    ),
    # Wave32 WMMA dgrad: stride 1, channels and groups runtime. It bounds rows
    # and columns against the runtime extents, so it serves "valid" padding as
    # well as "same".
    _DGRAD_WMMA: (
        "dgrad",
        tuple(DirectCaps(KH=3, PAD=pad, stride=1, cpg=0, kpg=0) for pad in _col_pads(3))
        # Small groups: G groups packed into one block-diagonal super-group
        # (bakes cpg = kpg).
        + tuple(
            DirectCaps(KH=3, PAD=1, stride=1, cpg=c, kpg=c)
            for c in DGRAD_WMMA_PACKED_CHANNELS
        )
        # Small groups at stride 2: packed super-group + phase decomposition.
        + tuple(
            DirectCaps(KH=3, PAD=1, stride=2, cpg=c, kpg=c)
            for c in DGRAD_WMMA_PACKED_CHANNELS
        )
        # Stride 2 by phase decomposition: 3x3 "same" and the 2x2 patch-merge.
        + (
            DirectCaps(KH=3, PAD=1, stride=2, cpg=0, kpg=0),
            DirectCaps(KH=2, PAD=0, stride=2, cpg=0, kpg=0),
        )
        # Dilated 3x3 (per-axis dilation, "same"-or-less padding).
        + tuple(
            DirectCaps(KH=3, PAD=pad, stride=1, cpg=0, kpg=0, dil_h=dh, dil_w=dw)
            for pad, dh, dw in DGRAD_WMMA_DILATIONS
        )
        # 3x1 / 1x3 "same": per-axis padding.
        + tuple(
            DirectCaps(KH=kh, kw=kw, PAD=ph, pad_w=pw, stride=1, cpg=0, kpg=0)
            for kh, kw, ph, pw in DGRAD_WMMA_RECT_LAYERS
        ),
    ),
    # LDS-DMA ping-pong dgrad on wave64 MFMA (gfx950): dense, stride 1, odd
    # square filters with "same" padding; C and K runtime. Grouped 3x3 cells
    # bake the per-group channel counts (one group per block).
    _DGRAD_PP_MFMA: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=1, cpg=0, kpg=0)
            for k in DGRAD_PP_MFMA_FILTERS
        )
        + tuple(
            DirectCaps(KH=3, PAD=1, stride=1, cpg=c, kpg=c)
            for c in DGRAD_PP_MFMA_GROUPED_CHANNELS
        ),
    ),
    # Stem dgrad on wave32 WMMA: patch embeddings (stride == filter, no
    # padding) of 3-channel images, and the overlapping 3- / 4-channel stems
    # of the reference workloads. dX channels baked, dY channels runtime.
    _DGRAD_PATCH: (
        "dgrad",
        tuple(
            DirectCaps(KH=p, PAD=0, stride=p, cpg=3, kpg=0) for p in DGRAD_PATCH_SIZES
        ),
    ),
    _DGRAD_SMALLC: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=st, cpg=c, kpg=0)
            for k, pad, st, c in DGRAD_SMALLC_STEMS
        ),
    ),
    _DGRAD_SMALLC_MFMA: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=c, kpg=0)
            for k, pad, c in DGRAD_SMALLC_MFMA_CAPS
        ),
    ),
    # Tiled wgrad: dense and grouped, channel counts runtime, stride 1.
    "direct_wgrad_tiled": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=0, kpg=0)
            for k in (3, 5)  # WIP: 5x5 on the one-split grid only
            for pad in _col_pads(k)
        )
        # WIP: the 1x3 / 3x1 layers, "valid" and "same" (per-axis padding).
        + tuple(
            DirectCaps(
                KH=kh,
                kw=kw,
                PAD=ph,
                pad_w=-1 if pw == ph else pw,
                stride=1,
                cpg=0,
                kpg=0,
            )
            for kh, kw, ph, pw in (
                (1, 3, 0, 0),
                (1, 3, 0, 1),
                (3, 1, 0, 0),
                (3, 1, 1, 0),
            )
        ),
    ),
    # Depthwise wgrad through LDS rings: 3x3 (8 channels x 9 taps of fp32
    # partial sums per lane), stride 1 and 2, C runtime (a multiple of 8).
    "direct_wgrad_dw": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=1, kpg=1)
            for k in (3, 5, 7)  # WIP: 5x5 and 7x7 (lane_ch knob)
            for s in _STRIDES
            for pad in _col_pads(k)
        ),
    ),
    # Small-C depthwise wgrad (stem layers): every depthwise filter; the
    # channel count is a knob (``channels``).
    "direct_wgrad_dw_cols": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DEPTHWISE_FILTERS, _STRIDES)
            for pad in _col_pads(k)
        ),
    ),
    # Depthwise wgrad on the batched 4x4x4 MFMA: every depthwise filter,
    # stride 1, C runtime (a multiple of 8).
    "direct_wgrad_dw_mfma": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=1, kpg=1)
            for k in _DEPTHWISE_FILTERS
            for pad in _col_pads(k)
        )
        # Stride 2 (four stride-1 phase sub-problems): "same" padding.
        + tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=2, cpg=1, kpg=1)
            for k in WGRAD_DW_MFMA_S2_FILTERS
        ),
    ),
    # Grouped wgrad with 4 or 8 channels per group (cpg = kpg baked, groups
    # runtime), 3x3 stride 1, on the batched 4x4x4 MFMA.
    "direct_wgrad_grouped_mfma": (
        "wgrad",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=1, cpg=c, kpg=c)
            for c in _GROUPED_MFMA_CHANNELS
            for pad in _col_pads(3)
        ),
    ),
    # Dense direct wgrad on wave32 WMMA (gfx1250): channel counts runtime.
    "direct_wgrad_wmma": (
        "wgrad",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=1, cpg=0, kpg=0) for pad in _col_pads(3)
        ),
    ),
    # The same grouped wgrad on wave32 WMMA (gfx1250).
    "direct_wgrad_grouped_wmma": (
        "wgrad",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=1, cpg=c, kpg=c)
            for c in _GROUPED_MFMA_CHANNELS
            for pad in _col_pads(3)
        ),
    ),
    # Dense small-C wgrad, any stride: C is baked, K runtime.
    "direct_wgrad_gather": (
        "wgrad",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=s, cpg=c, kpg=0)
            for c in _GATHER_CHANNELS
            for s in _STRIDES
            for pad in _col_pads(3)
        ),
    ),
    # Wave32 WMMA forward: channels and groups runtime. It bounds rows and
    # columns against the runtime extents, so it serves "valid" padding as
    # well as "same".
    _FWD_WMMA: (
        "fwd",
        tuple(DirectCaps(KH=3, PAD=pad, stride=1, cpg=0, kpg=0) for pad in _col_pads(3))
        # Small groups: G groups packed into one block-diagonal super-group
        # (bakes cpg = kpg), stride 1 and 2.
        + tuple(
            DirectCaps(KH=3, PAD=1, stride=s, cpg=c, kpg=c)
            for c in FWD_WMMA_PACKED_CHANNELS
            for s in _STRIDES
        )
        # Stride 2: 3x3 "same", 3x3 "valid", the 2x2 patch merge and the
        # 1x1 downsample (the last two also as strided GEMMs).
        + (
            DirectCaps(KH=3, PAD=1, stride=2, cpg=0, kpg=0),
            DirectCaps(KH=3, PAD=0, stride=2, cpg=0, kpg=0),
            DirectCaps(KH=2, PAD=0, stride=2, cpg=0, kpg=0),
            DirectCaps(KH=1, PAD=0, stride=2, cpg=0, kpg=0),
        )
        # Dilated 3x3 (per-axis dilation), stride 1 and 2.
        + tuple(
            DirectCaps(KH=3, PAD=pad, stride=s, cpg=0, kpg=0, dil_h=dh, dil_w=dw)
            for pad, s, dh, dw in FWD_WMMA_DILATIONS
        )
        # 1 x R "same" filters on 1-D signals (H = 1), dilated or not.
        + tuple(
            DirectCaps(
                KH=1,
                kw=r,
                PAD=0,
                pad_w=(r - 1) * d // 2,
                stride=1,
                cpg=0,
                kpg=0,
                dil_w=d,
            )
            for r, d in FWD_WMMA_1D_FILTERS
        )
        # Rectangular filters with per-axis "same" padding, stride 1.
        + tuple(
            DirectCaps(KH=kh, kw=kw, PAD=ph, pad_w=pw, stride=1, cpg=0, kpg=0)
            for kh, kw, ph, pw in FWD_WMMA_RECT_LAYERS
            # a 1 x R "same" undilated row is already a 1-D cap above
            if not (
                kh == 1
                and ph == 0
                and (kw, 1) in FWD_WMMA_1D_FILTERS
                and pw == (kw - 1) // 2
            )
        )
        # 1-D strided filters 1 x m*S (poly_view): (R, stride, column padding).
        + tuple(
            DirectCaps(KH=1, kw=r, PAD=0, pad_w=pw, stride=st, cpg=0, kpg=0)
            for r, st, pw in FWD_WMMA_POLY_LAYERS
        ),
    ),
    # Wgrad (grouped and non-grouped), channel counts runtime. The kernel is a
    # stride-1 algorithm; it bounds its rows and columns against the runtime
    # extents, so it serves "valid" padding as well as "same".
    "direct_wgrad": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=0, kpg=0)
            for k in _WGRAD_FILTERS
            for pad in _col_pads(k)
        ),
    ),
    # Small-channel stems (groups == 1, cpg == 3 or 4), wave32 only: one row
    # per stem, channel counts baked.
    "direct_wgrad_small_c": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=3, kpg=kpg)
            for k, s, pad, kpgs in _SMALL_C_STEMS
            for kpg in kpgs
        )
        + tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=4, kpg=kpg)
            for k, s, pad, kpgs in _SMALL_C4_STEMS
            for kpg in kpgs
        )
        + _SMALL_C_NARROW_CAPS,
    ),
    # Small-K output layers (groups == 1, kpg == 3 or 4), wave32 only:
    # channel counts baked.
    "direct_wgrad_small_k": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=cpg, kpg=kpg)
            for k, pad, chans in _SMALL_K_OUTS
            for cpg, kpg in chans
        ),
    ),
    # Depthwise wgrad, VALU kernel (wave32): the channel count is runtime;
    # "valid" and "same" padding at stride 1 and 2.
    "direct_depthwise_wgrad": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=s, cpg=1, kpg=1)
            for k, s in itertools.product(_DW_WGRAD_FILTERS, _STRIDES)
            for pad in _col_pads(k)
        ),
    ),
    # Depthwise wgrad, Toeplitz WMMA kernel (wave32): stride 1, the channel
    # count runtime; 7x7 "valid" and "same", 1xK with per-axis padding.
    "direct_depthwise_wgrad_wmma": (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=1, kpg=1)
            for k in _DW_WGRAD_WMMA_FILTERS
            for pad in _col_pads(k)
        )
        + tuple(
            DirectCaps(KH=1, kw=k, PAD=0, pad_w=_same_pad(k), stride=1, cpg=1, kpg=1)
            for k in _DW_WGRAD_WMMA_1XK
        ),
    ),
    # Forward of tiny channel counts on wave32 WMMA, ungrouped: the small
    # channel count baked, the other one runtime.
    _FWD_SMALLC: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=st, cpg=c, kpg=0)
            for k, pad, st, c in FWD_SMALLC_STEMS + FWD_SMALLC_RDNA_STEMS
        ),
    ),
    # Its wave64 MFMA port (gfx950): the same stems, but only those whose
    # flattened (r, s, c) reduction fits the resident weight fragments (at most
    # 5 MFMA steps: 7x7x3); the 14x14 / 16x16 patchify stems stay on implicit
    # GEMM.
    _FWD_SMALLC_MFMA: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=st, cpg=c, kpg=0)
            for k, pad, st, c in FWD_SMALLC_STEMS
            if k * k * c <= 5 * 32
        ),
    ),
    # Its wave64 MFMA port (gfx950): the same layers, except the 3x3 K=1 head,
    # which is gfx1250 only (no gfx950 numeric case covers it).
    _FWD_SMALLK_MFMA: (
        "fwd",
        tuple(
            DirectCaps(
                KH=kh,
                kw=0 if kw == kh else kw,
                PAD=pad,
                pad_w=-1 if pw == pad else pw,
                stride=st,
                cpg=0,
                kpg=kk,
            )
            for kh, kw, pad, pw, st, kk in FWD_SMALLK_LAYERS
            if (kh, kw, kk) != (3, 3, 1)
        ),
    ),
    # LDS-DMA ping-pong forward on wave64 MFMA (gfx950): dense, stride 1, odd
    # square filters with "same" padding; C and K runtime.
    _FWD_PP_MFMA: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=0, kpg=0)
            for k in FWD_PP_MFMA_FILTERS
            for pad in (_same_pad(k), 0)  # "same" and valid padding
        ),
    ),
    # Row-streaming forward on wave64 MFMA (gfx950): dense 3x3, pad 1, stride
    # 1; C and K baked through the knobs.
    _FWD_ROWSTREAM_MFMA: (
        "fwd",
        (DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0),),
    ),
    # Flattened-pixel implicit-GEMM forward on wave64 MFMA (gfx950): C, K
    # runtime; split_c > 1 pulls in the split-C fold (_split_reduce_job).
    _FWD_FLEX_MFMA: (
        "fwd",
        tuple(
            DirectCaps(
                KH=kh,
                kw=0 if kw == kh else kw,
                PAD=pad,
                pad_w=-1 if pw == pad else pw,
                stride=st,
                cpg=0,
                kpg=0,
                dil_h=dh,
                dil_w=dw,
            )
            for kh, kw, pad, pw, st, dh, dw in FWD_FLEX_LAYERS
        ),
    ),
    _DGRAD_FLEX_MFMA: (
        "dgrad",
        tuple(
            DirectCaps(
                KH=kh,
                kw=0 if kw == kh else kw,
                PAD=pad,
                pad_w=-1 if pw == pad else pw,
                stride=st,
                cpg=0,
                kpg=0,
            )
            for kh, kw, pad, pw, st in DGRAD_FLEX_LAYERS
        ),
    ),
    # Rows-in-registers forward on wave64 MFMA (gfx950): dense 3x3 (pad 1, 0
    # and 2; pad 2 is the forward over dY of a pad-0 3x3 dgrad) and 3x1
    # (column padding 0, incl. the unfolded width-1 tiles that run folded 1x3
    # layers), stride 1; C and K runtime. Pulls in its weight-format helper
    # (_rr_wfmt_job).
    _FWD_RR_MFMA: (
        "fwd",
        tuple(DirectCaps(KH=3, PAD=pd, stride=1, cpg=0, kpg=0) for pd in (1, 0, 2))
        + tuple(
            DirectCaps(
                KH=3, kw=1, PAD=pd, pad_w=-1 if pd == 0 else 0, stride=1, cpg=0, kpg=0
            )
            for pd in (0, 1, 2)
        ),
    ),
    # 1-D tap-reuse forward on wave64 MFMA (gfx950): KH=1, stride 1, C and K
    # runtime; workspace is always 0 (no split-C helper needed).
    _FWD_TAP1D_MFMA: (
        "fwd",
        tuple(
            DirectCaps(
                KH=1,
                kw=kw,
                PAD=0,
                pad_w=pw,
                stride=1,
                cpg=0,
                kpg=0,
                dil_h=1,
                dil_w=dw,
            )
            for kw, pw, dw in FWD_TAP1D_LAYERS
        ),
    ),
    _FWD_SMALLK: (
        "fwd",
        tuple(
            DirectCaps(
                KH=kh,
                kw=0 if kw == kh else kw,
                PAD=pad,
                pad_w=-1 if pw == pad else pw,
                stride=st,
                cpg=0,
                kpg=kk,
            )
            for kh, kw, pad, pw, st, kk in FWD_SMALLK_LAYERS
        ),
    ),
    # Tap-outer WMMA forward of large dilations: channels and groups
    # runtime, the filter, padding and dilation baked.
    _FWD_TAPOUTER: (
        "fwd",
        tuple(
            DirectCaps(KH=3, PAD=pad, stride=1, cpg=0, kpg=0, dil_h=d, dil_w=d)
            for pad, d in FWD_TAPOUTER_DILATIONS
        ),
    ),
    # Small-group forward walking row bands (cpg == kpg baked), 3x3 "same".
    _FWD_GSTREAM: (
        "fwd",
        tuple(
            DirectCaps(KH=3, PAD=1, stride=s, cpg=c, kpg=c)
            for c in FWD_GSTREAM_CHANNELS + FWD_GSTREAM_PADG_CHANNELS
            for s in _STRIDES
        ),
    ),
    _DW_FWD_WMMA: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=pad, stride=1, cpg=1, kpg=1)
            for k, pad in DW_FWD_WMMA_CAPS
        ),
    ),
}

# The native-NCHW families' capability table, kept apart from
# :data:`DIRECT_CAPABILITIES`: every reader of that table (the NHWC launch
# planner, the packaged-identity checks, the hipDNN AOT config) assumes NHWC
# operands, so these rows are walked only when a caller asks for
# ``layout="NCHW"`` (:func:`direct_capabilities`). Every family takes its
# extents from kernargs (cpg == kpg == 0 unless a row bakes a channel count).
DIRECT_NCHW_CAPABILITIES: Dict[str, Tuple[str, Tuple[DirectCaps, ...]]] = {
    # Native-NCHW forward (groups == 1, C/K runtime): X NCHW straight in, Y
    # NKHW straight out, no host transpose. Dilation 1, stride 1 or 2, halo
    # of at most 8 columns (DirectNchwFwdSpec.validate); its tiles are bound
    # by the runtime output extents, so unlike the row-streaming kernels it
    # also takes the "valid" and per-axis paddings of _NCHW_EXTRA_FILTER_CAPS.
    DIRECT_NCHW_FWD: (
        "fwd",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=0, kpg=0)
            for k, s in itertools.product((3, 5), _STRIDES)
        )
        + _NCHW_EXTRA_FILTER_CAPS
        # Small-K NCHW (smallk): K baked, 3x3 stride 1.
        + tuple(DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=kk) for kk in (3, 4))
        # The 7x7 stride-2 stem: small-channel binaries only.
        + _NCHW_SMALL_CH_CAPS[DIRECT_NCHW_FWD]
        # Dilated 3x3 / 1 x 3 (halo <= 8): their own knobs only.
        + _nchw_dilated_caps(DIRECT_NCHW_FWD),
    ),
    # Native-NCHW dgrad (groups == 1, C/K runtime): dY NKHW straight in, dX
    # NCHW straight out, no host transpose. Dilation 1, stride 1 or 2
    # (DirectNchwDgradSpec.validate); like dgrad kernels in general it
    # bounds its rows by p_Ho, so it takes the same extra rows as the forward.
    DIRECT_NCHW_DGRAD: (
        "dgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=0, kpg=0)
            for k, s in itertools.product((3, 5), _STRIDES)
        )
        + _NCHW_EXTRA_FILTER_CAPS
        # The 7x7 stride-2 stem: small-channel binaries only.
        + _NCHW_SMALL_CH_CAPS[DIRECT_NCHW_DGRAD]
        # Dilated 3x3 / 1 x 3 (halo <= 8): their own knobs only.
        + _nchw_dilated_caps(DIRECT_NCHW_DGRAD),
    ),
    # The stride-1 native-NCHW dgrad through the forward kernel (dense and
    # grouped): only the rows the corpus' stride-1 dgrad layers take, each with
    # its own forward knobs (_NCHW_DGRAD_FPROP_KNOBS).
    DIRECT_NCHW_DGRAD_FPROP: ("dgrad", _NCHW_DGRAD_FPROP_CAPS),
    # Native-NCHW wgrad (groups == 1, C/K runtime): X NCHW + dY NKHW straight
    # in, dW KCYX straight out, no host transpose. Dilation 1, stride 1 or 2
    # (DirectNchwWgradSpec.validate); "same" 3x3 / 5x5 plus the strided
    # pointwise and 2x2 "valid" filters, the dilated rows and the 1 x R /
    # R x 1 rows with a padding per axis.
    DIRECT_NCHW_WGRAD: (
        "wgrad",
        tuple(
            DirectCaps(KH=k, PAD=_same_pad(k), stride=s, cpg=0, kpg=0)
            for k, s in itertools.product((3, 5), _STRIDES)
            # No knob of the grid fits the 5x5 stride-2 tile (its 25 taps'
            # accumulators), so that row would build nothing.
            if (k, s) != (5, 2)
        )
        # Strided pointwise and 2x2 "valid" filters; no per-axis padding here.
        + tuple(DirectCaps(KH=k, PAD=0, stride=2, cpg=0, kpg=0) for k in (1, 2))
        # The "valid" 3x3: W / Wo tail binaries only.
        + _NCHW_WGRAD_TAIL_ONLY_CAPS
        # The 7x7 stride-2 stem: small-channel binaries only.
        + _NCHW_SMALL_CH_CAPS[DIRECT_NCHW_WGRAD]
        # Dilated "same" 3x3 (halo <= 8): their own knobs only.
        + _nchw_dilated_caps(DIRECT_NCHW_WGRAD)
        # 1 x R / R x 1 with a padding per axis: their own knobs only.
        + _NCHW_WGRAD_PER_AXIS_CAPS,
    ),
    # Native-NCHW depthwise forward (groups == C, one channel per group,
    # C/N/extents runtime): a VALU stencil per (n, c) plane, any padding
    # (per-axis too), stride 1 or 2 (DirectNchwDwFwdSpec.validate).
    DIRECT_NCHW_DW_FWD: ("fwd", tuple(row for row, _ in _NCHW_DW_CAPS)),
    # Its backward pair (DirectNchwDwDgradSpec / DirectNchwDwWgradSpec): the
    # same runtime shapes; the wgrad pass is folded by direct_wgrad_fold.
    DIRECT_NCHW_DW_DGRAD: (
        "dgrad",
        tuple(row for row, _ in _NCHW_DW_BWD_CAPS[DIRECT_NCHW_DW_DGRAD]),
    ),
    DIRECT_NCHW_DW_WGRAD: (
        "wgrad",
        tuple(row for row, _ in _NCHW_DW_BWD_CAPS[DIRECT_NCHW_DW_WGRAD]),
    ),
    # Native-NCHW patch family (DirectNchwPatch{Fwd,Dgrad,Wgrad}Spec): the
    # 4x4 s4 / 16x16 s16 stems and the 1 x 16 s8 p(0, 4) audio rows; N, K,
    # the extents (and C, but in the wgrad) runtime.
    DIRECT_NCHW_PATCH_FWD: ("fwd", _nchw_patch_caps(DIRECT_NCHW_PATCH_FWD)),
    DIRECT_NCHW_PATCH_DGRAD: ("dgrad", _nchw_patch_caps(DIRECT_NCHW_PATCH_DGRAD)),
    DIRECT_NCHW_PATCH_WGRAD: ("wgrad", _nchw_patch_caps(DIRECT_NCHW_PATCH_WGRAD)),
}


def direct_capabilities(
    layout: str = "NHWC",
) -> Dict[str, Tuple[str, Tuple[DirectCaps, ...]]]:
    """The capability table of activation layout ``layout``:
    :data:`DIRECT_CAPABILITIES` for ``"NHWC"`` (the default -- every existing
    caller's table), :data:`DIRECT_NCHW_CAPABILITIES` for ``"NCHW"``. Any other
    value raises ``ValueError`` (:func:`check_direct_layout`)."""
    check_direct_layout(layout)
    return DIRECT_NCHW_CAPABILITIES if layout == "NCHW" else DIRECT_CAPABILITIES


def _capability_row(variant: str) -> Tuple[str, Tuple[DirectCaps, ...]]:
    """``variant``'s ``(direction, caps)`` row, from the table of its layout."""
    return direct_capabilities(variant_layout(variant))[variant]


#: Families kept out of the shipped grid: the forward one with no C++ mirror
#: (row-streaming; no parity pair, golden or engine-agreement test), and the
#: WIP strided dgrad pass of the flex-MFMA kernel, whose kernel does have a C++
#: mirror and parity configs (29-31 of conv_direct_fwd_flex_mfma) but no
#: provider-pack mirror yet: the benchmark sweep builds them
#: (``python_only=True``, as ``compile_all_direct`` asks), the shipped grid
#: that :func:`count_direct_jobs` and
#: ``direct_kernel_sweep.enumerate_direct_jobs`` walk by default does not.
PYTHON_ONLY_DIRECT_VARIANTS: frozenset = frozenset(
    {_FWD_ROWSTREAM_MFMA, _DGRAD_FLEX_MFMA}
)


def direct_grid_variants(
    python_only: bool = False, layout: str = "NHWC"
) -> Tuple[str, ...]:
    """The variants of ``layout``'s capability table
    (:func:`direct_capabilities`) a grid walk builds: every one with
    ``python_only``, else all but :data:`PYTHON_ONLY_DIRECT_VARIANTS`."""
    return tuple(
        v
        for v in direct_capabilities(layout)
        if python_only or v not in PYTHON_ONLY_DIRECT_VARIANTS
    )


# The Stage 2 fold of the two-stage wgrad kernels reads every extent from its
# kernargs: one binary per replica count, keyed by these placeholder caps.
_WGRAD_REDUCE_CAPS = DirectCaps(KH=1, PAD=0, stride=1, cpg=0, kpg=0)


def dgrad_rtc_k_atoms(waves_k: int, fold_k32: bool) -> Tuple[int, ...]:
    """The K-atom counts the runtime-channel dgrad cache builds for a split.

    Preloading splits (``waves_k > 1``) take every multiple of ``waves_k`` up
    to :data:`DGRAD_RTC_MAX_KPG` channels; the plain-weight loop only the
    first :data:`DGRAD_RTC_LOOP_MAX_ATOMS`.
    """
    atom = 32 if fold_k32 else 16
    if waves_k == 1:
        return tuple(range(1, DGRAD_RTC_LOOP_MAX_ATOMS + 1))
    return tuple(range(waves_k, DGRAD_RTC_MAX_KPG // atom + 1, waves_k))


def dgrad_rtc_spills(
    knobs: dict, KH: int, KW: int, arch: str, dtype: str = DIRECT_DTYPE
) -> bool:
    """Would this runtime-channel dgrad binary for problem dtype ``dtype``
    spill on ``arch`` (see :data:`DGRAD_RTC_VGPR_FILL`)?"""
    from rocke.core.arch import ArchTarget

    limits = ArchTarget.from_gfx(arch).limits
    waves = knobs["block_groups"] * knobs["waves_q"] * knobs["waves_k"]
    budget = limits.vgprs // -(-waves // 4)  # waves of a block share 4 SIMDs
    vgprs = dgrad_rtc_vgprs(knobs, KH, KW, dtype, arch)
    return vgprs > DGRAD_RTC_VGPR_FILL * budget


def _fwd_wmma_1d_knobs(kw: int = 3) -> Iterator[dict]:
    """1 x R rows: one output row per block, the tile as wide as the block.
    The weight slot grows with the filter width: the 64-channel chunk rows
    only fit LDS (and only win) for 1x3 filters, the three-stage and the
    widest pingpong rows not for 1x11."""
    for wk, wp, tk, tp, ck, st, mode in FWD_WMMA_1D_KNOBS:
        if (ck > 32 and kw > 3) or (kw > 7 and (st > 2 or tp >= 10)):
            continue
        knobs = dict(
            waves_k=wk,
            waves_p=wp,
            tiles_k=tk,
            tiles_p=tp,
            tile_w=wp * tp * 16,
            ck=ck,
            stages=st,
        )
        if mode == "pp":
            knobs["pingpong"] = True
        elif mode == "pfsb":
            knobs.update(prefetch=True, split_barrier=True)
        yield knobs


def _fwd_register_staged(arch: str) -> bool:
    """Whether ``arch`` takes the register-staged (no TDM) grid rows of the
    WMMA forward families: a target without TDM whose family has a
    register-staged layout (gfx12 RDNA, ``kernels.common.conv_wmma_rdna``)."""
    from rocke.core.arch import ArchTarget

    from kernels.common.conv_wmma_rdna import RDNA_STAGED_FAMILIES

    target = ArchTarget.from_gfx(arch)
    return not target.memory.has_tdm and target.target_family in RDNA_STAGED_FAMILIES


def _fwd_wmma_rdna_1d_knobs(kw: int = 3) -> Iterator[dict]:
    """RDNA 1 x R rows (FWD_WMMA_RDNA_1D_KNOBS): one output row per block."""
    for wk, wp, tk, tp, st in FWD_WMMA_RDNA_1D_KNOBS:
        yield dict(
            waves_k=wk,
            waves_p=wp,
            tiles_k=tk,
            tiles_p=tp,
            tile_w=wp * tp * 16,
            ck=16,
            stages=st,
        )


def _dgrad_wmma_knobs(rows, pack_groups: int = 1) -> Iterator[dict]:
    for wc, wp, tc, tp, tw, tn, ck, st, pf in rows:
        knobs = dict(
            waves_c=wc,
            waves_p=wp,
            tiles_c=tc,
            tiles_p=tp,
            tile_w=tw,
            tile_n=tn,
            ck=ck,
            stages=st,
        )
        if pf:
            knobs.update(prefetch=True, sched="iterative-ilp")
        if pack_groups > 1:
            knobs.update(pack_groups=pack_groups)
        yield knobs


def _wmma_fwd_knob_row(
    wk: int, wp: int, tk: int, tp: int, tw: int, *, prefetch: bool = False, **rest
) -> dict:
    """One WMMA forward tuning row as knobs: the wave / tile shape, ``rest``
    without the switches that are off (False or None), and ``prefetch`` with
    the iterative-ilp scheduler it is tuned with."""
    knobs = dict(waves_k=wk, waves_p=wp, tiles_k=tk, tiles_p=tp, tile_w=tw)
    knobs.update((k, v) for k, v in rest.items() if v is not False and v is not None)
    if prefetch:
        knobs.update(prefetch=True, sched="iterative-ilp")
    return knobs


def _fwd_wmma_poly_knobs() -> Iterator[dict]:
    for *shape, ck, st, pf in FWD_WMMA_POLY_KNOBS:
        yield _wmma_fwd_knob_row(
            *shape, ck=ck, stages=st, poly_view=True, prefetch=bool(pf)
        )


def _fwd_wmma_sv_knobs() -> Iterator[dict]:
    for *shape, ck, st, pf, fn in FWD_WMMA_SV_KNOBS:
        yield _wmma_fwd_knob_row(
            *shape,
            ck=ck,
            stages=st,
            strided_view=True,
            fold_n=bool(fn),
            prefetch=bool(pf),
        )


def _fwd_wmma_knobs(rows, pack_groups: int = 1) -> Iterator[dict]:
    for wk, wp, tk, tp, tw, tn, ck, st, pf, sb, we, ps, rr in rows:
        yield _wmma_fwd_knob_row(
            wk,
            wp,
            tk,
            tp,
            tw,
            tile_n=tn,
            ck=ck,
            stages=st,
            split_barrier=bool(sb),
            wave_epilogue=bool(we),
            phase_split=bool(ps),
            row_ring=bool(rr),
            pack_groups=pack_groups if pack_groups > 1 else None,
            prefetch=bool(pf),
        )


def _dw_fwd_cpl_arch(arch: str) -> bool:
    """Channel-packed depthwise forward is tuned and register-budgeted for the
    wave32 (gfx1250-class) register file only."""
    from rocke.core.arch import ArchTarget

    return ArchTarget.from_gfx(arch).wave_size == 32


# WIP (gfx950): single cells of existing families that the corpus picks (dw_win
# xcd_tiles / lds_swz, block_h cells, dw_mfma wgrad row chunks, narrow-filter slab
# wgrad), each added only for its own dtype and caps: (variant, dtype, KH, KW, PAD,
# PAD_W, stride, cpg, kpg, knobs[, (dil_h, dil_w)]); a cell with a dilation tuple serves only that dilation.
GFX950_EXTRA_CELLS = (
    (
        "direct_depthwise_dgrad_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        8,
        8,
        dict(block_h=10, block_waves=16, mfma=True, prefetch_rows=2, w_fold=1),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=16,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=28,
            block_waves=4,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=14,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=28,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        5,
        5,
        2,
        2,
        1,
        1,
        1,
        dict(
            block_h=28,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        5,
        5,
        2,
        2,
        1,
        1,
        1,
        dict(
            block_h=28,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "bf16",
        5,
        5,
        2,
        2,
        2,
        1,
        1,
        dict(
            block_h=14,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=3,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=12,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=14,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=14,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=16,
            block_waves=4,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=16,
            block_waves=4,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=16,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=16,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=24,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            block_h=56,
            block_waves=4,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        8,
        8,
        dict(block_h=6, block_waves=16, prefetch_rows=2, w_fold=1),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        8,
        8,
        dict(block_h=8, block_waves=8, prefetch_rows=2, w_fold=1, xcd_tiles=True),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        16,
        16,
        dict(block_h=12, block_waves=8, prefetch_rows=2, w_fold=1, xcd_tiles=True),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=8,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=3,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=14,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=16,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            block_h=28,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        8,
        8,
        dict(
            block_h=8,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        16,
        16,
        dict(block_h=16, block_waves=8, prefetch_rows=2, w_fold=1, xcd_tiles=True),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        5,
        5,
        2,
        2,
        1,
        1,
        1,
        dict(
            block_h=14,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=2,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        5,
        5,
        2,
        2,
        1,
        1,
        1,
        dict(
            block_h=28,
            block_waves=8,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_depthwise_win",
        "fp16",
        5,
        5,
        2,
        2,
        1,
        1,
        1,
        dict(
            block_h=28,
            block_waves=16,
            lds_swz=True,
            prefetch_rows=2,
            w_fold=1,
            xcd_tiles=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(prefetch=2, q_tiles=4, rows_per_chunk=4, target_blocks=1024, unfold_n=1),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(prefetch=2, q_tiles=4, rows_per_chunk=4, target_blocks=2048, unfold_n=1),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(prefetch=2, q_tiles=4, rows_per_chunk=4, target_blocks=4096, unfold_n=1),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(prefetch=2, q_tiles=4, rows_per_chunk=6, target_blocks=2048, unfold_n=1),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(prefetch=2, q_tiles=4, rows_per_chunk=6, target_blocks=1024, unfold_n=1),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=192, split_c=1, sw=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=192, split_c=4, sw=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=192, split_c=1, sw=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=192, split_c=4, sw=True),
    ),
    # fwd flex kmaj, dw wgrad xcd_pair / swz cells
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        0,
        0,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=3, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, kmaj=True, split_c=6, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=256, bx=128, cs=2, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "bf16",
        3,
        3,
        1,
        1,
        2,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        1,
        1,
        0,
        0,
        2,
        0,
        0,
        dict(bk=256, c_tail=True, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        1,
        7,
        0,
        3,
        1,
        0,
        0,
        dict(bk=128, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        1,
        7,
        0,
        9,
        1,
        0,
        0,
        dict(bk=128, kmaj=True, split_c=1, wt=True, xcd=True),
        (1, 3),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        1,
        7,
        0,
        15,
        1,
        0,
        0,
        dict(bk=128, kmaj=True, split_c=1, wt=True, xcd=True),
        (1, 5),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        0,
        0,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        0,
        0,
        2,
        0,
        0,
        dict(bk=256, bx=128, cs=2, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, wt=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=3, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=256, bx=128, cs=2, kmaj=True, split_c=1, wt=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        0,
        0,
        dict(bk=128, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        0,
        0,
        dict(bk=256, bx=128, cs=2, kmaj=True, split_c=1, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        2,
        2,
        1,
        0,
        0,
        dict(bk=128, bx=128, cs=4, kmaj=True, split_c=1, xcd=True),
        (2, 2),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        2,
        2,
        1,
        0,
        0,
        dict(bk=256, bx=128, cs=2, kmaj=True, split_c=1, xcd=True),
        (2, 2),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        2,
        2,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, sw=True, xcd=True),
        (2, 2),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        4,
        4,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, wt=True, xcd=True),
        (4, 4),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        12,
        12,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, xcd=True),
        (12, 12),
    ),
    (
        "direct_fwd_flex_mfma",
        "fp16",
        3,
        3,
        24,
        24,
        1,
        0,
        0,
        dict(bk=256, kmaj=True, split_c=1, xcd=True),
        (24, 24),
    ),
    (
        "direct_wgrad_dw",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            lane_ch=4,
            lanes_c=16,
            lanes_w=8,
            prefetch=2,
            rows_per_seg=32,
            target_blocks=512,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw",
        "fp16",
        3,
        3,
        1,
        1,
        2,
        1,
        1,
        dict(
            lane_ch=4,
            lanes_c=16,
            lanes_w=16,
            prefetch=1,
            rows_per_seg=64,
            target_blocks=512,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=1,
            q_tiles=4,
            rows_per_chunk=28,
            swz=True,
            target_blocks=2048,
            unfold_n=1,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=1,
            q_tiles=8,
            rows_per_chunk=32,
            swz=True,
            target_blocks=2048,
            unfold_n=1,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=2,
            q_tiles=4,
            rows_per_chunk=7,
            swz=True,
            target_blocks=1024,
            unfold_n=1,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=2,
            q_tiles=4,
            rows_per_chunk=7,
            swz=True,
            target_blocks=4096,
            unfold_n=1,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=2,
            q_tiles=4,
            rows_per_chunk=28,
            swz=True,
            target_blocks=1024,
            unfold_n=1,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        3,
        3,
        1,
        1,
        1,
        1,
        1,
        dict(
            prefetch=2,
            q_tiles=4,
            rows_per_chunk=28,
            swz=True,
            target_blocks=2048,
            unfold_n=1,
            xcd_pair=True,
        ),
    ),
    (
        "direct_wgrad_dw_mfma",
        "fp16",
        5,
        5,
        2,
        2,
        2,
        1,
        1,
        dict(
            prefetch=1,
            q_tiles=4,
            rows_per_chunk=8,
            swz=True,
            target_blocks=1024,
            unfold_n=1,
        ),
    ),
)


# The gfx950 grid of the windowed depthwise (dgrad, forward), the depthwise
# wgrad (LDS and MFMA) and the spatial depthwise forward: the knob sets measured
# to win a layer cell, not the whole knob product of _knob_grid_base. A cell
# keeps the base rows _dw_trim_base lists (the cache-scope subset the wider
# search started from) plus the per-cell winners below; cells the measured grid
# does not cover (other arches, grouped dgrad cells of other group sizes) keep
# _knob_grid_base. The winners are label knob strings (name=value-...), and
# per layer cell "<dtype>-f<KH>x<KW>-p<PAD>x<PAD_W>-s<stride>-c<cpg>" the
# indices of the ones it is offered: the Toeplitz MFMA forms (row tiles, wave
# counts, folded images, dense weights by LDS-DMA, XCD tile order, swizzled
# staging) and the wgrad lane / row-chunk tilings. Cells a family gained
# (grouped and stride-2 dgrad, 4-channel groups, stride-2 and 5x5 / 7x7
# depthwise wgrad) carry their winners only.
_DW_TRIM_ARCH = "gfx950"
# Base-row knobs of the trimmed cells where they differ from the full grid's.
_DW_TRIM_SPATIAL_BLOCK_H = (64,)
_DW_TRIM_WGRAD_DW_RPS = (16, 32, 64)
_DW_TRIM_WGRAD_DW_BLOCKS = (1024, 2048)
_DW_TRIM_WGRAD_DW_MFMA_RPC = (7, 14, 28)
_DW_TRIM_WGRAD_DW_MFMA_BLOCKS = (1024, 2048)
# The grouped windowed dgrad cells the measured grid covers.
_DW_TRIM_DGRAD_GROUP_CH = (8, 16, 32, 64)
DW_DGRAD_WIN_KEPT = (
    "block_h=10-block_waves=16-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=12-block_waves=4-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=12-block_waves=4-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=12-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=12-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=14-block_waves=4-dense=true-dma=true-lds_swz=true-mfma=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=14-block_waves=4-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=14-block_waves=4-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=14-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=14-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=14-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=16-block_waves=12-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=16-block_waves=16-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=2-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=4-dense=true-dma=true-lds_swz=true-mfma=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=16-block_waves=4-dense=true-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=4-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=4-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=16-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=16-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=25-block_waves=4-dense=true-dma=true-lds_swz=true-mfma=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=25-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=32-block_waves=4-dense=true-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=32-block_waves=8-dense=true-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=32-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=32-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=32-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=4-block_waves=4-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=4-block_waves=4-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=4-block_waves=4-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=4-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=7-block_waves=2-dense=true-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=7-block_waves=2-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=7-block_waves=4-dense=true-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=7-block_waves=4-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=7-block_waves=4-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=7-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=7-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=8-block_waves=2-dense=true-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=8-block_waves=2-dense=true-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=8-block_waves=4-dense=true-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=4-mfma=true-prefetch_rows=2-w_fold=1",
    "block_h=8-block_waves=4-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=4-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=8-block_waves=8-mfma=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=8-mfma=true-prefetch_rows=2-w_fold=4",
    "block_h=9-block_waves=8-mfma=true-prefetch_rows=2-w_fold=1",
)
DW_DGRAD_WIN_CELL_KEPT = {
    "bf16-f3x3-p1x1-s1x1-c1": (
        "1 2 3 4 6 7 8 9 10 11 12 13 16 17 18 19 20 25 26 27 28 "
        "29 30 31 33 35 36 37 38 42 43 44 45 46"
    ),
    "bf16-f3x3-p1x1-s1x1-c8": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 22 28 29 30 31 33 "
        "35 36 37 38 42 43 44 45 46 47"
    ),
    "bf16-f3x3-p1x1-s1x1-c16": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 22 28 29 30 31 33 "
        "35 36 37 38 42 43 44 45 46 47"
    ),
    "bf16-f3x3-p1x1-s1x1-c32": (
        "1 2 3 4 6 7 8 9 10 15 16 17 18 19 20 21 22 28 29 30 31 "
        "32 34 35 36 37 38 39 40 41 42 43 44 45 46 47"
    ),
    "bf16-f3x3-p1x1-s1x1-c64": "3 4 8 9 10 18 19 20 31 37 38 45 46 47",
    "bf16-f3x3-p1x1-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
    "bf16-f3x3-p1x1-s2x2-c8": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 25 26 27 28 29 30 " "31 42 43 44 45 46"
    ),
    "bf16-f3x3-p1x1-s2x2-c16": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 25 26 27 28 29 30 " "31 42 43 44 45 46"
    ),
    "bf16-f3x3-p1x1-s2x2-c32": (
        "1 2 3 4 6 7 8 9 10 15 16 17 18 19 20 23 24 25 26 27 28 "
        "29 30 31 39 40 41 42 43 44 45 46"
    ),
    "bf16-f3x3-p1x1-s2x2-c64": "3 4 8 9 10 18 19 20 31 45 46",
    "bf16-f5x5-p2x2-s1x1-c1": "11 12 13 25 26 27 33",
    "bf16-f5x5-p2x2-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
    "bf16-f7x7-p0x0-s1x1-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 35 36 37 " "38 42 43 44 45 46"
    ),
    "bf16-f7x7-p3x3-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
    "fp16-f3x3-p1x1-s1x1-c1": (
        "1 2 3 4 6 7 8 9 10 11 12 13 16 17 18 19 20 25 26 27 28 "
        "29 30 31 33 35 36 37 38 42 43 44 45 46"
    ),
    "fp16-f3x3-p1x1-s1x1-c8": (
        "0 1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 22 28 29 30 31 33 "
        "35 36 37 38 42 43 44 45 46 47"
    ),
    "fp16-f3x3-p1x1-s1x1-c16": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 22 28 29 30 31 33 "
        "35 36 37 38 42 43 44 45 46 47"
    ),
    "fp16-f3x3-p1x1-s1x1-c32": (
        "1 2 3 4 5 6 7 8 9 10 14 15 16 17 18 19 20 21 22 28 29 30 "
        "31 32 34 35 36 37 38 39 40 41 42 43 44 45 46 47"
    ),
    "fp16-f3x3-p1x1-s1x1-c64": "3 4 8 9 10 18 19 20 31 37 38 45 46 47",
    "fp16-f3x3-p1x1-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
    "fp16-f3x3-p1x1-s2x2-c8": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 25 26 27 28 29 30 " "31 42 43 44 45 46"
    ),
    "fp16-f3x3-p1x1-s2x2-c16": (
        "1 2 3 4 6 7 8 9 10 13 16 17 18 19 20 25 26 27 28 29 30 " "31 42 43 44 45 46"
    ),
    "fp16-f3x3-p1x1-s2x2-c32": (
        "1 2 3 4 6 7 8 9 10 15 16 17 18 19 20 23 24 25 26 27 28 "
        "29 30 31 39 40 41 42 43 44 45 46"
    ),
    "fp16-f3x3-p1x1-s2x2-c64": "3 4 8 9 10 18 19 20 31 45 46",
    "fp16-f5x5-p2x2-s1x1-c1": "11 12 13 25 26 27 33",
    "fp16-f5x5-p2x2-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
    "fp16-f7x7-p0x0-s1x1-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 35 36 37 " "38 42 43 44 45 46"
    ),
    "fp16-f7x7-p3x3-s2x2-c1": (
        "1 2 3 4 6 7 8 9 10 16 17 18 19 20 28 29 30 31 42 43 44 " "45 46"
    ),
}
DW_WIN_FWD_KEPT = (
    "block_h=12-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=12-block_waves=8-prefetch_rows=2-w_fold=2",
    "block_h=13-block_waves=3-prefetch_rows=2-w_fold=2",
    "block_h=13-block_waves=8-prefetch_rows=2-w_fold=1",
    "block_h=14-block_waves=12-prefetch_rows=2-w_fold=4",
    "block_h=14-block_waves=16-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=14-block_waves=4-dense=true-dma=true-lds_swz=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=14-block_waves=4-dense=true-prefetch_rows=2-w_fold=1",
    "block_h=14-block_waves=8-dense=true-prefetch_rows=2-w_fold=2",
    "block_h=14-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=14-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=2-xcd_tiles=true",
    "block_h=14-block_waves=8-lds_swz=true-prefetch_rows=3-w_fold=1-xcd_tiles=true",
    "block_h=14-block_waves=8-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=12-prefetch_rows=2-w_fold=2",
    "block_h=16-block_waves=16-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=4-dense=true-dma=true-lds_swz=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=16-block_waves=4-dense=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=4-lds_swz=true-prefetch_rows=2-w_fold=2-xcd_tiles=true",
    "block_h=16-block_waves=4-prefetch_rows=2-w_fold=4",
    "block_h=16-block_waves=8-dense=true-prefetch_rows=2-w_fold=1",
    "block_h=16-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=16-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=2-xcd_tiles=true",
    "block_h=16-block_waves=8-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=24-block_waves=16-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=24-block_waves=16-prefetch_rows=2-w_fold=1",
    "block_h=25-block_waves=4-dense=true-dma=true-lds_swz=true-prefetch_rows=2-w_fold=1-wdma=true",
    "block_h=25-block_waves=8-prefetch_rows=2-w_fold=1",
    "block_h=28-block_waves=12-prefetch_rows=2-w_fold=1",
    "block_h=28-block_waves=16-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=28-block_waves=4-lds_swz=true-prefetch_rows=2-w_fold=2-xcd_tiles=true",
    "block_h=28-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=28-block_waves=8-prefetch_rows=2-w_fold=1",
    "block_h=30-block_waves=16-prefetch_rows=2-w_fold=1",
    "block_h=30-block_waves=8-prefetch_rows=2-w_fold=1",
    "block_h=32-block_waves=16-prefetch_rows=2-w_fold=1",
    "block_h=4-block_waves=2-dense=true-prefetch_rows=2-w_fold=1",
    "block_h=4-block_waves=2-dense=true-prefetch_rows=2-w_fold=2",
    "block_h=4-block_waves=2-dense=true-prefetch_rows=2-w_fold=4",
    "block_h=4-block_waves=2-prefetch_rows=2-w_fold=1",
    "block_h=56-block_waves=4-lds_swz=true-prefetch_rows=2-w_fold=2-xcd_tiles=true",
    "block_h=7-block_waves=2-dense=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=2-dense=true-prefetch_rows=2-w_fold=1",
    "block_h=8-block_waves=2-dense=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=8-dense=true-prefetch_rows=2-w_fold=2",
    "block_h=8-block_waves=8-lds_swz=true-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=8-block_waves=8-lds_swz=true-prefetch_rows=3-w_fold=1-xcd_tiles=true",
    "block_h=8-block_waves=8-prefetch_rows=2-w_fold=1-xcd_tiles=true",
    "block_h=8-block_waves=8-prefetch_rows=3-w_fold=1",
    "block_h=9-block_waves=3-prefetch_rows=2-w_fold=4",
)
DW_WIN_FWD_CELL_KEPT = {
    "bf16-f3x3-p1x1-s1x1-c1": "4 13 14 20 24 27 29 31 32 33 34 38 47",
    "bf16-f3x3-p1x1-s1x1-c4": "1 3 12 18 26 38",
    "bf16-f3x3-p1x1-s1x1-c8": "3 26",
    "bf16-f3x3-p1x1-s1x1-c16": "3 26",
    "bf16-f3x3-p1x1-s1x1-c24": "2 48",
    "bf16-f3x3-p1x1-s1x1-c32": "3 7 8 16 19 25 26 35 36 37 40 41 42 43",
    "bf16-f3x3-p1x1-s1x1-c64": "3",
    "bf16-f3x3-p1x1-s2x2-c1": "4 5 13 14 24 27 28 31 32 33 34 38 47",
    "bf16-f3x3-p1x1-s2x2-c32": "7 8 16 19 35 36 37 41 42 43",
    "bf16-f5x5-p2x2-s1x1-c1": "4 13 14 24 27 28 30 31 32 33 34 38 47",
    "bf16-f5x5-p2x2-s2x2-c1": "4 11 13 14 24 27 31 32 33 34 38 47",
    "fp16-f3x3-p1x1-s1x1-c1": ("0 4 9 10 13 14 17 20 21 23 24 27 31 32 33 34 38 39 47"),
    "fp16-f3x3-p1x1-s1x1-c4": "1 3 12 18 26 38",
    "fp16-f3x3-p1x1-s1x1-c8": "3 26 46",
    "fp16-f3x3-p1x1-s1x1-c16": "3 26",
    "fp16-f3x3-p1x1-s1x1-c24": "2 48",
    "fp16-f3x3-p1x1-s1x1-c32": "3 6 7 8 15 16 19 25 26 35 36 37 40 41 42 43",
    "fp16-f3x3-p1x1-s1x1-c64": "3",
    "fp16-f3x3-p1x1-s2x2-c1": "4 5 13 14 20 24 27 28 31 32 33 34 38 45 47",
    "fp16-f3x3-p1x1-s2x2-c8": "44",
    "fp16-f3x3-p1x1-s2x2-c16": "22",
    "fp16-f3x3-p1x1-s2x2-c32": "7 8 16 19 35 36 37 41 42 43",
    "fp16-f5x5-p2x2-s1x1-c1": "4 10 13 14 24 27 28 30 31 32 33 34 38 47",
    "fp16-f5x5-p2x2-s2x2-c1": "4 13 14 24 27 31 32 33 34 38 47",
}
WGRAD_DW_MFMA_KEPT = (
    "adir=true-prefetch=2-q_tiles=8-rows_per_chunk=32-swz=true-target_blocks=4096-unfold_n=1-xcd_pair=true",
    "prefetch=1-q_tiles=4-rows_per_chunk=8-swz=true-target_blocks=1024-unfold_n=1",
    "prefetch=1-q_tiles=8-rows_per_chunk=32-swz=true-target_blocks=2048-unfold_n=1-xcd_pair=true",
    "prefetch=1-q_tiles=8-rows_per_chunk=32-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=16-target_blocks=4096-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=28-swz=true-target_blocks=1024-unfold_n=1-xcd_pair=true",
    "prefetch=2-q_tiles=4-rows_per_chunk=28-swz=true-target_blocks=2048-unfold_n=1-xcd_pair=true",
    "prefetch=2-q_tiles=4-rows_per_chunk=32-target_blocks=256-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=4-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=4-target_blocks=4096-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=56-target_blocks=4096-unfold_n=1-xcd_pair=true",
    "prefetch=2-q_tiles=4-rows_per_chunk=6-target_blocks=1024-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=6-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=8-target_blocks=1024-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=8-target_blocks=256-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=8-target_blocks=4096-unfold_n=1",
    "prefetch=2-q_tiles=4-rows_per_chunk=8-target_blocks=512-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=16-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=16-target_blocks=4096-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=64-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=8-target_blocks=2048-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=8-target_blocks=256-unfold_n=1",
    "prefetch=2-q_tiles=8-rows_per_chunk=8-target_blocks=512-unfold_n=1",
)
WGRAD_DW_MFMA_CELL_KEPT = {
    "bf16-f11x11-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f11x11-p5x5-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f3x3-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f3x3-p1x1-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f3x3-p1x1-s2x2-c1": "7 13 14 16 21 22",
    "bf16-f5x5-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f5x5-p2x2-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f5x5-p2x2-s2x2-c1": "7 13 14 16 21 22",
    "bf16-f7x7-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f7x7-p3x3-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f9x9-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "bf16-f9x9-p4x4-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f11x11-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f11x11-p5x5-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f3x3-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f3x3-p1x1-s1x1-c1": "0 2 3 4 5 6 8 9 11 12 13 15 16 17 18 19 20 22",
    "fp16-f3x3-p1x1-s2x2-c1": "7 13 14 16 21 22",
    "fp16-f5x5-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f5x5-p2x2-s1x1-c1": "3 4 10 13 15 16 17 18 20 22",
    "fp16-f5x5-p2x2-s2x2-c1": "1 7 13 14 16 21 22",
    "fp16-f7x7-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f7x7-p3x3-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f9x9-p0x0-s1x1-c1": "3 4 13 15 16 17 18 20 22",
    "fp16-f9x9-p4x4-s1x1-c1": "3 4 13 15 16 17 18 20 22",
}
WGRAD_DW_KEPT = (
    "lane_ch=2-lanes_c=16-lanes_w=8-prefetch=2-rows_per_seg=16-target_blocks=1024",
    "lane_ch=2-lanes_c=16-lanes_w=8-prefetch=2-rows_per_seg=32-target_blocks=1024",
    "lane_ch=2-lanes_c=8-lanes_w=32-prefetch=2-rows_per_seg=16-target_blocks=1024",
    "lane_ch=2-lanes_c=8-lanes_w=32-prefetch=2-rows_per_seg=16-target_blocks=2048",
    "lane_ch=2-lanes_c=8-lanes_w=32-prefetch=2-rows_per_seg=64-target_blocks=1024",
    "lane_ch=4-lanes_c=16-lanes_w=16-prefetch=1-rows_per_seg=64-target_blocks=512-xcd_pair=true",
    "lane_ch=4-lanes_c=16-lanes_w=16-prefetch=2-rows_per_seg=16-target_blocks=2048",
    "lane_ch=4-lanes_c=16-lanes_w=16-prefetch=2-rows_per_seg=8-target_blocks=2048",
    "lane_ch=4-lanes_c=16-lanes_w=8-prefetch=2-rows_per_seg=32-target_blocks=512-xcd_pair=true",
    "lane_ch=4-lanes_c=16-lanes_w=8-prefetch=2-rows_per_seg=64-target_blocks=1024",
)
WGRAD_DW_CELL_KEPT = {
    "bf16-f3x3-p0x0-s1x1-c1": "0 1 2 3 4 6 7 9",
    "bf16-f3x3-p0x0-s2x2-c1": "0 1 2 3 4 6 7 9",
    "bf16-f3x3-p1x1-s1x1-c1": "0 1 2 3 4 6 7 9",
    "bf16-f3x3-p1x1-s2x2-c1": "0 1 2 3 4 6 7 9",
    "bf16-f5x5-p0x0-s1x1-c1": "0 1 2 3 4 6 7 9",
    "bf16-f5x5-p0x0-s2x2-c1": "0 1 2 3 4 6 7 9",
    "bf16-f5x5-p2x2-s1x1-c1": "0 1 2 3 4 6 7 9",
    "bf16-f5x5-p2x2-s2x2-c1": "0 1 2 3 4 6 7 9",
    "bf16-f7x7-p0x0-s1x1-c1": "0 1 2 3 4",
    "bf16-f7x7-p0x0-s2x2-c1": "0 1 2 3 4",
    "bf16-f7x7-p3x3-s1x1-c1": "0 1 2 3 4",
    "bf16-f7x7-p3x3-s2x2-c1": "0 1 2 3 4",
    "fp16-f3x3-p0x0-s1x1-c1": "0 1 2 3 4 6 7 9",
    "fp16-f3x3-p0x0-s2x2-c1": "0 1 2 3 4 6 7 9",
    "fp16-f3x3-p1x1-s1x1-c1": "0 1 2 3 4 6 7 9",
    "fp16-f3x3-p1x1-s2x2-c1": "0 1 2 3 4 5 6 7 8 9",
    "fp16-f5x5-p0x0-s1x1-c1": "0 1 2 3 4 6 7 9",
    "fp16-f5x5-p0x0-s2x2-c1": "0 1 2 3 4 6 7 9",
    "fp16-f5x5-p2x2-s1x1-c1": "0 1 2 3 4 6 7 9",
    "fp16-f5x5-p2x2-s2x2-c1": "0 1 2 3 4 6 7 9",
    "fp16-f7x7-p0x0-s1x1-c1": "0 1 2 3 4",
    "fp16-f7x7-p0x0-s2x2-c1": "0 1 2 3 4",
    "fp16-f7x7-p3x3-s1x1-c1": "0 1 2 3 4",
    "fp16-f7x7-p3x3-s2x2-c1": "0 1 2 3 4",
}
_DW_KEPT = {
    "direct_depthwise_dgrad_win": (DW_DGRAD_WIN_KEPT, DW_DGRAD_WIN_CELL_KEPT),
    _DW_WIN_FWD: (DW_WIN_FWD_KEPT, DW_WIN_FWD_CELL_KEPT),
    "direct_wgrad_dw_mfma": (WGRAD_DW_MFMA_KEPT, WGRAD_DW_MFMA_CELL_KEPT),
    "direct_wgrad_dw": (WGRAD_DW_KEPT, WGRAD_DW_CELL_KEPT),
}


_DW_TRIMMED = (*_DW_KEPT, "direct_depthwise_spatial")


def _dw_trimmed(variant: str, arch: str, caps: Optional[DirectCaps]) -> bool:
    """Whether the (variant, capability) cell takes the measured gfx950 grid."""
    if arch != _DW_TRIM_ARCH or variant not in _DW_TRIMMED or caps is None:
        return False
    if variant == "direct_depthwise_dgrad_win" and caps.cpg > 1:
        return caps.cpg in _DW_TRIM_DGRAD_GROUP_CH
    return True


def _dw_cell_added(variant: str, caps: DirectCaps) -> bool:
    """Whether ``caps`` is a cell the measured grid holds winners only for."""
    if variant == "direct_depthwise_dgrad_win":
        return caps.cpg > 1 or caps.stride == 2
    if variant == _DW_WIN_FWD:
        return caps.cpg == DW_WIN_FWD_SUB_GROUP_CH[0]
    if variant == "direct_wgrad_dw_mfma":
        return caps.stride == 2
    return variant == "direct_wgrad_dw" and caps.KH != 3


def _dw_kept_knobs(
    variant: str, dtype: str, caps: Optional[DirectCaps]
) -> Iterator[dict]:
    """The winners ``_DW_KEPT`` offers this layer cell (every cell: ``None``)."""
    knob_strs, cells = _DW_KEPT[variant]
    if caps is None:
        ids = " ".join(v for k, v in cells.items() if k.startswith(dtype))
        ids = sorted(set(ids.split()), key=int)
    else:
        key = f"{dtype}-f{caps.KH}x{caps.KW}-p{caps.PAD}x{caps.PAD_W}"
        ids = cells.get(f"{key}-s{caps.stride}x{caps.stride}-c{caps.cpg}", "").split()
    for i in ids:
        yield {
            k: {"true": True, "false": False}.get(v, v) if not v.isdigit() else int(v)
            for k, v in (part.split("=") for part in knob_strs[int(i)].split("-"))
        }


def _dw_trim_policy_reason(caps: DirectCaps, knobs: dict, arch: str) -> Optional[str]:
    """_dw_win_policy_reason of a trimmed windowed dgrad cell's base rows: the
    MFMA base rows stay on the 'same'-padded 5x5..9x9 cells (the 3x3 ones
    are winners)."""
    if knobs.get("mfma"):
        if caps.KH not in DW_WIN_MFMA_FILTERS or caps.PAD != _same_pad(caps.KH):
            return "the MFMA form is cached for 'same'-padded 5x5..9x9 only"
        return None
    return _dw_win_policy_reason(caps, knobs, arch)


def _dw_trim_base(variant: str, arch: str, caps: DirectCaps) -> Iterator[dict]:
    """The base rows of a trimmed cell (see :data:`_DW_TRIM_ARCH`)."""
    if variant == "direct_depthwise_spatial":
        for waves in DW_BLOCK_WAVES:
            yield dict(block_waves=waves)
        for bh in _DW_TRIM_SPATIAL_BLOCK_H:
            yield dict(block_waves=1, block_h=bh)
    elif variant == "direct_depthwise_dgrad_win":
        rows = itertools.chain(
            (
                dict(block_w=bw, block_h=bh, block_waves=w, ch_per_lane=1, dot2=d2)
                for (bw, bh), d2, w in itertools.product(
                    DW_WIN_TILES, (False, True), DW_WIN_WAVES
                )
            ),
            (
                dict(block_w=bw, block_h=bh, block_waves=w, ch_per_lane=2, dot2=False)
                for (bw, bh), w in itertools.product(DW_WIN_TILES, DW_WIN_PAIR_WAVES)
            ),
            (
                dict(
                    mfma=True,
                    w_fold=fold,
                    block_waves=w,
                    block_h=bh,
                    prefetch_rows=DW_WIN_MFMA_PREFETCH,
                )
                for fold, w, bh in itertools.product(
                    DW_WIN_MFMA_FOLDS, DW_WIN_MFMA_WAVES, DW_WIN_MFMA_BLOCK_H
                )
            ),
        )
        for knobs in rows:
            if _dw_trim_policy_reason(caps, knobs, arch) is None:
                yield knobs
    elif variant == _DW_WIN_FWD:
        waves_grid = DW_WIN_MFMA_WAVES
        if caps.cpg > 1:
            per_group = max(1, caps.cpg // 8)
            waves_grid = tuple(
                w
                for w in sorted({per_group, 2 * per_group, *DW_WIN_MFMA_WAVES})
                if w <= 8 and w % per_group == 0
            )
        for fold, waves, bh in itertools.product(
            DW_WIN_MFMA_FOLDS, waves_grid, DW_WIN_MFMA_BLOCK_H
        ):
            yield dict(
                w_fold=fold,
                block_waves=waves,
                block_h=bh,
                prefetch_rows=DW_WIN_MFMA_PREFETCH,
            )
    elif variant == "direct_wgrad_dw":
        for lw, pf, rps, tb in itertools.product(
            WGRAD_DW_LANES_W,
            WGRAD_DW_PREFETCH,
            _DW_TRIM_WGRAD_DW_RPS,
            _DW_TRIM_WGRAD_DW_BLOCKS,
        ):
            yield dict(
                lanes_c=8, lanes_w=lw, prefetch=pf, rows_per_seg=rps, target_blocks=tb
            )
    elif variant == "direct_wgrad_dw_mfma":
        for (qt, un), rpc, pf, tb in itertools.product(
            WGRAD_DW_MFMA_TILES,
            _DW_TRIM_WGRAD_DW_MFMA_RPC,
            WGRAD_DW_MFMA_PREFETCH,
            _DW_TRIM_WGRAD_DW_MFMA_BLOCKS,
        ):
            yield dict(
                q_tiles=qt,
                rows_per_chunk=rpc,
                prefetch=pf,
                target_blocks=tb,
                unfold_n=un,
            )


def _dw_trim_grid(
    variant: str, arch: str, dtype: str, caps: DirectCaps
) -> Iterator[dict]:
    """The measured grid of a trimmed cell: its base rows (none on a cell the
    family gained) and its winners, each once."""
    seen = set()
    base = (
        ()
        if variant in _DW_KEPT and _dw_cell_added(variant, caps)
        else _dw_trim_base(variant, arch, caps)
    )
    kept = _dw_kept_knobs(variant, dtype, caps) if variant in _DW_KEPT else ()
    for knobs in itertools.chain(base, kept):
        key = frozenset(knobs.items())
        if key not in seen:
            seen.add(key)
            yield knobs


def _knob_grid(
    variant: str, arch: str, dtype: str, caps: Optional[DirectCaps] = None
) -> Iterator[dict]:
    if _dw_trimmed(variant, arch, caps):
        yield from _dw_trim_grid(variant, arch, dtype, caps)
        return
    if caps is None and arch == _DW_TRIM_ARCH and variant in _DW_TRIMMED:
        # Every cell: the full grid, then the winners it lacks.
        seen = set()
        for knobs in _knob_grid_base(variant, arch, dtype, caps):
            seen.add(frozenset(knobs.items()))
            yield knobs
        for knobs in (
            _dw_kept_knobs(variant, dtype, None) if variant in _DW_KEPT else ()
        ):
            if frozenset(knobs.items()) not in seen:
                seen.add(frozenset(knobs.items()))
                yield knobs
        return
    if variant == "direct_wgrad_tiled":
        # The 3x3 base grid, then the measured winners per layer cell
        # (WGRAD_TILED_KEPT); no other tiled rows.
        seen = set()
        if caps is None or (caps.KH, caps.KW) == (3, 3):
            for knobs in _knob_grid_base(variant, arch, dtype, caps):
                seen.add(frozenset(knobs.items()))
                yield knobs
        for knobs in _wgrad_tiled_kept(dtype, caps):
            if frozenset(knobs.items()) not in seen:
                seen.add(frozenset(knobs.items()))
                yield knobs
        return
    yield from _knob_grid_base(variant, arch, dtype, caps)
    for cell in GFX950_EXTRA_CELLS:
        v, dt, kh, kw, ph, pw, st, cpg, kpg, knobs = cell[:10]
        dil = cell[10] if len(cell) > 10 else None
        if (
            arch == "gfx950"
            and (dil is None or caps is None or (caps.dil_h, caps.dil_w) == dil)
            and v == variant
            and not _flex_trimmed(variant, dtype, caps)
            and dt == dtype
            and (
                caps is None
                or (
                    caps.KH,
                    caps.KW,
                    caps.PAD,
                    caps.PAD_W,
                    caps.stride,
                    caps.cpg,
                    caps.kpg,
                )
                == (kh, kw, ph, pw, st, cpg, kpg)
            )
        ):
            yield dict(knobs)


# WIP: bk 256 wt grid rows with the xt8 wave tile
FWD_FLEX_WT_XT8 = True


def _knob_grid_base(
    variant: str, arch: str, dtype: str, caps: Optional[DirectCaps] = None
) -> Iterator[dict]:
    if variant == "direct_nongrouped":
        from kernels.common.conv_direct_nongrouped import (
            nongrouped_knobs,
            nongrouped_split_knobs,
        )

        # Every width (no Wo to pick from): plan_for keeps those that fit.
        yield from nongrouped_knobs(arch, dtype)
        # The split-C rows serve small images with many channels; the dilated
        # rows (DeepLab-style, large maps) never need them.
        if caps is None or (caps.dil_h, caps.dil_w) == (1, 1):
            yield from nongrouped_split_knobs(arch, dtype)
    elif variant == _GROUPED_HALO:
        from kernels.common.conv_direct_nongrouped import grouped_knobs

        yield from grouped_knobs(arch, dtype)
    elif variant == "direct_grouped":
        for bq, bg, db in itertools.product(BLOCK_Q, BLOCK_GROUPS, DOUBLE_BUFFER):
            if direct_storage_dtype(dtype) != "fp32":
                # The 16-bit grid predates the fold knob: its knobs (and so
                # its identities) carry none.
                yield dict(block_q=bq, block_groups=bg, double_buffer=db)
                continue
            # fp32 storage: the K-32 fold is what feeds gfx950's emulated
            # 16x16x32 TF32 atom one-to-one (a 16-channel atom is zero-padded
            # to it); tf32_narrow_reason drops the narrow one where the fold
            # covers the shape.
            for k32 in GROUPED_FOLD_K32:
                yield dict(block_q=bq, block_groups=bg, double_buffer=db, fold_k32=k32)
    elif variant == "direct_depthwise":
        for bw, waves in itertools.product(DW_BLOCK_W_FWD, DW_BLOCK_WAVES):
            yield dict(block_w=bw, block_waves=waves)
        # Channel-packed lanes (cpl > 1); cpl == 1 keeps the knob-less identity.
        if _dw_fwd_cpl_arch(arch):
            for cpl, bws, waves_list in DW_FWD_CPL_GRID:
                for bw, waves in itertools.product(bws, waves_list):
                    yield dict(block_w=bw, block_waves=waves, cpl=cpl)
            if caps is None or caps.stride > 1:
                for cpl, bws, waves_list in DW_FWD_SS_GRID:
                    for bw, waves in itertools.product(bws, waves_list):
                        yield dict(
                            block_w=bw, block_waves=waves, cpl=cpl, stride_skip=True
                        )
            ss = {} if caps is not None and caps.stride == 1 else {"stride_skip": True}
            for bh, bw, waves in itertools.product(*DW_FWD_ROWBLOCK_GRID):
                yield dict(block_w=bw, block_waves=waves, cpl=2, block_h=bh, **ss)
    elif variant in ("direct_depthwise_spatial", _DW_SPATIAL_DGRAD):
        # The spatial dgrad and the row_tile rows are measured on the wave32
        # (gfx1250-class) targets only; the packaged forward spatial variant
        # takes no row_tile knob on the wave64 ones. The block_h rows serve
        # the forward variant on every target.
        wave32 = _dw_fwd_cpl_arch(arch)
        if variant == _DW_SPATIAL_DGRAD and not wave32:
            return
        for waves in DW_BLOCK_WAVES:
            yield dict(block_waves=waves)
        if variant == "direct_depthwise_spatial":
            for bh, waves in itertools.product(DW_SPATIAL_BLOCK_H, DW_BLOCK_WAVES[:2]):
                yield dict(block_waves=waves, block_h=bh)
        if wave32:
            for rt, waves in itertools.product(DW_SPATIAL_ROW_TILE, DW_BLOCK_WAVES):
                yield dict(block_waves=waves, row_tile=rt)
    elif variant == "direct_depthwise_tiled":
        for bw, bh, waves, unroll in itertools.product(
            DW_TILED_BLOCK_W, DW_TILED_BLOCK_H, DW_TILED_BLOCK_WAVES, DW_TILED_UNROLL
        ):
            yield dict(block_w=bw, block_h=bh, block_waves=waves, unroll_rows=unroll)
        if _dw_fwd_cpl_arch(arch):
            for bw, bh, waves in itertools.product(
                DW_TILED_BLOCK_W, DW_TILED_BLOCK_H, DW_TILED_BLOCK_WAVES
            ):
                yield dict(block_w=bw, block_h=bh, block_waves=waves, cpl=DW_TILED_CPL)
    elif variant == "direct_depthwise_dgrad":
        for bw, waves in itertools.product(DW_BLOCK_W_DGRAD, DW_BLOCK_WAVES):
            yield dict(block_w=bw, block_waves=waves)
        # Channel-packed lanes (cpl > 1); cpl == 1 keeps the knob-less identity.
        for cpl, bws, waves_list in DW_DGRAD_CPL_GRID:
            for bw, waves in itertools.product(bws, waves_list):
                yield dict(block_w=bw, block_waves=waves, cpl=cpl)
    elif variant == "direct_depthwise_dgrad_win":
        for (bw, bh), dot2, waves in itertools.product(
            DW_WIN_TILES, (False, True), DW_WIN_WAVES
        ):
            yield dict(
                block_w=bw, block_h=bh, block_waves=waves, ch_per_lane=1, dot2=dot2
            )
        for (bw, bh), waves in itertools.product(DW_WIN_TILES, DW_WIN_PAIR_WAVES):
            yield dict(
                block_w=bw, block_h=bh, block_waves=waves, ch_per_lane=2, dot2=False
            )
        from kernels.common.conv_direct_grouped import DW_DGRAD_WMMA_ARCHES

        block_hs = DW_WIN_MFMA_BLOCK_H
        if arch in DW_DGRAD_WMMA_ARCHES:
            block_hs += DW_WIN_WMMA_BLOCK_H
        waves_grid = DW_WIN_MFMA_WAVES
        if caps is not None and caps.cpg > 1:
            # The grouped stride-2 dgrad (WIP): whole groups per block, even
            # row tiles.
            per_group = caps.cpg // 8
            waves_grid = tuple(
                w
                for w in sorted({per_group, 2 * per_group, *DW_WIN_MFMA_WAVES})
                if w <= 8 and w % per_group == 0
            )
            if caps.stride == 2:
                block_hs = tuple(h for h in block_hs if h % 2 == 0) + (24, 32)
            else:
                block_hs = block_hs + DW_WIN_GRP_EXTRA_BLOCK_H
        for fold, waves, bh in itertools.product(
            DW_WIN_MFMA_FOLDS, waves_grid, block_hs
        ):
            yield dict(
                mfma=True,
                w_fold=fold,
                block_waves=waves,
                block_h=bh,
                prefetch_rows=DW_WIN_MFMA_PREFETCH,
            )
        # the WIP extra / tall tiles are the wave64 MFMA's (gfx950); the
        # wave32 WMMA grid keeps its own row tiles
        if arch not in DW_DGRAD_WMMA_ARCHES and not (
            caps is not None and caps.stride == 2
        ):
            for fold, (waves, pf), bh in itertools.product(
                DW_WIN_MFMA_FOLDS, _dw_win_mfma_extra(caps), block_hs
            ):
                yield dict(
                    mfma=True,
                    w_fold=fold,
                    block_waves=waves,
                    block_h=bh,
                    prefetch_rows=pf,
                )
            for fold, (waves, bh) in itertools.product(
                DW_WIN_MFMA_FOLDS, _dw_win_mfma_tall(caps)
            ):
                yield dict(
                    mfma=True,
                    w_fold=fold,
                    block_waves=waves,
                    block_h=bh,
                    prefetch_rows=DW_WIN_MFMA_PREFETCH,
                )
        if caps is not None and caps.cpg in DW_WIN_DENSE_CPG:
            for fold, waves, bh in itertools.product(
                DW_WIN_MFMA_FOLDS, DW_WIN_DENSE_WAVES, block_hs
            ):
                yield dict(
                    mfma=True,
                    w_fold=fold,
                    block_waves=waves,
                    block_h=bh,
                    prefetch_rows=DW_WIN_MFMA_PREFETCH,
                    dense=True,
                )
    elif variant == _DW_WIN_FWD:
        # A grouped block holds whole groups: one or two per block, plus the
        # depthwise wave counts that are whole multiples of the group.
        waves_grid = DW_WIN_MFMA_WAVES
        if caps is not None and caps.cpg > 1:
            per_group = max(1, caps.cpg // 8)
            waves_grid = tuple(
                w
                for w in sorted({per_group, 2 * per_group, *DW_WIN_MFMA_WAVES})
                if w <= 8 and w % per_group == 0
            )
        block_hs = DW_WIN_MFMA_BLOCK_H
        if caps is not None and caps.cpg > 1:
            block_hs = block_hs + DW_WIN_GRP_EXTRA_BLOCK_H
        for fold, waves, bh in itertools.product(
            DW_WIN_MFMA_FOLDS, waves_grid, block_hs
        ):
            yield dict(
                w_fold=fold,
                block_waves=waves,
                block_h=bh,
                prefetch_rows=DW_WIN_MFMA_PREFETCH,
            )
        for fold, (waves, pf), bh in itertools.product(
            DW_WIN_MFMA_FOLDS, _dw_win_mfma_extra(caps), block_hs
        ):
            yield dict(w_fold=fold, block_waves=waves, block_h=bh, prefetch_rows=pf)
        for fold, (waves, bh) in itertools.product(
            DW_WIN_MFMA_FOLDS, _dw_win_mfma_tall(caps)
        ):
            yield dict(
                w_fold=fold,
                block_waves=waves,
                block_h=bh,
                prefetch_rows=DW_WIN_MFMA_PREFETCH,
            )
        if caps is not None and caps.cpg in DW_WIN_DENSE_CPG:
            for fold, waves, bh in itertools.product(
                DW_WIN_MFMA_FOLDS, DW_WIN_DENSE_WAVES, block_hs
            ):
                yield dict(
                    w_fold=fold,
                    block_waves=waves,
                    block_h=bh,
                    prefetch_rows=DW_WIN_MFMA_PREFETCH,
                    dense=True,
                )
    elif variant == _DW_TILED_DGRAD:
        for bw, bh, waves in itertools.product(
            DW_TILED_DGRAD_BLOCK_W, DW_TILED_DGRAD_BLOCK_H, DW_TILED_DGRAD_BLOCK_WAVES
        ):
            yield dict(block_w=bw, block_h=bh, block_waves=waves)
    elif variant == "direct_depthwise_col":
        for bh, bw, waves in itertools.product(
            DW_COL_BLOCK_H, DW_COL_BLOCK_W, DW_BLOCK_WAVES
        ):
            yield dict(block_h=bh, block_w=bw, block_waves=waves)
    elif variant == "direct_grouped_dgrad":
        for bq, bg in itertools.product(DGRAD_BLOCK_Q, BLOCK_GROUPS):
            yield dict(block_q=bq, block_groups=bg)
    elif variant == "direct_grouped_dgrad_4c":
        for bq, bg, (lds, sr) in itertools.product(
            DGRAD_4C_BLOCK_Q, DGRAD_4C_BLOCK_GROUPS, DGRAD_4C_FORMS
        ):
            yield {
                "block_q": bq,
                "block_groups": bg,
                "dgrad_weights_lds": lds,
                "stage_rows": sr,
            }
    elif variant == "direct_grouped_dgrad_fused":
        # Filtered per capability by _dgrad_fused_policy_reason.
        for bq, bg, bh, k32, lds, wpe, stream in itertools.product(
            DGRAD_FUSED_BLOCK_Q,
            DGRAD_FUSED_BLOCK_GROUPS,
            DGRAD_FUSED_BLOCK_H,
            (False, True),
            (False, True),
            (0, DGRAD_FUSED_WPE),
            DGRAD_FUSED_STREAM,
        ):
            knobs = {
                "block_q": bq,
                "block_groups": bg,
                "block_h": bh,
                "fold_k32": k32,
                "dgrad_weights_lds": lds,
                "waves_per_eu": wpe,
            }
            if bh in DGRAD_FUSED_EXIT_BLOCK_H:
                knobs["row_exit"] = True
            if stream is not None:
                knobs.update(
                    prefetch_rows=DGRAD_FUSED_PREFETCH_ROWS,
                    lds_only_sync=True,
                    xcd_tiles=True,
                    lds_pad=stream[0],
                    stage_out=stream[1],
                )
            yield knobs
    elif variant == "direct_grouped_dgrad_mfma":
        for bq, bg, bh, (wq, wk, rk, pg, k32) in itertools.product(
            BLOCK_Q, BLOCK_GROUPS, DGRAD_BLOCK_H, dgrad_waves(dtype)
        ):
            yield dict(
                block_q=bq,
                block_groups=bg,
                block_h=bh,
                waves_q=wq,
                waves_k=wk,
                runtime_k_loop=rk,
                persistent_grid=pg,
                fold_k32=k32,
            )
    elif variant == "direct_dgrad_mfma_rtc":
        for bq, bg, bh, (wq, wk, rk, pg, k32) in itertools.product(
            BLOCK_Q, BLOCK_GROUPS, DGRAD_BLOCK_H, dgrad_waves(dtype)
        ):
            if wk > 1 and rk:
                # A K split preloads its weights, which takes precedence over
                # the runtime K loop: the binary would duplicate rk=False.
                continue
            if wk > 1 and bg > 1:
                # Rejected by the spec (the LDS reduction is per group).
                continue
            for ka, mt in itertools.product(
                dgrad_rtc_k_atoms(wk, k32), DGRAD_RTC_M_TILES
            ):
                yield dict(
                    block_q=bq,
                    block_groups=bg,
                    block_h=bh,
                    waves_q=wq,
                    waves_k=wk,
                    runtime_k_loop=rk,
                    persistent_grid=pg,
                    fold_k32=k32,
                    k_atoms=ka,
                    m_tiles=mt,
                )
    elif variant == _DGRAD_PP_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA and transposing LDS reads: gfx950 only
        from kernels.common.conv_direct_dgrad_pp_mfma import (
            BLOCK_K,
            GROUPED_BLOCK_K,
        )

        for bk in GROUPED_BLOCK_K if caps is not None and caps.cpg > 0 else BLOCK_K:
            yield dict(block_k=bk)
    elif variant == _DGRAD_WMMA:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return  # a wave32 kernel: no tuning for this arch at all
        if caps is not None and caps.cpg > 0:
            # Pack groups up to one 32-channel WMMA K step.
            yield from _dgrad_wmma_knobs(
                (
                    DGRAD_WMMA_PACKED_STRIDED_KNOBS
                    if caps.stride > 1
                    else DGRAD_WMMA_PACKED_KNOBS
                ),
                pack_groups=max(1, 32 // caps.cpg),
            )
        elif caps is not None and caps.stride > 1 and caps.KH == caps.stride:
            yield from _dgrad_wmma_knobs(DGRAD_WMMA_PATCH2_KNOBS)
        elif caps is not None and caps.stride > 1:
            yield from _dgrad_wmma_knobs(DGRAD_WMMA_STRIDED_KNOBS)
        elif caps is not None and (caps.dil_h, caps.dil_w) != (1, 1):
            yield from _dgrad_wmma_knobs(DGRAD_WMMA_DILATED_KNOBS)
        elif caps is not None and caps.KW != caps.KH:
            yield from _dgrad_wmma_knobs(DGRAD_WMMA_RECT_KNOBS)
        else:
            yield from _dgrad_wmma_knobs(DGRAD_WMMA_KNOBS)
            for wc, wp, tc, tp, tw, tn, ck, st, pf, we in DGRAD_WMMA_SB_KNOBS:
                knobs = dict(
                    waves_c=wc,
                    waves_p=wp,
                    tiles_c=tc,
                    tiles_p=tp,
                    tile_w=tw,
                    tile_n=tn,
                    ck=ck,
                    stages=st,
                )
                if pf:
                    knobs.update(prefetch=True, sched="iterative-ilp")
                knobs.update(split_barrier=True)
                if we:
                    knobs.update(wave_epilogue=True)
                yield knobs
            for wc, wp, tc, tp, tw, tn, ck, st, pg, sched in DGRAD_WMMA_PP_KNOBS:
                knobs = dict(
                    waves_c=wc,
                    waves_p=wp,
                    tiles_c=tc,
                    tiles_p=tp,
                    tile_w=tw,
                    tile_n=tn,
                    ck=ck,
                    stages=st,
                    pingpong=True,
                )
                if pg > 1:
                    knobs.update(pp_group=pg)
                if sched:
                    knobs.update(sched=sched)
                yield knobs
            for wc, wp, tc, tp, tw, ck, st, ring, pg in DGRAD_WMMA_PP_RING_KNOBS:
                knobs = dict(
                    waves_c=wc,
                    waves_p=wp,
                    tiles_c=tc,
                    tiles_p=tp,
                    tile_w=tw,
                    ck=ck,
                    stages=st,
                    pingpong=True,
                    sched="iterative-ilp",
                )
                knobs.update({"row_ring" if ring == 1 else "tap_ring": True})
                if pg > 1:
                    knobs.update(pp_group=pg)
                yield knobs
    elif variant == "direct_wgrad_tiled":
        for (wk16, wc16, wk, wc), (pf, ru), rps, tb, un in itertools.product(
            WGRAD_TILED_WAVES,
            WGRAD_TILED_PIPE,
            WGRAD_TILED_RPS,
            WGRAD_TILED_BLOCKS,
            WGRAD_TILED_UNFOLD,
        ):
            yield dict(
                wave_k16=wk16,
                wave_c16=wc16,
                waves_k=wk,
                waves_c=wc,
                prefetch=pf,
                row_unroll=ru,
                rows_per_seg=rps,
                target_blocks=tb,
                unfold_n=un,
            )
        (wk16, wc16, wk, wc), (pf, ru), rpss, tbs, uns = WGRAD_TILED_PINGPONG
        for rps, tb, un in itertools.product(rpss, tbs, uns):
            yield dict(
                wave_k16=wk16,
                wave_c16=wc16,
                waves_k=wk,
                waves_c=wc,
                prefetch=pf,
                row_unroll=ru,
                rows_per_seg=rps,
                target_blocks=tb,
                unfold_n=un,
                q_groups=2,
                pingpong=True,
            )
        for (wk16, wc16, wk, wc), (pf, ru), rps, un in WGRAD_TILED_PP_HALVES:
            yield dict(
                wave_k16=wk16,
                wave_c16=wc16,
                waves_k=wk,
                waves_c=wc,
                prefetch=pf,
                row_unroll=ru,
                rows_per_seg=rps,
                target_blocks=WGRAD_TILED_PP_HALVES_BLOCKS,
                unfold_n=un,
                pingpong=True,
            )
        for (wk16, wc16, wk, wc), (pf, ru), un in WGRAD_TILED_AUTO:
            yield dict(
                wave_k16=wk16,
                wave_c16=wc16,
                waves_k=wk,
                waves_c=wc,
                prefetch=pf,
                row_unroll=ru,
                rows_per_seg=0,
                target_blocks=WGRAD_TILED_AUTO_BLOCKS,
                unfold_n=un,
            )
    elif variant == "direct_wgrad_dw":
        # WIP: (channels per lane, lanes along channels): 5x5 / 7x7 hold 4 / 2
        # channels per lane; narrower channel tiles for small C
        # with no caps, every filter's lanes
        taps = caps.KH * caps.KW if caps is not None else None
        lanes = tuple(
            dict.fromkeys(
                (
                    ((8, 8), (4, 8), (4, 16), (2, 8), (2, 16))
                    if taps is None or taps <= 16
                    else ()
                )
                + (
                    ((4, 16), (4, 8), (2, 32), (2, 16), (2, 8))
                    if taps is None or 16 < taps <= 32
                    else ()
                )
                + (((2, 32), (2, 16), (2, 8)) if taps is None or taps > 32 else ())
            )
        )
        for (lch, lc), lw, pf, rps, tb in itertools.product(
            lanes, WGRAD_DW_LANES_W, WGRAD_DW_PREFETCH, WGRAD_DW_RPS, WGRAD_DW_BLOCKS
        ):
            k = dict(
                lanes_c=lc, lanes_w=lw, prefetch=pf, rows_per_seg=rps, target_blocks=tb
            )
            yield k if lch == 8 else dict(k, lane_ch=lch)
    elif variant == "direct_wgrad_dw_cols":
        for c, st, th, tb in itertools.product(
            WGRAD_DW_COLS_CHANNELS,
            WGRAD_DW_COLS_STRIP,
            WGRAD_DW_COLS_THREADS,
            WGRAD_DW_COLS_BLOCKS,
        ):
            yield dict(channels=c, strip=st, threads=th, target_blocks=tb)
    elif variant == "direct_wgrad_dw_mfma":
        # with no caps, both the stride-1 and the stride-2 grid
        s2s = (False, True) if caps is None else (caps.stride == 2,)
        for s2 in s2s:
            for (qt, un), rpc, pf, tb in itertools.product(
                WGRAD_DW_MFMA_S2_TILES if s2 else WGRAD_DW_MFMA_TILES,
                WGRAD_DW_MFMA_S2_RPC if s2 else WGRAD_DW_MFMA_RPC,
                WGRAD_DW_MFMA_PREFETCH,
                WGRAD_DW_MFMA_S2_BLOCKS if s2 else WGRAD_DW_MFMA_BLOCKS,
            ):
                yield dict(
                    q_tiles=qt,
                    rows_per_chunk=rpc,
                    prefetch=pf,
                    target_blocks=tb,
                    unfold_n=un,
                )
    elif variant == "direct_wgrad_grouped_mfma":
        for (wq, q4), rpc, pf, tb in itertools.product(
            WGRAD_GROUPED_MFMA_WAVES,
            WGRAD_GROUPED_MFMA_RPC,
            WGRAD_GROUPED_MFMA_PREFETCH,
            WGRAD_GROUPED_MFMA_BLOCKS,
        ):
            yield dict(
                waves_q=wq,
                wave_q4=q4,
                rows_per_chunk=rpc,
                prefetch=pf,
                target_blocks=tb,
            )
    elif variant == "direct_wgrad_wmma":
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return  # a wave32 kernel: no tuning for this arch at all
        for (wk, wc), tb in itertools.product(WGRAD_WMMA_WAVES, WGRAD_WMMA_BLOCKS):
            yield dict(
                waves_k=wk,
                waves_c=wc,
                tiles_k=2,
                tiles_c=2,
                stages=4,
                rows=2,
                target_blocks=tb,
                prefetch=True,
                sched=True,
                pad=16,
                xcd=8,
                tdm=True,
            )
    elif variant == "direct_wgrad_grouped_wmma":
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return  # a wave32 kernel: no tuning for this arch at all
        for wc, qs, rpc, tb, st in itertools.product(
            WGRAD_GROUPED_WMMA_WAVES_C,
            WGRAD_GROUPED_WMMA_Q_STEPS,
            WGRAD_GROUPED_WMMA_RPC,
            WGRAD_GROUPED_WMMA_BLOCKS,
            WGRAD_GROUPED_WMMA_STAGES,
        ):
            yield dict(
                waves_c=wc,
                q_steps=qs,
                rows_per_chunk=rpc,
                target_blocks=tb,
                stages=st,
            )
    elif variant == "direct_wgrad_gather":
        for (wk16, wk), pf, rps, tb in itertools.product(
            WGRAD_GATHER_WAVES,
            WGRAD_GATHER_PREFETCH,
            WGRAD_GATHER_RPS,
            WGRAD_GATHER_BLOCKS,
        ):
            yield dict(
                wave_k16=wk16,
                waves_k=wk,
                prefetch=pf,
                rows_per_seg=rps,
                target_blocks=tb,
            )
        if caps is None or caps.cpg in WGRAD_GATHER_GRP_CPG:
            for wk16, wk, pf, rps, tb in WGRAD_GATHER_GRP:
                yield dict(
                    wave_k16=wk16,
                    waves_k=wk,
                    prefetch=pf,
                    rows_per_seg=rps,
                    target_blocks=tb,
                    grouped=True,
                )
    elif variant == _DGRAD_SMALLC_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA and transposing LDS reads: gfx950 only
        for wv, oh, ow, ck in DGRAD_SMALLC_MFMA_KNOBS:
            yield dict(waves=wv, out_h=oh, out_w=ow, ck=ck)
    elif variant in (_DGRAD_PATCH, _DGRAD_SMALLC):
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        patch = variant == _DGRAD_PATCH
        for wc, wp, tc, tp, a, c, ck, pf in (
            DGRAD_PATCH_KNOBS if patch else DGRAD_SMALLC_KNOBS
        ):
            knobs = dict(
                waves_c=wc, waves_p=wp, tiles_c=tc, tiles_p=tp, ck=ck, stages=2
            )
            knobs.update(dict(tile_w=a, r_blk=c) if patch else dict(out_h=a, out_w=c))
            if pf:
                knobs.update(prefetch=True, sched="iterative-ilp")
            yield knobs
    elif variant == _FWD_WMMA:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return  # a wave32 kernel: no tuning for this arch at all
        if _fwd_register_staged(arch):
            # gfx12 RDNA: the register-staged path serves the square filters, and
            # 1 x R stride-1 filters with one output row per block (the 1-D
            # signal rows). No 2-D tiling for the other rectangular rows (7x1
            # / 1x7 / 3x1 / 1x3 on 17x17 / 8x8 maps): the implicit GEMM serves
            # those better there.
            if caps is not None and caps.KH != caps.KW:
                if caps.stride == 1 and caps.KH == 1:
                    yield from _fwd_wmma_rdna_1d_knobs(caps.KW)
                return
            if caps is not None and caps.cpg > 0:
                yield from _fwd_wmma_knobs(
                    FWD_WMMA_RDNA_PACKED_KNOBS, pack_groups=max(1, 32 // caps.cpg)
                )
            else:
                yield from _fwd_wmma_knobs(FWD_WMMA_RDNA_KNOBS)
            return
        if caps is not None and caps.KH != caps.KW:
            if caps.stride > 1:
                yield from _fwd_wmma_poly_knobs()
            else:
                # 1 x R rows on 1-D signals and / or the Inception rectangular
                # rows (a 1x7 "same" cap is both).
                if caps.KH == 1:
                    yield from _fwd_wmma_1d_knobs(caps.KW)
                if (caps.KH, caps.KW, caps.PAD, caps.pad_w) in FWD_WMMA_RECT_LAYERS:
                    yield from _fwd_wmma_knobs(
                        FWD_WMMA_RECT3_KNOBS
                        if caps.KH * caps.KW == 3
                        else FWD_WMMA_RECT_KNOBS
                    )
        elif caps is not None and caps.cpg > 0:
            # Pack groups up to one 32-channel WMMA K step.
            yield from _fwd_wmma_knobs(
                (
                    FWD_WMMA_PACKED_STRIDED_KNOBS
                    if caps.stride > 1
                    else FWD_WMMA_PACKED_KNOBS
                ),
                pack_groups=max(1, 32 // caps.cpg),
            )
        elif caps is not None and caps.stride > 1 and caps.KH == 1:
            yield from _fwd_wmma_sv_knobs()
        elif caps is not None and caps.stride > 1 and caps.KH == caps.stride:
            yield from _fwd_wmma_knobs(FWD_WMMA_PATCH2_KNOBS)
            yield from _fwd_wmma_sv_knobs()
        elif caps is not None and caps.stride > 1 and caps.dil_h == caps.dil_w == 1:
            yield from _fwd_wmma_knobs(
                FWD_WMMA_S2V_KNOBS if caps.PAD == 0 else FWD_WMMA_STRIDED_KNOBS
            )
        elif caps is not None and (caps.dil_h, caps.dil_w) != (1, 1):
            yield from _fwd_wmma_knobs(
                FWD_WMMA_DILATED_STRIDED_KNOBS
                if caps.stride > 1
                else FWD_WMMA_DILATED_KNOBS
            )
        else:
            yield from _fwd_wmma_knobs(FWD_WMMA_KNOBS)
            # tap_reuse copies of the dense rows it can serve (one image per
            # block, whole rows per wave, no row ring); the validator drops
            # the rest.
            for knobs in _fwd_wmma_knobs(FWD_WMMA_KNOBS):
                if knobs["tile_n"] == 1 and not knobs.get("row_ring"):
                    yield dict(knobs, tap_reuse=True)
            for *shape, ck, st, ring, pg in FWD_WMMA_PP_RING_KNOBS:
                yield _wmma_fwd_knob_row(
                    *shape,
                    ck=ck,
                    stages=st,
                    row_ring=ring == 1,
                    tap_ring=ring == 2,
                    pingpong=True,
                    pp_group=pg if pg > 1 else None,
                    sched="iterative-ilp",
                )
            for *shape, tn, ck, pg, sched in FWD_WMMA_PP_KNOBS:
                yield _wmma_fwd_knob_row(
                    *shape,
                    tile_n=tn,
                    ck=ck,
                    stages=2,
                    pingpong=True,
                    pp_group=pg if pg > 1 else None,
                    sched=sched or None,
                )
    elif variant == _FWD_TAPOUTER:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        rows = FWD_TAPOUTER_KNOBS
        if _fwd_register_staged(arch):
            rows = FWD_TAPOUTER_RDNA_KNOBS
        for *shape, ck, st in rows:
            yield _wmma_fwd_knob_row(*shape, ck=ck, stages=st)
    elif variant == _FWD_GSTREAM:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        padded = caps is not None and caps.cpg not in FWD_GSTREAM_CHANNELS
        rows = FWD_GSTREAM_PADG_KNOBS if padded else FWD_GSTREAM_KNOBS
        if _fwd_register_staged(arch):
            rows = FWD_GSTREAM_RDNA_KNOBS
        for *shape, walk, st, ps, pd in rows:
            if ps and (caps is None or caps.stride != 2):
                continue
            yield _wmma_fwd_knob_row(
                *shape,
                walk=walk,
                stages=st,
                phase_split=bool(ps),
                pf_depth=pd if pd > 1 else None,
            )
    elif variant == _DW_FWD_WMMA:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        for fold, waves, bh, pf in itertools.product(
            DW_FWD_WMMA_FOLDS,
            DW_FWD_WMMA_WAVES,
            DW_FWD_WMMA_BLOCK_H,
            DW_FWD_WMMA_PREFETCH,
        ):
            yield dict(block_waves=waves, block_h=bh, w_fold=fold, prefetch_rows=pf)
    elif variant == _FWD_FLEX_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA and the 160 KiB LDS: gfx950 only
        if _flex_trimmed(variant, dtype, caps):
            # WIP: a cell of the trimmed grid: its kept knob sets only
            yield from _flex_kept(FWD_FLEX_KEPT, FWD_FLEX_CELL_KEPT, dtype, caps)
            return
        if caps is not None and caps.KH == 1 and caps.stride == 8:
            yield from (dict(k) for k in FWD_FLEX_1D_S8_KNOBS)
            return
        for bk, sc in FWD_FLEX_KNOBS:
            yield dict(bk=bk, split_c=sc)
            yield dict(bk=bk, split_c=sc, xcd=True)
            yield dict(bk=bk, split_c=sc, c_tail=True)
            # WIP: positions-inner sweep (taps unrolled per chunk)
            yield dict(bk=bk, split_c=sc, sw=True)
            yield dict(bk=bk, split_c=sc, xcd=True, sw=True)
            if sc == 1:
                yield dict(bk=bk, split_c=sc, c_tail=True, sw=True)
            if bk != 64:
                yield dict(bk=bk, split_c=sc, bx=128)
                yield dict(bk=bk, split_c=sc, bx=128, c_tail=True)
                yield dict(bk=bk, split_c=sc, bx=128, sw=True)
                yield dict(bk=bk, split_c=sc, bx=128, c_tail=True, sw=True)
            if bk == 256 and sc in FWD_FLEX_CS2_SPLITS:
                yield dict(bk=bk, split_c=sc, bx=128, cs=2)
                yield dict(bk=bk, split_c=sc, bx=128, cs=2, xcd=True)
                if caps is not None and caps.stride == 1:
                    # WIP: the 2-way split on the dgrad's own filter
                    yield dict(bk=bk, split_c=sc, bx=128, cs=2, wt=True)
                    yield dict(bk=bk, split_c=sc, bx=128, cs=2, xcd=True, wt=True)
            if bk == 128 and sc in FWD_FLEX_CS4_SPLITS:
                yield dict(bk=bk, split_c=sc, bx=128, cs=4)
                yield dict(bk=bk, split_c=sc, bx=128, cs=4, xcd=True)
                # WIP: K192 tiles (X256 x K192), plain and channel tail
                yield dict(bk=192, split_c=sc)
                yield dict(bk=192, split_c=sc, c_tail=True)
            if caps is not None and caps.stride == 1 and bk != 64:
                # WIP: dgrad via forward on the dgrad's own filter: the
                # plain tiles' set (to be trimmed to the A/B winners)
                yield dict(bk=bk, split_c=sc, wt=True)
                yield dict(bk=bk, split_c=sc, xcd=True, wt=True)
                yield dict(bk=bk, split_c=sc, c_tail=True, wt=True)
                # WIP: positions-inner sweep
                yield dict(bk=bk, split_c=sc, wt=True, sw=True)
                yield dict(bk=bk, split_c=sc, xcd=True, wt=True, sw=True)
                yield dict(bk=bk, split_c=sc, c_tail=True, wt=True, sw=True)
                if bk == 256 and FWD_FLEX_WT_XT8:
                    # WIP: the wave tile 128 pixels x bk / 4 (half the
                    # transposing weight reads per step)
                    yield dict(bk=bk, split_c=sc, wt=True, xt8=True)
                    yield dict(bk=bk, split_c=sc, xcd=True, wt=True, xt8=True)
                    # WIP: positions-inner sweep
                    yield dict(bk=bk, split_c=sc, wt=True, xt8=True, sw=True)
                    yield dict(bk=bk, split_c=sc, xcd=True, wt=True, xt8=True, sw=True)
                    if caps is None or (
                        max(caps.dil_h, caps.dil_w) == 1
                        and (caps.KH, caps.KW) != (1, 7)
                    ):
                        # (channel tail on dilated / 1x7 cells: scratch)
                        yield dict(bk=bk, split_c=sc, c_tail=True, wt=True, xt8=True)
                        # WIP: positions-inner sweep
                        yield dict(
                            bk=bk, split_c=sc, c_tail=True, wt=True, xt8=True, sw=True
                        )
                yield dict(bk=bk, split_c=sc, bx=128, wt=True)
                yield dict(bk=bk, split_c=sc, bx=128, c_tail=True, wt=True)
                yield dict(bk=bk, split_c=sc, bx=128, wt=True, sw=True)
                yield dict(bk=bk, split_c=sc, bx=128, c_tail=True, wt=True, sw=True)
                if bk == 128 and sc in FWD_FLEX_CS4_SPLITS:
                    # WIP: 4-way split and K192 tiles on the dgrad's own filter
                    yield dict(bk=bk, split_c=sc, bx=128, cs=4, wt=True)
                    yield dict(bk=bk, split_c=sc, bx=128, cs=4, xcd=True, wt=True)
                    yield dict(bk=192, split_c=sc, wt=True)
                    yield dict(bk=192, split_c=sc, c_tail=True, wt=True)
        for bk, sc in FWD_FLEX_FLAT_KNOBS:
            yield dict(bk=bk, split_c=sc, flat=True)
        if caps is not None and (
            caps.KH,
            caps.KW,
            caps.PAD,
            caps.stride,
            caps.dil_h,
            caps.dil_w,
        ) == (3, 3, 1, 1, 1, 1):
            for bk, sc in FWD_FLEX_KTAIL_KNOBS:
                yield dict(bk=bk, split_c=sc, k_tail=True)
            if dtype == "fp16" and FWD_FLEX_GRP:
                for bk, bx, ct, wt in FWD_FLEX_GRP_KNOBS:
                    kn = dict(bk=bk, split_c=1, grp=True)
                    if bx != 256:
                        kn["bx"] = bx
                    if ct:
                        kn["c_tail"] = True
                    if wt:
                        kn["wt"] = True
                    yield kn
                    yield dict(kn, sw=True)  # WIP: positions-inner sweep
    elif variant == _DGRAD_FLEX_MFMA:
        if arch != "gfx950":
            return
        if _flex_trimmed(variant, dtype, caps):
            # WIP: a cell of the trimmed grid: its kept knob sets only
            yield from _flex_kept(DGRAD_FLEX_KEPT, DGRAD_FLEX_CELL_KEPT, dtype, caps)
            return
        if caps is not None and caps.KH == caps.KW == 1:
            for bk, bx, ct in DGRAD_FLEX_ZF_KNOBS:
                kn = dict(bk=bk, split_c=1, wt=True, zf=True)
                if bx != 256:
                    kn["bx"] = bx
                if ct:
                    kn["c_tail"] = True
                yield kn
            return
        if caps is not None and caps.KH == 1:
            for bk, bx in DGRAD_FLEX_H1_KNOBS:
                kn = dict(bk=bk, split_c=1, wt=True, h1=True)
                if bx != 256:
                    kn["bx"] = bx
                yield kn
            return
        for bk, sc, bx, wt in DGRAD_FLEX_KNOBS:
            kn = dict(bk=bk, split_c=sc)
            if bx != 256:
                kn["bx"] = bx
            if wt:
                kn["wt"] = True
            yield kn
    elif variant == _FWD_TAP1D_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA and the 160 KiB LDS: gfx950 only
        for bk, nwv, ck, one in FWD_TAP1D_KNOBS:
            yield dict(bk=bk, nwv=nwv, ck=ck, one=one)
    elif variant == _FWD_ROWSTREAM_MFMA:
        if arch != "gfx950" or dtype != "fp16":
            return  # 16-byte LDS DMA: gfx950 only; fp16 screened only
        for c, k, pw, hs in FWD_ROWSTREAM_KNOBS:
            yield dict(c=c, k=k, pw=pw, hs=hs)
    elif variant == _FWD_SMALLK_MFMA:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 64:
            return
        for waves, oh, ow in FWD_SMALLK_MFMA_KNOBS:
            yield dict(waves=waves, out_h=oh, out_w=ow)
    elif variant == _FWD_PP_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA: gfx950 only
        from kernels.common.conv_direct_fwd_pp_mfma import BLOCK_K

        for bk in BLOCK_K:
            if caps is not None and caps.PAD == 0 and bk != 64:
                continue  # valid padding: only the K48 rows win, on block_k 64
            yield dict(block_k=bk)
    elif variant == _FWD_RR_MFMA:
        if arch != "gfx950":
            return  # 16-byte LDS DMA and the 160 KiB LDS: gfx950 only
        if caps is None:
            for knobs in FWD_RR_KNOBS.values():
                yield from knobs
            return
        yield from FWD_RR_KNOBS.get((caps.KW, caps.PAD), ())
        # XCD-local tile walk (xcd=True): only the cells offered with it
        # (_RR_XCD_CELLS)
        for xdt, kw, pad, xkn in _RR_XCD_CELLS:
            if dtype == xdt and caps.KW == kw and caps.PAD == pad:
                yield dict(xkn, xcd=True)
        if dtype == "fp16" and (caps.KW, caps.PAD) == (3, 1):
            yield dict(chunk=True, k4w=True)  # chunked columns, K256
    elif variant == _FWD_SMALLC_MFMA:
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 64:
            return
        for wk, wp, tk, tp, oh, ow, tb, pf in FWD_SMALLC_MFMA_KNOBS:
            knobs = dict(
                waves_k=wk, waves_p=wp, tiles_k=tk, tiles_p=tp, out_h=oh, out_w=ow
            )
            if tb > 1:
                knobs["tiles_per_block"] = tb
            if pf:
                # The next tile's window loads in flight over this one's work.
                knobs["prefetch"] = True
            yield knobs
    elif variant in (_FWD_SMALLC, _FWD_SMALLK):
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        if variant == _FWD_SMALLC:
            staged = _fwd_register_staged(arch)
            rows = FWD_SMALLC_RDNA_KNOBS if staged else FWD_SMALLC_KNOBS
            if caps is not None and caps.cpg % 8 == 0:
                # Tap-major C (register-staged only; refused with TDM).
                rows = FWD_SMALLC_RDNA_VEC_KNOBS if staged else ()
            for wk, wp, tk, tp, oh, ow, tb, last in rows:
                # The last column is tdm_store with TDM, k_fast without.
                ts, kf = (False, last) if staged else (last, False)
                knobs = dict(
                    waves_k=wk, waves_p=wp, tiles_k=tk, tiles_p=tp, out_h=oh, out_w=ow
                )
                if tb > 1:
                    knobs["tiles_per_block"] = tb
                if ts:
                    knobs["tdm_store"] = True
                if kf:
                    knobs["k_fast"] = True
                yield knobs
        else:
            rows = FWD_SMALLK_KNOBS
            if caps is not None:
                rows = FWD_SMALLK_KNOBS_BY_LAYER.get(
                    (caps.KH, caps.KW, caps.kpg), FWD_SMALLK_KNOBS
                )
            if _fwd_register_staged(arch):
                rows = FWD_SMALLK_RDNA_KNOBS
                if caps is not None:
                    rows = FWD_SMALLK_RDNA_KNOBS_BY_LAYER.get(
                        (caps.KH, caps.KW, caps.kpg), FWD_SMALLK_RDNA_KNOBS
                    )
            for wc, wp, tc, tp, oh, ow, ck, st, pf in rows:
                knobs = dict(
                    waves_c=wc,
                    waves_p=wp,
                    tiles_c=tc,
                    tiles_p=tp,
                    out_h=oh,
                    out_w=ow,
                    ck=ck,
                    stages=st,
                )
                if pf:
                    knobs.update(prefetch=True, sched="iterative-ilp")
                yield knobs
    elif variant == "direct_wgrad":
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size == 32:
            for (wk, wc), (tk, tc), rps, rb, tdm in itertools.product(
                WGRAD_W32_WAVES,
                WGRAD_W32_TILES,
                WGRAD_W32_ROWS_PER_SYNC,
                WGRAD_W32_ROW_BLOCKS,
                WGRAD_W32_TDM_STAGES,
            ):
                yield dict(
                    wave_size=32,
                    mfma_k=32,
                    image_per_block=True,
                    waves_k=wk,
                    waves_c=wc,
                    wave_tiles_k=tk,
                    wave_tiles_c=tc,
                    rows_per_sync=rps,
                    row_blocks=rb,
                    tdm_stages=tdm,
                    ws_replicas=WGRAD_W32_WS_REPLICAS,
                    lds_epilogue=True,
                )
            return
        for (wk, wc, wq), hpb, mk in itertools.product(
            wgrad_waves(), WGRAD_HPB, WGRAD_MFMA_K
        ):
            yield dict(waves_k=wk, waves_c=wc, waves_q=wq, ho_per_block=hpb, mfma_k=mk)
    elif variant in ("direct_wgrad_small_c", "direct_wgrad_small_k"):
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        configs = WGRAD_SMALL_C_CONFIGS
        if variant == "direct_wgrad_small_k":
            configs = _small_c_tiles(WGRAD_SMALL_K_CONFIGS, dtype, caps)
        elif caps in _SMALL_C_NARROW_CAPS:
            # The narrow layers: few pixels, short pixel splits.
            configs = _small_c_tiles(WGRAD_SMALL_C_NARROW_CONFIGS, dtype, caps)
        for (wk, wc, tk, tc, vx, ss, wsr, uw), row_blocks in configs:
            for rb in row_blocks:
                yield dict(
                    waves_k=wk,
                    waves_c=wc,
                    wave_tiles_k=tk,
                    wave_tiles_c=tc,
                    vec_x=vx,
                    sub_steps=ss,
                    ws_replicas=wsr,
                    uniform_wave=uw,
                    row_blocks=rb,
                )
    elif variant == "direct_depthwise_wgrad":
        from rocke.core.arch import ArchTarget

        # Cached for the wave32 targets (gfx11, gfx12, gfx1250) only; the
        # VALU kernel also builds at wave64, but the cache does not carry it.
        if ArchTarget.from_gfx(arch).wave_size != 32:
            return
        for cpl, waves, rpw, woc, rs, wsr, pf, cy in DW_WGRAD_CONFIGS:
            yield dict(
                wave_size=32,
                chan_per_lane=cpl,
                waves=waves,
                rows_per_wave=rpw,
                wo_chunk=woc,
                r_split=rs,
                ws_replicas=wsr,
                prefetch=pf,
                carry=cy,
            )
    elif variant_layout(variant) == "NCHW" and arch != "gfx950":
        # The native-NCHW grids are tuned on gfx950. An arch of
        # NCHW_ARCH_ATOMS (gfx942) takes the gfx950 forward / dgrad / wgrad
        # grid with its MFMA atoms and persistent-grid size (nchw_arch_knobs);
        # the validator drops what does not fit there (LDS, missing atoms).
        from kernels.common.conv_direct_nchw_common import (
            NCHW_ARCH_ATOMS,
            nchw_arch_knobs,
        )

        if arch in NCHW_ARCH_ATOMS and variant in _NCHW_ARCH_PORTED:
            seen = set()
            for knobs in _knob_grid_base(variant, "gfx950", dtype, caps):
                mapped = nchw_arch_knobs(variant, knobs, arch)
                key = json.dumps(mapped, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    yield mapped
        return
    elif variant == "direct_depthwise_wgrad_wmma":
        from rocke.core.arch import ArchTarget

        if ArchTarget.from_gfx(arch).wave_size != 32:
            return  # a wave32 kernel: no tuning for this arch at all
        one_row = caps is not None and caps.KH == 1
        for waves, tq, rows, tb, pf in itertools.product(
            DW_WGRAD_WMMA_WAVES_1XK if one_row else DW_WGRAD_WMMA_WAVES,
            DW_WGRAD_WMMA_TILE_Q,
            DW_WGRAD_WMMA_ROWS_1XK if one_row else DW_WGRAD_WMMA_ROWS,
            DW_WGRAD_WMMA_TARGET_BLOCKS,
            DW_WGRAD_WMMA_PREFETCH,
        ):
            yield dict(
                wave_size=32,
                waves=waves,
                tile_q=tq,
                rows=rows,
                target_blocks=tb,
                ws_replicas=DW_WGRAD_WMMA_WS_REPLICAS,
                prefetch=pf,
            )
            if one_row and pf:
                yield dict(
                    wave_size=32,
                    waves=waves,
                    tile_q=tq,
                    rows=rows,
                    target_blocks=tb,
                    ws_replicas=1,
                    prefetch=pf,
                )
    elif variant == DIRECT_NCHW_FWD:
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        # Small-K caps (K baked) take only their smallk geometries.
        if caps is not None and caps.kpg:
            yield from nchw_fwd_knobs(caps.stride, caps.kpg)
            return
        if caps in _NCHW_SMALL_CH_CAPS[variant]:
            yield from _nchw_tail_knobs(variant, caps)
            return
        if caps is not None and (caps.dil_h, caps.dil_w) != (1, 1):
            yield from _nchw_dilated_knobs(variant, caps)
            return
        # The searched 3x3 geometries (split_c, whole_halo and col_split
        # variants included), then the lever grid at the spec defaults.
        # (Only the square "same"-padded 3x3: the grid is tuned there and
        # spills at pad 0 and on the rectangular filters.)
        if (
            caps is not None
            and caps.KH == 3
            and caps.KW == 3
            and caps.PAD == 1
            and caps.PAD_W == 1
        ):
            yield from nchw_fwd_knobs(caps.stride)
        # A small lever grid (as direct_wgrad's wave64 row): the LDS pads and
        # the two scheduling knobs, crossed; col_split only applies at stride
        # 2 (DirectNchwFwdSpec.validate rejects it otherwise). lds_wpad gets
        # one extra row at the default of every other knob so it is touched
        # without doubling the whole grid. A 5x5 stride-2 tile's input window
        # outgrows the LDS at the default ck=32, so that row stages 16
        # channels per step instead.
        small_ck = (
            dict(ck=16)
            if caps is not None and caps.KH >= 5 and caps.stride == 2
            else {}
        )
        for lds_pad, waves_per_eu, pin_prefetch in itertools.product(
            (0, 8), (0, 2), (False, True)
        ):
            knobs = dict(
                small_ck,
                lds_pad=lds_pad,
                waves_per_eu=waves_per_eu,
                pin_prefetch=pin_prefetch,
            )
            if caps is not None and caps.stride == 2:
                for col_split in (False, True):
                    yield dict(knobs, col_split=col_split)
            else:
                yield knobs
        yield dict(small_ck, lds_pad=0, lds_wpad=8, waves_per_eu=0, pin_prefetch=False)
        # W % 8 != 0 binaries (w_tail) of this row.
        yield from _nchw_tail_knobs(variant, caps)
    elif variant == DIRECT_NCHW_DGRAD_FPROP:
        yield from _nchw_dgrad_fprop_knobs(caps)
    elif variant in (DIRECT_NCHW_DW_FWD, DIRECT_NCHW_DW_DGRAD, DIRECT_NCHW_DW_WGRAD):
        yield from _nchw_dw_knobs(caps, variant)
    elif variant in _NCHW_PATCH_VARIANTS:
        yield from _nchw_patch_knobs(variant, caps)
    elif variant == DIRECT_NCHW_DGRAD:
        if caps in _NCHW_SMALL_CH_CAPS[variant]:
            yield from _nchw_tail_knobs(variant, caps)
            return
        if caps is not None and (caps.dil_h, caps.dil_w) != (1, 1):
            yield from _nchw_dilated_knobs(variant, caps)
            return
        # A small lever grid (as the native-NCHW forward's row, minus the
        # knobs this spec does not expose -- no waves_per_eu, pin_prefetch,
        # col_split or lds_wpad): the LDS pad crossed with every stage_group
        # value (DirectNchwDgradSpec.validate: 1/2/4/8, must divide ck). At
        # the default tile_i=8 a 5x5 stride-2 tile's accumulators fill the
        # register file and the kernel spills, so that row halves the tile.
        small_tile = (
            dict(tile_i=4)
            if caps is not None and caps.KH >= 5 and caps.stride == 2
            else {}
        )
        for lds_pad, stage_group in itertools.product((0, 8), (1, 2, 4, 8)):
            yield dict(small_tile, lds_pad=lds_pad, stage_group=stage_group)
        # Wo % 8 != 0 binaries (w_tail) of this row.
        yield from _nchw_tail_knobs(variant, caps)
    elif variant == DIRECT_NCHW_WGRAD:
        # This family has by far the most knobs of the three native-NCHW
        # kernels (DirectNchwWgradSpec); a full cross product is not cached --
        # the LDS pad crossed with stage_group (DirectNchwWgradSpec.validate:
        # 4 or 8, must divide tile_c), plus the rest of the knob space varied
        # one lever (or a small tied group) at a time off the defaults, as the
        # NHWC ``direct_wgrad`` / ``direct_wgrad_tiled`` rows in this module do
        # for their own, larger knob spaces. Invalid combinations (e.g. kmap
        # "2row" with an odd tile_h) are dropped by the validator downstream.
        if caps in _NCHW_WGRAD_TAIL_ONLY_CAPS + _NCHW_SMALL_CH_CAPS[variant]:
            yield from _nchw_tail_knobs(variant, caps)
            return
        if caps is not None and (caps.dil_h, caps.dil_w) != (1, 1):
            yield from _nchw_dilated_knobs(variant, caps)
            return
        if caps in _NCHW_WGRAD_PER_AXIS_CAPS:
            key = (caps.KH, caps.KW, caps.PAD, caps.PAD_W, caps.stride)
            yield from _NCHW_WGRAD_PER_AXIS_KNOBS[key]
            return
        for lds_pad, stage_group in itertools.product((0, 8), (4, 8)):
            yield dict(lds_pad=lds_pad, stage_group=stage_group)
        yield dict(mfma_order="ks")
        yield dict(prefetch=False)
        yield dict(xcd_remap=False)
        yield dict(waves_per_eu=2)
        # y_groups must divide KH and waves_t the KH * KW taps: the two grid
        # rows that use 3 are only emitted for filters that fit them (the
        # 1x1 and 2x2 rows would carry two dead knobs).
        if caps is None or caps.KH % 3 == 0:
            yield dict(epilogue="direct", y_groups=3)
        yield dict(atomic=False)
        yield dict(lds_buffers=2, tile_h=2)
        yield dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2)
        if caps is None or (caps.KH * caps.KW) % 3 == 0:
            yield dict(
                tile_m=32,
                tile_c=32,
                waves_m=1,
                waves_c=1,
                waves_t=3,
                tile_h=8,
                tile_w=16,
            )
        if caps is not None and not (caps.cpg or caps.kpg):
            yield from _NCHW_WGRAD_PP_KNOBS.get(
                (caps.KH, caps.KW, caps.PAD, caps.PAD_W, caps.stride), ()
            )
        # W or Wo % 8 != 0 binaries (w_tail) of this row.
        yield from _nchw_tail_knobs(variant, caps)
    else:
        raise ValueError(f"unknown direct conv variant {variant!r}")


def _dw_win_policy_reason(
    caps: DirectCaps, knobs: dict, arch: str, wave_size: int = 64
) -> Optional[str]:
    """Why the cache does not build this windowed depthwise dgrad knob for
    ``caps`` (``None`` when it does). These are cache-scope rules of the knob
    image (see :data:`DW_WIN_TILES`), not kernel limits: the validator still
    accepts what they skip, so a JIT sweep can try it."""
    from kernels.common.conv_direct_grouped import DW_DGRAD_WIN_DOT2_ARCHES

    if knobs.get("mfma"):
        if caps.cpg > 1 or caps.stride == 2:
            return None
        if wave_size == 32:
            # the wave32 WMMA form (gfx1250) keeps its 'same'-padded scope,
            # 3x3 included; the valid 7x7 cells are the wave64 MFMA's (gfx950)
            if caps.KH not in DW_WIN_MFMA_FILTERS + (3,) or caps.PAD != _same_pad(
                caps.KH
            ):
                return "the WMMA form is cached for 'same'-padded 3x3..9x9 only"
            return None
        if (caps.KH, caps.PAD) in DW_WIN_MFMA_VALID_CAPS:
            return None
        if caps.KH not in DW_WIN_MFMA_FILTERS + (3,) or caps.PAD != _same_pad(caps.KH):
            return "the MFMA form is cached for 'same'-padded 3x3..9x9 only"
        return None
    want_dot2 = caps.KW >= 5 and arch in DW_DGRAD_WIN_DOT2_ARCHES
    if knobs["dot2"] != want_dot2:
        return "dot2 is cached exactly where it pairs taps (KW >= 5, fdot2 arch)"
    if knobs["ch_per_lane"] > 1 and caps.KW != 3:
        return "packed channel pairs are cached for 3x3 only"
    fmas = (
        knobs["block_h"] * caps.KH * caps.KW * knobs["block_w"] * knobs["ch_per_lane"]
    )
    if fmas > DW_WIN_UNROLL_BUDGET:
        return f"{fmas} unrolled FMAs exceed the cache budget {DW_WIN_UNROLL_BUDGET}"
    return None


def _dgrad_fused_rule_block_groups(caps: DirectCaps) -> int:
    """block_groups of the generic direct dgrad policy's per-channel row:
    the wider channel count times block_groups stays near a 32..64-channel
    slice (1 from 32 channels, 2 from 16, else 4), halved for 5x5 / 7x7
    filters (their accumulator ring is KH deep)."""
    chans = max(caps.cpg, caps.kpg)
    bg = 1 if chans >= 32 else 2 if chans >= 16 else 4
    return max(1, bg // 2) if caps.KH >= 5 else bg


def _dgrad_fused_policy_reason(
    caps: DirectCaps, knobs: dict, arch: str, dtype: str = DIRECT_DTYPE
) -> str | None:
    """Why the cache does not build this fused generic dgrad knob for ``caps``
    (``None`` when it does). Cache-scope rules of the policy image (see
    :data:`DGRAD_FUSED_FILTERS`), not kernel limits: the validator still
    accepts what they skip, so a JIT sweep can try it."""
    from kernels.common import conv_direct_grouped as dc

    stream = "prefetch_rows" in knobs
    if stream:
        # Cheap rules of the row-stream stack first; the base knobs below are
        # decided without it, as the policy does.
        if caps.cpg != caps.kpg:
            return "the row-stream stack is cached for square channel groups only"
        if knobs["block_q"] != 16:
            return "the row-stream stack is cached on 16-column strips only"
        # The staged input column is block_groups * (dgrad kpg) channels.
        row_bytes = knobs["block_groups"] * caps.kpg * 2
        pad = DGRAD_FUSED_LDS_PAD if row_bytes % 32 == 0 else 0
        if (knobs["lds_pad"], knobs["stage_out"]) not in (
            (pad, True),
            (pad, False),
            (0, False),
        ):
            return f"the row-stream stack is cached with lds_pad {pad} or 0"
        knobs = {k: v for k, v in knobs.items() if k not in _DGRAD_FUSED_STREAM_KEYS}

    rule_bg = _dgrad_fused_rule_block_groups(caps)
    if knobs["block_groups"] > rule_bg:
        return f"block_groups above the policy's {rule_bg} for these channels"
    large = caps.KH >= 5
    if large and knobs["block_h"] not in DGRAD_FUSED_BLOCK_H_LARGE:
        return f"5x5/7x7 filters are cached at tiles {DGRAD_FUSED_BLOCK_H_LARGE}"
    if knobs["block_q"] != 16:
        chans = max(caps.cpg, caps.kpg)
        if knobs["block_h"] not in (4, 8):
            return "32-column strips are cached on 4- and 8-row tiles only"
        if not (chans >= 16 or (large and chans >= 8)):
            return "32-column strips are cached for wide channel groups only"
    if knobs["fold_k32"] and caps.kpg % 32:
        return "fold_k32 needs kpg % 32 == 0"
    probe = probe_problem(caps, dtype, "direct_grouped_dgrad_fused")
    if not knobs["fold_k32"] and caps.kpg % 32 == 0:
        # 16-wide atoms are the fallback where the 32-wide one is not valid
        # (no 16x16x32 atom on the target).
        k32 = make_spec(
            "direct_grouped_dgrad_fused", probe, {**knobs, "fold_k32": True}
        )
        if validate_spec("direct_grouped_dgrad_fused", k32, arch)[0]:
            return "16-wide atoms are cached where fold_k32 is invalid"
    want_wpe = 0
    if not knobs["fold_k32"]:
        base = make_spec(
            "direct_grouped_dgrad_fused", probe, {**knobs, "waves_per_eu": 0}
        )
        if dc.preload_weight_vgprs(base) <= DGRAD_FUSED_WPE_MAX_VGPRS:
            want_wpe = DGRAD_FUSED_WPE
    if knobs["waves_per_eu"] != want_wpe:
        return f"waves_per_eu is cached at the policy's {want_wpe} for these knobs"
    if not knobs["dgrad_weights_lds"]:
        # Gathered weights are the fallback where the LDS-staged form is not
        # valid (no transpose reads, or the staged slice does not fit).
        lds = make_spec(
            "direct_grouped_dgrad_fused", probe, {**knobs, "dgrad_weights_lds": True}
        )
        if validate_spec("direct_grouped_dgrad_fused", lds, arch)[0]:
            return "gathered weights are cached where the LDS-staged form is invalid"
    if stream:
        # The policy keeps the spec without the stack where waves_m = 2 is
        # valid (its split-M stack is opt-in, not cached).
        split_m = make_spec(
            "direct_grouped_dgrad_fused",
            probe,
            {
                **knobs,
                "prefetch_rows": DGRAD_FUSED_PREFETCH_ROWS,
                "lds_only_sync": True,
                "waves_m": 2,
            },
        )
        if validate_spec("direct_grouped_dgrad_fused", split_m, arch)[0]:
            return "the row-stream stack is not cached where waves_m = 2 is valid"
    return None


def _nongrouped_spills(spec, arch: str) -> bool:
    """Would this non-grouped kernel spill registers? Such a binary pays scratch
    traffic every channel chunk and is the slowest to compile, so it is not
    cached.
    Its register footprint is fixed by the baked capabilities and the tile, not
    by the probe shape, so one answer holds for every problem it would serve."""
    from kernels.common.conv_direct_nongrouped import nongrouped_register_reason

    return nongrouped_register_reason(spec, arch) is not None


def _dw_dgrad_packed_spills(caps: DirectCaps, knobs: dict, arch: str) -> bool:
    """Would this channel-packed (``cpl > 1``) depthwise dgrad binary spill?

    Not a validity rule -- a spilling kernel is still correct -- but it costs
    build time, cache size and tuning time for a binary selection would skip.
    The estimate is per lane: two registers per packed weight tap (the
    ``cpl * KH * KW`` taps are preloaded) plus the accumulator rows,
    ``cpl * KH * block_w`` of them per stride step. The compiled grid tracks
    the weights far more than the accumulator slots or the prefetched dY rows,
    so neither the slot count's stride factor nor the prefetch is charged; see
    :data:`DW_DGRAD_PACKED_LIVE_BUDGET` for the calibration.
    """
    from rocke.core.arch import ArchTarget

    cpl = knobs.get("cpl", 1)
    if cpl == 1:
        return False
    live = cpl * caps.KH * (2 * caps.KW + knobs["block_w"] / caps.stride)
    if ArchTarget.from_gfx(arch).target_family == "gfx12_cdna":
        if knobs["block_waves"] < 4:
            return False
        return live > DW_DGRAD_PACKED_LIVE_BUDGET_GFX1250
    return live > DW_DGRAD_PACKED_LIVE_BUDGET


def _wgrad_image_spills(spec) -> bool:
    """Would this wave32 image-per-block wgrad binary spill registers?

    The spec's estimate counts the accumulators and the dY/X fragments only.
    The register-staged body (``tdm_stages=0``) of a multi-tile wave
    (``wave_tiles_k * wave_tiles_c > 1``) also holds the staged rows and
    compiles to more than 256 VGPRs: a block of up to
    :data:`WGRAD_W32_UNCAPPED_WAVES` waves holds that, but a larger block caps
    a wave at 256, so the binary spills to scratch. Such a tiling reaches the
    grid as the direct-epilogue fallback of a block whose dW tile does not fit
    the LDS epilogue. The TDM-staged body of the same tiling stays under the
    cap and is still cached. Not a validity rule (a spilling kernel is still
    correct), so it is a grid filter, like the other ``*_spills`` here.
    """
    if not getattr(spec, "image_per_block", False):
        return False
    return (
        spec.waves_k * spec.waves_c > WGRAD_W32_UNCAPPED_WAVES
        and spec.tdm_stages == 0
        and spec.wave_tiles_k * spec.wave_tiles_c > 1
    )


def _depthwise_stream_spills(spec) -> bool:
    """Would this row-streaming depthwise kernel spill registers? Such a binary
    takes minutes to compile and runs far slower than the output-stationary
    kernel the grid also builds for the shape, so it is not cached."""
    from kernels.common.conv_direct_grouped import depthwise_stream_register_reason

    return depthwise_stream_register_reason(spec) is not None


# ---------------------------------------------------------------------------
# Identities and jobs
# ---------------------------------------------------------------------------


def _identity(
    arch: str,
    wave_size: int,
    variant: str,
    direction: str,
    caps: DirectCaps,
    knobs: dict,
    dtype: str = DIRECT_DTYPE,
) -> KernelIdentity:
    dtype_a, dtype_b, dtype_d = direct_dtype_triple(dtype)
    return KernelIdentity(
        arch=arch,
        direction=direction,
        algorithm=variant,
        dtype_a=dtype_a,
        dtype_b=dtype_b,
        dtype_d=dtype_d,
        # Direct conv is not a GEMM: no tile, warp or vector fields.
        tile_m=0,
        tile_n=0,
        tile_k=0,
        warp_m=0,
        warp_n=0,
        warp_tile_m=0,
        warp_tile_n=0,
        warp_tile_k=0,
        pipeline="direct",
        epilogue="direct",
        wave_size=wave_size,
        vector_size_a=0,
        vector_size_b=0,
        vector_size_c=0,
        filter_h=caps.KH,
        filter_w=caps.KW,
        stride_h=caps.stride,
        stride_w=caps.stride,
        dilation_h=caps.dil_h,
        dilation_w=caps.dil_w,
        pad_h=caps.PAD,
        pad_w=caps.PAD_W,
        cpg=caps.cpg,
        kpg=caps.kpg,
        knobs=json.dumps(knobs, sort_keys=True),
    )


def dgrad_transpose_rtc_caps(caps) -> DirectCaps:
    """The caps the runtime-channel dgrad weight transpose of a ``caps.KH x
    caps.KW`` filter is cached under: it bakes the filter alone (no padding,
    stride, channel count or dilation)."""
    return DirectCaps(
        KH=caps.KH,
        kw=0 if caps.KW == caps.KH else caps.KW,
        PAD=0,
        stride=0,
        cpg=0,
        kpg=0,
    )


def _helper_identity(
    arch: str,
    wave_size: int,
    variant: str,
    caps: DirectCaps,
    knobs: dict,
    dtype: str = DIRECT_DTYPE,
    *,
    llvm_flavor: str | None = None,
) -> KernelIdentity:
    """The cached helper binary ``variant`` of a pipeline. ``llvm_flavor``:
    the flavor of the pipeline that launches it (a helper is built alongside
    it), else :class:`KernelIdentity`'s default."""
    ident = _helper_identity_at_default_flavor(
        arch, wave_size, variant, caps, knobs, dtype
    )
    return ident if llvm_flavor is None else replace(ident, llvm_flavor=llvm_flavor)


def _helper_identity_at_default_flavor(
    arch: str,
    wave_size: int,
    variant: str,
    caps: DirectCaps,
    knobs: dict,
    dtype: str,
) -> KernelIdentity:
    # The weight transforms depend on the filter and channel counts only;
    # stride and padding are zeroed so every pipeline entry that shares a
    # filter shares the helper binary. The wgrad fold depends on its knobs
    # alone (the dW extent it folds), so it zeroes the channel counts too.
    # The two-stage reduce depends on its replica count alone.
    if variant == DIRECT_WGRAD_REDUCE:
        return wgrad_reduce_identity(
            arch, wave_size, knobs["ws_replicas"], dtype, knobs.get("dtype_d", "fp32")
        )
    if variant == _WGRAD_SLAB_FOLD:
        return wgrad_slab_fold_identity(
            arch, wave_size, knobs["out"], knobs["slices"], dtype
        )
    if variant == DIRECT_WGRAD_WS_REDUCE:
        return wgrad_ws_reduce_identity(arch, wave_size, knobs["ws_replicas"], dtype)
    if variant == _WGRAD_FOLD:
        return _identity(
            arch,
            wave_size,
            variant,
            "direct_wgrad_helper",
            replace(caps, PAD=0, stride=0, cpg=0, kpg=0),
            knobs,
            dtype,
        )
    return _identity(
        arch,
        wave_size,
        variant,
        "direct_dgrad_helper",
        replace(caps, PAD=0, stride=0),
        knobs,
        dtype,
    )


# Capabilities of the split reduction: it bakes no filter or channel count.
_NO_CAPS = DirectCaps(KH=0, PAD=0, stride=0, cpg=0, kpg=0)


def _split_reduce_identity(
    arch: str,
    wave_size: int,
    split_c: int,
    dtype: str = DIRECT_DTYPE,
    *,
    llvm_flavor: str | None = None,
) -> KernelIdentity:
    """The cached split-C reduction of degree ``split_c``. ``llvm_flavor``: that
    of the forward instance launching it, else :class:`KernelIdentity`'s
    default."""
    ident = _identity(
        arch,
        wave_size,
        _SPLIT_REDUCE,
        _FWD_HELPER,
        _NO_CAPS,
        {"split_c": split_c},
        dtype,
    )
    return ident if llvm_flavor is None else replace(ident, llvm_flavor=llvm_flavor)


def wgrad_reduce_identity(
    arch: str,
    wave_size: int,
    ws_replicas: int,
    dtype: str = DIRECT_DTYPE,
    dtype_d: str = "fp32",
    *,
    llvm_flavor: str | None = None,
) -> KernelIdentity:
    """The cached Stage 2 fold of a two-stage wgrad kernel with ``ws_replicas``,
    folding into ``dtype_d``.

    ``dtype_d`` defaults to fp32, every direct wgrad family's own two-stage
    output (:func:`kernels.conv.direct_variants.direct_wgrad_reduce_spec`'s
    own default). An implicit-GEMM two-stage instance instead folds into its
    native fp16/bf16 dtype and must pass it here too -- it is stated as the
    identity's ``dtype_d`` knob only where it leaves the fp32 default, so an
    existing fp32 reduce identity's label and cache key are unchanged.
    ``llvm_flavor``: that of the two-stage instance launching it, else
    :class:`KernelIdentity`'s default.
    """
    knobs = {"ws_replicas": ws_replicas}
    if dtype_d != "fp32":
        knobs["dtype_d"] = dtype_d
    ident = _identity(
        arch,
        wave_size,
        DIRECT_WGRAD_REDUCE,
        "direct_wgrad_helper",
        _WGRAD_REDUCE_CAPS,
        knobs,
        dtype,
    )
    return ident if llvm_flavor is None else replace(ident, llvm_flavor=llvm_flavor)


def wgrad_launched_reduce_identity(
    identity, ws_replicas: int | None = None
) -> KernelIdentity:
    """The reduce helper a wgrad ``identity`` launches after itself, keyed by
    what its binary depends on: the replica count, ``identity``'s dW dtype
    (also the dtype it folds into) and ``identity``'s LLVM flavor.

    ``ws_replicas`` ``None`` is a two-stage implicit-GEMM instance's Stage 2,
    at the instance's own ``ws_replicas`` (rocKE's default replica count when
    unset); a caller that casts a workspace of another replica count (the
    gfx950 adapter's fp32-dW tiled cast) passes it. The one statement of that
    key the dispatcher and the provider's instance enumerator share."""
    if ws_replicas is None:
        from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

        ws_replicas = wgrad_ws_replicas(identity.ws_replicas)
    return wgrad_reduce_identity(
        identity.arch,
        identity.wave_size,
        ws_replicas,
        identity.dtype_d,
        dtype_d=identity.dtype_d,
        llvm_flavor=identity.llvm_flavor,
    )


def wgrad_ws_reduce_identity(
    arch: str, wave_size: int, ws_replicas: int, dtype: str = DIRECT_DTYPE
) -> KernelIdentity:
    """The Stage 2 a two-stage implicit-GEMM wgrad binary with ``ws_replicas``
    scratch slabs launches after itself: folds them into its 16-bit dW."""
    return _identity(
        arch,
        wave_size,
        DIRECT_WGRAD_WS_REDUCE,
        "direct_wgrad_helper",
        _NO_CAPS,
        {"ws_replicas": ws_replicas},
        dtype,
    )


# WIP: slice counts of the slab fold (few slabs: 2; many: 8)
WGRAD_SLAB_FOLD_SLICES = (2, 8)


def wgrad_slab_fold_identity(
    arch: str,
    wave_size: int,
    out: str,
    slices: int,
    dtype: str = DIRECT_DTYPE,
    *,
    llvm_flavor: str | None = None,
) -> KernelIdentity:
    """The cached fold of the tiled wgrad's slab scratch (shape-generic).
    ``llvm_flavor``: that of the tiled instance launching it, else
    :class:`KernelIdentity`'s default."""
    ident = _identity(
        arch,
        wave_size,
        _WGRAD_SLAB_FOLD,
        "direct_wgrad_helper",
        _WGRAD_REDUCE_CAPS,
        {"out": out, "slices": slices},
        dtype,
    )
    return ident if llvm_flavor is None else replace(ident, llvm_flavor=llvm_flavor)


def _split_reduce_job(
    arch: str, wave_size: int, split_c: int, dtype: str = DIRECT_DTYPE
) -> BuildJob:
    return _job(
        _split_reduce_identity(arch, wave_size, split_c, dtype),
        _NO_CAPS,
        {"split_c": split_c},
    )


# (dtype, filter width, pad, knobs) of the rows-in-registers forward cells that
# also get the XCD-local tile walk (xcd=True), per dtype
_RR_XCD_CELLS = (
    ("bf16", 3, 1, {"kw16": 3}),
    ("bf16", 3, 1, {}),
    ("bf16", 3, 2, {"c64": True, "kw16": 2}),
    ("fp16", 3, 1, {"kw16": 3}),
    ("fp16", 3, 1, {}),
    ("fp16", 3, 1, {"k4w": True}),
    ("fp16", 3, 1, {"c64": True, "kw16": 2}),
    ("fp16", 3, 1, {"grp": True, "kw16": 2}),
    ("fp16", 3, 1, {"k4w": True, "one_c": True}),
    ("fp16", 3, 2, {"c64": True, "kw16": 2}),
    ("fp16", 1, 1, {"unfold": True}),
    ("fp16", 1, 1, {"k4w": True, "unfold": True}),
    ("fp16", 1, 1, {"kw16": 2, "one_c": True, "unfold": True}),
    ("fp16", 1, 2, {"k4w": True, "unfold": True}),
)


def _rr_wfmt_knobs(
    kw16: int, fw: int = 3, nwk: int = 2, dg: bool = False, t8: bool = False
) -> dict:
    kn = {} if kw16 == 4 else {"kw16": kw16}
    if fw != 3:
        kn["fw"] = fw
    if nwk != 2:
        kn["nwk"] = nwk
    if dg:
        kn["dg"] = True
    if t8:
        kn["t8"] = True
    return kn


def rr_wfmt_identity(
    arch: str,
    wave_size: int,
    dtype: str = DIRECT_DTYPE,
    kw16: int = 4,
    fw: int = 3,
    nwk: int = 2,
    dg: bool = False,
    t8: bool = False,
    *,
    llvm_flavor: str | None = None,
) -> KernelIdentity:
    """The cached weight-format pass of ``direct_fwd_rr_mfma`` (one per dtype,
    K block, filter width and K wave count; ``dg``: the form that reads a
    dgrad's own filter; ``t8``: that form by 8 x 8 blocks). ``llvm_flavor``: that of the rr forward instance
    launching it (a helper is built alongside it), else :class:`KernelIdentity`'s
    default."""
    ident = _identity(
        arch,
        wave_size,
        _RR_WFMT,
        _FWD_HELPER,
        _NO_CAPS,
        _rr_wfmt_knobs(kw16, fw, nwk, dg, t8),
        dtype,
    )
    return ident if llvm_flavor is None else replace(ident, llvm_flavor=llvm_flavor)


def _rr_wfmt_job(
    arch: str,
    wave_size: int,
    dtype: str = DIRECT_DTYPE,
    kw16: int = 4,
    fw: int = 3,
    nwk: int = 2,
    dg: bool = False,
    t8: bool = False,
) -> BuildJob:
    return _job(
        rr_wfmt_identity(arch, wave_size, dtype, kw16, fw, nwk, dg, t8),
        _NO_CAPS,
        _rr_wfmt_knobs(kw16, fw, nwk, dg, t8),
    )


def _caps_of(identity: KernelIdentity) -> DirectCaps:
    return DirectCaps(
        KH=identity.filter_h,
        PAD=identity.pad_h,
        stride=identity.stride_h,
        cpg=identity.cpg,
        kpg=identity.kpg,
        dil_h=identity.dilation_h,
        dil_w=identity.dilation_w,
        kw=0 if identity.filter_w == identity.filter_h else identity.filter_w,
        pad_w=-1 if identity.pad_w == identity.pad_h else identity.pad_w,
    )


def _dw_cols_probe_width(caps: DirectCaps, channels: int, strip: int) -> int:
    """A width the small-C depthwise wgrad takes at ``caps``, or 64 if none.

    The kernel needs Wo to be a multiple of its strip and both W * C and
    Wo * C to be whole 16-byte vectors. W is a runtime extent, so any width
    that passes probes the same binary; a fixed 64 fails every one of them
    at PAD 0 (Wo = 62 at 3x3), which left those capability rows unbuilt.
    """
    for w in range(64, 64 + 16 * strip * caps.stride):
        wo = (w + 2 * caps.PAD - caps.KH) // caps.stride + 1
        if (w * channels) % 8 == 0 and (wo * channels) % 8 == 0 and wo % strip == 0:
            return w
    return 64


def _dw_mfma_probe_width(caps: DirectCaps, knobs: dict) -> int:
    """The narrowest W whose ``unfold_n`` packed images fit the depthwise
    MFMA wgrad's column tile (W is a runtime extent, so any such width probes
    the same binary), or 64 when none does."""
    for w in range(1, 65):
        wo = w + 2 * caps.PAD - caps.KH + 1
        if wo < 1:
            continue
        pitch = max(wo, wo + caps.KH - 1 - caps.PAD, caps.PAD + w)
        if knobs["unfold_n"] * pitch <= 4 * knobs["q_tiles"]:
            return w
    return 64


def _nchw_probe_width(
    variant: Optional[str], caps: DirectCaps, w_tail: bool = False
) -> int:
    """The probe's W: 64 unless a native-NCHW family needs another.

    The native-NCHW kernels read 8-column runs: the forward wants ``W % 8``,
    the dgrad its output width ``Wo % 8`` and the wgrad both. At pad 0 (or
    with a filter wider than one tap) 64 is not always one of them, so take
    the narrowest W from 64 up that is (the emitted IR does not depend on W).
    A ``w_tail`` binary serves exactly the other widths: its probe takes the
    narrowest W from 64 up that breaks the rule.
    """
    rules = {
        DIRECT_NCHW_FWD: lambda w, wo: w % 8 == 0,
        DIRECT_NCHW_DGRAD: lambda w, wo: wo % 8 == 0,
        # The forward of the transposed problem reads dY (Wo wide).
        DIRECT_NCHW_DGRAD_FPROP: lambda w, wo: wo % 8 == 0,
        DIRECT_NCHW_WGRAD: lambda w, wo: w % 8 == 0 and wo % 8 == 0,
    }
    rule = rules.get(variant)
    if rule is None:
        return 64
    ok = (lambda w, wo: not rule(w, wo)) if w_tail else rule
    kw = (caps.KW - 1) * caps.dil_w + 1  # the dilated filter width
    for w in range(64, 64 + 8 * caps.KW * caps.stride + 8):
        wo = (w + 2 * caps.PAD_W - kw) // caps.stride + 1
        if wo >= 16 and ok(w, wo):
            return w
    return 64


def probe_problem(
    caps: DirectCaps,
    dtype: str = DIRECT_DTYPE,
    variant: Optional[str] = None,
    knobs: Optional[dict] = None,
):
    """A problem with exactly ``caps`` that every knob in the grid fits.

    The emitted IR does not depend on N, H, W or groups (the shape-invariance
    cases in test_conv_abi.py assert it), so the probe only has to satisfy the
    spec validators: 64 groups divide every block_groups, 256 depthwise
    channels fill the widest depthwise block (the spatial depthwise kernel
    takes fewer groups than a wave, so it gets 8; the dense MFMA dgrad channel
    counts serve groups == 1, so they get 1), and 64x64 leaves every
    stride-2 output wider than the widest W tile. Runtime channel counts
    (``cpg == 0``: the non-grouped forward kernel and wgrad) take one group of
    256: a multiple of every channel chunk and of every channel tile, and as
    many 16-channel tiles as the widest wgrad ``waves_c`` -- 1024 for the
    non-grouped kernel, whose split-C rows need a chunk per split.

    The runtime-channel MFMA dgrad bakes its channel *tile counts* instead,
    so its probe takes them from ``knobs``: ``k_atoms`` full K-atoms of dY
    channels and ``m_tiles`` full 16-channel tiles of dX channels, over 16
    groups (a multiple of every block_groups).
    """
    from kernels.common.conv_direct_grouped import DirectConvProblem

    if variant in _NCHW_PATCH_VARIANTS:
        # One image row for the 1-D filters (the dgrad's row phases need it),
        # 4 x 8 strides otherwise; C the baked one (wgrad) or 64, K 64.
        return DirectConvProblem(
            N=1,
            H=1 if caps.KH < caps.stride else 4 * caps.stride,
            W=8 * caps.stride,
            groups=1,
            cpg=caps.cpg or 64,
            kpg=64,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            pad_w=caps.pad_w,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == _DGRAD_FLEX_MFMA:
        base = probe_problem(caps, dtype, None, None)
        if (knobs or {}).get("c_tail"):
            # WIP: the reduction runs over dY's channels; a tail needs K % 64
            base = replace(base, kpg=base.kpg + 8)
        return replace(base, H=1) if (knobs or {}).get("h1") else base
    if variant == _FWD_FLEX_MFMA and (knobs or {}).get("cs", 1) == 4:
        # WIP: the in-block split needs an even chunk count per split-C piece
        cpg = max(128 * knobs.get("split_c", 1), 256)
        return replace(probe_problem(caps, dtype, None, None), cpg=cpg)
    if variant == _FWD_FLEX_MFMA and (knobs or {}).get("k_tail"):
        # WIP: an output channel count that is not a multiple of 8
        base = probe_problem(caps, dtype, None, None)
        return replace(base, cpg=max(64 * knobs.get("split_c", 1), 256), kpg=36)
    if variant == _FWD_FLEX_MFMA and (knobs or {}).get("grp"):
        # WIP: a grouped problem (two groups; 56 channels for a tail)
        base = probe_problem(caps, dtype, None, None)
        return replace(base, groups=2, cpg=56 if knobs.get("c_tail") else 64, kpg=64)
    if variant == _FWD_FLEX_MFMA and (
        (knobs or {}).get("split_c", 1) * 64 > 256
        or (knobs or {}).get("c_tail")
        or (knobs or {}).get("flat")
    ):
        # WIP: a split-C beyond 4 needs a chunk per piece; a channel tail a C
        # that is not a multiple of 64.
        sc = knobs.get("split_c", 1)
        cpg = max(64 * sc, 256) + (8 if knobs.get("c_tail") or knobs.get("flat") else 0)
        return replace(probe_problem(caps, dtype, None, None), cpg=cpg)
    if variant in (_FWD_SMALLC, _FWD_SMALLK, _FWD_SMALLC_MFMA, _FWD_SMALLK_MFMA) or (
        variant == DIRECT_NCHW_FWD and caps.kpg
    ):
        # Ungrouped, the small channel count baked; 128 of the runtime one
        # (a multiple of every channel block and chunk) on a 64x64 image.
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=1,
            cpg=caps.cpg or 128,
            kpg=caps.kpg or 128,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            pad_w=caps.pad_w,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == _FWD_WMMA and caps.KW != caps.KH and caps.stride > 1:
        # A 1-D strided filter: one row, 256 runtime channels, W a multiple
        # of the stride.
        return DirectConvProblem(
            N=1,
            H=1,
            W=64 * caps.stride,
            groups=1,
            cpg=256,
            kpg=256,
            KH=1,
            KW=caps.KW,
            PAD=0,
            pad_w=caps.pad_w,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == "direct_wgrad_tiled" and (knobs or {}).get("gpack"):
        # WIP: one group per wave, the group as wide as the wave tile.
        w = 16 * knobs["wave_k16"]
        return replace(probe_problem(caps, dtype, None, None), groups=32, cpg=w, kpg=w)
    if variant == "direct_wgrad_dw_cols":
        # The binary bakes C (knob ``channels``): one group per channel.
        return DirectConvProblem(
            N=1,
            H=64,
            W=_dw_cols_probe_width(caps, knobs["channels"], knobs["strip"]),
            groups=knobs["channels"],
            cpg=1,
            kpg=1,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == "direct_wgrad_dw_mfma" and knobs.get("unfold_n", 1) > 1:
        # Packed images: the narrowest image ``unfold_n`` of fit the tile.
        return DirectConvProblem(
            N=knobs["unfold_n"],
            H=64,
            W=_dw_mfma_probe_width(caps, knobs),
            groups=256,
            cpg=1,
            kpg=1,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == "direct_wgrad_gather" and (knobs or {}).get("grouped"):
        # Grouped, cpg == kpg baked, groups runtime: 32 groups.
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=32,
            cpg=caps.cpg,
            kpg=caps.cpg,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == "direct_wgrad_gather":
        # Dense, C baked, K runtime: a K wider than every block_k.
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=1,
            cpg=caps.cpg,
            kpg=96,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == "direct_dgrad_mfma_rtc":
        atom = 32 if knobs["fold_k32"] else 16
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=16,
            cpg=knobs["m_tiles"] * 16,
            kpg=knobs["k_atoms"] * atom,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == _GROUPED_HALO:
        # Runtime groups and channels: 64 channels per group are a multiple of
        # every chunk and channel tile at every merge degree, and 16 groups a
        # multiple of every degree.
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=16,
            cpg=64,
            kpg=64,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant == _DGRAD_SMALLC_MFMA:
        # Ungrouped small-C dgrad: dX channels baked, 128 dY channels (a
        # multiple of every ck), a 64x64 image.
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=1,
            cpg=caps.cpg,
            kpg=128,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if variant in (_DGRAD_PATCH, _DGRAD_SMALLC):
        # Ungrouped stems: dX channels baked, 64 dY channels, a 64x64 image
        # (whole patches for every patch size up to 16 but 14).
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=1,
            cpg=caps.cpg,
            kpg=64,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
        )
    if caps.cpg == 0 and variant == _FWD_RR_MFMA:
        # 384 output channels are a whole number of every K block (128, 96,
        # 64); 448 input channels are the odd_c rows' odd chunk count.
        channels = 448 if (knobs or {}).get("odd_c") else 384
        if (knobs or {}).get("one_c"):
            channels = 64
        if (knobs or {}).get("c_tail"):  # 7 / 8 chunks, the last one partial
            channels -= 56
        unf = (knobs or {}).get("unfold", False)
        return DirectConvProblem(
            N=64 if unf else 1,
            H=64,
            W=1 if unf else 64,
            groups=2 if (knobs or {}).get("grp") else 1,
            cpg=channels,
            kpg=768 if (knobs or {}).get("k4w") else 384,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
            pad_w=caps.pad_w,
        )
    if caps.cpg == 0 and variant == _FWD_ROWSTREAM_MFMA:
        # Row-streaming: C and K are the knobs' baked channel counts.
        kn = knobs or {}
        return DirectConvProblem(
            N=1,
            H=64,
            W=64,
            groups=1,
            cpg=kn.get("c", 64),
            kpg=kn.get("k", 64),
            KH=3,
            KW=3,
            PAD=1,
            stride=1,
            dtype=dtype,
        )
    if caps.cpg == 0 and variant == _FWD_TAP1D_MFMA:
        # 1-D tap-reuse: C follows the knobs' chunking (C == ck for the
        # single-chunk build, two chunks otherwise) and K one bk tile.
        kn = knobs or {}
        ck = kn.get("ck", 64)
        return DirectConvProblem(
            N=1,
            H=1,
            W=64,
            groups=1,
            cpg=ck if kn.get("one", False) else 2 * ck,
            kpg=kn.get("bk", 128),
            KH=1,
            KW=caps.KW,
            PAD=0,
            stride=1,
            dtype=dtype,
            dil_h=1,
            dil_w=caps.dil_w,
            pad_w=caps.pad_w,
        )
    if caps.cpg == 0:
        # The non-grouped kernel's split-C rows need a whole chunk per split:
        # 1024 channels cover the deepest split (16 x ck 64).
        channels = 1024 if variant == "direct_nongrouped" else 256
        if knobs and knobs.get("c_tail"):
            # A native-NCHW c_tail binary serves channel counts off every
            # chunk / tile (multiples of 8): 248.
            channels = 248
        if knobs and knobs.get("c_mask"):
            # A native-NCHW c_mask binary serves channel counts off every
            # multiple of 8 (even, so every wgrad epilogue takes it): 252.
            channels = 252
        groups = 1
        if knobs and knobs.get("grouped"):
            # A native-NCHW grouped binary serves groups > 1: 4 groups of 64
            # channels, 56 (c_tail: off every chunk / tile) or 4 (c_mask).
            groups = 4
            channels = 56 if knobs.get("c_tail") else 4 if knobs.get("c_mask") else 64
            if knobs.get("split_c", 1) > 1:
                # A whole chunk per split (grouped split_c: ck x split_c).
                channels = max(channels, knobs.get("ck", 32) * knobs["split_c"])
        kchannels = channels
        if knobs and knobs.get("tap_gemm"):
            # A tap-GEMM dgrad binary bakes C (the dX channels); K 64, or
            # K == ck for the column-group form (one chunk).
            channels = knobs["tap_gemm"]
            kchannels = (
                knobs.get("ck", 32) * knobs.get("tg_kchunks", 1)
                if knobs.get("tg_ng")
                else 64
            )
        return DirectConvProblem(
            N=1,
            H=64,
            W=_nchw_probe_width(variant, caps, bool(knobs and knobs.get("w_tail"))),
            groups=groups,
            cpg=channels,
            kpg=kchannels,
            KH=caps.KH,
            KW=caps.KW,
            PAD=caps.PAD,
            stride=caps.stride,
            dtype=dtype,
            dil_h=caps.dil_h,
            dil_w=caps.dil_w,
            pad_w=caps.pad_w,
        )
    n_images = 1
    if variant in ("direct_depthwise_spatial", _DW_SPATIAL_DGRAD):
        groups = 8
    elif variant == "direct_grouped_dgrad_fused":
        # Its rows share channel counts with the dense MFMA dgrad rows but
        # serve grouped problems: every block_groups must divide the probe,
        # and eight images give every tile height the row bands xcd_tiles
        # needs.
        groups = 64
        n_images = 8
    elif variant in ("direct_wgrad_small_c", "direct_wgrad_small_k"):
        groups = 1
    elif (caps.cpg, caps.kpg) in _DENSE_MFMA_DGRAD_CHANNELS:
        # Dense channel counts serve groups == 1: one group per block. Wider
        # blocks would only build kernels no problem with these counts can
        # launch (and some of them fail to compile).
        groups = 1
    else:
        groups = 256 if caps.cpg == 1 else 64
    return DirectConvProblem(
        N=n_images,
        H=64,
        W=64,
        groups=groups,
        cpg=caps.cpg,
        kpg=caps.kpg,
        KH=caps.KH,
        KW=caps.KW,
        PAD=caps.PAD,
        stride=caps.stride,
        dtype=dtype,
        dil_h=caps.dil_h,
        dil_w=caps.dil_w,
        pad_w=caps.pad_w,
    )


def _job(identity: KernelIdentity, caps: DirectCaps, knobs: dict) -> BuildJob:
    return BuildJob(
        identity=identity,
        direction=identity.direction,
        spec_kwargs=knobs,
        caps=dict(
            KH=caps.KH,
            PAD=caps.PAD,
            stride=caps.stride,
            cpg=caps.cpg,
            kpg=caps.kpg,
            dil_h=caps.dil_h,
            dil_w=caps.dil_w,
            **({"kw": caps.kw} if caps.kw else {}),
            **({"pad_w": caps.pad_w} if caps.pad_w >= 0 else {}),
        ),
    )


# Non-grouped atoms whose K is half the wide atom of the same tile; on an arch
# that emulates TF32 only the wide (K-32 / K-16) atoms exist, so these are
# zero-padded to them.
_NONGROUPED_NARROW_ATOMS = {"32x32x8": "32x32x16", "16x16x16": "16x16x32"}


def tf32_narrow_reason(variant: str, problem, knobs: dict, arch: str) -> Optional[str]:
    """Why a TF32 config is not worth building or timing, or ``None``.

    gfx950 has only the wide emulated TF32 atoms (16x16x32 / 32x32x16, eight
    fp32 per lane); a 16-channel K-atom (four per lane) is zero-padded to one,
    so it issues the same three bf16 MFMAs for half the work. Such a config is
    dropped -- but only where a wide config computes the same ``problem``;
    elsewhere the padded one is the only kernel and stays. Never drops
    anything for another dtype or on an arch with native TF32 (gfx942, where a
    narrow fragment is split exactly, not padded).
    """
    if getattr(problem, "dtype", None) != "tf32" or not tf32_is_emulated(arch):
        return None
    if variant == "direct_grouped":
        if not knobs.get("fold_k32") and problem.cpg % 32 == 0:
            return "tf32 K-16 atom zero-padded on an emulated arch; fold_k32 covers cpg"
        return None
    if variant in _MFMA_DGRAD:
        if knobs.get("fold_k32"):
            return None
        # The fprop pass reduces over kpg: the fold covers it when the grid
        # has the folded twin, kpg is a multiple of 32, its atom count
        # splits over the same waves_k and the twin fits its registers.
        twin = (
            knobs.get("waves_q", 1),
            knobs["waves_k"],
            knobs.get("runtime_k_loop", False),
            knobs.get("persistent_grid", False),
            True,
        )
        if twin not in dgrad_waves("tf32"):
            return None
        wide = dict(knobs, fold_k32=True)
        if variant == "direct_dgrad_mfma_rtc":
            if problem.kpg % 32 or problem.kpg // 32 not in dgrad_rtc_k_atoms(
                knobs["waves_k"], True
            ):
                return None
            wide["k_atoms"] = problem.kpg // 32
            if dgrad_rtc_spills(wide, problem.KH, problem.KW, arch, problem.dtype):
                return None
        if _mfma_knobs_reason(problem, wide, arch) is None:
            return "tf32 K-16 atom zero-padded on an emulated arch; fold_k32 covers kpg"
        return None
    if variant == "direct_nongrouped":
        if knobs.get("atom") in _NONGROUPED_NARROW_ATOMS and problem.cpg % 32 == 0:
            return (
                f"tf32 atom {knobs['atom']} zero-padded on an emulated arch; "
                f"{_NONGROUPED_NARROW_ATOMS[knobs['atom']]} covers C"
            )
        return None
    if variant == "direct_wgrad":
        # The wgrad MFMA K is the output-column axis: mfma_k=16 pads.
        if knobs.get("mfma_k", 32) < 32:
            return "tf32 mfma_k=16 zero-padded on an emulated arch; mfma_k=32 covers it"
    return None


def _pp_vmcnt_saturates(spec, arch: str) -> bool:
    """Whether the cache skips a row-pipelined (``pp``) wgrad spec on ``arch``:
    its row waits saturate vmcnt (deep ``pp_depth`` on gfx942, whose pp DMAs are
    four one-dword loads per 16-byte lane), so it would time as an unpipelined
    kernel. A cache-scope rule, not a kernel limit: the validator still accepts
    the spec, so a JIT sweep can try it."""
    if not getattr(spec, "pp", False):
        return False
    from kernels.common.conv_direct_nchw_wgrad_pp import pp_vmcnt_saturates

    return pp_vmcnt_saturates(spec, arch)


def _caps_jobs(
    arch: str,
    wave_size: int,
    variant: str,
    direction: str,
    caps: DirectCaps,
    dtype: str,
) -> Tuple[int, List[Tuple[str, BuildJob]]]:
    """Walk one (variant, capability) cell of the grid.

    Returns the raw candidate count and the valid ``(key, job)`` pairs in
    generator order; duplicates are resolved by the caller's ordered merge.
    The MFMA dgrad entries pull in their weight-transform helpers.
    """
    out: List[Tuple[str, BuildJob]] = []
    n_raw = 0
    rtc_dgrad = variant == "direct_dgrad_mfma_rtc"
    # The runtime-channel dgrad probe follows each knob's tile counts, the
    # small-C depthwise wgrad's its baked channel count, the depthwise MFMA
    # wgrad's its packed images (a narrow enough image), the rows-in-registers
    # forward's its chunk parity.
    knob_probe = rtc_dgrad or variant in (
        "direct_wgrad_dw_cols",
        "direct_wgrad_dw_mfma",
        # The native-NCHW w_tail / c_tail binaries take a W % 8 != 0 /
        # C, K % 32 != 0 probe.
        DIRECT_NCHW_FWD,
        DIRECT_NCHW_DGRAD,
        DIRECT_NCHW_DGRAD_FPROP,
        DIRECT_NCHW_WGRAD,
        _FWD_RR_MFMA,
        _FWD_TAP1D_MFMA,
        _FWD_ROWSTREAM_MFMA,
        _FWD_FLEX_MFMA,
        _DGRAD_FLEX_MFMA,
        "direct_wgrad_tiled",
        "direct_wgrad_gather",
    )
    probe = None if knob_probe else probe_problem(caps, dtype, variant)
    for knobs in _knob_grid(variant, arch, dtype, caps):
        n_raw += 1
        if knob_probe:
            probe = probe_problem(caps, dtype, variant, knobs)
        if rtc_dgrad and dgrad_rtc_spills(knobs, caps.KH, caps.KW, arch, dtype):
            continue
        if variant in _MFMA_DGRAD and _mfma_knobs_reason(probe, knobs, arch):
            continue
        if (
            variant == "direct_depthwise_dgrad_win"
            and not _dw_trimmed(variant, arch, caps)
            and _dw_win_policy_reason(caps, knobs, arch, wave_size)
        ):
            # (a trimmed cell's rows passed _dw_trim_policy_reason already)
            continue
        if variant == "direct_grouped_dgrad_fused" and _dgrad_fused_policy_reason(
            caps, knobs, arch, dtype
        ):
            continue
        if variant == "direct_depthwise_dgrad" and _dw_dgrad_packed_spills(
            caps, knobs, arch
        ):
            continue
        # The probe's channel counts are the binary's own when they are
        # baked; a runtime-channel binary is judged per problem in plan_for.
        if (
            caps.cpg
            and not rtc_dgrad
            and tf32_narrow_reason(variant, probe, knobs, arch)
        ):
            continue
        spec = make_spec(variant, probe, knobs, wave_size)
        if not validate_spec(variant, spec, arch)[0]:
            if not knobs.get("lds_epilogue"):
                continue
            # The block's dW tile does not fit the LDS epilogue: the same
            # tiling with the direct epilogue instead.
            knobs = dict(knobs, lds_epilogue=False)
            spec = make_spec(variant, probe, knobs, wave_size)
            if not validate_spec(variant, spec, arch)[0]:
                continue
        if variant in _HALO_VARIANTS and _nongrouped_spills(spec, arch):
            continue
        if variant == DIRECT_NCHW_WGRAD and _pp_vmcnt_saturates(spec, arch):
            continue
        if variant == "direct_depthwise" and _depthwise_stream_spills(spec):
            continue
        if variant == "direct_wgrad" and _wgrad_image_spills(spec):
            continue
        cell = [
            _job(
                _identity(
                    arch, wave_size, variant, f"direct_{direction}", caps, knobs, dtype
                ),
                caps,
                knobs,
            )
        ]
        if variant in _WGRAD_FOLDED:
            fold_knobs = direct_wgrad_fold_knobs(variant, caps.KH, caps.KW, caps.cpg)
            cell.append(
                _job(
                    _helper_identity(
                        arch, wave_size, _WGRAD_FOLD, caps, fold_knobs, dtype
                    ),
                    replace(caps, PAD=0, stride=0, cpg=0, kpg=0),
                    fold_knobs,
                )
            )
            if dtype in ("fp16", "bf16"):
                # WIP: the fold that writes the 16-bit dW itself
                fold16 = dict(fold_knobs, out=dtype)
                cell.append(
                    _job(
                        _helper_identity(
                            arch, wave_size, _WGRAD_FOLD, caps, fold16, dtype
                        ),
                        replace(caps, PAD=0, stride=0, cpg=0, kpg=0),
                        fold16,
                    )
                )
        if variant == _FWD_RR_MFMA:
            cell.append(
                _rr_wfmt_job(
                    arch,
                    wave_size,
                    dtype,
                    knobs.get("kw16", 4),
                    caps.KW,
                    4 if knobs.get("k4w") else 2,
                )
            )
        if (
            variant
            in (
                "direct_nongrouped",
                _FWD_FLEX_MFMA,
                _DGRAD_FLEX_MFMA,
                DIRECT_NCHW_FWD,
                DIRECT_NCHW_DGRAD_FPROP,
            )
            and knobs.get("split_c", 1) > 1
        ):
            cell.append(_split_reduce_job(arch, wave_size, knobs["split_c"], dtype))
        if variant == _DGRAD_FLEX_MFMA and not knobs.get("wt"):
            # WIP: its filter transpose (the tiled form of dgrad via forward's)
            tkn = {"tiled": True}
            cell.append(
                _job(
                    _helper_identity(
                        arch,
                        wave_size,
                        _TRANSPOSE_RTC,
                        dgrad_transpose_rtc_caps(caps),
                        tkn,
                        dtype,
                    ),
                    dgrad_transpose_rtc_caps(caps),
                    tkn,
                )
            )
        if variant == _FWD_FLEX_MFMA and caps.stride == 1:
            # WIP: the runtime-channel filter transpose of dgrad via forward
            # (direct_kernel_sweep.dgrad_via_fwd_plans) for this filter, per
            # element and tiled
            for tkn in ({}, {"tiled": True}):
                cell.append(
                    _job(
                        _helper_identity(
                            arch,
                            wave_size,
                            _TRANSPOSE_RTC,
                            dgrad_transpose_rtc_caps(caps),
                            tkn,
                            dtype,
                        ),
                        dgrad_transpose_rtc_caps(caps),
                        tkn,
                    )
                )
        if variant in _MFMA_DGRAD:
            for helper, helper_knobs, _, _ in direct_dgrad_weight_transforms(
                knobs, variant
            ):
                # _TRANSPOSE_RTC bakes the filter alone (dgrad_transpose_rtc_caps),
                # like its other two call sites above; the other transforms
                # (DIRECT_DGRAD_TRANSPOSE / DIRECT_DGRAD_REORGANIZE) keep the
                # row's real caps, which direct_job_for_identity restores from
                # the identity's zeroed padding and stride.
                helper_caps = (
                    dgrad_transpose_rtc_caps(caps) if helper == _TRANSPOSE_RTC else caps
                )
                cell.append(
                    _job(
                        _helper_identity(
                            arch, wave_size, helper, helper_caps, helper_knobs, dtype
                        ),
                        helper_caps,
                        helper_knobs,
                    )
                )
        if variant == "direct_wgrad_tiled" and knobs.get("slab"):
            for sl in WGRAD_SLAB_FOLD_SLICES:
                fid = wgrad_slab_fold_identity(arch, wave_size, dtype, sl, dtype)
                cell.append(_job(fid, _WGRAD_REDUCE_CAPS, json.loads(fid.knobs)))
        if variant in _WGRAD_TWO_STAGE and direct_wgrad_replicas(spec) > 1:
            reduce_id = wgrad_reduce_identity(
                arch, wave_size, direct_wgrad_replicas(spec), dtype
            )
            cell.append(
                _job(reduce_id, _WGRAD_REDUCE_CAPS, json.loads(reduce_id.knobs))
            )
        out.extend((job.identity.stable_hash(), job) for job in cell)
    return n_raw, out


def count_direct_jobs(
    directions: Sequence[str],
    arch: str,
    dtype: str = DIRECT_DTYPE,
    python_only: bool = False,
    layout: str = "NHWC",
) -> int:
    """Raw candidate count ``direct_kernel_sweep.enumerate_direct_jobs`` walks
    (the progress denominator): capabilities times tuning knobs, before
    validation. ``python_only`` as for :func:`direct_grid_variants`.

    ``layout`` picks the table (:func:`direct_capabilities`): ``"NHWC"``, the
    default, is :data:`DIRECT_CAPABILITIES`; ``"NCHW"`` the native-NCHW rows.
    """
    return sum(
        sum(1 for _ in _knob_grid(variant, arch, dtype, caps))
        for variant in direct_grid_variants(python_only, layout)
        for direction, caps_list in (direct_capabilities(layout)[variant],)
        if direction in directions
        for caps in caps_list
    )


def grid_caches_variant(variant: str, arch: str, dtype: str = DIRECT_DTYPE) -> bool:
    """Whether the direct-conv AOT grid has a valid job of ``variant`` for
    ``arch``: some capability of its layout's table (:func:`direct_capabilities`)
    with a tuning knob there that the variant's validator accepts.

    The grid and the validators are where each variant's arch scope lives
    (the depthwise wgrad one, for example, is the wave32 targets), so a test
    that should run wherever the cache ships a kernel asks this rather than
    keeping its own arch list. An arch rocke has no target for has no job.
    """
    from rocke.core.arch import ArchTarget

    try:
        wave_size = ArchTarget.from_gfx(arch).wave_size
    except KeyError:
        return False
    direction, caps_list = _capability_row(variant)
    return any(
        _caps_jobs(arch, wave_size, variant, direction, caps, dtype)[1]
        for caps in caps_list
    )


@dataclass(frozen=True)
class _DtypeOnly:
    """The only problem field a shape-independent helper's spec reads."""

    dtype: str


def direct_kernel_for_job(job: BuildJob, arch: str, dtype: str):
    """Build one direct job's kernel IR. Returns ``(kernel, meta)``.

    Compilation, deduplication and incremental rebuilds are
    :func:`compile_jobs`'s; this only decides what the kernel is.
    """
    if dtype not in DIRECT_DTYPES:
        raise ValueError(f"direct conv builds {DIRECT_DTYPES}, not {dtype!r}")
    caps = DirectCaps(**job.caps)
    variant = job.identity.algorithm
    if variant in (_SPLIT_REDUCE, _RR_WFMT, DIRECT_WGRAD_WS_REDUCE):
        spec = make_spec(variant, _DtypeOnly(dtype), job.spec_kwargs)
        return _build_kernel(variant, spec, arch), {}
    probe = probe_problem(caps, dtype, variant, job.spec_kwargs)
    spec = make_spec(variant, probe, job.spec_kwargs, job.identity.wave_size)
    ok, why = validate_spec(variant, spec, arch)
    if not ok:
        raise ValueError(why)
    # The wave size the binary is built at, for every spec that takes the
    # target's: the run side checks it against the identity before it derives
    # a launch geometry from it (direct_entry_wave_reason).
    meta = (
        {"spec_wave_size": spec.wave_size}
        if direct_spec_takes_target_wave(variant, job.spec_kwargs)
        else {}
    )
    return _build_kernel(variant, spec, arch), meta


def direct_job_for_identity(identity: KernelIdentity) -> BuildJob:
    """The job ``--compile-all`` builds the direct identity ``identity`` from.

    A direct identity carries its capabilities and knobs verbatim, so the job
    is read straight off it -- and then checked: the identity those caps and
    knobs produce has to equal ``identity``, or the grid cannot build it (a
    non-square filter, say) and ``LookupError`` is raised.
    """
    if not identity.is_direct:
        raise LookupError(f"not a direct conv identity: {identity.algorithm}")
    if identity.dtype_a not in DIRECT_DTYPES:
        raise LookupError(
            f"direct conv builds {DIRECT_DTYPES}, not {identity.dtype_a!r}"
        )
    caps = _caps_of(identity)
    knobs = json.loads(identity.knobs) if identity.knobs else {}
    if identity.direction == _FWD_HELPER and identity.algorithm == _RR_WFMT:
        kw16 = knobs.get("kw16", 4)
        fw, nwk = knobs.get("fw", 3), knobs.get("nwk", 2)
        dg = knobs.get("dg", False)
        t8 = knobs.get("t8", False)
        rebuilt = rr_wfmt_identity(
            identity.arch, identity.wave_size, identity.dtype_a, kw16, fw, nwk, dg, t8
        )
        if replace(rebuilt, llvm_flavor=identity.llvm_flavor) != identity:
            raise LookupError(
                f"the direct grid cannot build this identity: {identity.label()}"
            )
        return _job(identity, _NO_CAPS, _rr_wfmt_knobs(kw16, fw, nwk, dg, t8))
    if identity.direction == _FWD_HELPER:
        split_c = knobs.get("split_c")
        rebuilt = (
            _split_reduce_identity(
                identity.arch, identity.wave_size, split_c, identity.dtype_a
            )
            if identity.algorithm == _SPLIT_REDUCE and isinstance(split_c, int)
            else None
        )
        if (
            rebuilt is None
            or replace(rebuilt, llvm_flavor=identity.llvm_flavor) != identity
        ):
            raise LookupError(
                f"the direct grid cannot build this identity: {identity.label()}"
            )
        return _job(identity, _NO_CAPS, {"split_c": split_c})
    if identity.direction in ("direct_dgrad_helper", "direct_wgrad_helper"):
        rebuilt = _helper_identity(
            identity.arch,
            identity.wave_size,
            identity.algorithm,
            caps,
            knobs,
            identity.dtype_a,
        )
    else:
        rebuilt = _identity(
            identity.arch,
            identity.wave_size,
            identity.algorithm,
            identity.direction,
            caps,
            knobs,
            identity.dtype_a,
        )
    rebuilt = replace(rebuilt, llvm_flavor=identity.llvm_flavor)
    if (caps.kw or caps.pad_w >= 0) and identity.algorithm not in PER_AXIS_PAD_VARIANTS:
        # Only the PER_AXIS_PAD_VARIANTS rows carry a non-square filter or a
        # per-axis padding; the spec validation below still checks those.
        raise LookupError(
            f"the direct grid cannot build this identity: "
            f"{caps.KH}x{caps.KW} filter, padding {caps.PAD}x{caps.PAD_W}"
        )
    if rebuilt != identity:
        want, got = identity.to_dict(), rebuilt.to_dict()
        diff = {k: want[k] for k in want if want[k] != got[k]}
        raise LookupError(f"the direct grid cannot build this identity: {diff}")
    if identity.direction not in ("direct_dgrad_helper", "direct_wgrad_helper"):
        # The fields can be consistent and still name a kernel no variant
        # computes (a dilated grouped kernel, say): ask the kernel's validator.
        variant = identity.algorithm
        probe = probe_problem(caps, identity.dtype_a, variant, knobs)
        spec = make_spec(variant, probe, knobs, identity.wave_size)
        ok, why = validate_spec(variant, spec, identity.arch)
        if not ok:
            raise LookupError(f"the direct grid cannot build this identity: {why}")
    if (
        identity.direction == "direct_dgrad_helper"
        and identity.algorithm != _TRANSPOSE_RTC
    ):
        # A helper's identity zeroes the padding and stride (its code does
        # not read them), but the grid builds it with the capabilities of the
        # MFMA dgrad row that pulled it in -- the one row, baked or runtime
        # channels (cpg == kpg == 0), with its filter and channel counts.
        # The dgrad-via-forward transpose (_TRANSPOSE_RTC) bakes the filter
        # alone, with no matching MFMA dgrad row, so its caps stay zeroed.
        caps = next(
            (
                row
                for variant in _MFMA_DGRAD
                for row in DIRECT_CAPABILITIES[variant][1]
                if (row.KH, row.cpg, row.kpg) == (caps.KH, caps.cpg, caps.kpg)
            ),
            caps,
        )
    return _job(identity, caps, knobs)
