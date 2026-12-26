#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_dgrad_ext_emit.py -- Python reference emitter for the
# direct dgrad parity family that the AOT dgrad kernels added after
# conv_direct_grouped extend. Selects one config by argv[1], builds the kernel
# and prints _native_lower(arch=<cfg arch>) so it can be byte-compared with the
# C emitter conv_direct_dgrad_ext_emit.c.
#
# Indices 0..10: DirectDepthwiseDgradWindowedSpec, VALU and dot2 forms
# (10 is gfx942; 6 -- dot2 on gfx942 -- both engines reject).
# Indices 11..19: the Toeplitz MFMA form (15 -- gfx942 -- and 17 -- groups % 8
# != 0 -- both reject; 19, block_h = 0, both reject).
# Indices 20..29: the 4c dgrad kernel (DirectConv4cSpec on the transposed
# problem): 20..23 fused weights, gathered (20, 21 = gfx942) or LDS-staged
# with transpose reads (22, 23 = 1x1 with a partial staging pass); 24..27 the
# row-staged runtime row stream (stage_rows: odd W, 1x1 with a partial
# row-staging pass, two q waves x two channel waves, H = 1); 28 LDS weights on
# gfx942 and 29 a 5x5 filter (more than DCONV4C_MAX_TAPS taps) both reject.
# Indices 30..44: the generic DirectConvSpec (build_direct_conv): the
# fused-weight dgrad knobs (30..32: gathered, LDS-staged with the waves-per-EU
# hint, plain preload; each with the row guard), the row-stream knobs (33..38:
# prefetch, LDS-only barrier, XCD tiles, LDS pad, staged output, split M,
# row exit, 5x5 and 1x1, gfx942), three rejects (39: LDS-staged weights and
# 40: xcd_tiles on gfx942, 44: waves_m = 2 with kpg = 16) and develop's forms
# (41: persistent grid with the runtime K loop, 42: waves_q = waves_k = 2,
# 43: runtime channels).
# Indices 45..49: the MFMA form with fwd (the rotated filter; 48, fwd
# without mfma, both reject; 49, a 9x9 depthwise filter).
# Indices 50..58: its grouped forward form (cpg = kpg = 8 / 16 / 32; 52, the
# grouped dgrad without fwd; 55, a block narrower than a group, both reject);
# 56..58 the forward form at stride 2 (58, an odd block_h, both reject). Indices
# 59..61: the non-power-of-two group sizes cpg 24 and cpg 56 (stride 1) and
# cpg 64 (stride 2).
# Indices 62..72: the Toeplitz WMMA form of DirectDepthwiseDgradWindowedSpec
# (mfma=True at wave_size 32, gfx1250): 5x5 and 7x7, 1 / 4 / 8 waves, the tall
# 28- and 32-row tiles and shorter ones, every w_fold, fp16 and bf16, and a
# 3x3 single pass; 68 (9x9: the fragments exceed the VGPR cap), 69 (wave32
# on gfx950) and 70 (wave64 on gfx1250) reject; 71 is the depthwise fwd at
# stride 1 (the gfx1250 depthwise forward's kernel) and 72 (fwd at stride 2,
# a wave64 mode) rejects.
# Indices 73..88: the fp32-storage configs (see _F32_CFG_BASE).
# Indices 89..120: the later windowed knobs (see _WIN_EXT_CFG_BASE); 105..112
# and 119..120 both reject; 113..118 the LDS-DMA copies (dma, wdma).
from _emit_common import run_emit
from kernels.common.conv_direct_grouped import (
    DirectConv4cSpec,
    DirectConvProblem,
    DirectConvSpec,
    DirectDepthwiseDgradWindowedSpec,
    build_direct_conv,
    build_direct_conv_4c,
    build_direct_depthwise_dgrad_windowed,
)

# (N, H, W, groups, KH, KW, PAD, dtype, arch, knobs)
_WIN_CFGS = (
    # 7x7, scalar f32 FMA path; the tile covers the image.
    (2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", dict(block_w=7, block_h=14)),
    # 7x7 with fdot2 tap pairing (odd KW pads a zero weight).
    (2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", dict(block_w=7, block_h=14, dot2=True)),
    # ch_per_lane=2 (dword loads/stores, packed f32 FMA).
    (
        2,
        12,
        12,
        128,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(block_w=6, block_waves=2, ch_per_lane=2, block_h=12),
    ),
    # Ragged row tiles (block_h=4, H=13) re-read the halo.
    (2, 13, 13, 64, 5, 5, 2, "fp16", "gfx950", dict(block_w=5, block_h=4)),
    # Even row tiles + dot2, W=13 not a multiple of block_w.
    (1, 8, 13, 40, 3, 3, 1, "bf16", "gfx950", dict(block_w=4, block_h=4, dot2=True)),
    # Even KW=4 with dot2 (no zero pad).
    (2, 9, 9, 72, 4, 4, 1, "fp16", "gfx950", dict(block_w=8, block_h=9, dot2=True)),
    # dot2 on gfx942: both engines reject.
    (2, 8, 8, 64, 3, 3, 1, "bf16", "gfx942", dict(block_w=4, block_h=8, dot2=True)),
    # ch_per_lane=4 (dwordx2) bf16, a tile taller than the image.
    (
        2,
        7,
        7,
        128,
        3,
        3,
        1,
        "bf16",
        "gfx950",
        dict(block_w=4, ch_per_lane=4, block_h=8),
    ),
    # KW=1 with dot2 (tail pair only, no full pairs).
    (2, 9, 11, 96, 3, 1, 1, "fp16", "gfx950", dict(block_w=5, block_h=9, dot2=True)),
    # Non-square 3x5 fp16 dot2 with ragged row tiles.
    (
        1,
        13,
        10,
        72,
        3,
        5,
        2,
        "fp16",
        "gfx950",
        dict(block_w=10, block_waves=2, block_h=5, dot2=True),
    ),
    # The VALU form on gfx942.
    (2, 9, 9, 64, 5, 5, 2, "fp16", "gfx942", dict(block_w=8, block_waves=4, block_h=7)),
    # Toeplitz MFMA form: odd N under w_fold 2 (empty second image of the last
    # tile).
    (
        3,
        14,
        14,
        64,
        7,
        7,
        3,
        "bf16",
        "gfx950",
        dict(mfma=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14),
    ),
    # Ragged row tiles + 2 W tiles + a partial channel block, w_fold 1.
    (
        2,
        13,
        37,
        40,
        5,
        5,
        2,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=4, w_fold=1, prefetch_rows=1, block_h=4),
    ),
    # 9x9, w_fold 4, three rows in flight.
    (
        2,
        10,
        11,
        16,
        9,
        9,
        4,
        "bf16",
        "gfx950",
        dict(mfma=True, block_waves=2, w_fold=4, prefetch_rows=3, block_h=5),
    ),
    # 11x11 ragged tiles (3 passes per filter row).
    (
        1,
        13,
        13,
        64,
        11,
        11,
        5,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=4),
    ),
    # gfx942: both engines reject.
    (
        2,
        14,
        14,
        64,
        7,
        7,
        3,
        "bf16",
        "gfx942",
        dict(mfma=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14),
    ),
    # 3x3 pad 0 (single pass), one wave.
    (
        1,
        9,
        12,
        8,
        3,
        3,
        0,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=1, w_fold=2, prefetch_rows=1, block_h=9),
    ),
    # groups % 8 != 0: both engines reject.
    (
        2,
        14,
        14,
        12,
        7,
        7,
        3,
        "bf16",
        "gfx950",
        dict(mfma=True, block_waves=1, w_fold=2, prefetch_rows=2, block_h=14),
    ),
    # Non-square 7x5.
    (
        2,
        11,
        15,
        32,
        7,
        5,
        2,
        "bf16",
        "gfx950",
        dict(mfma=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=12),
    ),
    # block_h = 0 (whole image): the image height is a kernarg, both reject.
    (2, 8, 8, 64, 3, 3, 1, "fp16", "gfx950", dict(block_w=8, block_h=0)),
)


# 4c dgrad configs from index _FOURC_CFG_BASE:
# (N, H, W, groups, KH, dtype, arch, block_q, block_groups, lds, stage_rows)
_FOURC_CFG_BASE = len(_WIN_CFGS)
_FOURC_CFGS = (
    (2, 13, 13, 32, 3, "bf16", "gfx950", 4, 16, False, False),
    (1, 8, 8, 16, 3, "fp16", "gfx942", 8, 16, False, False),
    (2, 15, 15, 32, 3, "bf16", "gfx950", 16, 32, True, False),
    (1, 7, 9, 64, 1, "fp16", "gfx950", 4, 64, True, False),
    (2, 13, 13, 32, 3, "bf16", "gfx950", 4, 16, True, True),
    (1, 7, 9, 64, 1, "fp16", "gfx950", 4, 64, True, True),
    (2, 9, 21, 64, 3, "bf16", "gfx950", 8, 32, True, True),
    (1, 1, 6, 16, 3, "fp16", "gfx950", 4, 16, True, True),
    (2, 13, 13, 32, 3, "bf16", "gfx942", 4, 16, True, False),
    (1, 8, 8, 16, 5, "fp16", "gfx950", 4, 16, False, False),
)


def _fourc_spec(idx: int, cfgs=_FOURC_CFGS):
    N, H, W, G, KH, dtype, arch, bq, bg, lds, sr = cfgs[idx]
    problem = DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=G,
        cpg=4,
        kpg=4,
        KH=KH,
        KW=KH,
        PAD=(KH - 1) // 2,
        stride=1,
        dtype=dtype,
    )
    spec = DirectConv4cSpec(
        problem=problem,
        name="direct_conv_4c_dgrad",
        block_q=bq,
        block_groups=bg,
        dgrad_fused_weights=True,
        dgrad_weights_lds=lds,
        stage_rows=sr,
        waves_q=bq // 4 if sr else 1,
    )
    return spec, arch


# Generic DirectConvSpec configs from index _GENERIC_CFG_BASE:
# (N, H, W, groups, cpg, kpg, K, dtype, arch, knobs); square K x K filter with
# "same" padding, stride 1.
_GENERIC_CFG_BASE = _FOURC_CFG_BASE + len(_FOURC_CFGS)
_FW = {"dgrad_fused_weights": True}
_FWL = {"dgrad_fused_weights": True, "dgrad_weights_lds": True}
_STREAM = {"prefetch_rows": 2, "lds_only_sync": True, "xcd_tiles": True}
_GENERIC_CFGS = (
    (2, 9, 17, 8, 16, 16, 3, "bf16", "gfx950", {"block_groups": 2, "row_guard": True, **_FW}),
    (2, 9, 17, 8, 16, 16, 3, "fp16", "gfx950", {"block_groups": 2, "waves_per_eu": 4, "row_guard": True, **_FWL}),
    (2, 9, 17, 4, 12, 20, 3, "fp16", "gfx950", {"block_groups": 2, "double_buffer": False, "preload_weights": True, "row_guard": True}),
    (9, 10, 13, 32, 16, 16, 3, "bf16", "gfx950", {"block_groups": 2, "waves_per_eu": 4, "lds_pad": 8, "stage_out": True, "row_guard": True, **_FWL, **_STREAM}),
    (8, 11, 19, 32, 16, 16, 3, "fp16", "gfx950", {"block_q": 32, "block_groups": 2, "block_h": 8, "lds_pad": 8, "row_guard": True, "row_exit": True, **_FWL, **_STREAM}),
    (8, 7, 14, 16, 32, 32, 3, "bf16", "gfx950", {"block_groups": 1, "fold_k32": True, "waves_m": 2, "lds_pad": 8, "stage_out": True, **_FWL, **_STREAM}),
    (2, 9, 14, 8, 8, 32, 5, "fp16", "gfx950", {"block_groups": 1, "block_h": 4, "prefetch_rows": 3, "lds_only_sync": True, "waves_m": 2, "stage_out": True, "row_guard": True, **_FW}),
    (2, 6, 21, 8, 20, 8, 1, "bf16", "gfx950", {"block_groups": 4, "block_h": 32, "row_guard": True, "row_exit": True, **_FW}),
    (2, 9, 17, 8, 16, 16, 3, "fp16", "gfx942", {"block_groups": 2, "block_h": 4, "prefetch_rows": 2, "lds_only_sync": True, "lds_pad": 8, "row_guard": True, **_FW}),
    (2, 9, 17, 8, 16, 16, 3, "bf16", "gfx942", {"block_groups": 2, **_FWL}),
    (9, 9, 17, 8, 16, 16, 3, "bf16", "gfx942", {"block_groups": 2, "xcd_tiles": True, **_FW}),
    (2, 9, 17, 4, 16, 16, 3, "fp16", "gfx950", {"block_groups": 1, "block_h": 4, "persistent_grid": True, "runtime_k_loop": True, "persistent_rounds": 8}),
    (2, 9, 17, 4, 32, 16, 3, "bf16", "gfx950", {"block_q": 32, "block_groups": 1, "waves_q": 2, "waves_k": 2}),
    (2, 9, 17, 4, 24, 24, 3, "fp16", "gfx950", {"block_groups": 1, "block_h": 8, "runtime_channels": True, "k_atoms": 2, "m_tiles": 2}),
    (2, 9, 17, 8, 16, 16, 3, "bf16", "gfx950", {"block_groups": 2, "waves_m": 2, **_FW}),
)  # fmt: skip


def _generic_spec(idx: int, cfgs=_GENERIC_CFGS):
    N, H, W, G, cpg, kpg, K, dtype, arch, knobs = cfgs[idx]
    problem = DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=G,
        cpg=cpg,
        kpg=kpg,
        KH=K,
        KW=K,
        PAD=(K - 1) // 2,
        stride=1,
        dtype=dtype,
    )
    return DirectConvSpec(problem=problem, **knobs), arch


# The Toeplitz MFMA form with ``fwd`` (the rotated filter: the stride-1
# depthwise forward pass over the transposed problem), after the generic
# configs. 45: odd N under w_fold 2; 46: ragged rows, 2 W tiles and a partial
# channel block; 47: 3x3, w_fold 4 with three rows in flight; 48: ``fwd``
# without ``mfma`` -- both engines reject.
_WIN_FWD_CFG_BASE = _GENERIC_CFG_BASE + len(_GENERIC_CFGS)
_WIN_FWD_CFGS = (
    (
        3,
        14,
        14,
        64,
        7,
        7,
        3,
        "bf16",
        "gfx950",
        dict(mfma=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14),
    ),
    (
        2,
        13,
        37,
        40,
        5,
        5,
        2,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=4, w_fold=1, prefetch_rows=1, block_h=4),
    ),
    (
        1,
        13,
        13,
        64,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=8, w_fold=4, prefetch_rows=3, block_h=4),
    ),
    (2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", dict(block_w=7, block_h=14)),
    # 49: 9x9 depthwise (stride-1, "same" padding keeps the transposed
    # problem identical to the forward one).
    (
        2,
        17,
        19,
        32,
        9,
        9,
        4,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=8),
    ),
)


# The grouped forward form (cpg = kpg, fwd, MFMA; ``_cpg`` defaults to 8):
# 50 3x3 fp16 with a partial channel block, 51 7x7 bf16 under w_fold 2; 52
# cpg = 8 without fwd -- both engines reject. G counts groups.
_WIN_G8_CFG_BASE = _WIN_FWD_CFG_BASE + len(_WIN_FWD_CFGS)
_WIN_G8_CFGS = (
    (
        2,
        13,
        21,
        10,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(mfma=True, fwd=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=8),
    ),
    (
        3,
        14,
        14,
        8,
        7,
        7,
        3,
        "bf16",
        "gfx950",
        dict(mfma=True, fwd=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14),
    ),
    (
        2,
        13,
        21,
        16,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(mfma=True, block_waves=4, w_fold=1, prefetch_rows=1, block_h=8),
    ),
    # 53: cpg 16 (two input chunks per wave); 54: cpg 32 bf16; 55: cpg 16 in
    # a block of 8 channels -- both reject.
    (
        2,
        13,
        21,
        6,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=16,
            mfma=True,
            fwd=True,
            block_waves=4,
            w_fold=2,
            prefetch_rows=2,
            block_h=8,
        ),
    ),
    (
        2,
        9,
        11,
        4,
        3,
        3,
        1,
        "bf16",
        "gfx950",
        dict(
            _cpg=32,
            mfma=True,
            fwd=True,
            block_waves=8,
            w_fold=1,
            prefetch_rows=2,
            block_h=9,
        ),
    ),
    (
        2,
        13,
        21,
        6,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=16,
            mfma=True,
            fwd=True,
            block_waves=1,
            w_fold=1,
            prefetch_rows=1,
            block_h=8,
        ),
    ),
    # 56: depthwise stride 2 (the stride-1 grid of the output, every second
    # row and column kept); 57: cpg 16 stride 2, bf16, w_fold 2; 58: stride 2
    # with an odd block_h -- both reject.
    (
        2,
        14,
        22,
        64,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=1,
            mfma=True,
            fwd=True,
            out_stride=2,
            block_waves=8,
            w_fold=1,
            prefetch_rows=2,
            block_h=8,
        ),
    ),
    (
        2,
        10,
        12,
        6,
        3,
        3,
        1,
        "bf16",
        "gfx950",
        dict(
            _cpg=16,
            mfma=True,
            fwd=True,
            out_stride=2,
            block_waves=4,
            w_fold=2,
            prefetch_rows=2,
            block_h=4,
        ),
    ),
    (
        2,
        14,
        22,
        64,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=1,
            mfma=True,
            fwd=True,
            out_stride=2,
            block_waves=8,
            w_fold=1,
            prefetch_rows=2,
            block_h=7,
        ),
    ),
    # 59: cpg 24 (not a power of two) at stride 1; 60: cpg 56 (not a power of
    # two) at stride 1; 61: cpg 64 (the DW_WIN_MAX_GROUP_CH cap) at stride 2.
    (
        2,
        12,
        14,
        3,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=24,
            mfma=True,
            fwd=True,
            block_waves=3,
            w_fold=2,
            prefetch_rows=2,
            block_h=12,
        ),
    ),
    (
        2,
        10,
        13,
        2,
        3,
        3,
        1,
        "bf16",
        "gfx950",
        dict(
            _cpg=56,
            mfma=True,
            fwd=True,
            block_waves=7,
            w_fold=1,
            prefetch_rows=2,
            block_h=4,
        ),
    ),
    (
        2,
        12,
        12,
        2,
        3,
        3,
        1,
        "fp16",
        "gfx950",
        dict(
            _cpg=64,
            mfma=True,
            fwd=True,
            out_stride=2,
            block_waves=8,
            w_fold=2,
            prefetch_rows=2,
            block_h=8,
        ),
    ),
)


# Toeplitz WMMA configs from index _WMMA_WIN_CFG_BASE, in the _WIN_CFGS
# columns (the knobs carry the wave size).
_WMMA_WIN_CFG_BASE = _WIN_G8_CFG_BASE + len(_WIN_G8_CFGS)
_W32 = dict(mfma=True, wave_size=32)
_WMMA_WIN_CFGS = (
    # 7x7, 28-row tiles over 30 rows (a ragged second tile), 8 waves.
    (2, 30, 33, 64, 7, 7, 3, "bf16", "gfx1250", dict(block_waves=8, w_fold=1, prefetch_rows=2, block_h=28, **_W32)),
    # 7x7, 32-row tiles, w_fold 2 with odd N, 4 waves.
    (3, 32, 20, 32, 7, 7, 3, "fp16", "gfx1250", dict(block_waves=4, w_fold=2, prefetch_rows=2, block_h=32, **_W32)),
    # 5x5, w_fold 4, a partial channel block (40 groups over 32 channels).
    (5, 13, 9, 40, 5, 5, 2, "bf16", "gfx1250", dict(block_waves=4, w_fold=4, prefetch_rows=2, block_h=8, **_W32)),
    # 5x5, 8 waves, one row in flight.
    (2, 14, 14, 64, 5, 5, 2, "fp16", "gfx1250", dict(block_waves=8, w_fold=2, prefetch_rows=1, block_h=14, **_W32)),
    # 7x7, short ragged row tiles.
    (1, 13, 13, 64, 7, 7, 3, "fp16", "gfx1250", dict(block_waves=8, w_fold=2, prefetch_rows=2, block_h=4, **_W32)),
    # 3x3 PAD 0 (single pass), one wave.
    (1, 9, 12, 8, 3, 3, 0, "bf16", "gfx1250", dict(block_waves=1, w_fold=2, prefetch_rows=1, block_h=9, **_W32)),
    # 9x9: the wave32 fragments exceed the VGPR cap, both engines reject.
    (2, 10, 11, 16, 9, 9, 4, "bf16", "gfx1250", dict(block_waves=2, w_fold=4, prefetch_rows=1, block_h=5, **_W32)),
    # wave32 on gfx950: both engines reject.
    (2, 14, 14, 64, 7, 7, 3, "bf16", "gfx950", dict(block_waves=8, w_fold=2, prefetch_rows=2, block_h=14, **_W32)),
    # wave64 (the MFMA form) on gfx1250: both engines reject.
    (2, 14, 14, 64, 7, 7, 3, "bf16", "gfx1250", dict(mfma=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14)),
    # fwd (the rotated filter) at stride 1: the depthwise forward on the
    # WMMA; at stride 2 (a wave64 mode) both engines reject.
    (2, 14, 14, 64, 3, 3, 1, "fp16", "gfx1250", dict(fwd=True, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14, **_W32)),
    (2, 14, 14, 64, 3, 3, 1, "bf16", "gfx1250", dict(fwd=True, out_stride=2, block_waves=8, w_fold=2, prefetch_rows=2, block_h=14, **_W32)),
)  # fmt: skip


# fp32-storage configs (dtype "fp32" / "tf32") from index _F32_CFG_BASE, after
# the Toeplitz WMMA ones: the generic DirectConvSpec's row-stream knobs on both
# arches and dtypes (prefetch, LDS-only barrier, XCD tiles, LDS pad, staged
# output, row exit, 5x5 and 1x1), then the fused-weights forms both engines
# reject for fp32 storage (gathered and LDS-staged), then the fp32 weight
# preload (plain, with waves_m and staged output, and fold_k32 on gfx942),
# then two specs both reject only at fp32 storage width (the preload's VGPRs
# and the staged-output LDS footprint), then the 4c dgrad form both reject (no
# 4x4 TF32 / fp32 atom). The rows are in the _GENERIC_CFGS / _FOURC_CFGS
# columns.
_F32_CFG_BASE = _WMMA_WIN_CFG_BASE + len(_WMMA_WIN_CFGS)
_F32_GENERIC_CFGS = (
    (8, 11, 19, 32, 16, 16, 3, "tf32", "gfx950", {"block_q": 32, "block_groups": 2, "block_h": 8, "lds_pad": 8, "row_exit": True, **_STREAM}),
    (8, 11, 19, 32, 16, 16, 3, "fp32", "gfx950", {"block_q": 32, "block_groups": 2, "block_h": 8, "lds_pad": 8, "row_exit": True, **_STREAM}),
    (2, 9, 14, 8, 8, 32, 5, "fp32", "gfx942", {"block_groups": 1, "block_h": 4, "prefetch_rows": 3, "lds_only_sync": True}),
    (2, 9, 14, 8, 8, 32, 5, "tf32", "gfx942", {"block_groups": 1, "block_h": 4, "prefetch_rows": 3, "lds_only_sync": True}),
    (9, 10, 13, 32, 16, 16, 3, "tf32", "gfx942", {"block_groups": 2, "stage_out": True, "lds_pad": 8}),
    (2, 6, 21, 8, 20, 8, 1, "tf32", "gfx950", {"block_groups": 4, "block_h": 32, "row_exit": True}),
    (2, 6, 21, 8, 20, 8, 1, "fp32", "gfx942", {"block_groups": 4, "block_h": 32, "row_exit": True}),
    (2, 9, 17, 8, 16, 16, 3, "tf32", "gfx942", {"block_groups": 2, **_FW}),
    (2, 9, 17, 8, 16, 16, 3, "fp32", "gfx950", {"block_groups": 2, **_FWL}),
    (2, 9, 17, 8, 16, 32, 3, "fp32", "gfx942", {"block_groups": 2, "preload_weights": True, "row_guard": True}),
    (2, 9, 14, 8, 16, 32, 3, "tf32", "gfx950", {"block_groups": 1, "block_h": 4, "preload_weights": True, "waves_m": 2, "stage_out": True, "lds_pad": 8, "prefetch_rows": 2, "lds_only_sync": True}),
    (8, 7, 14, 16, 32, 32, 3, "tf32", "gfx942", {"block_groups": 1, "fold_k32": True, "preload_weights": True, "waves_m": 2, "stage_out": True}),
    (2, 9, 17, 4, 32, 32, 3, "fp32", "gfx950", {"block_groups": 1, "preload_weights": True}),
    (2, 9, 17, 8, 64, 64, 3, "fp32", "gfx942", {"block_q": 64, "block_groups": 2, "double_buffer": False, "stage_out": True}),
)  # fmt: skip
_F32_FOURC_CFGS = (
    (1, 8, 8, 16, 3, "fp32", "gfx942", 8, 16, False, False),
    (2, 13, 13, 32, 3, "tf32", "gfx950", 4, 16, True, False),
)


def _f32_spec(idx: int):
    """Config ``_F32_CFG_BASE + idx``, or None past the last one."""
    if idx < len(_F32_GENERIC_CFGS):
        return _generic_spec(idx, _F32_GENERIC_CFGS)
    idx -= len(_F32_GENERIC_CFGS)
    if idx < len(_F32_FOURC_CFGS):
        return _fourc_spec(idx, _F32_FOURC_CFGS)
    return None


# The windowed knobs added after the grouped forward form, from index
# _WIN_EXT_CFG_BASE, after the fp32-storage ones: the grouped dgrad (cpg 8,
# 16, 32), the forward packing of cpg 2 / 4 groups into one 8-channel chunk,
# the dense channel form (fwd and dgrad, cpg 32 / 64), the swizzled LDS
# staging (lds_swz) and the XCD tile order (xcd_tiles) over the depthwise,
# grouped and dense forms and every w_fold, 16-wave blocks, and the stride-2
# dgrad over the zero-upsampled dY (depthwise, grouped, dense); then the specs
# both engines reject: an odd block_h at stride 2, stride 2 with fwd, a cpg 2
# dgrad, dense with cpg 16, xcd_tiles on gfx942, lds_swz without mfma,
# lds_swz at wave32 and dense without mfma. Then the dense lds_swz form with
# the LDS-DMA copies (dma, wdma): the forward and the dgrad at cpg 32 / 64 and
# dma alone; and two more rejects: dma without dense, wdma without dma.
_WIN_EXT_CFG_BASE = _F32_CFG_BASE + len(_F32_GENERIC_CFGS) + len(_F32_FOURC_CFGS)
_MF = dict(mfma=True)
# (N, H, W, groups, cpg, stride, KH, KW, PAD, dtype, arch, knobs)
_WIN_EXT_CFGS = (
    (2, 13, 21, 6, 8, 1, 3, 3, 1, "fp16", "gfx950", dict(block_waves=4, w_fold=2, prefetch_rows=2, block_h=8, **_MF)),
    (2, 11, 13, 5, 16, 1, 5, 5, 2, "bf16", "gfx950", dict(block_waves=8, w_fold=1, prefetch_rows=1, block_h=6, **_MF)),
    (3, 12, 17, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", dict(block_waves=8, w_fold=2, prefetch_rows=2, block_h=6, lds_swz=True, xcd_tiles=True, **_MF)),
    (2, 12, 14, 16, 2, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=8, **_MF)),
    (2, 12, 14, 10, 4, 1, 3, 3, 1, "bf16", "gfx950", dict(fwd=True, out_stride=2, block_waves=2, w_fold=1, prefetch_rows=2, block_h=8, **_MF)),
    (2, 9, 19, 3, 32, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, dense=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=4, **_MF)),
    (3, 10, 11, 2, 64, 1, 3, 3, 1, "bf16", "gfx950", dict(dense=True, block_waves=4, w_fold=2, prefetch_rows=1, block_h=6, **_MF)),
    (2, 9, 19, 3, 32, 1, 3, 3, 1, "bf16", "gfx950", dict(fwd=True, dense=True, lds_swz=True, xcd_tiles=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=4, **_MF)),
    (2, 15, 30, 64, 1, 1, 7, 7, 3, "bf16", "gfx950", dict(block_waves=8, w_fold=2, prefetch_rows=2, block_h=14, lds_swz=True, xcd_tiles=True, **_MF)),
    (5, 13, 9, 128, 1, 1, 7, 7, 3, "fp16", "gfx950", dict(block_waves=16, w_fold=4, prefetch_rows=2, block_h=10, lds_swz=True, **_MF)),
    (2, 14, 14, 64, 1, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, out_stride=2, block_waves=8, w_fold=1, prefetch_rows=2, block_h=8, lds_swz=True, **_MF)),
    (2, 13, 37, 40, 1, 1, 5, 5, 2, "bf16", "gfx950", dict(block_waves=8, w_fold=1, prefetch_rows=3, block_h=12, xcd_tiles=True, **_MF)),
    (2, 20, 22, 128, 1, 1, 3, 3, 1, "bf16", "gfx950", dict(block_waves=16, w_fold=1, prefetch_rows=2, block_h=10, **_MF)),
    (2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", dict(block_waves=4, w_fold=2, prefetch_rows=2, block_h=8, **_MF)),
    (2, 14, 13, 4, 8, 2, 5, 5, 2, "bf16", "gfx950", dict(block_waves=4, w_fold=1, prefetch_rows=2, block_h=6, lds_swz=True, **_MF)),
    (2, 12, 14, 2, 32, 2, 3, 3, 1, "fp16", "gfx950", dict(dense=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=4, **_MF)),
    (2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", dict(block_waves=4, w_fold=2, prefetch_rows=2, block_h=7, **_MF)),
    (2, 15, 17, 32, 1, 2, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, block_waves=4, w_fold=2, prefetch_rows=2, block_h=8, **_MF)),
    (2, 12, 14, 16, 2, 1, 3, 3, 1, "fp16", "gfx950", dict(block_waves=4, w_fold=2, prefetch_rows=2, block_h=8, **_MF)),
    (2, 13, 21, 4, 16, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, dense=True, block_waves=4, w_fold=1, prefetch_rows=1, block_h=8, **_MF)),
    (2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx942", dict(block_w=8, block_waves=4, block_h=7, xcd_tiles=True)),
    (2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx950", dict(block_w=8, block_waves=4, block_h=7, lds_swz=True)),
    (2, 14, 14, 64, 1, 1, 7, 7, 3, "bf16", "gfx1250", dict(block_waves=8, w_fold=2, prefetch_rows=2, block_h=14, lds_swz=True, wave_size=32, **_MF)),
    (2, 9, 9, 64, 1, 1, 5, 5, 2, "fp16", "gfx950", dict(block_w=8, block_waves=4, block_h=7, dense=True)),
    (2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, dense=True, lds_swz=True, dma=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=14, **_MF)),
    (2, 16, 16, 4, 32, 1, 3, 3, 1, "bf16", "gfx950", dict(fwd=True, dense=True, lds_swz=True, dma=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=16, **_MF)),
    (2, 12, 12, 2, 64, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, dense=True, lds_swz=True, dma=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=8, **_MF)),
    (2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", dict(dense=True, lds_swz=True, dma=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=14, **_MF)),
    (2, 16, 16, 2, 64, 1, 3, 3, 1, "bf16", "gfx950", dict(dense=True, lds_swz=True, dma=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=16, **_MF)),
    (2, 14, 14, 4, 32, 1, 3, 3, 1, "bf16", "gfx950", dict(dense=True, lds_swz=True, dma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=14, **_MF)),
    (2, 14, 14, 64, 1, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, lds_swz=True, dma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=14, **_MF)),
    (2, 14, 14, 4, 32, 1, 3, 3, 1, "fp16", "gfx950", dict(fwd=True, dense=True, lds_swz=True, wdma=True, block_waves=4, w_fold=1, prefetch_rows=2, block_h=14, **_MF)),
)  # fmt: skip


def _win_ext_spec(cfg):
    N, H, W, G, cpg, stride, KH, KW, PAD, dtype, arch, knobs = cfg
    problem = DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=G,
        cpg=cpg,
        kpg=cpg,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
    )
    return DirectDepthwiseDgradWindowedSpec(problem=problem, **knobs), arch


def _win_spec(cfg):
    N, H, W, G, KH, KW, PAD, dtype, arch, knobs = cfg
    problem = DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=G,
        cpg=1,
        kpg=1,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=1,
        dtype=dtype,
    )
    return DirectDepthwiseDgradWindowedSpec(problem=problem, **knobs), arch


def _build(spec, arch):
    if isinstance(spec, DirectConv4cSpec):
        return build_direct_conv_4c(spec, arch=arch)
    if isinstance(spec, DirectConvSpec):
        return build_direct_conv(spec, arch=arch)
    return build_direct_depthwise_dgrad_windowed(spec, arch=arch)


def _spec(idx: int):
    if idx >= _WIN_EXT_CFG_BASE:
        if idx - _WIN_EXT_CFG_BASE >= len(_WIN_EXT_CFGS):
            raise SystemExit(f"unknown config index {idx}")
        return _win_ext_spec(_WIN_EXT_CFGS[idx - _WIN_EXT_CFG_BASE])
    if idx >= _F32_CFG_BASE:
        sel = _f32_spec(idx - _F32_CFG_BASE)
        if sel is None:
            raise SystemExit(f"unknown config index {idx}")
        return sel
    if _WMMA_WIN_CFG_BASE <= idx < _WMMA_WIN_CFG_BASE + len(_WMMA_WIN_CFGS):
        return _win_spec(_WMMA_WIN_CFGS[idx - _WMMA_WIN_CFG_BASE])
    if _GENERIC_CFG_BASE <= idx < _GENERIC_CFG_BASE + len(_GENERIC_CFGS):
        return _generic_spec(idx - _GENERIC_CFG_BASE)
    if _FOURC_CFG_BASE <= idx < _FOURC_CFG_BASE + len(_FOURC_CFGS):
        return _fourc_spec(idx - _FOURC_CFG_BASE)
    if _WIN_G8_CFG_BASE <= idx < _WIN_G8_CFG_BASE + len(_WIN_G8_CFGS):
        N, H, W, G, KH, KW, PAD, dtype, arch, knobs = _WIN_G8_CFGS[
            idx - _WIN_G8_CFG_BASE
        ]
        knobs = dict(knobs)
        cpg = knobs.pop("_cpg", 8)
        problem = DirectConvProblem(
            N=N,
            H=H,
            W=W,
            groups=G,
            cpg=cpg,
            kpg=cpg,
            KH=KH,
            KW=KW,
            PAD=PAD,
            stride=1,
            dtype=dtype,
        )
        return DirectDepthwiseDgradWindowedSpec(problem=problem, **knobs), arch
    if _WIN_FWD_CFG_BASE <= idx < _WIN_FWD_CFG_BASE + len(_WIN_FWD_CFGS):
        N, H, W, G, KH, KW, PAD, dtype, arch, knobs = _WIN_FWD_CFGS[
            idx - _WIN_FWD_CFG_BASE
        ]
        return _win_spec((N, H, W, G, KH, KW, PAD, dtype, arch, dict(knobs, fwd=True)))
    if not 0 <= idx < len(_WIN_CFGS):
        raise SystemExit(f"unknown config index {idx}")
    return _win_spec(_WIN_CFGS[idx])


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_direct_dgrad_ext_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
