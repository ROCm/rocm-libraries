#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_implicit_gemm_wgrad_emit.py -- Python reference emitter
# for the implicit-GEMM backward-weight convolution parity harness.
# Selects one of N sampled spec configs by argv[1], builds the WgradConvSpec,
# builds the kernel via build_implicit_gemm_conv_wgrad(spec, arch=<cfg arch>)
# and prints lower_kernel_to_llvm(arch=<cfg arch>) to stdout so it can be
# byte-compared with the C emitter conv_implicit_gemm_wgrad_emit.c.
#
# Config index map:
#   0  -- 3x3 2-D, mem/default, gfx950
#   1  -- 3x3 2-D, mem/cshuffle, gfx950
#   2  -- split-K=4 fp16 output, gfx950
#   3  -- 1x1 2-D, mem/default, gfx950
#   4  -- 128x128 tile, compv4/default, gfx950
#   5  -- WMMA gfx1151
#   6  -- WMMA gfx1201
#   7  -- split-K=4 fp32 output, gfx950
#   8  -- 3-D conv (Z/Di), mem/default, gfx950
#   9  -- split-K=4 bf16 output (packed bf16 atomic + accumulation-error path), gfx950
#   10 -- chiplet swizzle enabled, gfx950
#   11 -- K-outer LDS + ds_read_b64_tr_b16 transpose reads, gfx950
#   12 -- K-outer + async_dma (direct global->LDS load), gfx950
#   13 -- K-outer with the 16x16x16 atom (4 operand elements per lane), gfx950
#   14 -- pipeline="basic" unrolled global-read/compute overlap, gfx950
#   15 -- split-K=4, two_stage=True (workspace-store epilogue), fp16, gfx950
#   16 -- split-K=4, two_stage=True (workspace-store epilogue), fp16, gfx942
#   17 -- gfx1250 wave32 WMMA 16x16x32 K-outer (ds_load_tr16_b128 transpose reads)
#   18 -- unroll_k double-buffered loop under split-K=4 (odd-tail prefetch guard), gfx950
#   19 -- split-K (degree at launch) + two_stage, odd wg_N (C=3), fp16, gfx950
#   20 -- K-outer + async_dma + split-K=2 with the fp16 cshuffle atomic epilogue,
#         3 K tiles per slice (odd: the phase-B prefetch is redirected to the
#         zero-fill offset), gfx950
#   21 -- stream-K dp_sk, linear fixup, fp16, gfx950
#   22 -- stream-K dp_sk, tree fixup, fp16, gfx950
#   23 -- stream-K dp_sk, atomic reduction, fp32, gfx950
#   24 -- stream-K dp_sk, workspace reduction, fp16, gfx950
#   25 -- stream-K persistent, linear fixup, 16x16x16 atom, gfx942
#   26 -- stream-K dp_sk, linear, groups=3 with a partial last M tile, gfx950
#   27 -- stream-K persistent, tree, bf16 dW, groups=2, gfx950
#   28 -- stream-K persistent, atomic, fp32, groups=2, gfx950
#   29 -- stream-K persistent, workspace, fp16, gfx942
#   30 -- stream-K dp_sk, linear, K-outer LDS tile, groups=2, gfx950
#   31-48 -- prefetch_addr=True on a base config (see _PFA_BASES): the
#         carried-offset K loop across mem/compv3/compv4/basic, M-outer and
#         K-outer, split-K atomic, two-stage, scalar loads, pointwise, 3-D,
#         gfx942 and chiplet swizzle; 45-47 pair it with async_dma, unroll_k
#         and WMMA, which both engines must reject; 48 is a scalar-load
#         128x128 tile (more carried offsets than accumulators)
#   49 -- gfx1250 WMMA split-K=4, bf16 dW (zero-fill packed bf16 atomic), M-outer
#   50 -- gfx1250 WMMA split-K=4, fp32 dW (scalar atomic), K-outer
#   51 -- gfx1250 WMMA split-K=2, fp16 dW, C=24 (partial N tiles)
#   52-54 -- WMMA split-K: gfx1201 bf16 dW (arch not enabled) and gfx1151 fp32
#         dW (arch not enabled, any dtype), which both engines must reject, and
#         gfx1250 bf16 dW with the cshuffle epilogue (M-outer), which both admit
#         since the WMMA cshuffle epilogue
#   55 -- gfx1250 async_dma (global_load_async_to_lds ping-pong), K-outer,
#         split-K=2 fp32 dW, C=24 (partial N tiles: zero-filled chunks) and odd
#         slices (zero-fill redirect)
#   56 -- gfx1250 async_dma, K-outer, 64x64x64 2x2 warps, split-K=4 fp32 dW
#   57 -- both engines must reject: gfx1250 async_dma with C=3 (a one-element
#         chunk is narrower than the copy)
#   58-60 -- gfx1250 cshuffle (WMMA fragment through LDS): direct fp16 dW,
#         split-K bf16 dW (genuine paired atomics), and with async_dma under
#         split-K at C=24 (partial N tiles)
#   61 -- both engines must reject: cshuffle split-K on gfx1201 (WMMA split-K
#         is enabled only on gfx1250)
#   62 -- both engines must reject: gfx1250 cshuffle split-K fp16 dW whose
#         store vector is odd (C=3 with a 2x2 filter: wg_N=12 is even, but
#         the LDS pairing has no partner)
#   63-65 -- gfx1250 two-stage (f32 workspace) split-K on WMMA, the scratch
#         epilogue decoding the WMMA C fragment: fp16 dW with an odd dW row
#         (C=3, wg_N=27, M-outer), bf16 dW 64x64x64 2x2 warps K-outer, and fp16
#         dW over the async K loop with one scratch slab (ws_replicas=1) at C=24
#   66 -- both engines must reject: two-stage on gfx1151 (no validated float
#         global atomics for the scratch adds)
#   67 -- gfx1250 async_dma with bf16 operands: case 55 with bf16 A/B, so the
#         out-of-range chunks zero-fill a bf16 LDS tile with bf16 zeros
#   68 -- both engines must reject: case 55 with an explicit vector_size_a
#         (the async K loop derives its chunk widths from the channel counts,
#         so an explicit A/B load-width cap is rejected rather than ignored)
#   69-70 -- gfx1250 synchronous K loop with explicit A/B load-width caps
#         (vector_size_a=4, vector_size_b=2 under the auto 8/8): case 55
#         without async_dma, K-outer (69, vector_axis="col") and M-outer
#         (70, the transpose-on-store vector_axis="row" loader)
#   71-72 -- prefetch_addr + compv3 + register_prefetch=True (next tile
#         prefetched into registers across the MFMAs; config 43 above is
#         compv3 + prefetch_addr with register_prefetch left at its default
#         False, so it is NOT this loop): split-K packed fp16 atomic on the
#         K-outer cshuffle base, and two-stage
#   73-88 -- TF32 compute (ConvDataSpec(mma_dtype="tf32")), fp32 storage, on
#         both atoms of gfx950 (BF16x3) and gfx942 (native XF32): 2-D / 3-D,
#         mem / compv4 / basic / unroll_k, default / cshuffle, split-K atomic,
#         two-stage, stream-K (grouped dp_sk, persistent atomic), lds_k_pad,
#         and the K-outer / async_dma refusals (see _tf32_spec)
#   89-100 -- prefetch_global_regs=True on a base config (see _PGR_BASES): the
#         register-prefetch K loop across mem/compv3/compv4, M-outer and
#         K-outer, the cshuffle epilogue with split_k = 1 and the packed fp16 /
#         bf16 atomic, two-stage into fp16 and bf16 dW, and the 16x16x32 atom
#         on a 128x128 tile; 96-100 pair it with async_dma, unroll_k,
#         prefetch_addr, WMMA and stream-K, which both engines must reject.
#   101-105 -- more prefetch_global_regs=True (see _PGR_BASES): bf16 A/B operands on
#         the K-outer cshuffle base (101), compv4 two-stage into bf16 dW (102)
#         and scalar loads (103, vector_size_a = vector_size_b = 1), so the
#         carried values and their LDS stores are bfloat-typed; then the
#         staged-load limit on fp16 scalar loads: tile_k = 256 needs 64 loads
#         per thread per operand, which both engines must reject (104), and
#         tile_k = 128 needs exactly the 32 allowed (105).
#   106-107 -- the packed 16-bit split-K atomic at dW width 2 (one <2 x dtype>
#         pair per lane, lane-contiguous) on the K-outer cshuffle base, fp16
#         (106) and bf16 (107) dW: the width the gfx950 AOT grid builds them at.
#   108 -- the same base at split_k = 1 with vector_size_c = 2: the cshuffle
#         store epilogue must honour the explicit dW width (C = 64 alone
#         would pick 8) in both engines.
#   109-115 -- ws_store=True (two-stage per-split plain stores: slice s stores
#         into its own slab, no atomics): the two-stage fp16 base (109), the
#         gfx942 two-stage base (110), the odd-wg_N two-stage base (111) and a
#         compv4 K-outer two-stage into bf16 dW (112); then one slab
#         (ws_replicas=1), stream-K and split_k above ws_replicas (two slices
#         on one slab), which both engines must reject (113, 114, 115).
#   116-149 -- gfx942 3-D grid-per-group configs, numbered 55-88 by
#         _gfx942_3d_spec (_GFX942_3D_OFFSET = 61): bf16 grouped tiles
#         (116-119; 119 is 117 with split_k=2 bf16 atomics on a 1-wide dW
#         store, which both engines must reject), the register-prefetch,
#         addressing, workspace and xwin knobs on them (120-146, see
#         _GFX942_3D_KNOBS) and the grouped cshuffle epilogues (147-149).
#   150-160 -- see _GATE_CFGS: the grouped cshuffle store and split-K atomic
#         at an explicit dW width (150-151), then specs both engines must
#         reject (152-160): LDS over the cap with prefetch_regs=2 and with
#         xwin_gn 2, prefetch_regs with stream-K or past the staged-load
#         limit, two-stage with cshuffle, an xwin sub-knob without xwin,
#         pfr_sched with xwin_pp, the fast store on wave32, and kp_line on a
#         tile its k-packed operand cannot decode.
#   (NOT YET IMPLEMENTED in the C++ engine: group_merge > 1, the merged-tile wgrad the
#    shipped gfx950 two-stage depthwise instances use. Python builds it, so there is
#    no "both engines must reject" config for it: it is a one-sided gap. Its IR is
#    pinned on the Python side only, by the conv_wgrad_two_stage cases
#    n2h14c64k64r3g64/dw_gm4_compv4_pfaddr and dw_gm8_mem_pfaddr of
#    tests/test_conv_ir_golden.py; porting it needs a config here first.)
#   (The async loop's copy carries no element type, only its zero-fill does.
#    The stream-K partition and CTA pool are kernargs, so no case varies them.
#    async_dma is rejected with stream-K, and so are prefetch_addr and
#    prefetch_regs.)
#
# Negative cases (configs 200+) verify that invalid specs are rejected:
#   200 -- odd C with fp16 split-K (must raise ValueError)
#   202 -- 16-bit split_k > 1 on RDNA gfx1151 (must raise ValueError)
#   203 -- two_stage=True with split_k=1 (must raise ValueError)
#   204 -- streamk with split_k=4 (must raise ValueError)
#   205 -- streamk on gfx1250 (must raise ValueError)
#   206 -- streamk with the cshuffle epilogue (must raise ValueError)
#   207 -- streamk with unroll_k (must raise ValueError)
#   208 -- streamk atomic reduction into fp16 dW (must raise ValueError)
# (These illustrate the validator contract. The C emitter defines only cases
# 0-160, so run_diff.py stops at the shared END before reaching 200+; these
# configs are not exercised by the differential gate.)
from kernels.common.conv_implicit_gemm_wgrad import (
    WgradConvSpec,
    build_implicit_gemm_conv_wgrad,
)
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from _emit_common import run_emit


# prefetch_addr configs: index -> (base config index, extra overrides).
_PFA_BASES = {
    31: (1, {}),  # mem/cshuffle, M-outer
    32: (11, {}),  # mem/cshuffle, K-outer
    33: (4, {}),  # compv4, 128x128 tile
    34: (13, {}),  # K-outer, 16x16x16 atom, tile_k 16
    35: (7, {}),  # split-K atomic, fp32 dW
    36: (11, {"split_k": 2}),  # split-K packed fp16 atomic, K-outer cshuffle
    37: (15, {}),  # two-stage
    38: (19, {}),  # two-stage, C=3 (scalar loads)
    39: (14, {}),  # pipeline="basic", split-K fp32
    40: (3, {}),  # pointwise 1x1
    41: (8, {}),  # 3-D
    42: (16, {}),  # gfx942 two-stage
    43: (0, {"pipeline": "compv3"}),  # compv3
    44: (10, {}),  # chiplet swizzle
    45: (12, {}),  # + async_dma: rejected
    46: (18, {}),  # + unroll_k: rejected
    47: (5, {}),  # WMMA gfx1151: rejected
    # 128x128x64 with C = K = 3, so both operands load scalar: 4 accumulators
    # + 64 carried offsets, past the C++ engine's accumulator cap.
    48: (4, {"problem": ConvProblem(N=8, Hi=56, Wi=56, C=3, K=3, Y=3, X=3)}),
    # 71-72 opt into the register-prefetch compv3 K loop explicitly: config 43
    # above is pipeline="compv3" + prefetch_addr with register_prefetch left
    # at its default False, so it stays on the plain prefetch_addr loop every
    # other pipeline shares.
    71: (
        11,
        {"split_k": 2, "pipeline": "compv3", "register_prefetch": True},
    ),  # compv3, packed fp16 atomic
    72: (15, {"pipeline": "compv3", "register_prefetch": True}),  # compv3, two-stage
}


# prefetch_global_regs configs: index -> (base config index, extra overrides).
_PGR_BASES = {
    89: (1, {}),  # mem/cshuffle, M-outer
    90: (11, {}),  # mem/cshuffle, K-outer
    91: (11, {"split_k": 2, "pipeline": "compv3"}),  # packed fp16 atomic
    92: (15, {"pipeline": "compv4"}),  # two-stage, fp16 dW
    93: (15, {"dtype_d": "bf16"}),  # two-stage, bf16 dW
    94: (11, {"split_k": 2, "dtype_d": "bf16"}),  # packed bf16 atomic
    # The 16x16x32 atom on a 128x128 tile, compv3.
    95: (
        11,
        {
            "tile_m": 128,
            "tile_n": 128,
            "warp_tile_m": 16,
            "warp_tile_n": 16,
            "warp_tile_k": 32,
            "pipeline": "compv3",
        },
    ),
    96: (12, {}),  # + async_dma: rejected
    97: (18, {}),  # + unroll_k: rejected
    98: (0, {"prefetch_addr": True}),  # + prefetch_addr: rejected
    99: (5, {}),  # WMMA gfx1151: rejected
    100: (21, {}),  # stream-K: rejected
    # bf16 A/B operands: bfloat-typed carried values and LDS stores.
    101: (11, {"dtype_a": "bf16", "dtype_b": "bf16", "dtype_d": "bf16"}),
    102: (
        15,
        {
            "dtype_a": "bf16",
            "dtype_b": "bf16",
            "dtype_d": "bf16",
            "pipeline": "compv4",
            "lds_k_outer": True,
        },
    ),
    103: (
        11,
        {
            "dtype_a": "bf16",
            "dtype_b": "bf16",
            "vector_size_a": 1,
            "vector_size_b": 1,
        },
    ),
    # Scalar loads: 64 loads per thread per operand, over the limit: rejected.
    104: (11, {"tile_k": 256, "vector_size_a": 1, "vector_size_b": 1}),
    # Scalar loads at the limit (32 per thread per operand): builds.
    105: (11, {"tile_k": 128, "vector_size_a": 1, "vector_size_b": 1}),
}


# dW width 2 (vector_size_c = 2): index -> (base, extra overrides).
_ATOMIC_VEC_C_BASES = {
    106: (11, {"split_k": 2, "vector_size_c": 2}),  # packed atomic, fp16 dW
    107: (11, {"split_k": 2, "vector_size_c": 2, "dtype_d": "bf16"}),  # bf16 dW
    108: (11, {"vector_size_c": 2}),  # split_k = 1 cshuffle store
}


# ws_store configs: index -> (base config index, extra overrides).
_WS_STORE_BASES = {
    109: (15, {}),  # two-stage, fp16 dW
    110: (16, {}),  # gfx942 two-stage
    111: (19, {}),  # two-stage, C=3 (odd wg_N)
    112: (15, {"dtype_d": "bf16", "pipeline": "compv4", "lds_k_outer": True}),
    113: (15, {"ws_replicas": 1}),  # one slab: rejected
    114: (24, {}),  # stream-K workspace: rejected
    115: (15, {"ws_replicas": 2}),  # split_k 4 > 2 slabs: rejected
}


# Configs 150-160 (index -> (base, overrides)): an explicit dW width on the
# grouped cshuffle epilogues, then specs both engines must reject. Keep in
# lockstep with make_gate_cfg() in conv_implicit_gemm_wgrad_emit.c.
_GATE_CFGS = {
    # grouped (cpg = 12) cshuffle store, and its packed fp16 split-K atomic,
    # at an explicit dW width 2 (the channel run alone would pick 4)
    150: (147, {"vector_size_c": 2}),
    151: (148, {"vector_size_c": 2}),
    # must reject: prefetch_regs=2 stacks two A/B tiles, 73728 LDS bytes
    152: (116, {"prefetch_regs": 2}),
    # must reject: xwin_gn 2's three shared dY slots overrun the LDS
    153: (
        117,
        {
            "tile_m": 256,
            "warp_m": 4,
            "warp_n": 1,
            "xwin": 3,
            "xwin_groups": 2,
            "xwin_pp": 8,
            "xwin_gn": 2,
            "prefetch_regs": 1,
            "lds_kpack": 2,
        },
    ),
    # must reject: stream-K never reaches the prefetch_regs K loop
    154: (21, {"prefetch_regs": 1}),
    # must reject: prefetch_regs carrying 64 scalar loads per thread
    155: (
        11,
        {"tile_k": 256, "vector_size_a": 1, "vector_size_b": 1, "prefetch_regs": 1},
    ),
    # must reject: two-stage stores through the f32 scratch, not cshuffle
    156: (16, {"epilogue": "cshuffle"}),
    # must reject: an xwin sub-knob without xwin
    157: (118, {"xwin_kord": 1}),
    # must reject: pfr_sched does not schedule the xwin_pp ping-pong
    158: (134, {"pfr_sched": 1}),
    # must reject: the fast dW store is a wave64 MFMA epilogue
    159: (5, {"epi_store_fast": True}),
    # must reject: kp_line on a tile whose k-packed operand cannot take the
    # line decode (2 waves, 4 column-group blocks)
    160: (
        16,
        {
            "tile_m": 32,
            "tile_n": 64,
            "warp_m": 1,
            "warp_n": 2,
            "vector_size_a": 4,
            "vector_size_b": 4,
            "prefetch_regs": 1,
            "lds_kpack": 2,
            "kp_line": 8,
            "split_k": 1,
            "two_stage": False,
        },
    ),
}


def _spec(idx: int):
    """Return (spec, arch) for config index `idx`.

    For negative cases (idx >= 200) the spec is expected to raise ValueError
    when built (run this file with that index to confirm it raises). These are
    illustrative of the validator contract; no differential harness consumes
    them (see the module header).
    """
    if idx in _WS_STORE_BASES:
        from dataclasses import replace

        base_idx, extra = _WS_STORE_BASES[idx]
        spec, arch = _spec(base_idx)
        extra = dict(extra)
        if "dtype_d" in extra:
            extra["data"] = replace(spec.data, dtype_d=extra.pop("dtype_d"))
        return replace(spec, ws_store=True, **extra), arch

    if idx in _GATE_CFGS:
        from dataclasses import replace

        base_idx, extra = _GATE_CFGS[idx]
        spec, arch = _spec(base_idx)
        return replace(spec, **extra), arch

    if idx in _ATOMIC_VEC_C_BASES:
        from dataclasses import replace

        base_idx, extra = _ATOMIC_VEC_C_BASES[idx]
        spec, arch = _spec(base_idx)
        extra = dict(extra)
        if "dtype_d" in extra:
            extra["data"] = replace(spec.data, dtype_d=extra.pop("dtype_d"))
        return replace(spec, **extra), arch

    if idx in _PGR_BASES:
        from dataclasses import replace

        base_idx, extra = _PGR_BASES[idx]
        spec, arch = _spec(base_idx)
        extra = dict(extra)
        dtypes = {
            k: extra.pop(k) for k in ("dtype_a", "dtype_b", "dtype_d") if k in extra
        }
        if dtypes:
            extra["data"] = replace(spec.data, **dtypes)
        return replace(spec, prefetch_global_regs=True, **extra), arch

    if idx in _PFA_BASES:
        from dataclasses import replace

        base_idx, extra = _PFA_BASES[idx]
        spec, arch = _spec(base_idx)
        return replace(spec, prefetch_addr=True, **extra), arch

    if idx == 0:
        # Baseline: 3x3 conv, mem pipeline, default epilogue, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
            ),
            "gfx950",
        )
    if idx == 1:
        # cshuffle epilogue, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
            ),
            "gfx950",
        )
    if idx == 2:
        # Split-K=4 with fp16 output, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
            ),
            "gfx950",
        )
    if idx == 3:
        # 1x1 conv, mem pipeline, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=1, X=1)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
            ),
            "gfx950",
        )
    if idx == 4:
        # Larger tile, compv4 pipeline, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv4",
                epilogue="default",
            ),
            "gfx950",
        )
    if idx in (5, 6):
        # WMMA wave32 RDNA targets: 16x16x16 / mem / default.
        arch = {5: "gfx1151", 6: "gfx1201"}[idx]
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
                wave_size=32,
                pipeline="mem",
                epilogue="default",
            ),
            arch,
        )
    if idx == 7:
        # Split-K=4 with fp32 output, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        return (
            WgradConvSpec(
                problem=p,
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp32"),
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
            ),
            "gfx950",
        )
    if idx == 8:
        # 3-D convolution (Z/Di path), mem/default, gfx950.
        p = ConvProblem(
            N=4,
            Hi=14,
            Wi=14,
            Di=14,
            C=32,
            K=32,
            Y=3,
            X=3,
            Z=3,
            sH=1,
            sW=1,
            sD=1,
            pH=1,
            pW=1,
            pD=1,
            dH=1,
            dW=1,
            dD=1,
        )
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
            ),
            "gfx950",
        )
    if idx == 9:
        # Split-K=4 with bf16 output -- exercises packed bf16 atomic +
        # accumulation-error path (the newest codegen, previously untested).
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        return (
            WgradConvSpec(
                problem=p,
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="bf16"),
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
            ),
            "gfx950",
        )
    if idx == 10:
        # Chiplet swizzle enabled, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                chiplet_swizzle=True,
            ),
            "gfx950",
        )

    if idx == 11:
        # K-outer LDS tile + gfx950 ds_read_b64_tr_b16 transpose reads.
        # Exercises the swapped loader axes, the K-outer smem shapes and the
        # transpose-read fragment feed in one config.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                # cshuffle, not default: the validator rejects dtype_d in
                # (fp16, bf16) with epilogue="default", so a "default" config
                # would land as BOTH_REJECTED and the gate would never actually
                # compare the two engines.
                epilogue="cshuffle",
                lds_k_outer=True,
            ),
            "gfx950",
        )

    if idx == 12:
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        # K-outer + direct load. Exercises the async loader on the swapped tile
        # axes, the contig_cols guard and the packed (pad-0) LDS shape.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                # fp32 output + the direct-store epilogue: the async / K-outer
                # path under split-K on its own. Config 20 covers the same path
                # with the 16-bit cshuffle atomic epilogue.
                epilogue="default",
                data=ConvDataSpec(dtype_d="fp32"),
                lds_k_outer=True,
                async_dma=True,
                split_k=4,
            ),
            "gfx950",
        )

    if idx == 13:
        # K-outer with the 16x16x16 atom: the only 16-bit atom whose MFMA
        # operand is 4 elements per lane rather than 8, so the transpose-read
        # k-stride between lane groups is 4. Configs 11 and 12 both use
        # 32x32x16 (8 per lane) and cannot catch a stride hardcoded to 8.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=16,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
                lds_k_outer=True,
            ),
            "gfx950",
        )

    if idx == 14:
        # pipeline="basic": the CK pipeline_basic loop, unrolled at build time
        # with the global read for tile it+1 issued before the MFMA for tile it
        # and the LDS write deferred past the second barrier. Needs a
        # compile-time trip count, hence the fixed split_k.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="basic",
                epilogue="default",
                data=ConvDataSpec(dtype_d="fp32"),
                split_k=4,
            ),
            "gfx950",
        )

    if idx == 15:
        # Two-stage deterministic: workspace-store epilogue instead of atomic-add.
        # split_k=4, two_stage=True, fp16 output, gfx950.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
                two_stage=True,
            ),
            "gfx950",
        )

    if idx == 16:
        # Two-stage deterministic, gfx942 (16x16x16 MFMA only).
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
                two_stage=True,
            ),
            "gfx942",
        )

    if idx == 17:
        # gfx1250 wave32 WMMA 16x16x32 K-outer: the transpose read lowers to
        # ds_load_tr16_b128 (8 per lane), so a 16-element fragment is two reads.
        # dtype_d=fp32 because WMMA wgrad supports only the 'default' epilogue,
        # which rejects 16-bit dW.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            WgradConvSpec(
                problem=p,
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp32"),
                tile_m=32,
                tile_n=32,
                tile_k=32,
                warp_m=1,
                warp_n=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                wave_size=32,
                pipeline="mem",
                epilogue="default",
                lds_k_outer=True,
            ),
            "gfx1250",
        )

    if idx == 18:
        # unroll_k: the double-buffered loop computes two tiles per step, so
        # under split-K the prefetch past an odd slice end has to be redirected
        # to wg_K or it pulls in the next slice's first tile.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                data=ConvDataSpec(dtype_d="fp32"),
                unroll_k=True,
                split_k=4,
            ),
            "gfx950",
        )

    if idx == 20:
        # wg_K = 10*6*6 = 360; at tile_k 64 and split_k 2 each slice is 3
        # tiles, so the ping-pong's last phase B lies past the slice end and
        # its prefetch takes the k_zero_fill redirect.
        p = ConvProblem(N=10, Hi=8, Wi=8, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
                lds_k_outer=True,
                async_dma=True,
                split_k=2,
            ),
            "gfx950",
        )
    if idx == 19:
        # Runtime split-K degree with the two-stage scratch: one binary for
        # every degree > 1. wg_N = 3*3*3 = 27 is odd, which the packed 16-bit
        # atomic cannot address -- this is the shape that needs it.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=3, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=2,
                two_stage=True,
            ),
            "gfx950",
        )

    if 21 <= idx <= 29:
        return _streamk_spec(idx)
    if idx == 30:
        from dataclasses import replace

        spec, arch = _streamk_spec(26)
        return (
            replace(
                spec,
                problem=ConvProblem(
                    N=4, Hi=14, Wi=14, C=64, K=96, Y=3, X=3, pH=1, pW=1, groups=2
                ),
                streamk_ctas=7,
                lds_k_outer=True,
            ),
            arch,
        )

    if 49 <= idx <= 51:
        # gfx1250 wave32 WMMA split-K through the WMMA atomic epilogue: a packed
        # 16-bit atomic per element (zero partner) or a scalar fp32 atomic.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        problem, dtype_d, split_k, lds_k_outer = {
            49: (
                ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1),
                "bf16",
                4,
                False,
            ),
            50: (
                ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1),
                "fp32",
                4,
                True,
            ),
            51: (
                ConvProblem(N=4, Hi=12, Wi=12, C=24, K=32, Y=3, X=3, pH=1, pW=1),
                "fp16",
                2,
                False,
            ),
        }[idx]
        return (
            WgradConvSpec(
                problem=problem,
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype_d),
                tile_m=32,
                tile_n=32,
                tile_k=32,
                warp_m=1,
                warp_n=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                wave_size=32,
                pipeline="mem",
                epilogue="default",
                split_k=split_k,
                lds_k_outer=lds_k_outer,
            ),
            "gfx1250",
        )

    if 52 <= idx <= 54:
        # WMMA split-K specs both engines must reject.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        arch, dtype_d, epilogue, warp_tile_k = {
            52: ("gfx1201", "bf16", "default", 16),
            53: ("gfx1250", "bf16", "cshuffle", 32),
            54: ("gfx1151", "fp32", "default", 16),
        }[idx]
        return (
            WgradConvSpec(
                problem=ConvProblem(
                    N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1
                ),
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype_d),
                tile_m=32,
                tile_n=32,
                tile_k=32,
                warp_m=1,
                warp_n=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=warp_tile_k,
                wave_size=32,
                pipeline="mem",
                epilogue=epilogue,
                split_k=4,
            ),
            arch,
        )

    if 55 <= idx <= 57 or idx in (67, 68, 69, 70):
        # gfx1250 WMMA K loop: the global_load_async_to_lds ping-pong.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        p_small = ConvProblem(N=4, Hi=12, Wi=12, C=24, K=32, Y=3, X=3, pH=1, pW=1)
        p_c3 = ConvProblem(N=4, Hi=12, Wi=12, C=3, K=32, Y=3, X=3, pH=1, pW=1)
        problem, dtype_d, split_k, big, extra, arch = {
            55: (p_small, "fp32", 2, False, {"async_dma": True}, "gfx1250"),
            56: (p, "fp32", 4, True, {"async_dma": True}, "gfx1250"),
            57: (p_c3, "fp32", 2, False, {"async_dma": True}, "gfx1250"),
            67: (p_small, "fp32", 2, False, {"async_dma": True}, "gfx1250"),
            68: (
                p_small,
                "fp32",
                2,
                False,
                {"async_dma": True, "vector_size_a": 4},
                "gfx1250",
            ),
            69: (
                p_small,
                "fp32",
                2,
                False,
                {"vector_size_a": 4, "vector_size_b": 2},
                "gfx1250",
            ),
            70: (
                p_small,
                "fp32",
                2,
                False,
                {"vector_size_a": 4, "vector_size_b": 2, "lds_k_outer": False},
                "gfx1250",
            ),
        }[idx]
        wave32 = arch == "gfx1250"
        dtype_ab = "bf16" if idx == 67 else "fp16"
        kw = dict(
            problem=problem,
            data=ConvDataSpec(dtype_a=dtype_ab, dtype_b=dtype_ab, dtype_d=dtype_d),
            tile_m=64 if big else 32,
            tile_n=64 if big else 32,
            tile_k=64 if big else 32,
            warp_m=2 if big else 1,
            warp_n=2 if big else 1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32 if wave32 else 16,
            wave_size=32 if wave32 else 64,
            pipeline="mem",
            epilogue="default",
            split_k=split_k,
            lds_k_outer=wave32,
        )
        kw.update(extra)
        return WgradConvSpec(**kw), arch

    if 58 <= idx <= 61:
        # WMMA cshuffle epilogue.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p64 = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        p24 = ConvProblem(N=4, Hi=12, Wi=12, C=24, K=32, Y=3, X=3, pH=1, pW=1)
        problem, dtype_d, split_k, extra, arch = {
            58: (p64, "fp16", 1, {}, "gfx1250"),
            59: (p64, "bf16", 4, {}, "gfx1250"),
            60: (p24, "fp16", 2, {"async_dma": True}, "gfx1250"),
            61: (p64, "fp16", 4, {}, "gfx1201"),
        }[idx]
        gfx1250 = arch == "gfx1250"
        kw = dict(
            problem=problem,
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype_d),
            tile_m=64,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32 if gfx1250 else 16,
            wave_size=32,
            pipeline="mem",
            epilogue="cshuffle",
            split_k=split_k,
            lds_k_outer=gfx1250,
        )
        kw.update(extra)
        return WgradConvSpec(**kw), arch

    if idx == 62:
        # WMMA cshuffle split-K needs an even store vector, as on MFMA.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        return (
            WgradConvSpec(
                problem=ConvProblem(N=4, Hi=12, Wi=12, C=3, K=32, Y=2, X=2),
                data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
                tile_m=32,
                tile_n=32,
                tile_k=32,
                warp_m=1,
                warp_n=1,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                wave_size=32,
                pipeline="mem",
                epilogue="cshuffle",
                split_k=4,
            ),
            "gfx1250",
        )

    if 63 <= idx <= 66:
        # Two-stage (f32 workspace) split-K on WMMA.
        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        p64 = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        p24 = ConvProblem(N=4, Hi=12, Wi=12, C=24, K=32, Y=3, X=3, pH=1, pW=1)
        p_c3 = ConvProblem(N=4, Hi=12, Wi=12, C=3, K=32, Y=3, X=3, pH=1, pW=1)
        problem, dtype_d, big, extra, arch = {
            63: (p_c3, "fp16", False, {}, "gfx1250"),
            64: (p64, "bf16", True, {"lds_k_outer": True}, "gfx1250"),
            65: (
                p24,
                "fp16",
                False,
                {"lds_k_outer": True, "async_dma": True, "ws_replicas": 1},
                "gfx1250",
            ),
            66: (p64, "fp16", False, {}, "gfx1151"),
        }[idx]
        gfx1250 = arch == "gfx1250"
        kw = dict(
            problem=problem,
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dtype_d),
            tile_m=64 if big else 32,
            tile_n=64 if big else 32,
            tile_k=64 if big else 32,
            warp_m=2 if big else 1,
            warp_n=2 if big else 1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32 if gfx1250 else 16,
            wave_size=32,
            pipeline="mem",
            epilogue="default",
            split_k=4,
            two_stage=True,
        )
        kw.update(extra)
        return WgradConvSpec(**kw), arch

    # ----------------------------------------------------------------
    # Negative cases: these specs must be REJECTED by the validator.
    # The harness (run_emit) expects a ValueError / SystemExit when
    # the config index is >= 200 and "expect_fail=True" is set.
    # ----------------------------------------------------------------
    if idx == 200:
        # Odd C with fp16 split-K -- must raise (packed atomic OOB).
        p = ConvProblem(N=8, Hi=56, Wi=56, C=3, K=64, Y=2, X=2)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=4,
            ),
            "gfx950",
        )
    if idx == 202:
        # 16-bit split_k > 1 on RDNA gfx1151 -- must raise (WMMA split-K is
        # not enabled on gfx1151).
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=16,
                wave_size=32,
                pipeline="mem",
                epilogue="default",
                split_k=4,
            ),
            "gfx1151",
        )
    if idx == 203:
        # two_stage=True with split_k=1 -- must raise ValueError.
        p = ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3)
        return (
            WgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=1,
                two_stage=True,
            ),
            "gfx950",
        )
    if 204 <= idx <= 208:
        from dataclasses import replace

        from kernels.common._conv_implicit_gemm_common import ConvDataSpec

        base, arch = _streamk_spec(21)
        bad = {
            204: (dict(split_k=4), arch),
            205: (dict(), "gfx1250"),
            206: (dict(epilogue="cshuffle"), arch),
            207: (dict(unroll_k=True), arch),
            208: (dict(streamk_reduction="atomic", data=ConvDataSpec()), arch),
        }[idx]
        return replace(base, **bad[0]), bad[1]
    if 73 <= idx <= 88:
        return _tf32_spec(idx)
    if idx >= 55 + _GFX942_3D_OFFSET:
        return _gfx942_3d_any(idx - _GFX942_3D_OFFSET)
    raise SystemExit(f"unknown config index {idx}")


# TF32 compute: fp32 dY / X / dW, each LDS fragment bitcast to vec<tf32xN> for
# the arch's TF32 atom -- BF16x3 emulation on gfx950 (32x32x16, 16x16x32),
# native XF32 on gfx942 (32x32x4, 16x16x8). 64x64x32 tile, 2x2 warps. Keep in
# lockstep with make_cfg_tf32() in conv_implicit_gemm_wgrad_emit.c.
#   73: gfx950 32x32x16, 2-D, mem/default
#   74: gfx950 16x16x32, 2-D, compv4/cshuffle (the scheduling-hint counts)
#   75: gfx942 32x32x4, 2-D, compv4/default
#   76: gfx942 16x16x8, 2-D, mem/cshuffle
#   77: gfx950 32x32x16, 3-D, mem/default
#   78: gfx942 16x16x8, 3-D, compv4/default
#   79: gfx950 16x16x32, split-K=4 (scalar fp32 atomic)
#   80: gfx942 32x32x4, split-K=4, cshuffle atomic epilogue
#   81: gfx950 32x32x16, split-K=4 two-stage
#   82: gfx942 16x16x8, split-K=4 two-stage
#   83: gfx950 16x16x32, stream-K dp_sk linear, groups=3 (partial M tile)
#   84: gfx942 32x32x4, stream-K persistent, atomic reduction
#   85: gfx950 32x32x16, pipeline="basic", lds_k_pad=4 (16 B row stride)
#   86: gfx942 16x16x8, compv4 unroll_k
#   87: gfx950 lds_k_outer: rejected by both engines
#   88: gfx950 async_dma: rejected by both engines
_TF32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
_TF32_P2 = ConvProblem(N=2, Hi=12, Wi=12, C=32, K=96, Y=3, X=3, pH=1, pW=1)
_TF32_P3 = ConvProblem(
    N=1, Di=5, Hi=6, Wi=6, C=16, K=32, Z=3, Y=3, X=3, pD=1, sD=1, dD=1, pH=1, pW=1
)
_TF32_PG = ConvProblem(N=2, Hi=10, Wi=10, C=48, K=120, Y=3, X=3, pH=1, pW=1, groups=3)


def _tf32_spec(idx: int):
    p2, p3, pg = _TF32_P2, _TF32_P3, _TF32_PG
    arch, edge, k, problem, kw = {
        73: ("gfx950", 32, 16, p2, {}),
        74: ("gfx950", 16, 32, p2, dict(pipeline="compv4", epilogue="cshuffle")),
        75: ("gfx942", 32, 4, p2, dict(pipeline="compv4")),
        76: ("gfx942", 16, 8, p2, dict(epilogue="cshuffle")),
        77: ("gfx950", 32, 16, p3, {}),
        78: ("gfx942", 16, 8, p3, dict(pipeline="compv4")),
        79: ("gfx950", 16, 32, p2, dict(split_k=4)),
        80: ("gfx942", 32, 4, p2, dict(split_k=4, epilogue="cshuffle")),
        81: ("gfx950", 32, 16, p2, dict(split_k=4, two_stage=True)),
        82: ("gfx942", 16, 8, p2, dict(split_k=4, two_stage=True)),
        83: ("gfx950", 16, 32, pg, dict(streamk="dp_sk", streamk_ctas=6)),
        84: (
            "gfx942",
            32,
            4,
            p2,
            dict(streamk="persistent", streamk_ctas=6, streamk_reduction="atomic"),
        ),
        85: ("gfx950", 32, 16, p2, dict(pipeline="basic", lds_k_pad=4)),
        86: ("gfx942", 16, 8, p2, dict(pipeline="compv4", unroll_k=True)),
        87: ("gfx950", 32, 16, p2, dict(lds_k_outer=True)),
        88: ("gfx950", 32, 16, p2, dict(async_dma=True)),
    }[idx]
    return (
        WgradConvSpec(
            problem=problem,
            data=_TF32,
            tile_m=64,
            tile_n=64,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=edge,
            warp_tile_n=edge,
            warp_tile_k=k,
            **kw,
        ),
        arch,
    )


_GFX942_3D_OFFSET = 61


def _gfx942_3d_any(idx: int):
    """The gfx942 3-D configs below by their own number (from 55)."""
    if 55 <= idx <= 58:
        return _gfx942_3d_spec(idx)
    if idx in _GFX942_3D_KNOBS:
        return _gfx942_3d_knob_spec(idx)
    if 86 <= idx <= 88:
        return _grouped_cshuffle_spec(idx)
    raise SystemExit(f"unknown config index {idx + _GFX942_3D_OFFSET}")


# Grouped (grid-per-group) cshuffle epilogues on gfx942: cpg=12 (store width 4,
# while C=24 alone would give 8), group*kpg folded into the dW row. Keep in
# lockstep with make_cfg_grouped_cshuffle() in conv_implicit_gemm_wgrad_emit.c.
#   86: split_k=1 cshuffle store, fp16
#   87: split_k=2 cshuffle packed fp16 atomics (block_m_off + group*kpg,
#       M bound group*kpg + kpg)
#   88: 87 with fp32 dW (scalar f32 atomics)
def _grouped_cshuffle_spec(idx: int):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    p = ConvProblem(N=2, Hi=10, Wi=10, C=24, K=48, Y=3, X=3, pH=1, pW=1, groups=2)
    dt_d = "fp32" if idx == 88 else "fp16"
    spec = WgradConvSpec(
        problem=p,
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d=dt_d),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        pipeline="mem",
        epilogue="cshuffle",
        split_k=1 if idx == 86 else 2,
    )
    return spec, "gfx942"


# gfx942 3-D grouped (grid-per-group) configs on the 3x3x3 / pad-1 problem the
# AOT cache builds its grouped wgrad binaries against. Keep in lockstep with
# make_cfg_3d() in conv_implicit_gemm_wgrad_emit.c. The numbers below are
# _gfx942_3d_spec's own; it serves parity config N as its config
# N - _GFX942_3D_OFFSET (they follow configs 0-115).
#   55: bf16, groups=2, t256x256x32 w2x4 a16x16x16, lds_k_pad=4, mem/default
#   56: bf16, groups=2, t128x192x32 w1x4, split_k=2 two-stage (1024 slabs),
#       lds_k_pad=4, waves_per_eu=2
#   57: 55 with fp16 operands, groups=1
#   58: 56 with split_k=2 atomics (no two-stage), ws_replicas default: both
#       engines must reject it (bf16 dW atomics on the 1-wide dW store leave
#       no pair partner)
def _gfx942_3d_spec(idx: int):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    groups = 1 if idx == 57 else 2
    dt = "fp16" if idx == 57 else "bf16"
    p = ConvProblem(
        N=1,
        Di=16,
        Hi=16,
        Wi=16,
        C=128,
        K=128,
        Z=3,
        Y=3,
        X=3,
        sD=1,
        sH=1,
        sW=1,
        pD=1,
        pH=1,
        pW=1,
        dD=1,
        dH=1,
        dW=1,
        groups=groups,
    )
    kw = dict(
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=1,
        lds_k_pad=4,
        pipeline="mem",
        epilogue="default",
    )
    if idx in (55, 57):
        kw.update(tile_m=256, tile_n=256, tile_k=32, warp_m=2, warp_n=4)
    else:
        kw.update(
            tile_m=128,
            tile_n=192,
            tile_k=32,
            warp_m=1,
            warp_n=4,
            split_k=2,
            waves_per_eu=2,
        )
        if idx == 56:
            kw.update(two_stage=True, ws_replicas=1024)
    data = ConvDataSpec(dtype_a=dt, dtype_b=dt, dtype_d=dt)
    return WgradConvSpec(problem=p, data=data, **kw), "gfx942"


# Register-prefetch / addressing / workspace knobs on the 3-D grouped configs:
# (base index, overrides). Keep in lockstep with make_cfg_3d_knobs() in
# conv_implicit_gemm_wgrad_emit.c.
_GFX942_3D_KNOBS = {
    # 59: 56 + pfr1 kp2 xcd6 pfs1 wss1
    59: (56, dict(prefetch_regs=1, lds_kpack=2, xcd_remap=6, pfr_sched=1, ws_store=1)),
    # 60: 59 on w2x2 (wpe3) + m_band 1
    60: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            pfr_sched=1,
            ws_store=1,
            warp_m=2,
            warp_n=2,
            waves_per_eu=3,
            m_band=1,
        ),
    ),
    # 61: 55 + pfr1 kp2 sepa2 kpl8 ppp3
    61: (55, dict(prefetch_regs=1, lds_kpack=2, sep_addr=2, kp_line=8, plain_pp=3)),
    # 62: 61 on w4x2, split_k=2 two-stage (8 slabs) + xcd6 wss1
    62: (
        55,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            sep_addr=2,
            kp_line=8,
            plain_pp=3,
            warp_m=4,
            warp_n=2,
            split_k=2,
            two_stage=True,
            xcd_remap=6,
            ws_store=1,
        ),
    ),
    # 63: 61 on w4x2 + epi_store_fast
    63: (
        55,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            sep_addr=2,
            kp_line=8,
            plain_pp=3,
            warp_m=4,
            warp_n=2,
            epi_store_fast=True,
        ),
    ),
    # 64: 56 + pfr2 (double-buffered tile) kp2
    64: (56, dict(prefetch_regs=2, lds_kpack=2)),
    # 65: 55 + pfr3 (two tiles in flight) sepa1 ilv4
    65: (55, dict(prefetch_regs=3, sep_addr=1, pfr_sched=4)),
    # 66: 61 with plain_pp=1
    66: (55, dict(prefetch_regs=1, lds_kpack=2, sep_addr=2, kp_line=8, plain_pp=1)),
    # 67: 61 with plain_pp=2, no kp_line
    67: (55, dict(prefetch_regs=1, lds_kpack=2, sep_addr=2, plain_pp=2)),
    # 68: 59 with ws_store=2 (bf16 slabs)
    68: (56, dict(prefetch_regs=1, lds_kpack=2, xcd_remap=6, pfr_sched=1, ws_store=2)),
    # 69: 61 with plain_pp=4, pfr3-free sepa1
    69: (55, dict(prefetch_regs=1, lds_kpack=2, sep_addr=1, plain_pp=4)),
    # 70: 59 + xwin 3 (the X window B tile)
    70: (
        56,
        dict(
            prefetch_regs=1, lds_kpack=2, xcd_remap=6, pfr_sched=1, ws_store=1, xwin=3
        ),
    ),
    # 71: 70 on w2x2 (wpe3) + m_band 1
    71: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            pfr_sched=1,
            ws_store=1,
            xwin=3,
            warp_m=2,
            warp_n=2,
            waves_per_eu=3,
            m_band=1,
        ),
    ),
    # 72: w2x2 xwin 3, 2 groups ping-pong sharing the dY tile (xgn2 xpp8)
    72: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            ws_store=1,
            xwin=3,
            warp_m=2,
            warp_n=2,
            xwin_groups=2,
            xwin_pp=8,
            xwin_gn=2,
        ),
    ),
    # 73: t64x192 w1x2, 4 groups ping-pong (xgn2 xpp8 xps1 xrot1)
    73: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            ws_store=1,
            xwin=3,
            tile_m=64,
            warp_m=1,
            warp_n=2,
            xwin_groups=4,
            xwin_pp=8,
            xwin_gn=2,
            xwin_pps=1,
            xwin_rot=1,
        ),
    ),
    # 74: 70 with prefetch_regs=2 (two LDS buffers), no xcd_remap
    74: (56, dict(prefetch_regs=2, lds_kpack=2, ws_store=1, xwin=3)),
    # 75: 70 with prefetch_regs=3 (two tiles in flight) and pfr_sched 2
    75: (56, dict(prefetch_regs=3, lds_kpack=2, pfr_sched=2, xwin=3)),
    # 76: one 8-wave tile ping-pong (w2x4, xpp8 xps3)
    76: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            ws_store=1,
            xwin=3,
            warp_m=2,
            warp_n=4,
            xwin_pp=8,
            xwin_pps=3,
        ),
    ),
    # 77: 2 groups, plain loop, xgn1
    77: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            ws_store=1,
            xwin=3,
            warp_m=2,
            warp_n=2,
            xwin_groups=2,
            xwin_gn=1,
        ),
    ),
    # 78: 73 on the 2-D problem
    78: (
        56,
        dict(
            prefetch_regs=1,
            lds_kpack=2,
            xcd_remap=6,
            ws_store=1,
            xwin=3,
            tile_m=64,
            warp_m=1,
            warp_n=2,
            xwin_groups=4,
            xwin_pp=8,
            xwin_gn=2,
            xwin_pps=1,
            xwin_rot=1,
        ),
    ),
}


# 79-81: xwin_kord (row-fastest K tiles of a plane) on 73 (ping-pong),
# 70 (plain loop) and 78 (2-D).
for _i, _b in ((79, 73), (80, 70), (81, 78)):
    _GFX942_3D_KNOBS[_i] = (
        _GFX942_3D_KNOBS[_b][0],
        dict(_GFX942_3D_KNOBS[_b][1], xwin_kord=1),
    )
# 82-83: xwin_aq (only a slot's leader group stores the shared dY tile) 1 on
# 72 and 2 (pinned packs, exec-masked idle B units) on 73.
for _i, _b, _aq in ((82, 72, 1), (83, 73, 2)):
    _GFX942_3D_KNOBS[_i] = (
        _GFX942_3D_KNOBS[_b][0],
        dict(_GFX942_3D_KNOBS[_b][1], xwin_aq=_aq),
    )
# 84-85: xwin_bq (B load units of 4 voxels) 1 on 72 and 2 on 83.
for _i, _b, _bq in ((84, 72, 1), (85, 83, 2)):
    _GFX942_3D_KNOBS[_i] = (
        _GFX942_3D_KNOBS[_b][0],
        dict(_GFX942_3D_KNOBS[_b][1], xwin_bq=_bq),
    )


def _gfx942_3d_knob_spec(idx: int):
    from dataclasses import replace

    base, kw = _GFX942_3D_KNOBS[idx]
    spec, arch = _gfx942_3d_spec(base)
    if idx in (78, 81):
        # the 2-D twin of the 3-D grouped probe
        kw = dict(
            kw,
            problem=ConvProblem(
                N=1,
                Hi=16,
                Wi=16,
                C=128,
                K=128,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                groups=2,
            ),
        )
    return replace(spec, **kw), arch


# (problem kwargs, data dtypes (a/b, d), atom edge, streamk, reduction, ctas, arch)
_STREAMK_CFGS = {
    21: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp16"),
        32,
        "dp_sk",
        "linear",
        16,
        "gfx950",
    ),
    22: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp16"),
        32,
        "dp_sk",
        "tree",
        16,
        "gfx950",
    ),
    23: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp32"),
        32,
        "dp_sk",
        "atomic",
        4,
        "gfx950",
    ),
    24: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp16"),
        32,
        "dp_sk",
        "workspace",
        4,
        "gfx950",
    ),
    25: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp16"),
        16,
        "persistent",
        "linear",
        4,
        "gfx942",
    ),
    26: (
        dict(N=4, Hi=28, Wi=28, C=96, K=120, Y=3, X=3, pH=1, pW=1, groups=3),
        ("fp16", "fp16"),
        32,
        "dp_sk",
        "linear",
        6,
        "gfx950",
    ),
    27: (
        dict(N=4, Hi=28, Wi=28, C=64, K=128, Y=3, X=3, pH=1, pW=1, groups=2),
        ("fp16", "bf16"),
        32,
        "persistent",
        "tree",
        5,
        "gfx950",
    ),
    28: (
        dict(N=4, Hi=28, Wi=28, C=64, K=128, Y=3, X=3, pH=1, pW=1, groups=2),
        ("fp16", "fp32"),
        32,
        "persistent",
        "atomic",
        3,
        "gfx950",
    ),
    29: (
        dict(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        ("fp16", "fp16"),
        16,
        "persistent",
        "workspace",
        6,
        "gfx942",
    ),
}


def _streamk_spec(idx: int):
    """Stream-K configs; mirrored field-for-field by the C emitter."""
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    prob, (dt_ab, dt_d), edge, mode, reduction, ctas, arch = _STREAMK_CFGS[idx]
    return (
        WgradConvSpec(
            problem=ConvProblem(**prob),
            data=ConvDataSpec(dtype_a=dt_ab, dtype_b=dt_ab, dtype_d=dt_d),
            tile_m=64,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=edge,
            warp_tile_n=edge,
            warp_tile_k=16,
            pipeline="mem",
            epilogue="default",
            streamk=mode,
            streamk_reduction=reduction,
            streamk_ctas=ctas,
        ),
        arch,
    )


def main() -> int:
    return run_emit(
        _spec,
        build_implicit_gemm_conv_wgrad,
        usage="usage: conv_implicit_gemm_wgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
