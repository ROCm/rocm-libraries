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
#         the K-outer tile (87, staged pre-split) and the async_dma
#         refusal (see _tf32_spec)
#   89-100 -- prefetch_global_regs=True on a base config (see _PGR_BASES): the
#         register-prefetch K loop across mem/compv3/compv4, M-outer and
#         K-outer, the cshuffle epilogue with split_k = 1 and the packed fp16 /
#         bf16 atomic, two-stage into fp16 and bf16 dW, and the 16x16x32 atom
#         on a 128x128 tile; 96 and 98-100 pair it with async_dma,
#         prefetch_addr, WMMA and stream-K, which both engines must reject;
#         97 with unroll_k, the overlapped two-buffer loop.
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
#   109-114 -- fp32 A/B on the K-outer tile (the fp32 MFMA atoms read their
#         one-element fragments in place, no transpose read; see _KOUTER_FP32):
#         two-stage split-K on the 16x16x4 atom (109) and on the 32x32x2 atom
#         under compv4 (110), the register-prefetch loop (111), a pointwise
#         144-wide tile under prefetch_addr (112: the 16-wide atom's pads of 0
#         and 16), the cshuffle fp32 split-K atomic (113), and an explicit
#         lds_k_pad, which both engines must reject (114); TF32 on the
#         16x16x32 atom (115, staged pre-split; config 87 is the 32x32x16 one).
#   116-119 -- TF32 pre-split K-outer tiles (_wgrad_tf32_presplit) on the loops
#         the gfx950 cache builds: prefetch_addr (116), its compv3
#         register_prefetch form (117), two-stage split-K under compv3 and
#         prefetch_addr on the 16x16x32 atom (118), and 3-D split-K atomic (119).
#   120-124 -- uniform_k_decode=True (the per-tile reduction decode of the dY /
#         X loads, see _ukd_spec): 3-D fp32 K-outer split-K atomic under compv4
#         and prefetch_addr (120), 2-D fp32 two-stage under the register-
#         prefetch loop (121), 3-D TF32 pre-split under prefetch_addr (122), a
#         stride-2 3-D fp16 M-outer unroll_k tile (123), and Wo < tile_k, which
#         both engines must reject (124).
#   125-127 -- xcd_tile_order=True (the XCD-contiguous tile walk): on config
#         120 (split-K atomic, ukd), on config 121 (two-stage, register
#         prefetch), and with chiplet_swizzle, which both engines must reject.
#   128-131 -- the pre-split tiles on the overlapped register-prefetch loop
#         (prefetch_global_regs + unroll_k; next tile split between the
#         MFMAs, two LDS buffers): the plain loop over an odd tile count
#         (128), split-K atomic (129, the zero-filled redirect past the slice
#         end), two-stage under compv3 on the 16x16x32 atom (130) and 3-D
#         split-K into the cshuffle epilogue (131).
#   132-141 -- TF32 global pre-split operands (tf32_global_presplit_a / _b,
#         A = dY, B = X; see _gps_spec): on config 116 (prefetch_addr) A and B
#         (132), A only (133), B only (134); the overlapped register-prefetch
#         loop A and B (135, config 128) and two-stage on the 16x16x32 atom B
#         only (136, config 130); 3-D uniform decode A and B (137, config 122);
#         3-D split-K with 2-wide loads (138, the one-word unpack) and 2-D with
#         1-wide loads (139, the scalar unpack), A and B; and the M-outer TF32
#         tile (140, config 73) and fp32 (141, config 109), which both engines
#         must reject.
#   142-145 -- zero_flag (the in-kernel dW clear, see _zf_spec): a 1x1 K=3
#         fp32 16x64x32 split-K atomic compv3 + prefetch_addr tile (142),
#         config 113 (cshuffle split-K atomic, 143), 142 under TF32 (144), and
#         the two-stage config 109, which both engines must reject (145).
#   146-152 -- x_halo_image (the zero-halo X image, see _hlo_spec): uniform
#         decode on config 120 (146), config 121 (2-D, register-prefetch, 147),
#         config 122 with a pre-split X (148), config 123 (strided, unroll_k,
#         149), config 120 with the XCD tile walk (150), config 120 without
#         uniform decode, which both engines must reject (151), and config 124
#         (Wo == tile_k, 152).
#   (Grouped wgrad reaches the C++ engine only through stream-K. The
#    async loop's copy carries no element type, only its zero-fill does. The stream-K
#    partition and CTA pool are kernargs, so no case varies them. async_dma is
#    rejected with stream-K, and so is prefetch_addr.)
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
# 0-152, so run_diff.py stops at the shared END before reaching 200+; these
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
    97: (18, {}),  # + unroll_k: the overlapped two-buffer loop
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


# fp32 K-outer configs: index -> WgradConvSpec overrides on an fp32 two-stage
# split-K base (3x3, N8 56x56 C=K=64, 64x64x16 tile, 2x2 warps, 16x16x4 atom).
_KOUTER_FP32 = {
    109: {},
    110: dict(
        tile_m=128,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=2,
        pipeline="compv4",
    ),
    111: dict(pipeline="compv3", prefetch_global_regs=True),
    112: dict(
        problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=144, Y=1, X=1),
        tile_m=144,
        warp_m=1,
        prefetch_addr=True,
    ),
    113: dict(
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=2,
        tile_k=32,
        epilogue="cshuffle",
        split_k=2,
        two_stage=False,
    ),
    114: dict(lds_k_pad=4),
    # TF32 (gfx950 BF16x3) on the K-outer tile: each 8-element fragment is
    # eight single-element reads down k.
    115: dict(
        data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
        warp_tile_k=32,
        tile_k=32,
    ),
}


def _kouter_fp32_spec(idx: int):
    kw = dict(
        problem=ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3),
        data=ConvDataSpec(dtype_a="fp32", dtype_b="fp32", dtype_d="fp32"),
        tile_m=64,
        tile_n=64,
        tile_k=16,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=4,
        pipeline="mem",
        epilogue="default",
        split_k=4,
        two_stage=True,
        lds_k_outer=True,
    )
    kw.update(_KOUTER_FP32[idx])
    return WgradConvSpec(**kw), "gfx950"


def _spec(idx: int):
    """Return (spec, arch) for config index `idx`.

    For negative cases (idx >= 200) the spec is expected to raise ValueError
    when built (run this file with that index to confirm it raises). These are
    illustrative of the validator contract; no differential harness consumes
    them (see the module header).
    """
    if idx in _KOUTER_FP32:
        return _kouter_fp32_spec(idx)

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
    if 116 <= idx <= 119:
        return _tf32_presplit_spec(idx)
    if 120 <= idx <= 124:
        return _ukd_spec(idx)
    if 125 <= idx <= 127:
        from dataclasses import replace

        spec, arch = _ukd_spec({125: 120, 126: 121, 127: 120}[idx])
        extra = {"chiplet_swizzle": True} if idx == 127 else {}
        return replace(spec, xcd_tile_order=True, **extra), arch
    if 128 <= idx <= 131:
        return _tf32_overlap_spec(idx)
    if 132 <= idx <= 141:
        return _gps_spec(idx)
    if 142 <= idx <= 145:
        return _zf_spec(idx)
    if 146 <= idx <= 152:
        return _hlo_spec(idx)
    raise SystemExit(f"unknown config index {idx}")


def _hlo_spec(idx: int):
    """Configs 146-152: x_halo_image on the uniform-decode loops. Keep in
    lockstep with make_hlo_cfg() in conv_implicit_gemm_wgrad_emit.c."""
    from dataclasses import replace

    base = {146: 120, 147: 121, 148: 122, 149: 123, 150: 120, 151: 120, 152: 124}[idx]
    spec, arch = _ukd_spec(base)
    kw = {}
    if idx == 148:
        kw["tf32_global_presplit_b"] = True
    if idx == 150:
        kw["xcd_tile_order"] = True
    if idx == 151:
        kw["uniform_k_decode"] = False
    return replace(spec, x_halo_image=True, **kw), arch


def _zf_spec(idx: int):
    """Configs 142-145: zero_flag (the in-kernel dW clear).

    142: a 1x1 K=3 fp32 16x64x32 split-K atomic compv3 + prefetch_addr tile
    (config 109's base); 143: config 113 (cshuffle split-K atomic); 144: 142
    under TF32; 145: the two-stage config 109, which both engines must
    reject. Keep in lockstep with make_zf_cfg() in
    conv_implicit_gemm_wgrad_emit.c."""
    from dataclasses import replace

    spec, arch = _kouter_fp32_spec(113 if idx == 143 else 109)
    if idx in (142, 144):
        spec = replace(
            spec,
            problem=ConvProblem(N=16, Hi=25, Wi=25, C=256, K=3, Y=1, X=1),
            tile_m=16,
            tile_k=32,
            warp_m=1,
            warp_n=4,
            pipeline="compv3",
            split_k=2,
            two_stage=False,
            prefetch_addr=True,
        )
        if idx == 144:
            spec = replace(
                spec,
                data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                warp_tile_k=32,
            )
    return replace(spec, zero_flag=True), arch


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
#   87: gfx950 lds_k_outer: the K-outer tile, staged pre-split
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


def _tf32_presplit_spec(idx: int):
    """Configs 116-119: config 87 (TF32 K-outer, pre-split) on other loops."""
    spec, arch = _tf32_spec(87)
    kw = {
        116: dict(prefetch_addr=True),
        117: dict(prefetch_addr=True, register_prefetch=True, pipeline="compv3"),
        118: dict(
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            split_k=4,
            two_stage=True,
            pipeline="compv3",
            prefetch_addr=True,
        ),
        119: dict(problem=_TF32_P3, split_k=2),
    }[idx]
    from dataclasses import replace

    return replace(spec, **kw), arch


_UKD_P3 = ConvProblem(
    N=1, Di=4, Hi=5, Wi=20, C=16, K=32, Z=3, Y=3, X=3, pD=1, sD=1, dD=1, pH=1, pW=1
)


def _ukd_spec(idx: int):
    """Configs 120-124: uniform_k_decode on the loops the gfx950 cache builds.
    Keep in lockstep with make_ukd_cfg() in conv_implicit_gemm_wgrad_emit.c."""
    from dataclasses import replace

    if idx in (120, 124):
        spec, arch = _kouter_fp32_spec(109)
        spec = replace(
            spec,
            problem=_UKD_P3 if idx == 120 else replace(_UKD_P3, Wi=8),
            split_k=2,
            two_stage=False,
            pipeline="compv4",
            prefetch_addr=True,
        )
    elif idx == 121:
        spec, arch = _kouter_fp32_spec(109)
        spec = replace(spec, pipeline="compv3", prefetch_global_regs=True)
    elif idx == 122:
        spec, arch = _tf32_presplit_spec(116)
        spec = replace(spec, problem=replace(_TF32_P3, Wi=40))
    else:
        spec, arch = _spec(8)
        spec = replace(
            spec,
            problem=ConvProblem(
                N=1,
                Di=9,
                Hi=9,
                Wi=130,
                C=16,
                K=32,
                Z=3,
                Y=3,
                X=3,
                sD=2,
                sH=2,
                sW=2,
                pD=1,
                pH=1,
                pW=1,
                dD=1,
            ),
            unroll_k=True,
        )
    return replace(spec, uniform_k_decode=True), arch


def _tf32_overlap_spec(idx: int):
    """Configs 128-131: config 87 (TF32 K-outer, pre-split) on the overlapped
    register-prefetch loop (prefetch_global_regs + unroll_k)."""
    spec, arch = _tf32_spec(87)
    ov = dict(prefetch_global_regs=True, unroll_k=True)
    kw = {
        128: dict(ov),
        129: dict(ov, split_k=4),
        130: dict(
            ov,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            split_k=4,
            two_stage=True,
            pipeline="compv3",
        ),
        131: dict(ov, problem=_TF32_P3, split_k=2, epilogue="cshuffle"),
    }[idx]
    from dataclasses import replace

    return replace(spec, **kw), arch


def _gps_spec(idx: int):
    """Configs 132-141: TF32 global pre-split operands on the pre-split loops.
    Keep in lockstep with make_cfg_gps() in conv_implicit_gemm_wgrad_emit.c."""
    from dataclasses import replace

    base, a, b, kw = {
        132: (116, True, True, {}),
        133: (116, True, False, {}),
        134: (116, False, True, {}),
        135: (128, True, True, {}),
        136: (130, False, True, {}),
        137: (122, True, True, {}),
        138: (119, True, True, dict(vector_size_a=2, vector_size_b=2)),
        139: (87, True, True, dict(vector_size_a=1, vector_size_b=1)),
        140: (73, False, True, {}),
        141: (109, True, False, {}),
    }[idx]
    spec, arch = _spec(base)
    return (
        replace(spec, tf32_global_presplit_a=a, tf32_global_presplit_b=b, **kw),
        arch,
    )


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
