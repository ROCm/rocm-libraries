#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_implicit_gemm_dgrad_emit.py -- Python reference emitter for
# the implicit-GEMM backward-data convolution parity harness.  Selects one of N
# sampled spec configs by argv[1], builds the DgradConvSpec, calls
# build_implicit_gemm_conv_dgrad(spec, arch=<cfg arch>) and prints
# lower_kernel_to_llvm(arch=<cfg arch>) to stdout so it can be byte-compared
# with the C emitter conv_implicit_gemm_dgrad_emit.c.
from dataclasses import replace

from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
)
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from _emit_common import run_emit


# The knob configs both engines must reject, with the reason each one pins:
# run_diff requires the regex in both engines' stderr (BOTH_REJECTED alone
# would accept any reason, or a rule both engines dropped).
_EXPECTED_REJECTIONS = {
    75: r"prefetch_global_regs needs the uniform_k_decode loop",
    76: r"patch with split_k > 1 needs the cshuffle epilogue",
    77: r"dgrad does not implement chiplet_swizzle",
    107: r"prefetch_global_regs is a wave64 MFMA K loop",
    120: r"patch out_nchw is the filter width: X=4, out_nchw=2",
}


def _cp(N, Hi, Wi, C, K, Y, X, sH=1, sW=1, pH=0, pW=0, dH=1, dW=1, groups=1):
    return ConvProblem(
        N=N,
        Hi=Hi,
        Wi=Wi,
        C=C,
        K=K,
        Y=Y,
        X=X,
        sH=sH,
        sW=sW,
        pH=pH,
        pW=pW,
        dH=dH,
        dW=dW,
        groups=groups,
    )


def _spec(idx: int):
    """Return (spec, arch) for config index `idx`."""

    # Config 0: baseline stride=1, default tile geometry, gfx950
    if idx == 0:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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

    # Config 1: larger tile, compv4 pipeline, gfx950
    if idx == 1:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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

    # Config 2: cshuffle epilogue, gfx950
    if idx == 2:
        p = _cp(N=16, Hi=112, Wi=112, C=128, K=128, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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

    # Config 3: async_dma pipeline, gfx950
    if idx == 3:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                async_dma=True,
            ),
            "gfx950",
        )

    # Config 4: 1×1 filter (no spatial reduction), gfx950
    if idx == 4:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=1, X=1)
        return (
            DgradConvSpec(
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

    # Config 5: stride=2, pad=1, 3×3 — tilde path (2×2 = 4 sub-GEMMs), gfx950
    if idx == 5:
        p = _cp(N=4, Hi=28, Wi=28, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        return (
            DgradConvSpec(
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

    # Config 6: stride=2, pad=1, 4×4 — JIRA ticket scope, gfx950
    if idx == 6:
        p = _cp(N=4, Hi=28, Wi=28, C=64, K=64, Y=4, X=4, sH=2, sW=2, pH=1, pW=1)
        return (
            DgradConvSpec(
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

    # Config 7: split_k=2, stride=1, gfx950
    if idx == 7:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
            ),
            "gfx950",
        )

    # Config 8: WMMA wave32, gfx1151
    if idx == 8:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
            "gfx1151",
        )

    # Config 9: WMMA wave32, gfx1201
    if idx == 9:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
            "gfx1201",
        )

    # Config 10: chiplet_swizzle, gfx950
    if idx == 10:
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                chiplet_swizzle=True,
                chiplet_wgm=8,
                chiplet_num_xcds=8,
                chiplet_chunk_size=64,
            ),
            "gfx950",
        )

    if idx == 11:
        # K-outer B tile + ds_read_tr16_b64 transpose read, 32x32x16 atom.
        # cshuffle deliberately: the validator rejects 16-bit dtype_d with the
        # default epilogue, and a rejected config lands as BOTH_REJECTED, which
        # the gate counts as a pass -- it would compare nothing.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
                lds_k_outer=True,
            ),
            "gfx950",
        )

    if idx == 12:
        # Same path on the 16x16x16 atom, where b_frag_len is 4 rather than 8:
        # one ds_read_tr16_b64 per fragment instead of two. Pins the per-atom
        # fragment length -- hardcoding 8 reads past the end of the tile.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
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
                lds_k_outer=True,
            ),
            "gfx950",
        )

    if idx == 13:
        # gfx1250 wave32 WMMA 16x16x32 K-outer. The shared transpose-read helper
        # takes its wave32 branch here and lowers to ds_load_tr16_b128 (8 per
        # lane), so a 16-element fragment is two reads. Configs 11 and 12 are
        # both wave64, so without this the dgrad wave32 path shipped with no
        # cross-engine coverage at all.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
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

    if idx == 14:
        # Rejected by both validators: an explicit vector_size_a of 8 on a
        # 16x32 dY tile gives 64 chunks for a 128-thread block, which the
        # loader cannot split evenly (coalesced_load_reason).
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=16,
                tile_n=32,
                tile_k=32,
                warp_m=1,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                pipeline="mem",
                epilogue="default",
                vector_size_a=8,
            ),
            "gfx950",
        )

    if idx == 15:
        # uniform_k_decode, stride 1: the per-tile decode loop plus the plain
        # fallback loop, sharing one MFMA phase.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 16:
        # uniform_k_decode on the strided tilde path with the K-outer B tile
        # (the swapped W descriptor) and the cshuffle epilogue.
        p = _cp(N=4, Hi=28, Wi=28, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv3",
                epilogue="cshuffle",
                lds_k_outer=True,
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 17:
        # uniform_k_decode with split-K: the decode starts from a non-zero
        # k_lo, and the B (y, x) test zeroes the tiles past gemm_k.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=2,
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 18:
        # uniform_k_decode on a pointwise problem: the fallback loop keeps the
        # pointwise descriptors, the decode loop does not use them.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=1, X=1)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 19:
        # uniform_k_decode on WMMA wave32: the shared MFMA phase takes its
        # WMMA branch in both loops.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx1201",
        )

    if idx == 20:
        # Rejected by both validators: the wavelet pipeline has its own K
        # loop, so uniform_k_decode would only rename the kernel.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                wave_size=32,
                pipeline="wavelet",
                epilogue="default",
                uniform_k_decode=True,
            ),
            "gfx1250",
        )

    # Configs 21-33: grouped convolution (groups > 1). The conv group rides
    # blockIdx.y; the reduction decodes by kpg, the dY/W channel is offset by
    # g*kpg, W's channel stride is cpg and dX's channel is offset by g*cpg.
    # Every epilogue leaf, the uniform_k_decode loop and the per-group vector
    # widths are covered, plus the two grouped rejections. All use fp16
    # operands: the C++ tile loader stages through f16-typed LDS stores, so a
    # bf16 operand differs from Python in that IR type alone, grouped or not.

    if idx == 21:
        # Grouped stride 1, direct epilogue.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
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

    if idx == 22:
        # Grouped stride 1 with uniform_k_decode: the decode divides by kpg,
        # and both per-tile offsets carry the group's output-channel base.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 23:
        # Grouped cshuffle with cpg = kpg = 6: the load and store widths
        # follow the per-group channel run (2), not the dense C (8).
        p = _cp(N=4, Hi=28, Wi=28, C=24, K=24, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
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

    if idx == 24:
        # Grouped uniform_k_decode with the K-outer B tile and cshuffle.
        p = _cp(N=8, Hi=28, Wi=28, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
                lds_k_outer=True,
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 25:
        # Grouped stride 2: the tilde path with the direct tilde epilogue.
        p = _cp(
            N=4, Hi=28, Wi=28, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, groups=4
        )
        return (
            DgradConvSpec(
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

    if idx == 26:
        # Grouped stride 2 with uniform_k_decode and the tilde cshuffle
        # epilogue. cpg = 12, so the tilde store is 4 wide: it follows the
        # per-group channel run like the stride-1 cshuffle, not a fixed 8.
        p = _cp(
            N=4, Hi=28, Wi=28, C=24, K=24, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, groups=2
        )
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv3",
                epilogue="cshuffle",
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 27:
        # Grouped split-K with uniform_k_decode: the packed fp16 atomic
        # epilogue on the absolute dX channel.
        p = _cp(N=8, Hi=28, Wi=28, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=2,
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 28:
        # Grouped split-K on the strided tilde path (packed fp16 atomics).
        p = _cp(
            N=4, Hi=28, Wi=28, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, groups=4
        )
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=2,
            ),
            "gfx950",
        )

    if idx == 29:
        # Grouped 1x1 with uniform_k_decode: a grouped problem never takes
        # the ungrouped pointwise fast path.
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=1, X=1, groups=4)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 30:
        # Grouped WMMA wave32 stride 1 with uniform_k_decode (the WMMA direct
        # epilogue).
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx1201",
        )

    if idx == 31:
        # Grouped WMMA wave32 stride 2 (the WMMA tilde direct epilogue).
        p = _cp(
            N=4, Hi=28, Wi=28, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, groups=4
        )
        return (
            DgradConvSpec(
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
            "gfx1201",
        )

    if idx == 32:
        # Grouped depthwise (channels-per-group == 1): a one-column GEMM per
        # group, every operand scalar. cshuffle so the config is accepted (the
        # default epilogue rejects a 16-bit dX).
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=64)
        return (
            DgradConvSpec(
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

    if idx == 33:
        # Rejected by both validators: packed fp16 split-K atomics need an even
        # channels-per-group (C = 12 is even, cpg = 3 is not).
        p = _cp(N=8, Hi=56, Wi=56, C=12, K=12, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                split_k=2,
            ),
            "gfx950",
        )

    if idx == 34:
        # patch: a patch embedding (stride == filter, no padding) as one GEMM
        # over the filter's (y, x, c) -- the tilde cshuffle store splits each
        # column into a filter row and its run of X*C.
        p = _cp(N=4, Hi=32, Wi=32, C=3, K=64, Y=4, X=4, sH=4, sW=4)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                pipeline="mem",
                epilogue="cshuffle",
                vector_size_a=8,
                vector_size_b=4,
                vector_size_c=4,
                lds_k_outer=True,
                uniform_k_decode=True,
                patch=True,
            ),
            "gfx950",
        )

    if idx == 35:
        # patch with the scalar (default) tilde store and stride > filter.
        p = _cp(N=2, Hi=30, Wi=30, C=4, K=32, Y=2, X=2, sH=3, sW=3)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="default",
                patch=True,
            ),
            "gfx950",
        )

    # Configs 36-39: validator hardening. 36 and 37 are rejected by both
    # validators; 38 and 39 are accepted and built.
    if idx == 36:
        # Rejected: the dgrad builder has no K-unrolled loop (unroll_k used to
        # be accepted and silently ignored).
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                unroll_k=True,
            ),
            "gfx950",
        )

    if idx == 37:
        # Rejected: 1x2 warps of the 16x16x32 atom on a 256x256 tile hold 512
        # fp32 accumulators per lane (> 256, the whole register file).
        p = _cp(N=4, Hi=12, Wi=12, C=384, K=384, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=256,
                tile_n=256,
                tile_k=64,
                warp_m=1,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                pipeline="mem",
                epilogue="default",
            ),
            "gfx950",
        )

    if idx == 38:
        # Accepted: compv4 is charged one A and one B tile (the builder never
        # double-buffers), so a 128x128x64 tile fits gfx942's LDS; a doubled
        # charge rejected it.
        p = _cp(N=4, Hi=28, Wi=28, C=128, K=128, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=8,
                pipeline="compv4",
                epilogue="default",
            ),
            "gfx942",
        )

    if idx == 39:
        # Accepted: a non-default A row pad (lds_k_pad=0) reaches the kernel
        # name ("_kp0").
        p = _cp(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                lds_k_pad=0,
            ),
            "gfx950",
        )

    # Configs 40-43: stride 1 builds its single tilde record from the
    # kernargs (DgradConvSpec.folds_sub_gemm_record), at every dilation, pad,
    # filter and grouping; configs 0, 4 and 21-24 fold too.
    if idx == 40:
        # Stride 1, dilation 2: folded record, tilde epilogue (a_embed = -dH).
        p = _cp(N=4, Hi=20, Wi=20, C=64, K=64, Y=3, X=3, pH=2, pW=2, dH=2, dW=2)
        return (
            DgradConvSpec(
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
                uniform_k_decode=True,
            ),
            "gfx950",
        )

    if idx == 41:
        # Grouped 5x5, pad 0 (Ho < Hi): the AOT shape of an entry --
        # K-outer, uniform_k_decode, cshuffle, explicit widths.
        p = _cp(N=2, Hi=24, Wi=20, C=128, K=256, Y=5, X=5, groups=2)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=128,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv3",
                epilogue="cshuffle",
                lds_k_outer=True,
                uniform_k_decode=True,
                vector_size_a=8,
                vector_size_b=8,
                vector_size_c=8,
            ),
            "gfx950",
        )

    if idx == 42:
        # Stride 1 split-K: the folded gemm_k_padded rounds dg_K up to
        # tile_k * split_k in the kernel.
        p = _cp(N=4, Hi=14, Wi=14, C=64, K=96, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="mem",
                epilogue="cshuffle",
                split_k=2,
            ),
            "gfx950",
        )

    if idx == 43:
        # gfx942, grouped 1x3 filter with pad (0, 1).
        p = _cp(N=2, Hi=12, Wi=16, C=64, K=128, Y=1, X=3, pH=0, pW=1, groups=4)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=8,
                pipeline="mem",
                epilogue="default",
            ),
            "gfx942",
        )

    # Configs 44-48: the tap-outer K loop (DgradConvSpec.tap_outer_k).
    # 44-46 build; 47 and 48 are rejected by both validators (the loop has no
    # fallback for a problem it cannot compute).
    if idx == 44:
        # Grouped 3x3: the AOT shape of an entry (K-outer, cshuffle, widths).
        p = _cp(N=2, Hi=14, Wi=14, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2)
        return (
            DgradConvSpec(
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
                vector_size_a=8,
                vector_size_b=8,
                vector_size_c=8,
                tap_outer_k=True,
            ),
            "gfx950",
        )

    if idx == 45:
        # Ungrouped 5x5, pad 2, M-outer, several chunks per tap.
        p = _cp(N=2, Hi=13, Wi=9, C=64, K=128, Y=5, X=5, pH=2, pW=2)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv4",
                epilogue="default",
                tap_outer_k=True,
            ),
            "gfx950",
        )

    if idx == 46:
        # gfx942, grouped 1x3 filter with pad (0, 1).
        p = _cp(N=2, Hi=12, Wi=16, C=64, K=128, Y=1, X=3, pH=0, pW=1, groups=4)
        return (
            DgradConvSpec(
                problem=p,
                tile_m=64,
                tile_n=64,
                tile_k=32,
                warp_m=2,
                warp_n=2,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=8,
                pipeline="mem",
                epilogue="default",
                tap_outer_k=True,
            ),
            "gfx942",
        )

    if idx == 47:
        # Rejected: kpg = 96 is not a multiple of tile_k = 64.
        p = _cp(N=2, Hi=14, Wi=14, C=64, K=96, Y=3, X=3, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                tap_outer_k=True,
            ),
            "gfx950",
        )

    if idx == 48:
        # Rejected: stride 2 (the tilde slice is not the plain filter tap).
        p = _cp(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        return (
            DgradConvSpec(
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
                tap_outer_k=True,
            ),
            "gfx950",
        )

    # Configs 49-50: the XCD-contiguous tile order of grouped stride-1
    # kernels on gfx950 (DgradConvSpec.xcd_tile_order); 49 emits the remap
    # (the default), 50 is the launch-order A/B build.
    if idx in (49, 50):
        p = _cp(N=1, Hi=8, Wi=8, C=256, K=256, Y=3, X=3, pH=1, pW=1, groups=4)
        return (
            DgradConvSpec(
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
                xcd_tile_order=(idx == 49),
            ),
            "gfx950",
        )

    # Configs 51-56: the dY halo mode of the tap-outer loop (dy_halo).
    # 51-54 build; 55 (no tap-outer loop) and 56 (Wo > halo_max_wo) are
    # rejected by both validators.
    halo = {
        51: (
            _cp(N=2, Hi=10, Wi=14, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2),
            {
                "epilogue": "cshuffle",
                "lds_k_outer": True,
                "vector_size_a": 8,
                "vector_size_b": 8,
                "vector_size_c": 8,
                "dy_halo": 2,
                "halo_max_wo": 16,
            },
        ),
        52: (
            _cp(N=1, Hi=9, Wi=20, C=64, K=128, Y=5, X=5, pH=2, pW=2),
            {
                "tile_m": 128,
                "warp_m": 4,
                "warp_n": 1,
                "lds_k_outer": True,
                "dy_halo": 1,
                "dy_halo_setprio": 1,
                "dy_halo_kouter_pad": 32,
                "halo_max_wo": 32,
            },
        ),
        53: (
            _cp(N=2, Hi=8, Wi=8, C=64, K=64, Y=7, X=7, pH=3, pW=3),
            {
                "tile_m": 256,
                "warp_m": 4,
                "warp_n": 1,
                "epilogue": "cshuffle",
                "lds_k_outer": True,
                "dy_halo": 2,
                "dy_halo_setprio": 2,
                "halo_max_wo": 8,
            },
        ),
        54: (
            _cp(N=1, Hi=6, Wi=19, C=256, K=256, Y=3, X=5, pH=1, pW=2, groups=4),
            {"dy_halo": 2, "halo_max_wo": 24},
        ),
        55: (
            _cp(N=2, Hi=10, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            {
                "lds_k_outer": True,
                "dy_halo": 2,
                "halo_max_wo": 16,
                "tap_outer_k": False,
            },
        ),
        56: (
            _cp(N=2, Hi=10, Wi=40, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            {"lds_k_outer": True, "dy_halo": 2, "halo_max_wo": 32},
        ),
    }
    if idx in halo:
        p, kw = halo[idx]
        base = {
            "problem": p,
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 64,
            "warp_m": 2,
            "warp_n": 2,
            "warp_tile_m": 32,
            "warp_tile_n": 32,
            "warp_tile_k": 16,
            "pipeline": "mem",
            "epilogue": "default",
            "tap_outer_k": True,
        }
        base.update(kw)
        return DgradConvSpec(**base), "gfx950"

    if 57 <= idx <= 66:
        return _tf32_spec(idx)
    if 67 <= idx <= 70:
        return _split_k_cshuffle_spec(idx)
    if 71 <= idx <= 77:
        return _ukd_patch_knob_spec(idx)
    if 78 <= idx <= 91:
        return _reg_knob_spec(idx)
    if 92 <= idx <= 106:
        return _gfx950_knob_spec(idx)
    if idx == 107:
        # Config 19 (uniform_k_decode on the gfx1201 wave32 WMMA loop) with
        # prefetch_global_regs: rejected by both engines (a wave64 MFMA loop).
        spec, arch = _spec(19)
        return replace(spec, prefetch_global_regs=True), arch
    if 108 <= idx <= 120:
        return _out_nchw_spec(idx)

    raise SystemExit(f"unknown config index {idx}")


# TF32 compute (ConvDataSpec(mma_dtype="tf32")): fp32 dY / W / dX, each LDS
# fragment bitcast to vec<tf32xN> for the arch's TF32 atom -- native XF32 on
# gfx942 (16x16x8, 32x32x4), BF16x3 emulation on gfx950 (16x16x32, 32x32x16).
# N=2 16x16 C=K=64 3x3 pad 1, 64x64 tile, 2x2 warps. Keep in lockstep with
# make_cfg_tf32() in conv_implicit_gemm_dgrad_emit.c.
#   57: gfx950 16x16x32, stride 1, mem/default
#   58: gfx950 32x32x16, stride 2 (tilde sub-GEMMs), compv4/cshuffle
#   59: gfx942 16x16x8, stride 1, compv3/cshuffle
#   60: gfx942 32x32x4, stride 2, mem/default
#   61: gfx950 16x16x32, stride 2, split_k=2 (atomic fp32 dX), cshuffle
#   62: gfx942 16x16x8, stride 1, groups=2, split_k=2
#   63: gfx950 16x16x32, stride 1, tap_outer_k + dy_halo=2
#   64: gfx942 32x32x4, stride 2, uniform_k_decode, compv4
#   65: gfx950 lds_k_outer: rejected by both engines
#   66: gfx950 with gfx942's 16x16x8 atom: rejected by both engines
_TF32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")


def _tf32_spec(idx: int):
    arch, wt, tile_k, stride, kw = {
        57: ("gfx950", (16, 16, 32), 64, 1, {}),
        58: (
            "gfx950",
            (32, 32, 16),
            32,
            2,
            dict(pipeline="compv4", epilogue="cshuffle"),
        ),
        59: (
            "gfx942",
            (16, 16, 8),
            32,
            1,
            dict(pipeline="compv3", epilogue="cshuffle"),
        ),
        60: ("gfx942", (32, 32, 4), 32, 2, {}),
        61: ("gfx950", (16, 16, 32), 64, 2, dict(split_k=2, epilogue="cshuffle")),
        62: ("gfx942", (16, 16, 8), 32, 1, dict(split_k=2)),
        63: (
            "gfx950",
            (16, 16, 32),
            64,
            1,
            dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16),
        ),
        64: (
            "gfx942",
            (32, 32, 4),
            32,
            2,
            dict(uniform_k_decode=True, pipeline="compv4"),
        ),
        65: ("gfx950", (16, 16, 32), 64, 1, dict(lds_k_outer=True)),
        66: ("gfx950", (16, 16, 8), 32, 1, {}),
    }[idx]
    groups = 2 if idx == 62 else 1
    base = {
        "problem": _cp(
            N=2,
            Hi=16,
            Wi=16,
            C=64 * groups,
            K=64 * groups,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
            groups=groups,
        ),
        "data": _TF32,
        "tile_m": 64,
        "tile_n": 64,
        "tile_k": tile_k,
        "warp_m": 2,
        "warp_n": 2,
        "warp_tile_m": wt[0],
        "warp_tile_n": wt[1],
        "warp_tile_k": wt[2],
        "pipeline": "mem",
        "epilogue": "default",
    }
    base.update(kw)
    return DgradConvSpec(**base), arch


# Split-K with the cshuffle epilogue on gfx950 (the cached split-K form): the
# staged tile is atomic-added into dX through the tilde address function, in
# packed <2 x dtype> pairs for a 16-bit dX. 16x16x32 atom, 8-wide loads, K-outer
# LDS. Keep in lockstep with make_cfg_split_k_cshuffle() in
# conv_implicit_gemm_dgrad_emit.c.
#   67: fp16, stride 2 (tilde sub-GEMMs), 32x128x64 tile, 2x4 warps, split_k=4,
#       dX width 2 (one pair per thread per row run)
#   68: bf16, stride 1, groups=2 (the group base in the dX address), compv3,
#       split_k=2, dX width 2
#   69: fp16, stride 1, 64x128x64 tile, 2x4 warps, split_k=8, dX width 8
#       (four pairs per thread)
#   70: fp16, split_k=2, dX width 1 (no packed pair): rejected by both engines
def _split_k_cshuffle_spec(idx: int):
    stride, groups, kw = {
        67: (2, 1, dict(tile_m=32, tile_n=128, split_k=4)),
        68: (
            1,
            2,
            dict(data=ConvDataSpec("bf16", "bf16", "bf16"), pipeline="compv3"),
        ),
        69: (1, 1, dict(tile_n=128, split_k=8, vector_size_c=8)),
        70: (1, 1, dict(vector_size_c=1)),
    }[idx]
    base = dict(
        problem=_cp(
            N=2,
            Hi=16,
            Wi=16,
            C=64 * groups,
            K=128 * groups,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
            groups=groups,
        ),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        pipeline="mem",
        epilogue="cshuffle",
        lds_k_outer=True,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=2,
        split_k=2,
    )
    base.update(kw)
    return DgradConvSpec(**base), "gfx950"


# The register-prefetch uniform-K loop (prefetch_global_regs), the patch
# dgrad's XCD-grouped tile order (chiplet_swizzle) and patch split-K with the
# cshuffle epilogue. Keep in lockstep with make_cfg_ukd_patch_knobs() in
# conv_implicit_gemm_dgrad_emit.c.
#   71: fp16 3x3 stride 2 (tilde sub-GEMMs), uniform_k_decode + prefetch_global_regs
#   72: bf16 1x1 stride 2, groups=2, K % tile_k != 0 (peeled K tail), cshuffle,
#       uniform_k_decode + prefetch_global_regs
#   73: patch (config 34) with chiplet_swizzle
#   74: patch (config 34, C=4: even channels for the packed atomic pairs)
#       with split_k=2 and the cshuffle epilogue
#   75: prefetch_global_regs without uniform_k_decode: rejected by both engines
#   76: patch with split_k=2 and the default epilogue: rejected by both engines
#   77: chiplet_swizzle without patch: rejected by both engines
def _ukd_patch_knob_spec(idx: int):
    if idx in (73, 74, 76):
        kw = {
            73: dict(chiplet_swizzle=True),
            74: dict(split_k=2),
            76: dict(split_k=2, epilogue="default"),
        }[idx]
        base = dict(
            problem=_cp(
                N=4, Hi=32, Wi=32, C=3 if idx == 73 else 4, K=64, Y=4, X=4, sH=4, sW=4
            ),
            tile_m=128,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            pipeline="mem",
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=4,
            vector_size_c=4,
            lds_k_outer=True,
            uniform_k_decode=True,
            patch=True,
        )
        base.update(kw)
        return DgradConvSpec(**base), "gfx950"
    if idx == 72:
        p = _cp(N=2, Hi=16, Wi=16, C=128, K=192, Y=1, X=1, sH=2, sW=2, groups=2)
        kw = dict(
            data=ConvDataSpec("bf16", "bf16", "bf16"),
            epilogue="cshuffle",
            uniform_k_decode=True,
            prefetch_global_regs=True,
        )
    else:
        p = _cp(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        kw = {
            71: dict(uniform_k_decode=True, prefetch_global_regs=True),
            75: dict(prefetch_global_regs=True),
            77: dict(chiplet_swizzle=True),
        }[idx]
    base = dict(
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
    )
    base.update(kw)
    return DgradConvSpec(**base), "gfx950"


# Register-reduction knobs (lds_frag_window, stage_ab_sequential).
# Keep in lockstep with make_cfg_reg_knobs() in conv_implicit_gemm_dgrad_emit.c.
#   78: gfx950 bf16 compv3/cshuffle kouter + ukd + lfw=1 + seqab
#   79: gfx950 fp16 plain loop + lfw=2
#   80: gfx950 fp16 plain loop + seqab
#   81: must reject: lfw == k_atoms
#   82: must reject: lfw on wave32 (gfx1250)
#   83: must reject: seqab with tap_outer_k
#   84: must reject: seqab with dy_halo
#   85: gfx942 bf16 M-outer ukd + lfw=1 + seqab (32x32x8 atom, tile_k=32)
#   86: gfx950 fp16 tap_outer_k + lfw=1
#   87: must reject: pipeline='wavelet' with lfw=1
#   88: must reject: pipeline='wavelet' with seqab
#   89: must reject: wave32 WMMA with seqab
#   90: must reject: lds_frag_window < 0
#   91: must reject: async_dma with seqab
def _reg_knob_spec(idx: int):
    if idx == 78:
        p = _cp(N=2, Hi=16, Wi=16, C=32, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        return (
            DgradConvSpec(
                problem=p,
                data=ConvDataSpec("bf16", "bf16", "bf16"),
                tile_m=128,
                tile_n=128,
                tile_k=64,
                warp_m=1,
                warp_n=4,
                warp_tile_m=32,
                warp_tile_n=32,
                warp_tile_k=16,
                pipeline="compv3",
                epilogue="cshuffle",
                lds_k_outer=True,
                vector_size_a=8,
                vector_size_b=8,
                vector_size_c=8,
                uniform_k_decode=True,
                lds_frag_window=1,
                stage_ab_sequential=True,
            ),
            "gfx950",
        )
    p = _cp(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    base = dict(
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
    )
    if idx == 79:
        base["lds_frag_window"] = 2
        return DgradConvSpec(**base), "gfx950"
    if idx == 80:
        base["stage_ab_sequential"] = True
        return DgradConvSpec(**base), "gfx950"
    if idx == 81:
        base["lds_frag_window"] = 4
        return DgradConvSpec(**base), "gfx950"
    if idx == 82:
        base.update(
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            lds_frag_window=1,
        )
        return DgradConvSpec(**base), "gfx1250"
    if idx == 83:
        base.update(tap_outer_k=True, stage_ab_sequential=True)
        return DgradConvSpec(**base), "gfx950"
    if idx == 84:
        base.update(
            tap_outer_k=True,
            dy_halo=1,
            halo_max_wo=16,
            stage_ab_sequential=True,
        )
        return DgradConvSpec(**base), "gfx950"
    if idx == 85:
        # gfx942 arch-general coverage: ukd + lfw=1 + seqab (32x32x8 atom, tile_k=32)
        base.update(
            data=ConvDataSpec("bf16", "bf16", "bf16"),
            tile_k=32,
            warp_tile_k=8,
            uniform_k_decode=True,
            lds_frag_window=1,
            stage_ab_sequential=True,
        )
        return DgradConvSpec(**base), "gfx942"
    if idx == 86:
        # tap_outer_k + lds_frag_window=1 on gfx950
        base.update(tap_outer_k=True, lds_frag_window=1)
        return DgradConvSpec(**base), "gfx950"
    if idx == 87:
        # must reject: pipeline='wavelet' with lds_frag_window=1
        base.update(
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="wavelet",
            lds_frag_window=1,
        )
        return DgradConvSpec(**base), "gfx1250"
    if idx == 88:
        # must reject: pipeline='wavelet' with stage_ab_sequential=True
        base.update(
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="wavelet",
            stage_ab_sequential=True,
        )
        return DgradConvSpec(**base), "gfx1250"
    if idx == 89:
        # must reject: wave32 WMMA with stage_ab_sequential=True
        base.update(
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            stage_ab_sequential=True,
        )
        return DgradConvSpec(**base), "gfx1250"
    if idx == 90:
        # must reject: negative lds_frag_window
        base.update(lds_frag_window=-1)
        return DgradConvSpec(**base), "gfx950"
    if idx == 91:
        # must reject: async_dma with stage_ab_sequential=True
        base.update(async_dma=True, stage_ab_sequential=True)
        return DgradConvSpec(**base), "gfx950"
    raise SystemExit(f"unknown config index {idx}")


# gfx950 dgrad knobs: the DMA-staged two-stage K loop (dtl), the
# register-prefetch uniform_k_decode loop (prefetch_global_regs), the
# XCD-grouped tile order on the patch GEMM (chiplet_swizzle), the 16-element A
# row pad (lds_k_pad=16), tile_k 128, patch split-K through the cshuffle
# epilogue, and the run-time zero-residue fill (1x1 stride-2 shapes). 16x16x32
# atom, cshuffle, K-outer B, 8-wide vectors unless noted. Patch problem: N=1
# 16x16 C=K=64 2x2 stride 2. Keep in lockstep with make_cfg_gfx950_knobs() in
# conv_implicit_gemm_dgrad_emit.c. Configs 92-106.
#   92: fp16 patch + dtl + chiplet, 128x128x64, 2x2 warps, mem
#   93: bf16 patch + dtl + chiplet, 32x64x128 (tile_k 128), 2x2 warps, mem
#   94: fp16 patch + chiplet, uniform_k_decode, 64x128x64, 4x2 warps, compv4
#   95: bf16 patch + chiplet + pgr + lds_k_pad 16, uniform_k_decode,
#       128x128x64, 2x2 warps, mem
#   96: fp16 patch + pgr + lds_k_pad 16, uniform_k_decode, 32x64x128, mem
#   97: bf16 grouped (groups=2) 3x3 stride 2 + pgr + lds_k_pad 16,
#       uniform_k_decode, 128x128x64, 2x4 warps, 32x32x16 atom, compv3
#   98: fp16 3x3 stride 1 + pgr, uniform_k_decode, M-outer B, default
#       epilogue, 64x64x64, 32x32x16 atom
#   99: fp16 patch, split_k=2 (atomic dX through the patch columns)
#   100: bf16 1x1 stride 2 (the zero-residue fill shape), K=96 (the peeled
#       uniform_k_decode tail), 64x64x64, mem
#   101: dtl without patch: rejected by both engines
#   102: pgr without uniform_k_decode: rejected by both engines
#   103: patch split_k=2 with the default epilogue: rejected by both engines
#   104: chiplet_swizzle without patch: rejected by both engines
#   105: dtl with pgr: rejected by both engines
#   106: fp16 patch + dtl + chiplet, 64x64x32 (tile_k 32: 4 chunks per A row, so
#       the A swizzle mask is r & 3), 2x2 warps, mem
#   107: config 19 (gfx1201 wave32 WMMA uniform_k_decode) with
#       prefetch_global_regs: rejected by both engines
_PATCH_P = dict(N=1, Hi=16, Wi=16, C=64, K=64, Y=2, X=2, sH=2, sW=2)
_BF16 = ConvDataSpec("bf16", "bf16", "bf16")


def _gfx950_knob_spec(idx: int):
    base = dict(
        problem=_cp(**_PATCH_P),
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        pipeline="mem",
        epilogue="cshuffle",
        lds_k_outer=True,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        patch=True,
        uniform_k_decode=True,
    )
    dtl = dict(uniform_k_decode=False, chiplet_swizzle=True, dtl=True)
    kw = {
        92: dtl,
        93: dict(dtl, data=_BF16, tile_m=32, tile_n=64, tile_k=128),
        94: dict(
            tile_m=64, tile_n=128, warp_m=4, pipeline="compv4", chiplet_swizzle=True
        ),
        95: dict(
            data=_BF16,
            chiplet_swizzle=True,
            prefetch_global_regs=True,
            lds_k_pad=16,
        ),
        96: dict(
            tile_m=32,
            tile_n=64,
            tile_k=128,
            prefetch_global_regs=True,
            lds_k_pad=16,
        ),
        97: dict(
            problem=_cp(
                N=1,
                Hi=16,
                Wi=16,
                C=128,
                K=128,
                Y=3,
                X=3,
                sH=2,
                sW=2,
                pH=1,
                pW=1,
                groups=2,
            ),
            data=_BF16,
            warp_n=4,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            pipeline="compv3",
            patch=False,
            prefetch_global_regs=True,
            lds_k_pad=16,
        ),
        98: dict(
            problem=_cp(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            tile_m=64,
            tile_n=64,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            epilogue="default",
            lds_k_outer=False,
            vector_size_c=None,
            patch=False,
            prefetch_global_regs=True,
        ),
        99: dict(split_k=2, uniform_k_decode=False),
        100: dict(
            problem=_cp(N=2, Hi=16, Wi=16, C=64, K=96, Y=1, X=1, sH=2, sW=2),
            data=_BF16,
            tile_m=64,
            tile_n=64,
            patch=False,
        ),
        101: dict(dtl, patch=False),
        102: dict(uniform_k_decode=False, prefetch_global_regs=True),
        103: dict(
            split_k=2, uniform_k_decode=False, epilogue="default", vector_size_c=None
        ),
        104: dict(
            problem=_cp(
                N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1
            ),
            patch=False,
            chiplet_swizzle=True,
        ),
        105: dict(dtl, prefetch_global_regs=True),
        106: dict(dtl, tile_m=64, tile_n=64, tile_k=32),
    }[idx]
    base.update(kw)
    return DgradConvSpec(**base), "gfx950"


# NCHW dX (out_nchw) on gfx950 MFMA: the cshuffle epilogue stages the C tile
# transposed and stores out_nchw consecutive GEMM-M elements of one input
# channel; on the KCYX patch dgrad (X == stride == out_nchw) one 8-element
# store is 8 / X patch positions times the X columns of a dX row. Keep in
# lockstep with make_cfg_out_nchw() in conv_implicit_gemm_dgrad_emit.c.
#  108: fp16 3x3 stride 1 out_nchw=8, 64x64x64, 2x2 warps, 16x16x32, mem
#  109: bf16 grouped (groups=2) stride 1 out_nchw=4, uniform_k_decode,
#       K-outer B, 32x32x16 atom, compv3
#  110: fp16 stride 1 out_nchw=2, 128x64x64, 4x2 warps
#  111: fp16 stride 1 out_nchw=1 (scalar stores)
#  112: fp16 3x3 dilation 2 stride 1 out_nchw=8 (the tilde path's NCHW store)
#  113: fp16 patch out_nchw=2 (config 94: uniform_k_decode + chiplet, compv4)
#  114: bf16 patch + dtl + chiplet out_nchw=2 (config 93, tile_k 128)
#  115: out_nchw=5: rejected by both engines
#  116: patch with out_nchw=1: rejected by both engines
#  117: out_nchw with split_k=2: rejected by both engines
#  118: out_nchw on the default epilogue: rejected by both engines
#  119: config 19 (gfx1201 wave32 WMMA) on cshuffle with out_nchw=8: rejected
#       by both engines
#  120: config 113 on a 4x4 stride-4 probe (X != out_nchw=2): rejected by both
#       engines
_ONCHW_P = dict(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def _out_nchw_spec(idx: int):
    if idx in (113, 114, 116):
        spec, arch = _gfx950_knob_spec({113: 94, 114: 93, 116: 94}[idx])
        return replace(spec, out_nchw=1 if idx == 116 else 2), arch
    if idx == 120:
        spec, arch = _out_nchw_spec(113)
        p = replace(spec.problem, Y=4, X=4, sH=4, sW=4)
        return replace(spec, problem=p), arch
    if idx == 119:
        spec, arch = _spec(19)
        return replace(spec, epilogue="cshuffle", out_nchw=8), arch
    base = dict(
        problem=_cp(**_ONCHW_P),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        pipeline="mem",
        epilogue="cshuffle",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        out_nchw=8,
    )
    kw = {
        108: {},
        109: dict(
            problem=_cp(
                N=1, Hi=16, Wi=16, C=128, K=128, Y=3, X=3, pH=1, pW=1, groups=2
            ),
            data=_BF16,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            pipeline="compv3",
            lds_k_outer=True,
            uniform_k_decode=True,
            out_nchw=4,
        ),
        110: dict(
            tile_m=128,
            warp_m=4,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            out_nchw=2,
        ),
        111: dict(out_nchw=1),
        112: dict(
            problem=_cp(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=2, pW=2, dH=2, dW=2)
        ),
        115: dict(out_nchw=5),
        117: dict(split_k=2),
        118: dict(epilogue="default", vector_size_c=None),
    }[idx]
    base.update(kw)
    return DgradConvSpec(**base), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_implicit_gemm_conv_dgrad,
        usage="usage: conv_implicit_gemm_dgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
