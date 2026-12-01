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
from dataclasses import replace as dc_replace

from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
)
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from _emit_common import run_emit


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
    if 71 <= idx <= 76:
        return _3d_spec(idx)
    if 77 <= idx <= 80:
        return _f32_k_pack_spec(idx)
    if 81 <= idx <= 90:
        return _f32_storage_kouter_spec(idx)
    if 91 <= idx <= 92:
        return _whalo_spec(idx)
    if 93 <= idx <= 100:
        return _gps_spec(idx)
    if 101 <= idx <= 104:
        return _zf_spec(idx)
    if 105 <= idx <= 109:
        return _sko_spec(idx)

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
#   65: gfx950 lds_k_outer: the fp32 B tile read in place (once rejected)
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


# 3-D (NDHWC) tilde kernel on gfx950: the record carries the depth axis
# (30 fields, 12-field magic entry), k decodes (zdot, ydot, xdot, k_out) and m
# (n, dtl, htl, wtl). N=1, 8^3 input. Keep in lockstep with make_cfg_3d() in
# conv_implicit_gemm_dgrad_emit.c.
#   71: fp32, 3x3x3 stride 1 pad 1, cshuffle, uniform_k_decode
#   72: fp32, 3x3x3 stride 2 pad 1, default epilogue, compv3, plain K loop
#   73: fp32, 2x2x2 stride 2 pad 0, cshuffle, uniform_k_decode
#   74: fp16, 3x3x3 stride 1 pad 1, groups=2, K-outer LDS, cshuffle,
#       uniform_k_decode
#   75: fp32, 1x1x1 (the pointwise fast path), default epilogue
#   76: fp32, split_k=2: rejected by both engines (3-D has no split-K store)
def _3d_spec(idx: int):
    f, s, pad, groups = {
        71: (3, 1, 1, 1),
        72: (3, 2, 1, 1),
        73: (2, 2, 0, 1),
        74: (3, 1, 1, 2),
        75: (1, 1, 0, 1),
        76: (3, 2, 1, 1),
    }[idx]
    p = ConvProblem(
        N=1,
        Hi=8,
        Wi=8,
        C=32 * groups,
        K=64 * groups,
        Y=f,
        X=f,
        sH=s,
        sW=s,
        pH=pad,
        pW=pad,
        groups=groups,
        Di=8,
        Z=f,
        sD=s,
        pD=pad,
        dD=1,
    )
    fp32 = idx != 74
    base = dict(
        problem=p,
        data=ConvDataSpec("fp32", "fp32", "fp32") if fp32 else ConvDataSpec(),
        tile_m=64,
        tile_n=32,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=4 if fp32 else 16,
        pipeline="mem",
        epilogue="cshuffle",
        vector_size_a=4,
        vector_size_b=4,
        vector_size_c=4,
        uniform_k_decode=idx in (71, 73, 74),
    )
    if idx == 72:
        base.update(epilogue="default", pipeline="compv3", vector_size_c=1)
    if idx == 74:
        base.update(lds_k_outer=True, vector_size_a=8, vector_size_b=8, vector_size_c=8)
    if idx == 75:
        base.update(epilogue="default", vector_size_c=1)
    if idx == 76:
        base.update(split_k=2)
    return DgradConvSpec(**base), "gfx950"


# The W-axis halo K loop of the 3-D kernel (dgrad_whalo_applies) on the
# K-outer B tiles the gfx950 cache builds; configs 71, 73-75 already carry it
# on the plain tiles. Keep in lockstep with make_cfg_3d_whalo() in
# conv_implicit_gemm_dgrad_emit.c.
#   91: config 71 on TF32 16x16x32 with a K-outer B tile (pre-split tiles)
#   92: config 71 with an fp32-storage K-outer B tile and row pad 4 (K-packed)
def _whalo_spec(idx: int):
    spec, arch = _3d_spec(71)
    if idx == 91:
        return (
            dc_replace(
                spec,
                data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                warp_tile_k=32,
                lds_k_outer=True,
            ),
            arch,
        )
    return dc_replace(spec, lds_k_outer=True, lds_k_pad=4), arch


# fp32 on the native fp32 MFMA atoms: the K-packed MFMA phase on gfx950
# (_dgrad_f32_k_pack), with the row pad DgradConvSpec.default_lds_k_pad picks.
# N=2 16x16 C=K=64 3x3 pad 1, 64x64 tile, 2x2 warps, 4-wide loads. Keep in
# lockstep with make_cfg_f32_k_pack() in conv_implicit_gemm_dgrad_emit.c.
#   77: 16x16x4, tile_k 32, stride 1 tap_outer_k, compv4/cshuffle (k_pack 4)
#   78: 32x32x2, tile_k 16, stride 2 (tilde sub-GEMMs), mem/default (k_pack 4)
#   79: 16x16x4, tile_k 8, stride 1, compv3/default, 2-wide loads, default pad
#       (k_pack 2)
#   80: gfx942 16x16x4, tile_k 32: not K-packed (one atom per step)
_FP32 = ConvDataSpec("fp32", "fp32", "fp32")


def _f32_k_pack_spec(idx: int):
    arch, wt, tile_k, stride, kw = {
        77: (
            "gfx950",
            (16, 16, 4),
            32,
            1,
            dict(
                tap_outer_k=True,
                pipeline="compv4",
                epilogue="cshuffle",
                lds_k_pad=4,
            ),
        ),
        78: ("gfx950", (32, 32, 2), 16, 2, dict(lds_k_pad=4)),
        79: (
            "gfx950",
            (16, 16, 4),
            8,
            1,
            dict(pipeline="compv3", vector_size_a=2, vector_size_b=2),
        ),
        80: ("gfx942", (16, 16, 4), 32, 1, {}),
    }[idx]
    base = {
        "problem": _cp(
            N=2,
            Hi=16,
            Wi=16,
            C=64,
            K=64,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
        ),
        "data": _FP32,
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
        "vector_size_a": 4,
        "vector_size_b": 4,
    }
    base.update(kw)
    if base["epilogue"] == "cshuffle":
        base["vector_size_c"] = 4
    return DgradConvSpec(**base), arch


# fp32 storage on gfx950 with the K-outer B tile read in place
# (_kouter_plain_read): TF32 (BF16x3) and fp32 math, plus the TF32 M-outer row
# pad of DgradConvSpec.default_lds_k_pad. N=2 16x16 C=K=64 3x3 pad 1, 64x64
# tile, 2x2 warps, 4-wide loads. Keep in lockstep with
# make_cfg_f32_storage_kouter() in conv_implicit_gemm_dgrad_emit.c.
# With the row pad of 4 a TF32 K-outer tile is read in place (81-83); with the
# default pad it is staged pre-split (65, 88-90: _dgrad_tf32_presplit).
#   81: tf32 32x32x16, tile_k 32, stride 1 tap_outer_k, compv4/cshuffle, pad 4
#   82: tf32 16x16x32, tile_k 64, stride 2 (tilde sub-GEMMs), mem/default, pad 4
#   83: tf32 32x32x16, tile_k 32, stride 2, split_k=2, cshuffle (dX width 2)
#   84: fp32 16x16x4, tile_k 32, stride 1 tap_outer_k, compv4/cshuffle, pad 4
#       (k_pack 4: four single reads down k per B fragment)
#   85: fp32 32x32x2, tile_k 16, stride 2, mem/default, pad 4 (k_pack 4)
#   86: fp32 16x16x4, tile_k 4, 1x1 warps, stride 1, mem/default (k_pack 1:
#       one read per B fragment)
#   87: tf32 16x16x32 M-outer, tile_k 64, stride 1 tap_outer_k, pad 4
#   88: tf32 32x32x16 pre-split, tile_k 32, stride 1 tap_outer_k, compv4/cshuffle
#   89: tf32 16x16x32 pre-split, tile_k 64, stride 2, split_k=2, cshuffle
#   90: tf32 32x32x16 pre-split, tile_k 32, stride 1 uniform_k_decode, compv3
def _f32_storage_kouter_spec(idx: int):
    tf32 = idx in (81, 82, 83, 87, 88, 89, 90)
    wt, tile_k, stride, kw = {
        81: (
            (32, 32, 16),
            32,
            1,
            dict(tap_outer_k=True, pipeline="compv4", epilogue="cshuffle"),
        ),
        82: ((16, 16, 32), 64, 2, {}),
        83: ((32, 32, 16), 32, 2, dict(split_k=2, epilogue="cshuffle")),
        84: (
            (16, 16, 4),
            32,
            1,
            dict(tap_outer_k=True, pipeline="compv4", epilogue="cshuffle"),
        ),
        85: ((32, 32, 2), 16, 2, {}),
        86: ((16, 16, 4), 4, 1, dict(warp_m=1, warp_n=1)),
        87: ((16, 16, 32), 64, 1, dict(tap_outer_k=True)),
        88: (
            (32, 32, 16),
            32,
            1,
            dict(tap_outer_k=True, pipeline="compv4", epilogue="cshuffle"),
        ),
        89: ((16, 16, 32), 64, 2, dict(split_k=2, epilogue="cshuffle")),
        90: ((32, 32, 16), 32, 1, dict(uniform_k_decode=True, pipeline="compv3")),
    }[idx]
    base = {
        "problem": _cp(
            N=2,
            Hi=16,
            Wi=16,
            C=64,
            K=64,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
        ),
        "data": _TF32 if tf32 else _FP32,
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
        "vector_size_a": 4,
        "vector_size_b": 4,
        "lds_k_outer": idx != 87,
    }
    if tile_k >= 16 and idx < 88:
        base["lds_k_pad"] = 4
    base.update(kw)
    if base["epilogue"] == "cshuffle":
        base["vector_size_c"] = 2 if base.get("split_k", 1) > 1 else 4
    return DgradConvSpec(**base), "gfx950"


# TF32 global pre-split operands (tf32_global_presplit_a / _b: A = dY, B = W
# read as conv_tf32_presplit images) on every loop that stages pre-split
# tiles. Keep in lockstep with make_cfg_gps() in conv_implicit_gemm_dgrad_emit.c.
#   93: config 88 (tap-outer loop), both operands
#   94: config 88, B only
#   95: config 90 (uniform-decode loop), A only
#   96: config 89 (plain loop, stride 2, split_k=2), both operands
#   97: config 91 (3-D W-axis halo loop), B only
#   98: config 91, both operands
#   99: config 93 with 2-wide A and 1-wide B loads
#  100: config 87 (M-outer B tile, no pre-split tiles) with B: rejected
def _gps_spec(idx: int):
    base, flags = {
        93: (88, dict(tf32_global_presplit_a=True, tf32_global_presplit_b=True)),
        94: (88, dict(tf32_global_presplit_b=True)),
        95: (90, dict(tf32_global_presplit_a=True)),
        96: (89, dict(tf32_global_presplit_a=True, tf32_global_presplit_b=True)),
        97: (91, dict(tf32_global_presplit_b=True)),
        98: (91, dict(tf32_global_presplit_a=True, tf32_global_presplit_b=True)),
        99: (88, dict(tf32_global_presplit_a=True, tf32_global_presplit_b=True)),
        100: (87, dict(tf32_global_presplit_b=True)),
    }[idx]
    spec, arch = _whalo_spec(base) if base == 91 else _f32_storage_kouter_spec(base)
    if idx == 99:
        flags = dict(flags, vector_size_a=2, vector_size_b=1)
    return dc_replace(spec, **flags), arch


# zero_flag (the in-kernel dX clear of the atomic split-K kernel). Keep in
# lockstep with make_cfg_zf() in conv_implicit_gemm_dgrad_emit.c.
#  101: config 83 (TF32, stride 2: tilde records, split_k=2, cshuffle)
#  102: config 89 (pre-split TF32, stride 2, split_k=2, cshuffle)
#  103: config 84 (fp32, stride 1: the folded record) on the uniform-decode
#       loop, groups=2, split_k=4, the atomic default epilogue
#  104: config 82 (split_k=1): rejected by both engines
def _zf_spec(idx: int):
    base = {101: 83, 102: 89, 103: 84, 104: 82}[idx]
    spec, arch = _f32_storage_kouter_spec(base)
    if idx == 103:
        spec = dc_replace(
            spec,
            problem=dc_replace(spec.problem, groups=2),
            tap_outer_k=False,
            uniform_k_decode=True,
            pipeline="mem",
            epilogue="default",
            vector_size_c=1,
            split_k=4,
        )
    return dc_replace(spec, zero_flag=True), arch


# split_order (the split-slice launch order of the split-K kernel). Keep in
# lockstep with make_cfg_sko() in conv_implicit_gemm_dgrad_emit.c.
#  105: config 84 (fp32, stride 1: the folded record) on the uniform-decode
#       loop, compv4/cshuffle, split_k=8
#  106: config 84 grouped (groups=2), split_k=4, mem, the atomic default
#       epilogue, with zero_flag
#  107: config 84 with tile_k=16 (the 64x64x16 tile), compv3, split_k=16
#  108: config 82 (split_k=1): rejected by both engines
#  109: config 83 (stride 2: tilde records, no folded record): rejected by both
def _sko_spec(idx: int):
    base = {105: 84, 106: 84, 107: 84, 108: 82, 109: 83}[idx]
    spec, arch = _f32_storage_kouter_spec(base)
    if idx in (105, 106, 107):
        spec = dc_replace(
            spec,
            tap_outer_k=False,
            uniform_k_decode=True,
            split_k={105: 8, 106: 4, 107: 16}[idx],
            vector_size_c=1,
        )
    if idx == 106:
        spec = dc_replace(
            spec,
            problem=dc_replace(spec.problem, groups=2),
            pipeline="mem",
            epilogue="default",
            zero_flag=True,
        )
    if idx == 107:
        spec = dc_replace(spec, tile_k=16, pipeline="compv3")
    return dc_replace(spec, split_order=True), arch


def main() -> int:
    return run_emit(
        _spec,
        build_implicit_gemm_conv_dgrad,
        usage="usage: conv_implicit_gemm_dgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
