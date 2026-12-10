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
    if 71 <= idx <= 97:
        return _rdna4_spec(idx)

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


# The RDNA4 (gfx12 WMMA, wave32) dgrad paths: the WMMA cshuffle epilogues, the
# tap-outer K loop and its dY halo mode on WMMA, the dilated tap-outer loop and
# the register-transpose B load (reg_transpose, regt_addr_step). gfx1201 unless
# noted; N=2 12x12 C=K=64 3x3 pad 1, 64x64x32 tile, 2x2 warps, 16x16x16 atom,
# mem/cshuffle. Keep in lockstep with make_cfg_rdna4() in
# conv_implicit_gemm_dgrad_emit.c.
#   71: plain stride 1 (the WMMA cshuffle epilogue)
#   72: plain stride 2 (the WMMA tilde cshuffle epilogue), bf16
#   73: tap_outer_k
#   74: tap_outer_k, groups=2, bf16, default epilogue
#   75: tap_outer_k, dilation 2 (pad 2): the dilation read at run time
#   76: tap_outer_k + dy_halo=2, halo_max_wo=16, 128-row tile
#   77: tap_outer_k + dy_halo=1, halo_max_wo=160, Wi=150, bf16
#   78: reg_transpose, stride 2
#   79: reg_transpose + regt_addr_step, stride 2, bf16
#   80: reg_transpose + regt_addr_step, stride 1, groups=2
#   81: reg_transpose (width 4) + regt_addr_step, pointwise (no step predicate)
#   82: reg_transpose + regt_addr_step + tap_outer_k
#   83: reg_transpose + tap_outer_k + dy_halo=2, halo_max_wo=16, 128-row tile
#   84: reg_transpose + uniform_k_decode
#   85: gfx1200, reg_transpose + regt_addr_step, stride 2
#   86: rejected: reg_transpose on gfx950 (MFMA keeps the LDS transpose)
#   87: rejected: regt_addr_step without reg_transpose
#   88: rejected: dy_halo on a dilated problem
#   89: rejected: reg_transpose width 8 does not divide cpg=12
# RDNA3 (gfx11-generic: the same WMMA atom, the gfx11 LDS-only barrier):
#   90: reg_transpose + regt_addr_step + tap_outer_k
#   91: 90 + regt_prefetch=3 (the register-prefetch tap-outer loop; width-8 B
#       under partial participation: guarded reads)
#   92: reg_transpose + tap_outer_k + regt_prefetch=3, groups=2, bf16,
#       dilation 2 (pad 2), default epilogue
#   93: reg_transpose (width 2) + tap_outer_k + regt_prefetch=3, 128-row tile
#   94: reg_transpose + tap_outer_k + dy_halo=2, halo_max_wo=16, 128-row tile
#   95: rejected: regt_prefetch on gfx1201 (gfx11 RDNA only)
#   96: rejected: regt_prefetch without tap_outer_k
#   97: rejected: regt_prefetch with dy_halo
def _rdna4_spec(idx: int):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    bf16 = ConvDataSpec("bf16", "bf16", "bf16")
    arch = "gfx1201"
    prob = {}
    if idx == 71:
        kw = {}
    elif idx == 72:
        prob, kw = dict(sH=2, sW=2), dict(data=bf16)
    elif idx == 73:
        kw = dict(tap_outer_k=True)
    elif idx == 74:
        prob = dict(C=128, K=128, groups=2)
        kw = dict(tap_outer_k=True, data=bf16, epilogue="default")
    elif idx == 75:
        prob, kw = dict(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2), dict(tap_outer_k=True)
    elif idx == 76:
        kw = dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16, tile_m=128)
    elif idx == 77:
        prob = dict(Hi=4, Wi=150)
        kw = dict(tap_outer_k=True, dy_halo=1, halo_max_wo=160, data=bf16)
    elif idx == 78:
        prob, kw = dict(sH=2, sW=2), dict(reg_transpose=True)
    elif idx == 79:
        prob = dict(sH=2, sW=2)
        kw = dict(reg_transpose=True, regt_addr_step=True, data=bf16)
    elif idx == 80:
        prob = dict(C=128, K=128, groups=2)
        kw = dict(reg_transpose=True, regt_addr_step=True)
    elif idx == 81:
        prob = dict(Y=1, X=1, pH=0, pW=0)
        kw = dict(reg_transpose=True, regt_addr_step=True, vector_size_b=4)
    elif idx == 82:
        kw = dict(reg_transpose=True, regt_addr_step=True, tap_outer_k=True)
    elif idx == 83:
        kw = dict(
            reg_transpose=True, tap_outer_k=True, dy_halo=2, halo_max_wo=16, tile_m=128
        )
    elif idx == 84:
        kw = dict(reg_transpose=True, uniform_k_decode=True)
    elif idx == 85:
        arch = "gfx1200"
        prob, kw = dict(sH=2, sW=2), dict(reg_transpose=True, regt_addr_step=True)
    elif idx == 86:
        arch = "gfx950"
        kw = dict(reg_transpose=True, wave_size=64, warp_tile_m=32, warp_tile_n=32)
    elif idx == 87:
        kw = dict(regt_addr_step=True)
    elif idx == 88:
        prob = dict(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2)
        kw = dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16)
    elif idx == 89:
        prob, kw = dict(C=12), dict(reg_transpose=True, vector_size_b=8)
    else:
        arch = "gfx11-generic"
        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        if idx == 90:
            kw = dict(reg_transpose=True, regt_addr_step=True, tap_outer_k=True)
        elif idx == 91:
            kw = dict(rtp, regt_addr_step=True)
        elif idx == 92:
            prob = dict(Hi=14, Wi=14, C=128, K=128, groups=2, pH=2, pW=2, dH=2, dW=2)
            kw = dict(rtp, data=bf16, epilogue="default")
        elif idx == 93:
            kw = dict(rtp, vector_size_b=2, tile_m=128)
        elif idx == 94:
            kw = dict(
                reg_transpose=True,
                tap_outer_k=True,
                dy_halo=2,
                halo_max_wo=16,
                tile_m=128,
            )
        elif idx == 95:
            arch = "gfx1201"
            kw = rtp
        elif idx == 96:
            kw = dict(reg_transpose=True, regt_prefetch=3)
        else:  # 97
            kw = dict(rtp, dy_halo=2, halo_max_wo=16, tile_m=128)
    pk = dict(N=2, Hi=12, Wi=12, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    pk.update(prob)
    base = dict(
        problem=_cp(**pk),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        pipeline="mem",
        epilogue="cshuffle",
    )
    base.update(kw)
    return DgradConvSpec(**base), arch


def main() -> int:
    return run_emit(
        _spec,
        build_implicit_gemm_conv_dgrad,
        usage="usage: conv_implicit_gemm_dgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
