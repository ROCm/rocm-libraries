# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WIP (gfx950): fwd / dgrad implicit-GEMM labels that get NCHW-output twins, with their store widths.

The NCHW route rows (NHWC kernel + transposes) whose best kernel is one of these, and their bf16 mirrors; a width
serves problems whose output H*W is a multiple of it (see identity_supports_problem)."""

OUT_NCHW_CELLS = {
    "dgrad-implicit_gemm-bf16-2d-t128x128x32-w2x2-a16x16x32-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w1x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w1x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w1x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x128x64-w4x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x256x32-w2x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x256x32-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x32x32-w2x1-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x32x32-w2x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x32x64-w4x1-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x32-w2x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hkp32-hwo16-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hwo32-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f5x5-s1x1-d1x1-kouter-tapk-halo2-hkp32-hwo48-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t16x16x64-w1x1-a16x16x32-v8x4x4-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t16x16x64-w1x1-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x256x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x256x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x256x64-w4x4-a16x16x32-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x256x64-w4x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x32x32-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hwo96-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hwo64-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t256x64x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t32x32x64-w2x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x128x64-w1x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x32x32-w1x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x32x32-w2x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x64x64-w1x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-bf16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hwo32-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x32-w2x2-a16x16x32-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w1x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w1x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w1x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w4x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x32-w2x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x32-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x8-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x32x32-w2x1-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x32x32-w2x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x32x64-w4x1-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x32-w2x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hkp32-hwo16-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hwo32-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f5x5-s1x1-d1x1-kouter-tapk-halo2-hkp32-hwo48-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t16x16x64-w1x1-a16x16x32-v8x4x4-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t16x16x64-w1x1-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x256x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x256x64-w2x4-a16x16x32-v8x8x8-mem-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x256x64-w4x4-a16x16x32-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x256x64-w4x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x32x32-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hprio1-hwo96-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hwo64-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t256x64x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t32x32x64-w2x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x128x64-w1x4-a16x16x32-v8x8x8-mem-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x32x32-w1x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x32x32-w2x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x64x64-w1x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-kouter-ukd-msg1024-wave64-gfx950-llvm24": (
        1,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-s1x1-d1x1-kouter-tapk-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "dgrad-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-f3x3-s1x1-d1x1-kouter-tapk-halo2-hwo32-msg1024-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w2x4-a16x16x32-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w2x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w4x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x128x64-w4x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x256x64-w2x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x256x64-w2x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x256x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x256x64-w2x8-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x256x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x32-w4x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w4x2-a16x16x32-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t16x32x64-w1x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x256x64-w2x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x256x64-w4x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t256x64x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t32x128x64-w1x4-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t32x32x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
    ),
    "fwd-implicit_gemm-bf16-2d-t32x64x64-w2x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t32x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x16x32-w1x1-a16x16x32-v8x8x1-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x16x32-w1x1-a16x16x32-v8x8x1-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x16x64-w2x1-a16x16x32-v8x8x1-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x16x64-w2x1-a16x16x32-v8x8x1-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x32x32-w2x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x32x64-w2x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x32x64-w4x1-a16x16x32-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x64x16-w2x2-a32x32x16-v1x1x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-bf16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w2x4-a16x16x32-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w2x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w4x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x128x64-w4x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x256x64-w2x4-a16x16x32-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x256x64-w2x4-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x256x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x256x64-w2x8-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x256x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x32x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x32-w4x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w4x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w4x2-a16x16x32-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t128x64x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t16x32x64-w1x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x128x64-w4x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x256x64-w2x4-a32x32x16-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x256x64-w4x4-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t256x64x64-w4x2-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t32x128x64-w1x4-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t32x32x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
    ),
    "fwd-implicit_gemm-fp16-2d-t32x64x64-w2x2-a16x16x32-v8x8x8-compv4-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t32x64x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x128x64-w2x4-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x16x32-w1x1-a16x16x32-v8x8x1-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x16x32-w1x1-a16x16x32-v8x8x1-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x16x64-w2x1-a16x16x32-v8x8x1-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x16x64-w2x1-a16x16x32-v8x8x1-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x32x32-w2x1-a32x32x16-v8x8x8-compv4-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x32x64-w2x1-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x32x64-w4x1-a16x16x32-v8x8x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x64x16-w2x2-a32x32x16-v1x1x8-compv3-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-unroll-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    "fwd-implicit_gemm-fp16-2d-t64x64x64-w2x2-a32x32x16-v8x8x8-mem-cshuffle-grp-wave64-gfx950-llvm24": (
        8,
        4,
        1,
    ),
    # patch dgrad (2x2 stride 2 NCHW): the width is the filter width X, each store is 8 // X patch
    # positions of one dX row; the filter is read in place (KCYX)
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-chip-kouter-patch-dtl-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x4-a16x16x32-v8x8x8-compv4-cshuffle-chip-kpad16-kouter-ukd-patch-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x4-a16x16x32-v8x8x8-compv4-cshuffle-kpad16-kouter-ukd-patch-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x128x64-w2x2-a16x16x32-v8x8x8-mem-cshuffle-chip-kouter-pgr-ukd-patch-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w1x4-a16x16x32-v8x8x8-compv4-cshuffle-chip-kouter-ukd-patch-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
    "dgrad-implicit_gemm-fp16-2d-t128x256x64-w2x4-a16x16x32-v8x8x8-compv4-cshuffle-kpad16-kouter-ukd-patch-msg1024-wave64-gfx950-llvm24": (
        2,
    ),
}
