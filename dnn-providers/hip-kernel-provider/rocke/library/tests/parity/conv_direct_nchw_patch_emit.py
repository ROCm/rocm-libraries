#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_nchw_patch_emit.py -- Python reference emitter for
# the native-NCHW patch convolution parity harness (forward, dgrad and wgrad).
# Selects one of N sampled configs by argv[1], builds the direction's spec,
# calls build_direct_conv_nchw_patch_{fwd,dgrad,wgrad}(spec, arch="gfx950")
# and prints lower_kernel_to_llvm to stdout so it can be byte-compared with
# the C emitter conv_direct_nchw_patch_emit.c. Keep the config table in
# lockstep with that file's make_cfg().
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_patch import (
    DirectNchwPatchDgradSpec,
    DirectNchwPatchFwdSpec,
    DirectNchwPatchWgradSpec,
    build_direct_conv_nchw_patch_dgrad,
    build_direct_conv_nchw_patch_fwd,
    build_direct_conv_nchw_patch_wgrad,
)
from _emit_common import run_emit

_SPECS = {
    "fwd": DirectNchwPatchFwdSpec,
    "dgrad": DirectNchwPatchDgradSpec,
    "wgrad": DirectNchwPatchWgradSpec,
}
_BUILDERS = {
    DirectNchwPatchFwdSpec: build_direct_conv_nchw_patch_fwd,
    DirectNchwPatchDgradSpec: build_direct_conv_nchw_patch_dgrad,
    DirectNchwPatchWgradSpec: build_direct_conv_nchw_patch_wgrad,
}

# The three filter shapes of the AOT grid: (KH, KW, stride, PAD, pad_w, H, W).
_S4 = (4, 4, 4, 0, -1, 16, 32)  # 4x4 stride 4 stem
_S16 = (16, 16, 16, 0, -1, 64, 128)  # 16x16 stride 16 stem
_A8 = (1, 16, 8, 0, 4, 1, 64)  # 1 x 16 audio row, stride (1, 8) folded to 8
_S4M2 = (8, 8, 4, 4, -1, 16, 32)  # 8x8 stride 4: two strides per axis (m = 2)

# idx -> (direction, filter shape, dtype, C, K, spec knobs). Keep this table in
# lockstep with make_cfg() in conv_direct_nchw_patch_emit.c (same numbering).
# Configs 0..5, 8..13 and 16..21 are AOT grid rows; 23..25 are rejected by
# both engines.
_CONFIGS = [
    # 0..7: forward.
    ("fwd", _S4, "fp16", 64, 64, dict(tm=2, tn=2, ku=2)),
    ("fwd", _S4, "bf16", 64, 64, dict(tm=1, tn=1, ku=2)),
    ("fwd", _S16, "fp16", 64, 64, dict(tm=2, tn=2, ku=4)),
    ("fwd", _S16, "bf16", 64, 64, dict(tm=1, tn=1, ku=4)),
    ("fwd", _A8, "fp16", 64, 64, dict(tm=2, tn=2, ku=4)),
    ("fwd", _A8, "bf16", 64, 64, dict(tm=1, tn=1, ku=4)),
    # 6: 3-channel stem, ku 1, tm 4, one wave column.
    ("fwd", _S4, "fp16", 3, 64, dict(tm=4, tn=1, waves_m=1, waves_n=4, ku=1)),
    # 7: two strides per axis with row and column padding.
    ("fwd", _S4M2, "fp16", 16, 32, dict(tm=1, tn=2, waves_m=2, waves_n=1, ku=2)),
    # 8..15: dgrad.
    ("dgrad", _S4, "fp16", 64, 64, dict(tm=2, tn=2, ku=4)),
    ("dgrad", _S4, "bf16", 64, 64, dict(tm=1, tn=1, ku=4)),
    ("dgrad", _S16, "fp16", 64, 64, dict(tm=2, tn=2, ku=4)),
    ("dgrad", _S16, "bf16", 64, 64, dict(tm=1, tn=1, ku=4)),
    # 12, 13: the 1-D row (row step 1).
    ("dgrad", _A8, "fp16", 64, 64, dict(tm=2, tn=2, ku=4)),
    ("dgrad", _A8, "bf16", 64, 64, dict(tm=1, tn=1, ku=4)),
    # 14: two shifts per axis (four shift loops), ku 1.
    ("dgrad", _S4M2, "fp16", 16, 32, dict(tm=1, tn=2, waves_m=4, waves_n=1, ku=1)),
    # 15: 3-channel stem, tm 4.
    ("dgrad", _S4, "fp16", 3, 16, dict(tm=4, tn=1, ku=2)),
    # 16..22: wgrad (ku 1 default).
    ("wgrad", _S4, "fp16", 3, 64, dict(tm=2, tn=2)),
    ("wgrad", _S4, "bf16", 3, 64, dict(tm=1, tn=1)),
    ("wgrad", _S16, "fp16", 3, 64, dict(tm=2, tn=2)),
    ("wgrad", _S16, "bf16", 3, 64, dict(tm=1, tn=1)),
    ("wgrad", _A8, "fp16", 128, 64, dict(tm=2, tn=2, ku=2)),
    ("wgrad", _A8, "bf16", 256, 64, dict(tm=1, tn=1, ku=2)),
    # 22: two strides per axis with padding, ku 4, target_blocks 64.
    (
        "wgrad",
        _S4M2,
        "fp16",
        16,
        32,
        dict(tm=1, tn=2, waves_m=1, waves_n=2, ku=4, target_blocks=64),
    ),
    # 23: rejected -- stride 2 is not a multiple of 4.
    ("fwd", (2, 4, 2, 0, -1, 16, 32), "fp16", 64, 64, dict()),
    # 24: rejected -- dgrad K 12 is not a multiple of 8.
    ("dgrad", _S4, "fp16", 64, 12, dict()),
    # 25: rejected -- wgrad K 6 is not a multiple of 4.
    ("wgrad", _S4, "fp16", 3, 6, dict()),
]
#: Configs past the gfx950 table: config ``_N_GFX950 + j`` is config
#: ``_GFX942[j]`` built for gfx942 (its 32x32x8 atom is gfx942's too).
#: Keep in lockstep with k_gfx942 in conv_direct_nchw_patch_emit.c.
_N_GFX950 = len(_CONFIGS)
_GFX942 = (0, 1, 6, 8, 9, 14, 16, 17, 20, 21, 22, 25)
_CONFIGS = _CONFIGS + [_CONFIGS[i] for i in _GFX942]


def _spec(idx: int):
    if idx < 0 or idx >= len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    arch = "gfx950" if idx < _N_GFX950 else "gfx942"
    direction, (KH, KW, S, PAD, pad_w, H, W), dtype, C, K, knobs = _CONFIGS[idx]
    p = DirectConvProblem(
        N=2,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=S,
        dtype=dtype,
        pad_w=pad_w,
    )
    return _SPECS[direction](problem=p, **knobs), arch


def _build(spec, arch="gfx950"):
    return _BUILDERS[type(spec)](spec, arch=arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_direct_nchw_patch_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
