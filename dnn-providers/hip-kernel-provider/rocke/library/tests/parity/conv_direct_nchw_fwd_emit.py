#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_nchw_fwd_emit.py -- Python reference emitter for the
# native-NCHW direct forward convolution parity harness. Selects one of N
# sampled spec configs by argv[1], builds the DirectNchwFwdSpec, calls
# build_direct_conv_nchw_fwd(spec, arch="gfx950") and prints
# lower_kernel_to_llvm to stdout so it can be byte-compared with the C
# emitter conv_direct_nchw_fwd_emit.c. Keep the config table in lockstep with
# that file's make_cfg().
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    build_direct_conv_nchw_fwd,
    nchw_fwd_row_knobs,
)
from _emit_common import run_emit


def _p(KH, KW, stride, PAD, dtype="fp16", groups=1, dil=1, W=32, N=2, C=64, K=64):
    return DirectConvProblem(
        N=N,
        H=32,
        W=W,
        groups=groups,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
        dil_h=dil,
        dil_w=dil,
    )


def _aot(*row):
    """Spec knobs of one AOT geometry-table row."""
    return nchw_fwd_row_knobs(row)


# idx -> (problem kwargs, spec kwargs). Keep this table in lockstep with
# make_cfg() in conv_direct_nchw_fwd_emit.c (same numbering, same coverage:
# fp16/bf16, 3x3/5x5, stride 1/2, pad 0/1/2, every knob touched at least once).
# Optional C / K override the problem's channel counts (default 64 / 64).
# Configs 12-25 are refusals both engines must make; 26.. are rows of the AOT
# geometry table (nchw_fwd_row_knobs).
_CONFIGS = [
    # 0: baseline fp16 3x3 s1 p1, default knobs.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16"),
    # 1: bf16 3x3 s1 p1, default knobs.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="bf16"),
    # 2: fp16 3x3 s2 p1, col_split off.
    dict(KH=3, KW=3, stride=2, PAD=1, dtype="fp16", col_split=False),
    # 3: fp16 3x3 s2 p1, col_split on.
    dict(KH=3, KW=3, stride=2, PAD=1, dtype="fp16", col_split=True),
    # 4: fp16 5x5 s1 p2, default knobs (pad=2).
    dict(KH=5, KW=5, stride=1, PAD=2, dtype="fp16"),
    # 5: fp16 5x5 s2 p2, col_split on, ck=16 (the 5x5 stride-2 window
    # outgrows the LDS at the default ck=32).
    dict(KH=5, KW=5, stride=2, PAD=2, dtype="fp16", col_split=True, ck=16),
    # 6: fp16 3x3 s1 p0 (pad=0).
    dict(KH=3, KW=3, stride=1, PAD=0, dtype="fp16"),
    # 7: fp16 3x3 s1 p1, lds_pad=0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", lds_pad=0),
    # 8: fp16 3x3 s1 p1, lds_wpad=8.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", lds_wpad=8),
    # 9: fp16 3x3 s1 p1, waves_per_eu=2.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_per_eu=2),
    # 10: fp16 3x3 s1 p1, pin_prefetch on.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", pin_prefetch=True),
    # 11: bf16 5x5 s2 p2, col_split + waves_per_eu + pin_prefetch combined
    # (ck=16, as config 5).
    dict(
        ck=16,
        KH=5,
        KW=5,
        stride=2,
        PAD=2,
        dtype="bf16",
        col_split=True,
        waves_per_eu=2,
        pin_prefetch=True,
    ),
    # 12: rejected by both engines: groups 2.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", groups=2),
    # 13: rejected by both engines: fp32 storage.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp32"),
    # 14: rejected by both engines: dilation 2.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", dil=2),
    # 15: rejected by both engines: stride 3.
    dict(KH=3, KW=3, stride=3, PAD=1, dtype="fp16"),
    # 16: rejected by both engines: W 12 (not a multiple of 8).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", W=12),
    # 17: rejected by both engines: ck 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", ck=0),
    # 18: rejected by both engines: waves_m 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_m=0),
    # 19: rejected by both engines: waves_n 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_n=0),
    # 20: rejected by both engines: tile_i 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_i=0),
    # 21: rejected by both engines: tile_j 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_j=0),
    # 22: rejected by both engines: tile_k 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_k=0),
    # 23: rejected by both engines: waves_m -1.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_m=-1),
    # 24: rejected by both engines: wave_size 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", wave_size=0),
    # 25: rejected by both engines: N 16384 makes X 2 GiB, past the
    # masked-access offset (the operand-size refusal).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", N=16384),
    # 26: rejected by both engines: lds_pad 2147483640 (ck + lds_pad
    # overflows a C int; the LDS size is the refusal).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", lds_pad=2147483640),
    # 27: rejected by both engines: lds_pad 2147483640 and lds_wpad
    # 2147483647 (the X window size outgrows a C long long).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        lds_pad=2147483640,
        lds_wpad=2147483647,
    ),
    # 28: fp16 3x3 s1, whole_halo + chiplet_swizzle + commit_skew 5 + load_spread 4.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh"),
    ),
    # 29: config 28 in bf16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh"),
    ),
    # 30: fp16 3x3 s1, whole_halo alone (LDS lead, no skew), waves_per_eu 2.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 0, "wh"),
    ),
    # 31: fp16 3x3 s1, load_spread 8 + whole_halo, no chiplet_swizzle.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 8, "wh"),
    ),
    # 32: fp16 3x3 s1, split_c 2 + whole_halo (split-major grid decode).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 0, 0, 0, "wh"),
    ),
    # 33: fp16 3x3 s1, split_c 2 + chiplet_swizzle (split-major cell axis).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 0, 0, "wh"),
    ),
    # 34: fp16 3x3 s1, split_c 4, no other new knob (C 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        C=128,
        **_aot(1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 16, 4, 0, 0, 0, ""),
    ),
    # 35: bf16 3x3 s1, split_c 4 + chiplet_swizzle + commit_skew + load_spread
    # without whole_halo (C 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        C=128,
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 4, ""),
    ),
    # 36: fp16 3x3 s1, split_c 8 + whole_halo + commit_skew (C 256).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        C=256,
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 8, 0, 5, 0, "wh"),
    ),
    # 37: bf16 3x3 s1, split_c 8 + chiplet_swizzle + commit_skew + load_spread 8
    # (C 256).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        C=256,
        **_aot(1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, ""),
    ),
    # 38: fp16 3x3 s1, 32x32x16 atom, split_c 2 + whole_halo + chiplet + skew + spread.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "32x32x16", 8, 32, 64, 32, 2, 2, 8, 2, 0, 2, 64, 1, 8, "wh"),
    ),
    # 39: fp16 3x3 s2, col_split + chiplet_swizzle + commit_skew.
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="fp16",
        **_aot(2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 8, 1, 64, 5, 0, "cs"),
    ),
    # 40: fp16 3x3 s2, whole_halo (no right halo) + chiplet_swizzle + skew.
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="fp16",
        **_aot(2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    ),
    # 41: bf16 3x3 s2, split_c 4 + col_split + chiplet_swizzle + skew +
    # load_spread (C 128).
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="bf16",
        C=128,
        **_aot(2, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 8, 4, 64, 5, 8, "cs"),
    ),
    # 42: fp16 smallk K 3, chiplet_chunk 16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=3,
        **_aot(1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),
    # 43: bf16 smallk K 3, chiplet_chunk 128.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=3,
        **_aot(1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 128, 0, 0, "sk"),
    ),
    # 44: fp16 smallk K 3, 8 waves, tile_i 8.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=3,
        **_aot(1, 3, "16x16x32", 8, 64, 16, 32, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),
    # 45: fp16 smallk K 4, ck 64, no chiplet_swizzle.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=4,
        **_aot(1, 4, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 0, 0, 0, "sk"),
    ),
    # 46: bf16 smallk K 4, chiplet_chunk 32.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=4,
        **_aot(1, 4, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk"),
    ),
    # 47: fp16 smallk K 4, ck 64, 8 waves, chiplet_chunk 16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=4,
        **_aot(1, 4, "16x16x32", 4, 64, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),
    # 48: fp16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 2 + persist_ep (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=128,
        **_aot(
            1,
            0,
            "16x16x32",
            8,
            64,
            128,
            32,
            2,
            4,
            8,
            0,
            0,
            1,
            64,
            2,
            8,
            "wh+ps2+pe",
        ),
    ),
    # 49: bf16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 1, no load_spread (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=128,
        **_aot(1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh+ps1"),
    ),
    # 50: bf16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 2 + persist_ep (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=128,
        **_aot(
            1,
            0,
            "32x32x16",
            16,
            32,
            128,
            32,
            2,
            4,
            8,
            0,
            0,
            1,
            64,
            1,
            8,
            "wh+ps2+pe",
        ),
    ),
    # 51: fp16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 1 (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=128,
        **_aot(1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 0, "wh+ps1"),
    ),
    # 52: fp16 3x3 s1, persist 2 with narrow halo loads, ck 64.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "ps2"),
    ),
    # 53: bf16 3x3 s2, col_split + persist 2 + persist_ep (K 128).
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="bf16",
        K=128,
        **_aot(
            2,
            0,
            "16x16x32",
            4,
            64,
            128,
            32,
            2,
            2,
            4,
            0,
            0,
            1,
            64,
            3,
            8,
            "cs+ps2+pe",
        ),
    ),
    # 54: fp16 3x3 s1, whole_halo + persist 2, no chiplet_swizzle (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=128,
        **_aot(1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 0, 2, 0, "wh+ps2"),
    ),
    # 55: bf16 3x3 s1, whole_halo + persist 2 + persist_ep, no commit_skew (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=128,
        **_aot(
            1,
            0,
            "16x16x32",
            8,
            64,
            128,
            32,
            2,
            4,
            8,
            0,
            16,
            1,
            64,
            0,
            0,
            "wh+ps2+pe",
        ),
    ),
]


def _spec(idx: int):
    if idx < 0 or idx >= len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    cfg = dict(_CONFIGS[idx])
    KH = cfg.pop("KH")
    KW = cfg.pop("KW")
    stride = cfg.pop("stride")
    PAD = cfg.pop("PAD")
    dtype = cfg.pop("dtype")
    C = cfg.pop("C", 64)
    K = cfg.pop("K", 64)
    over = {k: cfg.pop(k) for k in ("groups", "dil", "W", "N") if k in cfg}
    p = _p(KH, KW, stride, PAD, dtype, C=C, K=K, **over)
    return DirectNchwFwdSpec(problem=p, **cfg), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_direct_conv_nchw_fwd,
        usage="usage: conv_direct_nchw_fwd_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
