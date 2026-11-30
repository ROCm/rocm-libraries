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
)
from _emit_common import run_emit


def _p(KH, KW, stride, PAD, dtype="fp16", C=64, K=64):
    return DirectConvProblem(
        N=2,
        H=32,
        W=32,
        groups=1,
        cpg=C,
        kpg=K,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
    )


def _aot(*row):
    """Spec knobs of one AOT geometry-table row (the nchw_fwd_knobs mapping)."""
    _s, _k, atom, ti, tj, tk, ck, wm, wn, sg, wpe, pad, sc, xc, skew, ls, flags = row
    knobs = dict(
        atom=atom,
        tile_i=ti,
        tile_j=tj,
        tile_k=tk,
        ck=ck,
        waves_m=wm,
        waves_n=wn,
        stage_group=sg,
        waves_per_eu=wpe,
        lds_pad=pad,
        split_c=sc,
        chiplet_swizzle=bool(xc),
        chiplet_chunk=xc or 64,
        commit_skew=skew,
        load_spread=ls,
        whole_halo="wh" in flags.split("+"),
        col_split="cs" in flags.split("+"),
        smallk="sk" in flags.split("+"),
    )
    for flag in flags.split("+"):
        if flag.startswith("ps"):
            knobs["persist"] = int(flag[2:])
        elif flag == "pe":
            knobs["persist_ep"] = 1
    return knobs


# idx -> (problem kwargs, spec kwargs). Keep this table in lockstep with
# make_cfg() in conv_direct_nchw_fwd_emit.c (same numbering, same coverage:
# fp16/bf16, 3x3/5x5, stride 1/2, pad 0/1/2, every knob touched at least once).
# Optional C / K override the problem's channel counts (default 64 / 64).
# Configs 12.. are rows of the AOT geometry table (nchw_fwd_knobs).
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
    # 5: fp16 5x5 s2 p2, col_split on.
    dict(KH=5, KW=5, stride=2, PAD=2, dtype="fp16", col_split=True),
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
    # 11: bf16 5x5 s2 p2, col_split + waves_per_eu + pin_prefetch combined.
    dict(
        KH=5,
        KW=5,
        stride=2,
        PAD=2,
        dtype="bf16",
        col_split=True,
        waves_per_eu=2,
        pin_prefetch=True,
    ),
    # 12: fp16 3x3 s1, whole_halo + chiplet_swizzle + commit_skew 5 + load_spread 4.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh"),
    ),
    # 13: config 12 in bf16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh"),
    ),
    # 14: fp16 3x3 s1, whole_halo alone (LDS lead, no skew), waves_per_eu 2.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 0, "wh"),
    ),
    # 15: fp16 3x3 s1, load_spread 8 + whole_halo, no chiplet_swizzle.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 8, "wh"),
    ),
    # 16: fp16 3x3 s1, split_c 2 + whole_halo (split-major grid decode).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 0, 0, 0, "wh"),
    ),
    # 17: fp16 3x3 s1, split_c 2 + chiplet_swizzle (split-major cell axis).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 0, 0, "wh"),
    ),
    # 18: fp16 3x3 s1, split_c 4, no other new knob (C 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        C=128,
        **_aot(1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 16, 4, 0, 0, 0, ""),
    ),
    # 19: bf16 3x3 s1, split_c 4 + chiplet_swizzle + commit_skew + load_spread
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
    # 20: fp16 3x3 s1, split_c 8 + whole_halo + commit_skew (C 256).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        C=256,
        **_aot(1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 8, 0, 5, 0, "wh"),
    ),
    # 21: bf16 3x3 s1, split_c 8 + chiplet_swizzle + commit_skew + load_spread 8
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
    # 22: fp16 3x3 s1, 32x32x16 atom, split_c 2 + whole_halo + chiplet + skew + spread.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "32x32x16", 8, 32, 64, 32, 2, 2, 8, 2, 0, 2, 64, 1, 8, "wh"),
    ),
    # 23: fp16 3x3 s2, col_split + chiplet_swizzle + commit_skew.
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="fp16",
        **_aot(2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 8, 1, 64, 5, 0, "cs"),
    ),
    # 24: fp16 3x3 s2, whole_halo (no right halo) + chiplet_swizzle + skew.
    dict(
        KH=3,
        KW=3,
        stride=2,
        PAD=1,
        dtype="fp16",
        **_aot(2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    ),
    # 25: bf16 3x3 s2, split_c 4 + col_split + chiplet_swizzle + skew +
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
    # 26: fp16 smallk K 3, chiplet_chunk 16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=3,
        **_aot(1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),
    # 27: bf16 smallk K 3, chiplet_chunk 128.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=3,
        **_aot(1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 128, 0, 0, "sk"),
    ),
    # 28: fp16 smallk K 3, 8 waves, tile_i 8.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=3,
        **_aot(1, 3, "16x16x32", 8, 64, 16, 32, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),
    # 29: fp16 smallk K 4, ck 64, no chiplet_swizzle.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=4,
        **_aot(1, 4, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 0, 0, 0, "sk"),
    ),
    # 30: bf16 smallk K 4, chiplet_chunk 32.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=4,
        **_aot(1, 4, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk"),
    ),
    # 31: fp16 smallk K 4, ck 64, 8 waves, chiplet_chunk 16.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=4,
        **_aot(1, 4, "16x16x32", 4, 64, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    ),  # 32: fp16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 2 + persist_ep (K 128).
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
    # 33: bf16 3x3 s1, t8x64x128 16x16x32, whole_halo + persist 1, no load_spread (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="bf16",
        K=128,
        **_aot(1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh+ps1"),
    ),
    # 34: bf16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 2 + persist_ep (K 128).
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
    # 35: fp16 3x3 s1, t16x32x128 32x32x16, whole_halo + persist 1 (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=128,
        **_aot(1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 0, "wh+ps1"),
    ),
    # 36: fp16 3x3 s1, persist 2 with narrow halo loads, ck 64.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        **_aot(1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "ps2"),
    ),
    # 37: bf16 3x3 s2, col_split + persist 2 + persist_ep (K 128).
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
    # 38: fp16 3x3 s1, whole_halo + persist 2, no chiplet_swizzle (K 128).
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        K=128,
        **_aot(1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 0, 2, 0, "wh+ps2"),
    ),
    # 39: bf16 3x3 s1, whole_halo + persist 2 + persist_ep, no commit_skew (K 128).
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
    p = _p(KH, KW, stride, PAD, dtype, C, K)
    return DirectNchwFwdSpec(problem=p, **cfg), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_direct_conv_nchw_fwd,
        usage="usage: conv_direct_nchw_fwd_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
