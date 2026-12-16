#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_direct_nchw_wgrad_emit.py -- Python reference emitter for the
# native-NCHW direct wgrad convolution parity harness. Selects one of N
# sampled spec configs by argv[1], builds the DirectNchwWgradSpec, calls
# build_direct_conv_nchw_wgrad(spec, arch="gfx950") and prints
# lower_kernel_to_llvm to stdout so it can be byte-compared with the C
# emitter conv_direct_nchw_wgrad_emit.c. Keep the config table in lockstep with
# that file's make_cfg().
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    build_direct_conv_nchw_wgrad,
)
from _emit_common import run_emit


def _p(KH, KW, stride, PAD, dtype="fp16", groups=1, dil=1, W=32, N=2):
    return DirectConvProblem(
        N=N,
        H=32,
        W=W,
        groups=groups,
        cpg=64,
        kpg=64,
        KH=KH,
        KW=KW,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
        dil_h=dil,
        dil_w=dil,
    )


# idx -> (problem kwargs, spec kwargs). Keep this table in lockstep with
# make_cfg() in conv_direct_nchw_wgrad_emit.c (same numbering, same coverage:
# fp16/bf16, 3x3/5x5, stride 1/2, every knob touched at least once).
_CONFIGS = [
    # 0: baseline fp16 3x3 s1 p1, default knobs.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16"),
    # 1: bf16 3x3 s1 p1, default knobs.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="bf16"),
    # 2: fp16 3x3 s2 p1, tile_w=16 (the default 32-column tile spills at
    # stride 2).
    dict(KH=3, KW=3, stride=2, PAD=1, dtype="fp16", tile_w=16),
    # 3: fp16 5x5 s1 p2 (pad=2), y_groups=5 + epilogue="direct" (the default
    # tiles hold all 25 taps: 400 accumulator registers per lane).
    dict(KH=5, KW=5, stride=1, PAD=2, dtype="fp16", y_groups=5, epilogue="direct"),
    # 4: fp16 5x5 s2 p2, y_groups=5 + epilogue="direct".
    dict(KH=5, KW=5, stride=2, PAD=2, dtype="fp16", y_groups=5, epilogue="direct"),
    # 5: fp16 3x3 s1 p1, lds_pad=0, stage_group=8.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", lds_pad=0, stage_group=8),
    # 6: fp16 3x3 s1 p1, mfma_order="ks".
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", mfma_order="ks"),
    # 7: fp16 3x3 s1 p1, prefetch=False.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", prefetch=False),
    # 8: fp16 3x3 s1 p1, xcd_remap=False.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", xcd_remap=False),
    # 9: fp16 3x3 s1 p1, waves_per_eu=2, tile_c=32 (two waves per EU cap a
    # lane at 256 registers; the default 64x64 tile spills under that cap).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_per_eu=2, tile_c=32),
    # 10: fp16 3x3 s1 p1, epilogue="direct" + y_groups=3.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        epilogue="direct",
        y_groups=3,
        tile_m=32,
        tile_c=32,
        waves_m=1,
        waves_c=2,
    ),
    # 11: fp16 3x3 s1 p1, atomic=False (plain-store epilogue, lds).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", atomic=False),
    # 12: fp16 3x3 s2 p1, lds_buffers=2, tile_h=2 (prefetch stays True).
    dict(KH=3, KW=3, stride=2, PAD=1, dtype="fp16", lds_buffers=2, tile_h=2),
    # 13: fp16 3x3 s1 p1, kmap="2row" with the matching pads.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        kmap="2row",
        tile_h=2,
        tile_w=16,
        lds_pad=8,
        lds_wpad=2,
    ),
    # 14: bf16 5x5 s2 p2, waves_t=5 (KH/y_groups * KW = 25 taps, waves_t | 25).
    dict(
        KH=5,
        KW=5,
        stride=2,
        PAD=2,
        dtype="bf16",
        tile_m=32,
        tile_c=32,
        waves_m=1,
        waves_c=1,
        waves_t=5,
    ),
    # 15: fp16 3x3 s1 p1, small tiles / wave split. (No pad-0 config: W and
    # Wo = W - 2 cannot both be multiples of 8.)
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        tile_m=32,
        tile_c=32,
        waves_m=1,
        waves_c=1,
    ),
    # 16: fp16 3x3 s1 p1, kmap="2row" + lds_buffers=2 combined.
    dict(
        KH=3,
        KW=3,
        stride=1,
        PAD=1,
        dtype="fp16",
        kmap="2row",
        tile_h=2,
        lds_pad=8,
        lds_buffers=2,
    ),
    # 17: rejected by both engines: groups 2.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", groups=2),
    # 18: rejected by both engines: fp32 storage.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp32"),
    # 19: rejected by both engines: dilation 2.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", dil=2),
    # 20: rejected by both engines: stride 3.
    dict(KH=3, KW=3, stride=3, PAD=1, dtype="fp16"),
    # 21: rejected by both engines: W 12 (not a multiple of 8).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", W=12),
    # 22: rejected by both engines: tile_m 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_m=0),
    # 23: rejected by both engines: tile_c 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_c=0),
    # 24: rejected by both engines: tile_h 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_h=0),
    # 25: rejected by both engines: tile_w 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", tile_w=0),
    # 26: rejected by both engines: waves_m 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_m=0),
    # 27: rejected by both engines: waves_c 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_c=0),
    # 28: rejected by both engines: waves_t 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_t=0),
    # 29: rejected by both engines: y_groups 0.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", y_groups=0),
    # 30: rejected by both engines: waves_m -1.
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", waves_m=-1),
    # 31: rejected by both engines: N 16384 makes X 2 GiB, past the
    # masked-access offset (the operand-size refusal).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", N=16384),
    # 32: rejected by both engines: lds_pad 10527040 (the X window outgrows
    # a C int; the LDS size is the refusal).
    dict(KH=3, KW=3, stride=1, PAD=1, dtype="fp16", lds_pad=10527040),
    # 33: rejected by both engines: lds_pad 2147483640 and lds_wpad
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
    over = {k: cfg.pop(k) for k in ("groups", "dil", "W", "N") if k in cfg}
    p = _p(KH, KW, stride, PAD, dtype, **over)
    return DirectNchwWgradSpec(problem=p, **cfg), "gfx950"


def main() -> int:
    return run_emit(
        _spec,
        build_direct_conv_nchw_wgrad,
        usage="usage: conv_direct_nchw_wgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
