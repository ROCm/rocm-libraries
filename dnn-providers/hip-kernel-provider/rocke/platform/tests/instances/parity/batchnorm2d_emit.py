#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/batchnorm2d_emit.py -- Python reference emitter for the
# BatchNorm2D parity STRESS harness. Selects one of N configs by argv[1]
# (the config index) and prints _native_lower(arch=<the config's arch,
# default gfx950>) to stdout
# so it can be byte-compared with the C emitter batchnorm2d_emit.c.
import sys

from rocke.core.arch import ArchTarget
from rocke.instances.common.batchnorm2d import (
    BatchNorm2DSpec,
    build_batchnorm2d,
)

try:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python as _native_lower
except ImportError:  # pragma: no cover - older reference tree
    from rocke import lower_kernel_to_llvm as _native_lower
from rocke.core.ir_serialize import serialize
from rocke.core.verify import verify

from _emit_common import MODES, hip_case


# (n, c, h, w, block_size, vec, dtype, training, legacy_smv, channels_per_block,
#  n_groups, fast_reduce[, dynamic[, out_dtype[, legacy_stat_form[, arch
#  [, reg_chunks[, ragged]]]]]])
#
# legacy_smv: the former ``save_mean_invstd`` column. Saved statistics are now
# runtime-optional outputs of every training kernel (null ``SavedMean`` skips
# them), so the column no longer selects a different kernel: an index that set
# it builds the same kernel as its ``legacy_smv=False`` twin. It is kept so
# every index keeps its row.
#
# legacy_stat_form: the former ``stat_form`` column. Every inference kernel now
# reads the variance or the inverse standard deviation through one runtime
# ``inv_var`` flag, so the column no longer selects a different kernel: an index
# that set it to ``inv_var`` builds the same kernel as its ``var_eps`` twin. It
# is kept so every index keeps its row.
#
# ``arch`` (default gfx950) is the target the config is built for and lowered
# to; the spec's wave_size is that target's, exactly as the dispatcher sets it,
# so a wave32 config proves both engines build what the dispatcher picks there.
CONFIGS = [
    # --- small single-pass, training ---
    (2, 8, 16, 16, 64, 2, "f16", True, False, 1, 1, False),  # 0
    (2, 8, 16, 16, 64, 2, "bf16", True, False, 1, 1, False),  # 1
    (2, 8, 16, 16, 64, 2, "f16", True, True, 1, 1, False),  # 2  save mean/invstd
    # --- inference (no reduction, no LDS) ---
    (2, 8, 16, 16, 64, 2, "f16", False, False, 1, 1, False),  # 3
    (2, 8, 16, 16, 64, 2, "bf16", False, False, 1, 1, False),  # 4
    # --- vec / block sweep ---
    (2, 8, 32, 32, 128, 4, "f16", True, False, 1, 1, False),  # 5
    (4, 4, 16, 16, 64, 4, "bf16", True, True, 1, 1, False),  # 6
    (1, 16, 8, 8, 64, 2, "f16", True, False, 1, 1, False),  # 7  N=1 (single sample)
    # --- fp16 alias ---
    (2, 8, 16, 16, 64, 2, "fp16", True, False, 1, 1, False),  # 8
    # --- two-pass path: elems_per_thread > 64 ---
    (8, 4, 32, 32, 64, 2, "f16", True, False, 1, 1, False),  # 9  elems=128 -> two-pass
    (
        8,
        4,
        32,
        32,
        64,
        2,
        "bf16",
        False,
        False,
        1,
        1,
        False,
    ),  # 10 two-pass shape, inference
    (8, 4, 32, 32, 64, 4, "f16", True, True, 1, 1, False),  # 11 two-pass + save mv
    # --- channels_per_block > 1 lever ---
    (2, 8, 16, 16, 64, 2, "f16", True, False, 2, 1, False),  # 12 training, cpb=2
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "bf16",
        False,
        False,
        4,
        1,
        False,
    ),  # 13 inference, cpb=4 (all channels, 1 CTA)
    (
        4,
        4,
        16,
        16,
        64,
        4,
        "bf16",
        True,
        True,
        2,
        1,
        False,
    ),  # 14 training + save mv, cpb=2
    (8, 4, 32, 32, 64, 2, "f16", True, False, 4, 1, False),  # 15 two-pass + cpb=4
    # --- n_groups > 1 lever (inference) ---
    (4, 4, 16, 16, 256, 2, "f16", False, False, 1, 2, False),  # 16 ng=2
    (4, 4, 16, 16, 256, 2, "bf16", False, False, 1, 4, False),  # 17 ng=4
    (4, 8, 16, 16, 256, 2, "f16", False, False, 2, 2, False),  # 18 cpb=2 + ng=2
    # --- fast_reduce lever (training-only): wave-shuffle-first Welford ---
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "f16",
        True,
        False,
        1,
        1,
        True,
    ),  # 19 single-wave (block_size==wave_size)
    (
        4,
        4,
        16,
        16,
        128,
        2,
        "bf16",
        True,
        True,
        1,
        1,
        True,
    ),  # 20 cross-warp (num_warps=2) + save mv
    (2, 8, 16, 16, 64, 2, "f16", True, False, 2, 1, True),  # 21 fast_reduce + cpb=2
    # --- HW tail (not divisible by block_size*vec): real CNN shapes ---
    (1, 16, 14, 14, 64, 2, "f16", True, False, 1, 1, False),  # 22 HW=196, training
    (1, 16, 14, 14, 64, 2, "f16", False, False, 1, 1, False),  # 23 HW=196, inference
    (1, 144, 56, 56, 256, 4, "f16", True, False, 1, 1, False),  # 24 HW=3136, training
    (
        1,
        480,
        24,
        24,
        128,
        4,
        "bf16",
        True,
        True,
        1,
        1,
        False,
    ),  # 25 HW=576, save mean/invstd
    (1, 16, 14, 14, 64, 2, "f16", True, False, 1, 1, True),  # 26 HW tail + fast_reduce
    (1, 16, 14, 14, 64, 2, "f16", True, False, 2, 1, False),  # 27 HW tail + cpb=2
    (2, 16, 14, 14, 64, 2, "f16", True, False, 1, 1, False),  # 28 HW tail + N=2
    # --- n_groups > 1 lever (training): each thread accumulates its own
    # Welford partial over its (og, tid_within_row) slice, merged via the
    # same welford_block_reduce_stable/_wave_prologue call the n_groups==1
    # path uses -- always reloads X (no register cache) across pass 1/2 ---
    (4, 4, 16, 16, 256, 2, "f16", True, False, 1, 2, False),  # 29 ng=2, training
    (4, 4, 16, 16, 256, 2, "bf16", True, False, 1, 4, False),  # 30 ng=4, training
    (
        4,
        8,
        16,
        16,
        256,
        2,
        "f16",
        True,
        False,
        2,
        2,
        False,
    ),  # 31 cpb=2 + ng=2, training
    (
        4,
        4,
        16,
        16,
        256,
        2,
        "f16",
        True,
        True,
        1,
        2,
        False,
    ),  # 32 ng=2, training + save mv
    (
        4,
        4,
        16,
        16,
        128,
        2,
        "f16",
        True,
        False,
        1,
        2,
        True,
    ),  # 33 ng=2 + fast_reduce, training
    # --- n_groups > 1, masked tail: HW does not divide hw_threads*vec
    # exactly (7x7=49, 14x14=196 -- shapes no power-of-two hw_threads can
    # tile exactly), exercising the new tail_chunks_ng path ---
    (
        4,
        4,
        7,
        7,
        256,
        2,
        "f16",
        True,
        False,
        1,
        4,
        False,
    ),  # 34 HW=49 pure tail (ept_row_ng=0), training
    (
        4,
        4,
        14,
        14,
        256,
        2,
        "f16",
        True,
        False,
        1,
        4,
        False,
    ),  # 35 HW=196 mixed main+tail, training
    (
        4,
        4,
        7,
        7,
        256,
        2,
        "f16",
        False,
        False,
        1,
        4,
        False,
    ),  # 36 HW=49 pure tail, inference
    (
        4,
        4,
        7,
        7,
        256,
        2,
        "f16",
        True,
        True,
        1,
        4,
        False,
    ),  # 37 HW=49 tail + save mean/invstd
    (4, 4, 7, 7, 128, 2, "f16", True, False, 1, 2, True),  # 38 HW=49 tail + fast_reduce
    (4, 4, 7, 7, 256, 2, "bf16", True, False, 1, 4, False),  # 39 HW=49 tail, bf16
    # --- dynamic (AOT-generic) variant, channels_per_block=1, n_groups=1 ---
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "f16",
        True,
        False,
        1,
        1,
        False,
        True,
    ),  # 40 training, HW tail
    (1, 16, 8, 8, 64, 2, "f16", False, False, 1, 1, False, True),  # 41 inference
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "f16",
        True,
        True,
        1,
        1,
        True,
        True,
    ),  # 42 save_mv + fast_reduce
    # --- dynamic + channels_per_block > 1 (needs no kernel-body masking) ---
    (2, 8, 14, 14, 256, 4, "f16", True, False, 2, 1, False, True),  # 43 cpb=2, training
    (1, 16, 8, 8, 64, 2, "f16", False, False, 4, 1, False, True),  # 44 cpb=4, inference
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "bf16",
        True,
        True,
        2,
        1,
        True,
        True,
    ),  # 45 cpb=2, save_mv+fast_reduce
    # --- dynamic + n_groups > 1 (runtime og-loop, masked hw_threads tail) ---
    (4, 4, 14, 14, 256, 2, "f16", True, False, 1, 2, False, True),  # 46 ng=2, training
    (
        4,
        4,
        7,
        7,
        256,
        2,
        "f16",
        True,
        False,
        1,
        4,
        False,
        True,
    ),  # 47 ng=4, HW=49 pure tail
    (
        4,
        4,
        16,
        16,
        256,
        2,
        "f16",
        False,
        False,
        1,
        2,
        False,
        True,
    ),  # 48 ng=2, inference
    (
        4,
        8,
        14,
        14,
        256,
        2,
        "bf16",
        True,
        True,
        2,
        2,
        True,
        True,
    ),  # 49 cpb=2+ng=2, save_mv+fast_reduce
    # --- wave32 targets: the arch-bound rules are checked against the build's
    # arch, not a fixed gfx950 (a wave32 spec must build for RDNA) ---
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "f16",
        True,
        False,
        1,
        1,
        False,
        False,
        "",
        "",
        "gfx1100",
    ),  # 50
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "f16",
        True,
        False,
        1,
        1,
        True,
        False,
        "",
        "",
        "gfx1100",
    ),  # 51 fast_reduce, 2 waves
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "bf16",
        True,
        True,
        1,
        1,
        True,
        False,
        "",
        "",
        "gfx1201",
    ),  # 52 save mv + fast_reduce
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "f16",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "gfx1100",
    ),  # 53 dynamic
    # --- channels_per_block > 1 with a multi-wave fast_reduce: the
    # cross-warp LDS fold runs once per channel over the same slots, so the
    # channel loop's barrier between them is in the compared IR ---
    (2, 8, 16, 16, 256, 2, "f16", True, False, 2, 1, True),  # 54 4 waves
    (
        2,
        8,
        16,
        16,
        256,
        2,
        "f16",
        True,
        False,
        2,
        1,
        True,
        False,
        "",
        "",
        "gfx1100",
    ),  # 55
    # --- f32 data (static and dynamic) ---
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "f32",
        True,
        False,
        1,
        1,
        False,
        True,
    ),  # 56 dynamic training, HW tail
    (
        1,
        16,
        8,
        8,
        64,
        2,
        "f32",
        False,
        False,
        1,
        1,
        False,
        True,
    ),  # 57 dynamic inference
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "f32",
        True,
        True,
        1,
        1,
        True,
        True,
    ),  # 58 dynamic save_mv + fast_reduce
    (
        4,
        8,
        14,
        14,
        256,
        4,
        "f32",
        True,
        True,
        2,
        2,
        False,
        True,
    ),  # 59 dynamic cpb=2+ng=2, save_mv
    (
        2,
        8,
        16,
        16,
        64,
        2,
        "f32",
        True,
        True,
        1,
        1,
        False,
    ),  # 60 static training + save_mv
    (2, 8, 16, 16, 64, 4, "f32", False, False, 1, 1, False),  # 61 static inference
    # --- dynamic, 16-bit, shipped vec=8 / block 512 class ---
    (
        2,
        8,
        7,
        7,
        512,
        8,
        "bf16",
        True,
        True,
        1,
        1,
        True,
        True,
    ),  # 62 H*W < block*vec (zero-count threads)
    # --- mixed output dtype (f32 Y for f16 / bf16 X) and legacy_stat_form ---
    (2, 8, 14, 14, 256, 4, "f16", True, False, 1, 1, False, True, "f32"),  # 63
    (4, 4, 14, 14, 256, 2, "bf16", True, False, 1, 2, True, True, "f32"),  # 64 ng=2
    (2, 8, 7, 7, 512, 8, "f16", True, False, 1, 1, True, True, "f32"),  # 65 v8 b512
    (1, 16, 8, 8, 64, 2, "f16", False, False, 1, 1, False, True, "", "inv_var"),  # 66
    (
        1,
        16,
        8,
        8,
        64,
        4,
        "bf16",
        False,
        False,
        1,
        1,
        False,
        True,
        "f32",
        "inv_var",
    ),  # 67
    (1, 16, 8, 8, 64, 4, "f32", False, False, 1, 1, False, True, "", "inv_var"),  # 68
    (4, 4, 16, 16, 256, 2, "f16", False, False, 1, 2, False, True, "f32"),  # 69 ng=2
    (2, 8, 16, 16, 64, 2, "f16", True, False, 1, 1, False, False, "f32"),  # 70 static
    (
        8,
        4,
        32,
        32,
        64,
        2,
        "bf16",
        True,
        False,
        1,
        1,
        False,
        False,
        "f32",
    ),  # 71 two-pass
    (4, 4, 7, 7, 256, 2, "f16", True, False, 1, 4, False, False, "f32"),  # 72 ng=4 tail
    (2, 8, 16, 16, 64, 2, "f16", False, False, 1, 1, False, False, "", "inv_var"),  # 73
    (
        4,
        4,
        16,
        16,
        256,
        2,
        "bf16",
        False,
        False,
        1,
        2,
        False,
        False,
        "f32",
        "inv_var",
    ),  # 74 static ng=2 inference, mixed + inv_var
    (2, 8, 16, 16, 64, 4, "f32", False, False, 1, 1, False, False, "", "inv_var"),  # 75
    (
        1,
        16,
        14,
        14,
        64,
        2,
        "f16",
        False,
        False,
        1,
        1,
        False,
        False,
        "f32",
    ),  # 76 HW tail
    # --- register-cached training forward (reg_chunks; dynamic training) ---
    # blocks <= 512 prefetch the running statistics and write them after the
    # stores; a 1024-thread block writes them first (statistics epilogue first)
    (2, 8, 14, 14, 256, 4, "f16", True, False, 1, 1, False, True, "", "", "", 4),  # 77
    (2, 8, 14, 14, 256, 8, "bf16", True, False, 1, 1, True, True, "", "", "", 8),  # 78
    (2, 8, 14, 14, 512, 4, "f32", True, False, 1, 1, True, True, "", "", "", 2),  # 79
    (2, 8, 14, 14, 1024, 4, "f16", True, False, 1, 1, True, True, "", "", "", 12),  # 80
    (
        2,
        8,
        14,
        14,
        1024,
        8,
        "bf16",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "",
        1,
    ),  # 81
    (
        2,
        8,
        14,
        14,
        256,
        1,
        "f16",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "",
        1,
    ),  # 82 vec 1
    (
        2,
        8,
        14,
        14,
        256,
        1,
        "f32",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "",
        2,
    ),  # 83 vec 1
    (
        2,
        8,
        14,
        14,
        512,
        8,
        "f16",
        True,
        False,
        1,
        1,
        False,
        True,
        "f32",
        "",
        "",
        16,
    ),  # 84
    (
        2,
        8,
        14,
        14,
        64,
        4,
        "f16",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "",
        3,
    ),  # 85 one wave
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "fp16",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "",
        4,
    ),  # 86 fp16
    # ragged: H*W not a multiple of vec (end-aligned last chunk of a row)
    (
        2,
        8,
        7,
        7,
        256,
        2,
        "f16",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "",
        2,
        True,
    ),  # 87
    (
        2,
        8,
        7,
        7,
        1024,
        4,
        "bf16",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "",
        6,
        True,
    ),  # 88
    (
        2,
        8,
        7,
        7,
        512,
        8,
        "f16",
        True,
        False,
        1,
        1,
        False,
        True,
        "f32",
        "",
        "",
        3,
        True,
    ),  # 89
    (
        2,
        8,
        7,
        7,
        256,
        4,
        "f32",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "",
        6,
        True,
    ),  # 90
    (
        2,
        8,
        7,
        7,
        1024,
        8,
        "bf16",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "",
        12,
        True,
    ),  # 91
    # wave32 targets
    (
        2,
        8,
        14,
        14,
        256,
        4,
        "f16",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "gfx1100",
        4,
    ),  # 92
    (
        2,
        8,
        7,
        7,
        1024,
        8,
        "bf16",
        True,
        False,
        1,
        1,
        True,
        True,
        "",
        "",
        "gfx1100",
        8,
        True,
    ),  # 93
    (
        2,
        8,
        7,
        7,
        512,
        4,
        "f32",
        True,
        False,
        1,
        1,
        False,
        True,
        "",
        "",
        "gfx1201",
        2,
        True,
    ),  # 94
]


def _arch(idx: int) -> str:
    cfg = CONFIGS[idx]
    return cfg[15] if len(cfg) > 15 and cfg[15] else "gfx950"


def _spec(idx: int) -> BatchNorm2DSpec:
    if idx < 0 or idx >= len(CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    cfg = CONFIGS[idx]
    n, c, h, w, bs, v, dt, training, _legacy_smv, cpb, ng, fr = cfg[:12]
    dynamic = cfg[12] if len(cfg) > 12 else False
    out_dtype = cfg[13] if len(cfg) > 13 else ""
    reg_chunks = cfg[16] if len(cfg) > 16 else 0
    ragged = cfg[17] if len(cfg) > 17 else False
    return BatchNorm2DSpec(
        n=n,
        c=c,
        h=h,
        w=w,
        block_size=bs,
        vec=v,
        dtype=dt,
        training=training,
        out_dtype=out_dtype,
        channels_per_block=cpb,
        n_groups=ng,
        fast_reduce=fr,
        dynamic=dynamic,
        wave_size=ArchTarget.from_gfx(_arch(idx)).wave_size,
        reg_chunks=reg_chunks,
        ragged=ragged,
    )


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write(
            f"usage: batchnorm2d_emit.py <config_index 0..{len(CONFIGS) - 1}> [ll|ir|verify|hip-case]\n"
        )
        return 2
    if sys.argv[1] == "--count":
        sys.stdout.write(str(len(CONFIGS)) + "\n")
        return 0
    idx = int(sys.argv[1])
    mode = sys.argv[2] if len(sys.argv) > 2 else "ll"
    if mode not in MODES:
        sys.stderr.write(f"unknown mode {mode}\n")
        return 2
    spec = _spec(idx)
    arch = _arch(idx)
    kernel = build_batchnorm2d(spec, arch=arch)
    if mode == "ll":
        text = _native_lower(kernel, arch=arch)
        sys.stdout.write(text)
    elif mode == "ir":
        sys.stdout.write(serialize(kernel))
    elif mode == "hip-case":
        sys.stdout.write(hip_case(kernel, arch))
    else:  # verify
        sys.stdout.write("".join(str(d) + "\n" for d in verify(kernel)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
