#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/batchnorm2d_bwd_emit.py -- Python reference emitter for the
# dynamic NCHW batchnorm2d backward kernels: the single launch
# (build_batchnorm2d_bwd_dynamic, kind "bwd") and the split pair
# (build_batchnorm2d_bwd_split_reduce / _apply, kinds "reduce" / "apply").
# Selects one config by argv[1] and prints the .ll so it can be byte-compared
# with the C emitter batchnorm2d_bwd_emit.c (CONFIGS in lockstep).
from _emit_common import run_emit

from rocke.core.arch import ArchTarget

from rocke.instances.common.batchnorm2d import (
    BatchNorm2DBwdSpec,
    BatchNorm2DBwdSplitSpec,
    build_batchnorm2d_bwd_dynamic,
    build_batchnorm2d_bwd_split_apply,
    build_batchnorm2d_bwd_split_reduce,
)

# (kind, block_size, vec, dtype, channels_per_block, n_groups, fast_reduce[, out_dtype
#  [, recompute_stats, reg_chunks[, ragged[, arch]]]])
# channels_per_block / n_groups / recompute_stats / reg_chunks / ragged apply to kind
# "bwd" only; out_dtype is the dY dtype. ``arch`` (default gfx950) is the lowering
# target; the spec's wave_size is that target's.
CONFIGS = [
    ("bwd", 256, 4, "f16", 1, 1, False),  # 0 defaults
    ("bwd", 256, 4, "bf16", 1, 1, False),  # 1
    ("bwd", 1024, 8, "f16", 1, 1, False),  # 2
    ("bwd", 128, 2, "bf16", 1, 1, True),  # 3
    ("bwd", 512, 8, "f16", 1, 2, False),  # 4 n_groups
    ("bwd", 256, 4, "bf16", 1, 8, True),  # 5
    ("bwd", 1024, 4, "f16", 2, 1, False),  # 6 channels_per_block
    ("bwd", 128, 8, "bf16", 8, 1, True),  # 7
    ("bwd", 512, 2, "f16", 4, 1, True),  # 8
    ("bwd", 256, 8, "f16", 1, 4, False),  # 9
    ("reduce", 256, 8, "f16", 1, 1, False),  # 10 split defaults
    ("apply", 256, 8, "f16", 1, 1, False),  # 11
    ("reduce", 512, 8, "bf16", 1, 1, True),  # 12
    ("apply", 512, 8, "bf16", 1, 1, True),  # 13
    ("reduce", 128, 4, "f16", 1, 1, True),  # 14
    ("apply", 128, 4, "f16", 1, 1, True),  # 15
    ("reduce", 512, 4, "bf16", 1, 1, False),  # 16
    ("apply", 512, 4, "bf16", 1, 1, False),  # 17
    ("bwd", 256, 4, "f32", 1, 1, False),  # 18 f32
    ("bwd", 128, 2, "f32", 1, 2, True),  # 19 f32
    ("reduce", 256, 4, "f32", 1, 1, False),  # 20 f32
    ("apply", 256, 4, "f32", 1, 1, False),  # 21 f32
    ("reduce", 512, 2, "f32", 1, 1, True),  # 22 f32
    ("apply", 512, 2, "f32", 1, 1, True),  # 23 f32
    ("bwd", 256, 4, "f16", 1, 1, False, "f32"),  # 24 f32 dY
    ("bwd", 256, 8, "bf16", 1, 2, True, "f32"),  # 25 f32 dY, n_groups
    ("bwd", 512, 2, "f16", 4, 1, True, "f32"),  # 26 f32 dY, channels_per_block
    ("reduce", 256, 8, "f16", 1, 1, False, "f32"),  # 27 f32 dY
    ("apply", 256, 8, "f16", 1, 1, False, "f32"),  # 28 f32 dY
    ("reduce", 512, 4, "bf16", 1, 1, True, "f32"),  # 29 f32 dY
    ("apply", 512, 4, "bf16", 1, 1, True, "f32"),  # 30 f32 dY
    (
        "bwd",
        1024,
        4,
        "f16",
        1,
        2,
        False,
        "",
        True,
        0,
    ),  # 31 fused statistics (loop), n_groups
    (
        "bwd",
        1024,
        8,
        "bf16",
        1,
        8,
        False,
        "",
        True,
        0,
    ),  # 32 fused statistics, n_groups 8
    (
        "bwd",
        256,
        4,
        "f16",
        1,
        1,
        True,
        "",
        True,
        0,
    ),  # 33 fused statistics, one group, fast_reduce
    ("bwd", 256, 4, "f32", 1, 1, False, "", True, 0),  # 34 fused statistics f32
    ("bwd", 1024, 8, "f16", 1, 4, False, "f32", True, 0),  # 35 fused statistics, f32 dY
    (
        "bwd",
        256,
        4,
        "f16",
        2,
        1,
        True,
        "",
        True,
        0,
    ),  # 36 fused statistics, channels_per_block
    ("bwd", 256, 1, "f16", 1, 1, True, "", True, 1),  # 37 register-cached fused, vec 1
    ("bwd", 512, 4, "bf16", 1, 1, True, "", True, 4),  # 38 register-cached fused
    (
        "bwd",
        256,
        4,
        "f16",
        1,
        1,
        False,
        "",
        True,
        8,
    ),  # 39 register-cached fused, LDS trees
    ("bwd", 256, 2, "f32", 1, 1, True, "", True, 2),  # 40 register-cached fused f32
    (
        "bwd",
        512,
        8,
        "f16",
        1,
        1,
        True,
        "f32",
        True,
        2,
    ),  # 41 register-cached fused, f32 dY
    (
        "bwd",
        64,
        4,
        "f16",
        1,
        1,
        True,
        "",
        True,
        3,
    ),  # 42 register-cached fused, one wave
    ("bwd", 1024, 8, "f16", 1, 1, True, "", False, 1),  # 43 register-cached saved
    (
        "bwd",
        512,
        2,
        "bf16",
        1,
        1,
        False,
        "",
        False,
        1,
    ),  # 44 register-cached saved, LDS trees
    (
        "bwd",
        256,
        1,
        "f32",
        1,
        1,
        True,
        "",
        False,
        8,
    ),  # 45 register-cached saved f32, vec 1
    (
        "bwd",
        256,
        4,
        "bf16",
        1,
        1,
        True,
        "f32",
        False,
        16,
    ),  # 46 register-cached saved, f32 dY
    # ragged register-cached (H*W not a multiple of vec), fused statistics
    ("bwd", 1024, 8, "f16", 1, 1, False, "", True, 8, True),  # 47
    ("bwd", 512, 4, "bf16", 1, 1, True, "", True, 4, True),  # 48
    ("bwd", 512, 8, "f16", 1, 1, True, "f32", True, 2, True),  # 49 f32 dY
    ("bwd", 256, 2, "f32", 1, 1, False, "", True, 3, True),  # 50
    # ragged register-cached, saved statistics
    ("bwd", 512, 4, "f16", 1, 1, True, "", False, 8, True),  # 51
    ("bwd", 256, 8, "bf16", 1, 1, False, "f32", False, 16, True),  # 52 f32 dY
    ("bwd", 256, 2, "f32", 1, 1, True, "", False, 1, True),  # 53
    # wave32 targets
    ("bwd", 256, 4, "f16", 1, 1, True, "", True, 4, True, "gfx1100"),  # 54
    ("bwd", 512, 8, "bf16", 1, 1, True, "", False, 2, False, "gfx1100"),  # 55
]


class _Sel:
    def __init__(self, kind, spec):
        self.kind, self.spec = kind, spec


def _spec(idx: int):
    if idx < 0 or idx >= len(CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    kind, bs, vec, dt, cpb, ng, fr = CONFIGS[idx][:7]
    od = CONFIGS[idx][7] if len(CONFIGS[idx]) > 7 else ""
    rs, kk = CONFIGS[idx][8:10] if len(CONFIGS[idx]) > 8 else (False, 0)
    rg = CONFIGS[idx][10] if len(CONFIGS[idx]) > 10 else False
    arch = CONFIGS[idx][11] if len(CONFIGS[idx]) > 11 else "gfx950"
    if kind == "bwd":
        spec = BatchNorm2DBwdSpec(
            block_size=bs,
            vec=vec,
            dtype=dt,
            channels_per_block=cpb,
            n_groups=ng,
            fast_reduce=fr,
            out_dtype=od,
            recompute_stats=rs,
            reg_chunks=kk,
            ragged=rg,
            wave_size=ArchTarget.from_gfx(arch).wave_size,
        )
    else:
        spec = BatchNorm2DBwdSplitSpec(
            block_size=bs, vec=vec, dtype=dt, fast_reduce=fr, out_dtype=od
        )
    return _Sel(kind, spec), arch


def _build(sel, arch="gfx950"):
    if sel.kind == "bwd":
        return build_batchnorm2d_bwd_dynamic(sel.spec)
    if sel.kind == "reduce":
        return build_batchnorm2d_bwd_split_reduce(sel.spec)
    return build_batchnorm2d_bwd_split_apply(sel.spec)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage=f"usage: batchnorm2d_bwd_emit.py <config_index 0..{len(CONFIGS) - 1}> [ll|ir|verify]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
