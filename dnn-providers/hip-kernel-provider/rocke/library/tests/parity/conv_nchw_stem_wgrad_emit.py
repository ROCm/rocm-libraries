#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_nchw_stem_wgrad_emit.py -- Python reference emitter for the
# parity harness of the helper kernels of the polyphase native-NCHW stem /
# patch wgrad plans (kernels.common.conv_direct_nchw_stem_wgrad:
# build_stem_phase_split, build_stem_gather). Selects one of N spec configs by
# argv[1], builds it for gfx950 and prints lower_kernel_to_llvm to stdout so it
# can be byte-compared with the C emitter conv_nchw_stem_wgrad_emit.c. Keep the
# config table in lockstep with that file's make_cfg().
from kernels.common.conv_direct_nchw_stem_wgrad import (
    StemGatherSpec,
    StemPhaseSplitSpec,
    build_stem_gather,
    build_stem_phase_split,
)
from _emit_common import run_emit

# idx -> ("split", dtype, factor) or ("gather", dtype, R, P). 8..10 are
# rejected by both engines (dtype, factor).
_CONFIGS = [
    ("split", "fp16", 2),
    ("split", "bf16", 2),
    ("split", "fp16", 4),
    ("split", "bf16", 8),
    ("split", "fp16", 16),
    ("gather", "fp16", 7, 3),
    ("gather", "bf16", 3, 1),
    ("gather", "fp16", 5, 2),
    ("split", "fp32", 2),
    ("split", "fp16", 3),
    ("gather", "fp32", 7, 3),
]
#: Configs past the gfx950 table: config ``_N_GFX950 + j`` is config
#: ``_GFX942[j]`` built for gfx942 (the stem copies are arch-neutral; 8 is refused on both).
#: Keep in lockstep with k_gfx942 in conv_nchw_stem_wgrad_emit.c.
_N_GFX950 = len(_CONFIGS)
_GFX942 = (0, 1, 3, 5, 6, 8)
_CONFIGS = _CONFIGS + [_CONFIGS[i] for i in _GFX942]


def _spec(idx: int):
    if idx < 0 or idx >= len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    arch = "gfx950" if idx < _N_GFX950 else "gfx942"
    cfg = _CONFIGS[idx]
    if cfg[0] == "split":
        return StemPhaseSplitSpec(dtype=cfg[1], factor=cfg[2]), arch
    return StemGatherSpec(R=cfg[2], P=cfg[3], dtype=cfg[1]), arch


def _build(spec, arch: str = "gfx950"):
    if isinstance(spec, StemPhaseSplitSpec):
        return build_stem_phase_split(spec, arch)
    return build_stem_gather(spec, arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_nchw_stem_wgrad_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
