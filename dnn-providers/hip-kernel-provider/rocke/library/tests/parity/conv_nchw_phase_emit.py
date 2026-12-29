#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/conv_nchw_phase_emit.py -- Python reference emitter for the
# parity harness of the phase-split helper kernels of the native-NCHW
# pointwise stride-2 plans (kernels.common.conv_direct_nchw_phase:
# build_subsample, build_scatter). Selects one of N spec configs by argv[1],
# builds it for gfx950 and prints lower_kernel_to_llvm to stdout so it can be
# byte-compared with the C emitter conv_nchw_phase_emit.c. Keep the config
# table in lockstep with that file's make_cfg().
from kernels.common.conv_direct_nchw_phase import (
    ScatterSpec,
    SubsampleSpec,
    build_scatter,
    build_subsample,
)
from _emit_common import run_emit

# idx -> (kind, dtype). 4 and 5 are rejected by both engines (dtype).
_CONFIGS = [
    ("subsample", "fp16"),
    ("subsample", "bf16"),
    ("scatter", "fp16"),
    ("scatter", "bf16"),
    ("subsample", "fp32"),
    ("scatter", "fp32"),
]
#: Configs past the gfx950 table: config ``_N_GFX950 + j`` is config
#: ``_GFX942[j]`` built for gfx942 (the phase copies are arch-neutral).
#: Keep in lockstep with k_gfx942 in conv_nchw_phase_emit.c.
_N_GFX950 = len(_CONFIGS)
_GFX942 = (0, 1, 2, 3)
_CONFIGS = _CONFIGS + [_CONFIGS[i] for i in _GFX942]


def _spec(idx: int):
    if idx < 0 or idx >= len(_CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    arch = "gfx950" if idx < _N_GFX950 else "gfx942"
    kind, dtype = _CONFIGS[idx]
    if kind == "subsample":
        return SubsampleSpec(dtype=dtype), arch
    return ScatterSpec(dtype=dtype), arch


def _build(spec, arch: str = "gfx950"):
    if isinstance(spec, SubsampleSpec):
        return build_subsample(spec, arch)
    return build_scatter(spec, arch)


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: conv_nchw_phase_emit.py <config_index>\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
