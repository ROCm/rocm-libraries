# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Concrete gfx1250 records for the unchanged RDNA4 v8 backward schedules."""

from dataclasses import replace

from kernels.attention_bwd_rdna import fmha_tuning_bwd_dkdv_gfx11 as _dkdv
from kernels.attention_bwd_rdna import fmha_tuning_bwd_dq_gfx11 as _dq


def _resolve(factory, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins):
    if arch != "gfx1250":
        raise ValueError(f"expected concrete gfx1250, got {arch!r}")
    # Keep wave32 geometry, 16-deep logical K slices, and the conservative
    # donor LDS/scheduling limits. Only the instruction and target are new.
    knobs = factory(
        "gfx12-generic", dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins
    )
    return replace(knobs, arch=arch)


def bwd_dkdv_knobs(arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins):
    return _resolve(
        _dkdv.bwd_dkdv_knobs, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins
    )


def bwd_dq_knobs(arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins):
    return _resolve(
        _dq.bwd_dq_knobs, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins
    )
