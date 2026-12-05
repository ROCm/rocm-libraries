# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Concrete gfx1250 records, including the guarded exact D128 transpose schedules."""

from dataclasses import asdict, dataclass, replace

from kernels.attention_bwd_rdna import fmha_tuning_bwd_dkdv_gfx11 as _dkdv
from kernels.attention_bwd_rdna import fmha_tuning_bwd_dq_gfx11 as _dq


@dataclass(frozen=True)
class BwdDkDvKnobs(_dkdv.BwdDkDvKnobs):
    transpose_load: bool = False


@dataclass(frozen=True)
class BwdDqKnobs(_dq.BwdDqKnobsGfx11):
    transpose_load: bool = False


def _transpose_scope(dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, *, unmasked=False):
    expected_class = "plain" if unmasked else "causal"
    if (dtype, tile, cls, bool(dropout), bool(padded), hdim_qk, hdim_vo) != (
        "bf16", 128, expected_class, False, False, 128, 128
    ):
        raise ValueError(f"transpose loads require exact BF16 D128 {expected_class} without dropout")


def dkdv_lds_layout(block_q, hd, hdv, num_waves, split_head_dim, transposed_source, transpose_load=False):
    # Derived loads allocate no transposed tiles. Increasing the storage width
    # by four gives the retained +8 row pitch without changing donor defaults.
    extra = 8 - _dkdv.LDS_PAD if transpose_load else 0
    return _dkdv.lds_layout(
        block_q, hd + extra, hdv + extra, num_waves, split_head_dim, transposed_source
    )


def _resolve(factory, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins):
    if arch != "gfx1250":
        raise ValueError(f"expected concrete gfx1250, got {arch!r}")
    # Keep wave32 geometry, 16-deep logical K slices, and the conservative
    # donor LDS/scheduling limits. Only the instruction and target are new.
    knobs = factory(
        "gfx12-generic", dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, **pins
    )
    return replace(knobs, arch=arch)


def bwd_dkdv_knobs(
    arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo,
    *, transpose_load=False, score_relay=False, **pins,
):
    knobs = _resolve(
        _dkdv.bwd_dkdv_knobs, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins
    )
    if score_relay and (
        not transpose_load or not knobs.split_head_dim or knobs.u2 or knobs.dump or not knobs.rne
        or (knobs.num_waves, knobs.contraction_shards) != (8, 1)
    ):
        raise ValueError("score relay requires transpose loads and eight waves with split roles")
    if not transpose_load:
        return knobs
    _transpose_scope(dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo,
                     unmasked=score_relay and cls == "plain")
    if (knobs.block_q, knobs.block_kv) != (32, 64):
        raise ValueError("transpose dK/dV requires Q32/BK64")
    layout = dkdv_lds_layout(
        knobs.block_q, tile, tile, knobs.num_waves, knobs.split_head_dim, "derived", True
    )
    return BwdDkDvKnobs(**(asdict(knobs) | dict(
        transposed_source="derived", lds_bytes=layout.total * 2, transpose_load=True
    )))


def bwd_dq_knobs(
    arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo,
    *, transpose_load=False, single_shard=False, **pins,
):
    knobs = _resolve(
        _dq.bwd_dq_knobs, arch, dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, pins
    )
    if single_shard and (
        not transpose_load or knobs.u2 or knobs.dump or not knobs.rne
        or (knobs.num_waves, knobs.contraction_shards) != (4, 1)
    ):
        raise ValueError("single-shard dQ requires transpose loads and four waves")
    if not transpose_load:
        return knobs
    _transpose_scope(
        dtype, tile, cls, dropout, padded, hdim_qk, hdim_vo, unmasked=single_shard and cls == "plain"
    )
    if (knobs.BLOCK_M, knobs.block_n, knobs.kt_lds_layout) != (64, 32, "scalar"):
        raise ValueError("transpose dQ requires M64/N32 scalar K layout")
    return BwdDqKnobs(**(asdict(knobs) | dict(
        lds_bytes=knobs.lds_bytes + knobs.block_n * (8 - _dq.LDS_PAD) * 2,
        transpose_load=True
    )))
