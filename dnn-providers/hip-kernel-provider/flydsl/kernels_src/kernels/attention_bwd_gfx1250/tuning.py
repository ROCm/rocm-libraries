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


def _transpose_scope(
    dtype,
    tile,
    cls,
    dropout,
    padded,
    hdim_qk,
    hdim_vo,
    *,
    unmasked,
    length_mask,
    plain_bf16_transpose,
):
    if plain_bf16_transpose:
        if (
            dtype == "bf16"
            and cls == "plain"
            and tile in (64, 128)
            and tile == hdim_qk == hdim_vo
            and not (dropout or padded)
        ):
            return
        raise ValueError("plain BF16 transpose requires exact D64/D128 without dropout")
    if length_mask:
        if (
            dtype in ("bf16", "f16")
            and tile in (64, 128)
            and cls in ("plain", "causal")
            and not (dropout or padded)
            and hdim_qk == hdim_vo == tile
        ):
            return
        raise ValueError(
            "length-masked transpose loads require exact D64/D128 without dropout"
        )
    if (
        dtype == "f16"
        and hdim_qk == hdim_vo == tile == 128
        and cls in ("plain", "causal")
        and not (dropout or padded)
    ):
        return
    expected_class = "plain" if unmasked else "causal"
    if (dtype, tile, cls, bool(dropout), bool(padded), hdim_qk, hdim_vo) != (
        "bf16",
        128,
        expected_class,
        False,
        False,
        128,
        128,
    ):
        raise ValueError(
            f"transpose loads require exact BF16 D128 {expected_class} without dropout"
        )


def dkdv_lds_layout(
    block_q, hd, hdv, num_waves, split_head_dim, transposed_source, transpose_load=False
):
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
    arch,
    dtype,
    tile,
    cls,
    dropout,
    padded,
    hdim_qk,
    hdim_vo,
    *,
    transpose_load=False,
    score_relay=False,
    paired_tdm=False,
    tdm_transport=False,
    length_mask=False,
    plain_bf16_transpose=False,
    **pins,
):
    if length_mask and transpose_load:
        # Check the derived layout, not the donor's redundant transpose tiles.
        pins["transposed_source"] = "derived"
    knobs = _resolve(
        _dkdv.bwd_dkdv_knobs,
        arch,
        dtype,
        tile,
        cls,
        dropout,
        padded,
        hdim_qk,
        hdim_vo,
        pins,
    )
    wide_relay = score_relay and (
        (dtype, tile, hdim_qk, hdim_vo) == ("f16", 256, 256, 256)
        and cls in ("plain", "causal")
        and not (dropout or padded)
        and (knobs.block_q, knobs.block_kv, knobs.num_waves, knobs.contraction_shards)
        == (32, 16, 4, 2)
    )
    fp16_d64_relay = score_relay and (
        (dtype, tile, hdim_qk, hdim_vo) == ("f16", 64, 64, 64)
        and cls in ("plain", "causal")
        and not (dropout or padded)
        and (knobs.block_q, knobs.block_kv, knobs.num_waves, knobs.contraction_shards)
        == (32, 64, 8, 1)
    )
    if score_relay and (
        not transpose_load
        or not knobs.split_head_dim
        or knobs.u2
        or knobs.dump
        or (
            not (wide_relay or fp16_d64_relay)
            and (not knobs.rne or (knobs.num_waves, knobs.contraction_shards) != (8, 1))
        )
    ):
        raise ValueError("score relay requires a qualified transposed split-role tile")
    if not transpose_load:
        return knobs
    geometry = (knobs.block_q, knobs.block_kv)
    if paired_tdm or tdm_transport:
        d64 = (dtype, tile, hdim_qk, hdim_vo) == ("bf16", 64, 64, 64) and geometry in (
            (64, 32),
            (32, 64),
        )
        d32 = (
            paired_tdm
            and dtype in ("bf16", "f16")
            and tile == hdim_qk == hdim_vo == 32
            and geometry == (32, 64)
            and knobs.num_waves == 4
        )
        if (
            not (d64 or d32)
            or cls not in ("plain", "causal")
            or dropout
            or padded
            or knobs.split_head_dim
        ):
            raise ValueError("unsupported paired TDM dK/dV tile")
    elif not (wide_relay or fp16_d64_relay):
        _transpose_scope(
            dtype,
            tile,
            cls,
            dropout,
            padded,
            hdim_qk,
            hdim_vo,
            unmasked=score_relay and cls == "plain",
            length_mask=length_mask,
            plain_bf16_transpose=plain_bf16_transpose,
        )
        short_bf16 = (
            dtype == "bf16"
            and tile == 128
            and cls == "causal"
            and (
                geometry == (32, 32)
                or (
                    geometry == (64, 32)
                    and knobs.num_waves == 4
                    and knobs.split_head_dim
                )
            )
        )
        if geometry != (32, 64) and not (
            short_bf16
            or (length_mask and geometry == (64, 32))
            or (
                length_mask
                and dtype == "bf16"
                and tile == 64
                and geometry == (32, 32)
                and knobs.num_waves == 4
                and knobs.split_head_dim
            )
        ):
            raise ValueError("unsupported transpose dK/dV tile")
    layout = dkdv_lds_layout(
        knobs.block_q,
        tile,
        tile,
        knobs.num_waves,
        knobs.split_head_dim,
        "derived",
        True,
    )
    return BwdDkDvKnobs(
        **(
            asdict(knobs)
            | dict(
                transposed_source="derived",
                lds_bytes=layout.total * 2,
                transpose_load=True,
            )
        )
    )


def bwd_dq_knobs(
    arch,
    dtype,
    tile,
    cls,
    dropout,
    padded,
    hdim_qk,
    hdim_vo,
    *,
    transpose_load=False,
    single_shard=False,
    length_mask=False,
    plain_bf16_transpose=False,
    **pins,
):
    knobs = _resolve(
        _dq.bwd_dq_knobs,
        arch,
        dtype,
        tile,
        cls,
        dropout,
        padded,
        hdim_qk,
        hdim_vo,
        pins,
    )
    if single_shard and (
        not transpose_load
        or knobs.u2
        or knobs.dump
        or (dtype == "bf16" and not knobs.rne)
        or (knobs.num_waves, knobs.contraction_shards) != (4, 1)
    ):
        raise ValueError("single-shard dQ requires transpose loads and four waves")
    exact_d64 = (
        single_shard
        and dtype in ("bf16", "f16")
        and tile == hdim_qk == hdim_vo == 64
        and cls in ("plain", "causal")
        and not (dropout or padded)
    )
    if not transpose_load:
        return knobs
    if not exact_d64:
        _transpose_scope(
            dtype,
            tile,
            cls,
            dropout,
            padded,
            hdim_qk,
            hdim_vo,
            unmasked=single_shard and cls == "plain",
            length_mask=length_mask,
            plain_bf16_transpose=plain_bf16_transpose,
        )
    block_m = 128 if (length_mask or plain_bf16_transpose) and tile == 64 else 64
    if (
        length_mask
        and dtype == "bf16"
        and tile == 64
        and knobs.BLOCK_M == 64
        and knobs.contraction_shards == 1
    ):
        block_m = 64
    if (knobs.BLOCK_M, knobs.block_n, knobs.kt_lds_layout) != (block_m, 32, "scalar"):
        raise ValueError("unsupported transpose dQ tile or K layout")
    return BwdDqKnobs(
        **(
            asdict(knobs)
            | dict(
                lds_bytes=knobs.lds_bytes + knobs.block_n * (8 - _dq.LDS_PAD) * 2,
                transpose_load=True,
            )
        )
    )
