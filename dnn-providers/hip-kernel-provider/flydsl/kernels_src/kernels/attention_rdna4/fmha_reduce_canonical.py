# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Canonical cross-shard LDS reduction helper for FlyDSL SDPA kernels.

Kept in its own module so updating the RDNA / RDNA4 / CDNA reduction order
does not perturb the explicit shared-input cohort digest of the separately
pinned gfx1250 backward packs until gfx1250 migrates to this helper.
"""

from kernels.attention_rdna4.fmha_common_gfx1201 import (
    lds_barrier,
    lds_f32_load,
    lds_f32_store,
)

import flydsl.expr as fx
from flydsl.expr import arith, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

__all__ = ["reduce_s_across_shards"]


def reduce_s_across_shards(
    s_accs,
    *,
    lds_byte_base,
    byte0,
    wave_id,
    lane,
    q_tile_in_block,
    num_shards,
    f32_per_wave,
    warp_size,
    acc=8,
    barrier_fn=None,
    use_sched_barrier=True,
):
    """Sum one Q row sub-tile's S (and optional dP) accumulators across QK shards via LDS.

    Each shard-wave writes its partial sum over its own slice of BLOCK_DMODEL to a
    private LDS slot, then every shard-wave reads all shards in canonical order
    ``0..num_shards-1`` under ``arith.FastMathFlags.none`` so every shard computes
    bit-identical reduced tiles regardless of its own ``shard_id``.
    """
    barrier = lds_barrier if barrier_fn is None else barrier_fn
    s_flat = [fx.as_ir_value(Vec(a)[r]) for a in s_accs for r in range_constexpr(acc)]

    own_byte = arith.addi(
        lds_byte_base,
        fx.as_ir_value(
            fx.Int32(byte0)
            + fx.Int32(wave_id * fx.Index(f32_per_wave) + lane) * fx.Int32(4)
        ),
    )
    for e in range_constexpr(len(s_flat)):
        lds_f32_store(own_byte, e * warp_size * 4, fx.Index(0), s_flat[e])
    barrier()

    base_group = q_tile_in_block * fx.Index(num_shards * f32_per_wave)
    base_byte = arith.addi(
        lds_byte_base,
        fx.as_ir_value(fx.Int32(byte0) + fx.Int32(base_group + lane) * fx.Int32(4)),
    )
    # Canonical shard order 0..num_shards-1 from LDS using a single base VGPR plus
    # compile-time constant byte offsets so ds_load_b32 folds offsets into immediates
    # and every shard wave computes the exact same reduced tile. When use_sched_barrier
    # is True and num_shards > 2, retire each group of reductions before the barrier so
    # LLVM does not sink all adds past the barrier and hold num_shards * len(s_flat) raw
    # loads live across it.
    with arith.fastmath(arith.FastMathFlags.none):
        for e in range_constexpr(len(s_flat)):
            v = lds_f32_load(base_byte, e * warp_size * 4, fx.Index(0))
            for s in range_constexpr(1, num_shards):
                v = v + lds_f32_load(
                    base_byte, (s * f32_per_wave + e * warp_size) * 4, fx.Index(0)
                )
            s_flat[e] = v
            if use_sched_barrier and num_shards > 2 and (e & 3) == 3:
                rocdl.sched_barrier(0)
    barrier()

    return [
        Vec.from_elements(
            [fx.Float32(s_flat[st * acc + r]) for r in range_constexpr(acc)],
            fx.Float32,
        ).ir_value()
        for st in range_constexpr(len(s_accs))
    ]
