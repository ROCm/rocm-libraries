# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Direct padded BSHD Q1 backward: halfword tails and ordered FP32 dQ partials."""

from math import ceil

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import ReductionOp, Vector as Vec


def build_producer(dtype, batch, heads, keys, dim, causal, per_wave):
    waves = 4
    tiles = ceil(keys / (waves * per_wave))
    generic = dim < 0
    width = ceil(abs(dim) / 32)
    pitch = width * 32
    elem = fx.BFloat16 if dtype == "bf16" else fx.Float16
    f32, i32 = fx.Float32, fx.Int32

    @fx.struct
    class Scratch:
        partial: fx.Array[f32, waves * pitch, 16]

    @flyc.jit
    def producer(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        QLen: fx.Pointer,
        KLen: fx.Pointer,
        scale: fx.Float32,
        dim: fx.Int32,
    ):
        p_elem = fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, alignment=2)
        p_f32 = fx.PointerType.get(f32.ir_type, fx.AddressSpace.Global, alignment=4)
        p_i32 = fx.PointerType.get(i32.ir_type, fx.AddressSpace.Global, alignment=4)
        p_partial = fx.PointerType.get(
            f32.ir_type, fx.AddressSpace.Global, alignment=width * 4
        )
        Q, K, V, O, DO, DK, DV = [
            fx.recast_iter(p_elem, p) for p in (Q, K, V, O, DO, DK, DV)
        ]
        Stats = fx.recast_iter(p_f32, Stats)
        Partial = fx.recast_iter(p_partial, Partial)
        QLen, KLen = [fx.recast_iter(p_i32, p) for p in (QLen, KLen)]
        tile, h, b = i32(gpu.block_idx.x), i32(gpu.block_idx.y), i32(gpu.block_idx.z)
        tid = i32(gpu.thread_idx.x)
        wave, lane = tid // 32, tid % 32
        flat_head = b * heads + h
        lse = fx.ptr_load(Stats + flat_head, f32)
        q_live = (
            (fx.ptr_load(QLen + b, i32) > 0)
            & (lse != f32(float("inf")))
            & (lse != f32(float("-inf")))
        )
        key_count = fx.ptr_load(KLen + b, i32)
        zero = Vec.from_elements([f32(0)], f32).broadcast_to(width)
        vector_type = Vec.make_type(width, f32)
        lds = fx.SharedAllocator().allocate(Scratch).peek().partial.ptr

        def read_row(ptr, row):
            values = []
            for c in range_constexpr(width):
                col = lane + i32(32 * c)
                valid = col < dim
                value = fx.ptr_load(ptr + row + valid.select(col, i32(0)), elem).to(f32)
                values.append(valid.select(value, f32(0)))
            return Vec.from_elements(values, f32)

        def dot(a, b):
            value = (a * b).reduce(ReductionOp.ADD)
            for bit in range_constexpr(5):
                value = value + gpu.shuffle_xor(value, 16 >> bit, 32)
            return value

        q_row = flat_head * dim
        q, do, o = read_row(Q, q_row), read_row(DO, q_row), read_row(O, q_row)
        delta = dot(o, do)
        for step, carried in range(
            fx.Index(0), fx.Index(per_wave), 1, init=[fx.as_ir_value(zero)]
        ):
            n = tile * (waves * per_wave) + i32(step) * waves + wave
            physical = n < keys
            live = physical & q_live & (n < key_count)
            if const_expr(causal):
                live = live & (n == 0)
            # No physical read beyond the key capacity, even for the last partial tile.
            read_base = ((b * keys + live.select(n, i32(0))) * heads + h) * dim
            k, v = read_row(K, read_base), read_row(V, read_base)
            p = live.select(fx.math.exp(dot(q, k) * scale - lse), f32(0))
            ds = live.select(p * (dot(do, v) - delta) * scale, f32(0))
            dsv = Vec.from_elements([ds], f32).broadcast_to(width)
            if physical:
                out_base = ((b * keys + n) * heads + h) * dim
                for c in range_constexpr(width):
                    col = lane + i32(c * 32)
                    if col < dim:
                        fx.ptr_store(
                            live.select(ds * q[c], f32(0)).to(elem), DK + out_base + col
                        )
                        fx.ptr_store(
                            live.select(p * do[c], f32(0)).to(elem), DV + out_base + col
                        )
            summed = yield [
                fx.as_ir_value(Vec(carried[0]) + Vec(live.select(dsv * k, zero)))
            ]
        fx.ptr_store(Vec(summed), lds + wave * pitch + lane * width)
        gpu.barrier()
        if wave == 0:
            acc = fx.ptr_load(lds + lane * width, vector_type)
            for w in range_constexpr(1, waves):
                acc = acc + fx.ptr_load(lds + w * pitch + lane * width, vector_type)
            fx.ptr_store(
                acc, Partial + (flat_head * tiles + tile) * pitch + lane * width
            )

    @flyc.kernel(known_block_size=[32 * waves, 1, 1])
    def q1_odd_kv(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        QLen: fx.Pointer,
        KLen: fx.Pointer,
        scale: fx.Float32,
    ):
        producer(Q, K, V, O, DO, Stats, DK, DV, Partial, QLen, KLen, scale, i32(dim))

    @flyc.kernel(known_block_size=[32 * waves, 1, 1])
    def q1_tail_kv(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        QLen: fx.Pointer,
        KLen: fx.Pointer,
        scale: fx.Float32,
        actual_dim: fx.Int32,
    ):
        producer(Q, K, V, O, DO, Stats, DK, DV, Partial, QLen, KLen, scale, actual_dim)

    if generic:

        @flyc.jit
        def launch_tail(
            Q: fx.Pointer,
            K: fx.Pointer,
            V: fx.Pointer,
            O: fx.Pointer,
            DO: fx.Pointer,
            Stats: fx.Pointer,
            DK: fx.Pointer,
            DV: fx.Pointer,
            Partial: fx.Pointer,
            QLen: fx.Pointer,
            KLen: fx.Pointer,
            scale: fx.Float32,
            actual_dim: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            q1_tail_kv(
                Q, K, V, O, DO, Stats, DK, DV, Partial, QLen, KLen, scale, actual_dim
            ).launch(
                grid=(tiles, heads, batch), block=(32 * waves, 1, 1), stream=stream
            )

        return launch_tail

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        QLen: fx.Pointer,
        KLen: fx.Pointer,
        scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        q1_odd_kv(Q, K, V, O, DO, Stats, DK, DV, Partial, QLen, KLen, scale).launch(
            grid=(tiles, heads, batch), block=(32 * waves, 1, 1), stream=stream
        )

    return launch


def build_merge(dtype, batch, heads, dim, tiles):
    elem = fx.BFloat16 if dtype == "bf16" else fx.Float16
    f32, i32 = fx.Float32, fx.Int32
    generic = dim < 0
    width = ceil(abs(dim) / 32)
    pitch = width * 32

    @flyc.jit
    def merge(Partial: fx.Pointer, DQ: fx.Pointer, dim: fx.Int32):
        Partial = fx.recast_iter(
            fx.PointerType.get(f32.ir_type, fx.AddressSpace.Global, alignment=4),
            Partial,
        )
        DQ = fx.recast_iter(
            fx.PointerType.get(elem.ir_type, fx.AddressSpace.Global, alignment=2), DQ
        )
        h, col = i32(gpu.block_idx.x), i32(gpu.thread_idx.x)
        if col < dim:
            slot = col % 32 * width + col // 32
            base = h * tiles * pitch + slot
            acc = f32(0)
            for t in range_constexpr(tiles):
                acc = acc + fx.ptr_load(Partial + base + t * pitch, f32)
            fx.ptr_store(acc.to(elem), DQ + h * dim + col)

    @flyc.kernel(known_block_size=[128, 1, 1])
    def q1_odd_dq(Partial: fx.Pointer, DQ: fx.Pointer):
        merge(Partial, DQ, i32(dim))

    @flyc.kernel(known_block_size=[128, 1, 1])
    def q1_tail_dq(Partial: fx.Pointer, DQ: fx.Pointer, actual_dim: fx.Int32):
        merge(Partial, DQ, actual_dim)

    if generic:

        @flyc.jit
        def launch_tail(
            Partial: fx.Pointer,
            DQ: fx.Pointer,
            actual_dim: fx.Int32,
            stream: fx.Stream = fx.Stream(None),
        ):
            q1_tail_dq(Partial, DQ, actual_dim).launch(
                grid=(batch * heads, 1, 1), block=(128, 1, 1), stream=stream
            )

        return launch_tail

    @flyc.jit
    def launch(
        Partial: fx.Pointer, DQ: fx.Pointer, stream: fx.Stream = fx.Stream(None)
    ):
        q1_odd_dq(Partial, DQ).launch(
            grid=(batch * heads, 1, 1), block=(128, 1, 1), stream=stream
        )

    return launch
