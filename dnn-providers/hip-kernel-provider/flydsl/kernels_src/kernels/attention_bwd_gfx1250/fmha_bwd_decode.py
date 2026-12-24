# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""KV-owned gfx1250 BF16 backward decode and deterministic FP32 dQ reduction."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import ReductionOp, Vector as Vec


def build_producer(hq, hk, keys, dim, waves, per_wave):
    heads = hq // hk
    width = dim // 32
    tiles = keys // (waves * per_wave)
    elem = fx.BFloat16
    f32 = fx.Float32
    i32 = fx.Int32

    @fx.struct
    class Scratch:
        partial: fx.Array[f32, waves * heads * dim, 16]

    @flyc.kernel(known_block_size=[32 * waves, 1, 1])
    def q1_kv(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        scale: fx.Float32,
    ):
        vt = Vec.make_type(width, elem)
        ft = Vec.make_type(width, f32)
        p_elem = fx.PointerType.get(
            elem.ir_type, fx.AddressSpace.Global, alignment=width * 2
        )
        p_f32 = fx.PointerType.get(f32.ir_type, fx.AddressSpace.Global, alignment=4)
        p_partial = fx.PointerType.get(
            f32.ir_type, fx.AddressSpace.Global, alignment=width * 4
        )
        Q, K, V, O, DO, DK, DV = [
            fx.recast_iter(p_elem, p) for p in (Q, K, V, O, DO, DK, DV)
        ]
        Stats = fx.recast_iter(p_f32, Stats)
        Partial = fx.recast_iter(p_partial, Partial)
        tile = i32(gpu.block_idx.x)
        group = i32(gpu.block_idx.y)
        tid = i32(gpu.thread_idx.x)
        wave, lane = tid // 32, tid % 32
        col = lane * width
        lds = fx.SharedAllocator().allocate(Scratch).peek().partial.ptr
        q, do, delta, norm = [], [], [], []
        zero = Vec.from_elements([f32(0)], f32).broadcast_to(width)
        for h in range_constexpr(heads):
            head = group * heads + h
            off = head * dim + col
            qh = fx.ptr_load(Q + off, vt).to(f32)
            doh = fx.ptr_load(DO + off, vt).to(f32)
            oh = fx.ptr_load(O + off, vt).to(f32)
            d = (oh * doh).reduce(ReductionOp.ADD)
            for bit in range_constexpr(5):
                d = d + gpu.shuffle_xor(d, 16 >> bit, 32)
            q.append(qh)
            do.append(doh)
            delta.append(d)
            norm.append(fx.ptr_load(Stats + head, f32))
        for key, carry in range(
            fx.Index(0), fx.Index(per_wave), 1, init=[fx.as_ir_value(zero)] * heads
        ):
            n = tile * (waves * per_wave) + i32(key) * waves + wave
            off = (n * hk + group) * dim + col
            k = fx.ptr_load(K + off, vt).to(f32)
            v = fx.ptr_load(V + off, vt).to(f32)
            dk, dv = zero, zero
            dq_next = []
            for h in range_constexpr(heads):
                score = (q[h] * k).reduce(ReductionOp.ADD)
                dp = (do[h] * v).reduce(ReductionOp.ADD)
                for bit in range_constexpr(5):
                    score = score + gpu.shuffle_xor(score, 16 >> bit, 32)
                    dp = dp + gpu.shuffle_xor(dp, 16 >> bit, 32)
                live = (norm[h] != f32(float("inf"))) & (norm[h] != f32(float("-inf")))
                p = live.select(fx.math.exp(score * scale - norm[h]), f32(0))
                ds = live.select(p * (dp - delta[h]) * scale, f32(0))
                pv = Vec.from_elements([p], f32).broadcast_to(width)
                dsv = Vec.from_elements([ds], f32).broadcast_to(width)
                # A dead head contributes exactly zero even with nonfinite inputs.
                dk = dk + Vec(live.select(dsv * q[h], zero))
                dv = dv + Vec(live.select(pv * do[h], zero))
                dq_next.append(
                    fx.as_ir_value(Vec(carry[h]) + Vec(live.select(dsv * k, zero)))
                )
            fx.ptr_store(dk.to(elem), DK + off)
            fx.ptr_store(dv.to(elem), DV + off)
            sums = yield dq_next
        for h in range_constexpr(heads):
            fx.ptr_store(Vec(sums[h]), lds + (wave * heads + h) * dim + col)
        gpu.barrier()
        if wave == i32(0):
            for h in range_constexpr(heads):
                acc = fx.ptr_load(lds + h * dim + col, ft)
                for w in range_constexpr(1, waves):
                    acc = acc + fx.ptr_load(lds + (w * heads + h) * dim + col, ft)
                fx.ptr_store(
                    acc, Partial + ((group * heads + h) * tiles + tile) * dim + col
                )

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
        scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        q1_kv(Q, K, V, O, DO, Stats, DK, DV, Partial, scale).launch(
            grid=(tiles, hk, 1), block=(32 * waves, 1, 1), stream=stream
        )

    return launch


def build_streamed_producer(hq, hk, keys, dim, waves, per_wave):
    """Reuse Q/dO from LDS; one live head shrinks d256 and G16 register pressure."""
    heads, width = hq // hk, dim // 32
    tiles = keys // (waves * per_wave)
    elem, f32, i32 = fx.BFloat16, fx.Float32, fx.Int32

    @fx.struct
    class Scratch:
        queries: fx.Array[elem, 2 * heads * dim, 16]
        normalization: fx.Array[f32, 2 * heads, 16]
        partial: fx.Array[f32, waves * heads * dim, 16]

    @flyc.kernel(known_block_size=[32 * waves, 1, 1])
    def q1_kv_streamed(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        Stats: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        Partial: fx.Pointer,
        scale: fx.Float32,
    ):
        et, ft = Vec.make_type(width, elem), Vec.make_type(width, f32)
        ep = fx.PointerType.get(
            elem.ir_type, fx.AddressSpace.Global, alignment=width * 2
        )
        fp = fx.PointerType.get(f32.ir_type, fx.AddressSpace.Global, alignment=4)
        pp = fx.PointerType.get(
            f32.ir_type, fx.AddressSpace.Global, alignment=width * 4
        )
        Q, K, V, O, DO, DK, DV = [
            fx.recast_iter(ep, x) for x in (Q, K, V, O, DO, DK, DV)
        ]
        Stats, Partial = fx.recast_iter(fp, Stats), fx.recast_iter(pp, Partial)
        tile, group = i32(gpu.block_idx.x), i32(gpu.block_idx.y)
        tid = i32(gpu.thread_idx.x)
        wave, lane = tid // 32, tid % 32
        col = lane * width
        lds = fx.SharedAllocator().allocate(Scratch).peek()
        query, norm, dq = lds.queries.ptr, lds.normalization.ptr, lds.partial.ptr
        zero = Vec.from_elements([f32(0)], f32).broadcast_to(width)
        for h0 in range_constexpr(0, heads, waves):
            h = wave + h0
            if h < i32(heads):
                head = group * heads + h
                off = head * dim + col
                q = fx.ptr_load(Q + off, et)
                do = fx.ptr_load(DO + off, et)
                o = fx.ptr_load(O + off, et).to(f32)
                fx.ptr_store(q, query + h * dim + col)
                fx.ptr_store(do, query + (heads + h) * dim + col)
                delta = (o * do.to(f32)).reduce(ReductionOp.ADD)
                for bit in range_constexpr(5):
                    delta = delta + gpu.shuffle_xor(delta, 16 >> bit, 32)
                if lane == i32(0):
                    fx.ptr_store(delta, norm + h)
                    fx.ptr_store(fx.ptr_load(Stats + head, f32), norm + heads + h)
        for h in range_constexpr(heads):
            fx.ptr_store(zero, dq + (wave * heads + h) * dim + col)
        gpu.barrier()
        for key in range(fx.Index(0), fx.Index(per_wave), 1):
            n = tile * (waves * per_wave) + i32(key) * waves + wave
            off = (n * hk + group) * dim + col
            k = fx.ptr_load(K + off, et).to(f32)
            v = fx.ptr_load(V + off, et).to(f32)
            for head_index, accum in range(
                fx.Index(0),
                fx.Index(heads),
                1,
                init=[fx.as_ir_value(zero), fx.as_ir_value(zero)],
            ):
                active_head = i32(head_index)
                active_q = fx.ptr_load(query + active_head * dim + col, et).to(f32)
                active_do = fx.ptr_load(
                    query + (heads + active_head) * dim + col, et
                ).to(f32)
                active_delta = fx.ptr_load(norm + active_head, f32)
                lse = fx.ptr_load(norm + heads + active_head, f32)
                score = (active_q * k).reduce(ReductionOp.ADD)
                dp = (active_do * v).reduce(ReductionOp.ADD)
                for bit in range_constexpr(5):
                    score = score + gpu.shuffle_xor(score, 16 >> bit, 32)
                    dp = dp + gpu.shuffle_xor(dp, 16 >> bit, 32)
                live = (lse != f32(float("inf"))) & (lse != f32(float("-inf")))
                p = live.select(fx.math.exp(score * scale - lse), f32(0))
                ds = live.select(p * (dp - active_delta) * scale, f32(0))
                pv = Vec.from_elements([p], f32).broadcast_to(width)
                dsv = Vec.from_elements([ds], f32).broadcast_to(width)
                ptr = dq + (wave * heads + active_head) * dim + col
                fx.ptr_store(
                    fx.ptr_load(ptr, ft) + Vec(live.select(dsv * k, zero)), ptr
                )
                result = yield [
                    fx.as_ir_value(
                        Vec(accum[0]) + Vec(live.select(dsv * active_q, zero))
                    ),
                    fx.as_ir_value(
                        Vec(accum[1]) + Vec(live.select(pv * active_do, zero))
                    ),
                ]
            fx.ptr_store(Vec(result[0]).to(elem), DK + off)
            fx.ptr_store(Vec(result[1]).to(elem), DV + off)
        gpu.barrier()
        if wave == i32(0):
            for merge_index in range(fx.Index(0), fx.Index(heads), 1):
                merge_head = i32(merge_index)
                acc = fx.ptr_load(dq + merge_head * dim + col, ft)
                for w in range_constexpr(1, waves):
                    acc = acc + fx.ptr_load(
                        dq + (w * heads + merge_head) * dim + col, ft
                    )
                fx.ptr_store(
                    acc,
                    Partial + ((group * heads + merge_head) * tiles + tile) * dim + col,
                )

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
        scale: fx.Float32,
        stream: fx.Stream = fx.Stream(None),
    ):
        q1_kv_streamed(Q, K, V, O, DO, Stats, DK, DV, Partial, scale).launch(
            grid=(tiles, hk, 1), block=(32 * waves, 1, 1), stream=stream
        )

    return launch


def build_merge(hq, dim, tiles, waves):
    f32, i32 = fx.Float32, fx.Int32
    stride = 4 * waves
    if tiles % stride:
        raise ValueError("merge requires complete groups of tiles")

    @fx.struct
    class Scratch:
        partial: fx.Array[f32, waves * 32, 16]

    @flyc.kernel(known_block_size=[waves * 32, 1, 1])
    def q1_dq(Partial: fx.Pointer, DQ: fx.Pointer):
        vt = Vec.make_type(4, f32)
        Partial = fx.recast_iter(
            fx.PointerType.get(f32.ir_type, fx.AddressSpace.Global, alignment=16),
            Partial,
        )
        DQ = fx.recast_iter(
            fx.PointerType.get(
                fx.BFloat16.ir_type, fx.AddressSpace.Global, alignment=8
            ),
            DQ,
        )
        tid = i32(gpu.thread_idx.x)
        h = i32(gpu.block_idx.x)
        col = tid % 8 * 4
        c = i32(gpu.block_idx.y) * 32 + col
        t = tid // 8
        lds = fx.SharedAllocator().allocate(Scratch).peek().partial.ptr
        zero = Vec.from_elements([f32(0)], f32).broadcast_to(4)
        for i, acc in range(
            fx.Index(0), fx.Index(tiles // stride), 1, init=[fx.as_ir_value(zero)]
        ):
            off = (h * tiles + t + i32(i) * stride) * dim + c
            reduced = yield [
                fx.as_ir_value(Vec(acc[0]) + fx.ptr_load(Partial + off, vt))
            ]
        a = Vec(reduced)
        vals = []
        for i in range_constexpr(4):
            z = a[i] + gpu.shuffle_xor(a[i], 8, 32)
            vals.append(z + gpu.shuffle_xor(z, 16, 32))
        if tid % 32 < i32(8):
            # Each of the eight lanes writes four contiguous columns in this wave's row.
            fx.ptr_store(Vec.from_elements(vals, f32), lds + tid // 32 * 32 + col)
        gpu.barrier()
        if tid < i32(8):
            acc = fx.ptr_load(lds + col, vt)
            for w in range_constexpr(1, waves):
                acc = acc + fx.ptr_load(lds + w * 32 + col, vt)
            fx.ptr_store(acc.to(fx.BFloat16), DQ + h * dim + c)

    @flyc.jit
    def launch(
        Partial: fx.Pointer, DQ: fx.Pointer, stream: fx.Stream = fx.Stream(None)
    ):
        q1_dq(Partial, DQ).launch(
            grid=(hq, dim // 32, 1), block=(waves * 32, 1, 1), stream=stream
        )

    return launch
