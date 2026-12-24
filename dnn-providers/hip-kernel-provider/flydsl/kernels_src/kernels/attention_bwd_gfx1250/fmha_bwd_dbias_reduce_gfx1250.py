# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Not vendored: written for this provider; it has no upstream.
"""gfx1250 broadcast dBias reduction, with FP32 accumulation and IEEE adds."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

BLOCK_THREADS = 256


def _carried(values):
    """The one value an `scf.for` with a single carried value hands back (it is unwrapped, not a one-element list)."""
    if const_expr(isinstance(values, (list, tuple))):
        return values[0]
    return values


def build_dbias_reduce(dtype_str):
    elem = {"f16": fx.Float16, "bf16": fx.BFloat16, "fp32": fx.Float32}[dtype_str]
    fp32 = dtype_str == "fp32"
    align = 4 if fp32 else 2
    VEC = 16 // align
    # The original names are serialized in saved split plans.
    symbol = (
        "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0"
        if fp32
        else "fmha_bwd_dbias_reduce_gfx11_kernel_0"
    )
    _cache_tag = (symbol, dtype_str)

    def _to_acc(value):
        return value if fp32 else value.to(fx.Float32)

    def _to_output(value):
        return value if fp32 else value.to(elem)

    def _ptr_ty(ty, align):
        return fx.PointerType.get(
            elem_ty=ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
        )

    @flyc.kernel(name=symbol, known_block_size=[BLOCK_THREADS, 1, 1])
    def dbias_reduce_kernel(
        DB: fx.Pointer,
        DBias: fx.Pointer,
        num_batch: fx.Int32,
        num_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        reduce_batch: fx.Int32,
        reduce_head: fx.Int32,
        stride_ws_batch: fx.Int64,
        stride_ws_head: fx.Int64,
        stride_ws_seq: fx.Int64,
        stride_out_batch: fx.Int64,
        stride_out_head: fx.Int64,
        stride_out_seq: fx.Int64,
    ):
        tid = fx.Index(fx.thread_idx.x)
        plane = fx.Index(fx.block_idx.y)

        # output plane -> (bo, ho); the reduced dim contributes extent 1 to the plane count and all of its extent to the terms
        out_heads = (reduce_head != fx.Int32(0)).select(fx.Int32(1), num_head)
        n_batch_t = (reduce_batch != fx.Int32(0)).select(num_batch, fx.Int32(1))
        n_head_t = (reduce_head != fx.Int32(0)).select(num_head, fx.Int32(1))
        bo = plane // fx.Index(out_heads)
        ho = plane - bo * fx.Index(out_heads)
        b0 = (reduce_batch != fx.Int32(0)).select(fx.Index(0), bo)
        h0 = (reduce_head != fx.Int32(0)).select(fx.Index(0), ho)

        nvec = (fx.Index(seqlen_k) + fx.Index(VEC - 1)) // fx.Index(VEC)
        total = fx.Index(seqlen_q) * nvec
        i = fx.Index(fx.block_idx.x) * fx.Index(BLOCK_THREADS) + tid
        valid = i < total
        # an out-of-range thread works on vector 0 of row 0 (always in bounds) and stores nothing
        i_c = valid.select(i, fx.Index(0))
        q = i_c // nvec
        col0 = (i_c - q * nvec) * fx.Index(VEC)

        ws_row = q * fx.Index(stride_ws_seq) + col0
        out_row = (
            (b0 * fx.Index(stride_out_batch) + h0 * fx.Index(stride_out_head))
            + q * fx.Index(stride_out_seq)
            + col0
        )
        ws_term0 = (
            b0 * fx.Index(stride_ws_batch) + h0 * fx.Index(stride_ws_head) + ws_row
        )

        ws_p = fx.recast_iter(_ptr_ty(elem, 16), DB)
        out_p = fx.recast_iter(_ptr_ty(elem, 16), DBias)
        ws_ep = fx.recast_iter(_ptr_ty(elem, align), DB)
        out_ep = fx.recast_iter(_ptr_ty(elem, align), DBias)

        strides_al = (
            (
                stride_ws_batch
                | stride_ws_head
                | stride_ws_seq
                | stride_out_batch
                | stride_out_head
                | stride_out_seq
            )
            & fx.Int64(VEC - 1)
        ) == fx.Int64(0)
        use_vec = strides_al & ((col0 + fx.Index(VEC)) <= fx.Index(seqlen_k))

        n_batch_i = fx.Index(n_batch_t)
        n_head_i = fx.Index(n_head_t)
        ws_b = fx.Index(stride_ws_batch)
        ws_h = fx.Index(stride_ws_head)

        if use_vec:
            vt = Vec.make_type(VEC, elem)
            init_args = [Vec.filled(VEC, 0.0, fx.Float32).ir_value()]
            for ib, b_args in range(
                fx.Index(0), n_batch_i, fx.Index(1), init=init_args
            ):
                for ih, h_args in range(
                    fx.Index(0), n_head_i, fx.Index(1), init=b_args
                ):
                    acc = _carried(h_args)
                    off = ws_term0 + ib * ws_b + ih * ws_h
                    acc = acc + _to_acc(fx.ptr_load(ws_p + fx.Int64(off), vt))
                    h_results = yield [acc]
                b_results = yield h_results
            res = _carried(b_results)
            if valid:
                fx.ptr_store(_to_output(res), out_p + fx.Int64(out_row))
        else:
            # element-wise: VEC independent FP32 accumulators, columns masked at Sk
            sk = fx.Index(seqlen_k)
            init_args = [fx.Float32(0.0) for _ in range_constexpr(VEC)]
            for ib, b_args in range(
                fx.Index(0), n_batch_i, fx.Index(1), init=init_args
            ):
                for ih, h_args in range(
                    fx.Index(0), n_head_i, fx.Index(1), init=b_args
                ):
                    base = ws_term0 - col0 + ib * ws_b + ih * ws_h
                    nxt = []
                    for j in range_constexpr(VEC):
                        ok = (col0 + fx.Index(j)) < sk
                        cc = ok.select(col0 + fx.Index(j), fx.Index(0))
                        nxt.append(
                            h_args[j]
                            + _to_acc(fx.ptr_load(ws_ep + fx.Int64(base + cc), elem))
                        )
                    h_results = yield nxt
                b_results = yield h_results
            for j in range_constexpr(VEC):
                if valid & ((col0 + fx.Index(j)) < sk):
                    fx.ptr_store(
                        _to_output(fx.Float32(b_results[j])),
                        out_ep + fx.Int64(out_row + fx.Index(j)),
                    )

    @flyc.jit
    def launch_dbias_reduce(
        DB: fx.Pointer,
        DBias: fx.Pointer,
        num_batch: fx.Int32,
        num_head: fx.Int32,
        seqlen_q: fx.Int32,
        seqlen_k: fx.Int32,
        reduce_batch: fx.Int32,
        reduce_head: fx.Int32,
        stride_ws_batch: fx.Int64,
        stride_ws_head: fx.Int64,
        stride_ws_seq: fx.Int64,
        stride_out_batch: fx.Int64,
        stride_out_head: fx.Int64,
        stride_out_seq: fx.Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = _cache_tag
        nvec = (fx.Index(seqlen_k) + fx.Index(VEC - 1)) // fx.Index(VEC)
        nblk = (fx.Index(seqlen_q) * nvec + fx.Index(BLOCK_THREADS - 1)) // fx.Index(
            BLOCK_THREADS
        )
        out_b = (reduce_batch != fx.Int32(0)).select(fx.Int32(1), num_batch)
        out_h = (reduce_head != fx.Int32(0)).select(fx.Int32(1), num_head)
        planes = fx.Index(out_b) * fx.Index(out_h)
        dbias_reduce_kernel(
            DB,
            DBias,
            num_batch,
            num_head,
            seqlen_q,
            seqlen_k,
            reduce_batch,
            reduce_head,
            stride_ws_batch,
            stride_ws_head,
            stride_ws_seq,
            stride_out_batch,
            stride_out_head,
            stride_out_seq,
        ).launch(grid=(nblk, planes, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return launch_dbias_reduce
