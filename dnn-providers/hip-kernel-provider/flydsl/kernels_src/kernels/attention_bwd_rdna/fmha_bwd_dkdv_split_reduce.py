# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Deterministic split-Q / split-KV reduction for SDPA backward (bf16 / f16 / fp32).

Sums `num_splits` fp32 partial buffers `[num_splits, B, H, S, D]` in fixed
split order `s = 0..num_splits-1` and writes `fp32` or casts once to `bf16` / `f16` into `OUT`.
Supports varlen/ragged addressing and skips padded rows so uninitialized workspace rows are never read or written.
Zero atomics, 100% bitwise deterministic across repeated runs.
"""

from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "fmha_bwd_dkdv_split_reduce"
BLOCK_THREADS = 256
VEC = 4  # 4 x f32 = 16-byte load from WS, 8-byte store to OUT

_COMPILE_HINTS = {}


def _carried(values):
    if const_expr(isinstance(values, (list, tuple))):
        return values[0]
    return values


def _elem(dtype_str):
    return {"f16": fx.Float16, "bf16": fx.BFloat16, "fp32": fx.Float32}[dtype_str]


def build_fmha_bwd_dkdv_split_reduce_module(dtype_str):
    if dtype_str not in ("f16", "bf16", "fp32"):
        raise ValueError(dtype_str)
    elem = _elem(dtype_str)
    is_fp32 = dtype_str == "fp32"
    _cache_tag = (KERNEL_NAME, dtype_str)

    def _ptr_ty(ty, align):
        return fx.PointerType.get(
            elem_ty=ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
        )

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def fmha_bwd_dkdv_split_reduce_kernel(
        WS: fx.Pointer,
        OUT: fx.Pointer,
        num_splits: fx.Int32,
        num_batch: fx.Int32,
        num_head: fx.Int32,
        seqlen: fx.Int32,
        hdim: fx.Int32,
        stride_ws_split: fx.Int64,
        stride_ws_batch: fx.Int64,
        stride_ws_head: fx.Int64,
        stride_ws_seq: fx.Int64,
        stride_out_batch: fx.Int64,
        stride_out_head: fx.Int64,
        stride_out_seq: fx.Int64,
        seqinfo_0: fx.Pointer,
        seqinfo_1: fx.Pointer,
        varlen_bits: fx.Int32,
        off_out: fx.Pointer,
        mul_out: fx.Int64,
    ):
        tid = fx.Index(fx.thread_idx.x)
        plane = fx.Index(fx.block_idx.y)

        nh_i = fx.Index(num_head)
        bo = plane // nh_i
        ho = plane - bo * nh_i

        actual_seqlen, _, _ = fmha.decode_addressing(
            varlen_bits, 0, seqlen, seqinfo_0, seqinfo_1, fx.Int32(bo)
        )
        nvec = (fx.Index(hdim) + fx.Index(VEC - 1)) // fx.Index(VEC)
        total = fx.Index(seqlen) * nvec
        i = fx.Index(fx.block_idx.x) * fx.Index(BLOCK_THREADS) + tid
        in_bounds = i < total
        i_c = in_bounds.select(i, fx.Index(0))
        row = i_c // nvec
        col0 = (i_c - row * nvec) * fx.Index(VEC)
        valid = in_bounds & (row < fx.Index(actual_seqlen))

        out_origin = fmha.tensor_origin_gated(
            off_out, mul_out, fx.Int32(bo), stride_out_batch, actual_seqlen
        )
        ws_base = (
            bo * fx.Index(stride_ws_batch)
            + ho * fx.Index(stride_ws_head)
            + row * fx.Index(stride_ws_seq)
            + col0
        )
        out_base = (
            out_origin
            + ho * fx.Index(stride_out_head)
            + row * fx.Index(stride_out_seq)
            + col0
        )

        ws_p = fx.recast_iter(_ptr_ty(fx.Float32, 16), WS)
        out_p = fx.recast_iter(_ptr_ty(elem, 16 if const_expr(is_fp32) else 8), OUT)
        ws_ep = fx.recast_iter(_ptr_ty(fx.Float32, 4), WS)
        out_ep = fx.recast_iter(_ptr_ty(elem, 4 if const_expr(is_fp32) else 2), OUT)

        strides_al = (
            (
                stride_ws_split
                | stride_ws_batch
                | stride_ws_head
                | stride_ws_seq
                | stride_out_batch
                | stride_out_head
                | stride_out_seq
                | mul_out
            )
            & fx.Int64(VEC - 1)
        ) == fx.Int64(0)
        use_vec = strides_al & ((col0 + fx.Index(VEC)) <= fx.Index(hdim))

        ns_i = fx.Index(num_splits)
        ws_s = fx.Index(stride_ws_split)

        if valid:
            if use_vec:
                vt = Vec.make_type(VEC, fx.Float32)
                init_args = [Vec.filled(VEC, 0.0, fx.Float32).ir_value()]
                for isplit, s_args in range(
                    fx.Index(0), ns_i, fx.Index(1), init=init_args
                ):
                    acc = _carried(s_args)
                    off = ws_base + isplit * ws_s
                    acc = acc + fx.ptr_load(ws_p + fx.Int64(off), vt)
                    s_results = yield [acc]
                res = _carried(s_results)
                out_val = res if const_expr(is_fp32) else res.to(elem)
                fx.ptr_store(out_val, out_p + fx.Int64(out_base))
            else:
                hd = fx.Index(hdim)
                init_args = [fx.Float32(0.0) for _ in range_constexpr(VEC)]
                for isplit, s_args in range(
                    fx.Index(0), ns_i, fx.Index(1), init=init_args
                ):
                    base = ws_base - col0 + isplit * ws_s
                    nxt = []
                    for j in range_constexpr(VEC):
                        ok = (col0 + fx.Index(j)) < hd
                        cc = ok.select(col0 + fx.Index(j), fx.Index(0))
                        nxt.append(
                            s_args[j]
                            + fx.ptr_load(ws_ep + fx.Int64(base + cc), fx.Float32)
                        )
                    s_results = yield nxt
                for j in range_constexpr(VEC):
                    if (col0 + fx.Index(j)) < hd:
                        val_j = (
                            fx.Float32(s_results[j])
                            if const_expr(is_fp32)
                            else fx.Float32(s_results[j]).to(elem)
                        )
                        fx.ptr_store(
                            val_j,
                            out_ep + fx.Int64(out_base + fx.Index(j)),
                        )

    @flyc.jit
    def launch_fmha_bwd_dkdv_split_reduce(
        WS: fx.Pointer,
        OUT: fx.Pointer,
        num_splits: fx.Int32,
        num_batch: fx.Int32,
        num_head: fx.Int32,
        seqlen: fx.Int32,
        hdim: fx.Int32,
        stride_ws_split: fx.Int64,
        stride_ws_batch: fx.Int64,
        stride_ws_head: fx.Int64,
        stride_ws_seq: fx.Int64,
        stride_out_batch: fx.Int64,
        stride_out_head: fx.Int64,
        stride_out_seq: fx.Int64,
        seqinfo_0: fx.Pointer,
        seqinfo_1: fx.Pointer,
        varlen_bits: fx.Int32,
        off_out: fx.Pointer,
        mul_out: fx.Int64,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = _cache_tag
        nvec = (fx.Index(hdim) + fx.Index(VEC - 1)) // fx.Index(VEC)
        nblk = (fx.Index(seqlen) * nvec + fx.Index(BLOCK_THREADS - 1)) // fx.Index(
            BLOCK_THREADS
        )
        planes = fx.Index(num_batch) * fx.Index(num_head)
        fmha_bwd_dkdv_split_reduce_kernel(
            WS,
            OUT,
            num_splits,
            num_batch,
            num_head,
            seqlen,
            hdim,
            stride_ws_split,
            stride_ws_batch,
            stride_ws_head,
            stride_ws_seq,
            stride_out_batch,
            stride_out_head,
            stride_out_seq,
            seqinfo_0,
            seqinfo_1,
            varlen_bits,
            off_out,
            mul_out,
        ).launch(grid=(nblk, planes, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    def _launch(*args, **kwargs):
        return flyc.compile(launch_fmha_bwd_dkdv_split_reduce, *args, **kwargs)

    return _launch
