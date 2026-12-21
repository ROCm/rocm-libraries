# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Local fork of attention_bwd_rdna/fmha_bwd_dkdv_f32_gfx11.py for concrete gfx1250.
# Not vendored: written for this provider from the FlyDSL SDPA backward sweep (see README.md); its sources are listed below.
#
# Provenance carried over from the sweep snapshot:
# Derived from: AITER aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py @ 8253efc4059516f492df597b80ce5311e9fda8bd
# via the attention_rdna gfx11 port: the runtime ABI, varlen / window / dropout / bias conventions are those of `fmha_bwd_dkdv_gfx11.py`; the algorithm is
# the fp32 VALU skeleton (AOTriton's fp32 `bwd_kernel_dk_dv`, MIT). compiler: flydsl 0.3.4

"""fp32 dK / dV backward attention for concrete gfx1250: VALU FMAs, no WMMA.

The gfx950 runtime ABI of `fmha_bwd_dkdv_gfx950.py` (argument names, order and annotations of the launcher), exactly as the 16-bit gfx11 kernel; every
tensor is fp32 (Q, K, V, dO, dK, dV and the bias; LSE' and Delta from `fmha_bwd_prep_f32_gfx11`). The geometry, thread maps and the per-step algorithm are
documented in `fmha_tuning_bwd_dkdv_f32_gfx11.py` (one workgroup owns `block_kv` kv rows and loops the Q axis in `block_q`-row tiles; S, dP, P and dS through
LDS; owner accumulators in registers; fixed-order fp32 accumulation; `sm_scale` applied once to dK).

Scope: classes `plain`, `causal` and `bias`, each with baked dropout (`bk,1`) or without, exact head dims (hdim_qk = hdim_vo = tile) or padded
(`padded=1`: the runtime `hdim_qk` / `hdim_vo` <= tile), any sequence lengths (ragged Q and KV tiles), MHA / GQA and varlen addressing through the shared
decoders (`fmha.decode_addressing`: CUMULATIVE / INDIVIDUAL lengths (`seqused_k`), ARRAY positions); each tensor starts at its own origin (`fmha.tensor_origin_gated`), LSE' and Delta come from the compact `[B, H, max_seqlen_q]` workspace. Other classes
and `dform=rt` raise `ValueError`. There is no dump object.

Padded head: a column at or past its runtime extent (Q, K and dK: `hdim_qk`; dO, V and dV: `hdim_vo`) is zero on every load (the address is clamped to
column 0 and the value selected away, so the caller's bytes are never read) and is never stored. Every store is one scalar, so a straddle needs no special
form: each element is its own predicated store.

Ragged tiles: a Q row or KV row past its sequence is a clamped duplicate of the sequence's last row; its P is selected to 0 after the exponential (never
multiplied), so it adds nothing; KV rows past the sequence are not stored.

Dropout (compile time): the gfx950 map (`philox.py`), one Philox call per (q, kv) pair of the thread (the kv column of a thread slot is fixed for the whole
kernel, so is its slot of each call). dV takes `keep * scale * P`, dS = P (keep * scale * dP - Delta) with the undropped P. A GQA group draws a distinct
plane per query head. Class `causal`: the runtime `(window_left, window_right)` pair is resolved per sequence; `rt_flags` bit 3 selects
distances relative to the bottom-right diagonal. A key c is visible to query i iff i - wl <= c <= i + wr. A KV tile visits only the Q tiles its band reaches (zero tiles
possible: the zeros are still stored). Class `bias`: P = exp2((sm_scale S + bias - lse') log2e), the bias `(batch, q head, q row, kv col)` at
`stride_b_batch / stride_b_head / stride_b_seq_q` (kv column contiguous; stride 0 broadcast), read at row and column clamped into the sequence; the
exponent chain carries no `nnan`/`ninf` (a `-inf` bias, "never attend", must reach `exp2`, which returns exactly 0). dB is the dQ kernel's store.
"""

import math as host_math


from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha
from kernels.attention_bwd_gfx1250._window import resolve_window
from kernels.attention_rdna4.philox import Philox, keep_mask
from kernels.attention_bwd_gfx1250 import _schedule as tun
from kernels.attention_gfx1250_prefill.fmha_buffer_managers import (
    ProducerCtx,
    _tdm_band_descriptor,
)

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "fmha_bwd_dkdv_f32_gfx1250_kernel"
_LOG2E = host_math.log2(host_math.e)

_COMPILE_HINTS = {
    "fast_fp_math": True,
    "unsafe_fp_math": True,
}


def build_fmha_bwd_dkdv_f32_gfx1250_module_primary(
    meta,
    knobs,
    runtime_axes=(),
    *,
    fp32_wmma=False,
    wmma_runtime_seq=False,
    wmma_tail=False,
    wmma_channel_splits=1,
    wmma_pair_read=False,
    wmma_tdm=False,
    wmma_head_split=False,
    wmma_query_rows=0,
):
    """Build the concrete gfx1250 fp32 dK/dV kernel for a resolved (meta, knobs) pair; `meta` is `variant_gfx11.Meta`, `knobs` the record of
    `fmha_tuning_bwd_dkdv_f32_gfx11.bwd_dkdv_knobs`."""
    if knobs.arch != "gfx1250":
        raise ValueError("this fp32 dK/dV kernel requires the concrete gfx1250 target")
    if not knobs.legal:
        raise ValueError(f"the dK/dV knob record is not legal: {knobs.illegal_reason}")
    if tuple(runtime_axes):
        raise ValueError(
            f"runtime axes {tuple(runtime_axes)} are not built: dropout is baked (dform=bk)"
        )
    if meta.dtype != "fp32":
        raise ValueError(f"the f32 dK/dV supports fp32, got {meta.dtype!r}")
    if meta.cls not in ("plain", "causal", "bias"):
        raise ValueError(
            f"the gfx11 dK/dV builds classes 'plain', 'causal' and 'bias'; got cls={meta.cls!r}"
        )
    if not meta.padded and not (meta.hdim_qk == meta.hdim_vo == meta.tile):
        raise ValueError(
            f"an exact build needs hdim_qk == hdim_vo == tile ({meta.tile}); got ({meta.hdim_qk}, {meta.hdim_vo})"
        )
    if meta.hdim_qk > meta.tile or meta.hdim_vo > meta.tile:
        raise ValueError(
            f"hdim ({meta.hdim_qk}, {meta.hdim_vo}) exceeds the tile {meta.tile}"
        )
    if knobs.block_dmodel != meta.tile or knobs.block_dmodel_v != meta.tile:
        raise ValueError("the knob record was resolved for another tile")

    G = knobs.geometry
    BM, BN, T_, TPR, NPAIR, HD = G.block_q, G.block_kv, G.T, G.tpr, G.npair, meta.tile
    if fp32_wmma and (
        meta.dropout
        or (meta.padded and not wmma_tail)
        or meta.cls not in (("plain", "causal", "bias") if wmma_tail else ("plain",))
        or knobs.dump
        or HD not in ((32, 64, 128, 256) if wmma_tail else (32, 64, 128))
        or BM not in (16, 32)
        or BN != knobs.num_waves * 16
        or HD % (16 * wmma_channel_splits) != 0
    ):
        raise ValueError(
            "FP32 WMMA requires plain attention and whole wave-owned tiles"
        )
    CH = G.chunks
    LY = G.lds()
    PITCH = tun.LDS_PITCH
    O_Q, O_DO, O_K, O_V, O_P, O_DS = LY.o_q, LY.o_do, LY.o_k, LY.o_v, LY.o_p, LY.o_ds
    chunk_col0 = [sum(CH[:c]) for c in range(len(CH))]
    chunk_acc0 = [
        sum(tun.cols_per_thread(w, TPR) for w in CH[:c]) for c in range(len(CH))
    ]
    NACC = G.acc_per_tensor()
    WAVES_PER_EU = knobs.waves_per_eu
    SCHED_STRATEGY = knobs.sched_strategy
    PADDED_HEAD = bool(meta.padded)
    CAUSAL = meta.cls == "causal"
    BIAS = meta.cls == "bias"
    DROPOUT = bool(meta.dropout)
    PHILOX = Philox(width=32)
    if DROPOUT and PHILOX.width != 32:
        raise ValueError(
            "the gfx11 dropout map is Philox 4x32 (the gfx950 map); the width table must fall back to 32 for this arch"
        )
    PHILOX_RN = PHILOX.randoms_per_offset

    # Exponent chain: no `nnan` / `ninf` (a -inf bias entry, a +inf LSE' must reach exp2); contract + reassoc only.
    fm_e = fmha.FastMath("safe")
    # Exponent chain of a bias object: contract only. No `nnan`/`ninf` (a -inf bias entry must reach exp2) and no `reassoc` (it would let the
    # compiler undo "combine in natural units, scale by log2 e last").
    fm_bias = fmha.FastMath("safe")
    fm_bias.flags = fx.arith.FastMathFlags.contract

    def _gptr(ptr):
        return fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Float32.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=4,
            ),
            ptr,
        )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Float32, LY.total, 16]

    LDS_PAD = 4 if wmma_tdm else (2 if HD in (64, 128, 256) else 0)
    WMMA_BM = wmma_query_rows or (16 if HD == 128 else BM)

    BL_STRIDE = BN + 1
    BL_BASE = 2 * (WMMA_BM + BN) * (HD + LDS_PAD)
    BL_WORDS = WMMA_BM * BL_STRIDE if BIAS else 0

    @fx.struct
    class WmmaStorage:
        buf: fx.Array[fx.Float32, BL_BASE + BL_WORDS, 16]

    @flyc.kernel(known_block_size=[T_, 1, 1])
    def fmha_bwd_dkdv_f32_gfx1250_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
    ):
        if const_expr(fp32_wmma):
            # Exact tile-aligned dense MHA. Each wave owns 16 keys.
            tid = fx.Int32(gpu.thread_idx.x)
            lane = tid % fx.Int32(16)
            half = (tid // fx.Int32(16)) % fx.Int32(2)
            local_key = tid // fx.Int32(32) * fx.Int32(16) + lane
            bx = fx.Int32(gpu.block_idx.x)
            k0 = (bx // fx.Int32(wmma_channel_splits)) * fx.Int32(BN)
            col0 = (bx % fx.Int32(wmma_channel_splits)) * fx.Int32(
                HD // wmma_channel_splits
            )
            h = fx.Int64(gpu.block_idx.y)
            b = fx.Int64(gpu.block_idx.z)
            if const_expr(wmma_head_split):
                group_size_abi = fx.Int64(num_head_q // num_head_k)
                own = b % group_size_abi
                b = b // group_size_abi
                qh_first = h * group_size_abi + own
                gradient_head = qh_first
            else:
                qh_first = h
                gradient_head = h
            qb = b * stride_q_batch + h * stride_q_head
            kb = b * stride_k_batch + h * stride_k_head
            vb = b * stride_v_batch + h * stride_v_head
            ob = b * stride_do_batch + h * stride_do_head
            dkb = b * stride_dk_batch + gradient_head * stride_dk_head
            dvb = b * stride_dv_batch + gradient_head * stride_dv_head
            q_ptr, do_ptr = _gptr(Q), _gptr(DO)
            k_ptr, v_ptr = _gptr(K), _gptr(V)
            dk_ptr, dv_ptr = _gptr(DK), _gptr(DV)
            l_ptr, delta_ptr = _gptr(LSE), _gptr(Delta)
            seq_q = max_seqlen_q if const_expr(wmma_runtime_seq) else fx.Int32(512)
            stats = (b * fx.Int64(num_head_q) + h) * fx.Int64(seq_q)
            lds = fx.SharedAllocator().allocate(WmmaStorage).peek().buf.ptr
            KL, VL, QL, OL = 0, BN * HD, 2 * BN * HD, (2 * BN + WMMA_BM) * HD

            def physical(index):
                return index + (index // fx.Int32(HD)) * fx.Int32(LDS_PAD)

            def stage_scalar(ptr, base, stride, first, offset, rows, length, dim):
                for it in range_constexpr(rows * HD // T_):
                    item = tid + fx.Int32(it * T_)
                    rr = item // fx.Int32(HD)
                    cc = item % fx.Int32(HD)
                    address = (
                        base + (fx.Int64(first) + fx.Int64(rr)) * stride + fx.Int64(cc)
                    )
                    if const_expr(wmma_tail):
                        valid = (first + rr < length) & (cc < dim)
                        addr = valid.select(address, base)
                        value = valid.select(
                            fx.ptr_load(ptr + addr, fx.Float32), fx.Float32(0)
                        )
                    else:
                        value = fx.ptr_load(ptr + address, fx.Float32)
                    fx.ptr_store(value, lds + physical(fx.Int32(offset) + item))

            def stage(ptr, base, stride, first, offset, rows, length, dim):
                if const_expr(wmma_tdm):
                    slab = fx.Int64(fx.ptrtoint(ptr)) + base * fx.Int64(4)
                    use_tdm = (
                        (slab % fx.Int64(16) == fx.Int64(0))
                        & (stride % fx.Int64(4) == fx.Int64(0))
                        & (stride >= fx.Int64(HD))
                        & (stride < fx.Int64(1 << 30))
                        & (fx.Int32(first) + fx.Int32(rows) <= length)
                        & (dim == fx.Int32(HD))
                    )
                    if use_tdm:
                        ptr_ty = fx.PointerType.get(
                            elem_ty=fx.Float32.ir_type,
                            address_space=fx.AddressSpace.Global,
                            alignment=16,
                        )
                        _tdm_band_descriptor(
                            bases=[
                                fx.Int32(fx.ptrtoint(lds))
                                + physical(fx.Int32(offset)) * fx.Int32(4)
                            ],
                            n_block=rows,
                            hdim=HD,
                            pad_elems=LDS_PAD,
                            padded_row_bytes=(HD + LDS_PAD) * 4,
                            ptr_x=fx.inttoptr(ptr_ty, slab),
                            stride_seq=stride,
                            stride_head=fx.Int64(0),
                            head=fx.Int32(0),
                            row0=fx.Int64(first),
                            valid=fx.Int32(rows),
                            ctx=ProducerCtx(
                                producer_warp=tid // fx.Int32(32),
                                num_producer_warps=knobs.num_waves,
                            ),
                            elem_dtype=fx.Float32,
                        ).async_load()
                    else:
                        stage_scalar(
                            ptr, base, stride, first, offset, rows, length, dim
                        )
                else:
                    stage_scalar(ptr, base, stride, first, offset, rows, length, dim)

            def ld(offset):
                return fx.ptr_load(lds + physical(fx.Int32(offset)), fx.Float32)

            def pair(offset):
                if const_expr(wmma_pair_read):
                    return fx.ptr_load(
                        lds + physical(fx.Int32(offset)), Vec.make_type(2, fx.Float32)
                    )
                return Vec.from_elements(
                    [ld(offset), ld(offset + fx.Int32(1))], fx.Float32
                )

            atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 4, fx.Float32, fx.Float32))

            def dot(v, w, s):
                af = fx.make_rmem_tensor(2, fx.Float32)
                bf = fx.make_rmem_tensor(2, fx.Float32)
                cf = fx.make_rmem_tensor(8, fx.Float32)
                af.store(v)
                bf.store(w)
                cf.store(Vec(s))
                fx.gemm(atom, cf, af, bf, cf)
                return Vec(cf.load())

            def peer(x):
                return fx.Float32(x).shuffle_xor(fx.Int32(16), fx.Int32(32))

            stage(k_ptr, kb, stride_k_seq, k0, KL, BN, max_seqlen_k, hdim_qk)
            stage(v_ptr, vb, stride_v_seq, k0, VL, BN, max_seqlen_k, hdim_vo)
            if const_expr(wmma_tdm):
                tdm_ops.tensor_wait(0)
            gpu.barrier()
            scale = sm_scale * fx.Float32(_LOG2E)
            zero = Vec.filled(8, 0.0, fx.Float32)
            chunks = HD // (16 * wmma_channel_splits)
            result = [zero.ir_value() for _ in range_constexpr(2 * chunks)]
            extent = seq_q
            if const_expr(CAUSAL):
                first_q = (k0 // fx.Int32(WMMA_BM)) * fx.Int32(WMMA_BM)
            if const_expr(wmma_tail):
                rows = (
                    fx.max(seq_q - first_q, fx.Int32(0))
                    if const_expr(CAUSAL)
                    else seq_q
                )
                qtiles = (rows + fx.Int32(WMMA_BM - 1)) // fx.Int32(WMMA_BM)
                group_size = (
                    fx.Int32(1)
                    if const_expr(wmma_head_split)
                    else num_head_q // num_head_k
                )
                extent = qtiles * group_size * fx.Int32(WMMA_BM)
            for qindex, prior in range(fx.Int32(0), extent, WMMA_BM, init=result):
                q0 = qindex
                if const_expr(wmma_tail):
                    tile = fx.Int32(qindex) // fx.Int32(WMMA_BM)
                    qh = (
                        qh_first
                        if const_expr(wmma_head_split)
                        else h * fx.Int64(group_size) + fx.Int64(tile // qtiles)
                    )
                    q0 = (tile % qtiles) * fx.Int32(WMMA_BM)
                    if const_expr(CAUSAL):
                        q0 = first_q + q0
                    qb = b * stride_q_batch + qh * stride_q_head
                    ob = b * stride_do_batch + qh * stride_do_head
                    stats = (b * fx.Int64(num_head_q) + qh) * fx.Int64(seq_q)
                stage(q_ptr, qb, stride_q_seq, q0, QL, WMMA_BM, seq_q, hdim_qk)
                stage(do_ptr, ob, stride_do_seq, q0, OL, WMMA_BM, seq_q, hdim_vo)
                if const_expr(BIAS):
                    bias_ptr = _gptr(Bias)
                    b_base = b * stride_b_batch + qh * stride_b_head
                    for it in range_constexpr(WMMA_BM * BN // T_):
                        item = tid + fx.Int32(it * T_)
                        br = item // fx.Int32(BN)
                        bc = item % fx.Int32(BN)
                        q_abs = fx.Int64(q0 + br)
                        k_abs = fx.Int64(k0 + bc)
                        b_valid = (q_abs < fx.Int64(seq_q)) & (
                            k_abs < fx.Int64(max_seqlen_k)
                        )
                        b_addr = (
                            b_base
                            + b_valid.select(q_abs, fx.Int64(0)) * stride_b_seq_q
                            + b_valid.select(k_abs, fx.Int64(0))
                        )
                        bv_s = b_valid.select(
                            fx.ptr_load(bias_ptr + b_addr, fx.Float32), fx.Float32(0)
                        )
                        fx.ptr_store(
                            bv_s,
                            lds + fx.Int32(BL_BASE) + br * fx.Int32(BL_STRIDE) + bc,
                        )
                if const_expr(wmma_tdm):
                    tdm_ops.tensor_wait(0)
                gpu.barrier()
                scores = [zero for _ in range_constexpr(WMMA_BM // 16)]
                dscores = [zero for _ in range_constexpr(WMMA_BM // 16)]
                for step in range_constexpr(HD // 4):
                    cc = fx.Int32(step * 4) + half * fx.Int32(2)
                    k = pair(fx.Int32(KL) + local_key * fx.Int32(HD) + cc)
                    v = pair(fx.Int32(VL) + local_key * fx.Int32(HD) + cc)
                    for group in range_constexpr(WMMA_BM // 16):
                        r = (lane + fx.Int32(group * 16)) * fx.Int32(HD) + cc
                        scores[group] = dot(pair(fx.Int32(QL) + r), k, scores[group])
                        dscores[group] = dot(pair(fx.Int32(OL) + r), v, dscores[group])
                prob, ds = [], []
                for group in range_constexpr(WMMA_BM // 16):
                    for j in range_constexpr(8):
                        q_local_row = fx.Int32(16 * group + j) + half * fx.Int32(8)
                        r = stats + fx.Int64(q0) + fx.Int64(q_local_row)
                        if const_expr(wmma_tail):
                            live = r - stats < fx.Int64(seq_q)
                            r = live.select(r, stats)
                        if const_expr(BIAS):
                            bv = fx.ptr_load(
                                lds
                                + fx.Int32(BL_BASE)
                                + q_local_row * fx.Int32(BL_STRIDE)
                                + local_key,
                                fx.Float32,
                            )
                            lse_nat = fx.ptr_load(l_ptr + r, fx.Float32)
                            delta = fx.ptr_load(delta_ptr + r, fx.Float32)
                            exponent = fm_bias.mul(
                                fm_bias.sub(
                                    fm_bias.add(
                                        fm_bias.mul(
                                            fx.Float32(scores[group][j]), sm_scale
                                        ),
                                        bv,
                                    ),
                                    lse_nat,
                                ),
                                fx.Float32(_LOG2E),
                            )
                        else:
                            lse = fx.ptr_load(l_ptr + r, fx.Float32) * fx.Float32(
                                _LOG2E
                            )
                            delta = fx.ptr_load(delta_ptr + r, fx.Float32)
                            exponent = fx.Float32(scores[group][j]) * scale - lse
                        weight = fx.Float32(
                            rocdl.exp2(ir.F32Type.get(), fx.as_ir_value(exponent))
                        )
                        if const_expr(wmma_tail):
                            if const_expr(CAUSAL):
                                live = live & (r - stats >= fx.Int64(k0 + local_key))
                            weight = live.select(weight, fx.Float32(0))
                        prob.append(weight)
                        derivative = weight * (fx.Float32(dscores[group][j]) - delta)
                        if const_expr(wmma_tail):
                            derivative = live.select(derivative, fx.Float32(0))
                        ds.append(derivative)
                dk = [Vec(prior[d]) for d in range_constexpr(chunks)]
                dv = [Vec(prior[d + chunks]) for d in range_constexpr(chunks)]
                for step in range_constexpr(WMMA_BM // 4):
                    qrow = 4 * step
                    index = (qrow // 16) * 8 + qrow % 8
                    owner = (qrow // 8) % 2
                    ds_pair = Vec.from_elements(
                        [
                            (half == fx.Int32(owner)).select(
                                ds[index + j + 2 * owner],
                                peer(ds[index + j + 2 * (1 - owner)]),
                            )
                            for j in range(2)
                        ],
                        fx.Float32,
                    )
                    p_pair = Vec.from_elements(
                        [
                            (half == fx.Int32(owner)).select(
                                prob[index + j + 2 * owner],
                                peer(prob[index + j + 2 * (1 - owner)]),
                            )
                            for j in range(2)
                        ],
                        fx.Float32,
                    )
                    r = (fx.Int32(qrow) + half * fx.Int32(2)) * fx.Int32(HD)
                    diagonal = (
                        q0 + fx.Int32(qrow) < k0 + fx.Int32(BN - 1)
                        if const_expr(CAUSAL)
                        else False
                    )
                    for d in range_constexpr(chunks):
                        k_next = dk[d]
                        v_next = dv[d]
                        if diagonal:
                            # Mask products, not just weights: WMMA does
                            # not annihilate a masked NaN/Inf.
                            k_values, v_values = [], []
                            for j in range_constexpr(8):
                                col = col0 + fx.Int32(16 * d + j) + half * fx.Int32(8)
                                ki, vi = fx.Float32(dk[d][j]), fx.Float32(dv[d][j])
                                for qr in range_constexpr(qrow, qrow + 4):
                                    j0 = (qr // 16) * 8 + qr % 8
                                    here = half == fx.Int32((qr // 8) % 2)
                                    wd = here.select(ds[j0], peer(ds[j0]))
                                    wp = here.select(prob[j0], peer(prob[j0]))
                                    token = q0 + fx.Int32(qr)
                                    visible = (token >= k0 + local_key) & (
                                        token < seq_q
                                    )
                                    x = ld(fx.Int32(QL + qr * HD) + col)
                                    dx = ld(fx.Int32(OL + qr * HD) + col)
                                    ki = ki + visible.select(x * wd, fx.Float32(0))
                                    vi = vi + visible.select(dx * wp, fx.Float32(0))
                                k_values.append(ki)
                                v_values.append(vi)
                            k_next = Vec.from_elements(k_values, fx.Float32)
                            v_next = Vec.from_elements(v_values, fx.Float32)
                        else:
                            c = r + lane + col0 + fx.Int32(16 * d)
                            qv = Vec.from_elements(
                                [ld(fx.Int32(QL) + c), ld(fx.Int32(QL + HD) + c)],
                                fx.Float32,
                            )
                            ov = Vec.from_elements(
                                [ld(fx.Int32(OL) + c), ld(fx.Int32(OL + HD) + c)],
                                fx.Float32,
                            )
                            k_next = dot(qv, ds_pair, dk[d])
                            v_next = dot(ov, p_pair, dv[d])
                        dk[d] = k_next
                        dv[d] = v_next
                gpu.barrier()
                result = yield [v.ir_value() for v in dk] + [v.ir_value() for v in dv]
            dk_row = dkb + fx.Int64(k0 + local_key) * stride_dk_seq
            dv_row = dvb + fx.Int64(k0 + local_key) * stride_dv_seq
            for d in range_constexpr(chunks):
                ktile, vtile = Vec(result[d]), Vec(result[d + chunks])
                for j in range_constexpr(8):
                    col = (
                        fx.Int64(col0)
                        + fx.Int64(16 * d + j)
                        + fx.Int64(half) * fx.Int64(8)
                    )
                    if const_expr(wmma_tail):
                        if (k0 + local_key < max_seqlen_k) & (col < fx.Int64(hdim_qk)):
                            fx.ptr_store(
                                fx.Float32(ktile[j]) * sm_scale, dk_ptr + dk_row + col
                            )
                        if (k0 + local_key < max_seqlen_k) & (col < fx.Int64(hdim_vo)):
                            fx.ptr_store(fx.Float32(vtile[j]), dv_ptr + dv_row + col)
                    else:
                        fx.ptr_store(
                            fx.Float32(ktile[j]) * sm_scale, dk_ptr + dk_row + col
                        )
                        fx.ptr_store(fx.Float32(vtile[j]), dv_ptr + dv_row + col)
        else:
            f32_ty = ir.F32Type.get()
            q_p, k_p, v_p, do_p = _gptr(Q), _gptr(K), _gptr(V), _gptr(DO)
            dk_p, dv_p, l_p, delta_p = _gptr(DK), _gptr(DV), _gptr(LSE), _gptr(Delta)
            if const_expr(BIAS):
                bias_p = _gptr(Bias)
            lds = fx.SharedAllocator().allocate(SharedStorage).peek().buf.ptr

            # ---- Varlen prologue (the forward's, through the shared decoders) ----
            z_i32 = fx.Int32(gpu.block_idx.z)
            seqlen_q_i32, _, _ = fmha.decode_addressing(
                varlen_bits, 0, max_seqlen_q, seqinfo_q0, seqinfo_q1, z_i32
            )
            seqlen_k_i32, _, _ = fmha.decode_addressing(
                varlen_bits, 8, max_seqlen_k, seqinfo_k0, seqinfo_k1, z_i32
            )

            tid = fx.Int32(gpu.thread_idx.x)
            own_row, cpart = tun.owner_of(tid, TPR)

            kv_tile_idx = fx.Index(gpu.block_idx.x)
            head_k = fx.Index(gpu.block_idx.y)
            start_k_i32 = fx.Int32(kv_tile_idx) * fx.Int32(BN)
            # Under varlen the grid is sized from max_seqlen_k: whole workgroups can lie past this sequence's end.
            _alive = start_k_i32 < seqlen_k_i32
            q_last_i32 = fmha.common_utils.smax(seqlen_q_i32 - fx.Int32(1), fx.Int32(0))
            k_last_i32 = fmha.common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))

            # MQA/GQA: the KV head is shared by `group` query heads and dK/dV sum over all of them, folded into the Q-tile loop.
            group_i32 = num_head_q // num_head_k

            # Each tensor starts where its own offsets say (ragged) or at its batch stride (dense); see `fmha.tensor_origin_gated`.
            _q_origin = fmha.tensor_origin_gated(
                seqinfo_q1, mul_Q, z_i32, stride_q_batch, seqlen_q_i32
            )
            _do_origin = fmha.tensor_origin_gated(
                off_DO, mul_DO, z_i32, stride_do_batch, seqlen_q_i32
            )
            _k_origin = fmha.tensor_origin_gated(
                seqinfo_k1, mul_K, z_i32, stride_k_batch, seqlen_k_i32
            )
            _v_origin = fmha.tensor_origin_gated(
                off_V, mul_V, z_i32, stride_v_batch, seqlen_k_i32
            )
            _dk_origin = fmha.tensor_origin_gated(
                off_DK, mul_DK, z_i32, stride_dk_batch, seqlen_k_i32
            )
            _dv_origin = fmha.tensor_origin_gated(
                off_DV, mul_DV, z_i32, stride_dv_batch, seqlen_k_i32
            )
            sm_log2e = sm_scale * fx.Float32(_LOG2E)
            hdq_i32 = fx.Int32(hdim_qk)
            hdv_i32 = fx.Int32(hdim_vo)

            # Tile bases (element offsets of row 0 of this sequence at head `head_k`) of K, V, dK, dV.
            k_base = _k_origin + head_k * fx.Index(stride_k_head)
            v_base = _v_origin + head_k * fx.Index(stride_v_head)
            dk_base = _dk_origin + head_k * fx.Index(stride_dk_head)
            dv_base = _dv_origin + head_k * fx.Index(stride_dv_head)

            def lds_ld(word):
                return fx.ptr_load(lds + fx.Int32(word), fx.Float32)

            def lds_st(word, val):
                fx.ptr_store(val, lds + fx.Int32(word))

            def stage(ptr, base, rstride, row0, row_last, rows, lds_off, c, bound):
                """VRAM -> LDS: a `rows` x `CH[c]` slab (head-dim columns `chunk_col0[c] ...`), row pitch PITCH; scalar loads, consecutive threads on consecutive
                columns. A row past the sequence is the last row (clamped); a column at or past `bound` (padded head) is zero and never addressed.
                """
                width = CH[c]
                for i in range_constexpr(rows * width // T_):
                    r, cc = tun.stage_rc(tid + fx.Int32(i * T_), width)
                    row = fmha.common_utils.smin(row0 + r, row_last)
                    col = fx.Int32(chunk_col0[c]) + cc
                    if const_expr(PADDED_HEAD):
                        ok = col < bound
                        colc = ok.select(col, fx.Int32(0))
                        val = ok.select(
                            fx.ptr_load(
                                ptr
                                + fx.Int64(
                                    base + fx.Index(row) * rstride + fx.Index(colc)
                                ),
                                fx.Float32,
                            ),
                            fx.Float32(0.0),
                        )
                    else:
                        val = fx.ptr_load(
                            ptr
                            + fx.Int64(base + fx.Index(row) * rstride + fx.Index(col)),
                            fx.Float32,
                        )
                    lds_st(lds_off + r * fx.Int32(PITCH) + cc, val)

            # ---- Visited Q tiles: the whole sequence (plain), or the Q tiles the mask lets reach this KV tile (causal), times the GQA group ----
            if const_expr(CAUSAL):
                # The per-sequence bounds define key visibility as i - wl <= c <= i + wr.
                _wl, _wr = resolve_window(
                    window_left, window_right, seqlen_q_i32, seqlen_k_i32, rt_flags
                )
                _span_w = _wl + _wr + fx.Int32(1)
                # Q rows that see some key of this tile: [q_lo, q_hi) from the union of the band over the tile's live kv columns.
                _kv_end = fmha.common_utils.smin(
                    start_k_i32 + fx.Int32(BN), seqlen_k_i32
                )
                _q_lo = fmha.common_utils.smax(start_k_i32 - _wr, fx.Int32(0))
                _q_hi = fmha.common_utils.smin(_kv_end + _wl, seqlen_q_i32)
                _first_blk = _q_lo // fx.Int32(BM)
                _any_live = _alive & (_span_w > fx.Int32(0)) & (_q_hi > _q_lo)
                _n_blocks_i32 = _any_live.select(
                    (_q_hi + fx.Int32(BM - 1)) // fx.Int32(BM) - _first_blk, fx.Int32(0)
                )
                # Visiting order of the live tiles of one head: the tiles every row of which sees every key of this KV tile (full) first, then the leading
                # masked tiles, then the trailing masked tiles, each ascending. `_pre` leading masked tiles and `_nfull` full tiles, both clamped to
                # [0, n_blocks]; the order only permutes the accumulation, never which tiles are visited.
                _ff = fx.Int32(0) - (
                    (fx.Int32(0) - (_kv_end - fx.Int32(1) - _wr)) // fx.Int32(BM)
                )  # first tile with q0 >= kv_end - 1 - wr (ceil)
                _lf = (start_k_i32 - fx.Int32(BM - 1) + _wl) // fx.Int32(
                    BM
                )  # last tile with q0 <= k0 - (BM - 1) + wl (floor)
                _pre = fmha.common_utils.smin(
                    fmha.common_utils.smax(_ff - _first_blk, fx.Int32(0)), _n_blocks_i32
                )
                _hi = fmha.common_utils.smin(
                    fmha.common_utils.smax(_lf + fx.Int32(1) - _first_blk, _pre),
                    _n_blocks_i32,
                )
                _nfull = _hi - _pre
                _nfull_pre = _nfull + _pre
                _neg_nfull = fx.Int32(0) - _nfull
            else:
                _n_blocks_i32 = _alive.select(
                    (seqlen_q_i32 + fx.Int32(BM - 1)) // fx.Int32(BM), fx.Int32(0)
                )
            _nb_safe_i32 = fmha.common_utils.smax(_n_blocks_i32, fx.Int32(1))
            _total_i32 = group_i32 * _n_blocks_i32

            if const_expr(DROPOUT):
                # Plane stride from the launch maxima (the gfx950 / gfx1201 contract), never the sequence's own lengths.
                _ph_seed = fmha.philox_seed_value(philox_seed_ptr)
                _ph_off = fmha.philox_offset_base(philox_offset1, philox_offset2)
                _ph_stride = PHILOX.grid_plane(
                    _ph_off, fx.Int32(0), max_seqlen_q, max_seqlen_k
                )[1]

            # This thread's pair slots: the (q row, kv row) of each, fixed for the whole kernel.
            pair_m = []
            pair_n = []
            for i in range_constexpr(NPAIR):
                _m, _n = tun.pair_mn(tid + fx.Int32(i * T_), BN)
                pair_m.append(_m)
                pair_n.append(_n)
            pair_kv = [start_k_i32 + n for n in pair_n]  # absolute kv row of each pair
            if const_expr(BIAS):
                pair_kv_c = [fmha.common_utils.smin(kv, k_last_i32) for kv in pair_kv]
            if const_expr(DROPOUT):
                pair_slot_sel = [kv % fx.Int32(PHILOX_RN) for kv in pair_kv]

            def step(it, accs):
                _g = it // _nb_safe_i32
                _bi = it - _g * _nb_safe_i32
                if const_expr(CAUSAL):
                    _bi = (
                        _first_blk
                        + _bi
                        + (_bi < _nfull).select(
                            _pre, (_bi < _nfull_pre).select(_neg_nfull, fx.Int32(0))
                        )
                    )
                head_q_i32 = fx.Int32(head_k) * group_i32 + _g
                head_q = fx.Index(head_q_i32)
                q0 = _bi * fx.Int32(BM)  # first Q row of this tile
                q_base = _q_origin + head_q * fx.Index(stride_q_head)
                do_base = _do_origin + head_q * fx.Index(stride_do_head)
                q_rs, do_rs, k_rs, v_rs = (
                    fx.Index(stride_q_seq),
                    fx.Index(stride_do_seq),
                    fx.Index(stride_k_seq),
                    fx.Index(stride_v_seq),
                )
                ws_base = fmha.stats_ws_base(z_i32, head_q, num_head_q, max_seqlen_q)
                if const_expr(BIAS):
                    # A bias is dense: ragged graphs with a bias decline.
                    bias_base = fx.Index(z_i32) * fx.Index(
                        stride_b_batch
                    ) + head_q * fx.Index(stride_b_head)
                if const_expr(DROPOUT):
                    _ph_plane = z_i32 * fx.Int32(num_head_q) + head_q_i32
                    _ph_base = _ph_off + fx.Int64(_ph_plane) * fx.Int64(
                        max_seqlen_q
                    ) * fx.Int64(_ph_stride)

                # (1) S = Q K^T and dP = dO V^T over the head dim, slab by slab
                s = [fx.Float32(0.0) for _ in range_constexpr(NPAIR)]
                dp = [fx.Float32(0.0) for _ in range_constexpr(NPAIR)]
                for c in range_constexpr(len(CH)):
                    gpu.barrier()
                    stage(q_p, q_base, q_rs, q0, q_last_i32, BM, O_Q, c, hdq_i32)
                    stage(do_p, do_base, do_rs, q0, q_last_i32, BM, O_DO, c, hdv_i32)
                    stage(
                        k_p, k_base, k_rs, start_k_i32, k_last_i32, BN, O_K, c, hdq_i32
                    )
                    stage(
                        v_p, v_base, v_rs, start_k_i32, k_last_i32, BN, O_V, c, hdv_i32
                    )
                    gpu.barrier()
                    for i in range_constexpr(NPAIR):
                        qm = pair_m[i] * fx.Int32(PITCH)
                        kn = pair_n[i] * fx.Int32(PITCH)
                        for d in range_constexpr(CH[c]):
                            s[i] = s[i] + lds_ld(O_Q + qm + fx.Int32(d)) * lds_ld(
                                O_K + kn + fx.Int32(d)
                            )
                            dp[i] = dp[i] + lds_ld(O_DO + qm + fx.Int32(d)) * lds_ld(
                                O_V + kn + fx.Int32(d)
                            )

                # (2) P and dS to LDS
                for i in range_constexpr(NPAIR):
                    q_row = q0 + pair_m[i]
                    q_ok = q_row < seqlen_q_i32
                    q_c = fmha.common_utils.smin(q_row, q_last_i32)
                    row_off = ws_base + fx.Index(q_c)
                    if const_expr(BIAS):
                        # natural: the bias exponent scales by log2 e last
                        lse2 = fx.ptr_load(l_p + fx.Int64(row_off), fx.Float32)
                    else:
                        lse2 = fx.ptr_load(
                            l_p + fx.Int64(row_off), fx.Float32
                        ) * fx.Float32(_LOG2E)
                    delta = fx.ptr_load(delta_p + fx.Int64(row_off), fx.Float32)
                    # p = exp2(sm_scale log2e S - lse log2e), or exp2((sm_scale S + bias - lse) log2e) for a bias object; a row no key reaches carries lse = +inf, which makes p exactly 0.
                    if const_expr(BIAS):
                        b_off = (
                            bias_base
                            + fx.Index(q_c) * fx.Index(stride_b_seq_q)
                            + fx.Index(pair_kv_c[i])
                        )
                        bias_v = fx.ptr_load(bias_p + fx.Int64(b_off), fx.Float32)
                        e = fm_bias.mul(
                            fm_bias.sub(
                                fm_bias.add(fm_bias.mul(s[i], sm_scale), bias_v), lse2
                            ),
                            fx.Float32(_LOG2E),
                        )
                    else:
                        e = fm_e.sub(fm_e.mul(s[i], sm_log2e), lse2)
                    pv = fx.Float32(rocdl.exp2(f32_ty, fx.as_ir_value(e)))
                    dead = (pair_kv[i] >= seqlen_k_i32) | (q_ok == fx.Boolean(False))
                    if const_expr(CAUSAL):
                        rel = pair_kv[i] + _wl - q_row
                        dead = dead | (rel < fx.Int32(0)) | (rel >= _span_w)
                    pv = dead.select(fx.Float32(0.0), pv)
                    if const_expr(DROPOUT):
                        poff = PHILOX.grid_offset(
                            _ph_base, _ph_stride, q_row, pair_kv[i]
                        )
                        rv = PHILOX.u32(_ph_seed, poff)
                        pick = fx.Int32(rv[0])
                        for j in range_constexpr(PHILOX_RN - 1):
                            pick = (pair_slot_sel[i] == fx.Int32(j + 1)).select(
                                fx.Int32(rv[j + 1]), pick
                            )
                        keep = keep_mask([pick], idropout_p)[0]
                        # dV takes the dropped, rescaled P; dS keeps the undropped P and a dropped, rescaled dP.
                        p_drop = keep.select(pv * dropout_scale, fx.Float32(0.0))
                        dpv = keep.select(dp[i] * dropout_scale, fx.Float32(0.0))
                    else:
                        p_drop = pv
                        dpv = dp[i]
                    ds = dead.select(fx.Float32(0.0), pv * (dpv - delta))
                    slot = tun.pair_slot(pair_m[i], pair_n[i], BN)
                    lds_st(O_P + slot, p_drop)
                    lds_st(O_DS + slot, ds)

                # (3) owner accumulators += over the loop tile, slab by slab (loop-tile rows in order)
                new = list(accs)
                for c in range_constexpr(len(CH)):
                    J = tun.cols_per_thread(CH[c], TPR)
                    gpu.barrier()
                    stage(q_p, q_base, q_rs, q0, q_last_i32, BM, O_Q, c, hdq_i32)
                    stage(do_p, do_base, do_rs, q0, q_last_i32, BM, O_DO, c, hdv_i32)
                    gpu.barrier()
                    for m in range_constexpr(BM):
                        slot = fx.Int32(m * BN) + own_row
                        pvm = lds_ld(O_P + slot)
                        dsm = lds_ld(O_DS + slot)
                        for j in range_constexpr(J):
                            col = cpart + fx.Int32(j * TPR)
                            a = chunk_acc0[c] + j
                            new[a] = new[a] + pvm * lds_ld(
                                O_DO + fx.Int32(m * PITCH) + col
                            )  # dV
                            new[NACC + a] = new[NACC + a] + dsm * lds_ld(
                                O_Q + fx.Int32(m * PITCH) + col
                            )  # dK
                return [fx.as_ir_value(v) for v in new]

            accs = [fx.as_ir_value(fx.Float32(0.0)) for _ in range_constexpr(2 * NACC)]
            for it, inner in range(
                fx.Index(0), fx.Index(_total_i32), fx.Index(1), init=accs
            ):
                accs = yield step(fx.Int32(it), [fx.Float32(v) for v in inner])

            # ---- Epilogue: dV (V columns, hdim_vo) and dK (K columns, hdim_qk, times sm_scale); one predicated scalar store per element ----
            out_row = start_k_i32 + own_row
            row_live = out_row < seqlen_k_i32
            out_row_c = fmha.common_utils.smin(out_row, k_last_i32)
            for c in range_constexpr(len(CH)):
                for j in range_constexpr(tun.cols_per_thread(CH[c], TPR)):
                    a = chunk_acc0[c] + j
                    col = fx.Int32(chunk_col0[c]) + cpart + fx.Int32(j * TPR)
                    if const_expr(PADDED_HEAD):
                        dk_ok = row_live & (col < hdq_i32)
                        dv_ok = row_live & (col < hdv_i32)
                    else:
                        dk_ok = row_live
                        dv_ok = row_live
                    if dk_ok:
                        fx.ptr_store(
                            fx.Float32(accs[NACC + a]) * sm_scale,
                            dk_p
                            + fx.Int64(
                                dk_base
                                + fx.Index(out_row_c) * fx.Index(stride_dk_seq)
                                + fx.Index(col)
                            ),
                        )
                    if dv_ok:
                        fx.ptr_store(
                            fx.Float32(accs[a]),
                            dv_p
                            + fx.Int64(
                                dv_base
                                + fx.Index(out_row_c) * fx.Index(stride_dv_seq)
                                + fx.Index(col)
                            ),
                        )

    _value_attrs = {"rocdl.waves_per_eu": int(WAVES_PER_EU)} if WAVES_PER_EU else {}

    def _run(launcher, stream, num_kv_tiles, num_head_k_idx, nseq_idx):
        ctx = CompilationContext.get_current()
        flat_wg_attr = ir.StringAttr.get(f"{T_},{T_}")
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["rocdl.FLAT_WORK_GROUP_SIZE"] = flat_wg_attr
        if const_expr(SCHED_STRATEGY):
            passthrough_entries = [
                ir.ArrayAttr.get(
                    [
                        ir.StringAttr.get("amdgpu-sched-strategy"),
                        ir.StringAttr.get(SCHED_STRATEGY),
                    ]
                )
            ]
            for op in ctx.gpu_module_body.operations:
                if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                    op.attributes["passthrough"] = ir.ArrayAttr.get(passthrough_entries)
        launcher.launch(
            grid=(num_kv_tiles, num_head_k_idx, nseq_idx),
            block=(T_, 1, 1),
            stream=stream,
        )

    @flyc.jit
    def launch_fmha_bwd_dkdv_f32_gfx11(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        Bias: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        LSE: fx.Pointer,
        Delta: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        num_head_q: fx.Int32,
        num_head_k: fx.Int32,
        hdim_qk: fx.Int32,
        hdim_vo: fx.Int32,
        sm_scale: fx.Float32,
        stride_q_batch: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_seq: fx.Int64,
        stride_k_batch: fx.Int64,
        stride_k_head: fx.Int64,
        stride_k_seq: fx.Int64,
        stride_v_batch: fx.Int64,
        stride_v_head: fx.Int64,
        stride_v_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        nseq_idx = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        num_kv_tiles = (fx.Index(max_seqlen_k) + (BN - 1)) // BN
        _run(
            fmha_bwd_dkdv_f32_gfx1250_kernel(
                Q,
                K,
                V,
                Bias,
                DO,
                DK,
                DV,
                LSE,
                Delta,
                seqinfo_q0,
                seqinfo_q1,
                seqinfo_k0,
                seqinfo_k1,
                mul_Q,
                mul_K,
                off_V,
                mul_V,
                off_DO,
                mul_DO,
                off_DK,
                mul_DK,
                off_DV,
                mul_DV,
                varlen_bits,
                num_seqlens,
                max_seqlen_q,
                max_seqlen_k,
                window_left,
                window_right,
                philox_seed_ptr,
                philox_offset1,
                philox_offset2,
                idropout_p,
                dropout_scale,
                num_head_q,
                num_head_k,
                hdim_qk,
                hdim_vo,
                sm_scale,
                stride_q_batch,
                stride_q_head,
                stride_q_seq,
                stride_k_batch,
                stride_k_head,
                stride_k_seq,
                stride_v_batch,
                stride_v_head,
                stride_v_seq,
                stride_do_batch,
                stride_do_head,
                stride_do_seq,
                stride_dk_batch,
                stride_dk_head,
                stride_dk_seq,
                stride_dv_batch,
                stride_dv_head,
                stride_dv_seq,
                stride_b_batch,
                stride_b_head,
                stride_b_seq_q,
                rt_flags,
                value_attrs=_value_attrs,
            ),
            stream,
            num_kv_tiles,
            fx.Index(num_head_k),
            nseq_idx,
        )

    def _launch(*args, **kwargs):
        return flyc.compile(launch_fmha_bwd_dkdv_f32_gfx11, *args, **kwargs)

    return _launch
