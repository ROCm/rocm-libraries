# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""CDNA2/CDNA3/CDNA4 (gfx90a, gfx942, gfx950) D=512, dv_split=1 FlashAttention forward kernel.

Uses 16-row/wave 16x16x16 MFMA (v_mfma_f32_16x16x16{bf16_1k,f16}) with 2 or 4 waves
per workgroup (BLOCK_M in {32, 64}, BLOCK_N=32, HEAD_DIM=512). Each wave holds
16 query rows of Q resident in 64 VGPRs and 16x512 of O in 128 floats, while K
(32 KiB) and transposed V (32 KiB) occupy split 64 KiB LDS buffers with
global-load/MFMA overlap and 2 barriers per KV tile.

Follows the transposed formulation:
  S^T = K @ Q^T   (A=K [16k, 16d], B=Q^T [16d, 16q], D=S^T [16k, 16q])
  O^T = V^T @ P^T (A=V^T [16d, 16k], B=P^T [16k, 16q], D=O^T [16d, 16q])
so each lane owns a single query row l%16 across 4 keys 4*(l//16)+{0..3},
softmax reduces across lane^16 and lane^32 via ds_bpermute, and P sits in
O^T's B-operand layout with zero cross-lane shuffle.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl._mlir.extras import types as T
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import _blgp_attr
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value
from kernels.attention_cdna.flash_attn_utils import (
    _LOG2E,
    _load_varlen,
    _no_keys,
    _waitcnt_vm_n,
    daz_denormal_attr,
    dx10_clamp_off,
)
from kernels.common import buffer_ops
from kernels.common.kernels_common import dtype_to_elem_type

_BLOCK_M = 64
_BLOCK_N = 32
_HEAD_DIM = 512
_WARP_SIZE = 64
_ROWS_PER_WAVE = 16
_D_STEPS = _HEAD_DIM // 16  # 32
_N_HALVES = _BLOCK_N // 16  # 2
_NO_WINDOW = -(1 << 30)
# Running max floor for rows no key has reached yet: -3.4e38 * sm_scale * log2(e)
# overflows to -inf once sm_scale > 0.69, turning fma(-inf, c, +inf) into NaN;
# -1.0e30 stays finite across all practical scales (matches flash_attn_utils mod 22).
_NEG_FLOOR = -1.0e30


def _mfma_16x16x16(dtype_str, a, b, c):
    """Execute one 16x16x16 MFMA: c + a * b -> vector<4xf32>."""
    f32x4 = Vec.make_type(4, fx.Float32)
    if dtype_str == "bf16":
        a_i16 = Vec(a).bitcast(fx.Int16)
        b_i16 = Vec(b).bitcast(fx.Int16)
        return _rocdl.mfma_f32_16x16x16bf16_1k(
            f32x4,
            as_mlir_value(a_i16),
            as_mlir_value(b_i16),
            as_mlir_value(c),
            0,
            0,
            _blgp_attr(0),
        ).result
    return _rocdl.mfma_f32_16x16x16f16(
        f32x4, as_mlir_value(a), as_mlir_value(b), as_mlir_value(c), 0, 0, _blgp_attr(0)
    ).result


def _bpermute_f32(addr_bytes, val_f32):
    val_i32 = fx.Float32(val_f32).bitcast(fx.Int32)
    peer_i32 = rocdl.ds_bpermute(
        fx.Int32.ir_type, as_mlir_value(addr_bytes), as_mlir_value(val_i32)
    )
    return fx.Int32(peer_i32).bitcast(fx.Float32)


def _pack_bf16_pair_rne(lo, hi):
    """Round-to-nearest bf16 pair pack for non-negative probabilities on gfx90a/gfx942."""
    half = fx.Int32(0x8000)
    lo_i32 = fx.Float32(lo).bitcast(fx.Int32) + half
    hi_i32 = fx.Float32(hi).bitcast(fx.Int32) + half
    return fx.Int32(rocdl.perm_b32(hi_i32, lo_i32, fx.Int32(0x07060302)))


def _scalar_i32(val):
    return fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, as_mlir_value(fx.Int32(val))))


def _scalar_idx(val):
    return fx.Index(_scalar_i32(val))


def _scalar_idx64(val):
    """Scalarize a 64-bit offset as ``index`` for 64-bit buffer-pointer rebasing.

    ``buffer_ops._byte_buffer_ptr`` truncates non-``IndexType`` ``base_byte_offset``
    values (including ``i64``) to signed ``i32``, which sign-extends and faults at >= 2 GiB.
    """
    return fx.Index(
        fx.Int64(rocdl.readfirstlane(fx.Int64.ir_type, as_mlir_value(fx.Int64(val))))
    )


def build_flash_attn_d512_module(
    num_heads,
    head_dim=512,
    causal=False,
    dtype_str="bf16",
    sm_scale=None,
    waves_per_eu=1,
    num_kv_heads=None,
    block_m=64,
    block_n=32,
    kv_aligned=False,
    daz=True,
    unsafe_fp_math=True,
    fast_fp_math=True,
    extra_llvm_options=None,
    gpu_arch="gfx942",
):
    """Build a D=512, dv_split=1 CDNA FlashAttention forward launcher.

    Matches the exact ``_PARAMS["generic"]`` kernarg ABI in ``_sdpa_cdna_build.py``
    so the native C++ dispatcher marshals arguments identically without changes.
    """
    if head_dim != _HEAD_DIM:
        raise ValueError(f"flash_attn_d512 requires head_dim=512, got {head_dim}")
    if block_m not in (32, 64) or block_n != _BLOCK_N:
        raise ValueError(
            f"flash_attn_d512 requires block_m in (32, 64) and block_n=32, got ({block_m}, {block_n})"
        )
    if dtype_str not in ("bf16", "f16"):
        raise ValueError(f"flash_attn_d512 supports bf16/f16 only, got {dtype_str!r}")
    if not gpu_arch.startswith(("gfx90a", "gfx942", "gfx950")):
        raise ValueError(
            f"flash_attn_d512 supports gfx90a/gfx942/gfx950, got {gpu_arch!r}"
        )
    if num_kv_heads is None:
        num_kv_heads = num_heads
    assert (
        num_heads % num_kv_heads == 0
    ), f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"

    num_warps = block_m // _ROWS_PER_WAVE
    block_size = num_warps * _WARP_SIZE
    k_batches = _BLOCK_N // num_warps
    v_rows_per_batch = (block_size // 64) * 2
    v_batches = _BLOCK_N // v_rows_per_batch

    elem_dtype = dtype_to_elem_type(dtype_str)
    _default_sm_scale = (
        float(1.0 / host_math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
    )
    _cache_tag = (
        dtype_str,
        bool(causal),
        int(waves_per_eu),
        bool(kv_aligned),
        int(block_m),
        str(gpu_arch),
    )

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem_dtype, _BLOCK_N * _HEAD_DIM, 16]
        v: fx.Array[elem_dtype, _HEAD_DIM * _BLOCK_N, 16]

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def flash_attn_d512_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        LSE: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        SeqLenQ: fx.Tensor,
        SeqLenKv: fx.Tensor,
        BlockTable: fx.Tensor,
        varlen_flags: fx.Int32,
        sm_scale: fx.Float32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        lse_on: fx.Int32,
        diag_offset: fx.Int32,
        stride_q_b: fx.Int32,
        stride_q_h: fx.Int32,
        stride_o_b: fx.Int32,
        stride_o_n: fx.Int32,
        stride_o_h: fx.Int32,
        stride_kv_b: fx.Int32,
        stride_kv_h: fx.Int32,
        window_lo: fx.Int32,
        Bias: fx.Tensor,
        bias_stride0: fx.Int32,
        stride_bias_b: fx.Int32,
        stride_bias_h: fx.Int32,
        stride_v_n: fx.Int32,
        stride_v_b: fx.Int32,
        stride_v_h: fx.Int32,
        head_dim_qk: fx.Int32,
        WsO: fx.Tensor,
        WsLse: fx.Tensor,
        num_splits: fx.Int32,
        Sink: fx.Tensor,
        sink_stride: fx.Int32,
        sink_on: fx.Int32,
        stride_lse_b: fx.Int32,
        stride_lse_h: fx.Int32,
        stride_lse_n: fx.Int32,
        stride_bias_k: fx.Int32,
        bias_f32: fx.Int32,
        RowOffQ: fx.Tensor,
        RowOffK: fx.Tensor,
        DropoutSeed: fx.Tensor,
        DropoutOffset: fx.Tensor,
        dropout_offset2_lo: fx.Int32,
        dropout_offset2_hi: fx.Int32,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        v_group: fx.Int32,
        RowOffV: fx.Tensor,
        RowOffO: fx.Tensor,
        RowOffLse: fx.Tensor,
        mul_q: fx.Int32,
        mul_k: fx.Int32,
        mul_v: fx.Int32,
        mul_o: fx.Int32,
        mul_lse: fx.Int32,
    ):
        _ = _cache_tag
        # Unused generic ABI slots (no bias, no paged, no split_kv, no sink, no dropout).
        _ = (
            BlockTable,
            Bias,
            bias_stride0,
            stride_bias_b,
            stride_bias_h,
            head_dim_qk,
            WsO,
            WsLse,
            num_splits,
            Sink,
            sink_stride,
            sink_on,
            stride_bias_k,
            bias_f32,
            DropoutSeed,
            DropoutOffset,
            dropout_offset2_lo,
            dropout_offset2_hi,
            idropout_p,
            dropout_scale,
        )

        # ---- Thread & Wave Indexing ----
        block_id = fx.Index(gpu.block_idx.x)
        tid = fx.Index(gpu.thread_idx.x)
        wave_id = tid // fx.Index(_WARP_SIZE)
        lane = tid % fx.Index(_WARP_SIZE)
        l16 = lane % fx.Index(16)
        g = lane // fx.Index(16)

        addr_xor16 = fx.Int32((lane ^ fx.Index(16)) * fx.Index(4))
        addr_xor32 = fx.Int32((lane ^ fx.Index(32)) * fx.Index(4))

        # ---- GridX -> (batch_idx, q_tile_idx, q_head_idx) ----
        seq_len_v = fx.Index(seq_len)
        seq_len_kv_v = fx.Index(seq_len_kv)
        num_heads_q_i32 = fx.Int32(num_heads_q)
        num_heads_q_v = fx.Index(num_heads_q_i32)
        gqa_group_i32 = num_heads_q_i32 // fx.Int32(num_heads_kv)
        v_group_i32 = fx.Int32(v_group)

        block_id_i32 = _scalar_i32(block_id)
        q_head_idx = _scalar_idx(block_id_i32 % num_heads_q_i32)
        batch_q_tile_i32 = block_id_i32 // num_heads_q_i32
        num_q_tiles_i32 = (fx.Int32(seq_len) + fx.Int32(block_m - 1)) // fx.Int32(
            block_m
        )
        q_tile_idx = _scalar_idx(batch_q_tile_i32 % num_q_tiles_i32)
        batch_idx = _scalar_idx(batch_q_tile_i32 // num_q_tiles_i32)
        q_start = q_tile_idx * fx.Index(block_m)

        kv_head_idx = _scalar_idx(fx.Int32(q_head_idx) // gqa_group_i32)
        v_head_idx = _scalar_idx(fx.Int32(q_head_idx) // v_group_i32)

        # ---- Varlen / Padded / Packed Sequence Bounds ----
        varlen = _load_varlen(
            varlen_flags,
            (SeqLenQ, SeqLenKv),
            (RowOffQ, RowOffK, RowOffV, RowOffO, RowOffLse),
            (mul_q, mul_k, mul_v, mul_o, mul_lse),
            (stride_q_n, stride_kv_n),
            lse_on,
            batch_idx,
            seq_len,
            seq_len_kv,
        )
        seqlen_q_b = _scalar_idx(varlen.len_q)
        seqlen_kv_b = _scalar_idx(varlen.len_kv)
        view_q_b = _scalar_idx(varlen.view_q)
        tok_q = _scalar_idx(varlen.tok_q)
        tok_k = _scalar_idx(varlen.tok_k)
        tok_v = _scalar_idx(varlen.tok_v)
        tok_o = _scalar_idx(varlen.tok_o)
        tok_lse = _scalar_idx(varlen.tok_lse)
        diag_shift_i32 = _scalar_i32(varlen.shift)

        # ---- Buffer Descriptors (per-(batch, head) bounded, SGPR-scalarized) ----
        eb = fx.Index(2)
        hd_v = fx.Index(_HEAD_DIM)
        stride_q_n_v = fx.Index(stride_q_n)
        stride_o_n_v = fx.Index(stride_o_n)
        stride_kv_n_v = fx.Index(stride_kv_n)
        stride_v_n_v = fx.Index(stride_v_n)

        def _span_bytes(rows, stride_n):
            raw = ((rows - fx.Index(1)) * stride_n + hd_v) * eb
            return as_mlir_value(
                _scalar_i32((rows > fx.Index(0)).select(raw, fx.Index(0)))
            )

        def _base_bytes(sb, head_idx, sh, tok, mul):
            return as_mlir_value(
                _scalar_idx64(
                    (
                        batch_idx * fx.Index(sb)
                        + head_idx * fx.Index(sh)
                        + tok * fx.Index(mul)
                    )
                    * eb
                )
            )

        q_rsrc = buffer_ops.create_buffer_resource(
            Q,
            max_size=False,
            num_records_bytes=_span_bytes(seqlen_q_b, stride_q_n_v),
            base_byte_offset=_base_bytes(
                stride_q_b, q_head_idx, stride_q_h, tok_q, mul_q
            ),
        )
        o_rsrc = buffer_ops.create_buffer_resource(
            O,
            max_size=False,
            num_records_bytes=_span_bytes(view_q_b, stride_o_n_v),
            base_byte_offset=_base_bytes(
                stride_o_b, q_head_idx, stride_o_h, tok_o, mul_o
            ),
        )
        k_rsrc = buffer_ops.create_buffer_resource(
            K,
            max_size=False,
            num_records_bytes=_span_bytes(seqlen_kv_b, stride_kv_n_v),
            base_byte_offset=_base_bytes(
                stride_kv_b, kv_head_idx, stride_kv_h, tok_k, mul_k
            ),
        )
        v_rsrc = buffer_ops.create_buffer_resource(
            V,
            max_size=False,
            num_records_bytes=_span_bytes(seqlen_kv_b, stride_v_n_v),
            base_byte_offset=_base_bytes(
                stride_v_b, v_head_idx, stride_v_h, tok_v, mul_v
            ),
        )

        # LSE descriptor
        lse_stride_h_v = fx.Index(stride_lse_h)
        lse_stride_n_v = fx.Index(stride_lse_n)
        lse_per_batch_elems = (
            (num_heads_q_v - fx.Index(1)) * lse_stride_h_v
            + (seq_len_v - fx.Index(1)) * lse_stride_n_v
            + fx.Index(1)
        )
        lse_oob_off = lse_per_batch_elems
        lse_nrec_bytes = as_mlir_value(
            _scalar_i32(
                (fx.Int32(lse_on) != fx.Int32(0)).select(
                    lse_per_batch_elems * fx.Index(4), fx.Index(0)
                )
            )
        )
        lse_base_bytes = as_mlir_value(
            _scalar_idx64(
                (batch_idx * fx.Index(stride_lse_b) + tok_lse * fx.Index(mul_lse))
                * fx.Index(4)
            )
        )
        lse_rsrc = buffer_ops.create_buffer_resource(
            LSE,
            max_size=False,
            num_records_bytes=lse_nrec_bytes,
            base_byte_offset=lse_base_bytes,
        )

        # ---- Shared Memory ----
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_k = lds.k.ptr
        lds_v = lds.v.ptr

        # ---- Preload Q into 64 VGPRs (16 rows/wave x 512 cols) ----
        q_row = q_start + wave_id * fx.Index(_ROWS_PER_WAVE) + l16
        q_row_i32 = fx.Int32(q_row)
        q_col_g = g * fx.Index(4)
        q_row_off = q_row * stride_q_n_v + q_col_g

        q_packs = []
        for kd in range_constexpr(_D_STEPS):
            q_off = q_row_off + fx.Index(kd * 16)
            q_vec = buffer_ops.buffer_load(
                q_rsrc, as_mlir_value(q_off), vec_width=4, dtype=elem_dtype
            )
            q_packs.append(q_vec)

        # ---- Constants & Causal/SWA KV Loop Bounds ----
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        c_neg_inf = fx.Float32(float("-inf"))
        c_neg_floor = fx.Float32(_NEG_FLOOR)
        c_sm_scale = fx.Float32(sm_scale)
        c_sm_scale_log2e = fx.Float32(sm_scale) * fx.Float32(_LOG2E)
        c_zero_v4f32 = Vec.from_elements([c_zero_f] * 4, fx.Float32).ir_value()

        if const_expr(causal):
            delta_i32 = fx.Int32(diag_offset) + diag_shift_i32
            win_lo_i32 = fx.Int32(window_lo) + diag_shift_i32
            q_end = q_start + fx.Index(block_m)
            causal_end_raw_i32 = fx.Int32(q_end) + delta_i32
            causal_end_i32 = fx.Int32(
                (causal_end_raw_i32 > fx.Int32(0)).select(
                    causal_end_raw_i32, fx.Int32(0)
                )
            )
            causal_end = fx.Index(causal_end_i32)
            kv_upper = fx.Index(
                (causal_end < seqlen_kv_b).select(causal_end, seqlen_kv_b)
            )
            lower_raw_i32 = fx.Int32(q_start) + win_lo_i32
            lower_i32 = fx.Int32(
                (lower_raw_i32 > fx.Int32(0)).select(lower_raw_i32, fx.Int32(0))
            )
            kv_lower = (fx.Index(lower_i32) // fx.Index(_BLOCK_N)) * fx.Index(_BLOCK_N)

            live_end = fx.Index((q_end < seqlen_q_b).select(q_end, seqlen_q_b))
            v_end_raw_i32 = fx.Int32(live_end) + delta_i32
            v_end_i32 = fx.Int32(
                (v_end_raw_i32 < fx.Int32(seqlen_kv_b)).select(
                    v_end_raw_i32, fx.Int32(seqlen_kv_b)
                )
            )
            v_lo_i32 = lower_i32
            v_last_i32 = fx.Int32(
                (v_end_i32 > v_lo_i32).select(v_end_i32 - fx.Int32(1), v_lo_i32)
            )
            kv_upper = fx.Index((v_end_i32 > v_lo_i32).select(kv_upper, kv_lower))
        else:
            delta_i32 = None
            win_lo_i32 = None
            kv_lower = fx.Index(0)
            kv_upper = seqlen_kv_b
            v_lo_i32 = None
            v_last_i32 = None

        # Padded query tiles run zero KV iterations -> O = 0, LSE = -inf.
        has_q_rows = q_start < seqlen_q_b
        kv_upper = fx.Index(has_q_rows.select(kv_upper, kv_lower))

        # Disable DX10_CLAMP after prologue loads so min/max propagate NaN.
        dx10_clamp_off()

        # ---- Precomputed Coop Load/Store Coordinates ----
        # K: num_warps waves x 64 lanes; each wave loads 1 full row (64 * 8 = 512 elems) per batch.
        k_load_col = lane * fx.Index(8)
        # V: block_size threads -> d_chunk = tid % 64 (8 elems), k_pair_base = tid // 64 * 2.
        v_d_col = (tid % fx.Index(64)) * fx.Index(8)
        v_k_pair_base = (tid // fx.Index(64)) * fx.Index(2)
        vp_sel_lo = fx.Int32(0x05040100)
        vp_sel_hi = fx.Int32(0x07060302)

        def _v_row_clamp(row_idx):
            if const_expr(not causal):
                return row_idx
            r = fx.Int32(row_idx)
            r = fx.Int32((r < v_last_i32).select(r, v_last_i32))
            return fx.Index(fx.Int32((r < v_lo_i32).select(v_lo_i32, r)))

        def _load_k_global(k_tile_start):
            vecs = []
            for kb in range_constexpr(k_batches):
                k_row_in_tile = fx.Index(kb * num_warps) + wave_id
                k_gmem_off = (k_tile_start + k_row_in_tile) * stride_kv_n_v + k_load_col
                vecs.append(
                    buffer_ops.buffer_load(
                        k_rsrc,
                        as_mlir_value(k_gmem_off),
                        vec_width=8,
                        dtype=elem_dtype,
                    )
                )
            return vecs

        def _store_k_lds(k_vecs):
            for kb in range_constexpr(k_batches):
                k_row_in_tile = fx.Index(kb * num_warps) + wave_id
                k_swiz_col = k_load_col ^ (
                    (k_row_in_tile & fx.Index(0xF)) * fx.Index(8)
                )
                fx.ptr_store(
                    k_vecs[kb],
                    lds_k + fx.Int64(k_row_in_tile * fx.Index(_HEAD_DIM) + k_swiz_col),
                )

        def _load_v_global(v_tile_start):
            vecs = []
            for vb in range_constexpr(v_batches):
                k_r0 = fx.Index(vb * v_rows_per_batch) + v_k_pair_base
                k_r1 = k_r0 + fx.Index(1)
                g_r0 = _v_row_clamp(v_tile_start + k_r0)
                g_r1 = _v_row_clamp(v_tile_start + k_r1)
                vecs.append(
                    buffer_ops.buffer_load(
                        v_rsrc,
                        as_mlir_value(g_r0 * stride_v_n_v + v_d_col),
                        vec_width=8,
                        dtype=elem_dtype,
                    )
                )
                vecs.append(
                    buffer_ops.buffer_load(
                        v_rsrc,
                        as_mlir_value(g_r1 * stride_v_n_v + v_d_col),
                        vec_width=8,
                        dtype=elem_dtype,
                    )
                )
            return vecs

        def _store_v_lds(v_vecs):
            for vb in range_constexpr(v_batches):
                k_r0 = fx.Index(vb * v_rows_per_batch) + v_k_pair_base
                dw0 = Vec(v_vecs[2 * vb]).bitcast(fx.Int32)
                dw1 = Vec(v_vecs[2 * vb + 1]).bitcast(fx.Int32)
                for w in range_constexpr(4):
                    a_dw = dw0[w]
                    b_dw = dw1[w]
                    d0 = v_d_col + fx.Index(2 * w)
                    d1 = d0 + fx.Index(1)
                    lo_01 = rocdl.perm_b32(b_dw, a_dw, vp_sel_lo)
                    hi_01 = rocdl.perm_b32(b_dw, a_dw, vp_sel_hi)
                    swiz_k0 = k_r0 ^ ((d0 & fx.Index(7)) * fx.Index(4))
                    swiz_k1 = k_r0 ^ ((d1 & fx.Index(7)) * fx.Index(4))
                    fx.ptr_store(
                        Vec.from_elements([lo_01], fx.Int32).bitcast(elem_dtype),
                        lds_v + fx.Int64(d0 * fx.Index(_BLOCK_N) + swiz_k0),
                    )
                    fx.ptr_store(
                        Vec.from_elements([hi_01], fx.Int32).bitcast(elem_dtype),
                        lds_v + fx.Int64(d1 * fx.Index(_BLOCK_N) + swiz_k1),
                    )

        # ---- Prologue: Preload Tile 0 K into lds_k ----
        if kv_lower < kv_upper:
            _store_k_lds(_load_k_global(kv_lower))
            gpu.barrier()

        # ---- KV Main Loop ----
        init_args = [c_neg_inf, c_zero_f]
        for _ in range_constexpr(_D_STEPS):
            init_args.append(c_zero_v4f32)

        loop_results = init_args
        for kv_start, iter_args in range(
            kv_lower, kv_upper, fx.Index(_BLOCK_N), init=init_args
        ):
            m_running = iter_args[0]
            l_running = iter_args[1]
            o_accs = [iter_args[2 + i] for i in range_constexpr(_D_STEPS)]

            # 1. Issue V GMEM prefetch for current kv_start (overlaps with GEMM1)
            v_vecs = _load_v_global(kv_start)

            # 2. GEMM1: S^T = K @ Q^T -> 2 tiles of [16k, 16q], pipelined ds_read_b64
            s_acc_0 = c_zero_v4f32
            s_acc_1 = c_zero_v4f32
            k_row_0 = l16
            k_row_1 = fx.Index(16) + l16
            k_swiz_row_0 = (k_row_0 & fx.Index(0xF)) * fx.Index(8)
            k_swiz_row_1 = (k_row_1 & fx.Index(0xF)) * fx.Index(8)
            k_base_row_0 = k_row_0 * fx.Index(_HEAD_DIM)
            k_base_row_1 = k_row_1 * fx.Index(_HEAD_DIM)

            def _load_k_pair(kd_step):
                d_col = fx.Index(kd_step * 16) + g * fx.Index(4)
                kr0 = fx.ptr_load(
                    lds_k + fx.Int64(k_base_row_0 + (d_col ^ k_swiz_row_0)),
                    result_type=Vec.make_type(4, elem_dtype),
                )
                kr1 = fx.ptr_load(
                    lds_k + fx.Int64(k_base_row_1 + (d_col ^ k_swiz_row_1)),
                    result_type=Vec.make_type(4, elem_dtype),
                )
                return kr0, kr1

            _k_pipe_depth = 3
            k_regs = [None] * _D_STEPS
            for kd_pre in range_constexpr(_k_pipe_depth):
                k_regs[kd_pre] = _load_k_pair(kd_pre)
            for kd in range_constexpr(_D_STEPS):
                if const_expr(kd + _k_pipe_depth < _D_STEPS):
                    k_regs[kd + _k_pipe_depth] = _load_k_pair(kd + _k_pipe_depth)
                    if const_expr(gpu_arch.startswith("gfx90a")):
                        rocdl.sched_group_barrier(rocdl.mask_dsrd, 2, 1)
                kr0, kr1 = k_regs[kd]
                s_acc_0 = _mfma_16x16x16(dtype_str, kr0, q_packs[kd], s_acc_0)
                s_acc_1 = _mfma_16x16x16(dtype_str, kr1, q_packs[kd], s_acc_1)
                if const_expr(gpu_arch.startswith("gfx90a")):
                    rocdl.sched_group_barrier(rocdl.mask_mfma, 2, 1)
            # 3. Masking + Online Softmax
            s0 = [fx.Float32(Vec(s_acc_0)[r]) for r in range_constexpr(4)]
            s1 = [fx.Float32(Vec(s_acc_1)[r]) for r in range_constexpr(4)]

            kv_start_i32 = fx.Int32(kv_start)
            col_base_0 = kv_start_i32 + fx.Int32(g * fx.Index(4))
            col_base_1 = col_base_0 + fx.Int32(16)

            if const_expr(causal):
                last_key_i32 = fx.Int32(seqlen_kv_b) - fx.Int32(1)
                max_kv_col_i32 = kv_start_i32 + fx.Int32(_BLOCK_N - 1)
                q_start_raw_i32 = fx.Int32(q_start) + delta_i32
                q_start_i32 = fx.Int32(
                    (q_start_raw_i32 < last_key_i32).select(
                        q_start_raw_i32, last_key_i32
                    )
                )
                key_cap_i32 = fx.Int32(
                    (max_kv_col_i32 > last_key_i32).select(
                        last_key_i32, fx.Int32(0x7FFFFFFF)
                    )
                )
                q_limit_raw_i32 = q_row_i32 + delta_i32
                q_mask_limit_i32 = fx.Int32(
                    (q_limit_raw_i32 < key_cap_i32).select(q_limit_raw_i32, key_cap_i32)
                )
                q_window_lo_i32 = q_row_i32 + win_lo_i32
                last_row_lo_i32 = (
                    fx.Int32(q_start + fx.Index(block_m)) - fx.Int32(1) + win_lo_i32
                )
                tile_needs_mask = (max_kv_col_i32 > q_start_i32) | (
                    kv_start_i32 < last_row_lo_i32
                )
                if tile_needs_mask:
                    for r in range_constexpr(4):
                        c0 = col_base_0 + fx.Int32(r)
                        c1 = col_base_1 + fx.Int32(r)
                        out0 = (c0 > q_mask_limit_i32) | (c0 < q_window_lo_i32)
                        out1 = (c1 > q_mask_limit_i32) | (c1 < q_window_lo_i32)
                        s0[r] = out0.select(c_neg_inf, s0[r])
                        s1[r] = out1.select(c_neg_inf, s1[r])
            else:
                if const_expr(not kv_aligned):
                    seq_kv_i32 = fx.Int32(seqlen_kv_b)
                    needs_pad_mask = (
                        fx.Int32(kv_start + fx.Index(_BLOCK_N)) > seq_kv_i32
                    )
                    if needs_pad_mask:
                        for r in range_constexpr(4):
                            s0[r] = (col_base_0 + fx.Int32(r) >= seq_kv_i32).select(
                                c_neg_inf, s0[r]
                            )
                            s1[r] = (col_base_1 + fx.Int32(r) >= seq_kv_i32).select(
                                c_neg_inf, s1[r]
                            )

            # Row max reduction across the 4 quarter-waves (lane^16, lane^32)
            local_max = s0[0]
            for r in range_constexpr(3):
                local_max = fx.maxnumf(local_max, s0[r + 1])
            for r in range_constexpr(4):
                local_max = fx.maxnumf(local_max, s1[r])
            local_max = fx.maxnumf(local_max, _bpermute_f32(addr_xor16, local_max))
            row_max = fx.maxnumf(local_max, _bpermute_f32(addr_xor32, local_max))

            m_new = fx.maxnumf(m_running, row_max)
            if const_expr(causal):
                m_new = fx.maxnumf(m_new, c_neg_floor)

            corr = fx.Float32(
                rocdl.exp2(
                    fx.Float32.ir_type,
                    as_mlir_value((m_running - m_new) * c_sm_scale_log2e),
                )
            )
            with fx.arith.fastmath(fx.arith.FastMathFlags.none):
                scaled_max = fx.Float32(c_sm_scale_log2e * m_new)
                neg_scaled_max = fx.fma(
                    fx.Float32(abs(scaled_max)),
                    fx.Float32(2.0**-23),
                    c_zero_f - scaled_max,
                    fastmath=fx.arith.FastMathFlags.none,
                )

            p0 = []
            p1 = []
            local_sum = c_zero_f
            for r in range_constexpr(4):
                e0 = fx.fma(s0[r], c_sm_scale_log2e, neg_scaled_max)
                pv0 = fx.Float32(rocdl.exp2(fx.Float32.ir_type, as_mlir_value(e0)))
                pv0 = fx.minnumf(fx.maxnumf(pv0, c_zero_f), c_one_f)
                p0.append(pv0)
                local_sum = local_sum + pv0
            for r in range_constexpr(4):
                e1 = fx.fma(s1[r], c_sm_scale_log2e, neg_scaled_max)
                pv1 = fx.Float32(rocdl.exp2(fx.Float32.ir_type, as_mlir_value(e1)))
                pv1 = fx.minnumf(fx.maxnumf(pv1, c_zero_f), c_one_f)
                p1.append(pv1)
                local_sum = local_sum + pv1

            local_sum = local_sum + _bpermute_f32(addr_xor16, local_sum)
            row_sum = local_sum + _bpermute_f32(addr_xor32, local_sum)
            l_new = corr * l_running + row_sum

            # Pack P into 16-bit B-operand vectors
            if const_expr(dtype_str == "bf16"):
                p_pack_0 = (
                    Vec.from_elements(
                        [
                            _pack_bf16_pair_rne(p0[0], p0[1]),
                            _pack_bf16_pair_rne(p0[2], p0[3]),
                        ],
                        fx.Int32,
                    )
                    .bitcast(elem_dtype)
                    .ir_value()
                )
                p_pack_1 = (
                    Vec.from_elements(
                        [
                            _pack_bf16_pair_rne(p1[0], p1[1]),
                            _pack_bf16_pair_rne(p1[2], p1[3]),
                        ],
                        fx.Int32,
                    )
                    .bitcast(elem_dtype)
                    .ir_value()
                )
            else:
                p_pack_0 = Vec.from_elements(
                    [fx.Float32(v).to(elem_dtype) for v in p0], elem_dtype
                ).ir_value()
                p_pack_1 = Vec.from_elements(
                    [fx.Float32(v).to(elem_dtype) for v in p1], elem_dtype
                ).ir_value()

            corr_vec = Vec.from_elements([corr] * 4, fx.Float32)

            # 4. Wait V GMEM loads, transpose via v_perm_b32, store to lds_v, then Barrier A
            _waitcnt_vm_n(0)
            _store_v_lds(v_vecs)
            gpu.barrier()

            # 5. Issue Next-K GMEM prefetch (overlaps with GEMM2), rescale O, GEMM2 with pipelined ds_read_b64
            next_kv = kv_start + fx.Index(_BLOCK_N)
            has_next_k = next_kv < kv_upper
            next_k_vecs = _load_k_global(has_next_k.select(next_kv, seqlen_kv_b))

            for dc in range_constexpr(_D_STEPS):
                o_accs[dc] = (Vec(o_accs[dc]) * corr_vec).ir_value()

            k_base_0 = g * fx.Index(4)
            k_base_1 = fx.Index(16) + g * fx.Index(4)

            def _load_v_pair(dc_step):
                d_idx = fx.Index(dc_step * 16) + l16
                d_swiz = (d_idx & fx.Index(7)) * fx.Index(4)
                d_row_off = d_idx * fx.Index(_BLOCK_N)
                vr0 = fx.ptr_load(
                    lds_v + fx.Int64(d_row_off + (k_base_0 ^ d_swiz)),
                    result_type=Vec.make_type(4, elem_dtype),
                )
                vr1 = fx.ptr_load(
                    lds_v + fx.Int64(d_row_off + (k_base_1 ^ d_swiz)),
                    result_type=Vec.make_type(4, elem_dtype),
                )
                return vr0, vr1

            _v_pipe_depth = 3
            v_regs = [None] * _D_STEPS
            for dc_pre in range_constexpr(_v_pipe_depth):
                v_regs[dc_pre] = _load_v_pair(dc_pre)
            for dc in range_constexpr(_D_STEPS):
                if const_expr(dc + _v_pipe_depth < _D_STEPS):
                    v_regs[dc + _v_pipe_depth] = _load_v_pair(dc + _v_pipe_depth)
                    if const_expr(gpu_arch.startswith("gfx90a")):
                        rocdl.sched_group_barrier(rocdl.mask_dsrd, 2, 2)
                vr0, vr1 = v_regs[dc]
                o_accs[dc] = _mfma_16x16x16(dtype_str, vr0, p_pack_0, o_accs[dc])
                o_accs[dc] = _mfma_16x16x16(dtype_str, vr1, p_pack_1, o_accs[dc])
                if const_expr(gpu_arch.startswith("gfx90a")):
                    rocdl.sched_group_barrier(rocdl.mask_mfma, 2, 2)

            # 6. Store Next-K to lds_k + Barrier B (only if another iteration follows)
            if has_next_k:
                _waitcnt_vm_n(0)
                _store_k_lds(next_k_vecs)
                gpu.barrier()
            loop_results = yield [m_new, l_new] + o_accs

        # ---- Epilogue: Normalize & Store LSE + O ----
        m_final = loop_results[0]
        l_final = loop_results[1]
        o_finals = [loop_results[2 + dc] for dc in range_constexpr(_D_STEPS)]

        no_keys = _no_keys(l_final)
        inv_l_rcp = rocdl.rcp(fx.Float32.ir_type, as_mlir_value(l_final))
        inv_l = no_keys.select(c_zero_f, fx.Float32(inv_l_rcp))
        inv_l_vec = Vec.from_elements([inv_l] * 4, fx.Float32)

        row_live = q_row < seqlen_q_b
        row_in_view = q_row < view_q_b

        # Store LSE (natural log, softmax scale folded in; 1 writer per row: g == 0)
        lse_val = no_keys.select(
            c_neg_inf,
            fx.Float32(
                m_final * c_sm_scale
                + fx.log(l_final, fastmath=fx.arith.FastMathFlags.none)
            ),
        )
        lse_local = q_head_idx * lse_stride_h_v + q_row * lse_stride_n_v
        lse_off_view = row_in_view.select(lse_local, lse_oob_off)
        lse_is_writer = g == fx.Index(0)
        lse_live_off = (lse_is_writer & row_live).select(lse_off_view, lse_oob_off)
        lse_pad_off = (lse_is_writer & (~row_live)).select(lse_off_view, lse_oob_off)
        buffer_ops.buffer_store(
            as_mlir_value(fx.Int32(-8388608)),  # 0xFF800000 (-inf)
            lse_rsrc,
            as_mlir_value(fx.Int32(lse_pad_off)),
        )
        buffer_ops.buffer_store(
            as_mlir_value(fx.Float32(lse_val)),
            lse_rsrc,
            as_mlir_value(fx.Int32(lse_live_off)),
        )

        # Store O (32 x dwordx2 per lane)
        o_row_base = q_row * stride_o_n_v + g * fx.Index(4)
        for dc in range_constexpr(_D_STEPS):
            o_norm = Vec(o_finals[dc]) * inv_l_vec
            o_packed_i32 = o_norm.to(elem_dtype).bitcast(fx.Int32)
            w0 = row_live.select(fx.Int32(o_packed_i32[0]), fx.Int32(0))
            w1 = row_live.select(fx.Int32(o_packed_i32[1]), fx.Int32(0))
            out_vec = Vec.from_elements([w0, w1], fx.Int32).bitcast(elem_dtype)
            buffer_ops.buffer_store(
                out_vec,
                o_rsrc,
                as_mlir_value(o_row_base + fx.Index(dc * 16)),
            )

    @flyc.jit
    def launch_flash_attn_d512(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        LSE: fx.Tensor,
        SeqLenQ: fx.Tensor,
        SeqLenKv: fx.Tensor,
        BlockTable: fx.Tensor,
        varlen_flags: fx.Int32,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        sm_scale: fx.Float32,
        num_heads_q: fx.Int32,
        num_heads_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        lse_on: fx.Int32,
        diag_offset: fx.Int32,
        stride_q_b: fx.Int32,
        stride_q_h: fx.Int32,
        stride_o_b: fx.Int32,
        stride_o_n: fx.Int32,
        stride_o_h: fx.Int32,
        stride_kv_b: fx.Int32,
        stride_kv_h: fx.Int32,
        window_lo: fx.Int32,
        Bias: fx.Tensor,
        bias_stride0: fx.Int32,
        stride_bias_b: fx.Int32,
        stride_bias_h: fx.Int32,
        stride_v_n: fx.Int32,
        stride_v_b: fx.Int32,
        stride_v_h: fx.Int32,
        head_dim_qk: fx.Int32,
        WsO: fx.Tensor,
        WsLse: fx.Tensor,
        num_splits: fx.Int32,
        Sink: fx.Tensor,
        sink_stride: fx.Int32,
        sink_on: fx.Int32,
        stride_lse_b: fx.Int32,
        stride_lse_h: fx.Int32,
        stride_lse_n: fx.Int32,
        stride_bias_k: fx.Int32,
        bias_f32: fx.Int32,
        RowOffQ: fx.Tensor,
        RowOffK: fx.Tensor,
        DropoutSeed: fx.Tensor,
        DropoutOffset: fx.Tensor,
        dropout_offset2_lo: fx.Int32,
        dropout_offset2_hi: fx.Int32,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        v_group: fx.Int32,
        RowOffV: fx.Tensor,
        RowOffO: fx.Tensor,
        RowOffLse: fx.Tensor,
        mul_q: fx.Int32,
        mul_k: fx.Int32,
        mul_v: fx.Int32,
        mul_o: fx.Int32,
        mul_lse: fx.Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        bs_idx = fx.Index(batch_size)
        sl_idx = fx.Index(seq_len)
        num_q_tiles = (sl_idx + fx.Index(block_m - 1)) // fx.Index(block_m)
        grid_x = bs_idx * num_q_tiles * fx.Index(num_heads_q)

        passthrough_entries = (
            [
                ["no-nans-fp-math", "true"],
                ["unsafe-fp-math", "true"],
            ]
            if const_expr(daz)
            else None
        )
        flash_attn_d512_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            seq_len,
            seq_len_kv,
            SeqLenQ,
            SeqLenKv,
            BlockTable,
            varlen_flags,
            sm_scale,
            num_heads_q,
            num_heads_kv,
            stride_q_n,
            stride_kv_n,
            lse_on,
            diag_offset,
            stride_q_b,
            stride_q_h,
            stride_o_b,
            stride_o_n,
            stride_o_h,
            stride_kv_b,
            stride_kv_h,
            window_lo,
            Bias,
            bias_stride0,
            stride_bias_b,
            stride_bias_h,
            stride_v_n,
            stride_v_b,
            stride_v_h,
            head_dim_qk,
            WsO,
            WsLse,
            num_splits,
            Sink,
            sink_stride,
            sink_on,
            stride_lse_b,
            stride_lse_h,
            stride_lse_n,
            stride_bias_k,
            bias_f32,
            RowOffQ,
            RowOffK,
            DropoutSeed,
            DropoutOffset,
            dropout_offset2_lo,
            dropout_offset2_hi,
            idropout_p,
            dropout_scale,
            v_group,
            RowOffV,
            RowOffO,
            RowOffLse,
            mul_q,
            mul_k,
            mul_v,
            mul_o,
            mul_lse,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{block_size},{block_size}",
                "passthrough": passthrough_entries,
                "llvm.denormal_fpenv": daz_denormal_attr() if const_expr(daz) else None,
            },
        ).launch(
            grid=(grid_x, fx.Index(1), fx.Index(1)),
            block=(fx.Index(block_size), fx.Index(1), fx.Index(1)),
            stream=stream,
        )

    _llvm_opts = {
        "enable-post-misched": True,
        "lsr-drop-solution": True,
        **(extra_llvm_options or {}),
    }
    _compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
        "llvm_options": _llvm_opts,
    }

    _stride_token_q = num_heads * _HEAD_DIM
    _stride_token_kv = num_kv_heads * _HEAD_DIM

    def _launch(
        Q,
        K,
        V,
        Out,
        batch_size,
        seq_len,
        *,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        block_table=None,
        block_table_stride=0,
        seq_len_kv=None,
        lse=None,
        sm_scale=None,
        bias=None,
        bias_stride0=0,
        ws_o=None,
        ws_lse=None,
        num_splits=1,
        sink=None,
        stream=None,
    ):
        if bias is not None:
            raise ValueError("flash_attn_d512 does not support bias")
        if bias_stride0 != 0:
            raise ValueError("flash_attn_d512 does not support bias_stride0")
        if sink is not None:
            raise ValueError("flash_attn_d512 does not support sink")
        if block_table is not None:
            raise ValueError("flash_attn_d512 does not support block_table")
        if ws_o is not None or ws_lse is not None:
            raise ValueError("flash_attn_d512 does not support split-KV workspace")
        if num_splits != 1:
            raise ValueError("flash_attn_d512 does not support num_splits != 1")
        cq = cu_seqlens_q if cu_seqlens_q is not None else Out
        ck = cu_seqlens_kv if cu_seqlens_kv is not None else Out
        bt = Out
        ls = lse if lse is not None else Out
        skv = seq_len if seq_len_kv is None else seq_len_kv
        scale = _default_sm_scale if sm_scale is None else sm_scale
        with CompilationContext.compile_hints(_compile_hints):
            return launch_flash_attn_d512(
                Q,
                K,
                V,
                Out,
                ls,
                cq,
                ck,
                bt,
                block_table_stride,
                batch_size,
                seq_len,
                skv,
                scale,
                num_heads,
                num_kv_heads,
                _stride_token_q,
                _stride_token_kv,
                1 if lse is not None else 0,
                skv - seq_len,
                seq_len * _stride_token_q,
                _HEAD_DIM,
                seq_len * _stride_token_q,
                _stride_token_q,
                _HEAD_DIM,
                skv * _stride_token_kv,
                _HEAD_DIM,
                _NO_WINDOW,
                Out,
                0,
                0,
                0,
                _stride_token_kv,
                skv * _stride_token_kv,
                _HEAD_DIM,
                _HEAD_DIM,
                Out,
                Out,
                1,
                Out,
                1,
                0,
                num_heads * seq_len,
                seq_len,
                1,
                1,
                0,
                Out,
                Out,
                Out,
                Out,
                0,
                0,
                0,
                1.0,
                num_heads // num_kv_heads,
                Out,
                Out,
                Out,
                1,
                1,
                1,
                1,
                1,
                fx.Stream(stream),
            )

    def _compile(
        Q,
        K,
        V,
        Out,
        batch_size,
        seq_len,
        seq_len_kv=None,
        lse=None,
        sm_scale=None,
        stream=None,
    ):
        ls = lse if lse is not None else Out
        skv = seq_len if seq_len_kv is None else seq_len_kv
        scale = _default_sm_scale if sm_scale is None else sm_scale
        with CompilationContext.compile_hints(_compile_hints):
            return flyc.compile(
                launch_flash_attn_d512,
                Q,
                K,
                V,
                Out,
                ls,
                Out,
                Out,
                Out,
                0,
                batch_size,
                seq_len,
                skv,
                scale,
                num_heads,
                num_kv_heads,
                _stride_token_q,
                _stride_token_kv,
                1 if lse is not None else 0,
                skv - seq_len,
                seq_len * _stride_token_q,
                _HEAD_DIM,
                seq_len * _stride_token_q,
                _stride_token_q,
                _HEAD_DIM,
                skv * _stride_token_kv,
                _HEAD_DIM,
                _NO_WINDOW,
                Out,
                0,
                0,
                0,
                _stride_token_kv,
                skv * _stride_token_kv,
                _HEAD_DIM,
                _HEAD_DIM,
                Out,
                Out,
                1,
                Out,
                1,
                0,
                num_heads * seq_len,
                seq_len,
                1,
                1,
                0,
                Out,
                Out,
                Out,
                Out,
                0,
                0,
                0,
                1.0,
                num_heads // num_kv_heads,
                Out,
                Out,
                Out,
                1,
                1,
                1,
                1,
                1,
                fx.Stream(stream),
                compile_only=True,
            )

    _launch.compile = _compile
    return _launch
