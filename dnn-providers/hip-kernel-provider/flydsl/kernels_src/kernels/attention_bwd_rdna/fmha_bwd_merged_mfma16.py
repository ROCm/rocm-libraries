# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Not vendored: written for this provider from the FlyDSL SDPA backward sweep.

"""Lean 1-launch merged backward attention for MFMA16 wave64 (`gfx942`): dK/dV and dQ in ONE launch, no prep, no Delta buffer.

    grid = (n_kv + n_q, 1, 1)   n_kv = Hk * ceil(Sk / BLOCK_KV) * B
                                n_q  = Hq * ceil(Sq / BLOCK_M)  * B

Matches `fmha_bwd_merged_gfx950_kernel`'s exact kernarg ABI (`FlydslSdpaBwdMergedNative.cpp`) so existing host dispatch can serve `gfx942`.
Scope: 16-bit (`bf16`/`f16`), `plain`/`causal`, `D <= 128` (`padded=0/1`), `num_waves` in `(1, 2, 4)` (`BLOCK_KV = BLOCK_M = 16 * num_waves`).
"""
import math as host_math
from types import SimpleNamespace as _WireArgs

from kernels.attention_bwd_cdna import fmha_common_gfx1201 as fmha
from kernels.attention_bwd_rdna import flyc_polyfill as common_utils
from kernels.attention_bwd_rdna import fmha_common_gfx11 as cmn
from kernels.attention_bwd_rdna import mfma16_gfx9 as mfma16
from kernels.attention_bwd_rdna import rdna_layout_gfx11 as lay
from kernels.attention_bwd_rdna.fmha_tuning_bwd_dkdv_gfx11 import (
    LDS_PAD as DKDV_LDS_PAD,
    ROWS_PER_WAVE,
    lds_layout as dkdv_lds_layout,
)
from kernels.attention_bwd_rdna.fmha_tuning_bwd_dq_gfx11 import (
    LDS_PAD as DQ_LDS_PAD,
    bwd_dq_knobs,
)
from kernels.attention_bwd_rdna.fmha_tuning_bwd_dkdv_gfx11 import (
    bwd_dkdv_knobs,
)
from kernels.common import buffer_ops

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import scf as _scf
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import ReductionOp, T
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "fmha_bwd_merged_mfma16_kernel"
ROLE_ORDERS = ("concat", "lpt")
_NEG_INF_BITS = -8388608  # 0xFF800000

_COMPILE_HINTS = {
    "fast_fp_math": True,
    "llvm_options": {
        "amdgpu-early-inline-all": True,
        "amdgpu-function-calls": False,
        "grow-region-complexity-budget": 1,
    },
}


class _Dim3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def _pointer_load(result_type, ptr):
    return _llvm.LoadOp(result_type, ptr).result


def _pointer_store(val, ptr):
    _llvm.StoreOp(fx.as_ir_value(val), ptr)


def _cat(parts):
    if len(parts) == 1:
        return parts[0]
    elem = ir.VectorType(parts[0].type).element_type
    total = sum(ir.VectorType(p.type).shape[0] for p in parts)
    dst = Vec.filled(
        total, 0.0, fx.Float16 if elem == fx.Float16.ir_type else fx.BFloat16
    ).ir_value()
    off = 0
    for p in parts:
        n = ir.VectorType(p.type).shape[0]
        for i in range_constexpr(n):
            v = _llvm.ExtractElementOp(p, fx.as_ir_value(fx.Int32(i))).result
            dst = _llvm.InsertElementOp(
                dst, v, fx.as_ir_value(fx.Int32(off + i))
            ).result
        off += n
    return dst


def _neg_inf_to_pos_inf(v):
    """-inf -> +inf, everything else unchanged; integer compare so fast-math cannot fold it away."""
    v = fx.Float32(v)
    return (
        v.bitcast(fx.Int32)
        .__eq__(fx.Int32(_NEG_INF_BITS))
        .select(fx.Float32(float("inf")), v)
    )


def build_fmha_bwd_merged_mfma16_module_primary(
    dtype_str: str,
    tile: int,
    cls: str = "plain",
    padded: bool = False,
    num_waves: int = 2,
    block_q: int = 32,
    block_n: int = 32,
    role_order: str = "concat",
    waves_per_eu: int = 2,
    sched_strategy: str = "",
    rne: bool = True,
    arch: str = "gfx942",
    store_db: bool = True,
):
    """Build the lean 1-launch merged backward kernel for MFMA16 wave64 (`gfx942`)."""
    if arch not in ("gfx942", "gfx90a"):
        raise ValueError(f"fmha_bwd_merged_mfma16 supports gfx942/gfx90a, got {arch!r}")
    if dtype_str not in ("f16", "bf16"):
        raise ValueError(f"fmha_bwd_merged_mfma16 supports f16/bf16, got {dtype_str!r}")
    if cls not in ("plain", "causal", "bias"):
        raise ValueError(
            f"fmha_bwd_merged_mfma16 supports plain/causal/bias, got {cls!r}"
        )
    if role_order not in ROLE_ORDERS:
        raise ValueError(f"role_order {role_order!r} not in {ROLE_ORDERS}")
    if num_waves not in (1, 2, 4):
        raise ValueError(f"num_waves {num_waves} not in (1, 2, 4)")
    if tile > 128 or tile % 16 != 0:
        raise ValueError(f"tile {tile} must be a multiple of 16 <= 128")

    dk_knobs = bwd_dkdv_knobs(
        arch,
        tile=tile,
        dtype=dtype_str,
        cls=cls,
        dropout=False,
        padded=padded,
        hdim_qk=tile,
        hdim_vo=tile,
        num_waves=num_waves,
        block_q=block_q,
        waves_per_eu=waves_per_eu,
        split_head_dim=False,
        contraction_shards=1,
        transposed_source="derived",
        sched_strategy=sched_strategy or "default",
        rne=rne if dtype_str == "bf16" else False,
    )
    if not dk_knobs.legal:
        raise ValueError(f"illegal dkdv knobs: {dk_knobs.illegal_reason}")

    dq_knobs = bwd_dq_knobs(
        arch,
        dtype=dtype_str,
        tile=tile,
        cls=cls,
        dropout=False,
        padded=padded,
        hdim_qk=tile,
        hdim_vo=tile,
        num_waves=num_waves,
        block_n=block_n,
        waves_per_eu=waves_per_eu,
        contraction_shards=1,
        kt_lds_layout="scalar",
        lpt_tile_order=False,
        rne=rne if dtype_str == "bf16" else False,
        **(
            {"store_db": bool(store_db), "bias_stage": "direct"}
            if cls == "bias"
            else {}
        ),
    )
    if not dq_knobs.legal:
        raise ValueError(f"illegal dq knobs: {dq_knobs.why}")

    ABI = lay.abi_for(arch)
    assert ABI == lay.ABI_MFMA16
    WARP_SIZE = lay.warp_size(ABI)  # 64
    OPW = lay.op_width(ABI)  # 4
    ACC = lay.acc_elems(ABI)  # 4
    KLS = lay.acc_klane_step(ABI)  # 4
    WMMA = 16
    BLOCK_DMODEL = tile
    BLOCK_DMODEL_V = tile
    BLOCK_SIZE = num_waves * WARP_SIZE
    PADDED_HEAD = bool(padded)
    CAUSAL = cls == "causal"
    BIAS = cls == "bias"
    STORE_DB = BIAS and bool(store_db)
    RNE = bool(rne) and dtype_str == "bf16"
    elem_numeric_cls = fx.BFloat16 if dtype_str == "bf16" else fx.Float16
    _LOG2E = 1.4426950408889634
    VEC_WIDTH = 8
    fastmath = fmha.FastMath("noninf")
    fastmath_e = fmha.FastMath("safe")
    fastmath_e.flags = fx.arith.FastMathFlags.contract

    # ---- dK/dV geometry ----
    DK_BLOCK_M = dk_knobs.block_q
    DK_BLOCK_N = ROWS_PER_WAVE * num_waves  # 16 * num_waves
    D_STEPS = BLOCK_DMODEL // WMMA
    DV_STEPS = BLOCK_DMODEL_V // WMMA
    Q_SUBTILES = DK_BLOCK_M // WMMA
    N_ACC = D_STEPS + DV_STEPS
    LY = dkdv_lds_layout(
        DK_BLOCK_M, BLOCK_DMODEL, BLOCK_DMODEL_V, num_waves, False, "derived"
    )
    QRM_BASE, QRM_STRIDE = LY.qrm_base, LY.qrm_stride
    DORM_BASE, DORM_STRIDE = LY.dorm_base, LY.dorm_stride
    ROWQ_BYTE0 = LY.rowq_base * 2
    DK_LDS_BYTES = LY.total * 2
    _ROWQ_BATCHES = (DK_BLOCK_M + BLOCK_SIZE - 1) // BLOCK_SIZE
    QRM_TPR, QRM_RPB, QRM_BATCHES, QRM_GUARD = fmha.load_geom(
        BLOCK_DMODEL, VEC_WIDTH, BLOCK_SIZE, DK_BLOCK_M
    )
    DORM_TPR, DORM_RPB, DORM_BATCHES, DORM_GUARD = fmha.load_geom(
        BLOCK_DMODEL_V, VEC_WIDTH, BLOCK_SIZE, DK_BLOCK_M
    )

    # ---- dQ geometry ----
    DQ_BLOCK_M = dq_knobs.BLOCK_M  # 16 * num_waves
    DQ_BLOCK_N = dq_knobs.block_n
    NUM_S_ACCS = DQ_BLOCK_N // WMMA
    NUM_S_VALS = NUM_S_ACCS * ACC
    K_STEPS = BLOCK_DMODEL // WMMA
    D_CHUNKS = BLOCK_DMODEL // WMMA
    K_STRIDE = BLOCK_DMODEL + DQ_LDS_PAD
    V_STRIDE = BLOCK_DMODEL + DQ_LDS_PAD
    K_TPR_LOAD, K_ROWS_PER_BATCH, NUM_BATCHES_K, K_NEEDS_GUARD = fmha.load_geom(
        BLOCK_DMODEL, VEC_WIDTH, BLOCK_SIZE, DQ_BLOCK_N
    )
    V_TPR_LOAD, V_ROWS_PER_BATCH, NUM_BATCHES_V, V_NEEDS_GUARD = fmha.load_geom(
        BLOCK_DMODEL, VEC_WIDTH, BLOCK_SIZE, DQ_BLOCK_N
    )
    LDS_V_BASE = DQ_BLOCK_N * K_STRIDE
    DQ_LDS_BYTES = (LDS_V_BASE + DQ_BLOCK_N * V_STRIDE) * 2

    ARENA_ELEMS = max(DK_LDS_BYTES, DQ_LDS_BYTES) // 2
    assert ARENA_ELEMS * 2 <= 65536, f"LDS {ARENA_ELEMS * 2} > 65536"

    _cache_tag = (
        KERNEL_NAME,
        arch,
        dtype_str,
        tile,
        cls,
        PADDED_HEAD,
        num_waves,
        DK_BLOCK_M,
        DQ_BLOCK_N,
        role_order,
        waves_per_eu,
        sched_strategy,
        RNE,
        STORE_DB,
    )

    @fx.struct
    class Arena:
        mem: fx.Array[elem_numeric_cls, ARENA_ELEMS, 16]

    def _emit_dkdv_role(a, pid_xyz, lds_mem):
        elem_dtype = elem_numeric_cls
        elem_type = elem_numeric_cls.ir_type
        f32_ty = ir.F32Type.get()
        v4_ty = Vec.make_type(4, elem_dtype)
        vxf16_type = Vec.make_type(VEC_WIDTH, elem_dtype)
        _lds_byte_base = fx.as_ir_value(fx.ptrtoint(lds_mem))

        q_ptr = fmha.pointer_to_llvm_ptr(a.Q)
        o_ptr = fmha.pointer_to_llvm_ptr(a.O)
        do_ptr = fmha.pointer_to_llvm_ptr(a.DO)
        k_ptr = fmha.pointer_to_llvm_ptr(a.K)
        v_ptr = fmha.pointer_to_llvm_ptr(a.V)
        dk_ptr = fmha.pointer_to_llvm_ptr(a.DK)
        dv_ptr = fmha.pointer_to_llvm_ptr(a.DV)
        l_ptr = fmha.pointer_to_llvm_ptr(a.LSE)
        if const_expr(BIAS):
            bias_ptr = fmha.pointer_to_llvm_ptr(a.B)

        z_i32 = fx.Int32(pid_xyz.z)
        seqlen_q_i32, _, _ = fmha.decode_addressing(
            a.varlen_bits, 0, a.max_seqlen_q, a.seqinfo_q0, a.seqinfo_q1, z_i32
        )
        seqlen_k_i32, _, _ = fmha.decode_addressing(
            a.varlen_bits, 8, a.max_seqlen_k, a.seqinfo_k0, a.seqinfo_k1, z_i32
        )
        seqlen_q_v = fx.Index(seqlen_q_i32)
        seqlen_k_v = fx.Index(seqlen_k_i32)

        tid, wave_id, lane, lane16, klane = fmha.wave_lanes(WARP_SIZE)
        klane_is_zero = fx.Int32(klane) == fx.Int32(0)
        c_zero_v8f32 = Vec.filled(ACC, 0.0, fx.Float32)

        def _exchange(v):
            return fx.Float32(v).shuffle_xor(fx.Int32(16), fx.Int32(WARP_SIZE))

        def wmma_acc(a_op, b_op, c_v8):
            return Vec(mfma16.mfma_acc(dtype_str, a_op, b_op, c_v8))

        head_k = fx.Index(pid_xyz.x)
        kv_tile_idx = fx.Index(pid_xyz.y)
        start_k_i32 = fx.Int32(kv_tile_idx) * fx.Int32(DK_BLOCK_N)
        start_k = fx.Index(start_k_i32)
        _alive = start_k_i32 < seqlen_k_i32
        _k_start_addr = fx.Index(start_k if _alive else fx.Index(0))

        _q_last_i32 = common_utils.smax(seqlen_q_i32 - fx.Int32(1), fx.Int32(0))
        _k_last_i32 = common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))
        q_seq_last = fx.Index(_q_last_i32)
        k_seq_last = fx.Index(_k_last_i32)

        group_i32 = a.num_head_q // a.num_head_k

        q_st = (
            fx.Index(a.stride_q_batch),
            fx.Index(a.stride_q_head),
            fx.Index(a.stride_q_seq),
        )
        k_st = (
            fx.Index(a.stride_k_batch),
            fx.Index(a.stride_k_head),
            fx.Index(a.stride_k_seq),
        )
        v_st = (
            fx.Index(a.stride_v_batch),
            fx.Index(a.stride_v_head),
            fx.Index(a.stride_v_seq),
        )
        o_st = (
            fx.Index(a.stride_o_batch),
            fx.Index(a.stride_o_head),
            fx.Index(a.stride_o_seq),
        )
        do_st = (
            fx.Index(a.stride_do_batch),
            fx.Index(a.stride_do_head),
            fx.Index(a.stride_do_seq),
        )
        dk_st = (
            fx.Index(a.stride_dk_batch),
            fx.Index(a.stride_dk_head),
            fx.Index(a.stride_dk_seq),
        )
        dv_st = (
            fx.Index(a.stride_dv_batch),
            fx.Index(a.stride_dv_head),
            fx.Index(a.stride_dv_seq),
        )

        _q_origin = fmha.tensor_origin_gated(
            a.seqinfo_q1, a.mul_Q, z_i32, a.stride_q_batch, seqlen_q_i32
        )
        _o_origin = fmha.tensor_origin_gated(
            a.off_O, a.mul_O, z_i32, a.stride_o_batch, seqlen_q_i32
        )
        _do_origin = fmha.tensor_origin_gated(
            a.off_DO, a.mul_DO, z_i32, a.stride_do_batch, seqlen_q_i32
        )
        _k_origin = fmha.tensor_origin_gated(
            a.seqinfo_k1, a.mul_K, z_i32, a.stride_k_batch, seqlen_k_i32
        )
        _v_origin = fmha.tensor_origin_gated(
            a.off_V, a.mul_V, z_i32, a.stride_v_batch, seqlen_k_i32
        )
        _dk_origin = fmha.tensor_origin_gated(
            a.off_DK, a.mul_DK, z_i32, a.stride_dk_batch, seqlen_k_i32
        )
        _dv_origin = fmha.tensor_origin_gated(
            a.off_DV, a.mul_DV, z_i32, a.stride_dv_batch, seqlen_k_i32
        )
        _stats_origin = fmha.tensor_origin_gated(
            a.off_Stats, a.mul_Stats, z_i32, a.stride_stats_batch, seqlen_q_i32
        )

        sm_log2e = fastmath.mul(a.sm_scale, fx.Float32(_LOG2E))
        qk_cols = fmha.MaskedAxis(
            fx.Index(a.hdim_qk), active=PADDED_HEAD, elem_dtype=elem_dtype
        )
        vo_cols = fmha.MaskedAxis(
            fx.Index(a.hdim_vo), active=PADDED_HEAD, elem_dtype=elem_dtype
        )

        def load_global_f16xN(base_ptr, base64, off32, n=VEC_WIDTH):
            return _pointer_load(
                Vec.make_type(n, elem_dtype),
                fmha.split_ptr(base_ptr, base64, off32, elem_type),
            )

        def store_global_v8f16(base_ptr, base64, off32, val):
            _pointer_store(val, fmha.split_ptr(base_ptr, base64, off32, elem_type))

        def store_global_elem(base_ptr, base64, off32, val):
            _pointer_store(val, fmha.split_ptr(base_ptr, base64, off32, elem_type))

        def store_chunk(cols, write, write_elem, row, col, val):
            if const_expr(not PADDED_HEAD):
                write(row, col, val)
                return
            with cmn._if_then(
                _scf.IfOp(fx.as_ir_value(cols.valid(col + fx.Index(ACC - 1))))
            ):
                write(row, col, val)
            straddle = cols.valid(col) & (
                fx.Int64(col + fx.Index(ACC - 1)) >= fx.Int64(cols._bound())
            )
            with cmn._if_then(_scf.IfOp(fx.as_ir_value(straddle))):
                for j in range_constexpr(ACC):
                    with cmn._if_then(
                        _scf.IfOp(fx.as_ir_value(cols.valid(col + fx.Index(j))))
                    ):
                        write_elem(row, col + fx.Index(j), Vec(val)[j])

        def load_global_f32(base_ptr, off64):
            return _pointer_load(
                f32_ty,
                buffer_ops.get_element_ptr(base_ptr, fx.Int64(off64), elem_type=f32_ty),
            )

        group_of_wave = wave_id
        kv_row_in_tile = group_of_wave * fx.Index(ROWS_PER_WAVE) + lane16
        kv_row_abs = start_k + kv_row_in_tile
        kv_row_abs_i32 = (
            start_k_i32
            + fx.Int32(group_of_wave) * fx.Int32(ROWS_PER_WAVE)
            + fx.Int32(lane16)
        )

        _addr_kw_k = dict(
            seqlen_k=seqlen_k_v, seq_last=k_seq_last, hoist=False, clamp=True
        )
        kv_rows = fmha.MaskedAxis(seqlen_k_v)
        k_ap = fmha.Aperture(qk_cols, rows=kv_rows)
        v_ap = fmha.Aperture(vo_cols, rows=kv_rows)
        q_ap = fmha.Aperture(qk_cols, vec_width=VEC_WIDTH)
        do_ap = fmha.Aperture(vo_cols, vec_width=VEC_WIDTH)
        _kv_in, _kv_safe = k_ap.rows.gate(kv_row_abs, kv_row_in_tile)

        if const_expr(BIAS):
            _bias_col = fx.Index(
                (kv_row_abs_i32 < seqlen_k_i32).select(kv_row_abs_i32, _k_last_i32)
            )
            _bias_pitch = fx.Index(a.stride_b_seq_q)

            def load_bias(base64, q_row_i32, q_ok):
                _qc = fx.Index(q_ok.select(q_row_i32, _q_last_i32))
                return _pointer_load(
                    elem_type,
                    fmha.split_ptr(
                        bias_ptr, base64, _qc * _bias_pitch + _bias_col, elem_type
                    ),
                )

        def _read_pack(ap, fetch, k_origin):
            c0 = lay.op_origin(k_origin, klane, ABI)
            return _cat(cmn.read_operand_parts(ap, fetch, _kv_safe, c0, _kv_in, ABI))

        k_tbase, k_toff, _ = fmha.make_addr_pair(k_st, head_k, _k_origin, **_addr_kw_k)
        v_tbase, v_toff, _ = fmha.make_addr_pair(v_st, head_k, _v_origin, **_addr_kw_k)
        k_tile_base = k_tbase(_k_start_addr)
        v_tile_base = v_tbase(_k_start_addr)

        def fetch_k(row, col, n=VEC_WIDTH):
            return load_global_f16xN(k_ptr, k_tile_base, k_toff(row, col), n)

        def fetch_v(row, col, n=VEC_WIDTH):
            return load_global_f16xN(v_ptr, v_tile_base, v_toff(row, col), n)

        k_packs = [
            _read_pack(k_ap, fetch_k, fx.Index(ks * WMMA))
            for ks in range_constexpr(D_STEPS)
        ]
        v_packs = [
            _read_pack(v_ap, fetch_v, fx.Index(ks * WMMA))
            for ks in range_constexpr(DV_STEPS)
        ]

        q_row_in_batch = tid // QRM_TPR
        q_col_base = (tid % QRM_TPR) * VEC_WIDTH
        do_row_in_batch = tid // DORM_TPR
        do_col_base = (tid % DORM_TPR) * VEC_WIDTH

        def _stage(ap, fetch, row, col, rm_base, rm_stride):
            vec = ap.read_vec(fetch, row, col)
            fmha.lds_store_vx(lds_mem, vec, rm_base + row * rm_stride + col, VEC_WIDTH)

        def _lds_vec(idx, n):
            return _cat(
                [
                    fx.ptr_load(
                        lds_mem + fx.Int32(idx + fx.Index(4 * i)), result_type=v4_ty
                    )
                    for i in range_constexpr(n // 4)
                ]
            )

        def _tr_operand(rm_base, rm_stride, d_col, q0):
            offs = lay.lds_transposed_operand(rm_base, rm_stride, d_col, q0, klane, ABI)
            return Vec.from_elements(
                [fx.ptr_load(lds_mem + fx.Int32(o)) for o in offs], elem_dtype
            )

        def _pack(vals):
            if const_expr(dtype_str == "bf16"):
                return _cat(
                    [
                        Vec(_part)
                        for _part in cmn.bf16_pack_parts(vals, elem_dtype, RNE, ABI)
                    ]
                )
            return Vec.from_elements(
                [fx.Float32(v).to(elem_dtype) for v in vals], elem_dtype
            )

        if const_expr(CAUSAL):
            _wl, _wr = fmha.resolve_window(
                a.window_left, a.window_right, seqlen_q_i32, seqlen_k_i32, a.varlen_bits
            )
            _wl = common_utils.smin(
                common_utils.smax(fx.Int32(_wl), fx.Int32(0) - seqlen_k_i32),
                seqlen_q_i32,
            )
            _wr = common_utils.smin(
                common_utils.smax(fx.Int32(_wr), fx.Int32(0) - seqlen_q_i32),
                seqlen_k_i32,
            )
            _span_w = _wl + _wr + fx.Int32(1)
            _kv_end = common_utils.smin(
                start_k_i32 + fx.Int32(DK_BLOCK_N), seqlen_k_i32
            )
            _q_lo = common_utils.smax(start_k_i32 - _wr, fx.Int32(0))
            _q_hi = common_utils.smin(_kv_end + _wl, seqlen_q_i32)
            _first_blk = _q_lo // fx.Int32(DK_BLOCK_M)
            _any_live = _alive & (_span_w > fx.Int32(0)) & (_q_hi > _q_lo)
            _n_blocks_i32 = _any_live.select(
                (_q_hi + fx.Int32(DK_BLOCK_M - 1)) // fx.Int32(DK_BLOCK_M) - _first_blk,
                fx.Int32(0),
            )
            _kv_wl = kv_row_abs_i32 + _wl
        else:
            _n_blocks_i32 = (
                (seqlen_q_i32 + fx.Int32(DK_BLOCK_M - 1)) // fx.Int32(DK_BLOCK_M)
                if _alive
                else fx.Int32(0)
            )
        _nb_safe_i32 = common_utils.smax(_n_blocks_i32, fx.Int32(1))
        _total_i32 = group_i32 * _n_blocks_i32

        init_accs = [fx.as_ir_value(c_zero_v8f32) for _ in range_constexpr(N_ACC)]
        loop_results = init_accs

        # Cooperative Delta parameters: 16 threads per row
        _DELTA_GRP = 16
        _DELTA_ROWS_PER_PASS = BLOCK_SIZE // _DELTA_GRP
        _DELTA_PASSES = (DK_BLOCK_M + _DELTA_ROWS_PER_PASS - 1) // _DELTA_ROWS_PER_PASS
        _d_row_in_pass = fx.Int32(tid) // fx.Int32(_DELTA_GRP)
        _d_sub = fx.Int32(tid) % fx.Int32(_DELTA_GRP)

        for _it, _iter_args in range(
            fx.Index(0), fx.Index(_total_i32), 1, init=init_accs
        ):
            accs = [_iter_args[i] for i in range_constexpr(N_ACC)]
            _it_i32 = fx.Int32(_it)
            _g_i32 = _it_i32 // _nb_safe_i32
            _bi_i32 = _it_i32 % _nb_safe_i32
            if const_expr(CAUSAL):
                _bi_i32 = _first_blk + _bi_i32
            head_q = head_k * fx.Index(group_i32) + fx.Index(_g_i32)

            _q_row_start_i32 = _bi_i32 * fx.Int32(DK_BLOCK_M)
            _q_row_start = fx.Index(_q_row_start_i32)
            _addr_kw_q = dict(
                seqlen_k=seqlen_q_v, seq_last=q_seq_last, hoist=False, clamp=True
            )
            q_tbase, q_toff, _ = fmha.make_addr_pair(
                q_st, head_q, _q_origin, **_addr_kw_q
            )
            o_tbase, o_toff, _ = fmha.make_addr_pair(
                o_st, head_q, _o_origin, **_addr_kw_q
            )
            do_tbase, do_toff, _ = fmha.make_addr_pair(
                do_st, head_q, _do_origin, **_addr_kw_q
            )
            if const_expr(BIAS):
                _bias_base = fx.Index(z_i32) * fx.Index(
                    a.stride_b_batch
                ) + head_q * fx.Index(a.stride_b_head)
            q_base = q_tbase(_q_row_start)
            o_base = o_tbase(_q_row_start)
            do_base = do_tbase(_q_row_start)

            def _fetch_q(row, col, n=VEC_WIDTH):
                _r = fx.Index(
                    ((_q_row_start_i32 + fx.Int32(row)) < seqlen_q_i32).select(
                        fx.Int32(row), fx.Int32(0)
                    )
                )
                _vec = load_global_f16xN(q_ptr, q_base, q_toff(_r, col), n)
                return (
                    _vec
                    if (_q_row_start_i32 + fx.Int32(row)) < seqlen_q_i32
                    else Vec.filled(n, 0.0, elem_dtype).ir_value()
                )

            def _fetch_do(row, col, n=VEC_WIDTH):
                _r = fx.Index(
                    ((_q_row_start_i32 + fx.Int32(row)) < seqlen_q_i32).select(
                        fx.Int32(row), fx.Int32(0)
                    )
                )
                _vec = load_global_f16xN(do_ptr, do_base, do_toff(_r, col), n)
                return (
                    _vec
                    if (_q_row_start_i32 + fx.Int32(row)) < seqlen_q_i32
                    else Vec.filled(n, 0.0, elem_dtype).ir_value()
                )

            for _b in range_constexpr(QRM_BATCHES):
                _qrow = q_row_in_batch + fx.Index(_b * QRM_RPB)
                if const_expr(QRM_GUARD):
                    if _qrow < fx.Index(DK_BLOCK_M):
                        _stage(q_ap, _fetch_q, _qrow, q_col_base, QRM_BASE, QRM_STRIDE)
                else:
                    _stage(q_ap, _fetch_q, _qrow, q_col_base, QRM_BASE, QRM_STRIDE)

            for _b in range_constexpr(DORM_BATCHES):
                _dorow = do_row_in_batch + fx.Index(_b * DORM_RPB)
                if const_expr(DORM_GUARD):
                    if _dorow < fx.Index(DK_BLOCK_M):
                        _stage(
                            do_ap,
                            _fetch_do,
                            _dorow,
                            do_col_base,
                            DORM_BASE,
                            DORM_STRIDE,
                        )
                else:
                    _stage(
                        do_ap, _fetch_do, _dorow, do_col_base, DORM_BASE, DORM_STRIDE
                    )

            # Stage LSE' = (-inf -> +inf)(LSE) * log2e into ROWQ_BYTE0[0:DK_BLOCK_M]
            _lse_base = _stats_origin + head_q * fx.Index(a.stride_stats_head)
            for _rb in range_constexpr(_ROWQ_BATCHES):
                _r = fx.Int32(tid) + fx.Int32(_rb * BLOCK_SIZE)
                if _r < fx.Int32(DK_BLOCK_M):
                    _rr = _q_row_start_i32 + _r
                    _ok = _rr < seqlen_q_i32
                    _rc = _ok.select(_rr, fx.Int32(0))
                    _lse_raw = _neg_inf_to_pos_inf(
                        load_global_f32(
                            l_ptr,
                            _lse_base + fx.Index(_rc) * fx.Index(a.stride_stats_token),
                        )
                    )
                    if const_expr(BIAS):
                        _lse_val = _ok.select(
                            _lse_raw,
                            fx.Float32(float("inf")),
                        )
                    else:
                        _lse_val = _ok.select(
                            fastmath.mul(_lse_raw, fx.Float32(_LOG2E)),
                            fx.Float32(float("inf")),
                        )
                    fmha.lds_f32_store(_lds_byte_base, ROWQ_BYTE0, _r, _lse_val)

            gpu.barrier()

            # Compute Delta = rowsum(dO * O) cooperatively from DORM_BASE (LDS, zero-padded) and O (global)
            for _dp in range_constexpr(_DELTA_PASSES):
                _dr = _d_row_in_pass + fx.Int32(_dp * _DELTA_ROWS_PER_PASS)
                if _dr < fx.Int32(DK_BLOCK_M):
                    _drr = _q_row_start_i32 + _dr
                    _dok = _drr < seqlen_q_i32
                    _dacc = fx.Float32(0.0)
                    if _dok:
                        _o_r = fx.Index(_dr)
                        for _dc in range_constexpr(0, BLOCK_DMODEL_V, _DELTA_GRP * 4):
                            _c = _dc + _d_sub * fx.Int32(4)
                            if _c < fx.Int32(a.hdim_vo):
                                _dv4 = Vec(
                                    fx.ptr_load(
                                        lds_mem
                                        + fx.Int32(
                                            fx.Index(DORM_BASE)
                                            + _o_r * fx.Index(DORM_STRIDE)
                                            + fx.Index(_c)
                                        ),
                                        result_type=v4_ty,
                                    ),
                                    (4,),
                                    elem_dtype,
                                ).to(fx.Float32)
                                if const_expr(PADDED_HEAD):
                                    for _j in range_constexpr(4):
                                        _cj = _c + fx.Int32(_j)
                                        if _cj < fx.Int32(a.hdim_vo):
                                            _ov = elem_dtype(
                                                _pointer_load(
                                                    elem_type,
                                                    fmha.split_ptr(
                                                        o_ptr,
                                                        o_base,
                                                        o_toff(_o_r, fx.Index(_cj)),
                                                        elem_type,
                                                    ),
                                                )
                                            ).to(fx.Float32)
                                            _dacc = _dacc + _ov * _dv4[_j]
                                else:
                                    _ov4 = Vec(
                                        load_global_f16xN(
                                            o_ptr, o_base, o_toff(_o_r, fx.Index(_c)), 4
                                        ),
                                        (4,),
                                        elem_dtype,
                                    ).to(fx.Float32)
                                    _dacc = _dacc + (_ov4 * _dv4).reduce(
                                        ReductionOp.ADD
                                    )
                    _dacc = _dacc + gpu.shuffle_xor(
                        _dacc, fx.Int32(8), fx.Int32(WARP_SIZE)
                    )
                    _dacc = _dacc + gpu.shuffle_xor(
                        _dacc, fx.Int32(4), fx.Int32(WARP_SIZE)
                    )
                    _dacc = _dacc + gpu.shuffle_xor(
                        _dacc, fx.Int32(2), fx.Int32(WARP_SIZE)
                    )
                    _dacc = _dacc + gpu.shuffle_xor(
                        _dacc, fx.Int32(1), fx.Int32(WARP_SIZE)
                    )
                    if _d_sub == fx.Int32(0):
                        fmha.lds_f32_store(
                            _lds_byte_base,
                            ROWQ_BYTE0,
                            _dr + fx.Int32(DK_BLOCK_M),
                            _dacc,
                        )

            gpu.barrier()

            for qsub in range_constexpr(Q_SUBTILES):
                _qs = qsub * WMMA
                s_acc = fx.as_ir_value(c_zero_v8f32)
                for ks in range_constexpr(D_STEPS):
                    _qa = _lds_vec(
                        lay.lds_rowmajor_operand(
                            QRM_BASE,
                            QRM_STRIDE,
                            fx.Index(_qs) + lane16,
                            fx.Index(ks * WMMA),
                            klane,
                            ABI,
                        ),
                        OPW,
                    )
                    s_acc = wmma_acc(_qa, k_packs[ks], s_acc)
                _s_vals = [fx.Float32(Vec(s_acc)[_si]) for _si in range_constexpr(ACC)]

                dp_acc = fx.as_ir_value(c_zero_v8f32)
                for ks in range_constexpr(DV_STEPS):
                    _da = _lds_vec(
                        lay.lds_rowmajor_operand(
                            DORM_BASE,
                            DORM_STRIDE,
                            fx.Index(_qs) + lane16,
                            fx.Index(ks * WMMA),
                            klane,
                            ABI,
                        ),
                        OPW,
                    )
                    dp_acc = wmma_acc(_da, v_packs[ks], dp_acc)
                _dp_vals = [
                    fx.Float32(Vec(dp_acc)[_si]) for _si in range_constexpr(ACC)
                ]

                _kv_dead = kv_row_abs_i32 >= seqlen_k_i32
                if const_expr(BIAS):
                    _bias_raw = [
                        load_bias(
                            _bias_base,
                            _q_row_start_i32
                            + fx.Int32(_qs)
                            + fx.Int32(lay.acc_row(_si, klane, ABI)),
                            (
                                _q_row_start_i32
                                + fx.Int32(_qs)
                                + fx.Int32(lay.acc_row(_si, klane, ABI))
                            )
                            < seqlen_q_i32,
                        )
                        for _si in range_constexpr(ACC)
                    ]
                    _bias_nat = [
                        fx.Float32(elem_dtype(_b).to(fx.Float32)) for _b in _bias_raw
                    ]
                _p_vals = []
                _ds_vals = []
                for _si in range_constexpr(ACC):
                    _lrow = fx.Int32(_qs) + fx.Int32(lay.acc_row(_si, klane, ABI))
                    _q_row_i32 = _q_row_start_i32 + _lrow
                    _q_ok = _q_row_i32 < seqlen_q_i32
                    _lse2 = fx.Float32(
                        fmha.lds_f32_load(_lds_byte_base, ROWQ_BYTE0, _lrow)
                    )
                    _di = fx.Float32(
                        fmha.lds_f32_load(
                            _lds_byte_base, ROWQ_BYTE0, _lrow + fx.Int32(DK_BLOCK_M)
                        )
                    )
                    if const_expr(BIAS):
                        _e = fastmath_e.mul(
                            fastmath_e.sub(
                                fastmath_e.add(
                                    fastmath_e.mul(
                                        fx.Float32(_s_vals[_si]), a.sm_scale
                                    ),
                                    _bias_nat[_si],
                                ),
                                _lse2,
                            ),
                            fx.Float32(_LOG2E),
                        )
                    else:
                        _e = fastmath.sub(
                            fastmath.mul(fx.Float32(_s_vals[_si]), sm_log2e), _lse2
                        )
                    _p = fx.Float32(rocdl.exp2(f32_ty, fx.as_ir_value(_e)))
                    _dead = _kv_dead | (_q_ok == fx.Boolean(False))
                    if const_expr(CAUSAL):
                        _rel = _kv_wl - _q_row_i32
                        _dead = _dead | (_rel < fx.Int32(0)) | (_rel >= _span_w)
                    _p = _dead.select(fx.Float32(0.0), _p)
                    _p_vals.append(_p)
                    _ds = fastmath.mul(_p, fastmath.sub(fx.Float32(_dp_vals[_si]), _di))
                    if const_expr(CAUSAL):
                        _ds = _dead.select(fx.Float32(0.0), _ds)
                    _ds_vals.append(_ds)

                _q0 = fx.Index(_qs)
                _p_pack = _pack(
                    lay.acc_to_operand(_p_vals, _exchange, klane_is_zero, ABI)
                )
                _ds_pack = _pack(
                    lay.acc_to_operand(_ds_vals, _exchange, klane_is_zero, ABI)
                )
                for dc in range_constexpr(DV_STEPS):
                    _a = _tr_operand(
                        DORM_BASE, DORM_STRIDE, fx.Index(dc * WMMA) + lane16, _q0
                    )
                    accs[D_STEPS + dc] = wmma_acc(_a, _p_pack, accs[D_STEPS + dc])
                for dc in range_constexpr(D_STEPS):
                    _a = _tr_operand(
                        QRM_BASE, QRM_STRIDE, fx.Index(dc * WMMA) + lane16, _q0
                    )
                    accs[dc] = wmma_acc(_a, _ds_pack, accs[dc])

            gpu.barrier()
            loop_results = yield accs

        if const_expr(N_ACC == 1):
            loop_results = [loop_results]

        _row_live = kv_row_abs_i32 < seqlen_k_i32
        dk_tbase, dk_toff, _ = fmha.make_addr_pair(
            dk_st, head_k, _dk_origin, **_addr_kw_k
        )
        dv_tbase, dv_toff, _ = fmha.make_addr_pair(
            dv_st, head_k, _dv_origin, **_addr_kw_k
        )
        dk_base = dk_tbase(_k_start_addr)
        dv_base = dv_tbase(_k_start_addr)

        def write_dk(row, col, val):
            store_global_v8f16(dk_ptr, dk_base, dk_toff(row, col), val)

        def write_dv(row, col, val):
            store_global_v8f16(dv_ptr, dv_base, dv_toff(row, col), val)

        def write_dk_elem(row, col, val):
            store_global_elem(dk_ptr, dk_base, dk_toff(row, col), val)

        def write_dv_elem(row, col, val):
            store_global_elem(dv_ptr, dv_base, dv_toff(row, col), val)

        if _row_live:
            for dc in range_constexpr(D_STEPS):
                _rows = lay.acc_to_rows8(
                    [
                        fx.Float32(Vec(loop_results[dc])[_i])
                        for _i in range_constexpr(ACC)
                    ],
                    _exchange,
                    klane_is_zero,
                    ABI,
                )
                _t = Vec.from_elements(
                    [
                        fx.Float32(fastmath.mul(v, a.sm_scale)).to(elem_dtype)
                        for v in _rows
                    ],
                    elem_dtype,
                ).ir_value()
                store_chunk(
                    qk_cols,
                    write_dk,
                    write_dk_elem,
                    kv_row_in_tile,
                    fx.Index(dc * WMMA) + lay.rows8_origin(klane, ABI),
                    _t,
                )
            for dc in range_constexpr(DV_STEPS):
                _rows = lay.acc_to_rows8(
                    [
                        fx.Float32(Vec(loop_results[D_STEPS + dc])[_i])
                        for _i in range_constexpr(ACC)
                    ],
                    _exchange,
                    klane_is_zero,
                    ABI,
                )
                _t = Vec.from_elements(
                    [fx.Float32(v).to(elem_dtype) for v in _rows], elem_dtype
                ).ir_value()
                store_chunk(
                    vo_cols,
                    write_dv,
                    write_dv_elem,
                    kv_row_in_tile,
                    fx.Index(dc * WMMA) + lay.rows8_origin(klane, ABI),
                    _t,
                )

    _emit_dkdv_role = ASTRewriter.transform(_emit_dkdv_role)

    def _emit_dq_role(a, pid_xyz, lds_mem):
        elem_dtype = elem_numeric_cls
        elem_type = elem_numeric_cls.ir_type
        vx_type = Vec.make_type(VEC_WIDTH, elem_dtype)
        v4_type = Vec.make_type(4, elem_dtype)
        f32_ty = ir.F32Type.get()

        q_ptr = fmha.pointer_to_llvm_ptr(a.Q)
        k_ptr = fmha.pointer_to_llvm_ptr(a.K)
        v_ptr = fmha.pointer_to_llvm_ptr(a.V)
        o_ptr = fmha.pointer_to_llvm_ptr(a.O)
        do_ptr = fmha.pointer_to_llvm_ptr(a.DO)
        dq_ptr = fmha.pointer_to_llvm_ptr(a.DQ)
        l_ptr = fmha.pointer_to_llvm_ptr(a.LSE)
        if const_expr(BIAS):
            b_ptr = fmha.pointer_to_llvm_ptr(a.B)
        if const_expr(STORE_DB):
            db_ptr = fmha.pointer_to_llvm_ptr(a.DB)

        def wmma_acc(a_op, b_op, c8):
            return mfma16.mfma_acc(dtype_str, a_op, b_op, c8)

        def exchange(v):
            return fx.Float32(v).shuffle_xor(fx.Int32(16), fx.Int32(WARP_SIZE))

        z_i32 = fx.Int32(pid_xyz.z)
        seqlen_q_i32, _, _ = fmha.decode_addressing(
            a.varlen_bits, 0, a.max_seqlen_q, a.seqinfo_q0, a.seqinfo_q1, z_i32
        )
        seqlen_k_i32, _, _ = fmha.decode_addressing(
            a.varlen_bits, 8, a.max_seqlen_k, a.seqinfo_k0, a.seqinfo_k1, z_i32
        )
        seqlen_k_v = fx.Index(seqlen_k_i32)

        tid, wave_id, lane, lane16, klane = fmha.wave_lanes(WARP_SIZE)
        klane_is_zero = klane == fx.Index(0)

        wave_q_offset = wave_id * WMMA
        head_q = fx.Index(pid_xyz.x)
        q_tile_idx = fx.Index(pid_xyz.y)
        start_q = q_tile_idx * DQ_BLOCK_M
        _alive = fx.Int32(start_q) < seqlen_q_i32
        _q_start_addr = fx.Index(start_q if _alive else fx.Index(0))
        head_k = head_q // (fx.Index(a.num_head_q) // fx.Index(a.num_head_k))

        load_row_in_batch = tid // K_TPR_LOAD
        load_col_base = (tid % K_TPR_LOAD) * VEC_WIDTH
        v_row_in_batch = tid // V_TPR_LOAD
        v_col_base = (tid % V_TPR_LOAD) * VEC_WIDTH

        _slast_i32 = common_utils.smax(seqlen_k_i32 - fx.Int32(1), fx.Int32(0))
        seq_last = fx.Index(_slast_i32)

        q_st = (
            fx.Index(a.stride_q_batch),
            fx.Index(a.stride_q_head),
            fx.Index(a.stride_q_seq),
        )
        k_st = (
            fx.Index(a.stride_k_batch),
            fx.Index(a.stride_k_head),
            fx.Index(a.stride_k_seq),
        )
        v_st = (
            fx.Index(a.stride_v_batch),
            fx.Index(a.stride_v_head),
            fx.Index(a.stride_v_seq),
        )
        o_st = (
            fx.Index(a.stride_o_batch),
            fx.Index(a.stride_o_head),
            fx.Index(a.stride_o_seq),
        )
        do_st = (
            fx.Index(a.stride_do_batch),
            fx.Index(a.stride_do_head),
            fx.Index(a.stride_do_seq),
        )
        dq_st = (
            fx.Index(a.stride_dq_batch),
            fx.Index(a.stride_dq_head),
            fx.Index(a.stride_dq_seq),
        )
        sm_log2e = fastmath.mul(a.sm_scale, fx.Float32(_LOG2E))

        _q_origin = fmha.tensor_origin_gated(
            a.seqinfo_q1, a.mul_Q, z_i32, a.stride_q_batch, seqlen_q_i32
        )
        _o_origin = fmha.tensor_origin_gated(
            a.off_O, a.mul_O, z_i32, a.stride_o_batch, seqlen_q_i32
        )
        _do_origin = fmha.tensor_origin_gated(
            a.off_DO, a.mul_DO, z_i32, a.stride_do_batch, seqlen_q_i32
        )
        _k_origin = fmha.tensor_origin_gated(
            a.seqinfo_k1, a.mul_K, z_i32, a.stride_k_batch, seqlen_k_i32
        )
        _v_origin = fmha.tensor_origin_gated(
            a.off_V, a.mul_V, z_i32, a.stride_v_batch, seqlen_k_i32
        )
        _dq_origin = fmha.tensor_origin_gated(
            a.off_DQ, a.mul_DQ, z_i32, a.stride_dq_batch, seqlen_q_i32
        )
        _stats_origin = fmha.tensor_origin_gated(
            a.off_Stats, a.mul_Stats, z_i32, a.stride_stats_batch, seqlen_q_i32
        )

        _addr_kw = dict(seqlen_k=seqlen_k_v, seq_last=seq_last, hoist=False, clamp=True)
        dq_tbase, dq_toff, _ = fmha.make_addr_pair(
            dq_st, head_q, _dq_origin, **_addr_kw
        )
        q_tbase, q_toff, _ = fmha.make_addr_pair(q_st, head_q, _q_origin, **_addr_kw)
        o_tbase, o_toff, _ = fmha.make_addr_pair(o_st, head_q, _o_origin, **_addr_kw)
        do_tbase, do_toff, _ = fmha.make_addr_pair(
            do_st, head_q, _do_origin, **_addr_kw
        )
        k_tbase, k_toff, k_addr = fmha.make_addr_pair(
            k_st, head_k, _k_origin, **_addr_kw
        )
        v_tbase, v_toff, v_addr = fmha.make_addr_pair(
            v_st, head_k, _v_origin, **_addr_kw
        )
        if const_expr(BIAS):
            b_st = (
                fx.Index(a.stride_b_batch),
                fx.Index(a.stride_b_head),
                fx.Index(a.stride_b_seq_q),
            )
            b_tbase, b_toff, _ = fmha.make_addr_pair(
                b_st, head_q, fx.Index(z_i32) * b_st[0], **_addr_kw
            )
            b_tile_base = b_tbase(_q_start_addr)
        if const_expr(STORE_DB):
            db_st = (
                fx.Index(a.stride_db_batch),
                fx.Index(a.stride_db_head),
                fx.Index(a.stride_db_seq_q),
            )
            db_tbase, db_toff, _ = fmha.make_addr_pair(
                db_st, head_q, fx.Index(z_i32) * db_st[0], **_addr_kw
            )
            db_tile_base = db_tbase(_q_start_addr)

        qk_cols = fmha.MaskedAxis(
            fx.Index(a.hdim_qk), active=PADDED_HEAD, elem_dtype=elem_dtype
        )
        vo_cols = fmha.MaskedAxis(
            fx.Index(a.hdim_vo), active=PADDED_HEAD, elem_dtype=elem_dtype
        )
        k_ap = fmha.Aperture(
            qk_cols,
            lds_base=0,
            lds_stride=K_STRIDE,
            vec_width=VEC_WIDTH,
            threads_per_row=K_TPR_LOAD,
            rows_per_batch=K_ROWS_PER_BATCH,
            num_batches=NUM_BATCHES_K,
            needs_guard=K_NEEDS_GUARD,
        )
        v_ap = fmha.Aperture(
            vo_cols,
            lds_base=LDS_V_BASE,
            lds_stride=V_STRIDE,
            vec_width=VEC_WIDTH,
            threads_per_row=V_TPR_LOAD,
            rows_per_batch=V_ROWS_PER_BATCH,
            num_batches=NUM_BATCHES_V,
            needs_guard=V_NEEDS_GUARD,
        )

        def load_global_vx(base_ptr, base64, off32):
            return _pointer_load(
                vx_type, fmha.split_ptr(base_ptr, base64, off32, elem_type)
            )

        def load_global_v8(base_ptr, base64, off32, n=8):
            return _pointer_load(
                Vec.make_type(n, elem_dtype),
                fmha.split_ptr(base_ptr, base64, off32, elem_type),
            )

        def store_global_v8(base_ptr, base64, off32, val):
            _pointer_store(val, fmha.split_ptr(base_ptr, base64, off32, elem_type))

        def _lds_load_vec(lds_base, elem_idx, n, v4_ty):
            return _cat(
                [
                    fx.ptr_load(
                        lds_base + fx.Int32(elem_idx + fx.Index(4 * i)),
                        result_type=v4_ty,
                    )
                    for i in range_constexpr(n // 4)
                ]
            )

        fetch_k = fmha.reader(k_addr, lambda b, o: load_global_vx(k_ptr, b, o))
        fetch_v = fmha.reader(v_addr, lambda b, o: load_global_vx(v_ptr, b, o))

        q_row = start_q + wave_q_offset + lane16
        q_row_i32 = fx.Int32(q_row)
        q_row_in_tile = wave_q_offset + lane16
        q_rows_axis = fmha.MaskedAxis(fx.Index(seqlen_q_i32))
        q_ap = fmha.Aperture(qk_cols, rows=q_rows_axis)
        do_ap = fmha.Aperture(vo_cols, rows=q_rows_axis)
        q_tile_base = q_tbase(_q_start_addr)
        o_tile_base = o_tbase(_q_start_addr)
        do_tile_base = do_tbase(_q_start_addr)

        def fetch_q(row, col, n=8):
            return load_global_v8(q_ptr, q_tile_base, q_toff(row, col), n)

        def fetch_o(row, col, n=8):
            return load_global_v8(o_ptr, o_tile_base, o_toff(row, col), n)

        def fetch_do(row, col, n=8):
            return load_global_v8(do_ptr, do_tile_base, do_toff(row, col), n)

        _q_in, _q_safe = q_ap.rows.gate(q_row, q_row_in_tile)

        q_packs = []
        do_packs = []
        delta_acc = fx.Float32(0.0)
        for ks in range_constexpr(K_STEPS):
            _c = lay.op_origin(fx.Index(ks * WMMA), klane, ABI)
            q_packs.append(
                _cat(cmn.read_operand_parts(q_ap, fetch_q, _q_safe, _c, _q_in, ABI))
            )
            _dop = _cat(
                cmn.read_operand_parts(do_ap, fetch_do, _q_safe, _c, _q_in, ABI)
            )
            _op = _cat(cmn.read_operand_parts(do_ap, fetch_o, _q_safe, _c, _q_in, ABI))
            do_packs.append(_dop)
            _dov = Vec(_dop, (OPW,), elem_dtype).to(fx.Float32)
            _ov = Vec(_op, (OPW,), elem_dtype).to(fx.Float32)
            delta_acc = delta_acc + (_ov * _dov).reduce(ReductionOp.ADD)

        delta_acc = delta_acc + gpu.shuffle_xor(
            delta_acc, fx.Int32(16), fx.Int32(WARP_SIZE)
        )
        delta_acc = delta_acc + gpu.shuffle_xor(
            delta_acc, fx.Int32(32), fx.Int32(WARP_SIZE)
        )
        delta_i = fx.Float32(delta_acc if _q_in else fx.Float32(0.0))

        _tok_row = fx.Index(
            common_utils.smax(
                common_utils.smin(q_row_i32, seqlen_q_i32 - fx.Int32(1)), fx.Int32(0)
            )
        )
        _lse_off = (
            _stats_origin
            + head_q * fx.Index(a.stride_stats_head)
            + _tok_row * fx.Index(a.stride_stats_token)
        )
        _lse_raw = _neg_inf_to_pos_inf(
            _pointer_load(
                f32_ty,
                buffer_ops.get_element_ptr(l_ptr, fx.Int64(_lse_off), elem_type=f32_ty),
            )
        )
        _lse_nat = fx.Float32(_lse_raw if _q_in else fx.Float32(float("inf")))
        if const_expr(BIAS):
            lse2_i = _lse_nat
            _q_row_clamped = (
                fx.Index(
                    common_utils.smax(
                        common_utils.smin(q_row_i32, seqlen_q_i32 - fx.Int32(1)),
                        fx.Int32(0),
                    )
                )
                - _q_start_addr
            )
            b_row_off = b_toff(_q_row_clamped, fx.Index(0))
        else:
            lse2_i = fastmath.mul(_lse_nat, fx.Float32(_LOG2E))
        if const_expr(STORE_DB):
            db_row_off = db_toff(q_row_in_tile, fx.Index(0))
            db_on = _q_in & (fx.Int64(a.stride_db_seq_q) != fx.Int64(0))

        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_v8f32 = Vec.filled(ACC, 0.0, fx.Float32)

        _full_end = (seqlen_k_v // fx.Index(DQ_BLOCK_N)) * fx.Index(DQ_BLOCK_N)
        kv_upper = fx.Index(
            ((seqlen_k_v + fx.Index(DQ_BLOCK_N - 1)) // fx.Index(DQ_BLOCK_N))
            * fx.Index(DQ_BLOCK_N)
        )
        _full_end = fx.Index(_full_end if _alive else fx.Index(0))
        kv_upper = fx.Index(kv_upper if _alive else fx.Index(0))

        if const_expr(CAUSAL):
            _wl, _wr = fmha.resolve_window(
                a.window_left, a.window_right, seqlen_q_i32, seqlen_k_i32, a.varlen_bits
            )
            _wl = common_utils.smin(
                common_utils.smax(_wl, fx.Int32(0) - seqlen_k_i32), seqlen_q_i32
            )
            _wr = common_utils.smin(
                common_utils.smax(_wr, fx.Int32(0) - seqlen_q_i32), seqlen_k_i32
            )
            _first = common_utils.smax(q_row_i32 - _wl, fx.Int32(0))
            _span = common_utils.smax(
                common_utils.smin(q_row_i32 + _wr + fx.Int32(1), seqlen_k_i32) - _first,
                fx.Int32(0),
            )
            _rel_lane = fx.Int32(klane) * fx.Int32(KLS) - _first
            _reg = fmha.decompose_causal_regions(
                start_q,
                seqlen_q_i32,
                seqlen_k_i32,
                _wl,
                _wr,
                DQ_BLOCK_M,
                DQ_BLOCK_N,
                _alive,
            )
            _runs = [
                (_reg.left_col0, _reg.n_left, True),
                (_reg.full_col0, _reg.n_full, False),
                (_reg.right_col0, _reg.n_right, True),
            ]
            _q_last = common_utils.smin(
                fx.Int32(start_q) + fx.Int32(DQ_BLOCK_M), seqlen_q_i32
            ) - fx.Int32(1)
            _live_lo = common_utils.smin(
                common_utils.smax(fx.Int32(start_q) - _wl, fx.Int32(0)), _slast_i32
            )
            _live_hi1 = common_utils.smax(
                common_utils.smin(_q_last + _wr, _slast_i32), _live_lo
            )
            _live_lo_i = fx.Index(_live_lo)

            def _live_addr(tb, to):
                def addr(start, row, col):
                    _c = fx.Index(
                        common_utils.smin(
                            common_utils.smax(fx.Int32(start + row), _live_lo),
                            _live_hi1,
                        )
                    )
                    return tb(_live_lo_i), to(_c - _live_lo_i, col)

                return addr

            fetch_k_live = fmha.reader(
                _live_addr(k_tbase, k_toff), lambda b, o: load_global_vx(k_ptr, b, o)
            )
            fetch_v_live = fmha.reader(
                _live_addr(v_tbase, v_toff), lambda b, o: load_global_vx(v_ptr, b, o)
            )
        else:
            _runs = [(None, None, False), (None, None, True)]

        def _stage_kv(ap, read, r_in_b, c_base):
            cmn._stage(ap, lds_mem, read, r_in_b, c_base, fx.Index(DQ_BLOCK_N))

        def kv_loop_body(kv_block_start, inner_iter_args, _MASK_STEPS):
            dq_accs = [inner_iter_args[i] for i in range_constexpr(D_CHUNKS)]
            gpu.barrier()
            if const_expr(CAUSAL and _MASK_STEPS):
                _read_k = fetch_k_live(kv_block_start)
                _read_v = fetch_v_live(kv_block_start)
            else:
                _read_k = fetch_k(kv_block_start)
                _read_v = fetch_v(kv_block_start)
            _stage_kv(k_ap, _read_k, load_row_in_batch, load_col_base)
            _stage_kv(v_ap, _read_v, v_row_in_batch, v_col_base)
            gpu.barrier()

            s_accs = [fx.as_ir_value(c_zero_v8f32) for _ in range_constexpr(NUM_S_ACCS)]
            for ks in range_constexpr(K_STEPS):
                for a_idx in range_constexpr(NUM_S_ACCS):
                    _kidx = lay.lds_rowmajor_operand(
                        0,
                        K_STRIDE,
                        lane16 + fx.Index(a_idx * WMMA),
                        fx.Index(ks * WMMA),
                        klane,
                        ABI,
                    )
                    s_accs[a_idx] = wmma_acc(
                        _lds_load_vec(lds_mem, _kidx, OPW, v4_type),
                        q_packs[ks],
                        s_accs[a_idx],
                    )

            dp_accs = [
                fx.as_ir_value(c_zero_v8f32) for _ in range_constexpr(NUM_S_ACCS)
            ]
            for ks in range_constexpr(K_STEPS):
                for a_idx in range_constexpr(NUM_S_ACCS):
                    _vidx = lay.lds_rowmajor_operand(
                        LDS_V_BASE,
                        V_STRIDE,
                        lane16 + fx.Index(a_idx * WMMA),
                        fx.Index(ks * WMMA),
                        klane,
                        ABI,
                    )
                    dp_accs[a_idx] = wmma_acc(
                        _lds_load_vec(lds_mem, _vidx, OPW, v4_type),
                        do_packs[ks],
                        dp_accs[a_idx],
                    )

            s_raw = []
            dp_raw = []
            for st in range_constexpr(NUM_S_ACCS):
                for r in range_constexpr(ACC):
                    s_raw.append(Vec(s_accs[st])[r])
                    dp_raw.append(Vec(dp_accs[st])[r])
            _kv_i32 = fx.Int32(kv_block_start)
            if const_expr(BIAS):
                s_raw = [fastmath_e.mul(fx.Float32(v), a.sm_scale) for v in s_raw]
                for _i in range_constexpr(NUM_S_VALS):
                    _bcol_loc = fx.Int32(
                        (_i // ACC) * WMMA + lay.acc_row(_i % ACC, 0, ABI)
                    ) + fx.Int32(klane) * fx.Int32(KLS)
                    _bcol = _kv_i32 + _bcol_loc
                    _bcol_ld = (
                        (_bcol < seqlen_k_i32).select(_bcol, fx.Int32(0))
                        if _MASK_STEPS
                        else _bcol
                    )
                    _bp = fmha.split_ptr(
                        b_ptr, b_tile_base, b_row_off + fx.Index(_bcol_ld), elem_type
                    )
                    _bv = fx.Float32(
                        _arith.ExtFOp(f32_ty, _pointer_load(elem_type, _bp)).result
                    )
                    s_raw[_i] = fastmath_e.add(fx.Float32(s_raw[_i]), _bv)
            else:
                s_raw = [fastmath.mul(v, sm_log2e) for v in s_raw]
            if const_expr(CAUSAL and _MASK_STEPS):
                _rel0 = _kv_i32 + _rel_lane
                _vis = [
                    fx.Uint32(
                        _rel0
                        + fx.Int32((_i // ACC) * WMMA + lay.acc_row(_i % ACC, 0, ABI))
                    )
                    < fx.Uint32(_span)
                    for _i in range_constexpr(NUM_S_VALS)
                ]
            if const_expr(_MASK_STEPS and not CAUSAL):
                for _i in range_constexpr(NUM_S_VALS):
                    _col = (
                        _kv_i32
                        + fx.Int32((_i // ACC) * WMMA + lay.acc_row(_i % ACC, 0, ABI))
                        + fx.Int32(klane) * fx.Int32(KLS)
                    )
                    _dead = _col >= seqlen_k_i32
                    s_raw[_i] = c_neg_inf if _dead else s_raw[_i]

            p_vals = []
            for _i in range_constexpr(NUM_S_VALS):
                if const_expr(BIAS):
                    _ex = fastmath_e.mul(
                        fastmath_e.sub(fx.Float32(s_raw[_i]), lse2_i),
                        fx.Float32(_LOG2E),
                    )
                else:
                    _ex = fastmath.sub(fx.Float32(s_raw[_i]), lse2_i)
                _e = rocdl.exp2(f32_ty, fx.as_ir_value(_ex))
                if const_expr(CAUSAL and _MASK_STEPS):
                    _e = _vis[_i].select(fx.Float32(_e), fx.Float32(0.0))
                p_vals.append(_e)

            ds_vals = [
                fastmath.mul(
                    fx.Float32(p_vals[_i]),
                    fastmath.sub(fx.Float32(dp_raw[_i]), delta_i),
                )
                for _i in range_constexpr(NUM_S_VALS)
            ]

            ds_packs = []
            ds_halves = []
            for _acc in range_constexpr(NUM_S_ACCS):
                _own = [
                    fx.Float32(ds_vals[_acc * ACC + j]) for j in range_constexpr(ACC)
                ]
                _full = lay.acc_to_operand(_own, exchange, klane_is_zero, ABI)
                if const_expr(dtype_str == "bf16"):
                    _halves = cmn.bf16_pack_parts(_full, elem_dtype, RNE, ABI)
                else:
                    _PW = lay.read_width(ABI)
                    _halves = [
                        Vec.from_elements(
                            [
                                fx.Float32(_full[_h * _PW + j]).to(elem_dtype)
                                for j in range_constexpr(_PW)
                            ],
                            elem_dtype,
                        ).ir_value()
                        for _h in range_constexpr(lay.read_count(ABI))
                    ]
                ds_packs.append(_cat(_halves))
                ds_halves.append(_halves)

            if const_expr(STORE_DB):
                with cmn._if_then(_scf.IfOp(fx.as_ir_value(db_on))):
                    for _acc in range_constexpr(NUM_S_ACCS):
                        _rows8 = ds_halves[_acc][0]
                        for _j in range_constexpr(ACC):
                            _dcol = (
                                _kv_i32
                                + fx.Int32(_acc * WMMA + _j)
                                + fx.Int32(klane) * fx.Int32(ACC)
                            )
                            _dptr = fmha.split_ptr(
                                db_ptr,
                                db_tile_base,
                                db_row_off + fx.Index(_dcol),
                                elem_type,
                            )
                            if const_expr(_MASK_STEPS):
                                with cmn._if_then(
                                    _scf.IfOp(fx.as_ir_value(_dcol < seqlen_k_i32))
                                ):
                                    _pointer_store(Vec(_rows8)[_j], _dptr)
                            else:
                                _pointer_store(Vec(_rows8)[_j], _dptr)

            def _load_kt(dc_val, acc_idx):
                d_pos = fx.Index(dc_val * WMMA) + lane16
                _offs = lay.lds_transposed_operand(
                    0, K_STRIDE, d_pos, fx.Index(acc_idx * WMMA), klane, ABI
                )
                return Vec.from_elements(
                    [fx.ptr_load(lds_mem + fx.Int32(_o)) for _o in _offs], elem_dtype
                ).ir_value()

            for dc in range_constexpr(D_CHUNKS):
                for a_idx in range_constexpr(NUM_S_ACCS):
                    dq_accs[dc] = wmma_acc(
                        _load_kt(dc, a_idx), ds_packs[a_idx], dq_accs[dc]
                    )

            return [dq_accs[i] for i in range_constexpr(D_CHUNKS)]

        init_args = [fx.as_ir_value(c_zero_v8f32) for _ in range_constexpr(D_CHUNKS)]
        loop_results = init_args
        for _run in range_constexpr(len(_runs)):
            _r0, _rn, _rmask = _runs[_run]
            if const_expr(CAUSAL):
                _start = common_utils.smax(_r0, fx.Int32(0))
                _run_lo = fx.Index(_start)
                _run_hi = fx.Index(_start + _rn * fx.Int32(DQ_BLOCK_N))
            else:
                _run_lo = fx.Index(0) if _run == 0 else _full_end
                _run_hi = _full_end if _run == 0 else kv_upper
            for kv_block_start, inner_iter_args in range(
                _run_lo, _run_hi, DQ_BLOCK_N, init=loop_results
            ):
                loop_results = yield kv_loop_body(
                    kv_block_start, inner_iter_args, _rmask
                )
            if const_expr(D_CHUNKS == 1):
                loop_results = [loop_results]

        dq_tile_base = dq_tbase(start_q)

        def write_dq(row, col, val):
            store_global_v8(dq_ptr, dq_tile_base, dq_toff(row, col), val)

        def write_dq_elem(row, col, val):
            _pointer_store(
                val, fmha.split_ptr(dq_ptr, dq_tile_base, dq_toff(row, col), elem_type)
            )

        def store_dq_chunk(row, col, val):
            if const_expr(not PADDED_HEAD):
                write_dq(row, col, val)
                return
            with cmn._if_then(
                _scf.IfOp(fx.as_ir_value(qk_cols.valid(col + fx.Index(ACC - 1))))
            ):
                write_dq(row, col, val)
            straddle = qk_cols.valid(col) & (
                fx.Int64(col + fx.Index(ACC - 1)) >= fx.Int64(a.hdim_qk)
            )
            with cmn._if_then(_scf.IfOp(fx.as_ir_value(straddle))):
                for j in range_constexpr(ACC):
                    with cmn._if_then(
                        _scf.IfOp(fx.as_ir_value(qk_cols.valid(col + fx.Index(j))))
                    ):
                        write_dq_elem(row, col + fx.Index(j), Vec(val)[j])

        if _q_in:
            for dc in range_constexpr(D_CHUNKS):
                _own = [
                    fx.Float32(Vec(loop_results[dc])[r]) for r in range_constexpr(ACC)
                ]
                _rows = lay.acc_to_rows8(_own, exchange, klane_is_zero, ABI)
                _trunc = Vec.from_elements(
                    [
                        fx.Float32(fastmath.mul(_rows[j], a.sm_scale)).to(elem_dtype)
                        for j in range_constexpr(ACC)
                    ],
                    elem_dtype,
                ).ir_value()
                _col = fx.Index(dc * WMMA) + lay.rows8_origin(klane, ABI)
                store_dq_chunk(q_row_in_tile, _col, _trunc)

    _emit_dq_role = ASTRewriter.transform(_emit_dq_role)

    @flyc.kernel(known_block_size=[BLOCK_SIZE, 1, 1])
    def fmha_bwd_merged_mfma16_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
        LSE: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_O: fx.Pointer,
        mul_O: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DQ: fx.Pointer,
        mul_DQ: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        off_Stats: fx.Pointer,
        mul_Stats: fx.Int64,
        stride_stats_batch: fx.Int64,
        stride_stats_head: fx.Int64,
        stride_stats_token: fx.Int64,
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
        stride_o_batch: fx.Int64,
        stride_o_head: fx.Int64,
        stride_o_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
        rt_flags: fx.Int32,
    ):
        arena = fx.SharedAllocator().allocate(Arena).peek()
        lds_mem = arena.mem.ptr

        pid = fx.Index(gpu.block_idx.x)
        nkv_blocks = (fx.Index(max_seqlen_k) + fx.Index(DK_BLOCK_N - 1)) // fx.Index(
            DK_BLOCK_N
        )
        nq_blocks = (fx.Index(max_seqlen_q) + fx.Index(DQ_BLOCK_M - 1)) // fx.Index(
            DQ_BLOCK_M
        )
        hk, hq = fx.Index(num_head_k), fx.Index(num_head_q)
        batches = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        n_kv = hk * nkv_blocks * batches
        n_q = hq * nq_blocks * batches
        if const_expr(role_order == "concat"):
            is_dk = pid < n_kv
            idx_dk = pid
            idx_dq = pid - n_kv
        else:
            m = fx.Index((n_kv < n_q).select(n_kv, n_q))
            paired = pid < m * fx.Index(2)
            is_dk = paired.select((pid & fx.Index(1)) == fx.Index(0), n_kv > n_q)
            idx_dk = paired.select(pid // fx.Index(2), pid - m)
            idx_dq = idx_dk
        dk_pid = _Dim3(
            idx_dk % hk, (idx_dk // hk) % nkv_blocks, idx_dk // (hk * nkv_blocks)
        )
        dq_pid = _Dim3(
            idx_dq % hq, (idx_dq // hq) % nq_blocks, idx_dq // (hq * nq_blocks)
        )

        a = _WireArgs(
            Q=Q,
            K=K,
            V=V,
            B=B,
            O=O,
            DO=DO,
            DK=DK,
            DV=DV,
            DQ=DQ,
            DB=DB,
            LSE=LSE,
            seqinfo_q0=seqinfo_q0,
            seqinfo_q1=seqinfo_q1,
            seqinfo_k0=seqinfo_k0,
            seqinfo_k1=seqinfo_k1,
            mul_Q=mul_Q,
            mul_K=mul_K,
            off_V=off_V,
            mul_V=mul_V,
            off_O=off_O,
            mul_O=mul_O,
            off_DO=off_DO,
            mul_DO=mul_DO,
            off_DQ=off_DQ,
            mul_DQ=mul_DQ,
            off_DK=off_DK,
            mul_DK=mul_DK,
            off_DV=off_DV,
            mul_DV=mul_DV,
            off_Stats=off_Stats,
            mul_Stats=mul_Stats,
            stride_stats_batch=stride_stats_batch,
            stride_stats_head=stride_stats_head,
            stride_stats_token=stride_stats_token,
            varlen_bits=varlen_bits,
            num_seqlens=num_seqlens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            window_left=window_left,
            window_right=window_right,
            num_head_q=num_head_q,
            num_head_k=num_head_k,
            hdim_qk=hdim_qk,
            hdim_vo=hdim_vo,
            sm_scale=sm_scale,
            stride_q_batch=stride_q_batch,
            stride_q_head=stride_q_head,
            stride_q_seq=stride_q_seq,
            stride_k_batch=stride_k_batch,
            stride_k_head=stride_k_head,
            stride_k_seq=stride_k_seq,
            stride_v_batch=stride_v_batch,
            stride_v_head=stride_v_head,
            stride_v_seq=stride_v_seq,
            stride_o_batch=stride_o_batch,
            stride_o_head=stride_o_head,
            stride_o_seq=stride_o_seq,
            stride_do_batch=stride_do_batch,
            stride_do_head=stride_do_head,
            stride_do_seq=stride_do_seq,
            stride_dk_batch=stride_dk_batch,
            stride_dk_head=stride_dk_head,
            stride_dk_seq=stride_dk_seq,
            stride_dv_batch=stride_dv_batch,
            stride_dv_head=stride_dv_head,
            stride_dv_seq=stride_dv_seq,
            stride_dq_batch=stride_dq_batch,
            stride_dq_head=stride_dq_head,
            stride_dq_seq=stride_dq_seq,
            stride_b_batch=stride_b_batch,
            stride_b_head=stride_b_head,
            stride_b_seq_q=stride_b_seq_q,
            stride_db_batch=stride_db_batch,
            stride_db_head=stride_db_head,
            stride_db_seq_q=stride_db_seq_q,
            rt_flags=rt_flags,
        )

        @flyc.jit
        def _dispatch():
            if is_dk:
                _emit_dkdv_role(a, dk_pid, lds_mem)
            else:
                _emit_dq_role(a, dq_pid, lds_mem)

        _dispatch()

    _value_attrs = {"rocdl.waves_per_eu": int(waves_per_eu)} if waves_per_eu else {}

    @flyc.jit
    def launch_fmha_bwd_merged_mfma16(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,
        DO: fx.Pointer,
        DK: fx.Pointer,
        DV: fx.Pointer,
        DQ: fx.Pointer,
        DB: fx.Pointer,
        LSE: fx.Pointer,
        batch_size: fx.Int32,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        mul_Q: fx.Int64,
        mul_K: fx.Int64,
        off_V: fx.Pointer,
        mul_V: fx.Int64,
        off_O: fx.Pointer,
        mul_O: fx.Int64,
        off_DO: fx.Pointer,
        mul_DO: fx.Int64,
        off_DQ: fx.Pointer,
        mul_DQ: fx.Int64,
        off_DK: fx.Pointer,
        mul_DK: fx.Int64,
        off_DV: fx.Pointer,
        mul_DV: fx.Int64,
        off_Stats: fx.Pointer,
        mul_Stats: fx.Int64,
        stride_stats_batch: fx.Int64,
        stride_stats_head: fx.Int64,
        stride_stats_token: fx.Int64,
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
        stride_o_batch: fx.Int64,
        stride_o_head: fx.Int64,
        stride_o_seq: fx.Int64,
        stride_do_batch: fx.Int64,
        stride_do_head: fx.Int64,
        stride_do_seq: fx.Int64,
        stride_dk_batch: fx.Int64,
        stride_dk_head: fx.Int64,
        stride_dk_seq: fx.Int64,
        stride_dv_batch: fx.Int64,
        stride_dv_head: fx.Int64,
        stride_dv_seq: fx.Int64,
        stride_dq_batch: fx.Int64,
        stride_dq_head: fx.Int64,
        stride_dq_seq: fx.Int64,
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        stride_db_batch: fx.Int64,
        stride_db_head: fx.Int64,
        stride_db_seq_q: fx.Int64,
        rt_flags: fx.Int32,
        stream: fx.Stream,
    ):
        ctx = CompilationContext.get_current()
        flat_wg_attr = ir.StringAttr.get(f"{BLOCK_SIZE},{BLOCK_SIZE}")
        passthrough_entries = []
        if const_expr(sched_strategy):
            passthrough_entries.append(
                ir.ArrayAttr.get(
                    [
                        ir.StringAttr.get("amdgpu-sched-strategy"),
                        ir.StringAttr.get(sched_strategy),
                    ]
                )
            )
        passthrough_entries.append(
            ir.ArrayAttr.get(
                [
                    ir.StringAttr.get("denormal-fp-math-f32"),
                    ir.StringAttr.get("preserve-sign,preserve-sign"),
                ]
            )
        )
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["rocdl.FLAT_WORK_GROUP_SIZE"] = flat_wg_attr
                op.attributes["passthrough"] = ir.ArrayAttr.get(passthrough_entries)

        nkv_blocks = (fx.Index(max_seqlen_k) + fx.Index(DK_BLOCK_N - 1)) // fx.Index(
            DK_BLOCK_N
        )
        nq_blocks = (fx.Index(max_seqlen_q) + fx.Index(DQ_BLOCK_M - 1)) // fx.Index(
            DQ_BLOCK_M
        )
        batches = fx.Index(num_seqlens if num_seqlens != fx.Int32(0) else batch_size)
        total_blocks = (
            fx.Index(num_head_k) * nkv_blocks + fx.Index(num_head_q) * nq_blocks
        ) * batches

        fmha_bwd_merged_mfma16_kernel(
            Q,
            K,
            V,
            B,
            O,
            DO,
            DK,
            DV,
            DQ,
            DB,
            LSE,
            batch_size,
            seqinfo_q0,
            seqinfo_q1,
            seqinfo_k0,
            seqinfo_k1,
            mul_Q,
            mul_K,
            off_V,
            mul_V,
            off_O,
            mul_O,
            off_DO,
            mul_DO,
            off_DQ,
            mul_DQ,
            off_DK,
            mul_DK,
            off_DV,
            mul_DV,
            off_Stats,
            mul_Stats,
            stride_stats_batch,
            stride_stats_head,
            stride_stats_token,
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
            stride_o_batch,
            stride_o_head,
            stride_o_seq,
            stride_do_batch,
            stride_do_head,
            stride_do_seq,
            stride_dk_batch,
            stride_dk_head,
            stride_dk_seq,
            stride_dv_batch,
            stride_dv_head,
            stride_dv_seq,
            stride_dq_batch,
            stride_dq_head,
            stride_dq_seq,
            stride_b_batch,
            stride_b_head,
            stride_b_seq_q,
            stride_db_batch,
            stride_db_head,
            stride_db_seq_q,
            rt_flags,
        ).launch(
            grid=(total_blocks, 1, 1),
            block=(BLOCK_SIZE, 1, 1),
            stream=stream,
            value_attrs=_value_attrs,
        )

    def _launch(*args, **kwargs):
        with CompilationContext.compile_hints(_COMPILE_HINTS):
            return flyc.compile(launch_fmha_bwd_merged_mfma16, *args, **kwargs)

    _launch._cache_tag = _cache_tag
    _launch._compile_hints = dict(_COMPILE_HINTS)
    _launch.dk_knobs = dk_knobs
    _launch.dq_knobs = dq_knobs
    _launch.block_size = BLOCK_SIZE
    _launch.dk_block_n = DK_BLOCK_N
    _launch.dq_block_m = DQ_BLOCK_M
    _launch.lds_bytes = ARENA_ELEMS * 2
    _launch.jit = launch_fmha_bwd_merged_mfma16
    return _launch
