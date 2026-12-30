# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.
#
# Derived from kernels/attention_rdna/flash_attn_func_rdna.py in this provider.
# Provider source SHA-256: 22873365e6a387a9ddf9a1bfd9d144ddcdd77a0939e2d3bc5b13a7f3263c4ef6
# Historical modification numbers in inherited helper comments refer to that file.
# Its immutable upstream source is https://github.com/ROCm/aiter
# commit 8253efc4059516f492df597b80ce5311e9fda8bd,
# aiter/ops/flydsl/kernels/flash_attn_func_gfx1201.py (FlyDSL 0.3.4).
# The original provider copy remains unchanged for existing 0.3.4 artifacts.
#
# gfx1250 port:
# - Actual 16x16x32 BF16/FP16 WMMA, not the gfx120x 16x16x16 instruction.
#   A/B fragment slot v holds K = 16*(v//8) + 8*(lane//16) + v%8.
#   C/D slot v holds row = 8*(lane//16) + v, column = lane%16.
# - Q and K load both interleaved eight-element contraction groups; PV
#   concatenates the corresponding halves of two adjacent score fragments.
# - Retains the canonical 47-argument ABI, independent physical strides,
#   independent K/V head groups, runtime widths, bias, sinks, masks, ragged
#   sequences, padded-row filling, natural-log LSE and Philox4x32-10 dropout.
# - Retains IEEE f32 VALU products for f32 inputs.
# - Tracks scaled scores in every online softmax, including zero/negative scales.
# - Uses the compiler's CDNA5 buffer descriptor factory, not RDNA flags.
#
# Fragment authority: FlyDSL GFX1250/MmaAtom.cpp and AITER gfx1250
# gemm_a16w16_kernel_gfx1250.py / fmha_fwd_prefill_a16w16_m32x8.py,
# commit 88f8a553860199ee1194e6d92a5fb547417ab861.

"""Full forward attention for gfx1250, wave32, with the canonical RDNA47 ABI.

BF16/FP16 use gfx1250 16x16x32 WMMA and online softmax. FLOAT uses IEEE
f32 VALU FMAs for both products. The grid is
``batch * ceil(seq_len_q / block_m) * num_heads * dv_split`` and the block
contains ``block_m / 16 * (2 if hd_pair else 1)`` waves.

A baked width is a multiple of 32, at least 64; a paired wave's contraction
width must also be a multiple of 32. Generic builds take Q/K's width at
runtime. V is either a second runtime width (``v_mask=True``), the same width
as Q/K, or baked independently for MLA. Output-column splitting and paired
waves bound register demand for wide heads.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from flydsl.runtime.device import get_rocm_arch
from kernels.attention_gfx1250_prefill.fmha_buffer_managers import _tdm_load_views
from kernels.attention_gfx1250_prefill.kernels_common import LOG2E as _LOG2E
from kernels.attention_rdna4.philox import Philox

KERNEL_NAME = "flash_attn_func_gfx1250_kernel"
# AOT capability marker: legacy objects cannot resolve this entry point.
QUERY_TILE_BIAS_SYMBOL = "flash_attn_func_gfx1250_query_tile_bias_v1"
# BufferFatPtr carries a 32-bit byte offset; native selection checks each
# buffered K/V slice, f32 Q slice and bias query tile against this byte bound.
# Speculative tiles/columns below are predicated before forming an access.
MAX_BUFFER_BYTES = (1 << 31) - 1

# Stands for "no lower edge": a window start far enough below any row that
# q + _NO_WINDOW never reaches a real kv column, yet small enough that
# kv - (q + _NO_WINDOW) cannot overflow int32.
_NO_WINDOW = -(1 << 30)


def _i32_at(ptr, index):
    """``ptr[index]`` as an i32 (an int32 table in global memory)."""
    i32_ptr = fx.recast_iter(
        fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=4,
        ),
        ptr,
    )
    return fx.Int32(fx.ptr_load(i32_ptr + fx.Int64(index), fx.Int32))


def _clamp_i32(value, high):
    """``value`` clamped to [0, ``high``]."""
    value = (value < fx.Int32(0)).select(fx.Int32(0), value)
    return fx.Int32((value > fx.Int32(high)).select(fx.Int32(high), value))


def load_sequence(
    flags, batch, lengths, seq_len_pointers, row_off_pointers, muls, strides_n
):
    """This batch's sequence: ``(len_q, len_kv, slot_q, row_q, row_k, row_v, row_o, row_lse)``.

    ``len_*`` are the rows and keys the batch computes with, ``slot_q`` the query rows it
    owns in Q and O (rows in [len_q, slot_q) are padded rows), and ``row_*`` the first
    unit offset (multiplied by ``mul_*``). A dense launch gets the launch's lengths,
    slot ``len_q`` and row ``batch``. Bit 0 of ``flags``: LSE enabled. Bit 1: per-batch
    lengths (padding). Bit 3: packed (THD). Bit 4: query length from table (seqused_k).
    Bits 5/6: ``SEQLEN_Q/KV`` are cumulative ``[B+1]``."""
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    seq_len_q, seq_len_kv = lengths
    batch_i64 = fx.Int64(batch)
    results = [T.i32, T.i32, T.i32, T.i64, T.i64, T.i64, T.i64, T.i64]
    on = (fx.Int32(flags) & fx.Int32(10)) != fx.Int32(0)
    if_op = _scf.IfOp(fx.as_ir_value(on), results_=results, has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        packed = (fx.Int32(flags) & fx.Int32(8)) != fx.Int32(0)
        padded = (fx.Int32(flags) & fx.Int32(2)) != fx.Int32(0)
        from_table_flag = (fx.Int32(flags) & fx.Int32(16)) != fx.Int32(0)
        need_q_len = (~padded) | from_table_flag
        need_kv_len = ~padded

        def _derive_slot(ptr, first, mul, stride_n, high, need_len):
            len_if = _scf.IfOp(
                fx.as_ir_value(need_len), results_=[T.i32], has_else=True
            )
            with ir.InsertionPoint(len_if.then_block):
                last = _i32_at(ptr, batch_i64 + fx.Int64(1))
                diff = last - first
                fast_if = _scf.IfOp(
                    fx.as_ir_value(mul == stride_n),
                    results_=[T.i32],
                    has_else=True,
                )
                with ir.InsertionPoint(fast_if.then_block):
                    _scf.YieldOp([fx.as_ir_value(_clamp_i32(diff, high))])
                with ir.InsertionPoint(fast_if.else_block):
                    scaled = (fx.Int64(diff) * mul) // stride_n
                    zero64 = fx.Int64(0)
                    high64 = fx.Int64(high)
                    low64 = fx.Int64((scaled > zero64).select(scaled, zero64))
                    clamped64 = fx.Int64((low64 < high64).select(low64, high64))
                    _scf.YieldOp([fx.as_ir_value(fx.Int32(clamped64))])
                _scf.YieldOp([fast_if.results[0]])
            with ir.InsertionPoint(len_if.else_block):
                _scf.YieldOp([fx.as_ir_value(fx.Int32(high))])
            return fx.Int32(len_if.results[0])

        slot_op = _scf.IfOp(
            fx.as_ir_value(packed), results_=[T.i32] * 2 + [T.i64] * 5, has_else=True
        )
        with ir.InsertionPoint(slot_op.then_block):
            row_q_ptr, row_k_ptr, row_v_ptr, row_o_ptr, row_lse_ptr = row_off_pointers
            mul_q, mul_k, _, _, _ = muls
            q_ss, k_ss = strides_n
            first_q = _i32_at(row_q_ptr, batch_i64)
            first_k = _i32_at(row_k_ptr, batch_i64)
            first_v = _i32_at(row_v_ptr, batch_i64)
            first_o = _i32_at(row_o_ptr, batch_i64)
            lse_on = (fx.Int32(flags) & fx.Int32(1)) != fx.Int32(0)
            lse_if = _scf.IfOp(fx.as_ir_value(lse_on), results_=[T.i64], has_else=True)
            with ir.InsertionPoint(lse_if.then_block):
                _scf.YieldOp(
                    [fx.as_ir_value(fx.Int64(_i32_at(row_lse_ptr, batch_i64)))]
                )
            with ir.InsertionPoint(lse_if.else_block):
                _scf.YieldOp([fx.as_ir_value(fx.Int64(0))])
            row_lse = fx.Int64(lse_if.results[0])
            slot_q = _derive_slot(
                row_q_ptr, first_q, mul_q, q_ss, seq_len_q, need_q_len
            )
            slot_kv = _derive_slot(
                row_k_ptr, first_k, mul_k, k_ss, seq_len_kv, need_kv_len
            )
            _scf.YieldOp(
                [
                    fx.as_ir_value(slot_q),
                    fx.as_ir_value(slot_kv),
                    fx.as_ir_value(fx.Int64(first_q)),
                    fx.as_ir_value(fx.Int64(first_k)),
                    fx.as_ir_value(fx.Int64(first_v)),
                    fx.as_ir_value(fx.Int64(first_o)),
                    fx.as_ir_value(row_lse),
                ]
            )
        with ir.InsertionPoint(slot_op.else_block):
            _scf.YieldOp(
                [
                    fx.as_ir_value(fx.Int32(seq_len_q)),
                    fx.as_ir_value(fx.Int32(seq_len_kv)),
                ]
                + [fx.as_ir_value(batch_i64)] * 5
            )
        slot_q, slot_kv = (fx.Int32(r) for r in slot_op.results[:2])
        row_q, row_k, row_v, row_o, row_lse = (fx.Int64(r) for r in slot_op.results[2:])
        len_op = _scf.IfOp(fx.as_ir_value(padded), results_=[T.i32] * 2, has_else=True)
        with ir.InsertionPoint(len_op.then_block):
            parsed = []
            for ptr, high, cu_bit in (
                (seq_len_pointers[0], seq_len_q, 32),
                (seq_len_pointers[1], seq_len_kv, 64),
            ):
                is_cu = (fx.Int32(flags) & fx.Int32(cu_bit)) != fx.Int32(0)
                cu_if = _scf.IfOp(
                    fx.as_ir_value(is_cu), results_=[T.i32], has_else=True
                )
                with ir.InsertionPoint(cu_if.then_block):
                    cur = _i32_at(ptr, batch_i64)
                    nxt = _i32_at(ptr, batch_i64 + fx.Int64(1))
                    _scf.YieldOp([fx.as_ir_value(_clamp_i32(nxt - cur, high))])
                with ir.InsertionPoint(cu_if.else_block):
                    _scf.YieldOp(
                        [fx.as_ir_value(_clamp_i32(_i32_at(ptr, batch_i64), high))]
                    )
                parsed.append(fx.as_ir_value(cu_if.results[0]))
            _scf.YieldOp(parsed)
        with ir.InsertionPoint(len_op.else_block):
            _scf.YieldOp([fx.as_ir_value(slot_q), fx.as_ir_value(slot_kv)])
        len_q, len_kv = (fx.Int32(r) for r in len_op.results)
        lengths_given = packed & padded
        from_table = lengths_given & from_table_flag
        len_q = fx.Int32(from_table.select(slot_q, len_q))
        slot_q = fx.Int32(lengths_given.select(len_q, slot_q))
        empty_q = packed & (slot_q == fx.Int32(0))
        empty_kv = packed & (len_kv == fx.Int32(0))
        row_q = fx.Int64(empty_q.select(fx.Int64(0), row_q))
        row_k = fx.Int64(empty_kv.select(fx.Int64(0), row_k))
        row_v = fx.Int64(empty_kv.select(fx.Int64(0), row_v))
        row_o = fx.Int64(empty_q.select(fx.Int64(0), row_o))
        row_lse = fx.Int64(empty_q.select(fx.Int64(0), row_lse))
        _scf.YieldOp(
            [
                fx.as_ir_value(v)
                for v in (len_q, len_kv, slot_q, row_q, row_k, row_v, row_o, row_lse)
            ]
        )
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp(
            [
                fx.as_ir_value(fx.Int32(seq_len_q)),
                fx.as_ir_value(fx.Int32(seq_len_kv)),
                fx.as_ir_value(fx.Int32(seq_len_q)),
                fx.as_ir_value(batch_i64),
                fx.as_ir_value(batch_i64),
                fx.as_ir_value(batch_i64),
                fx.as_ir_value(batch_i64),
                fx.as_ir_value(batch_i64),
            ]
        )
    r = if_op.results
    return (
        fx.Int32(r[0]),
        fx.Int32(r[1]),
        fx.Int32(r[2]),
        fx.Int64(r[3]),
        fx.Int64(r[4]),
        fx.Int64(r[5]),
        fx.Int64(r[6]),
        fx.Int64(r[7]),
    )


def load_u64_or_zero(ptr):
    """``*ptr`` as an i64, or 0 when ``ptr`` is null (modification 27): a branch, so a null
    pointer is never loaded. The dropout seed and AOTriton's offset1 pointer, read once per
    workgroup by a dropout object only."""
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    nonnull = fx.Int64(fx.ptrtoint(ptr)) != fx.Int64(0)
    if_op = _scf.IfOp(fx.as_ir_value(nonnull), results_=[T.i64], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        i64_ptr = fx.recast_iter(
            fx.PointerType.get(
                elem_ty=fx.Int64.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=8,
            ),
            ptr,
        )
        _scf.YieldOp([fx.as_ir_value(fx.ptr_load(i64_ptr, fx.Int64))])
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([fx.as_ir_value(fx.Int64(0))])
    return fx.Int64(if_op.results[0])


# The sink_stride argument's bit that marks an f32 sink (modification 31): set, the sink is
# f32 (cuDNN's and hipDNN's reference's dtype); clear, it is 16-bit. The low 32 bits are the
# head stride in elements.
SINK_F32_BIT = 32
# The bit that marks a 16-bit sink in the other 16-bit dtype than the query's (modification
# 33): a bf16 sink with an f16 query, or an f16 sink with a bf16 one. Clear, a 16-bit sink is
# in the query's dtype.
SINK_OTHER_16BIT_BIT = 33


def other_16bit_dtype(elem_dtype):
    """The 16-bit float dtype that is not ``elem_dtype`` (modification 33)."""
    return fx.Float16 if elem_dtype is fx.BFloat16 else fx.BFloat16


def load_sink_logit(sink, sink_stride, head, elem_dtype):
    """Query head ``head``'s attention-sink logit, as f32 (modification 31).

    ``sink_stride`` packs the head stride in elements (bits 0-31) and the sink's dtype
    (``SINK_F32_BIT``: f32; else ``SINK_OTHER_16BIT_BIT``: the 16-bit dtype the query is
    not, modification 33; else the query's). The logit is read as two 16-bit halves at
    16-bit index ``head * stride`` scaled to the dtype's width: an f32 sink's low and high
    halves, a 16-bit sink's one element twice. Neither load reaches past the element, so a
    16-bit sink is never over-read as f32, and there is no branch. Both widen exactly.
    """
    packed = fx.Int64(sink_stride)
    wide = fx.Int32(packed >> fx.Int64(SINK_F32_BIT)) & fx.Int32(1)
    stride = packed & fx.Int64(0xFFFFFFFF)
    first = (fx.Int64(head) * stride) << fx.Int64(wide)
    half_ptr = fx.recast_iter(
        fx.PointerType.get(fx.Int16.ir_type, sink.address_space), sink
    )
    elem_ptr = fx.recast_iter(
        fx.PointerType.get(elem_dtype.ir_type, sink.address_space), sink
    )
    low = fx.ptr_load(elem_ptr + first)
    high = fx.Int32(
        fx.ptr_load(half_ptr + (first + fx.Int64(wide)), fx.Int16)
    ) & fx.Int32(0xFFFF)
    low_bits = fx.Int32(low.bitcast(fx.Int16)) & fx.Int32(0xFFFF)
    as_f32 = ((high << fx.Int32(16)) | low_bits).bitcast(fx.Float32)
    # A 16-bit sink: the query's dtype, or the other one (modification 33), both exact.
    other = fx.Int32(packed >> fx.Int64(SINK_OTHER_16BIT_BIT)) & fx.Int32(1)
    as_query = fx.Float32(low.to(fx.Float32))
    as_other = fx.Float32(low.bitcast(other_16bit_dtype(elem_dtype)).to(fx.Float32))
    narrow = (other != fx.Int32(0)).select(as_other, as_query)
    return (wide != fx.Int32(0)).select(as_f32, narrow)


def build_flash_attn_func_gfx1250_module(
    head_dim,
    causal=True,
    dtype_str="bf16",
    waves_per_eu=2,
    flat_work_group_size=None,
    block_m=None,
    block_n=None,
    daz=False,
    truncate_p=False,
    q_resident=None,
    dv_split=None,
    has_bias=False,
    generic_head_dim=False,
    hd_pair=False,
    bias_query_dtype=False,
    head_dim_v=None,
    has_sink=False,
    has_dropout=False,
    v_mask=False,
    fp32_wmma=False,
    wide_transport=False,
    direct_odd=False,
):
    """Build the gfx1250 Flash Attention launcher.

    Returns the ``@flyc.jit`` launcher, whose arguments are, in order:
    ``Q, K, V, O, LSE`` (pointers), ``batch_size, seq_len_q, seq_len_kv,
    num_heads, kv_group, right_bound, left_bound, align_br, flags`` (Int32; flags bit 0 is
    lse_on, bit 1 per-batch lengths, bit 2 padded rows filled, bit 3 packed sequences,
    bit 4 packed query lengths from the table under bits 1 and 3),
    ``scale`` (Float32), then the fifteen element strides ``(batch, seq, head)``
    of Q, K, V, O and LSE (Int64), the ``BIAS`` pointer and its four element
    strides ``(batch, head, query, key)`` (Int64), the runtime ``head_dim``
    (Int32; read only by a ``generic_head_dim`` build), ``v_group`` (Int32: query
    heads per V head), the ``SINK`` pointer and its head stride (Int64, with the sink's
    dtype in bits ``SINK_F32_BIT`` and ``SINK_OTHER_16BIT_BIT``; read only by a ``has_sink`` build), the per-batch length pointers ``SEQLEN_Q``/``SEQLEN_KV`` and
    the packed-sequence offset pointers ``ROW_OFF_Q``/``ROW_OFF_KV``, the dropout seed and
    offset1 pointers, offset2 (Int64), the keep threshold (Int32) and the scale (Float32)
    (read only by a ``has_dropout`` build), then the stream. The kernel itself takes the
    same list without ``batch_size``.
    """

    if get_rocm_arch().lower().split(":")[0] != "gfx1250":
        raise ValueError("this forward kernel requires the concrete gfx1250 target")

    # Q is the B operand of every QK WMMA. Held in registers for the whole KV loop
    # it costs head_dim / 2 VGPRs per lane; above 128 that and the O accumulators
    # fill the register file, so wider heads re-read it per K-step instead.
    # An additive f32 bias, broadcast by strides, added to the scaled scores
    # before the mask. Baked: it is per-score work in the inner loop, and its
    # per-tile values (16 VGPRs) tip a register-resident Q past the file at 128.
    HAS_BIAS = bool(has_bias)
    # The bias in the query's dtype rather than f32 (bias_query_dtype): read as such and
    # widened to f32 as it is added.
    BIAS_Q = bool(bias_query_dtype)
    # An attention sink (has_sink): a per-head logit, f32 or 16-bit in either dtype
    # (modifications 31, 33), that joins every row's softmax as a key with no value.
    HAS_SINK = bool(has_sink)
    # Dropout (has_dropout, modification 27): a Philox draw per score, so baked.
    HAS_DROPOUT = bool(has_dropout)
    PHILOX = Philox(width=32)
    # Runtime widths are multiples of eight. Both Q and K must mask their tails:
    # multiplying a zero by a NaN loaded from a neighbouring row is still NaN.
    GENERIC_D = bool(generic_head_dim)
    GENERIC_V = GENERIC_D and head_dim_v is None
    # Independent runtime widths share one ABI slot: low 16 bits Q/K, high 16 bits V.
    V_MASK = bool(v_mask)
    assert not V_MASK or GENERIC_V, "a runtime V width cannot also be baked"
    # Head-dim pairs (hd_pair): two waves share each 16 query rows. Each computes
    # QK^T over its half of head_dim, the halves are summed through LDS, and each
    # accumulates half of O's columns -- so QK^T is computed once rather than once
    # per output-column workgroup, and each wave holds half of Q.
    # A pair re-reads its half of Q per K-step: held, it and the exchange push the
    # half-width O accumulators into spills.
    HD_PAIR = bool(hd_pair)
    PAIR = 2 if HD_PAIR else 1
    QK_DIM = head_dim // PAIR
    if q_resident is None:
        # At 128 a bias's or a dropout mask's per-tile values tip a resident Q past the
        # register file (modifications 14 and 27).
        Q_RESIDENT = not HD_PAIR and (
            head_dim < 128 or (head_dim == 128 and not HAS_BIAS and not HAS_DROPOUT)
        )
    else:
        Q_RESIDENT = bool(q_resident)
    WARP_SIZE = 32
    WMMA_M = 16
    WMMA_N = 16
    WMMA_K = 32
    K_SUB_N = 32
    ROWS_PER_WAVE = WMMA_M

    BLOCK_M = block_m if block_m is not None else 128
    BLOCK_N = block_n if block_n is not None else 32

    assert (
        BLOCK_N % K_SUB_N == 0
    ), f"BLOCK_N ({BLOCK_N}) must be a multiple of K_SUB_N ({K_SUB_N})"
    assert (
        BLOCK_M % ROWS_PER_WAVE == 0
    ), f"BLOCK_M ({BLOCK_M}) must be a multiple of {ROWS_PER_WAVE}"

    N_SUB_TILES = BLOCK_N // K_SUB_N
    NUM_S_ACCS = N_SUB_TILES * 2
    NUM_S_VALS = NUM_S_ACCS * 8

    NUM_WAVES = BLOCK_M // ROWS_PER_WAVE * PAIR
    if flat_work_group_size is None:
        flat_work_group_size = NUM_WAVES * WARP_SIZE
    BLOCK_SIZE = flat_work_group_size
    assert BLOCK_SIZE == NUM_WAVES * WARP_SIZE
    assert 0 < BLOCK_SIZE <= 1024

    BLOCK_N_OUT = BLOCK_N

    NUM_PREFETCH_K = 1
    NUM_PREFETCH_V = 1

    K_STEP_QK = WMMA_K
    K_STEPS_QK = head_dim // K_STEP_QK
    # The K-steps one wave computes: all of them, or its half with hd_pair.
    K_STEPS_QK_WAVE = K_STEPS_QK // PAIR

    # V and O are head_dim_v wide (MLA: narrower than Q and K); everything on the PV
    # side -- the output chunks, their split across workgroups and waves, the store --
    # is sized by it, the QK side by head_dim.
    HEAD_DIM_V = head_dim if head_dim_v is None else int(head_dim_v)
    MLA = HEAD_DIM_V != head_dim
    assert 16 <= HEAD_DIM_V <= head_dim and HEAD_DIM_V % 16 == 0
    D_CHUNK = WMMA_N
    D_CHUNKS = HEAD_DIM_V // D_CHUNK
    # The output columns may be split across workgroups: each computes the whole
    # of QK^T and the softmax but only DV_TILE columns of O, so it holds O_CHUNKS
    # accumulators instead of D_CHUNKS, and the grid grows by DV_SPLIT. Above 128
    # that, with Q re-read per K-step, is what fits the register file. hd_pair
    # halves each wave's columns again, inside the workgroup.
    if dv_split is None:
        DV_SPLIT = 2 if HEAD_DIM_V > 128 and not HD_PAIR else 1
    else:
        DV_SPLIT = int(dv_split)
    assert D_CHUNKS % (DV_SPLIT * PAIR) == 0
    assert K_STEPS_QK % PAIR == 0
    O_CHUNKS = D_CHUNKS // (DV_SPLIT * PAIR)
    DV_TILE = O_CHUNKS * D_CHUNK

    PV_K_STEP = WMMA_K
    PV_K_STEPS = K_SUB_N // PV_K_STEP

    assert BLOCK_M % NUM_WAVES == 0
    F32_WMMA = bool(fp32_wmma)
    assert head_dim % 32 == 0 or (F32_WMMA and head_dim == 16)
    assert head_dim >= 64 or F32_WMMA
    assert dtype_str in ("f16", "bf16", "f32")
    # Keep the VALU route for masks: PV cannot ignore a masked NaN per row
    # when the same V fragment also serves other rows in that instruction.
    F32 = dtype_str == "f32"
    assert not F32 or not (
        HD_PAIR or MLA or HAS_SINK or BIAS_Q
    ), "an f32 build has no head-dim pairs, V head_dim of its own, sink or 16-bit bias"
    assert not F32_WMMA or (
        F32
        and not causal
        and not HAS_BIAS
        and not HAS_DROPOUT
        and (
            (not GENERIC_D and head_dim in (16, 32, 64, 128))
            or (direct_odd and V_MASK and head_dim == 256)
        )
    )
    if F32:
        Q_RESIDENT = False
    # The wide VALU schedule cannot carry full K/V tiles in registers. Only
    # the dense, no-bias/no-dropout 512-capacity cohort uses this schedule.
    WIDE_F32 = F32 and head_dim == 512
    if WIDE_F32:
        assert GENERIC_D and V_MASK and not (HAS_BIAS or HAS_DROPOUT)
        assert BLOCK_M == 32 and BLOCK_N == 32 and DV_SPLIT == 8

    HEAD_DIM = head_dim
    # gfx1250 contracts 32 values: two interleaved v8 groups per lane.
    WMMA_AB = 16
    CAUSAL = causal
    # P (the softmax numerators, f32) is narrowed to bf16 for the second product.
    # Round-to-nearest is the default; truncation is an explicit build knob.
    BF16_TRUNCATE_P = bool(truncate_p)

    _NUMERIC_MAP = {
        "f16": fx.Float16,
        "bf16": fx.BFloat16,
        "f32": fx.Float32,
    }
    elem_numeric_cls = _NUMERIC_MAP[dtype_str]
    ELEM_BYTES = 4 if F32 else 2

    # Keep legacy LDS padding unchanged; the wide schedule uses an
    # unpadded K tile and stores only its output-column tile of V.
    LDS_PAD = 4
    if F32 and 2 * BLOCK_N * (HEAD_DIM + LDS_PAD) * ELEM_BYTES > 65536:
        LDS_PAD = 0
    transport_width = (HEAD_DIM, HEAD_DIM_V)
    if wide_transport and (
        transport_width not in ((64, 64), (192, 128), (256, 256))
        or dtype_str not in ("bf16", "f16")
        or (HEAD_DIM == 256 and dtype_str != "bf16")
        or BLOCK_N != 32
        or not causal
        or has_bias
        or has_sink
        or has_dropout
        or direct_odd
    ):
        raise ValueError("wide transport requires a qualified causal 16-bit tile")
    TDM_WAVES = min(NUM_WAVES, 4)
    K_STRIDE = HEAD_DIM + (8 if wide_transport else LDS_PAD)
    V_STRIDE = DV_TILE if WIDE_F32 else HEAD_DIM + (16 if wide_transport else LDS_PAD)

    VEC_WIDTH = 16
    THREADS_PER_ROW_LOAD = HEAD_DIM // VEC_WIDTH
    ROWS_PER_BATCH_LOAD = BLOCK_SIZE // THREADS_PER_ROW_LOAD
    assert ROWS_PER_BATCH_LOAD > 0, "tile needs enough threads for one cooperative row"

    if ROWS_PER_BATCH_LOAD >= BLOCK_N:
        NUM_BATCHES_KV = 1
        KV_NEEDS_GUARD = ROWS_PER_BATCH_LOAD > BLOCK_N
        KV_TAIL_GUARD = False
    else:
        # Enough passes to cover the tile. When the passes overrun it (a head_dim
        # whose rows do not tile the block's threads, e.g. 160), the last pass
        # stores only the rows inside it.
        NUM_BATCHES_KV = -(-BLOCK_N // ROWS_PER_BATCH_LOAD)
        KV_NEEDS_GUARD = False
        KV_TAIL_GUARD = NUM_BATCHES_KV * ROWS_PER_BATCH_LOAD > BLOCK_N

    # Buffer loads cap at dwordx4, so K and V rows are fetched in 16-byte pieces: 8
    # elements, or 4 in f32.
    KV_PIECE = 16 // ELEM_BYTES
    KV_SUBVECS = VEC_WIDTH // KV_PIECE
    if WIDE_F32:
        assert HEAD_DIM % VEC_WIDTH == 0 and DV_TILE % VEC_WIDTH == 0
        for width in (HEAD_DIM, DV_TILE):
            assert BLOCK_SIZE % (width // VEC_WIDTH) == 0
            assert BLOCK_N % (BLOCK_SIZE // (width // VEC_WIDTH)) == 0
    NUM_V_VECS = NUM_BATCHES_KV * KV_SUBVECS

    assert not HD_PAIR or QK_DIM % WMMA_K == 0
    LDS_K_TILE_SIZE = BLOCK_N * K_STRIDE
    LDS_V_TILE_SIZE = BLOCK_N * V_STRIDE
    LDS_K_TOTAL_SIZE = NUM_PREFETCH_K * LDS_K_TILE_SIZE
    LDS_V_BASE = LDS_K_TOTAL_SIZE
    LDS_V_TOTAL_SIZE = NUM_PREFETCH_V * LDS_V_TILE_SIZE
    LDS_KV_TOTAL_SIZE = LDS_K_TOTAL_SIZE + LDS_V_TOTAL_SIZE

    # hd_pair: each lane's partial scores, NUM_S_VALS f32 per lane per wave, laid
    # out as 4-wide pieces lane-contiguous so a wave's stores and its partner's
    # loads are conflict-free.
    LDS_XS_SIZE = NUM_WAVES * WARP_SIZE * NUM_S_VALS

    assert (
        LDS_KV_TOTAL_SIZE * ELEM_BYTES + (LDS_XS_SIZE * 4 if HD_PAIR else 0) <= 327680
    ), "attention tile exceeds gfx1250 workgroup LDS"

    if HD_PAIR:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[elem_numeric_cls, LDS_KV_TOTAL_SIZE, 16]
            xs: fx.Array[fx.Float32, LDS_XS_SIZE, 16]

    else:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[elem_numeric_cls, LDS_KV_TOTAL_SIZE, 16]

    @flyc.kernel(
        name=QUERY_TILE_BIAS_SYMBOL if HAS_BIAS else None,
        known_block_size=[BLOCK_SIZE, 1, 1],
    )
    def flash_attn_func_gfx1250_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
        num_heads: fx.Int32,
        kv_group: fx.Int32,
        right_bound: fx.Int32,
        left_bound: fx.Int32,
        align_br: fx.Int32,
        flags: fx.Int32,
        scale: fx.Float32,
        q_sb: fx.Int64,
        q_ss: fx.Int64,
        q_sh: fx.Int64,
        k_sb: fx.Int64,
        k_ss: fx.Int64,
        k_sh: fx.Int64,
        v_sb: fx.Int64,
        v_ss: fx.Int64,
        v_sh: fx.Int64,
        o_sb: fx.Int64,
        o_ss: fx.Int64,
        o_sh: fx.Int64,
        lse_sb: fx.Int64,
        lse_ss: fx.Int64,
        lse_sh: fx.Int64,
        BIAS: fx.Pointer,
        bias_sb: fx.Int64,
        bias_sh: fx.Int64,
        bias_sq: fx.Int64,
        bias_skv: fx.Int64,
        head_dim_rt: fx.Int32,
        v_group: fx.Int32,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        SEQLEN_Q: fx.Pointer,
        SEQLEN_KV: fx.Pointer,
        ROW_OFF_Q: fx.Pointer,
        ROW_OFF_K: fx.Pointer,
        DROPOUT_SEED: fx.Pointer,
        DROPOUT_OFFSET1: fx.Pointer,
        dropout_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        ROW_OFF_V: fx.Pointer,
        ROW_OFF_O: fx.Pointer,
        ROW_OFF_LSE: fx.Pointer,
        mul_q: fx.Int64,
        mul_k: fx.Int64,
        mul_v: fx.Int64,
        mul_o: fx.Int64,
        mul_lse: fx.Int64,
    ):
        elem_dtype = elem_numeric_cls

        def _fadd(a, b):
            return a + b

        def _fsub(a, b):
            return a - b

        def _fmul(a, b):
            return a * b

        def _fmax(a, b):
            return fx.Float32(a).maximumf(fx.Float32(b))

        def _as_elem_ptr(ptr):
            return fx.recast_iter(
                fx.PointerType.get(elem_dtype.ir_type, ptr.address_space),
                ptr,
            )

        q_elem_ptr = _as_elem_ptr(Q)
        k_elem_ptr = _as_elem_ptr(K)
        v_elem_ptr = _as_elem_ptr(V)
        o_elem_ptr = _as_elem_ptr(O)

        def _bounds_checked_buf_ptr(ptr, num_records_bytes):
            # The 0.5 factory lowers make.buffer.rsrc for the concrete CDNA5
            # descriptor layout. Legacy RDNA OOB_SELECT flags are not valid here.
            return fx.rocdl.make_buffer_ptr(
                ptr, num_records_bytes=fx.Int64(num_records_bytes)
            )

        if const_expr(not F32):
            wmma_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(WMMA_M, WMMA_N, WMMA_K, elem_dtype, fx.Float32)
            )

        def wmma_acc(a_v16, b_v16, c_v8):
            # Actual gfx1250 16x16x32 ABI: v16 A/B, v8 f32 C/D.
            a_frag = fx.make_rmem_tensor(WMMA_AB, elem_dtype)
            b_frag = fx.make_rmem_tensor(WMMA_AB, elem_dtype)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(Vec(a_v16))
            b_frag.store(Vec(b_v16))
            c_frag.store(Vec(c_v8))
            fx.gemm(wmma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        if const_expr(F32_WMMA):
            f32_atom = fx.make_mma_atom(
                fx.rocdl.WMMA(WMMA_M, WMMA_N, 4, fx.Float32, fx.Float32)
            )

        def f32_wmma_acc(a, b, c):
            a_frag = fx.make_rmem_tensor(2, fx.Float32)
            b_frag = fx.make_rmem_tensor(2, fx.Float32)
            c_frag = fx.make_rmem_tensor(8, fx.Float32)
            a_frag.store(a)
            b_frag.store(b)
            c_frag.store(Vec(c))
            fx.gemm(f32_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        seq_q_v = fx.Int64(seq_len_q)
        seq_kv_v = fx.Int64(seq_len_kv)
        num_heads_v = fx.Int64(num_heads)
        kv_group_v = fx.Int64(kv_group)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_kv = lds.kv.ptr

        def lds_view(offset, width):
            return fx.make_view(
                lds_kv + fx.Int32(offset),
                fx.make_layout(width, 1),
            )

        def lds_load(offset, width=1):
            return lds_view(offset, width).load()

        def lds_store(offset, value):
            lds_view(offset, value.numel).store(value)

        block_id = fx.Int64(gpu.block_idx.x)
        tid = fx.Int64(gpu.thread_idx.x)

        wave_id = tid // WARP_SIZE
        lane = tid % WARP_SIZE
        lane16 = lane % 16
        klane = lane // 16

        if const_expr(HD_PAIR):
            # Partners are adjacent waves: pair_idx picks the head-dim half. Read
            # from the first lane, so it and every column offset it feeds are
            # known wave-uniform and stay scalar.
            pair_idx = fx.Int64(
                fx.Int32(
                    fx.rocdl.readfirstlane(
                        fx.Int32.ir_type, fx.Int32(wave_id % PAIR).ir_value()
                    )
                )
            )
            wave_q_offset = (wave_id // PAIR) * ROWS_PER_WAVE
            qk_col_base = pair_idx * QK_DIM
            lds_xs = lds.xs.ptr
        else:
            wave_q_offset = wave_id * ROWS_PER_WAVE

        # Output-column tile innermost: the workgroups sharing a Q tile run back to
        # back and share its K/V reads in L2.
        dv_idx = block_id % DV_SPLIT
        if const_expr(HD_PAIR):
            dv_col_base = (dv_idx * PAIR + pair_idx) * DV_TILE
        else:
            dv_col_base = dv_idx * DV_TILE
        block_rest = block_id // DV_SPLIT
        head_idx = block_rest % num_heads_v
        batch_q_tile_id = block_rest // num_heads_v
        num_q_tiles = (seq_q_v + BLOCK_M - 1) // BLOCK_M
        _q_tile_linear = batch_q_tile_id % num_q_tiles
        if const_expr(CAUSAL):
            # Dispatch longer causal tiles first.
            q_tile_idx = num_q_tiles - fx.Int64(1) - _q_tile_linear
        else:
            q_tile_idx = _q_tile_linear
        batch_idx = batch_q_tile_id // num_q_tiles
        # Modification 26: this batch's lengths, or the launch's when the pointers are
        # null. Everything past the grid reads these; the grid and a bias's extents keep
        # the launch's (the longest sequence). Modification 29: packed (THD), the batch's
        # rows start at its table entry (row_q / row_kv, the batch index when dense) and
        # it owns slot_q query rows (the launch's when not packed).
        seq_q_max = seq_q_v
        seq_kv_max = seq_kv_v
        seq_q_b_i32, seq_kv_b_i32, slot_q_i32, row_q, row_k, row_v, row_o, row_lse = (
            load_sequence(
                flags,
                batch_idx,
                (seq_len_q, seq_len_kv),
                (SEQLEN_Q, SEQLEN_KV),
                (ROW_OFF_Q, ROW_OFF_K, ROW_OFF_V, ROW_OFF_O, ROW_OFF_LSE),
                (mul_q, mul_k, mul_v, mul_o, mul_lse),
                (q_ss, k_ss),
            )
        )
        seq_q_v = fx.Int64(seq_q_b_i32)
        seq_kv_v = fx.Int64(seq_kv_b_i32)
        kv_head_idx = head_idx // kv_group_v
        v_head_idx = head_idx // fx.Int64(v_group)
        q_start = q_tile_idx * BLOCK_M

        load_row_in_batch = tid // THREADS_PER_ROW_LOAD
        load_lane_in_row = tid % THREADS_PER_ROW_LOAD
        load_col_base = load_lane_in_row * VEC_WIDTH

        q_base = row_q * mul_q + head_idx * q_sh
        o_base = row_o * mul_o + head_idx * o_sh

        # Baked V does not use the runtime widths, even on a generic Q/K object.
        if const_expr(V_MASK):
            hd_qk_rt = fx.Int32(head_dim_rt) & fx.Int32(0xFFFF)
            hd_v_rt = fx.Int32(head_dim_rt).shrui(fx.Int32(16))
        else:
            hd_qk_rt = head_dim_rt
            hd_v_rt = head_dim_rt

        def q_idx(token_idx, col):
            return q_base + token_idx * q_ss + col

        def o_idx(token_idx, col):
            return o_base + token_idx * o_ss + col

        # K and V are each read through a buffer descriptor scoped to one
        # (batch, kv head) slice, so a row at or past seq_len_kv -- including a
        # tail prefetch -- reads zero instead of a neighbouring head or past the
        # allocation. The slice must fit the descriptor's 32-bit num_records.
        def _kv_buf_ptr(elem_ptr, row, mul, ss, sh, slice_head, row_elems, rt_width):
            slice_base = row * mul + slice_head * sh
            if const_expr(direct_odd):
                return fx.add_offset(elem_ptr, fx.Int64(slice_base))
            # A batch with no key still gets one row's extent: its scores are all
            # masked, and the extent must not go negative.
            _last_row = fx.Int64(
                (seq_kv_v > fx.Int64(0)).select(seq_kv_v - fx.Int64(1), fx.Int64(0))
            )
            if const_expr(GENERIC_D):
                slice_elems = _last_row * ss + fx.Int64(rt_width)
            else:
                slice_elems = _last_row * ss + fx.Int64(row_elems)
            return _bounds_checked_buf_ptr(
                fx.add_offset(elem_ptr, fx.Int64(slice_base)),
                fx.Int64(slice_elems) * fx.Int64(ELEM_BYTES),
            )

        k_buf_ptr = _kv_buf_ptr(
            k_elem_ptr, row_k, mul_k, k_ss, k_sh, kv_head_idx, HEAD_DIM, hd_qk_rt
        )

        def k_idx(token_idx, col):
            return token_idx * k_ss + col

        # V's descriptor spans only the keys some live row of this block sees
        # (modification 36): it is set up with the mask below, v_first its first key.
        def v_idx(token_idx, col):
            return (token_idx - v_first) * v_ss + col

        def _load_global_half_vec(elem_ptr, base_idx, width):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(width, 1),
            )
            return Vec(view.load())

        def _store_global_half(elem_ptr, base_idx, val):
            view = fx.make_view(
                fx.add_offset(elem_ptr, fx.Int64(base_idx)),
                fx.make_layout(val.numel, 1),
            )
            view.store(Vec(val))

        def _load_odd_vec(elem_ptr, base_idx, first_col, width, live_width):
            index = fx.Int64(base_idx)
            result = Vec.filled(width, 0.0, elem_dtype)
            if fx.Int64(first_col) + fx.Int64(width) <= fx.Int64(live_width):
                if const_expr(F32):
                    result = _load_global_half_vec(elem_ptr, index, width)
                else:
                    # For a shifted halfword vector, read the previous aligned
                    # dword and load the final halfword separately.
                    shift = (
                        fx.Int64(fx.ptrtoint(elem_ptr)).shrui(fx.Int64(1)) + index
                    ) & fx.Int64(1)
                    aligned = fx.add_offset(elem_ptr, index - shift)
                    word_ptr = fx.recast_iter(
                        fx.PointerType.get(
                            fx.Int32.ir_type, elem_ptr.address_space, alignment=4
                        ),
                        aligned,
                    )
                    words = Vec(
                        fx.ptr_load(word_ptr, Vec.make_type(width // 2, fx.Int32))
                    )
                    if shift != fx.Int64(0):
                        last = fx.ptr_load(
                            fx.add_offset(elem_ptr, index + fx.Int64(width - 1)),
                            elem_dtype,
                        )
                        suffix = last.bitcast(fx.Int16).to(fx.Int32)
                        words = Vec.from_elements(
                            [
                                fx.Int32(words[j]).shrui(fx.Int32(16))
                                | (
                                    fx.Int32(
                                        words[j + 1] if j + 1 < width // 2 else suffix
                                    )
                                    << fx.Int32(16)
                                )
                                for j in range_constexpr(width // 2)
                            ],
                            fx.Int32,
                        )
                    result = words.bitcast(elem_dtype)
            else:
                values = []
                for j in range_constexpr(width):
                    value = elem_dtype(0.0)
                    if first_col + fx.Int64(j) < fx.Int64(live_width):
                        value = fx.ptr_load(
                            fx.add_offset(elem_ptr, index + fx.Int64(j)), elem_dtype
                        )
                    values.append(value)
                result = Vec.from_elements(values, elem_dtype)
            return result

        def _store_odd_vec(elem_ptr, base_idx, first_col, val, live_width):
            for j in range_constexpr(8):
                if first_col + fx.Int64(j) < fx.Int64(live_width):
                    fx.ptr_store(
                        val[j],
                        fx.add_offset(elem_ptr, fx.Int64(base_idx) + fx.Int64(j)),
                    )

        def _bitcast_i32(value):
            return fx.Float32(value).bitcast(fx.Int32)

        def _pack_bf16_pair(lo, hi, shift, mask):
            lo_i32 = _bitcast_i32(lo)
            hi_i32 = _bitcast_i32(hi)
            return (hi_i32 & mask) | lo_i32.shrui(shift)

        def bf16_trunc_pack(f32_vals):
            """Pack f32 values into bf16 via bitwise truncation (upper 16 bits)."""
            _c16 = fx.Int32(16)
            _cmask = fx.Int32(0xFFFF0000)
            pairs = []
            for j in range_constexpr(len(f32_vals) // 2):
                pairs.append(
                    _pack_bf16_pair(f32_vals[j * 2], f32_vals[j * 2 + 1], _c16, _cmask)
                )
            return Vec.from_elements(pairs, fx.Int32).bitcast(elem_dtype)

        def to_elem_vec(f32_vals):
            if const_expr(dtype_str == "bf16" and BF16_TRUNCATE_P):
                return bf16_trunc_pack(f32_vals)
            elem_list = []
            for j in range_constexpr(len(f32_vals)):
                elem_list.append(fx.Float32(f32_vals[j]).to(elem_dtype))
            return Vec.from_elements(elem_list, elem_dtype)

        def k_buf_base(buf_id):
            if const_expr(isinstance(buf_id, int)):
                return fx.Int64(buf_id * LDS_K_TILE_SIZE)
            return buf_id * fx.Int64(LDS_K_TILE_SIZE)

        def v_buf_base(buf_id):
            return fx.Int64(LDS_V_BASE + buf_id * LDS_V_TILE_SIZE)

        # Clamp surplus loader rows; their LDS stores are discarded.
        load_row_kv = load_row_in_batch
        if const_expr(KV_NEEDS_GUARD):
            row_cap = fx.Int64(BLOCK_N - 1)
            load_row_kv = fx.Int64(
                (load_row_in_batch < row_cap).select(load_row_in_batch, row_cap)
            )

        def coop_load_kv_global(
            buf_ptr, idx_fn, tile_start, rt_width, first_row, last_row
        ):
            tile_start = fx.Int64(tile_start)
            vecs = []
            for batch in range_constexpr(NUM_BATCHES_KV):
                row_offset = batch * ROWS_PER_BATCH_LOAD
                row_idx = tile_start + load_row_kv + row_offset
                for sv in range_constexpr(KV_SUBVECS):
                    col = load_col_base + fx.Int64(sv * KV_PIECE)
                    valid = (
                        (row_idx >= fx.Int64(first_row))
                        & (row_idx < fx.Int64(last_row))
                        & (col < fx.Int64(rt_width))
                    )
                    # Do not form a 32-bit buffer access for a speculative row:
                    # a far-strided prefetch can wrap back into the live slice.
                    raw = Vec.filled(KV_PIECE, 0.0, elem_dtype)
                    if valid:
                        if const_expr(direct_odd):
                            raw = _load_odd_vec(
                                buf_ptr, idx_fn(row_idx, col), col, KV_PIECE, rt_width
                            )
                        else:
                            raw = _load_global_half_vec(
                                buf_ptr, idx_fn(row_idx, col), KV_PIECE
                            )
                    vecs.append(raw)
            return vecs

        def _store_row_major(base, stride, lds_row, col_extra, vec):
            lds_idx = base + lds_row * stride + load_col_base + col_extra
            fx.ptr_store(Vec(vec), lds_kv + fx.Int32(lds_idx))

        def coop_store_kv_lds(vecs, base, stride):
            for batch in range_constexpr(NUM_BATCHES_KV):
                row_offset = batch * ROWS_PER_BATCH_LOAD
                if const_expr(KV_NEEDS_GUARD):
                    row_valid = load_row_in_batch < fx.Int64(BLOCK_N)
                    if row_valid:
                        lds_row = load_row_in_batch + row_offset
                        for sv in range_constexpr(KV_SUBVECS):
                            _store_row_major(
                                base,
                                stride,
                                lds_row,
                                sv * KV_PIECE,
                                vecs[batch * KV_SUBVECS + sv],
                            )
                elif const_expr(KV_TAIL_GUARD and batch == NUM_BATCHES_KV - 1):
                    lds_row = load_row_in_batch + row_offset
                    if lds_row < fx.Int64(BLOCK_N):
                        for sv in range_constexpr(KV_SUBVECS):
                            _store_row_major(
                                base,
                                stride,
                                lds_row,
                                sv * KV_PIECE,
                                vecs[batch * KV_SUBVECS + sv],
                            )
                else:
                    lds_row = load_row_in_batch + row_offset
                    for sv in range_constexpr(KV_SUBVECS):
                        _store_row_major(
                            base,
                            stride,
                            lds_row,
                            sv * KV_PIECE,
                            vecs[batch * KV_SUBVECS + sv],
                        )

        def coop_load_k(tile_start, buf_id=0):
            width = hd_qk_rt if const_expr(GENERIC_D) else HEAD_DIM
            vecs = coop_load_kv_global(k_buf_ptr, k_idx, tile_start, width, 0, seq_kv_v)
            coop_store_kv_lds(vecs, k_buf_base(buf_id), K_STRIDE)

        def coop_load_v_global(tile_start):
            width = hd_v_rt if const_expr(GENERIC_V) else HEAD_DIM_V
            return coop_load_kv_global(
                v_buf_ptr, v_idx, tile_start, width, v_first, v_end
            )

        def coop_store_v_lds(vecs, buf_id=0):
            coop_store_kv_lds(vecs, v_buf_base(buf_id), V_STRIDE)

        def stream_kv_to_lds(
            buf_ptr,
            idx_fn,
            tile_start,
            rt_width,
            first_row,
            last_row,
            col_origin,
            tile_width,
            lds_base,
            lds_stride,
        ):
            # Wide FP32 only. A thread loads and immediately stores its part
            # of each row, keeping no register tile or loop-carried V payload.
            threads_per_row = tile_width // VEC_WIDTH
            rows_per_step = BLOCK_SIZE // threads_per_row
            local_col = (tid % threads_per_row) * VEC_WIDTH
            for row_start in range(
                fx.Int32(0), fx.Int32(BLOCK_N), fx.Int32(rows_per_step)
            ):
                row = fx.Int64(row_start) + tid // threads_per_row
                key = fx.Int64(tile_start) + row
                for piece in range_constexpr(KV_SUBVECS):
                    col = local_col + fx.Int64(piece * KV_PIECE)
                    src_col = fx.Int64(col_origin) + col
                    raw = Vec.filled(KV_PIECE, 0.0, elem_dtype)
                    valid = (
                        (key >= fx.Int64(first_row))
                        & (key < fx.Int64(last_row))
                        & (src_col < fx.Int64(rt_width))
                    )
                    if valid:
                        raw = _load_global_half_vec(
                            buf_ptr, idx_fn(key, src_col), KV_PIECE
                        )
                    _store = lds_base + row * lds_stride + col
                    fx.ptr_store(Vec(raw), lds_kv + fx.Int32(_store))

        q_row = q_start + wave_q_offset + lane16
        q_row_i32 = fx.Int32(q_row)

        q_in_bounds = q_row < seq_q_v
        # Q's loads are bounded by the rows the batch owns, not its length: a row past the
        # batch's length is still inside Q and its values are never stored (modification
        # 26). Dense or padded that is the launch's length; packed, the batch's slot, so
        # no load reaches the next sequence or past the last (modification 29); an empty
        # packed sequence's row 0 is the tensor's token 0 (modification 38).
        q_load_ok = q_row < fx.Int64(slot_q_i32)
        q_row_safe = fx.Int64(q_load_ok.select(q_row, fx.Int64(0)))

        # The mask, in the reference's terms (CpuFpReferenceSdpa isMasked): kv is
        # masked when kv > q + align + right_bound (the causal variant only) or
        # kv < q + align - left_bound (left_bound >= 0). align is the diagonal's
        # offset: 0 top-left, seq_len_kv - seq_len_q bottom-right. Computed here
        # from the lengths rather than passed in, so per-batch lengths can later
        # move the diagonal without another change to the argument list.
        seq_kv_i32 = seq_kv_b_i32
        align_i32 = fx.Int32(
            (fx.Int32(align_br) != fx.Int32(0)).select(
                seq_kv_i32 - seq_q_b_i32, fx.Int32(0)
            )
        )
        causal_offset_i32 = align_i32 + fx.Int32(right_bound)
        window_lo_i32 = fx.Int32(
            (fx.Int32(left_bound) >= fx.Int32(0)).select(
                align_i32 - fx.Int32(left_bound), fx.Int32(_NO_WINDOW)
            )
        )
        # Last kv column a query row of this lane may attend to.
        q_kv_limit_i32 = q_row_i32 + causal_offset_i32
        # First kv column it may attend to: a sliding window's lower edge. Far
        # below zero when there is no window, so it never masks.
        q_kv_first_i32 = q_row_i32 + window_lo_i32
        # The row attends to kv in [first, end): end is the kv tail, and for the
        # causal variant also one past its diagonal limit. Held as one unsigned
        # span so each score is masked by a single compare: kv - first wraps to
        # a huge unsigned value below the window, and lands at or past the span
        # beyond its end.
        if const_expr(CAUSAL):
            _q_kv_end_i32 = q_kv_limit_i32 + fx.Int32(1)
            q_kv_end_i32 = fx.Int32(
                (_q_kv_end_i32 < seq_kv_i32).select(_q_kv_end_i32, seq_kv_i32)
            )
        else:
            q_kv_end_i32 = seq_kv_i32
        # A row whose window starts past its end (top-left, seq_len_q > seq_len_kv
        # + left_bound) sees no key: its span is 0, not a wrapped difference that
        # would keep every key (modification 22).
        _q_kv_span_i32 = q_kv_end_i32 - q_kv_first_i32
        q_kv_span_u32 = fx.Uint32(
            (_q_kv_span_i32 > fx.Int32(0)).select(_q_kv_span_i32, fx.Int32(0))
        )

        # V's slice holds only the keys some live row of this block sees
        # (modification 36): [v_first, v_end), from the first row's window edge to
        # the last live row's diagonal (the key tail without the causal variant).
        # Every row's window is one interval sliding with the row, so that is their
        # union, and a key outside it is one no row of the block sees: V reads zero
        # there, and its P of 0 meets a 0 rather than NaN or infinity. An empty union
        # is an empty slice. All scalar: the index below shifts by v_first.
        _v_first_raw = fx.Int64(q_start) + fx.Int64(window_lo_i32)
        v_first = fx.Int64(
            (_v_first_raw > fx.Int64(0)).select(_v_first_raw, fx.Int64(0))
        )
        if const_expr(CAUSAL):
            _live_q_end = fx.Int64(
                (q_start + fx.Int64(BLOCK_M) < seq_q_v).select(
                    q_start + fx.Int64(BLOCK_M), seq_q_v
                )
            )
            _v_end_raw = _live_q_end + fx.Int64(causal_offset_i32)
            v_end = fx.Int64((_v_end_raw < seq_kv_v).select(_v_end_raw, seq_kv_v))
        else:
            v_end = seq_kv_v
        if const_expr(GENERIC_V):
            _v_width = fx.Int64(hd_v_rt)
        else:
            _v_width = fx.Int64(HEAD_DIM_V)
        _v_elems = (v_end - v_first - fx.Int64(1)) * v_ss + _v_width
        v_slice = fx.add_offset(
            v_elem_ptr, fx.Int64(row_v * mul_v + v_head_idx * v_sh + v_first * v_ss)
        )
        if const_expr(direct_odd):
            v_buf_ptr = v_slice
        else:
            v_buf_ptr = _bounds_checked_buf_ptr(
                v_slice,
                fx.Int64((v_end > v_first).select(_v_elems, fx.Int64(0)))
                * fx.Int64(ELEM_BYTES),
            )

        # First KV column fully masked for this wave.
        wave_kv_limit_i32 = (
            fx.Int32(q_start + wave_q_offset + fx.Int64(ROWS_PER_WAVE))
            + causal_offset_i32
        )
        # A wave whose 16 rows all lie past seq_len_q -- 7 of 8 waves in a decode
        # step -- still takes part in the cooperative loads and barriers, but skips
        # the matrix work.
        wave_has_rows = (q_start + wave_q_offset) < seq_q_v

        # B operand of S^T = K @ Q^T: lane l carries query row l%16,
        # with eight K values at 8*(l//16), then eight more at 16+8*(l//16).

        def qk_col(offset):
            # Head-dim column `offset` of this wave's QK^T share.
            if const_expr(HD_PAIR):
                return qk_col_base + fx.Int64(offset)
            return fx.Int64(offset)

        def load_q_pack(ks):
            groups = []
            for group in range_constexpr(2):
                col = qk_col(ks * K_STEP_QK + group * 16) + klane * 8
                col_ok = q_load_ok
                if const_expr(GENERIC_D):
                    col_ok = col_ok & (col < fx.Int64(hd_qk_rt))
                safe = col_ok.select(col, fx.Int64(0))
                if const_expr(direct_odd):
                    raw = _load_odd_vec(
                        q_elem_ptr, q_idx(q_row_safe, safe), safe, 8, hd_qk_rt
                    )
                else:
                    raw = _load_global_half_vec(q_elem_ptr, q_idx(q_row_safe, safe), 8)
                groups.append(col_ok.select(raw, Vec.filled(8, 0.0, elem_dtype)))
            return Vec(groups[0]).shuffle(Vec(groups[1]), list(range(16)))

        # An f32 build multiplies four columns at a time (one 16-byte K read)
        # and prefetches one group of Q through a bounds-checked descriptor.
        # Addressing stays inside the group loop; unrolling it previously kept
        # every group's address live across the KV loop. Since the runtime Q/K
        # width is a multiple of eight, an 8-column block is wholly live or
        # wholly masked. The wide schedule uses an 8-column group to reduce
        # register pressure and stops at the runtime width.
        F32_QCH = 4
        F32_QGROUP = 8 if WIDE_F32 else 16
        if const_expr(F32):
            _q_slot = fx.Int64(slot_q_i32)
            _q_last = fx.Int64(
                (_q_slot > fx.Int64(0)).select(_q_slot - fx.Int64(1), fx.Int64(0))
            )
            _q_row_elems = (
                fx.Int64(hd_qk_rt) if const_expr(GENERIC_D) else fx.Int64(HEAD_DIM)
            )
            q_buf_ptr = _bounds_checked_buf_ptr(
                fx.add_offset(q_elem_ptr, fx.Int64(q_base)),
                (_q_last * q_ss + _q_row_elems) * fx.Int64(ELEM_BYTES),
            )
            q_row_off = q_row_safe * q_ss

        def load_q_f32(group):
            # The pipelined group beyond the final head column contributes zero,
            # without issuing an address that can wrap the byte-offset carrier.
            col0 = fx.Int64(group) * fx.Int64(F32_QGROUP)
            values = []
            for piece in range_constexpr(F32_QGROUP // F32_QCH):
                col = col0 + fx.Int64(piece * F32_QCH)
                raw = Vec.filled(F32_QCH, 0.0, fx.Float32)
                if q_load_ok & (col < _q_row_elems):
                    raw = _load_global_half_vec(q_buf_ptr, q_row_off + col, F32_QCH)
                for j in range_constexpr(F32_QCH):
                    values.append(fx.Float32(raw[j]))
            return values

        def zero_q_f32(group, values):
            col0 = fx.Int64(group) * fx.Int64(F32_QGROUP)
            out = []
            for half in range_constexpr(F32_QGROUP // 8):
                q_ok = q_load_ok
                if const_expr(GENERIC_D):
                    q_ok = q_ok & (col0 + fx.Int64(half * 8) < fx.Int64(hd_qk_rt))
                for j in range_constexpr(8):
                    out.append(fx.Float32(q_ok.select(values[half * 8 + j], c_zero_f)))
            return out

        if const_expr(F32):
            # Each lane owns eight contiguous keys per score fragment.
            f32_kv_own = klane * fx.Int64(8)
            f32_kv_peer = (fx.Int64(1) - klane) * fx.Int64(8)

        def f32_key(acc, r):
            # Key of element r of accumulator acc, past the lane's own offset.
            return acc * 16 + r

        def qk_wmma_f32(k_base):
            scores = [Vec.filled(8, 0.0, fx.Float32) for _ in range(NUM_S_ACCS)]
            for step in range_constexpr(HEAD_DIM // 4):
                col = fx.Int64(4 * step) + klane * fx.Int64(2)
                query = Vec.filled(2, 0.0, fx.Float32)
                if const_expr(direct_odd):
                    if q_load_ok & (col < fx.Int64(hd_qk_rt)):
                        query = _load_odd_vec(
                            q_elem_ptr, q_idx(q_row_safe, col), col, 2, hd_qk_rt
                        )
                else:
                    if q_load_ok:
                        query = _load_global_half_vec(q_buf_ptr, q_row_off + col, 2)
                for acc in range_constexpr(NUM_S_ACCS):
                    key = k_base + (lane16 + fx.Int64(16 * acc)) * K_STRIDE
                    scores[acc] = f32_wmma_acc(
                        Vec(lds_load(key + col, 2)), query, scores[acc]
                    )
            return scores

        def pv_wmma_f32(outs, probs, v_base):
            accum = list(outs)
            for step in range_constexpr(BLOCK_N // 4):
                # For QK's transposed accumulator, each query lane owns eight
                # keys. Move the appropriate pair to each of PV's K=4 halves.
                key = 4 * step
                index = (key // 16) * 8 + key % 8
                owner = (key // 8) % 2
                p = Vec.from_elements(
                    [
                        (klane == fx.Int64(owner)).select(
                            probs[index + j + 2 * owner],
                            reduction_peer(probs[index + j + 2 * (1 - owner)]),
                        )
                        for j in range(2)
                    ],
                    fx.Float32,
                )
                row = v_base + (fx.Int64(key) + klane * fx.Int64(2)) * V_STRIDE
                for dc in range_constexpr(O_CHUNKS):
                    col = dv_col_base + fx.Int64(dc * D_CHUNK) + lane16
                    value = Vec.from_elements(
                        [
                            fx.ptr_load(lds_kv + fx.Int32(row + col)),
                            fx.ptr_load(lds_kv + fx.Int32(row + col + V_STRIDE)),
                        ],
                        fx.Float32,
                    )
                    accum[dc] = f32_wmma_acc(value, p, accum[dc])
            return accum

        def qk_f32(k_base):
            """The scores this lane's WMMA accumulators would hold (modification 34): per
            score, a head_dim-long f32 FMA chain over the Q row and a K row in LDS. Q is
            read one column group ahead."""
            k_lane = k_base + f32_kv_own * fx.Int64(K_STRIDE)
            init = [c_zero_f] * NUM_S_VALS + load_q_f32(0)
            group_results = init
            group_end = fx.Int64(HEAD_DIM // F32_QGROUP)
            if const_expr(WIDE_F32):
                group_end = fx.Int64(hd_qk_rt) // F32_QGROUP
            for group, carried in range(
                fx.Int64(0),
                group_end,
                fx.Int64(1),
                init=init,
            ):
                scores = [carried[i] for i in range_constexpr(NUM_S_VALS)]
                group_i64 = fx.Int64(group)
                q_cur = zero_q_f32(
                    group_i64,
                    [carried[NUM_S_VALS + i] for i in range_constexpr(F32_QGROUP)],
                )
                q_ahead = load_q_f32(group_i64 + fx.Int64(1))
                k_group = k_lane + group_i64 * fx.Int64(F32_QGROUP)
                for sub in range_constexpr(F32_QGROUP // F32_QCH):
                    for acc in range_constexpr(NUM_S_ACCS):
                        for r in range_constexpr(8):
                            k_vec = Vec(
                                lds_load(
                                    k_group
                                    + fx.Int64(
                                        f32_key(acc, r) * K_STRIDE + sub * F32_QCH
                                    ),
                                    F32_QCH,
                                )
                            )
                            s_val = scores[acc * 8 + r]
                            for j in range_constexpr(F32_QCH):
                                s_val = fx.math.fma(
                                    k_vec[j], q_cur[sub * F32_QCH + j], s_val
                                )
                            scores[acc * 8 + r] = s_val
                        # Fenced per 8 keys: left to itself the scheduler issues every K
                        # read of the group at once and holds them past the register file.
                        fx.rocdl.sched_barrier(0)
                group_results = yield scores + q_ahead
            return [
                Vec.from_elements(
                    [group_results[acc * 8 + r] for r in range(8)], fx.Float32
                )
                for acc in range(NUM_S_ACCS)
            ]

        def pv_f32(o_in, probs, v_base, keep_bits):
            """IEEE f32 FMAs over this lane's keys and its xor-16 peer's keys."""
            peer_keep_bits = keep_bits.shuffle_xor(fx.Int32(16), fx.Int32(WARP_SIZE))
            zero_v = Vec.filled(8, 0.0, fx.Float32)
            v_lane = v_base + klane * fx.Int64(8)
            # Wide V's LDS columns are already local to this workgroup's split.
            if const_expr(not WIDE_F32):
                v_lane = v_lane + dv_col_base
            outs = [[Vec(o_in[dc])[j] for j in range(8)] for dc in range(O_CHUNKS)]
            for acc in range_constexpr(NUM_S_ACCS):
                for r in range_constexpr(8):
                    own = fx.Float32(probs[acc * 8 + r])
                    bit = fx.Int32(1 << (acc * 8 + r))
                    for p_val, kv_lane, bits in (
                        (own, f32_kv_own, keep_bits),
                        (reduction_peer(own), f32_kv_peer, peer_keep_bits),
                    ):
                        keep = (bits & bit) != fx.Int32(0)
                        v_row = v_lane + (
                            kv_lane + fx.Int64(f32_key(acc, r))
                        ) * fx.Int64(V_STRIDE)
                        for dc in range_constexpr(O_CHUNKS):
                            v_vec = Vec(lds_load(v_row + fx.Int64(dc * D_CHUNK), 8))
                            # Other query rows can see this key: its LDS value can be
                            # nonfinite even when this row's probability is zero.
                            v_vec = keep.select(v_vec, zero_v)
                            for j in range_constexpr(8):
                                outs[dc][j] = fx.math.fma(v_vec[j], p_val, outs[dc][j])
                        # Fenced per key, as the QK reads.
                        fx.rocdl.sched_barrier(0)
            return [Vec.from_elements(o, fx.Float32) for o in outs]

        q_b_packs = []
        if const_expr(Q_RESIDENT):
            for ks in range_constexpr(K_STEPS_QK_WAVE):
                q_b_packs.append(load_q_pack(ks))

        c_neg_inf = fx.Float32(float("-inf"))
        c_zero_f = fx.Float32(0.0)
        c_one_f = fx.Float32(1.0)
        # Scale before online max for every variant: the max of raw QK is not
        # the max of scaled QK for negative scales, and masked -inf * 0 is NaN.
        c_scale_f = fx.Float32(scale)
        c_sm_scale_log2e = fx.Float32(_LOG2E)
        if const_expr(HAS_BIAS):
            bias_elem_ptr = fx.recast_iter(
                fx.PointerType.get(
                    (elem_dtype if BIAS_Q else fx.Float32).ir_type, BIAS.address_space
                ),
                BIAS,
            )
            # Rebase the descriptor to this workgroup's query tile. Its global
            # origin can exceed the range of a buffer-relative byte offset.
            tile_rows = seq_q_max - q_start
            tile_rows = fx.Int64(
                (tile_rows < fx.Int64(BLOCK_M)).select(tile_rows, fx.Int64(BLOCK_M))
            )
            bias_base = batch_idx * bias_sb + head_idx * bias_sh + q_start * bias_sq
            bias_tile_elems = (
                (tile_rows - fx.Int64(1)) * bias_sq
                + (seq_kv_max - fx.Int64(1)) * bias_skv
                + fx.Int64(1)
            )
            bias_buf_ptr = _bounds_checked_buf_ptr(
                fx.add_offset(bias_elem_ptr, fx.Int64(bias_base)),
                bias_tile_elems * fx.Int64(2 if BIAS_Q else 4),
            )
            # Live relative row/column offsets and their byte sum fit i32
            # under the native candidate's tile-span check.
            bias_row = fx.Int32(wave_q_offset + lane16) * fx.Int32(bias_sq)
        c_zero_v8f32 = Vec.filled(8, 0.0, fx.Float32)
        width_i32 = fx.Int32(WARP_SIZE)
        shuf_16_i32 = fx.Int32(16)

        def reduction_peer(v_f32):
            return fx.Float32(v_f32).shuffle_xor(shuf_16_i32, width_i32)

        if const_expr(CAUSAL):
            _q_end_lim = q_start + BLOCK_M + fx.Int64(causal_offset_i32)
            kv_upper = fx.Int64((_q_end_lim < seq_kv_v).select(_q_end_lim, seq_kv_v))
        else:
            kv_upper = seq_kv_v

        # Tiles wholly below the window's lower edge for every row of this block
        # hold nothing any row attends to; start the loop at the first tile that
        # can. Without a window window_lo_i32 is far negative and this is 0.
        _kv_lo_raw = fx.Int64(q_start) + fx.Int64(window_lo_i32)
        _kv_lo_pos = fx.Int64(
            (_kv_lo_raw > fx.Int64(0)).select(_kv_lo_raw, fx.Int64(0))
        )
        kv_lower = (_kv_lo_pos // BLOCK_N_OUT) * BLOCK_N_OUT

        if const_expr(HAS_DROPOUT):
            # This (batch, query head) plane's first counter and the counters per row
            # (modification 27): the launch's lengths, not the batch's, as AOTriton's
            # Max_seqlen_q/k, so dense, padded and packed storage share one mask.
            _ph_seed = load_u64_or_zero(DROPOUT_SEED)
            _ph_offset = fx.Int64(dropout_offset2) + load_u64_or_zero(DROPOUT_OFFSET1)
            _ph_base, _ph_stride = PHILOX.grid_plane(
                _ph_offset,
                batch_idx * num_heads_v + head_idx,
                seq_len_q,
                seq_len_kv,
            )
            _ph_threshold = fx.Int32(idropout_p)
        # A query tile wholly past this batch's length runs no KV iteration
        # (modification 26); its rows are out of bounds, so nothing is stored.
        kv_upper = fx.Int64((q_start < seq_q_v).select(kv_upper, kv_lower))
        if const_expr(WIDE_F32):
            # This split neither owns an output column nor writes the LSE.
            kv_upper = fx.Int64(
                (dv_col_base < fx.Int64(hd_v_rt)).select(kv_upper, kv_lower)
            )

        # The wide schedule never carries V data in registers across QK.
        # The older non-causal schedule carries prefetched V across iterations.
        PREFETCH_V_ACROSS_ITERS = not CAUSAL and not WIDE_F32

        if const_expr(PREFETCH_V_ACROSS_ITERS):
            _v_vecs_init = coop_load_v_global(kv_lower)

        init_args = [c_neg_inf, c_zero_f]
        for _ in range_constexpr(O_CHUNKS):
            init_args.append(c_zero_v8f32)
        if const_expr(PREFETCH_V_ACROSS_ITERS):
            for vi in range_constexpr(NUM_V_VECS):
                init_args.append(_v_vecs_init[vi])

        loop_results = init_args
        for kv_block_start, inner_iter_args in range(
            kv_lower, kv_upper, fx.Int64(BLOCK_N_OUT), init=init_args
        ):
            m_running = inner_iter_args[0]
            l_running = inner_iter_args[1]
            o_accs = [inner_iter_args[2 + i] for i in range_constexpr(O_CHUNKS)]
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                _v_vecs_tile = [
                    inner_iter_args[2 + O_CHUNKS + b]
                    for b in range_constexpr(NUM_V_VECS)
                ]

            if const_expr(WIDE_F32):
                stream_kv_to_lds(
                    k_buf_ptr,
                    k_idx,
                    kv_block_start,
                    hd_qk_rt,
                    fx.Int64(0),
                    seq_kv_v,
                    fx.Int64(0),
                    HEAD_DIM,
                    k_buf_base(0),
                    K_STRIDE,
                )
            elif const_expr(wide_transport):
                k_slab = fx.Int64(fx.ptrtoint(k_elem_ptr)) + (
                    row_k * mul_k + kv_head_idx * k_sh
                ) * fx.Int64(2)
                tdm_ok = (
                    (k_slab % fx.Int64(16) == fx.Int64(0))
                    & (k_ss % fx.Int64(8) == fx.Int64(0))
                    & (k_ss >= fx.Int64(HEAD_DIM))
                    & (k_ss <= fx.Int64((1 << 30) - 1))
                    & (hd_qk_rt == fx.Int64(HEAD_DIM))
                    & (fx.Int64(kv_block_start) + fx.Int64(BLOCK_N) <= seq_kv_v)
                )
                if tdm_ok:
                    ptr_ty = fx.PointerType.get(
                        elem_dtype.ir_type, fx.AddressSpace.Global, alignment=16
                    )
                    slab_ptr = fx.inttoptr(ptr_ty, k_slab)
                    if fx.Int32(wave_id) < fx.Int32(TDM_WAVES):
                        band = BLOCK_N // TDM_WAVES
                        warp = fx.Int32(wave_id)
                        for view in _tdm_load_views(
                            ptr_x=slab_ptr,
                            stride_seq=k_ss,
                            stride_head=fx.Int64(0),
                            head=fx.Int32(0),
                            row0=fx.Int64(kv_block_start) + fx.Int64(warp * band),
                            valid=fx.Int32(band),
                            num_rows=band,
                            hdim=HEAD_DIM,
                            pad_elems=8,
                            lds_base=fx.Int32(fx.ptrtoint(lds_kv))
                            + warp * (band * K_STRIDE * 2),
                            elem_dtype=elem_dtype,
                            num_warps=1,
                        ):
                            fx.copy(*view)
                        tdm_ops.tensor_wait(0)
                else:
                    coop_load_k(kv_block_start, 0)
            else:
                coop_load_k(kv_block_start, 0)
            gpu.barrier()
            k_base = k_buf_base(0)

            if const_expr(not PREFETCH_V_ACROSS_ITERS and not WIDE_F32):
                # Overlap the current V load with GEMM1 and softmax.
                _v_vecs_tile = coop_load_v_global(kv_block_start)

            if const_expr(CAUSAL):
                wave_needs_kv_tile = wave_has_rows & (
                    fx.Int32(kv_block_start) < wave_kv_limit_i32
                )
            else:
                wave_needs_kv_tile = wave_has_rows

            # S^T = K @ Q^T. Each A operand carries one key row and two
            # interleaved eight-value K groups of the 32-value contraction.
            s_accs = [c_zero_v8f32 for _ in range(NUM_S_ACCS)]

            if const_expr(HAS_BIAS):
                # Issued before the QK product so its latency hides behind it.
                # Padded query rows and key-tail lanes never issue a load.
                bias_vals = []
                for st in range_constexpr(NUM_S_ACCS):
                    for r in range_constexpr(8):
                        key = (
                            fx.Int64(kv_block_start) + klane * 8 + fx.Int64(st * 16 + r)
                        )
                        value = fx.Float32(0.0)
                        if q_in_bounds & (key < seq_kv_v):
                            raw_bias = fx.ptr_load(
                                bias_buf_ptr
                                + bias_row
                                + fx.Int32(key) * fx.Int32(bias_skv)
                            )
                            value = fx.Float32(raw_bias.to(fx.Float32))
                        bias_vals.append(value)

            if wave_needs_kv_tile:
                if const_expr(F32_WMMA):
                    s_accs = qk_wmma_f32(k_base)
                elif const_expr(F32):
                    s_accs = qk_f32(k_base)
                else:
                    if const_expr(not Q_RESIDENT):
                        q_next = load_q_pack(0)
                    for ks in range_constexpr(K_STEPS_QK_WAVE):
                        k_col = qk_col(ks * K_STEP_QK)
                        if const_expr(Q_RESIDENT):
                            q_pack = q_b_packs[ks]
                        else:
                            # One step ahead, and fenced: left to itself the
                            # scheduler issues all of Q's loads at once and holds
                            # them, which is the register cost this path avoids.
                            q_pack = q_next
                            if const_expr(ks + 1 < K_STEPS_QK_WAVE):
                                q_next = load_q_pack(ks + 1)

                        for st_idx in range_constexpr(N_SUB_TILES):
                            st_base_row = st_idx * K_SUB_N

                            k_row_a = lane16 + fx.Int64(st_base_row)
                            k_row_b = lane16 + fx.Int64(st_base_row + 16)
                            k_col_l = k_col + klane * 8
                            k_a_groups = []
                            k_b_groups = []
                            for group in range_constexpr(2):
                                col = k_col_l + fx.Int64(group * 16)
                                k_a_groups.append(
                                    Vec(lds_load(k_base + k_row_a * K_STRIDE + col, 8))
                                )
                                k_b_groups.append(
                                    Vec(lds_load(k_base + k_row_b * K_STRIDE + col, 8))
                                )
                            k_pack_a = k_a_groups[0].shuffle(
                                k_a_groups[1], list(range(16))
                            )
                            k_pack_b = k_b_groups[0].shuffle(
                                k_b_groups[1], list(range(16))
                            )

                            acc_idx_a = st_idx * 2
                            acc_idx_b = st_idx * 2 + 1
                            s_accs[acc_idx_a] = wmma_acc(
                                k_pack_a, q_pack, s_accs[acc_idx_a]
                            )
                            s_accs[acc_idx_b] = wmma_acc(
                                k_pack_b, q_pack, s_accs[acc_idx_b]
                            )
                        if const_expr(not Q_RESIDENT):
                            fx.rocdl.sched_barrier(0)

            if const_expr(HD_PAIR):
                # Publish this wave's partial scores, then stage V: the barrier
                # that publishes V also publishes them, and the partner's are
                # added in after it. Unconditional: a wave without the tile
                # publishes zeros, and its partner shares its rows, so skips it too.
                def _xs_index(wave, piece):
                    return (
                        wave * fx.Int64(NUM_S_ACCS * 2) + fx.Int64(piece)
                    ) * fx.Int64(WARP_SIZE * 4) + lane * fx.Int64(4)

                for st in range_constexpr(NUM_S_ACCS):
                    for h in range_constexpr(2):
                        piece = Vec.from_elements(
                            [Vec(s_accs[st])[h * 4 + j] for j in range(4)], fx.Float32
                        )
                        fx.make_view(
                            lds_xs + fx.Int32(_xs_index(wave_id, st * 2 + h)),
                            fx.make_layout(4, 1),
                        ).store(piece)
                coop_store_v_lds(_v_vecs_tile, 0)
                gpu.barrier()
                partner = wave_id + fx.Int64(1) - pair_idx * fx.Int64(2)
                for st in range_constexpr(NUM_S_ACCS):
                    halves = []
                    for h in range_constexpr(2):
                        halves.append(
                            Vec(
                                fx.make_view(
                                    lds_xs + fx.Int32(_xs_index(partner, st * 2 + h)),
                                    fx.make_layout(4, 1),
                                ).load()
                            )
                        )
                    peer_s = Vec.from_elements(
                        [halves[j // 4][j % 4] for j in range(8)], fx.Float32
                    )
                    s_accs[st] = Vec(s_accs[st]) + peer_s

            # Element r of accumulator a holds key kv_start + 16*a + 8*klane + r.
            # Mask the tail and the complete two-sided runtime window.
            # An unconditional select per score keeps masking outside a
            # data-dependent region.
            # Offset of this lane's first score from the row's first attendable
            # column; each score adds only a constant to it.
            kv_rel_base_i32 = (
                fx.Int32(kv_block_start)
                + fx.Int32(klane) * fx.Int32(8)
                - q_kv_first_i32
            )
            if const_expr(F32 and not F32_WMMA):
                pv_keep_bits = fx.Int32(0)
            s_raw = []
            for st in range_constexpr(NUM_S_ACCS):
                for r in range_constexpr(8):
                    s_val = Vec(s_accs[st])[r]
                    if const_expr(HAS_BIAS):
                        s_val = fx.math.fma(s_val, c_scale_f, bias_vals[st * 8 + r])
                    else:
                        s_val = _fmul(s_val, c_scale_f)
                    _kv = st * 16 + r
                    kv_rel_u32 = fx.Uint32(kv_rel_base_i32 + fx.Int32(_kv))
                    visible = kv_rel_u32 < q_kv_span_u32
                    if const_expr(F32 and not F32_WMMA):
                        pv_keep_bits = pv_keep_bits | visible.select(
                            fx.Int32(1 << (st * 8 + r)), fx.Int32(0)
                        )
                    s_val = visible.select(s_val, c_neg_inf)
                    s_raw.append(s_val)

            local_max = s_raw[0]
            for r in range_constexpr(NUM_S_VALS - 1):
                local_max = _fmax(local_max, s_raw[r + 1])
            peer_max = reduction_peer(local_max)
            row_max = _fmax(local_max, peer_max)
            m_new_raw = _fmax(m_running, row_max)

            # A row with every column so far masked has m = -inf; keep its
            # exponents finite so it contributes zeros rather than NaNs.
            m_safe = (m_new_raw == c_neg_inf).select(c_zero_f, m_new_raw)

            diff_m_raw = _fsub(m_running, m_safe)
            diff_m_scaled = _fmul(diff_m_raw, c_sm_scale_log2e)
            corr = fx.Float32(
                fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(diff_m_scaled).ir_value())
            )

            p_vals = []
            local_sum = c_zero_f
            for r in range_constexpr(NUM_S_VALS):
                # Subtract the scaled max first: the maximum key's exponent
                # is exactly zero even for very large finite logits.
                diff = _fmul(_fsub(s_raw[r], m_safe), c_sm_scale_log2e)
                p = fx.Float32(
                    fx.rocdl.exp2(fx.Float32.ir_type, fx.Float32(diff).ir_value())
                )
                p_vals.append(p)
                local_sum = _fadd(local_sum, p)

            peer_sum = reduction_peer(local_sum)
            tile_sum = _fadd(local_sum, peer_sum)
            l_corr = _fmul(corr, l_running)
            l_new = _fadd(l_corr, tile_sum)

            if const_expr(HAS_DROPOUT):
                # Apply dropout after the sum, so LSE stays undropped.
                # Each lane owns the eight consecutive keys of its score fragment.
                if const_expr(F32):
                    # Carry a packed mask across counters instead of emitting
                    # every draw and feeding both P and V with its predicates.
                    # The fully expanded form spills with FlyDSL 0.6.
                    _first = PHILOX.grid_offset(
                        _ph_base,
                        _ph_stride,
                        q_row,
                        fx.Int64(kv_block_start) + klane * fx.Int64(8),
                    )
                    _mask = [fx.Int32(0)]
                    for counter, carry in range(
                        fx.Int64(0), fx.Int64(NUM_S_VALS // 4), fx.Int64(1), init=_mask
                    ):
                        # Two consecutive counters per lane, then skip the
                        # other half-wave's two counters in the fragment.
                        _counter = fx.Int64(counter)
                        _offset = _first + _counter + (_counter & fx.Int64(-2))
                        _word_mask = fx.Int32(carry[0])
                        _shift = fx.Int32(counter) * fx.Int32(4)
                        _words = PHILOX.u32(_ph_seed, _offset)
                        for r in range_constexpr(4):
                            _keep = fx.Int32(_words[r]) > _ph_threshold
                            _word_mask = _word_mask | (
                                _keep.select(fx.Int32(1), fx.Int32(0))
                                << (_shift + fx.Int32(r))
                            )
                        _mask = yield [_word_mask]
                    _dropout_bits = fx.Int32(_mask)
                    # P uses the RNG mask only. V also masks keys invisible to
                    # this row, so a zero P does not multiply an unrelated NaN.
                    pv_keep_bits = pv_keep_bits & _dropout_bits
                    for r in range_constexpr(NUM_S_VALS):
                        _keep = (_dropout_bits & fx.Int32(1 << r)) != fx.Int32(0)
                        p_vals[r] = fx.Float32(_keep.select(p_vals[r], c_zero_f))
                else:
                    for st in range_constexpr(NUM_S_ACCS):
                        _kb = fx.Int64(kv_block_start) + fx.Int64(st * 16)
                        # Lane half 0 draws the first eight keys, half 1 the second.
                        _first = PHILOX.grid_offset(
                            _ph_base, _ph_stride, q_row, _kb + klane * fx.Int64(8)
                        )
                        _words = PHILOX.u32(_ph_seed, _first) + PHILOX.u32(
                            _ph_seed, _first + fx.Int64(1)
                        )
                        _keeps = [fx.Int32(w) > _ph_threshold for w in _words]
                        for r in range_constexpr(8):
                            _i = st * 8 + r
                            p_vals[_i] = fx.Float32(
                                _keeps[r].select(fx.Float32(p_vals[_i]), c_zero_f)
                            )

            corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(8)
            for dc in range_constexpr(O_CHUNKS):
                o_accs[dc] = _fmul(o_accs[dc], corr_vec)

            if const_expr(not HD_PAIR):
                if const_expr(WIDE_F32):
                    stream_kv_to_lds(
                        v_buf_ptr,
                        v_idx,
                        kv_block_start,
                        hd_v_rt,
                        v_first,
                        v_end,
                        dv_col_base,
                        DV_TILE,
                        v_buf_base(0),
                        V_STRIDE,
                    )
                else:
                    coop_store_v_lds(_v_vecs_tile, 0)
                gpu.barrier()

            if const_expr(not F32):
                # A 32-key PV contraction takes this lane's eight keys of the
                # first 16-key score fragment, then its eight of the next one.
                p_packs_all = []
                for st_idx in range_constexpr(N_SUB_TILES):
                    p_base = st_idx * 16
                    p_packs_all.append(
                        [to_elem_vec([p_vals[p_base + j] for j in range(16)])]
                    )

            v_base = v_buf_base(0)

            # A operand: this lane's output column and the same interleaved
            # two eight-key groups as P, read from the row-major V tile.
            def _load_v_rowmajor(st_kv_base_val, pks_val, dc_val, v_base=v_base):
                if const_expr(wide_transport):
                    low_row = fx.Int64(st_kv_base_val + pks_val * PV_K_STEP)
                    low_row += klane * fx.Int64(8) + lane16 % fx.Int64(8)
                    col = (
                        dv_col_base
                        + fx.Int64(dc_val * D_CHUNK)
                        + (lane16 // fx.Int64(8)) * fx.Int64(8)
                    )
                    base = fx.Int32(fx.ptrtoint(lds_kv))

                    def part(row):
                        address = base + fx.Int32(
                            (v_base + row * V_STRIDE + col) * fx.Int64(2)
                        )
                        ptr = _llvm.IntToPtrOp(
                            _llvm.PointerType.get(3), address.ir_value()
                        ).result
                        return Vec(
                            fx.rocdl.ds_load_tr16_b128(
                                Vec.make_type(8, elem_dtype), ptr
                            )
                        )

                    return part(low_row).shuffle(
                        part(low_row + fx.Int64(16)), list(range(16))
                    )
                d_pos = dv_col_base + fx.Int64(dc_val * D_CHUNK) + lane16
                v_elems = []
                for group in range_constexpr(2):
                    for k_sub in range_constexpr(8):
                        kv_row = (
                            fx.Int64(
                                st_kv_base_val
                                + pks_val * PV_K_STEP
                                + group * 16
                                + k_sub
                            )
                            + klane * 8
                        )
                        v_lds_idx = v_base + kv_row * V_STRIDE + d_pos
                        v_elems.append(fx.ptr_load(lds_kv + fx.Int32(v_lds_idx)))
                return Vec.from_elements(v_elems, elem_dtype)

            if wave_needs_kv_tile:
                if const_expr(F32_WMMA):
                    o_accs = pv_wmma_f32(o_accs, p_vals, v_base)
                elif const_expr(F32):
                    o_accs = pv_f32(o_accs, p_vals, v_base, pv_keep_bits)
                else:
                    o_tmp = list(o_accs)

                    cur_v_packs = []
                    for st_idx in range_constexpr(N_SUB_TILES):
                        cur_v_packs.append(_load_v_rowmajor(st_idx * K_SUB_N, 0, 0))

                    for pks in range_constexpr(PV_K_STEPS):
                        for dc in range_constexpr(O_CHUNKS):
                            next_dc = dc + 1
                            next_pks = pks
                            if const_expr(next_dc >= O_CHUNKS):
                                next_dc = 0
                                next_pks = pks + 1
                            has_next = const_expr(next_pks < PV_K_STEPS)

                            next_v_packs = []
                            if const_expr(has_next):
                                for st_idx in range_constexpr(N_SUB_TILES):
                                    next_v_packs.append(
                                        _load_v_rowmajor(
                                            st_idx * K_SUB_N, next_pks, next_dc
                                        )
                                    )

                            for st_idx in range_constexpr(N_SUB_TILES):
                                o_tmp[dc] = wmma_acc(
                                    cur_v_packs[st_idx],
                                    p_packs_all[st_idx][pks],
                                    o_tmp[dc],
                                )

                            if const_expr(has_next):
                                cur_v_packs = next_v_packs

                    o_accs = o_tmp

            m_running = m_new_raw
            l_running = l_new

            if const_expr(PREFETCH_V_ACROSS_ITERS):
                next_kv_start = fx.Int64(kv_block_start) + fx.Int64(BLOCK_N_OUT)
                _v_vecs_tile = coop_load_v_global(next_kv_start)

            _yield_args = [m_running, l_running] + o_accs
            if const_expr(PREFETCH_V_ACROSS_ITERS):
                for vi in range_constexpr(NUM_V_VECS):
                    _yield_args.append(_v_vecs_tile[vi])
            loop_results = yield _yield_args

        m_final = loop_results[0]
        l_final = loop_results[1]
        o_finals = [loop_results[2 + dc] for dc in range_constexpr(O_CHUNKS)]

        # A row no key reaches -- possible with a window, or bottom-right causal
        # with more queries than keys -- has l = 0. Its output is zero and its LSE
        # -inf, as the reference defines them, rather than 0 * inf. Unordered, so a
        # NaN sum is not keyless: O and the LSE stay NaN, as PyTorch's logsumexp
        # (modification 24).
        row_has_keys = l_final != c_zero_f
        if const_expr(HAS_SINK):
            # The online max is always in natural-log (scaled-score) units.
            m_natural = fx.Float32(m_final)
            # The sink joins the sum as one more key with no value, against the
            # larger of it and the row's max; a row with no keys keeps only it.
            # In f32 or a 16-bit dtype (modifications 31, 33).
            sink_val = load_sink_logit(SINK, sink_stride, head_idx, elem_dtype)
            # A sink of -inf on a row with no keys: m_top floored at -FLT_MAX so the
            # sink's term is exp(-inf) = 0 rather than exp(-inf - -inf) = NaN; then
            # l_total is 0, O is 0 and the LSE -inf (modification 23).
            m_top = row_has_keys.select(
                _fmax(m_natural, sink_val),
                _fmax(sink_val, fx.Float32(-3.4028234663852886e38)),
            )
            keep = row_has_keys.select(fx.math.exp(m_natural - m_top), c_zero_f)
            l_total = l_final * keep + fx.math.exp(sink_val - m_top)
            inv_l = (l_total != c_zero_f).select(keep / l_total, c_zero_f)
            lse_val = m_top + fx.math.log(l_total)
        else:
            inv_l = row_has_keys.select(c_one_f / l_final, c_zero_f)
        if const_expr(HAS_DROPOUT):
            # 1 / (1 - p) folds into 1 / l; l itself stays the undropped sum.
            inv_l = fx.Float32(inv_l) * fx.Float32(dropout_scale)
        inv_l_vec = Vec.from_elements([inv_l], fx.Float32).broadcast_to(8)

        # gfx1250 C/D holds contiguous output columns 8*klane .. 8*klane+7.
        o_rows = []
        for dc in range_constexpr(O_CHUNKS):
            # A keyless row is zero even if another row's reachable V contains
            # a non-finite value and its zero P contaminated this accumulator.
            o_norm = row_has_keys.select(
                Vec(_fmul(o_finals[dc], inv_l_vec)), c_zero_v8f32
            )
            o_rows.append([o_norm[r] for r in range(8)])

        # Natural-log LSE from the scaled running max and undropped sum.
        if const_expr(not HAS_SINK):
            lse_val = row_has_keys.select(
                fx.Float32(m_final) + fx.math.log(l_final),
                c_neg_inf,
            )
        # One writer per logical row, including output-split and paired objects.
        lse_owner = (klane == fx.Int64(0)) & (dv_idx == fx.Int64(0))
        if const_expr(HD_PAIR):
            lse_owner = lse_owner & (pair_idx == fx.Int64(0))
        write_lse = (
            q_in_bounds & lse_owner & ((fx.Int32(flags) & fx.Int32(1)) != fx.Int32(0))
        )
        # Modification 28: a padded row (past the batch's query length, inside the
        # launch's) is written as O = 0 and LSE = -inf when bit 2 of flags says so.
        pad_row = (
            (q_row >= seq_q_v)
            & q_load_ok
            & ((fx.Int32(flags) & fx.Int32(4)) != fx.Int32(0))
        )

        if q_in_bounds:
            for dc in range_constexpr(O_CHUNKS):
                o_trunc = Vec.from_elements(o_rows[dc], fx.Float32)
                if const_expr(not F32):
                    o_trunc = o_trunc.to(elem_dtype)
                d_col = dv_col_base + fx.Int64(dc * D_CHUNK) + klane * 8
                if const_expr(direct_odd):
                    _store_odd_vec(
                        o_elem_ptr, o_idx(q_row, d_col), d_col, o_trunc, hd_v_rt
                    )
                elif const_expr(GENERIC_V):
                    if d_col < fx.Int64(hd_v_rt):
                        _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_trunc)
                else:
                    _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_trunc)

        if pad_row:
            o_zero = Vec.filled(8, 0.0, elem_dtype)
            for dc in range_constexpr(O_CHUNKS):
                d_col = dv_col_base + fx.Int64(dc * D_CHUNK) + klane * 8
                if const_expr(direct_odd):
                    _store_odd_vec(
                        o_elem_ptr, o_idx(q_row, d_col), d_col, o_zero, hd_v_rt
                    )
                elif const_expr(GENERIC_V):
                    if d_col < fx.Int64(hd_v_rt):
                        _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_zero)
                else:
                    _store_global_half(o_elem_ptr, o_idx(q_row, d_col), o_zero)
            if lse_owner & ((fx.Int32(flags) & fx.Int32(1)) != fx.Int32(0)):
                pad_lse_ptr = fx.recast_iter(
                    fx.PointerType.get(fx.Float32.ir_type, LSE.address_space), LSE
                )
                _store_global_half(
                    pad_lse_ptr,
                    row_lse * mul_lse + head_idx * lse_sh + q_row * lse_ss,
                    Vec.from_elements([c_neg_inf], fx.Float32),
                )

        # LSE stores use the same independent batch/head/sequence strides as O.
        if write_lse:
            lse_ptr = fx.recast_iter(
                fx.PointerType.get(fx.Float32.ir_type, LSE.address_space), LSE
            )
            lse_index = row_lse * mul_lse + head_idx * lse_sh + q_row * lse_ss
            _store_global_half(
                lse_ptr, lse_index, Vec.from_elements([lse_val], fx.Float32)
            )

    @flyc.jit
    def launch_flash_attn_func(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        batch_size: fx.Int32,
        seq_len_q: fx.Int32,
        seq_len_kv: fx.Int32,
        num_heads: fx.Int32,
        kv_group: fx.Int32,
        right_bound: fx.Int32,
        left_bound: fx.Int32,
        align_br: fx.Int32,
        flags: fx.Int32,
        scale: fx.Float32,
        q_sb: fx.Int64,
        q_ss: fx.Int64,
        q_sh: fx.Int64,
        k_sb: fx.Int64,
        k_ss: fx.Int64,
        k_sh: fx.Int64,
        v_sb: fx.Int64,
        v_ss: fx.Int64,
        v_sh: fx.Int64,
        o_sb: fx.Int64,
        o_ss: fx.Int64,
        o_sh: fx.Int64,
        lse_sb: fx.Int64,
        lse_ss: fx.Int64,
        lse_sh: fx.Int64,
        BIAS: fx.Pointer,
        bias_sb: fx.Int64,
        bias_sh: fx.Int64,
        bias_sq: fx.Int64,
        bias_skv: fx.Int64,
        head_dim_rt: fx.Int32,
        v_group: fx.Int32,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        SEQLEN_Q: fx.Pointer,
        SEQLEN_KV: fx.Pointer,
        ROW_OFF_Q: fx.Pointer,
        ROW_OFF_K: fx.Pointer,
        DROPOUT_SEED: fx.Pointer,
        DROPOUT_OFFSET1: fx.Pointer,
        dropout_offset2: fx.Int64,
        idropout_p: fx.Int32,
        dropout_scale: fx.Float32,
        ROW_OFF_V: fx.Pointer,
        ROW_OFF_O: fx.Pointer,
        ROW_OFF_LSE: fx.Pointer,
        mul_q: fx.Int64,
        mul_k: fx.Int64,
        mul_v: fx.Int64,
        mul_o: fx.Int64,
        mul_lse: fx.Int64,
        stream: fx.Stream = fx.Stream(  # noqa: B008  framework idiom: default is evaluated once at import on purpose
            None
        ),
    ):
        ctx = CompilationContext.get_current()

        bs_idx = fx.Uint64(batch_size)
        sl_idx = fx.Uint64(seq_len_q)
        nh_idx = fx.Uint64(num_heads)
        num_q_tiles = (sl_idx + BLOCK_M - 1) // BLOCK_M
        grid_x = bs_idx * num_q_tiles * nh_idx * DV_SPLIT

        launcher = flash_attn_func_gfx1250_kernel(
            Q,
            K,
            V,
            O,
            LSE,
            seq_len_q,
            seq_len_kv,
            num_heads,
            kv_group,
            right_bound,
            left_bound,
            align_br,
            flags,
            scale,
            q_sb,
            q_ss,
            q_sh,
            k_sb,
            k_ss,
            k_sh,
            v_sb,
            v_ss,
            v_sh,
            o_sb,
            o_ss,
            o_sh,
            lse_sb,
            lse_ss,
            lse_sh,
            BIAS,
            bias_sb,
            bias_sh,
            bias_sq,
            bias_skv,
            head_dim_rt,
            v_group,
            SINK,
            sink_stride,
            SEQLEN_Q,
            SEQLEN_KV,
            ROW_OFF_Q,
            ROW_OFF_K,
            DROPOUT_SEED,
            DROPOUT_OFFSET1,
            dropout_offset2,
            idropout_p,
            dropout_scale,
            ROW_OFF_V,
            ROW_OFF_O,
            ROW_OFF_LSE,
            mul_q,
            mul_k,
            mul_v,
            mul_o,
            mul_lse,
        )

        if const_expr(waves_per_eu is not None):
            _wpe = int(waves_per_eu)
            if const_expr(_wpe >= 1):
                for op in ctx.gpu_module_body.operations:
                    if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                        op.attributes["rocdl.waves_per_eu"] = ir.IntegerAttr.get(
                            T.i32, _wpe
                        )
        if const_expr(flat_work_group_size is not None):
            _fwgs = int(flat_work_group_size)
            if const_expr(_fwgs >= 1):
                flat_wg_attr = ir.StringAttr.get(f"{_fwgs},{_fwgs}")
                for op in ctx.gpu_module_body.operations:
                    if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                        op.attributes["rocdl.flat_work_group_size"] = flat_wg_attr

        # Preserve f32 subnormal scales unless the caller explicitly requests DAZ.
        passthrough_entries = [
            ir.ArrayAttr.get(
                [
                    ir.StringAttr.get("denormal-fp-math-f32"),
                    ir.StringAttr.get(
                        "preserve-sign,preserve-sign" if daz else "ieee,ieee"
                    ),
                ]
            )
        ]
        for op in ctx.gpu_module_body.operations:
            if const_expr(getattr(op, "OPERATION_NAME", None) == "gpu.func"):
                op.attributes["passthrough"] = ir.ArrayAttr.get(passthrough_entries)

        launcher.launch(grid=(grid_x, 1, 1), block=(BLOCK_SIZE, 1, 1), stream=stream)

    launch_flash_attn_func.compile_hints = {
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }

    # Tile geometry the dispatcher must reproduce; see the generator.
    launch_flash_attn_func.block_m = BLOCK_M
    launch_flash_attn_func.block_size = BLOCK_SIZE
    launch_flash_attn_func.dv_split = DV_SPLIT
    launch_flash_attn_func.head_dim_v = HEAD_DIM_V
    launch_flash_attn_func.hd_pair = int(HD_PAIR)
    launch_flash_attn_func.has_sink = int(HAS_SINK)
    launch_flash_attn_func.has_dropout = int(HAS_DROPOUT)
    launch_flash_attn_func.v_mask = int(V_MASK)
    launch_flash_attn_func.max_buffer_bytes = MAX_BUFFER_BYTES
    return launch_flash_attn_func
