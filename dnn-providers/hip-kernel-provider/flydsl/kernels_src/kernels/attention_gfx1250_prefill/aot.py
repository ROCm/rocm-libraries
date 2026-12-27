# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Compute source: ROCm/aiter @ 88f8a553860199ee1194e6d92a5fb547417ab861
# Local implementation: raw-pointer AIW58 AOT entry and launcher for hipDNN.

"""gfx1250 TDM/WMMA prefill builder, isolated from the framework launch wrappers.

``build_prefill`` returns an explicit ``@flyc.jit`` launcher: its first 58
arguments are the AIW58 native ABI (Pointers, i32, i64, f32), followed by a
caller-supplied ``fx.Stream``. The matching device entry has only those 58
arguments, not tensor descriptors. The builder requires the concrete gfx1250
target; ``flyc.compile(..., compile_only=True)`` needs no GPU tensors.

The grid is (ceil(max_seqlen_q*gqa_ratio/block_m), num_head_k, batch), with
block_m=128*num_q_tiles_per_wave, block=(256,1,1), and reverse Q-tile order.
``num_seqlens`` is the batch count for dense as well as variable-length calls.

Varlen side bytes follow the AIW58 VarlenBits encoding: 0x00 dense; 0x02
cumulative padded lengths; 0x04 individual padded lengths; 0x0B compact ragged;
0x13 strided cumulative ragged; 0x15 seqused packed ragged. Bit 17 selects
bottom-right alignment; otherwise bounds are top-left. Compact/ragged operands
rebase via independent ``seqinfo_*`` tables and ``*_off_mul`` multipliers.
Padding rows are untouched, so a consumer wanting zero-filled padding must
supply its existing fill implementation.

``masked`` compiles both bounds. Each runtime bound is -1 (unbounded) or
nonnegative inclusive distance; unlike AIW there are no causal sentinels.
The scale is applied to Float32 WMMA scores, never narrowed with Q. Running
maxima stay in natural units; exp2 uses LOG2E after subtraction. LSE has independent
B/H/S strides; a null LSE pointer safely drops every store. A sink is a
Float32 per-head logit with arbitrary low32 element stride (0 broadcasts).
No bias, dropout, sink dtype flags, paging, or independently grouped V heads.

QKVO's D axis must be contiguous. Pointers and used strides must be aligned
to 16 bytes (strides in elements divisible by 8). All core strides and per-sequence
byte spans must fit signed32, including all head/sequence terms; rebasing
batch/compact offsets uses signed64. LSE strides need only element alignment.
Head pairs and GQA packing are checked by the builder, not silently padded.
Catalog matching is required before launch: runtime dimensions, dtype,
head ratio, masks and sink presence must equal the compiled knobs.
The aligned causal mode additionally requires dense, equal Q/K lengths in
whole 32-token query tiles, with top-left causal masking and no sink. Lengths
are runtime arguments even in this mode.
The single-KV-tile mode requires dense, top-left causal attention without a
sink or sliding window, with Q length at most N; physical KV may be longer.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr.typing import T
from flydsl.expr import gpu
from flydsl.runtime.device import get_rocm_arch

from . import fmha_fwd_prefill_a16w16_m32x8 as core
from .fmha_utils import DTYPE_MAP, supported_num_q_tiles

ALIGN_BOTTOM_RIGHT = 1 << 17


def _typed_pointer(
    pointer, elem_type, element_offset=0, *, alignment=16, nullable=False
):
    """Rebase a raw ABI pointer, retaining null for an optional LSE output."""
    address = fx.Int64(fx.ptrtoint(pointer))
    rebased = address + fx.Int64(element_offset) * fx.Int64(elem_type.width // 8)
    if nullable:
        rebased = (address != fx.Int64(0)).select(rebased, fx.Int64(0))
    pointer_type = fx.PointerType.get(
        elem_ty=elem_type.ir_type,
        address_space=fx.AddressSpace.Global,
        alignment=alignment,
    )
    return fx.inttoptr(pointer_type, rebased)


def _cond_load_i32(cond, ptr, index):
    """Load ``ptr[index]`` as i32 when ``cond`` holds, else 0."""
    if_op = _scf.IfOp(fx.as_ir_value(cond), results_=[T.i32], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        val = fx.Int32(
            fx.ptr_load(_typed_pointer(ptr, fx.Int32, alignment=4) + fx.Int64(index))
        )
        _scf.YieldOp([fx.as_ir_value(val)])
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([fx.as_ir_value(fx.Int32(0))])
    return fx.Int32(if_op.results[0])


def _clamp_i32(value, high):
    """``value`` clamped to [0, ``high``]."""
    zero = fx.Int32(0)
    value = fx.Int32((value < zero).select(zero, value))
    return fx.Int32((value > fx.Int32(high)).select(fx.Int32(high), value))


def _decode_varlen_side(
    varlen_bits, bits_shift, max_seqlen, s0, s1, batch, off_mul, stride_seq
):
    """Decode one side of AIW VarlenBits into ``(seqlen, row_off, batch_out)``.

    Supports dense (0x00), cumulative padded (0x02), individual padded (0x04),
    compact ragged (0x0B), strided cumulative ragged (0x13), and seqused packed
    ragged (0x15). Empty sequences redirect ``row_off`` to 0.
    """
    bits = fx.Int32(varlen_bits) >> fx.Int32(bits_shift)
    stacked = (bits & fx.Int32(1)) != fx.Int32(0)
    lenmode = (bits >> fx.Int32(1)) & fx.Int32(3)
    posmode = (bits >> fx.Int32(3)) & fx.Int32(3)

    cumulative = lenmode == fx.Int32(1)
    individual = lenmode == fx.Int32(2)
    reuse = posmode == fx.Int32(1)
    array = posmode == fx.Int32(2)
    zero = fx.Int32(0)

    cur = _cond_load_i32(lenmode != zero, s0, batch)
    nxt = _cond_load_i32(cumulative, s0, batch + fx.Int32(1))
    pos = _cond_load_i32(array, s1, batch)

    # For CUMULATIVE+REUSE (0x0B), RowOff is in `off_mul` units; convert to tokens
    # before clamping, with an `off_mul == stride_seq` fast path to skip 64-bit division.
    scale_if = _scf.IfOp(
        fx.as_ir_value(cumulative & reuse), results_=[T.i32], has_else=True
    )
    with ir.InsertionPoint(scale_if.then_block):
        diff = nxt - cur
        fast_if = _scf.IfOp(
            fx.as_ir_value(fx.Int64(off_mul) == fx.Int64(stride_seq)),
            results_=[T.i32],
            has_else=True,
        )
        with ir.InsertionPoint(fast_if.then_block):
            _scf.YieldOp([fx.as_ir_value(diff)])
        with ir.InsertionPoint(fast_if.else_block):
            scaled = (fx.Int64(diff) * fx.Int64(off_mul)) // fx.Int64(stride_seq)
            zero64 = fx.Int64(0)
            max64 = fx.Int64(max_seqlen)
            low64 = fx.Int64((scaled > zero64).select(scaled, zero64))
            clamped64 = fx.Int64((low64 < max64).select(low64, max64))
            _scf.YieldOp([fx.as_ir_value(fx.Int32(clamped64))])
        _scf.YieldOp([fast_if.results[0]])
    with ir.InsertionPoint(scale_if.else_block):
        _scf.YieldOp([fx.as_ir_value(nxt - cur)])
    cum_len = _clamp_i32(fx.Int32(scale_if.results[0]), max_seqlen)
    cur_len = _clamp_i32(cur, max_seqlen)

    seqlen = fx.Int32(
        cumulative.select(
            cum_len,
            individual.select(cur_len, fx.Int32(max_seqlen)),
        )
    )
    row_off = fx.Int32(
        array.select(
            pos,
            reuse.select(
                cur,
                stacked.select(batch * fx.Int32(max_seqlen), zero),
            ),
        )
    )
    row_off = fx.Int32((seqlen > zero).select(row_off, zero))
    batch_out = fx.Int64(stacked.select(zero, batch))
    return seqlen, row_off, batch_out


@functools.cache
def build_prefill(
    *,
    dtype: str,
    qk_hdim: int,
    v_hdim: int,
    gqa_ratio: int,
    num_q_tiles_per_wave: int,
    masked: bool = False,
    has_sink: bool = False,
    return_lse: bool = True,
    n_block: int | None = None,
    aligned_causal: bool = False,
    single_kv_tile: bool = False,
    ring_head_carry: int | None = None,
):
    """Build one statically tuned genuine gfx1250 prefill kernel and AOT launcher."""
    if get_rocm_arch().lower().split(":")[0] != "gfx1250":
        raise ValueError("this prefill kernel requires the concrete gfx1250 target")
    if ring_head_carry is not None and (
        not 0 <= ring_head_carry <= core.PVQK_HEAD_CARRY or single_kv_tile
    ):
        raise ValueError("ring_head_carry requires a valid multi-tile carry depth")
    if dtype not in core.SUPPORTED_DTYPES:
        raise ValueError(f"unsupported prefill dtype {dtype!r}")
    if qk_hdim not in core.SUPPORTED_QK_HDIM or v_hdim not in core.SUPPORTED_V_HDIM:
        raise ValueError(f"unsupported exact prefill head pair {qk_hdim}/{v_hdim}")
    if gqa_ratio < 1 or num_q_tiles_per_wave not in supported_num_q_tiles(
        gqa_ratio, v_hdim
    ):
        raise ValueError(
            f"GQA {gqa_ratio} cannot pack {num_q_tiles_per_wave} Q tiles at V={v_hdim}"
        )
    elem_type = DTYPE_MAP[dtype]
    if n_block is None:
        n_block = core.pick_n_block(qk_hdim, v_hdim, elem_type)
    if (
        n_block not in core.N_BLOCK_CHOICES
        or max(core.kv_split_bytes(qk_hdim, v_hdim, n_block, elem_type))
        > core.LDS_CHUNK_BYTES
    ):
        raise ValueError(f"KV block {n_block} exceeds the prefill LDS chunk")
    if aligned_causal and (
        (qk_hdim, v_hdim, gqa_ratio, num_q_tiles_per_wave, n_block)
        != (256, 256, 4, 1, 64)
        or not masked
        or has_sink
    ):
        raise ValueError(
            "aligned causal prefill requires masked D256/GQA4/M128/N64 without sink"
        )
    if single_kv_tile and (
        (qk_hdim, v_hdim, num_q_tiles_per_wave, n_block)
        not in ((64, 64, 1, 128), (128, 128, 1, 128), (256, 256, 1, 64))
        or not masked
        or has_sink
        or aligned_causal
    ):
        raise ValueError("unsupported single-KV-tile prefill configuration")
    block_m = 128 * num_q_tiles_per_wave

    @flyc.kernel(known_block_size=[256, 1, 1])
    def kn_sdpa_gfx1250_prefill(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        philox_seed_output: fx.Pointer,
        philox_offset_output: fx.Pointer,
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
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        stride_b_seq_k: fx.Int64,
        num_head_v: fx.Int32,
        lse_stride_b: fx.Int64,
        lse_stride_h: fx.Int64,
        lse_stride_s: fx.Int64,
        seqinfo_v1: fx.Pointer,
        seqinfo_o1: fx.Pointer,
        seqinfo_lse: fx.Pointer,
        q_off_mul: fx.Int64,
        k_off_mul: fx.Int64,
        v_off_mul: fx.Int64,
        o_off_mul: fx.Int64,
        lse_off_mul: fx.Int64,
    ):
        batch = fx.Int32(gpu.block_id("z"))
        # Both specializations are dense; neither reads a varlen pointer.
        q_start = fx.Int32(0)
        k_start = fx.Int32(0)
        v_start = fx.Int32(0)
        o_start = fx.Int32(0)
        lse_start = fx.Int32(0)
        q_len = max_seqlen_q
        kv_len = max_seqlen_k
        q_batch = fx.Int64(batch)
        k_batch = fx.Int64(batch)
        if not (aligned_causal or single_kv_tile):
            q_len, q_start, q_batch = _decode_varlen_side(
                varlen_bits,
                0,
                max_seqlen_q,
                seqinfo_q0,
                seqinfo_q1,
                batch,
                q_off_mul,
                stride_q_seq,
            )
            kv_len, k_start, k_batch = _decode_varlen_side(
                varlen_bits,
                8,
                max_seqlen_k,
                seqinfo_k0,
                seqinfo_k1,
                batch,
                k_off_mul,
                stride_k_seq,
            )
            q_stacked = (fx.Int32(varlen_bits) & fx.Int32(1)) != fx.Int32(0)
            k_stacked = (
                (fx.Int32(varlen_bits) >> fx.Int32(8)) & fx.Int32(1)
            ) != fx.Int32(0)
            v_start = _cond_load_i32(k_stacked, seqinfo_v1, batch)
            o_start = _cond_load_i32(q_stacked, seqinfo_o1, batch)
            lse_stacked = q_stacked & (
                fx.Int64(fx.ptrtoint(seqinfo_lse)) != fx.Int64(0)
            )
            lse_start = _cond_load_i32(lse_stacked, seqinfo_lse, batch)
            zero = fx.Int32(0)
            v_start = fx.Int32((kv_len > zero).select(v_start, zero))
            o_start = fx.Int32((q_len > zero).select(o_start, zero))
            lse_start = fx.Int32((q_len > zero).select(lse_start, zero))
        ptr_q = _typed_pointer(
            Q, elem_type, q_batch * stride_q_batch + fx.Int64(q_start) * q_off_mul
        )
        ptr_k = _typed_pointer(
            K, elem_type, k_batch * stride_k_batch + fx.Int64(k_start) * k_off_mul
        )
        ptr_v = _typed_pointer(
            V, elem_type, k_batch * stride_v_batch + fx.Int64(v_start) * v_off_mul
        )
        ptr_o = _typed_pointer(
            O, elem_type, q_batch * stride_o_batch + fx.Int64(o_start) * o_off_mul
        )
        ptr_lse = _typed_pointer(
            LSE,
            fx.Float32,
            q_batch * lse_stride_b + fx.Int64(lse_start) * lse_off_mul,
            alignment=4,
            nullable=True,
        )
        ptr_sink = _typed_pointer(SINK, fx.Float32, alignment=4)
        # Descriptor offsets are sequence-local after 64-bit pointer rebasing.
        lse_bound = (
            fx.Int64(fx.max(q_len - fx.Int32(1), fx.Int32(0))) * lse_stride_s
            + fx.Int64(num_head_q - fx.Int32(1)) * lse_stride_h
            + fx.Int64(1)
        ) * fx.Int64(4)
        wl = fx.Int32(0)  # Unused when a specialization elides the left mask.
        wr = fx.Int32(0)
        if single_kv_tile:
            # Core bounds are bottom-right relative. The native matcher proves
            # top-left causality, so the visible prefix ends at most at q_len.
            wr = q_len - kv_len
        elif not aligned_causal:
            offset = kv_len - q_len
            aligned_offset = (
                (varlen_bits & fx.Int32(ALIGN_BOTTOM_RIGHT)) != fx.Int32(0)
            ).select(offset, fx.Int32(0))
            # The source core uses bottom-right-relative bounds. Shift top-left
            # distances per sequence; do not reuse host maxima for ragged lengths.
            # Replace unbounded distances before shifting, so both compiled masks
            # are truly absent there even with unequal Q/K sequence lengths.
            broad_bound = q_len + kv_len
            wl = (window_left < fx.Int32(0)).select(
                broad_bound, fx.min(window_left, broad_bound)
            )
            wr = (window_right < fx.Int32(0)).select(
                broad_bound, fx.min(window_right, broad_bound)
            )
            wl = wl + offset - aligned_offset
            wr = wr - offset + aligned_offset

        num_m_tiles = fx.ceildiv(max_seqlen_q * fx.Int32(gqa_ratio), fx.Int32(block_m))
        m_tile_idx = core._m_tile_idx(num_m_tiles)
        first_row = m_tile_idx * fx.Int32(block_m)
        tile_has_rows = first_row < q_len * fx.Int32(gqa_ratio)
        if (q_len > fx.Int32(0)) & tile_has_rows:
            if kv_len > fx.Int32(0):
                state_kwargs = {
                    "qk_hdim": qk_hdim,
                    "v_hdim": v_hdim,
                    "n_block": n_block,
                    "mask_left": masked and not (aligned_causal or single_kv_tile),
                    "mask_right": masked,
                    "return_lse": return_lse,
                    "has_sink": has_sink,
                    "gqa_ratio": gqa_ratio,
                    "num_q_tiles_per_wave": num_q_tiles_per_wave,
                    "m_tile_idx": m_tile_idx,
                    "ptr_Q": ptr_q,
                    "ptr_K": ptr_k,
                    "ptr_V": ptr_v,
                    "ptr_O": ptr_o,
                    "ptr_LSE": ptr_lse,
                    "ptr_sink": ptr_sink,
                    "sink_stride": sink_stride & fx.Int64(0xFFFFFFFF),
                    "softmax_scale": sm_scale,
                    "stride_q_seq": fx.Int32(stride_q_seq),
                    "stride_q_head": fx.Int32(stride_q_head),
                    "stride_k_seq": fx.Int32(stride_k_seq),
                    "stride_k_head": fx.Int32(stride_k_head),
                    "stride_v_seq": fx.Int32(stride_v_seq),
                    "stride_v_head": fx.Int32(stride_v_head),
                    "stride_o_seq": fx.Int32(stride_o_seq),
                    "stride_o_head": fx.Int32(stride_o_head),
                    "stride_lse_seq": fx.Int32(lse_stride_s),
                    "stride_lse_head": fx.Int32(lse_stride_h),
                    "lse_base_elems": fx.Int32(0),
                    "lse_num_records_bytes": lse_bound,
                    "q_start": fx.Int32(0),
                    "q_len": q_len,
                    "kv_start": fx.Int32(0),
                    "kv_len": kv_len,
                    "window_left": wl,
                    "window_right": wr,
                    "elem_dtype": elem_type,
                }
                lds_base = core._alloc_lds()
                warp_idx = core._warp_id()
                epi_state = core._epi_state_zeros(
                    num_q_tiles_per_wave=num_q_tiles_per_wave, v_hdim=v_hdim
                )
                if single_kv_tile:
                    epi_state = core._attention_core_one_kv_tile(
                        warp_idx=warp_idx, lds_base=lds_base, **state_kwargs
                    )
                else:
                    prologue = core._attention_prologue(
                        warp_idx=warp_idx,
                        lds_base=lds_base,
                        aligned_causal=aligned_causal,
                        **{key: state_kwargs[key] for key in core._PROLOGUE_KEYS},
                    )
                    if warp_idx // fx.Int32(4) == fx.Int32(0):
                        epi_state = core._attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=core.WarpType.LO,
                            lds_base=lds_base,
                            aligned_causal=aligned_causal,
                            prologue=prologue,
                            ring_head_carry=ring_head_carry,
                            **state_kwargs,
                        )
                    else:
                        epi_state = core._attention_core_multi_kv_tiles(
                            warp_idx=warp_idx,
                            warp_type=core.WarpType.HI,
                            lds_base=lds_base,
                            aligned_causal=aligned_causal,
                            prologue=prologue,
                            ring_head_carry=ring_head_carry,
                            **state_kwargs,
                        )
                core._attention_epilogue(
                    epi_state=epi_state,
                    rendezvous=not single_kv_tile,
                    warp_idx=warp_idx,
                    **{key: state_kwargs[key] for key in core._EPILOGUE_KEYS},
                )
            else:
                core._zero_fill_attention(
                    v_hdim=v_hdim,
                    gqa_ratio=gqa_ratio,
                    num_q_tiles_per_wave=num_q_tiles_per_wave,
                    m_tile_idx=m_tile_idx,
                    num_heads_q=num_head_q,
                    return_lse=return_lse,
                    has_sink=has_sink,
                    ptr_sink=ptr_sink,
                    sink_stride=sink_stride & fx.Int64(0xFFFFFFFF),
                    ptr_O=ptr_o,
                    ptr_LSE=ptr_lse,
                    stride_o_seq=fx.Int32(stride_o_seq),
                    stride_o_head=fx.Int32(stride_o_head),
                    stride_lse_seq=fx.Int32(lse_stride_s),
                    stride_lse_head=fx.Int32(lse_stride_h),
                    lse_num_records_bytes=lse_bound,
                    q_start=fx.Int32(0),
                    q_len=q_len,
                    elem_dtype=elem_type,
                )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        B: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        seqinfo_q0: fx.Pointer,
        seqinfo_q1: fx.Pointer,
        seqinfo_k0: fx.Pointer,
        seqinfo_k1: fx.Pointer,
        varlen_bits: fx.Int32,
        num_seqlens: fx.Int32,
        max_seqlen_q: fx.Int32,
        max_seqlen_k: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        philox_seed_ptr: fx.Pointer,
        philox_offset1: fx.Pointer,
        philox_offset2: fx.Int64,
        philox_seed_output: fx.Pointer,
        philox_offset_output: fx.Pointer,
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
        stride_b_batch: fx.Int64,
        stride_b_head: fx.Int64,
        stride_b_seq_q: fx.Int64,
        SINK: fx.Pointer,
        sink_stride: fx.Int64,
        stride_b_seq_k: fx.Int64,
        num_head_v: fx.Int32,
        lse_stride_b: fx.Int64,
        lse_stride_h: fx.Int64,
        lse_stride_s: fx.Int64,
        seqinfo_v1: fx.Pointer,
        seqinfo_o1: fx.Pointer,
        seqinfo_lse: fx.Pointer,
        q_off_mul: fx.Int64,
        k_off_mul: fx.Int64,
        v_off_mul: fx.Int64,
        o_off_mul: fx.Int64,
        lse_off_mul: fx.Int64,
        stream: fx.Stream,
    ):
        entry = kn_sdpa_gfx1250_prefill(
            Q,
            K,
            V,
            B,
            O,
            LSE,
            seqinfo_q0,
            seqinfo_q1,
            seqinfo_k0,
            seqinfo_k1,
            varlen_bits,
            num_seqlens,
            max_seqlen_q,
            max_seqlen_k,
            window_left,
            window_right,
            philox_seed_ptr,
            philox_offset1,
            philox_offset2,
            philox_seed_output,
            philox_offset_output,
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
            stride_b_batch,
            stride_b_head,
            stride_b_seq_q,
            SINK,
            sink_stride,
            stride_b_seq_k,
            num_head_v,
            lse_stride_b,
            lse_stride_h,
            lse_stride_s,
            seqinfo_v1,
            seqinfo_o1,
            seqinfo_lse,
            q_off_mul,
            k_off_mul,
            v_off_mul,
            o_off_mul,
            lse_off_mul,
        )
        grid_x = fx.Index(
            fx.ceildiv(
                fx.Uint32(max_seqlen_q * fx.Int32(gqa_ratio)), fx.Uint32(block_m)
            )
        )
        entry.launch(
            grid=(grid_x, fx.Index(num_head_k), fx.Index(num_seqlens)),
            block=(256, 1, 1),
            stream=stream,
        )

    launch.block_size = 256
    launch.block_m = block_m
    launch.num_q_tiles = num_q_tiles_per_wave
    launch.num_q_tiles_per_wave = num_q_tiles_per_wave
    launch.n_block = n_block
    llvm_opts = {
        "amdgpu-expert-scheduling-mode": (
            False
            if (
                qk_hdim == 128
                and v_hdim == 128
                and num_q_tiles_per_wave == 2
                and n_block == 64
            )
            else core.ENABLE_SCHED_MODE2
        ),
    }
    if (qk_hdim, v_hdim) in ((64, 64), (192, 128)):
        llvm_opts["amdgpu-kernarg-preload-count"] = 8
    launch.compile_hints["llvm_options"] = llvm_opts
    launch.compile_hints["waves_per_eu"] = 2
    return launch
