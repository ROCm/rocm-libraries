# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Copy an SDPA operand's rows between its own layout and a head-dim-padded workspace.

The FlyDSL SDPA objects serve head dims that are multiples of 8. A graph whose Q/K or V/O
head dim is not runs on those objects over padded copies (the natives' head-dim padding,
``FlydslSdpaHeadPad.hpp``): Q, K and V are copied into a workspace whose rows are a multiple
of 8 elements wide and 16-byte aligned, with the columns past the head dim zeroed, the
attention launch reads and writes the copies, and O is copied back without its padding. No
attention object changes.

The kernel moves rows of 16-bit units, so one object serves f16, bf16 and f32 (an f32
element is two units, and the host passes widths and strides in units). For each row
``(b, h, s)`` of ``[B, H, S]`` and each unit ``c`` below ``dst_units``::

    dst[dst_row + c] = c < copy_units ? src[src_row + c] : 0

where a row starts at ``b * sb + s * ss + h * sh`` (``sb``, ``ss``, ``sh`` the operand's strides
in units). With ``ROW_OFF`` (an int32 ``[B + 1]`` token table, null for a dense operand) the
operand is packed (THD): row ``(b, h, s)`` is token ``ROW_OFF[b] + s`` at
``token * ss + h * sh``, the batch strides are not read, and a row with ``s`` at or past the
sequence's length does not exist and is neither read nor written. The length is ``LEN[b]``
when ``LEN`` (an int32 ``[B]`` per-batch length array) is given -- cuDNN's per-batch origins
and lengths, where the table may list the origins in any order and leave gaps, and its next
entry bounds nothing -- and the table's difference ``ROW_OFF[b + 1] - ROW_OFF[b]`` when it is
null. ``LEN`` is read only for a packed operand; when ``compact`` bit 2 is set, ``LEN`` is
a cumulative ``[B + 1]`` offset table and the sequence length is ``LEN[b + 1] - LEN[b]``.
Padding a row is ``copy_units`` = the head dim and ``dst_units`` = the padded width (the tail
zeroed); unpadding is ``copy_units`` = ``dst_units`` = the head dim.

A packed operand's side of the copy is addressed either through ``ROW_OFF`` as above or
*compactly*: row ``(b, h, s)`` is then token ``b * seq_len + s`` of a dense ``[B, seq_len]``
run, whatever ``ROW_OFF`` holds, at ``token * ss + h * sh`` with that side's own strides.
``compact`` selects the compact sides (bit 0 the source, bit 1 the destination) and is read only
for a packed operand; 0 addresses both sides through ``ROW_OFF``. Bit 3 (``TABLE_CONVERT``)
converts packed ``ROW_OFF`` entries from units to tokens via ``(entry * offset_mul) // src_ss``
when building ``TABLE_OUT`` and indexing the converted table. Which rows exist is the
``LEN``/``ROW_OFF`` rule above on both sides. Gathering a packed tensor with gapped origins into
the workspace sets bit 1 and the copy back sets bit 0, so the workspace holds each sequence at
``b * seq_len`` whatever the packed tensor's origins are.

``TABLE_OUT`` (an int32 ``[B + 1]`` array, or null) receives the compact token table
``[0, seq_len, 2 * seq_len, ..., B * seq_len]`` (or converted ``ROW_OFF`` token offsets when bit 3
is set): the workgroup at grid position (0, 0, 0) writes it and no other workgroup does, and a
null pointer writes nothing, so exactly one launch of those that share a table is given the
pointer.

One thread per 8 destination units (a chunk): a grid of ``cdiv(S * cdiv(dst_units, 8),
BLOCK_THREADS)`` by ``H`` by ``B`` workgroups, ``(grid_x, heads, batch)``, each (y, z) one
(batch, head) plane (``h = block_idx.y``, ``b = block_idx.z``), so ``B`` and ``H`` must each
fit a grid axis (65535, checked by the native). A chunk is read as one 16-byte vector when it
lies inside ``copy_units`` (the padded copy, when unpadding), and otherwise as eight 16-bit
loads, each at its own address -- a unit past ``copy_units`` reads the row's last copied unit
instead and is replaced by 0 -- so nothing past a row's ``copy_units`` is read. The 16-byte
vector loads and stores carry no alignment check: a row at any 2-byte alignment (an odd head
dim, a packed row at an odd element offset) is accessed with the hardware's unaligned vector
access. A chunk is written as one 16-byte vector when it lies inside ``dst_units`` and unit
by unit otherwise, each unit below ``dst_units`` once.

Arguments, in order: ``SRC``, ``DST``, ``ROW_OFF``, ``LEN``, ``TABLE_OUT`` (pointers),
``batch``, ``heads``, ``seq_len``, ``copy_units``, ``dst_units``, ``compact`` (Int32), the
source's ``(batch, head, seq)`` strides and the destination's (Int64, in units), ``offset_mul``
(Int64), then the stream.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import scf as _scf
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

KERNEL_NAME = "sdpa_head_pad_kernel"


def _i32_ptr(ptr):
    """``ptr`` as a global int32 pointer (a token table in global memory)."""
    return fx.recast_iter(
        fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=4,
        ),
        ptr,
    )


def _i32_at(ptr, index):
    """``ptr[index]`` as an i64, read as an int32 (a token table in global memory)."""
    return fx.Int64(fx.Int32(fx.ptr_load(_i32_ptr(ptr) + fx.Int64(index), fx.Int32)))


def _sequence(
    row_off,
    lengths,
    table_out,
    batch,
    seq_len,
    src_compact,
    dst_compact,
    len_cumulative,
    table_convert,
    offset_mul,
    src_ss,
):
    """``(first, rows, packed)``: the batch's first unit offset and its row count."""
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    packed = fx.Int64(fx.ptrtoint(row_off)) != fx.Int64(0)
    if_op = _scf.IfOp(fx.as_ir_value(packed), results_=[T.i64, T.i64], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        first = _i32_at(row_off, batch)
        given = fx.Int64(fx.ptrtoint(lengths)) != fx.Int64(0)
        len_if = _scf.IfOp(fx.as_ir_value(given), results_=[T.i64], has_else=True)
        with ir.InsertionPoint(len_if.then_block):
            cu_if = _scf.IfOp(
                fx.as_ir_value(len_cumulative), results_=[T.i64], has_else=True
            )
            with ir.InsertionPoint(cu_if.then_block):
                cur = _i32_at(lengths, batch)
                nxt = _i32_at(lengths, batch + fx.Int64(1))
                _scf.YieldOp([fx.as_ir_value(nxt - cur)])
            with ir.InsertionPoint(cu_if.else_block):
                _scf.YieldOp([fx.as_ir_value(_i32_at(lengths, batch))])
            _scf.YieldOp([cu_if.results[0]])
        with ir.InsertionPoint(len_if.else_block):
            src_tc = src_compact & table_convert
            src_tc_if = _scf.IfOp(
                fx.as_ir_value(src_tc), results_=[T.i64], has_else=True
            )
            with ir.InsertionPoint(src_tc_if.then_block):
                t_cur = _i32_at(table_out, batch)
                t_nxt = _i32_at(table_out, batch + fx.Int64(1))
                _scf.YieldOp([fx.as_ir_value(t_nxt - t_cur)])
            with ir.InsertionPoint(src_tc_if.else_block):
                last = _i32_at(row_off, batch + fx.Int64(1))
                diff = last - first
                dst_tc = dst_compact & table_convert
                dst_tc_if = _scf.IfOp(
                    fx.as_ir_value(dst_tc), results_=[T.i64], has_else=True
                )
                with ir.InsertionPoint(dst_tc_if.then_block):
                    _scf.YieldOp([fx.as_ir_value((diff * offset_mul) // src_ss)])
                with ir.InsertionPoint(dst_tc_if.else_block):
                    _scf.YieldOp([fx.as_ir_value(diff)])
                _scf.YieldOp([dst_tc_if.results[0]])
            _scf.YieldOp([src_tc_if.results[0]])
        _scf.YieldOp([fx.as_ir_value(first), len_if.results[0]])
    with ir.InsertionPoint(if_op.else_block):
        _scf.YieldOp([fx.as_ir_value(fx.Int64(0)), fx.as_ir_value(fx.Int64(seq_len))])
    return fx.Int64(if_op.results[0]), fx.Int64(if_op.results[1]), packed


CHUNK = 8


def _units(ptr):
    return fx.recast_iter(fx.PointerType.get(fx.Int16.ir_type, ptr.address_space), ptr)


def _load_chunk(ptr, index, col, copy, vector):
    """The chunk's 8 units at ``ptr[index]``: one 16-byte load when ``vector``, else eight
    16-bit loads, a unit at or past ``copy`` read from the row's last copied unit and zeroed.
    """
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    units = _units(ptr)
    vec_ty = Vec.make_type(CHUNK, fx.Int16)
    if_op = _scf.IfOp(fx.as_ir_value(vector), results_=[vec_ty], has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        view = fx.make_view(fx.add_offset(units, index), fx.make_layout(CHUNK, 1))
        _scf.YieldOp([fx.as_ir_value(Vec(view.load()))])
    with ir.InsertionPoint(if_op.else_block):
        values = []
        last = copy - fx.Int64(1) - col
        for j in range_constexpr(CHUNK):
            inside = fx.Int64(j) <= last
            offset = inside.select(fx.Int64(j), last)
            view = fx.make_view(
                fx.add_offset(units, index + offset), fx.make_layout(1, 1)
            )
            value = fx.Int16(Vec(view.load())[0])
            values.append(inside.select(value, fx.Int16(0)))
        _scf.YieldOp([fx.as_ir_value(Vec.from_elements(values, fx.Int16))])
    return Vec(if_op.results[0])


def _store_chunk(ptr, index, col, width, values, vector):
    """The chunk at ``ptr[index]``: one 16-byte store when ``vector``, else each unit below
    ``width`` on its own."""
    from flydsl._mlir.dialects import scf as _scf  # noqa: PLC0415

    units = _units(ptr)
    if_op = _scf.IfOp(fx.as_ir_value(vector), has_else=True)
    with ir.InsertionPoint(if_op.then_block):
        view = fx.make_view(fx.add_offset(units, index), fx.make_layout(CHUNK, 1))
        view.store(values)
        _scf.YieldOp([])
    with ir.InsertionPoint(if_op.else_block):
        for j in range_constexpr(CHUNK):
            inside = col + fx.Int64(j) < width
            unit_if = _scf.IfOp(fx.as_ir_value(inside))
            with ir.InsertionPoint(unit_if.then_block):
                view = fx.make_view(
                    fx.add_offset(units, index + fx.Int64(j)), fx.make_layout(1, 1)
                )
                view.store(Vec.from_elements([values[j]], fx.Int16))
                _scf.YieldOp([])
        _scf.YieldOp([])


def build_sdpa_head_pad_module(block_threads=256):
    """Build the copy's launcher (``@flyc.jit``); its arguments are the module's."""
    BLOCK_THREADS = int(block_threads)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def sdpa_head_pad_kernel(
        SRC: fx.Pointer,
        DST: fx.Pointer,
        ROW_OFF: fx.Pointer,
        LEN: fx.Pointer,
        TABLE_OUT: fx.Pointer,
        batch: fx.Int32,
        heads: fx.Int32,
        seq_len: fx.Int32,
        copy_units: fx.Int32,
        dst_units: fx.Int32,
        compact: fx.Int32,
        src_sb: fx.Int64,
        src_sh: fx.Int64,
        src_ss: fx.Int64,
        dst_sb: fx.Int64,
        dst_sh: fx.Int64,
        dst_ss: fx.Int64,
        offset_mul: fx.Int64,
    ):
        # The compact token table, when a pointer is given: written by the workgroup at grid
        # position (0, 0, 0), its threads striding over the B + 1 entries.
        at_origin = (
            (fx.Int32(gpu.block_idx.x) == fx.Int32(0))
            & (fx.Int32(gpu.block_idx.y) == fx.Int32(0))
            & (fx.Int32(gpu.block_idx.z) == fx.Int32(0))
        )
        src_compact = (fx.Int32(compact) & fx.Int32(1)) != fx.Int32(0)
        dst_compact = (fx.Int32(compact) & fx.Int32(2)) != fx.Int32(0)
        len_cumulative = (fx.Int32(compact) & fx.Int32(4)) != fx.Int32(0)
        table_convert = (fx.Int32(compact) & fx.Int32(8)) != fx.Int32(0)
        writes_table = (
            dst_compact & at_origin & (fx.Int64(fx.ptrtoint(TABLE_OUT)) != fx.Int64(0))
        )
        if writes_table:
            table = _i32_ptr(TABLE_OUT)
            for entry in range(
                fx.Int32(gpu.thread_idx.x),
                fx.Int32(batch) + fx.Int32(1),
                fx.Int32(BLOCK_THREADS),
            ):
                position = fx.Int32(entry)
                tc_if = _scf.IfOp(
                    fx.as_ir_value(table_convert), results_=[T.i32], has_else=True
                )
                with ir.InsertionPoint(tc_if.then_block):
                    off_val = _i32_at(ROW_OFF, fx.Int64(position))
                    _scf.YieldOp(
                        [fx.as_ir_value(fx.Int32((off_val * offset_mul) // src_ss))]
                    )
                with ir.InsertionPoint(tc_if.else_block):
                    _scf.YieldOp([fx.as_ir_value(position * fx.Int32(seq_len))])
                fx.ptr_store(fx.Int32(tc_if.results[0]), table + fx.Int64(position))
        # One (batch, head) plane per (y, z) of the grid, so its indices are the workgroup's
        # own (scalar); within it, one thread per (sequence row, 8-unit chunk), divided by
        # the chunks per row in 32 bits.
        h = fx.Int64(fx.Int32(gpu.block_idx.y))
        b = fx.Int64(fx.Int32(gpu.block_idx.z))
        chunks = (fx.Int32(dst_units) + fx.Int32(CHUNK - 1)) // fx.Int32(CHUNK)
        t = fx.Int32(gpu.block_idx.x) * fx.Int32(BLOCK_THREADS) + fx.Int32(
            gpu.thread_idx.x
        )
        if t < fx.Int32(seq_len) * chunks:
            s32 = t // chunks
            s = fx.Int64(s32)
            col = fx.Int64(t - s32 * chunks) * fx.Int64(CHUNK)
            first, rows, packed = _sequence(
                ROW_OFF,
                LEN,
                TABLE_OUT,
                b,
                seq_len,
                src_compact,
                dst_compact,
                len_cumulative,
                table_convert,
                offset_mul,
                src_ss,
            )
            if s < rows:
                addr_if = _scf.IfOp(
                    fx.as_ir_value(packed), results_=[T.i64, T.i64], has_else=True
                )
                with ir.InsertionPoint(addr_if.then_block):
                    dst_if = _scf.IfOp(
                        fx.as_ir_value(dst_compact),
                        results_=[T.i64, T.i64],
                        has_else=True,
                    )
                    with ir.InsertionPoint(dst_if.then_block):
                        tc_if = _scf.IfOp(
                            fx.as_ir_value(table_convert),
                            results_=[T.i64],
                            has_else=True,
                        )
                        with ir.InsertionPoint(tc_if.then_block):
                            _scf.YieldOp(
                                [fx.as_ir_value((first * offset_mul) // src_ss)]
                            )
                        with ir.InsertionPoint(tc_if.else_block):
                            _scf.YieldOp([fx.as_ir_value(b * fx.Int64(seq_len))])
                        ws_tok = fx.Int64(tc_if.results[0]) + s
                        _scf.YieldOp(
                            [
                                fx.as_ir_value(first * offset_mul + s * src_ss),
                                fx.as_ir_value(ws_tok * dst_ss),
                            ]
                        )
                    with ir.InsertionPoint(dst_if.else_block):
                        src_if = _scf.IfOp(
                            fx.as_ir_value(src_compact),
                            results_=[T.i64, T.i64],
                            has_else=True,
                        )
                        with ir.InsertionPoint(src_if.then_block):
                            tc_if = _scf.IfOp(
                                fx.as_ir_value(table_convert),
                                results_=[T.i64],
                                has_else=True,
                            )
                            with ir.InsertionPoint(tc_if.then_block):
                                _scf.YieldOp([fx.as_ir_value(_i32_at(TABLE_OUT, b))])
                            with ir.InsertionPoint(tc_if.else_block):
                                _scf.YieldOp([fx.as_ir_value(b * fx.Int64(seq_len))])
                            ws_tok = fx.Int64(tc_if.results[0]) + s
                            _scf.YieldOp(
                                [
                                    fx.as_ir_value(ws_tok * src_ss),
                                    fx.as_ir_value(first * offset_mul + s * dst_ss),
                                ]
                            )
                        with ir.InsertionPoint(src_if.else_block):
                            tok = first + s
                            _scf.YieldOp(
                                [
                                    fx.as_ir_value(tok * src_ss),
                                    fx.as_ir_value(tok * dst_ss),
                                ]
                            )
                        _scf.YieldOp(list(src_if.results))
                    _scf.YieldOp(list(dst_if.results))
                with ir.InsertionPoint(addr_if.else_block):
                    _scf.YieldOp(
                        [
                            fx.as_ir_value(b * src_sb + s * src_ss),
                            fx.as_ir_value(b * dst_sb + s * dst_ss),
                        ]
                    )
                src_row, dst_row = fx.Int64(addr_if.results[0]), fx.Int64(
                    addr_if.results[1]
                )
                src_idx = src_row + h * src_sh + col
                dst_idx = dst_row + h * dst_sh + col
                copy = fx.Int64(copy_units)
                width = fx.Int64(dst_units)
                whole = col + fx.Int64(CHUNK)
                src_vec = whole <= copy
                dst_vec = whole <= width
                values = _load_chunk(SRC, src_idx, col, copy, src_vec)
                _store_chunk(DST, dst_idx, col, width, values, dst_vec)

    @flyc.jit
    def launch_sdpa_head_pad(
        SRC: fx.Pointer,
        DST: fx.Pointer,
        ROW_OFF: fx.Pointer,
        LEN: fx.Pointer,
        TABLE_OUT: fx.Pointer,
        batch: fx.Int32,
        heads: fx.Int32,
        seq_len: fx.Int32,
        copy_units: fx.Int32,
        dst_units: fx.Int32,
        compact: fx.Int32,
        src_sb: fx.Int64,
        src_sh: fx.Int64,
        src_ss: fx.Int64,
        dst_sb: fx.Int64,
        dst_sh: fx.Int64,
        dst_ss: fx.Int64,
        offset_mul: fx.Int64,
        stream: fx.Stream = fx.Stream(  # noqa: B008  framework idiom: evaluated once on purpose
            None
        ),
    ):
        chunks = (fx.Uint64(dst_units) + CHUNK - 1) // CHUNK
        grid_x = (fx.Uint64(seq_len) * chunks + BLOCK_THREADS - 1) // BLOCK_THREADS
        grid_y = fx.Uint64(heads)
        grid_z = fx.Uint64(batch)
        launcher = sdpa_head_pad_kernel(
            SRC,
            DST,
            ROW_OFF,
            LEN,
            TABLE_OUT,
            batch,
            heads,
            seq_len,
            copy_units,
            dst_units,
            compact,
            src_sb,
            src_sh,
            src_ss,
            dst_sb,
            dst_sh,
            dst_ss,
            offset_mul,
        )
        launcher.launch(
            grid=(grid_x, grid_y, grid_z), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    launch_sdpa_head_pad.block_size = BLOCK_THREADS
    return launch_sdpa_head_pad
