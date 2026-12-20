# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Builders of the conv block kernels and of their ceiling kernels.

Every block emits one stage of the implicit-GEMM K loop or its epilogue with
the helper calls the forward, dgrad and wgrad builders make for that stage,
in the order they make them, and nothing else inside its timed loop. The
ceiling of a block is a second kernel that does the same amount of the one
thing the block does (bytes moved, LDS accesses, MFMAs) in the cheapest form
the hardware offers, on the same grid with the same workgroup size. The
package README states the reasoning for each pair.

All kernels share one ABI so one harness launches them::

    A, B, D, A_bytes, B_bytes, D_bytes, M, N, K, reps

``A`` is ``[M, K]`` and ``B`` is ``[N, K]`` in the block's element type, row
major: the two operand matrices of a pointwise implicit GEMM. ``reps`` is the
trip count of the timed loop and ``D`` is block specific (see each builder).
The grid is ``(N / tile_n, M / tile_m, 1)``, as the forward kernel's.

Helpers are reached through their modules (``_igc._load_mma_operand``, not a
name imported here) so a test can substitute one and see the block change.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType, Value, VectorType
from rocke.helpers import epilogues as _epilogues
from rocke.helpers import geometry as _geometry
from rocke.helpers import loads as _loads
from rocke.helpers import mfma_gemm_inner as _mfma_inner
from rocke.helpers import schedule as _schedule
from rocke.helpers import tensor_view as _tensor_view

from kernels.common import _conv_implicit_gemm_common as _igc

from .config import ACCESS_BYTES, BlockConfig, Geometry, geometry

__all__ = [
    "ARG_NAMES",
    "BLOCKS",
    "LDS_FLOOR_STRIDES",
    "STORE_FLOOR_WIDTHS",
    "MFMA_PEAK_UNROLL",
    "BlockDef",
    "build_block",
    "build_ceiling",
    "lds_floor_plan",
    "lds_floor_strides",
    "store_floor_widths",
]

ARG_NAMES = (
    "A",
    "B",
    "D",
    "A_bytes",
    "B_bytes",
    "D_bytes",
    "M",
    "N",
    "K",
    "reps",
)

# K tiles of MFMAs the peak-rate kernel issues per loop iteration, so its loop
# control is a negligible share of the MFMA stream. ``reps`` must be a
# multiple of it.
MFMA_PEAK_UNROLL = 8


# ---------------------------------------------------------------------
# Shared scaffolding
# ---------------------------------------------------------------------


@dataclass
class _Ctx:
    """The opened kernel: builder, parameters and the bound warp grid."""

    b: IRBuilder
    geo: Geometry
    grid: _geometry.WarpGrid
    A: Value
    B: Value
    D: Value
    a_rsrc: Value
    b_rsrc: Value
    d_rsrc: Value
    p_M: Value
    p_N: Value
    p_K: Value
    p_reps: Value
    c0: Value

    @property
    def tid(self) -> Value:
        return self.grid.tid


def _open(name: str, geo: Geometry, d_type) -> _Ctx:
    """Open a kernel with the shared ABI and the forward builder's preamble:
    the warp grid bound with M on ``block.y`` and N on ``block.x``, and one
    range-checked buffer resource per tensor."""
    b = IRBuilder(name)
    ptr = PtrType(geo.ir_dtype, "global")
    A = b.param("A", ptr, noalias=True, readonly=True, align=16)
    B = b.param("B", ptr, noalias=True, readonly=True, align=16)
    D = b.param("D", PtrType(d_type, "global"), noalias=True, writeonly=True, align=16)
    A_bytes = b.param("A_bytes", I32)
    B_bytes = b.param("B_bytes", I32)
    D_bytes = b.param("D_bytes", I32)
    p_M = b.param("M", I32)
    p_N = b.param("N", I32)
    p_K = b.param("K", I32)
    p_reps = b.param("reps", I32)
    spec = geo.spec
    grid = _geometry.WarpGrid.from_atom(
        geo.op,
        tile_m=spec.tile_m,
        tile_n=spec.tile_n,
        tile_k=spec.tile_k,
        warp_m=spec.warp_m,
        warp_n=spec.warp_n,
        wave_size=spec.wave_size,
    ).bind(b, block_m_axis="y", block_n_axis="x")
    c0 = b.const_i32(0)
    return _Ctx(
        b=b,
        geo=geo,
        grid=grid,
        A=A,
        B=B,
        D=D,
        a_rsrc=_tensor_view.make_buffer_resource(b, A, num_bytes=A_bytes).rsrc,
        b_rsrc=_tensor_view.make_buffer_resource(b, B, num_bytes=B_bytes).rsrc,
        d_rsrc=_tensor_view.make_buffer_resource(b, D, num_bytes=D_bytes).rsrc,
        p_M=p_M,
        p_N=p_N,
        p_K=p_K,
        p_reps=p_reps,
        c0=c0,
    )


def _loaders(geo: Geometry):
    """The A and B sync loaders, constructed as the forward builder does."""
    a = _loads.CoalescedTileLoader(
        tile_rows=geo.tile_m,
        tile_cols=geo.tile_k,
        block_size=geo.threads,
        load_vec=geo.load_vec_a,
        elem_dtype=geo.ir_dtype,
    )
    bl = _loads.CoalescedTileLoader(
        tile_rows=geo.tile_n,
        tile_cols=geo.tile_k,
        block_size=geo.threads,
        load_vec=geo.load_vec_b,
        elem_dtype=geo.ir_dtype,
    )
    return a, bl


def _lds_tiles(ctx: _Ctx):
    """The A and B LDS tiles in the layout the spec selects."""
    geo, b = ctx.geo, ctx.b
    a = b.smem_alloc(
        geo.ir_dtype, geo.lds_layout.storage_shape(geo.tile_m), name_hint="A_smem"
    )
    bs = b.smem_alloc(
        geo.ir_dtype, geo.lds_layout.storage_shape(geo.tile_n), name_hint="B_smem"
    )
    return a, bs


def _descriptors(ctx: _Ctx, k_off: list):
    """The pointwise A / B descriptors of the forward builder: a flat
    ``[rows, K]`` matrix with both coordinates bounded at run time.
    ``k_off[0]`` is the K offset of the tile being loaded."""

    def a_descriptor(b_: IRBuilder, row: Value, col: Value):
        m_val = b_.add(ctx.grid.block_m_off, row)
        k_val = b_.add(k_off[0], col)
        off = b_.add(b_.mul(m_val, ctx.p_K), k_val)
        return off, b_.land(b_.cmp_lt(m_val, ctx.p_M), b_.cmp_lt(k_val, ctx.p_K))

    def b_descriptor(b_: IRBuilder, row: Value, col: Value):
        n_val = b_.add(ctx.grid.block_n_off, row)
        k_val = b_.add(k_off[0], col)
        off = b_.add(b_.mul(n_val, ctx.p_K), k_val)
        return off, b_.land(b_.cmp_lt(n_val, ctx.p_N), b_.cmp_lt(k_val, ctx.p_K))

    return a_descriptor, b_descriptor


def _workgroup_slot(ctx: _Ctx) -> Value:
    """Index of this thread's 16-byte checksum slot in ``D``: workgroups in
    grid order, threads in id order."""
    b = ctx.b
    wgs_n = b.div(ctx.p_N, b.const_i32(ctx.geo.tile_n))
    wg = b.add(b.mul(b.block_id_y(), wgs_n), b.block_id_x())
    return b.add(b.mul(wg, b.const_i32(ctx.geo.threads)), ctx.tid)


def _store_checksum(ctx: _Ctx, total: Value) -> None:
    """Write the thread's ``<4 x i32>`` running sum to its slot of ``D``."""
    b = ctx.b
    off = b.mul(_workgroup_slot(ctx), b.const_i32(ACCESS_BYTES))
    b.buffer_store_vN(ctx.d_rsrc, off, ctx.c0, total)


def _fold(b: IRBuilder, total: Value, value: Value) -> Value:
    """Add a 16-byte value to the running sum, dword by dword. Every byte
    read stays live, so no access can be narrowed or dropped."""
    return b.vector_add(total, b.vec_bitcast(value, VectorType(I32, 4)))


def _chunks_per_thread(rows: int, cols: int, geo: Geometry, what: str) -> int:
    """16-byte chunks each thread moves for a ``[rows, cols]`` tile."""
    n, width = _accesses_per_thread(rows, cols, geo, what)
    if width != ACCESS_BYTES:
        raise NotImplementedError(
            f"{what}: a {rows}x{cols} tile gives each of {geo.threads} threads "
            f"less than one 16-byte chunk"
        )
    return n


def _accesses_per_thread(
    rows: int, cols: int, geo: Geometry, what: str, widest: int = ACCESS_BYTES
) -> tuple[int, int]:
    """``(count, bytes)`` of the widest equal accesses, at most ``widest``
    bytes, that cover a ``[rows, cols]`` tile with every thread taking the
    same share: ``widest``-byte ones when a thread's share is at least that,
    else one access of the whole share."""
    tile_bytes = rows * cols * geo.elem_bytes
    share = tile_bytes // geo.threads
    if tile_bytes % geo.threads or share < 4 or share & (share - 1) and share < 16:
        raise NotImplementedError(
            f"{what}: a {rows}x{cols} tile does not split into equal accesses "
            f"of 4, 8 or 16 bytes over {geo.threads} threads"
        )
    if share < widest:
        return 1, share
    if share % widest:
        raise NotImplementedError(
            f"{what}: a {rows}x{cols} tile is not a whole number of {widest}-byte "
            f"chunks per thread for {geo.threads} threads"
        )
    return share // widest, widest


def _operand_fragments(ctx: _Ctx, *, k_atoms: int):
    """The MFMA operand fragments of one K tile, read from global memory
    into registers: ``a[kk][mi]`` and ``b[kk][ni]``.

    The lane decode and the tile coordinates are those of the forward
    builder's MFMA phase; only the source differs (``A`` / ``B`` instead of
    the LDS tiles), so the fragments are the values that phase would read.
    """
    b, geo, grid = ctx.b, ctx.geo, ctx.grid
    atom = geo.atom
    decoded = _mfma_inner.decode_mfma_lanes(b, atom, grid.lane)
    warp_m_off = grid.warp_m_off(b)
    warp_n_off = grid.warp_n_off(b)
    c_eb = b.const_i32(geo.elem_bytes)
    a_frags, b_frags = [], []
    for kk in range(k_atoms):
        col_base = b.add(
            b.mul(decoded.k_blk, b.const_i32(atom.a_per_lane)),
            b.const_i32(kk * atom.k),
        )
        a_row_frags = []
        for mi in range(geo.mfmas_m):
            a_row = b.add(
                grid.block_m_off,
                b.add(warp_m_off, b.add(b.const_i32(mi * atom.m), decoded.m_in_atom)),
            )
            off = b.mul(b.add(b.mul(a_row, ctx.p_K), col_base), c_eb)
            a_row_frags.append(
                b.buffer_load_vN(ctx.a_rsrc, off, ctx.c0, geo.ir_dtype, atom.a_per_lane)
            )
        b_col_frags = []
        for ni in range(geo.mfmas_n):
            b_row = b.add(
                grid.block_n_off,
                b.add(warp_n_off, b.add(b.const_i32(ni * atom.n), decoded.n_in_atom)),
            )
            off = b.mul(b.add(b.mul(b_row, ctx.p_K), col_base), c_eb)
            b_col_frags.append(
                b.buffer_load_vN(ctx.b_rsrc, off, ctx.c0, geo.ir_dtype, atom.b_per_lane)
            )
        a_frags.append(a_row_frags)
        b_frags.append(b_col_frags)
    # Touch every fragment here. The compiler waits for a load at its first
    # use; without one ahead of the timed loop those waits would sit between
    # the loop's MFMAs.
    for frag in (f for step in (*a_frags, *b_frags) for f in step):
        b.inline_asm("", "v", [b.vec_bitcast(frag, VectorType(I32, 4))])
    return a_frags, b_frags


def _zero_accs(ctx: _Ctx):
    """The named zero accumulators of the forward builder."""
    acc0 = ctx.b.zero_vec_f32(ctx.geo.op.srcs[2].frag_len)
    return [
        (f"acc_m{mi}_n{ni}", acc0)
        for mi in range(ctx.geo.mfmas_m)
        for ni in range(ctx.geo.mfmas_n)
    ]


def _mfma_k_tile(ctx: _Ctx, schedule, a_frags, b_frags, accs):
    """One K tile of MFMAs on register operands: the atom order, the
    accumulator order and the scheduling hints of the forward MFMA phase."""
    b, geo = ctx.b, ctx.geo
    new_accs = list(accs)
    for kk in range(len(a_frags)):
        flat = 0
        for mi in range(geo.mfmas_m):
            for ni in range(geo.mfmas_n):
                new_accs[flat] = _igc._emit_mfma(
                    b, geo.atom, a_frags[kk][mi], b_frags[kk][ni], new_accs[flat]
                )
                flat += 1
        schedule.emit_after_mfma_step(
            b,
            ds_read_count=geo.mfmas_m + geo.mfmas_n,
            mfma_count=geo.mfmas_m * geo.mfmas_n,
        )
    return new_accs


def _flat_d_addr(ctx: _Ctx):
    """``D`` as a flat ``[M, N]`` matrix: the pointwise output address."""

    def d_addr(b_: IRBuilder, m_val: Value, n_val: Value):
        return b_.add(b_.mul(m_val, ctx.p_N), n_val), None

    return d_addr


# ---------------------------------------------------------------------
# tile_load: global memory -> registers -> LDS
# ---------------------------------------------------------------------


def build_tile_load(geo: Geometry) -> KernelDef:
    """The load phase of the synchronous K loop, alone: ``reps`` passes
    over the K extent.

    Per K tile: ``CoalescedTileLoader.load`` for A and for B, then the
    workgroup barrier that publishes the tile. After the last tile each
    thread copies its slots of both LDS tiles to ``D`` (A's ``[M, tile_k]``
    then B's ``[N, tile_k]``), which is what the numeric check reads.
    """
    ctx = _open(f"conv_block_tile_load_{geo.config.label}", geo, geo.ir_dtype)
    b = ctx.b
    a_smem, b_smem = _lds_tiles(ctx)
    a_loader, b_loader = _loaders(geo)
    k_off: list = [None]
    a_desc, b_desc = _descriptors(ctx, k_off)

    c_tile_k = b.const_i32(geo.tile_k)
    # Two nested loops, the K loop inside the repetitions.
    with b.scf_for(ctx.c0, ctx.p_reps, b.const_i32(1), iv_name="rep"):  # noqa: SIM117
        with b.scf_for(ctx.c0, ctx.p_K, c_tile_k, iv_name="k0") as k0:
            k_off[0] = k0
            a_loader.load(
                b, tid=ctx.tid, smem_dst=a_smem, descriptor=a_desc, rsrc=ctx.a_rsrc
            )
            b_loader.load(
                b, tid=ctx.tid, smem_dst=b_smem, descriptor=b_desc, rsrc=ctx.b_rsrc
            )
            b.sync()

    c_eb = b.const_i32(geo.elem_bytes)
    c_tk = b.const_i32(geo.tile_k)
    c_oob = b.const_i32((1 << 31) - 1)
    for loader, smem, base, row0, bound in (
        (a_loader, a_smem, None, ctx.grid.block_m_off, ctx.p_M),
        (b_loader, b_smem, b.mul(ctx.p_M, c_tk), ctx.grid.block_n_off, ctx.p_N),
    ):
        for row, col in loader.plan_slots(b, tid=ctx.tid):
            v = b.smem_load_vN(smem, row, col, dtype=geo.ir_dtype, n=loader.load_vec)
            g_row = b.add(row0, row)
            off = b.add(b.mul(g_row, c_tk), col)
            if base is not None:
                off = b.add(base, off)
            off = b.select(b.cmp_lt(g_row, bound), b.mul(off, c_eb), c_oob)
            b.buffer_store_vN(ctx.d_rsrc, off, ctx.c0, v)
    b.ret()
    return b.kernel


def build_load_floor(geo: Geometry) -> KernelDef:
    """Ceiling of ``tile_load``: the same bytes of A and B per K tile and
    pass, read 16 bytes per lane, and nothing else.

    No bounds select, no LDS store, no barrier. Each value is added to a
    per-thread sum, written to ``D`` after the loop.
    """
    ctx = _open(f"conv_block_load_floor_{geo.config.label}", geo, I32)
    b = ctx.b
    c_eb = b.const_i32(geo.elem_bytes)
    cols_per_chunk = ACCESS_BYTES // geo.elem_bytes
    plans = []
    for rows, row0, rsrc in (
        (geo.tile_m, ctx.grid.block_m_off, ctx.a_rsrc),
        (geo.tile_n, ctx.grid.block_n_off, ctx.b_rsrc),
    ):
        n = _chunks_per_thread(rows, geo.tile_k, geo, "load floor")
        c_span = b.const_i32(geo.tile_k // cols_per_chunk)
        slots = []
        for e in range(n):
            chunk = b.add(b.const_i32(e * geo.threads), ctx.tid)
            row = b.add(row0, b.div(chunk, c_span))
            col = b.mul(b.mod(chunk, c_span), b.const_i32(cols_per_chunk))
            slots.append(b.add(b.mul(row, ctx.p_K), col))
        plans.append((rsrc, slots))

    total0 = b.zero_vec(I32, 4)
    c_tile_k = b.const_i32(geo.tile_k)
    outer = b.scf_for_iter(
        ctx.c0, ctx.p_reps, b.const_i32(1), [("sum", total0)], iv_name="rep"
    )
    with outer as (_rep, outer_vars):
        inner = b.scf_for_iter(
            ctx.c0, ctx.p_K, c_tile_k, [("ksum", outer_vars[0])], iv_name="k0"
        )
        with inner as (k0, iter_vars):
            total = iter_vars[0]
            for rsrc, slots in plans:
                for slot in slots:
                    off = b.mul(b.add(slot, k0), c_eb)
                    v = b.buffer_load_vN(rsrc, off, ctx.c0, I32, 4)
                    total = b.vector_add(total, v)
            b.scf_yield(total)
        b.scf_yield(inner.results[0])
    _store_checksum(ctx, outer.results[0])
    b.ret()
    return b.kernel


# ---------------------------------------------------------------------
# lds_handoff: registers -> LDS -> MFMA operand fragments
# ---------------------------------------------------------------------


def build_lds_handoff(geo: Geometry) -> KernelDef:
    """The LDS traffic of one K tile, alone, ``reps`` times.

    The tile is read from global memory once, into registers
    (``CoalescedTileLoader.load_global``). Each repetition writes it to the
    A and B LDS tiles (``store_lds``), passes the barrier, and reads every
    operand fragment the MFMA phase reads (``_load_mma_operand`` with that
    phase's rows and columns), then passes the phase's closing barrier.
    Fragments are added to a per-thread sum, written to ``D`` at the end.
    """
    ctx = _open(f"conv_block_lds_handoff_{geo.config.label}", geo, I32)
    b, grid, atom = ctx.b, ctx.grid, geo.atom
    a_smem, b_smem = _lds_tiles(ctx)
    a_loader, b_loader = _loaders(geo)
    k_off: list = [ctx.c0]
    a_desc, b_desc = _descriptors(ctx, k_off)
    a_staged = a_loader.load_global(b, tid=ctx.tid, descriptor=a_desc, rsrc=ctx.a_rsrc)
    b_staged = b_loader.load_global(b, tid=ctx.tid, descriptor=b_desc, rsrc=ctx.b_rsrc)

    total0 = b.zero_vec(I32, 4)
    for_op = b.scf_for_iter(
        ctx.c0, ctx.p_reps, b.const_i32(1), [("sum", total0)], iv_name="rep"
    )
    with for_op as (_rep, iter_vars):
        total = iter_vars[0]
        a_loader.store_lds(b, smem_dst=a_smem, staged=a_staged)
        b_loader.store_lds(b, smem_dst=b_smem, staged=b_staged)
        b.sync()
        decoded = _mfma_inner.decode_mfma_lanes(b, atom, grid.lane)
        warp_m_off = grid.warp_m_off(b)
        warp_n_off = grid.warp_n_off(b)
        for kk in range(geo.k_atoms):
            col_base = b.add(
                b.mul(decoded.k_blk, b.const_i32(atom.a_per_lane)),
                b.const_i32(kk * atom.k),
            )
            for mi in range(geo.mfmas_m):
                a_row = b.add(
                    warp_m_off, b.add(b.const_i32(mi * atom.m), decoded.m_in_atom)
                )
                frag = _igc._load_mma_operand(
                    b,
                    a_smem,
                    a_row,
                    col_base,
                    atom.a_per_lane,
                    smem_dtype=geo.smem_dtype,
                    data=geo.spec.data,
                )
                total = _fold(b, total, frag)
            for ni in range(geo.mfmas_n):
                b_row = b.add(
                    warp_n_off, b.add(b.const_i32(ni * atom.n), decoded.n_in_atom)
                )
                frag = _igc._load_mma_operand(
                    b,
                    b_smem,
                    b_row,
                    col_base,
                    atom.b_per_lane,
                    smem_dtype=geo.smem_dtype,
                    data=geo.spec.data,
                )
                total = _fold(b, total, frag)
        b.sync()
        b.scf_yield(total)
    _store_checksum(ctx, for_op.results[0])
    b.ret()
    return b.kernel


# Lane-to-lane strides, in 16-byte slots, the LDS floor may address at. An
# odd stride keeps the lanes one LDS phase serves on distinct address classes
# for a write (period 128 bytes) and for a wide read (period 256 bytes); a
# stride must also be coprime with the slot count so the slots stay distinct.
# Strides the arch's LDS model calls equally conflict free still run at
# different speeds on the device, so the run times every usable one and
# keeps the fastest as the ceiling (:func:`lds_floor_strides`).
LDS_FLOOR_STRIDES = tuple(range(3, 33, 2))


def lds_floor_plan(
    rows: int, geo: Geometry, stride: int | None = None
) -> tuple[int, int, int]:
    """``(slots, stride, stored)`` of the floor's LDS tile for a ``rows``-row
    operand tile: the 16-byte slots of an allocation as large as the block's
    padded tile, the lane stride, and the chunks the tile holds. Chunk ``c``
    lives in slot ``c * stride mod slots``. Without ``stride``, the first
    usable one of :data:`LDS_FLOOR_STRIDES`."""
    slots = rows * geo.lds_layout.row_stride * geo.elem_bytes // ACCESS_BYTES
    stored = rows * geo.tile_k * geo.elem_bytes // ACCESS_BYTES
    for candidate in LDS_FLOOR_STRIDES if stride is None else (stride,):
        if slots % candidate and _coprime(candidate, slots):
            return slots, candidate, stored
    raise NotImplementedError(
        f"lds floor: no usable lane stride ({stride or 'any'}) for {slots} slots"
    )


def _lds_floor_conflict_free(geo: Geometry, stride: int) -> bool:
    """Whether every write and read instruction of the LDS floor at
    ``stride`` is conflict free in the arch's LDS model, wave by wave."""
    from rocke.analysis.lds import predict_lds_conflicts
    from rocke.analysis.lds.model import LdsAccess

    wave = geo.spec.wave_size
    for rows, reads in ((geo.tile_m, geo.mfmas_m), (geo.tile_n, geo.mfmas_n)):
        slots, stride, stored = lds_floor_plan(rows, geo, stride)
        plans = (
            ("ds_write_b128", stored // geo.threads, False),
            ("ds_read_b128", geo.k_atoms * reads, True),
        )
        for opcode, count, is_read in plans:
            for j in range(count):
                for w in range(geo.threads // wave):
                    accesses = []
                    for lane in range(wave):
                        tid = w * wave + lane
                        chunk = j * geo.threads + tid
                        if is_read:
                            chunk = (j * geo.threads + (tid + j) % geo.threads) % stored
                        accesses.append(
                            LdsAccess(
                                access_id=lane,
                                lane=lane,
                                lds_byte_address=chunk * stride % slots * ACCESS_BYTES,
                                access_width_bytes=ACCESS_BYTES,
                            )
                        )
                    result = predict_lds_conflicts(
                        target=geo.arch,
                        opcode=opcode,
                        wave_size=wave,
                        accesses=accesses,
                    )
                    if {a.classification.value for a in result.accesses} != {"normal"}:
                        return False
    return True


def lds_floor_strides(geo: Geometry) -> tuple[int, ...]:
    """Every stride of :data:`LDS_FLOOR_STRIDES` usable for both operand
    tiles whose LDS accesses the arch's model calls conflict free: the
    candidate floors a run times before it keeps the fastest."""
    usable = []
    for stride in LDS_FLOOR_STRIDES:
        try:
            if _lds_floor_conflict_free(geo, stride):
                usable.append(stride)
        except NotImplementedError:
            continue
    return tuple(usable)


def _coprime(a: int, b: int) -> bool:
    while b:
        a, b = b, a % b
    return a == 1


def build_lds_floor(geo: Geometry, stride: int | None = None) -> KernelDef:
    """Ceiling of ``lds_handoff``: the same number of 16-byte LDS writes and
    reads per repetition, with the same two barriers and the same sum, at
    addresses that cannot conflict.

    Each tile is as many bytes as the block's (so both kernels have the same
    LDS footprint and occupancy) and is addressed in 16-byte slots.
    Consecutive lanes take slots a fixed odd stride apart
    (:func:`lds_floor_plan`), which puts the lanes of every LDS phase on
    distinct address classes, for writes and for reads. Read ``j`` of thread
    ``t`` takes chunk ``j * threads + (t + j) mod threads`` of the stored
    ones, wrapping: every stored chunk is read as often as the block's
    fragments read it, so both kernels produce the same per-workgroup sum,
    and no two reads of a thread are the same access.

    ``stride`` picks the lane stride (default: the first usable one).
    """
    name = "lds_floor" if stride is None else f"lds_floor_s{stride}"
    ctx = _open(f"conv_block_{name}_{geo.config.label}", geo, I32)
    b, atom = ctx.b, geo.atom
    if atom.a_per_lane * geo.elem_bytes != ACCESS_BYTES:
        raise NotImplementedError(
            "lds floor: operand fragments are not 16 bytes for this atom"
        )
    cols_per_chunk = ACCESS_BYTES // geo.elem_bytes
    k_off: list = [ctx.c0]
    c_eb = b.const_i32(geo.elem_bytes)
    c_cols = b.const_i32(cols_per_chunk)
    c_threads = b.const_i32(geo.threads)

    tiles = []
    for rows, row0, rsrc, name, reads in (
        (geo.tile_m, ctx.grid.block_m_off, ctx.a_rsrc, "A_smem", geo.mfmas_m),
        (geo.tile_n, ctx.grid.block_n_off, ctx.b_rsrc, "B_smem", geo.mfmas_n),
    ):
        n = _chunks_per_thread(rows, geo.tile_k, geo, "lds floor")
        slots, tile_stride, stored = lds_floor_plan(rows, geo, stride)
        smem = b.smem_alloc(geo.ir_dtype, (slots, cols_per_chunk), name_hint=name)
        c_span = b.const_i32(geo.tile_k // cols_per_chunk)
        c_stride = b.const_i32(tile_stride)
        c_slots = b.const_i32(slots)

        staged = []
        for e in range(n):
            chunk = b.add(b.const_i32(e * geo.threads), ctx.tid)
            row = b.add(row0, b.div(chunk, c_span))
            col = b.add(b.mul(b.mod(chunk, c_span), c_cols), k_off[0])
            off = b.mul(b.add(b.mul(row, ctx.p_K), col), c_eb)
            v = b.buffer_load_vN(rsrc, off, ctx.c0, geo.ir_dtype, cols_per_chunk)
            staged.append((b.mod(b.mul(chunk, c_stride), c_slots), v))
        read_slots = []
        for j in range(geo.k_atoms * reads):
            lane_rot = b.mod(b.add(ctx.tid, b.const_i32(j)), c_threads)
            chunk = b.mod(
                b.add(b.const_i32(j * geo.threads), lane_rot), b.const_i32(stored)
            )
            read_slots.append(b.mod(b.mul(chunk, c_stride), c_slots))
        tiles.append((smem, staged, read_slots))

    total0 = b.zero_vec(I32, 4)
    for_op = b.scf_for_iter(
        ctx.c0, ctx.p_reps, b.const_i32(1), [("sum", total0)], iv_name="rep"
    )
    with for_op as (_rep, iter_vars):
        total = iter_vars[0]
        for smem, staged, _ in tiles:
            for slot, v in staged:
                b.smem_store_vN(smem, [slot, ctx.c0], v, cols_per_chunk)
        b.sync()
        for smem, _, read_slots in tiles:
            for slot in read_slots:
                frag = b.smem_load_vN(
                    smem, slot, ctx.c0, dtype=geo.ir_dtype, n=cols_per_chunk
                )
                total = _fold(b, total, frag)
        b.sync()
        b.scf_yield(total)
    _store_checksum(ctx, for_op.results[0])
    b.ret()
    return b.kernel


# ---------------------------------------------------------------------
# mfma_inner: MFMAs on register operands
# ---------------------------------------------------------------------


def build_mfma_inner(geo: Geometry) -> KernelDef:
    """The MFMA phase of one K tile on operands already in registers,
    ``reps`` times.

    The loop carries the accumulators as the K loop does and issues, per
    repetition, the MFMAs and scheduling hints of one K tile. ``D`` is the
    fp32 ``[M, N]`` product, ``reps`` times ``A @ B.T``, stored once after
    the loop by the direct epilogue.
    """
    ctx = _open(f"conv_block_mfma_inner_{geo.config.label}", geo, F32)
    b = ctx.b
    schedule = _schedule.SchedulePolicy.for_pipeline(geo.spec.pipeline)
    schedule.emit_prologue(b)
    a_frags, b_frags = _operand_fragments(ctx, k_atoms=geo.k_atoms)
    for_op = b.scf_for_iter(
        ctx.c0, ctx.p_reps, b.const_i32(1), _zero_accs(ctx), iv_name="rep"
    )
    with for_op as (_rep, iter_vars):
        b.scf_yield(*_mfma_k_tile(ctx, schedule, a_frags, b_frags, iter_vars))
    _epilogues.DirectEpilogue(atom=geo.atom, grid=ctx.grid, out_dtype="fp32").store(
        b,
        accs=list(for_op.results),
        addr_fn=_flat_d_addr(ctx),
        d_rsrc=ctx.d_rsrc,
        bounds=(ctx.p_M, ctx.p_N),
    )
    b.ret()
    return b.kernel


def build_mfma_peak(geo: Geometry) -> KernelDef:
    """Ceiling of ``mfma_inner``: the same MFMAs on the same operands in the
    same order, back to back on one accumulator, with no scheduling hint and
    the loop control amortised over :data:`MFMA_PEAK_UNROLL` K tiles.

    This is the rate the matrix unit sustains for the atom, at this grid and
    workgroup size, on the device being measured. What the block adds is
    what the K loop adds: one accumulator per atom position, a back edge per
    K tile and the pipeline's hints. Every atom position of a warp stores
    the one accumulator, so ``D[m, n]`` is ``reps`` times the product of the
    warp's A rows and B rows summed over its atom positions.
    """
    ctx = _open(f"conv_block_mfma_peak_{geo.config.label}", geo, F32)
    b = ctx.b
    a_frags, b_frags = _operand_fragments(ctx, k_atoms=geo.k_atoms)
    acc0 = b.zero_vec_f32(geo.op.srcs[2].frag_len)
    for_op = b.scf_for_iter(
        ctx.c0,
        ctx.p_reps,
        b.const_i32(MFMA_PEAK_UNROLL),
        [("acc", acc0)],
        iv_name="rep",
    )
    with for_op as (_rep, iter_vars):
        acc = iter_vars[0]
        for _ in range(MFMA_PEAK_UNROLL):
            for kk in range(geo.k_atoms):
                for mi in range(geo.mfmas_m):
                    for ni in range(geo.mfmas_n):
                        acc = _igc._emit_mfma(
                            b, geo.atom, a_frags[kk][mi], b_frags[kk][ni], acc
                        )
        b.scf_yield(acc)
    acc = for_op.results[0]
    _epilogues.DirectEpilogue(atom=geo.atom, grid=ctx.grid, out_dtype="fp32").store(
        b,
        accs=[acc] * (geo.mfmas_m * geo.mfmas_n),
        addr_fn=_flat_d_addr(ctx),
        d_rsrc=ctx.d_rsrc,
        bounds=(ctx.p_M, ctx.p_N),
    )
    b.ret()
    return b.kernel


# ---------------------------------------------------------------------
# epilogue_store: accumulators -> global memory
# ---------------------------------------------------------------------


def _epilogue(ctx: _Ctx):
    """The store epilogue the spec selects, constructed as the forward
    builder constructs it."""
    geo, spec = ctx.geo, ctx.geo.spec
    if spec.epilogue == "cshuffle":
        return _epilogues.CShuffleEpilogue.from_grid(
            atom=geo.atom,
            grid=ctx.grid,
            out_dtype=spec.data.dtype_d,
            max_store_vec=geo.store_vec,
            no_alias=spec.cshuffle_no_alias,
        )
    return _epilogues.DirectEpilogue(
        atom=geo.atom, grid=ctx.grid, out_dtype=spec.data.dtype_d
    )


def build_epilogue_store(geo: Geometry) -> KernelDef:
    """The store epilogue, alone, ``reps`` times.

    The accumulators of one K tile are produced once (register operands,
    one pass of MFMAs). Each repetition stores them through the spec's
    epilogue into ``D`` (``[M, N]`` in the output type), rewriting the same
    elements, so the stores stay cache resident and the block times the
    epilogue's own work, not the memory's write rate. Every accumulator
    element passes an optimization barrier inside the loop, so the
    conversion to the output type is redone per repetition as it is per
    workgroup in a conv kernel.
    """
    ctx = _open(f"conv_block_epilogue_store_{geo.config.label}", geo, geo.ir_dtype)
    b = ctx.b
    schedule = _schedule.SchedulePolicy.for_pipeline("mem")
    a_frags, b_frags = _operand_fragments(ctx, k_atoms=geo.k_atoms)
    accs = _mfma_k_tile(
        ctx, schedule, a_frags, b_frags, [acc for _, acc in _zero_accs(ctx)]
    )
    epi = _epilogue(ctx)
    with b.scf_for(ctx.c0, ctx.p_reps, b.const_i32(1), iv_name="rep"):
        fresh = [
            b.vec_pack(
                [
                    b.optimization_barrier(b.vec_extract(acc, i))
                    for i in range(acc.type.count)
                ],
                F32,
            )
            for acc in accs
        ]
        epi.store(
            b,
            accs=fresh,
            addr_fn=_flat_d_addr(ctx),
            d_rsrc=ctx.d_rsrc,
            bounds=(ctx.p_M, ctx.p_N),
        )
    b.ret()
    return b.kernel


# Widest store, in bytes, of each store floor a run races. The widest store
# is not always the fastest way to write a tile: which lanes share a row
# changes with the width, and on some tiles narrower stores write the same
# bytes faster.
STORE_FLOOR_WIDTHS = (16, 8, 4)


def store_floor_widths(geo: Geometry) -> tuple[int, ...]:
    """The widths of :data:`STORE_FLOOR_WIDTHS` that give distinct store
    floors for this geometry (a width above a thread's share is that share)."""
    seen, out = set(), []
    for widest in STORE_FLOOR_WIDTHS:
        try:
            plan = _accesses_per_thread(
                geo.tile_m, geo.tile_n, geo, "store floor", widest
            )
        except NotImplementedError:
            continue
        if plan not in seen and geo.tile_n % (plan[1] // geo.elem_bytes) == 0:
            seen.add(plan)
            out.append(widest)
    return tuple(out)


def build_store_floor(geo: Geometry, widest: int | None = None) -> KernelDef:
    """Ceiling of ``epilogue_store``: the same bytes of ``D`` per repetition,
    written in the widest accesses, at most ``widest`` bytes (default 16),
    that give every thread an equal share, from a register that already
    holds the output type. No conversion, no LDS staging, no barrier, no
    bounds test.

    Every element is written as 1.0, so a ``D`` of ones proves each byte
    was stored.
    """
    name = "store_floor" if widest is None else f"store_floor_w{widest}"
    ctx = _open(f"conv_block_{name}_{geo.config.label}", geo, geo.ir_dtype)
    b = ctx.b
    n, width = _accesses_per_thread(
        geo.tile_m, geo.tile_n, geo, "store floor", widest or ACCESS_BYTES
    )
    cols_per_chunk = width // geo.elem_bytes
    if geo.tile_n % cols_per_chunk:
        raise NotImplementedError(
            f"store floor: a row of {geo.tile_n} outputs is not a whole number "
            f"of {width}-byte stores"
        )
    c_eb = b.const_i32(geo.elem_bytes)
    c_span = b.const_i32(geo.tile_n // cols_per_chunk)
    # 1.0 in fp16 is 0x3C00 and in bf16 0x3F80; packed two per dword.
    one = {"fp16": 0x3C00, "bf16": 0x3F80}[geo.spec.data.dtype_d]
    c_one = b.const_i32(one | (one << 16))
    slots = []
    for e in range(n):
        chunk = b.add(b.const_i32(e * geo.threads), ctx.tid)
        row = b.add(ctx.grid.block_m_off, b.div(chunk, c_span))
        col = b.add(
            ctx.grid.block_n_off,
            b.mul(b.mod(chunk, c_span), b.const_i32(cols_per_chunk)),
        )
        slots.append(b.add(b.mul(row, ctx.p_N), col))
    offsets = [b.mul(slot, c_eb) for slot in slots]
    with b.scf_for(ctx.c0, ctx.p_reps, b.const_i32(1), iv_name="rep"):
        # Opaque per repetition, or the compiler keeps one store of the loop.
        dword = b.optimization_barrier(c_one)
        value = b.vec_pack([dword] * (width // 4), I32)
        for off in offsets:
            b.buffer_store_vN(ctx.d_rsrc, off, ctx.c0, value)
    b.ret()
    return b.kernel


# ---------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class BlockDef:
    """One block: its builder, its ceiling, and the shared helpers it isolates.

    ``helpers`` pairs the ``module:qualname`` of each helper entry point the
    block's timed loop goes through with the number of calls one build makes
    for a geometry. The tooling test substitutes each helper, counts, and
    requires the block's IR to change with it.
    """

    name: str
    build: Callable[[Geometry], KernelDef]
    ceiling_name: str
    build_ceiling: Callable[[Geometry], KernelDef]
    helpers: tuple[tuple[str, Callable[[Geometry], int]], ...]
    summary: str
    ceiling_summary: str
    # Variants of the ceiling for a geometry, by tag: each is built with
    # ``build_ceiling(geo, value)`` and timed, and the fastest is the ceiling.
    ceiling_variants: Callable[[Geometry], dict[str, Any]] | None = None


def _uses_cshuffle(geo: Geometry) -> bool:
    return geo.spec.epilogue == "cshuffle"


BLOCKS: dict[str, BlockDef] = {
    d.name: d
    for d in (
        BlockDef(
            name="tile_load",
            build=build_tile_load,
            ceiling_name="load_floor",
            build_ceiling=build_load_floor,
            helpers=(("rocke.helpers.loads:CoalescedTileLoader.load", lambda geo: 2),),
            summary="global memory -> registers -> LDS, one K tile of A and B",
            ceiling_summary="same bytes read 16 B per lane, nothing stored",
        ),
        BlockDef(
            name="lds_handoff",
            build=build_lds_handoff,
            ceiling_name="lds_floor",
            build_ceiling=build_lds_floor,
            helpers=(
                ("rocke.helpers.loads:CoalescedTileLoader.store_lds", lambda geo: 2),
                (
                    "kernels.common._conv_implicit_gemm_common:_load_mma_operand",
                    lambda geo: geo.k_atoms * (geo.mfmas_m + geo.mfmas_n),
                ),
                ("rocke.helpers.mfma_gemm_inner:decode_mfma_lanes", lambda geo: 1),
            ),
            summary="registers -> LDS tile -> MFMA operand fragments",
            ceiling_summary="same LDS writes and reads at conflict-free addresses",
            ceiling_variants=lambda geo: {
                f"stride{s}": s for s in lds_floor_strides(geo)
            },
        ),
        BlockDef(
            name="mfma_inner",
            build=build_mfma_inner,
            ceiling_name="mfma_peak",
            build_ceiling=build_mfma_peak,
            helpers=(
                (
                    "kernels.common._conv_implicit_gemm_common:_emit_mfma",
                    lambda geo: geo.mfmas_per_k_tile,
                ),
                (
                    "rocke.helpers.schedule:SchedulePolicy.emit_after_mfma_step",
                    lambda geo: geo.k_atoms,
                ),
                ("rocke.helpers.mfma_gemm_inner:decode_mfma_lanes", lambda geo: 1),
            ),
            summary="MFMAs of one K tile on register operands",
            ceiling_summary="same MFMAs back to back on one accumulator",
        ),
        BlockDef(
            name="epilogue_store",
            build=build_epilogue_store,
            ceiling_name="store_floor",
            build_ceiling=build_store_floor,
            helpers=(
                (
                    "rocke.helpers.epilogues:CShuffleEpilogue.store",
                    lambda geo: int(_uses_cshuffle(geo)),
                ),
                (
                    "rocke.helpers.epilogues:DirectEpilogue.store",
                    lambda geo: int(not _uses_cshuffle(geo)),
                ),
            ),
            summary="accumulators -> output type -> global memory",
            ceiling_summary="same bytes stored at full width from a register",
            ceiling_variants=lambda geo: {
                f"width{w}": w for w in store_floor_widths(geo)
            },
        ),
    )
}


def build_block(name: str, config: BlockConfig, arch: str = "gfx950") -> KernelDef:
    """Build block ``name`` for ``config`` on ``arch``."""
    return BLOCKS[name].build(geometry(config, arch))


def build_ceiling(name: str, config: BlockConfig, arch: str = "gfx950") -> KernelDef:
    """Build the ceiling kernel of block ``name`` for ``config`` on ``arch``."""
    return BLOCKS[name].build_ceiling(geometry(config, arch))
