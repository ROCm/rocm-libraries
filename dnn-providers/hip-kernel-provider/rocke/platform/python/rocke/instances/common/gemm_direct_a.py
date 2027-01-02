# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx1201 WMMA GEMM that reads A straight into registers (``pipeline="direct_a"``).

``C[M, N] = A[M, K] @ B[N, K].T`` with the standard ``(A, B, C, M, N, K)`` ABI,
followed by ``(lda, ldb)`` when ``trait.row_strides`` is set.

* Every wave owns its own M rows (``warp_n == 1``), so each wave loads its A
  fragments from global memory in the matrix operand layout. A never enters
  LDS and no A traffic is duplicated between waves.
* B, which the waves of a group share, goes through one LDS buffer. The next B
  tile is stored after the last K atom's LDS reads and before that atom's
  matrix operations, so the overwrite rendezvous runs under matrix work.
* A one-wave group (``warp_m == 1``) shares B with no other wave, so it reads
  its B fragments straight into registers too, one tile ahead like A, when
  both operands' fragments fit the register file
  (:func:`direct_a_direct_b`). Its K loop has no LDS traffic and no barrier.
* A and B are read and C is written through bounded buffer resources. A load
  past the end of A or B reads zero and a store outside C is dropped, which is
  what makes partial M and N tiles correct with no extra code in the loop.
* K is whole 16-element atoms, not whole tiles. The loop runs
  ``ceil(K / tile_k)`` tiles and the K atoms past K load zero from both
  operands, through an out-of-range offset.
* ``trait.row_strides`` adds the row strides of A and B, in elements, as
  kernel arguments. One A fragment load touches 16 rows, and when those rows
  are 16 KiB apart (16-bit elements at a stride that is a multiple of 8192)
  they alias in the caches. A caller that owns the allocation avoids that with
  a padded stride. B's stride matters as much as A's.
* ``trait.split_k = S > 1`` makes the block S groups of ``warp_m`` waves. All
  groups compute the same output tile, each over its own part of K from its
  own B tile, and the groups after the first hand their accumulators to the
  first through LDS before it stores C. A long K loop over an output
  too small to fill the machine gets S times the waves this way, in one
  launch and with the same arguments. The sum of S partial fp32 sums is not
  the sum a single accumulator makes, so C can differ from the unsplit
  kernel's in the last bit.

A and B are FP16 or BF16 (the same type); C is that type or FP32, which stores
the accumulator unrounded.

Launch contract: ``grid = (ceil(N / tile_n), ceil(M / tile_m))``,
``block = spec.block_size``, ``K % 16 == 0``, A and B row strides ``lda`` and
``ldb`` of at least K (exactly K without ``row_strides``), packed C (row
stride N), and every byte span below 2 GiB with M and N rounded up to whole
tiles: ``2 * ceil_tile(M) * lda``, ``2 * ceil_tile(N) * ldb`` and
``c_bytes * M * N``. :func:`direct_a_launch_supported` is that check.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from ...core.arch import ArchTarget
from ...core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType, Value
from ...helpers.grid import super_tile_swizzle_dynamic

__all__ = [
    "build_direct_a_gemm",
    "direct_a_direct_b",
    "direct_a_launch_supported",
    "direct_a_local_prefetch",
    "is_valid_direct_a_spec",
]

_MAX_SPAN_BYTES = (1 << 31) - 1
# A byte offset no span of the launch contract reaches, and that the largest
# in-contract offset can be added to without leaving 32 bits.
_OUT_OF_RANGE = 0x7FFFFFF0
# Accumulators, two A tiles (current and next) and the B fragments held at once
# must leave room for addresses and temporaries in the 256-VGPR file.
_LOCAL_PREFETCH_VGPR_BUDGET = 176
# The same, with the next B tile's vectors a thread holds between its loads
# and its LDS stores and the loop-invariant offsets of every load and store.
# Built kernels use about 28 registers more; past that the allocator spills
# in the K loop.
_VGPR_BUDGET = 228
_AB_DTYPES = {"fp16": F16, "f16": F16, "bf16": BF16}
_F32_NAMES = ("fp32", "f32")


def _c_is_f32(spec) -> bool:
    return spec.data.dtype_c in _F32_NAMES


def _fragment_vgprs(spec, local_prefetch: bool) -> int:
    t = spec.tile
    mm, nn, nk = t.mfmas_per_warp_m, t.mfmas_per_warp_n, t.k_atoms_per_tile_k
    return 8 * mm * nn + 2 * 4 * mm * nk + 4 * nn * (2 if local_prefetch else 1)


def _held_vgprs(spec, local_prefetch: bool) -> int:
    """Registers a thread holds across the K loop: the fragments, the next B
    tile's vectors it copies to LDS, and one offset per A load, B load and B
    store."""
    t = spec.tile
    b_vectors = t.tile_n * t.tile_k // (8 * _group_threads(spec))
    offsets = t.mfmas_per_warp_m * t.k_atoms_per_tile_k + 2 * b_vectors
    return _fragment_vgprs(spec, local_prefetch) + 4 * b_vectors + offsets


def _group_threads(spec) -> int:
    """Threads of one split-K group: ``warp_m`` waves. The block holds
    ``split_k`` groups, each running its own part of K on the same output
    tile."""
    return spec.tile.warp_m * spec.wave_size


def _reduce_lds_bytes(spec) -> int:
    """LDS the split-K groups after the first pass their accumulators through."""
    t = spec.tile
    accs = t.warp_m * t.mfmas_per_warp_m * t.mfmas_per_warp_n
    return (spec.trait.split_k - 1) * accs * spec.wave_size * 8 * 4


def direct_a_direct_b(spec) -> bool:
    """Read B straight into registers, as A is read, instead of through LDS.

    LDS exists to share one copy of the B tile between the waves of a group.
    A one-wave group has no one to share it with, so the copy only adds a
    store, a barrier and a read to every K tile. Taken when the accumulators,
    two tiles of both operands' fragments (current and next) and one offset
    per load fit the register file. Chosen from the tile alone, so a spec
    always builds the same kernel.
    """
    t = spec.tile
    mm, nn, nk = t.mfmas_per_warp_m, t.mfmas_per_warp_n, t.k_atoms_per_tile_k
    held = 8 * mm * nn + (2 * 4 + 1) * nk * (mm + nn)
    return t.warp_m == 1 and held <= _VGPR_BUDGET


def direct_a_local_prefetch(spec) -> bool:
    """Read K atom ``kk + 1``'s B fragments before atom ``kk``'s matrix ops.

    Hides the LDS read latency, at the cost of a second set of B fragments.
    Chosen from the tile alone, so a spec always builds the same kernel. A
    kernel that reads B straight into registers has no LDS reads to hide.
    """
    return (
        not direct_a_direct_b(spec)
        and _fragment_vgprs(spec, True) <= _LOCAL_PREFETCH_VGPR_BUDGET
        and _held_vgprs(spec, True) <= _VGPR_BUDGET
    )


def direct_a_launch_supported(
    spec,
    M: int,
    N: int,
    K: int,
    lda: Optional[int] = None,
    ldb: Optional[int] = None,
) -> Tuple[bool, str]:
    """Host check of the launch contract for runtime sizes ``(M, N, K)``.

    ``lda`` and ``ldb`` are the row strides of A and B in elements; ``None``
    is the packed stride K.
    """
    t = spec.tile
    if min(M, N, K) <= 0:
        return False, "M, N and K must be positive"
    if K % t.warp_tile_k:
        return False, f"K must be a multiple of {t.warp_tile_k}"
    lda = K if lda is None else lda
    ldb = K if ldb is None else ldb
    if min(lda, ldb) < K:
        return False, "the A and B row strides must be at least K"
    if not spec.trait.row_strides and (lda, ldb) != (K, K):
        return False, "A and B must be packed (row stride K) without row_strides"
    pad_m = -(-M // t.tile_m) * t.tile_m
    pad_n = -(-N // t.tile_n) * t.tile_n
    c_bytes = 4 if _c_is_f32(spec) else 2
    if max(2 * pad_m * lda, 2 * pad_n * ldb, c_bytes * M * N) > _MAX_SPAN_BYTES:
        return False, "A, B and C byte spans (whole tiles) must each be below 2 GiB"
    return True, "ok"


def is_valid_direct_a_spec(spec, arch: str = "gfx1201") -> Tuple[bool, str]:
    from .gemm_universal import _atom_frag_lengths, _resolve_mma_op

    t, tr, d = spec.tile, spec.trait, spec.data
    if arch != "gfx1201" or spec.wave_size != 32:
        return False, "direct_a is a gfx1201 wave32 pipeline"
    if d.dtype_a not in _AB_DTYPES or d.dtype_b != d.dtype_a:
        return False, "direct_a requires FP16 or BF16 A and B of the same type"
    if d.dtype_c != d.dtype_a and d.dtype_c not in _F32_NAMES:
        return False, "direct_a requires C in the A/B type or FP32"
    if d.dtype_acc not in ("fp32", "f32") or d.layout != "RCR":
        return False, "direct_a requires an fp32 accumulator and the RCR layout"
    if tr.scheduler != "intrawave" or tr.epilogue != "default":
        return False, "direct_a requires the intrawave scheduler and default epilogue"
    if (t.warp_tile_m, t.warp_tile_n, t.warp_tile_k, t.warp_k) != (16, 16, 16, 1):
        return False, "direct_a requires the 16x16x16 WMMA atom and warp_k=1"
    if t.warp_n != 1:
        return False, "direct_a requires warp_n=1 (each wave owns its M rows)"
    if min(t.tile_m, t.tile_n, t.tile_k, t.warp_m) <= 0:
        return False, "tile dimensions must be positive"
    if t.tile_m % (t.warp_m * 16) or t.tile_n % 16 or t.tile_k % 16:
        return False, "tile must be whole 16x16x16 atoms per wave"
    if tr.split_k < 1 or spec.block_size != tr.split_k * _group_threads(spec):
        return False, "block_size must be split_k groups of warp_m waves"
    if spec.block_size > ArchTarget.from_gfx(arch).max_threads_per_block:
        return False, "the split-K groups exceed the workgroup size"
    direct_b = direct_a_direct_b(spec)
    if not direct_b and (t.tile_n * t.tile_k) % (8 * _group_threads(spec)):
        return False, "the B tile must be whole 8-element vectors per thread"
    if spec.batched or tr.persistent:
        return False, "direct_a does not support batching or persistence"
    if getattr(spec, "_fused_epilogue", None) is not None:
        return False, "direct_a does not support a fused epilogue"
    unsupported = (
        tr.pad_m,
        tr.pad_n,
        tr.pad_k,
        tr.chiplet_swizzle,
        tr.preshuffle_b,
        tr.direct_to_lds,
        tr.dtl_prefetch,
        tr.tdm,
        tr.active_tile_skip,
        tr.lds_store_after_mma,
        tr.lds_db_allow_1wg,
        tr.cshuffle_no_alias,
        tr.split_barrier,
        tr.lds_k_pad,
        tr.ab_load_elem_bytes is not None,
        tr.global_addressing != "legacy",
    )
    if any(unsupported):
        return False, (
            "direct_a takes only group_m, k_stagger, lds_swizzle, row_strides, "
            "split_k and waves_per_eu; partial M/N tiles, the K tail and bounded "
            "addressing are built in"
        )
    if tr.group_m < 0 or tr.k_stagger < 0 or tr.k_stagger_step < 1:
        return (
            False,
            "group_m and k_stagger must be nonnegative, k_stagger_step positive",
        )
    if tr.lds_swizzle and (t.tile_k // 8) & (t.tile_k // 8 - 1):
        return (
            False,
            "lds_swizzle needs a power-of-two count of 8-element slots per row",
        )
    op = _resolve_mma_op(spec, arch)
    if op is None or _atom_frag_lengths(op) != (8, 8, 8):
        return False, "direct_a requires the gfx12 eight-element WMMA fragments"
    b_tiles = 0 if direct_b else 2 * tr.split_k * t.tile_n * t.tile_k
    if not ArchTarget.from_gfx(arch).fits_lds(b_tiles + _reduce_lds_bytes(spec)):
        return False, "the B tiles and the split-K exchange exceed the LDS capacity"
    if not direct_b and _held_vgprs(spec, False) > _VGPR_BUDGET:
        return False, "the tile's accumulators and fragments exceed the VGPR file"
    return True, "ok"


def build_direct_a_gemm(spec, arch: str = "gfx1201") -> KernelDef:
    from .gemm_universal import (
        _atom_frag_lengths,
        _emit_mma,
        _emit_zero_acc_op,
        _resolve_mma_op,
        wmma_lds_swizzle_row_shift,
    )

    ok, why = is_valid_direct_a_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid GEMM spec: {why}")
    t, tr = spec.tile, spec.trait
    op = _resolve_mma_op(spec, arch)
    _, _, c_len = _atom_frag_lengths(op)
    mm, nn, nk = t.mfmas_per_warp_m, t.mfmas_per_warp_n, t.k_atoms_per_tile_k
    local_prefetch = direct_a_local_prefetch(spec)

    b = IRBuilder(spec.kernel_name())
    b.fence_barriers = "compiler"
    b.kernel.attrs["max_workgroup_size"] = spec.block_size
    if tr.waves_per_eu is not None:
        b.kernel.attrs["waves_per_eu"] = tr.waves_per_eu
    ab_type = _AB_DTYPES[spec.data.dtype_a]
    c_f32 = _c_is_f32(spec)
    c_type = F32 if c_f32 else ab_type
    A = b.param("A", PtrType(ab_type, "global"), noalias=True, readonly=True, align=16)
    B = b.param("B", PtrType(ab_type, "global"), noalias=True, readonly=True, align=16)
    C = b.param("C", PtrType(c_type, "global"), noalias=True, writeonly=True, align=16)
    M = b.param("M", I32)
    N = b.param("N", I32)
    K = b.param("K", I32)
    # Row strides of A and B in elements; K when both are packed.
    lda = b.param("lda", I32) if tr.row_strides else K
    ldb = b.param("ldb", I32) if tr.row_strides else K

    zero = b.const_i32(0)
    two = b.const_i32(2)
    c_bytes = b.const_i32(4 if c_f32 else 2)
    bk = b.const_i32(t.tile_k)
    far = b.const_i32(_OUT_OF_RANGE)
    tid = b.thread_id_x()
    wave = b.div(tid, b.const_i32(spec.wave_size))
    lane = b.mod(tid, b.const_i32(spec.wave_size))
    # Split-K: the block is ``split_k`` groups of ``warp_m`` waves. Every group
    # computes the same output tile over its own part of K, from its own B
    # tile in LDS; the groups after the first then pass their accumulators to
    # the first, which stores C.
    #
    # Each group runs the same count of whole tiles, ``k_whole`` elements, and
    # the elements they leave (fewer than ``split`` tiles) go one tile to each
    # group as its last, masked, tile. So the loop bounds are the same in
    # every group and only the prologue and that one trip carry masks.
    split = tr.split_k
    group_threads = _group_threads(spec)
    group: Optional[Value] = None
    group_tid = tid
    wave_in_group = wave
    k_first: Optional[Value] = None
    lds_row: Optional[Value] = None
    first_shift: Optional[Value] = None
    tail_shift: Optional[Value] = None
    k_limit = K
    k_whole = K
    if split > 1:
        group = b.div(wave, b.const_i32(t.warp_m))
        group_tid = b.mod(tid, b.const_i32(group_threads))
        wave_in_group = b.mod(wave, b.const_i32(t.warp_m))
        k_whole = b.mul(b.div(K, b.const_i32(split * t.tile_k)), bk)
        k_first = b.to_sgpr_u32(b.mul(group, k_whole))
        # Loads count K from the group's first element; this is where K ends.
        k_limit = b.to_sgpr_u32(b.sub(K, b.mul(group, k_whole)))
        group_tile = b.mul(group, bk)
        # From a group's position after its whole tiles to its tail tile.
        tail_shift = b.to_sgpr_u32(
            b.add(b.mul(b.sub(b.const_i32(split - 1), group), k_whole), group_tile)
        )
        # With no whole tiles the first tile is the tail tile.
        first_shift = b.to_sgpr_u32(b.select(b.cmp_eq(k_whole, zero), group_tile, zero))
        lds_row = b.mul(group, b.const_i32(t.tile_n))
    warp_m = b.mul(wave_in_group, b.const_i32(mm * t.warp_tile_m))

    def plus(value: Value, extra: Optional[Value]) -> Value:
        return value if extra is None else b.add(value, extra)

    # Whole and partial tiles: the grid is ceil(extent / tile).
    n_tiles = b.div(b.add(N, b.const_i32(t.tile_n - 1)), b.const_i32(t.tile_n))
    flat_wg = b.add(b.mul(b.block_id_y(), n_tiles), b.block_id_x())
    if tr.group_m:
        m_tiles = b.div(b.add(M, b.const_i32(t.tile_m - 1)), b.const_i32(t.tile_m))
        raster = super_tile_swizzle_dynamic(
            b, flat_wg, num_pid_m=m_tiles, num_pid_n=n_tiles, wgm=tr.group_m
        )
        pid_m, pid_n = raster.row, raster.col
    else:
        pid_m, pid_n = b.block_id_y(), b.block_id_x()
    block_m = b.to_sgpr_u32(b.mul(pid_m, b.const_i32(t.tile_m)))
    block_n = b.to_sgpr_u32(b.mul(pid_n, b.const_i32(t.tile_n)))

    # Bounded resources. The launch contract keeps every byte count in i32.
    # A strided operand ends with its last row's K elements.
    def span_bytes(rows: Value, stride: Value) -> Value:
        if not tr.row_strides:
            return b.mul(b.mul(rows, K), two)
        last_row = b.mul(b.sub(rows, b.const_i32(1)), stride)
        return b.mul(b.add(last_row, K), two)

    a_rsrc = b.buffer_rsrc(A, span_bytes(M, lda))
    b_rsrc = b.buffer_rsrc(B, span_bytes(N, ldb))
    c_rsrc = b.buffer_rsrc(C, b.mul(b.mul(M, N), c_bytes))

    a_row, a_k = op.a_layout().coord(b, lane, 0)
    b_k, b_col = op.b_layout().coord(b, lane, 0)

    # Loop-invariant byte offsets of this lane's A fragments (K offset excluded).
    a_base: List[Value] = []
    for kk in range(nk):
        for mi in range(mm):
            row = b.add(
                b.add(b.add(block_m, warp_m), b.const_i32(mi * t.warp_tile_m)), a_row
            )
            col = plus(b.add(a_k, b.const_i32(kk * t.warp_tile_k)), k_first)
            a_base.append(b.mul(b.add(b.mul(row, lda), col), two))

    # A one-wave group reads its B fragments the same way (K offset excluded).
    direct_b = direct_a_direct_b(spec)
    b_frag_base: List[Value] = []
    if direct_b:
        for kk in range(nk):
            for ni in range(nn):
                row = b.add(b.add(block_n, b.const_i32(ni * t.warp_tile_n)), b_col)
                col = plus(b.add(b_k, b.const_i32(kk * t.warp_tile_k)), k_first)
                b_frag_base.append(b.mul(b.add(b.mul(row, ldb), col), two))

    # Otherwise B goes through LDS. This thread's share of the B tile copy:
    # 8-element vectors, row-major.
    slots = t.tile_k // 8
    swizzle_shift = wmma_lds_swizzle_row_shift(2 * t.tile_k)

    def swizzle(col: Value, row: Value) -> Value:
        if not tr.lds_swizzle:
            return col
        key = b.lshr(row, b.const_i32(swizzle_shift)) if swizzle_shift else row
        return b.xor(col, b.shl(b.mod(key, b.const_i32(slots)), b.const_i32(3)))

    # When the block holds whole rows of vectors, a thread's vectors all sit
    # at one K column, so one comparison per tile masks all of them.
    one_b_col = group_threads % slots == 0
    b_smem = None
    b_base: List[Value] = []
    b_cols: List[Value] = []
    b_dest: List[Tuple[Value, Value]] = []
    if not direct_b:
        b_smem = b.smem_alloc(ab_type, [split * t.tile_n, t.tile_k], name_hint="B_smem")
        for e in range(t.tile_n * t.tile_k // (8 * group_threads)):
            vi = b.add(b.const_i32(e * group_threads), group_tid)
            row = b.div(vi, b.const_i32(slots))
            col = b.mul(b.mod(vi, b.const_i32(slots)), b.const_i32(8))
            b_base.append(
                b.mul(plus(b.add(b.mul(b.add(block_n, row), ldb), col), k_first), two)
            )
            b_cols.append(col)
            b_dest.append((plus(row, lds_row), swizzle(col, row)))

    # K as whole tiles. The whole tiles run first, in the stagger's order, and
    # a partial last tile after them, so only the prologue and one loop trip
    # pay for the masks. ``k_wrap`` is the whole-tile range the stagger walks,
    # one tile when K has none.
    if split > 1:
        leftover = b.sub(K, b.mul(k_whole, b.const_i32(split)))
        k_floor = k_whole
        k_ceil = b.add(k_whole, b.select(b.cmp_gt(leftover, zero), bk, zero))
    else:
        k_ceil = b.mul(b.div(b.add(K, b.const_i32(t.tile_k - 1)), bk), bk)
        k_floor = b.mul(b.div(K, bk), bk)
    k_wrap = b.select(b.cmp_lt(k_floor, bk), bk, k_floor)

    stagger: Optional[Value] = None
    if tr.k_stagger:
        stagger = b.to_sgpr_u32(
            b.mod(
                b.mul(
                    b.mod(flat_wg, b.const_i32(tr.k_stagger)),
                    b.const_i32(tr.k_stagger_step * t.tile_k),
                ),
                k_wrap,
            )
        )

    def k_tile(k: Value) -> Value:
        if stagger is None:
            return k
        shifted = b.add(k, stagger)
        return b.select(b.cmp_ge(shifted, k_wrap), b.sub(shifted, k_wrap), shifted)

    def load_fragments(
        k: Value, partial: bool = False, shift: Optional[Value] = None
    ) -> List[Value]:
        """The tile's A fragments, followed by its B fragments when B is read
        straight into registers."""
        if shift is not None:
            k = b.add(k, shift)
        k_bytes = b.mul(k, two)
        offsets = [k_bytes] * nk
        if partial:
            # One scalar offset per K atom: the tile's, or out of range past K.
            # A split-K tail tile can lie wholly past K.
            for kk in range(0 if split > 1 else 1, nk):
                inside = b.cmp_lt(b.add(k, b.const_i32(kk * t.warp_tile_k)), k_limit)
                offsets[kk] = b.select(inside, k_bytes, far)
        fragments = [
            b.buffer_load_vN(a_rsrc, base, offsets[index // mm], ab_type, 8)
            for index, base in enumerate(a_base)
        ]
        fragments += [
            b.buffer_load_vN(b_rsrc, base, offsets[index // nn], ab_type, 8)
            for index, base in enumerate(b_frag_base)
        ]
        return fragments

    def load_b(
        k: Value, partial: bool = False, shift: Optional[Value] = None
    ) -> List[Value]:
        if shift is not None:
            k = b.add(k, shift)
        k_bytes = b.mul(k, two)
        if not partial:
            return [
                b.buffer_load_vN(b_rsrc, base, k_bytes, ab_type, 8) for base in b_base
            ]
        left = b.sub(k_limit, k)
        inside = b.cmp_lt(b_cols[0], left) if one_b_col else None
        out = []
        for base, col in zip(b_base, b_cols):
            keep = inside if one_b_col else b.cmp_lt(col, left)
            offset = b.select(keep, base, far)
            out.append(b.buffer_load_vN(b_rsrc, offset, k_bytes, ab_type, 8))
        return out

    def store_b(values: Sequence[Value]) -> None:
        for (row, col), value in zip(b_dest, values):
            b.smem_store_vN(b_smem, [row, col], value, 8)

    def read_b(kk: int) -> List[Value]:
        fragments = []
        for ni in range(nn):
            row = b.add(b.const_i32(ni * t.warp_tile_n), b_col)
            col = swizzle(b.add(b_k, b.const_i32(kk * t.warp_tile_k)), row)
            fragments.append(
                b.smem_load_vN(b_smem, plus(row, lds_row), col, dtype=ab_type, n=8)
            )
        return fragments

    def compute(
        fragments: Sequence[Value], accs: Sequence[Value], overwrite=None
    ) -> List[Value]:
        out = list(accs)
        if direct_b:
            b_fragments = fragments[nk * mm :]
            for kk in range(nk):
                for mi in range(mm):
                    for ni in range(nn):
                        index = mi * nn + ni
                        out[index] = _emit_mma(
                            b,
                            op,
                            fragments[kk * mm + mi],
                            b_fragments[kk * nn + ni],
                            out[index],
                        )
            return out
        current = read_b(0) if local_prefetch else None
        for kk in range(nk):
            bb = current if local_prefetch else read_b(kk)
            following = None
            if local_prefetch and kk + 1 < nk:
                following = read_b(kk + 1)
                b.sched_barrier(0)
            if overwrite is not None and kk == nk - 1:
                b.sched_barrier(0)
                overwrite()
                b.sched_barrier(0)
            for mi in range(mm):
                for ni in range(nn):
                    index = mi * nn + ni
                    out[index] = _emit_mma(
                        b, op, fragments[kk * mm + mi], bb[ni], out[index]
                    )
            if local_prefetch:
                b.sched_barrier(0)
                current = following
        return out

    def fragment_names(tag: str = "") -> List[str]:
        # A name ending in '_<digits>' is the form the builder gives the values
        # it names, so the index follows the letters directly (a0, a_odd0).
        lead_a = f"a_{tag}" if tag else "a"
        lead_b = f"b_{tag}" if tag else "b"
        names = [f"{lead_a}{i}" for i in range(len(a_base))]
        return names + [f"{lead_b}{i}" for i in range(len(b_frag_base))]

    # The first tile is the partial one when K is shorter than a tile.
    first_k = k_tile(zero)
    first = load_fragments(first_k, partial=True, shift=first_shift)
    if not direct_b:
        store_b(load_b(first_k, partial=True, shift=first_shift))
    acc_init = _emit_zero_acc_op(b, op)
    frag_count = len(first)
    args = list(zip(fragment_names(), first))
    args += [(f"acc{i}", acc_init) for i in range(mm * nn)]

    def step(
        progress: Value,
        current: Sequence[Value],
        accs: Sequence[Value],
        partial: bool = False,
    ):
        """One K tile: fetch the next tile, then compute the current one."""
        following = b.add(progress, bk)
        next_k = following if partial else k_tile(following)
        shift = tail_shift if partial else None
        if direct_b:
            # Nothing is shared between waves: no rendezvous in the loop.
            fetched = load_fragments(next_k, partial, shift)
            b.sched_barrier(0)
            updated = compute(current, accs)
            b.sched_barrier(0)
            return fetched, updated
        # Publish this tile's B before any wave reads it.
        b.sync()
        fetched = load_fragments(next_k, partial, shift)
        pending = load_b(next_k, partial, shift)
        b.sched_barrier(0)

        def overwrite() -> None:
            # Every wave has drained its last LDS reads of this tile.
            b.sync()
            store_b(pending)

        updated = compute(current, accs, overwrite)
        b.sched_barrier(0)
        return fetched, updated

    def one_tile_loop(start: Value, stop: Value, carried_in, tag: str, partial: bool):
        loop_args = list(zip(fragment_names(tag), carried_in[:frag_count]))
        loop_args += [
            (f"acc_{tag}{i}", value) for i, value in enumerate(carried_in[frag_count:])
        ]
        loop = b.scf_for_iter(
            start, stop, bk, loop_args, iv_name=f"k_{tag}", elide_trailing_barrier=False
        )
        with loop as (progress, carried):
            a_1, acc_1 = step(
                progress, carried[:frag_count], carried[frag_count:], partial
            )
            b.scf_yield(*a_1, *acc_1)
        return loop.results

    # Two K tiles per iteration. The fragments fetched in the second half are
    # the loop-carried ones, and the first half's registers are free by
    # then, so the back edge needs no register copies. A one-tile loop covers
    # an odd remainder, another fetches a partial last tile (at most one trip
    # each), and the last tile is computed after them.
    two_bk = b.const_i32(2 * t.tile_k)
    span = b.sub(k_wrap, bk)
    paired = b.mul(b.div(span, two_bk), two_bk)
    loop = b.scf_for_iter(
        zero, paired, two_bk, args, iv_name="k_progress", elide_trailing_barrier=False
    )
    with loop as (progress, carried):
        a_1, acc_1 = step(progress, carried[:frag_count], carried[frag_count:])
        a_2, acc_2 = step(b.add(progress, bk), a_1, acc_1)
        b.scf_yield(*a_2, *acc_2)
    odd = one_tile_loop(paired, span, loop.results, "odd", False)
    final = one_tile_loop(span, b.sub(k_ceil, bk), odd, "tail", True)
    if not direct_b:
        b.sync()
    result = compute(final[:frag_count], final[frag_count:])

    is_first = None
    if split > 1:
        # One row per sending wave's accumulator, 8 floats per lane.
        accs_per_wave = mm * nn
        exchange = b.smem_alloc_f32(
            [(split - 1) * t.warp_m * accs_per_wave, spec.wave_size * c_len],
            name_hint="splitk_acc",
        )
        four = c_len // 2
        lane_col = b.mul(lane, b.const_i32(c_len))
        is_first = b.cmp_eq(group, zero)
        # The LDS pool hands the exchange the bytes of the B tiles: every wave
        # must have drained its last B reads before a sender overwrites them.
        if not direct_b:
            b.sync()
        with b.scf_if(b.cmp_gt(group, zero)):
            sender = b.add(
                b.mul(b.sub(group, b.const_i32(1)), b.const_i32(t.warp_m)),
                wave_in_group,
            )
            for index, acc in enumerate(result):
                row = b.add(
                    b.mul(sender, b.const_i32(accs_per_wave)), b.const_i32(index)
                )
                for half in range(2):
                    part = b.vec_pack(
                        [b.vec_extract(acc, half * four + i) for i in range(four)],
                        F32,
                    )
                    col = b.add(lane_col, b.const_i32(half * four))
                    b.smem_store_vN_f32(exchange, [row, col], part, four)
        b.sync()
        # Every group adds; only the first group's sums are stored.
        summed = []
        for index, acc in enumerate(result):
            for g in range(split - 1):
                row = b.add(
                    b.mul(
                        b.add(b.const_i32(g * t.warp_m), wave_in_group),
                        b.const_i32(accs_per_wave),
                    ),
                    b.const_i32(index),
                )
                halves = [
                    b.smem_load_vN_f32(
                        exchange, row, b.add(lane_col, b.const_i32(half * four)), n=four
                    )
                    for half in range(2)
                ]
                acc = b.fadd(acc, b.vec_concat(*halves))
            summed.append(acc)
        result = summed

    # Accumulator scatter. Each slot's (row, col) comes from the op's C layout.
    # A cell outside C gets an out-of-range byte offset, which the buffer
    # store drops: that is the whole partial-tile epilogue.
    oob = b.const_i32(-1)
    c_map = op.c_layout()
    m_base = b.add(block_m, warp_m)
    store = {
        F32: b.buffer_store_f32,
        F16: b.buffer_store_f16,
        BF16: b.buffer_store_bf16,
    }[c_type]
    flat = 0
    for mi in range(mm):
        atom_m = b.add(m_base, b.const_i32(mi * t.warp_tile_m))
        for ni in range(nn):
            acc = result[flat]
            flat += 1
            atom_n = b.add(block_n, b.const_i32(ni * t.warp_tile_n))
            values = acc if c_f32 else b.vec_cast_f32_to(acc, c_type)
            for slot in range(c_len):
                row_in_atom, col_in_atom = c_map.coord(b, lane, slot)
                row = b.add(atom_m, row_in_atom)
                col = b.add(atom_n, col_in_atom)
                inside = b.land(b.cmp_lt(row, M), b.cmp_lt(col, N))
                if is_first is not None:
                    inside = b.land(inside, is_first)
                offset = b.mul(b.add(b.mul(row, N), col), c_bytes)
                store(
                    c_rsrc,
                    b.select(inside, offset, oob),
                    zero,
                    b.vec_extract(values, slot),
                )
    return b.kernel
