# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tile loaders: global memory -> LDS.

Two strategies are exposed, both with the same authoring surface:

* `CoalescedTileLoader` — the classic two-step pattern. Each lane issues
  a `<load_vec x half>` `buffer_load`/`global_load` from DRAM into a
  register, then a matching `smem_store_vN_f16` writes that register to
  LDS. The compiler hides DRAM latency by interleaving the load
  instructions with whatever follows. This is the "compv3"-grade
  pipeline and is what the dsl/01-08 GEMM/conv ladder uses today.

* `AsyncTileLoader` — the compv4-grade pipeline. Issues
  `raw_ptr_buffer_load_lds` so the DRAM→LDS hop happens in hardware
  without a register intermediate. The intrinsic writes
  *lane-contiguous* bytes: lane `i` of a wave deposits its payload at
  `lds_addr + i * size_bytes`. Each call moves `dwords ∈ {1, 3, 4}`
  dwords per lane (so 4, 12, or 16 bytes per lane), capped per arch by
  `ArchTarget.async_lds_max_dwords` — only CDNA4 (gfx950) has the 3/4
  forms, CDNA3 (gfx942) is dword-only. Completion is signalled via the
  VMEM counter, so consumers must drop an `s_waitcnt(vmcnt=0)` before
  reading the LDS.

Both loaders share the same authoring contract:

  - Input: a 2D tile `(tile_rows, tile_cols)` of fp16 elements, a
    block-level thread count, an LDS allocation, and a *descriptor*
    that maps `(row, col) -> (linear_element_offset, valid_predicate)`.
  - Output: the LDS is filled with the tile in the layout
    `LDS[row, col] = global[block_row_off + row, block_col_off + col]`
    for `row ∈ [0, tile_rows), col ∈ [0, tile_cols)`. The MFMA helpers
    consume that layout directly.

The descriptor argument is what makes this layer convolution-aware:
the loader does not care whether `(row, col) -> NHWC linear offset`
comes from a naive `row * K + col` formula, a coordinate-transform DAG,
or a hand-rolled implicit-GEMM mapping. The loader only sees a
callback `descriptor(b, row, col) -> (off_elements, valid_or_None)`.

`AsyncTileLoader` enforces the lane-contiguous LDS contract by
*requiring* a non-swizzled LDS destination — exactly the runbook §6.3
caveat. If you need a swizzled layout you must express the swizzle in
the *address arithmetic of the consumer* (i.e. in the MFMA's LDS
read), not by handing the intrinsic a swizzled destination pointer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from ..core.ir import (
    F16,
    I32,
    I64,
    IRBuilder,
    PtrType,
    SmemType,
    Type,
    Value,
    VectorType,
    type_bits,
)


# A descriptor callback maps (row, col) in the tile-local coordinate
# system to (element_offset_in_global_array, valid_predicate). The
# returned offset is in *elements*; the loader scales by the element
# size in bytes when feeding it to a buffer_load voffset. `valid` is an
# i1 Value (or `None` to mean "always in-bounds").
DescriptorFn = Callable[[IRBuilder, Value, Value], Tuple[Value, Optional[Value]]]

# RegTransposeTileLoader's run descriptor: (row, first K column) -> the
# (offset, valid) pairs of the REGT_K_RUN consecutive K columns of a unit.
RunDescriptorFn = Callable[
    [IRBuilder, Value, Value], List[Tuple[Value, Optional[Value]]]
]

# Bytes per element for the dtypes CoalescedTileLoader / AsyncTileLoader support.
_ELEM_BYTES: dict = {"f16": 2, "bf16": 2, "f32": 4, "i32": 4}


def lds_col_xor_params(tile_cols: int, chunk: int = 8) -> Tuple[int, int, int, int]:
    """``(row_shift, chunk_mask, chunk_log2, flip_shift)`` of the conflict-free
    XOR swizzle of an unpadded ``[rows][tile_cols]`` LDS tile read in
    ``chunk``-element runs (16-bit elements, so a chunk is 16 bytes).

    A row holds ``C = tile_cols // chunk`` chunks. The chunk index is XORed
    with ``((row >> row_shift) & chunk_mask) ^ ((row >> flip_shift) & 1)``,
    ``row_shift = log2(8 // C)`` (0 from C = 8 on). Whether one LDS cycle
    serves 8 lanes x 16 B (32 banks) or 16 lanes x 16 B (64 banks), the
    consecutive rows a ``ds_load_b128`` phase reads at one chunk then land on
    distinct banks, and so do the chunks a row-major store phase writes: the
    first term separates the rows of an 8-row group, the bit-3 flip separates
    the two 8-row halves of a 16-row group. Only row bits 0-3 are read, so a
    16-row-aligned fragment can take the term from its lane's in-atom row.
    Needs ``C`` a power of two, at least 2 and at most 16.

    The bank claim above is made, and tested, only for 16-byte chunks: the
    default ``chunk = 8`` of 16-bit elements. Any other power-of-two ``chunk``
    still gives a valid swizzle (each row a permutation of its own columns, so
    stores and reads stay in the row), but no conflict-freedom is claimed for
    it; check the banks of such a layout before relying on it.

    This is the row/column form of the XOR swizzle, for a loader that stores
    from registers into a row of 2 to 16 chunks (16 to 128 columns at the
    default chunk), whatever the row count.
    :data:`rocke.helpers.layouts.XOR_SWIZZLE_TABLE` (behind
    ``LdsLayout.xor_swizzled``) is the byte-offset form, one entry per fixed
    MFMA-atom tile shape (five shapes); it cannot describe those tile widths
    and heights, which is why the two coexist. A tile uses one or the other, never
    both, and its producer and consumer must use the same one.
    """
    if chunk < 1 or chunk & (chunk - 1):
        raise ValueError(f"LDS XOR swizzle chunk must be a power of two, got {chunk}")
    c = tile_cols // chunk
    if c < 2 or tile_cols % chunk or c & (c - 1) or c > 16:
        raise ValueError(f"no LDS XOR swizzle for {tile_cols} columns of {chunk}")
    rows_per_cycle = max(1, 8 // c)
    return rows_per_cycle.bit_length() - 1, c - 1, chunk.bit_length() - 1, 3


def swizzle_lds_col(b: IRBuilder, row: Value, col: Value, col_xor) -> Value:
    """``col ^ ((((row >> row_shift) & chunk_mask) ^ ((row >> flip_shift) & 1))
    << chunk_log2)``: the physical LDS column of logical column ``col`` of tile
    row ``row`` (both i32). ``col_xor`` is a :func:`lds_col_xor_params` tuple.
    Writers (:attr:`CoalescedTileLoader.col_xor`) and readers must use the same
    tuple."""
    row_shift, chunk_mask, chunk_log2, flip_shift = col_xor
    r = b.lshr(row, b.const_i32(row_shift)) if row_shift else row
    sel = b.land(r, b.const_i32(chunk_mask))
    flip = b.land(b.lshr(row, b.const_i32(flip_shift)), b.const_i32(1))
    sel = b.xor(sel, flip)
    return b.xor(col, b.shl(sel, b.const_i32(chunk_log2)))


# The two admissible ``vector_axis`` values.  Kept as a module constant so the
# validation in ``choose_vec`` (classmethod entry point) and ``__post_init__``
# (direct-construction entry point) can never drift.
_VALID_VECTOR_AXES = ("col", "row")


@dataclass(frozen=True)
class CoalescedTileLoader:
    """Sync coalesced global -> LDS load plan for a 2D tile.

    The kernel calls `load(b, ...)` per K-iteration. The loader picks a
    `load_vec` (elements per thread per chunk) that distributes the tile
    evenly across `block_size` threads with the widest possible
    natural alignment, then emits the per-thread for-loop that issues
    `vecs_per_thread = (tile_rows * tile_cols) / load_vec / block_size`
    chunks per thread.

    `elem_dtype` controls the element type used for both the buffer load
    (byte-offset scaling) and the smem store (IR type).  Defaults to
    F16 for backward compatibility.

    The `descriptor` callback is the only place addressing changes
    across kernels. The same loader handles plain GEMM (`row * K +
    col`) and implicit-GEMM conv (`A_desc.offset(row, col)`).
    """

    tile_rows: int
    tile_cols: int
    block_size: int
    load_vec: int  # elements per thread per chunk
    elem_dtype: Type = F16
    use_buffer_rsrc: bool = (
        True  # use buffer_load_vN (bounds-checked); False uses raw ptr
    )
    oob_sentinel: int = (1 << 31) - 1  # voffset used when valid=False (clamped to 0)
    # Which tile axis the ``load_vec`` contiguous run lies along.
    #   "col" (default): each thread reads ``load_vec`` consecutive *columns*
    #     at one row — the classic GEMM/conv layout where the reduction (K)
    #     axis is the innermost/contiguous tensor dimension.
    #   "row": each thread reads ``load_vec`` consecutive *rows* at one column,
    #     then scatters them into LDS at ``[row+i, col]`` (a transpose-on-store).
    #     Use this when the contiguous tensor dimension is the tile's *free*
    #     (M/N) axis rather than the reduction axis — e.g. wgrad, where dY is
    #     NHWK (K = free = stride-1) and X is NHWC (C = free-inner = stride-1)
    #     while the reduction K_wg = N*Ho*Wo is strided. Loading along the free
    #     axis keeps the global read coalesced + vectorised; the consumer still
    #     reads the row-major ``(M/N, K)`` LDS tile K-contiguously, unchanged.
    vector_axis: str = "col"
    # P33: when the descriptor's K axis is internally a (K0, K1) split
    # (e.g. implicit-GEMM ``K0=R*S × K1=C`` for NHWC convs), set
    # ``inner_dim`` to the K1 extent. The loader keeps emitting one
    # contiguous load per thread per chunk but the consumer-side
    # MFMA loop iterates ``kk`` over K1 only — letting redundant
    # ``embed(h, w)`` valid-checks (loop-invariant over the C inner
    # dim) hoist out of the loop. ``None`` (default) is the legacy
    # flat-K behaviour.
    inner_dim: Optional[int] = None
    # XOR-swizzled LDS columns: a :func:`lds_col_xor_params` tuple
    # ``(row_shift, chunk_mask, chunk_log2, flip_shift)``. Every LDS store
    # writes logical ``[row, col]`` to ``[row, swizzle_lds_col(row, col)]``,
    # which permutes the ``2**chunk_log2``-element chunks of each row by a
    # row-dependent XOR, so an unpadded tile is read and written without bank
    # conflicts (no K pad, less LDS per workgroup). The consumer must read
    # through the same map. Each row must hold whole XOR groups (the
    # ``2**bit_length(chunk_mask | 1)`` chunks the XOR values span) and the
    # shifts must fit an i32. In ``"col"`` mode ``load_vec`` must divide the
    # chunk (a vector never straddles two chunks); in ``"row"`` mode each
    # scattered element takes its own row's XOR. ``None`` (default):
    # unswizzled, byte-identical to the historical stores.
    col_xor: Optional[Tuple[int, int, int, int]] = None

    def __post_init__(self) -> None:
        # Fail fast on a mistyped ``vector_axis`` (e.g. "Row"): silently falling
        # through to the "col" branch would change the (row, col) decode and be
        # very hard to diagnose.  Valid paths are untouched, so byte-identity of
        # every existing loader is preserved.
        if self.vector_axis not in _VALID_VECTOR_AXES:
            raise ValueError(
                f"CoalescedTileLoader: vector_axis must be one of "
                f"{_VALID_VECTOR_AXES}, got {self.vector_axis!r}"
            )
        if self.col_xor is not None:
            if len(self.col_xor) != 4 or any(
                isinstance(x, bool) or not isinstance(x, int) or x < 0
                for x in self.col_xor
            ):
                raise ValueError(
                    "CoalescedTileLoader: col_xor must be a lds_col_xor_params "
                    f"tuple of four non-negative ints, got {self.col_xor!r}"
                )
            row_shift, chunk_mask, chunk_log2, flip_shift = self.col_xor
            # swizzle_lds_col shifts i32 values by these amounts; a shift by
            # 32 or more is poison in LLVM IR.
            if row_shift > 31 or flip_shift > 31 or chunk_log2 > 30:
                raise ValueError(
                    "CoalescedTileLoader: col_xor shifts must fit an i32 "
                    "(row_shift and flip_shift at most 31, chunk_log2 at most 30), "
                    f"got {self.col_xor!r}"
                )
            # The chunk index is XORed with (row term & chunk_mask) ^ flip bit,
            # i.e. with values below `group`, which permutes aligned groups of
            # `group` chunks. Every row must hold whole groups, or a store
            # leaves its row (or the tile).
            chunk = 1 << chunk_log2
            chunks = self.tile_cols // chunk
            group = 1 << (chunk_mask | 1).bit_length()
            if self.tile_cols % chunk or chunks < group or chunks % group:
                raise ValueError(
                    f"CoalescedTileLoader: col_xor permutes groups of {group} "
                    f"chunks of {chunk} columns, but a {self.tile_cols}-column "
                    "row does not hold whole groups"
                )
            if self.vector_axis == "col" and chunk % self.load_vec:
                raise ValueError(
                    f"CoalescedTileLoader: col_xor needs load_vec ({self.load_vec}) "
                    f"to divide its {chunk}-column chunk"
                )

    @classmethod
    def choose_vec(
        cls,
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        max_vec: int = 8,
        vector_axis: str = "col",
    ) -> int:
        """Pick the widest `load_vec` that distributes evenly.

        Conditions, in order (``axis`` is the axis the contiguous run lies
        along — ``tile_cols`` in ``"col"`` mode, ``tile_rows`` in ``"row"``):
          1. `axis % vec == 0` (no partial chunk at the end).
          2. `(tile_rows * tile_cols) % (vec * block_size) == 0` (every
             thread does the same number of chunks).
          3. `(tile_rows * tile_cols) / vec >= block_size` (at least
             one chunk per thread per phase — otherwise some threads
             would be idle).
        """
        if vector_axis not in _VALID_VECTOR_AXES:
            raise ValueError(
                f"choose_vec: vector_axis must be one of {_VALID_VECTOR_AXES}, "
                f"got {vector_axis!r}"
            )
        axis = tile_rows if vector_axis == "row" else tile_cols
        v = max_vec
        while v >= 1:
            if (
                axis % v == 0
                and (tile_rows * tile_cols) // v >= block_size
                and ((tile_rows * tile_cols) // v) % block_size == 0
            ):
                return v
            v //= 2
        raise ValueError(
            f"no usable load_vec for tile {tile_rows}x{tile_cols} "
            f"with block_size {block_size} (vector_axis={vector_axis})"
        )

    @classmethod
    def from_tile(
        cls,
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        max_vec: int = 8,
        elem_dtype: Type = F16,
        use_buffer_rsrc: bool = True,
        vector_axis: str = "col",
    ) -> "CoalescedTileLoader":
        vec = cls.choose_vec(
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            block_size=block_size,
            max_vec=max_vec,
            vector_axis=vector_axis,
        )
        # When the width collapses to 1 the axis is semantically irrelevant, but
        # a "row" axis would still emit the transposed (row, col) decode.
        # Normalise back to the canonical scalar "col" path so a vec==1 loader is
        # byte-identical to the historical scalar loader regardless of the axis
        # requested (and matches the col-only C++ ``from_tile``).
        axis = "col" if vec == 1 else vector_axis
        return cls(
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            block_size=block_size,
            load_vec=vec,
            elem_dtype=elem_dtype,
            use_buffer_rsrc=use_buffer_rsrc,
            vector_axis=axis,
        )

    @property
    def vecs_per_thread(self) -> int:
        total_vecs = (self.tile_rows * self.tile_cols) // self.load_vec
        if total_vecs % self.block_size:
            raise ValueError(
                f"tile {self.tile_rows}x{self.tile_cols} / {self.load_vec} = "
                f"{total_vecs} not divisible by block_size {self.block_size}"
            )
        return total_vecs // self.block_size

    @property
    def cols_per_vec(self) -> int:
        return self.tile_cols // self.load_vec

    @property
    def rows_per_vec(self) -> int:
        """Number of ``load_vec``-wide row chunks per column (row mode)."""
        return self.tile_rows // self.load_vec

    def _decode_row_col(
        self, b: IRBuilder, vec_idx: Value, *, c_span: Value, c_load_vec: Value
    ) -> Tuple[Value, Value]:
        """Map a per-thread ``vec_idx`` to tile-local ``(row, col)``.

        ``c_span`` is ``cols_per_vec`` in ``"col"`` mode (the default, where
        the ``load_vec`` run lies along columns) and ``rows_per_vec`` in
        ``"row"`` mode (run along rows). The emitted ops for ``"col"`` mode
        are identical to the historical inline decode, preserving
        byte-identity for every existing caller.
        """
        idx0 = b.div(vec_idx, c_span)
        idx1 = b.mod(vec_idx, c_span)
        chunk = b.mul(idx1, c_load_vec) if self.load_vec > 1 else idx1
        if self.vector_axis == "row":
            return chunk, idx0  # row = idx1*load_vec, col = idx0
        return idx0, chunk  # row = idx0, col = idx1*load_vec

    def _store_tile(
        self, b: IRBuilder, smem_dst: Value, row: Value, col: Value, v: Value
    ) -> None:
        """Write a loaded chunk to LDS.

        ``"col"`` mode: one ``smem_store_vN`` of the ``load_vec``-wide value
        at ``[row, col]`` (byte-identical to the historical path).
        ``"row"`` mode with ``load_vec > 1``: scatter the ``load_vec``
        free-axis elements to ``[row+i, col]`` — the transpose-on-store that
        lands the free-axis vector into the row-major ``(M/N, K)`` LDS tile
        the consumer already reads K-contiguously.
        """
        if self.vector_axis == "row" and self.load_vec > 1:
            for i in range(self.load_vec):
                r = b.add(row, b.const_i32(i)) if i else row
                # col_xor: each scattered element takes its own row's XOR.
                c = col if self.col_xor is None else self._swizzle(b, r, col)
                b.smem_store_vN(smem_dst, [r, c], b.vec_extract(v, i), 1)
        else:
            if self.col_xor is not None:
                col = self._swizzle(b, row, col)
            b.smem_store_vN(smem_dst, [row, col], v, self.load_vec)

    def _swizzle(self, b: IRBuilder, row: Value, col: Value) -> Value:
        """The LDS column ``col_xor`` stores logical ``[row, col]`` at."""
        return swizzle_lds_col(b, row, col, self.col_xor)

    def load_global(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        descriptor: DescriptorFn,
        rsrc: Optional[Value] = None,
        ptr: Optional[Value] = None,
    ) -> list:
        """Emit only the global memory reads (buffer_load_vN / global_load_vN).

        Returns a list of ``(row, col, v)`` triples — the tile-local coordinates
        and the loaded VGPR value — that can later be passed to
        :meth:`store_lds` to emit the matching ``smem_store_vN`` operations.
        This split is required by pipelines that need to issue the global read for
        tile k+1 before the LDS write, e.g. CK pipeline_basic.
        """
        if self.use_buffer_rsrc and rsrc is None:
            raise ValueError("CoalescedTileLoader: use_buffer_rsrc=True requires rsrc")
        if not self.use_buffer_rsrc and ptr is None:
            raise ValueError("CoalescedTileLoader: use_buffer_rsrc=False requires ptr")

        dtype = self.elem_dtype
        elem_bytes = _ELEM_BYTES.get(dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"CoalescedTileLoader: unsupported elem_dtype {dtype.name!r}"
            )

        c_threads = b.const_i32(self.block_size)
        c_load_vec = b.const_i32(self.load_vec)
        c_span = b.const_i32(
            self.rows_per_vec if self.vector_axis == "row" else self.cols_per_vec
        )
        c_elem_bytes = b.const_i32(elem_bytes)
        c0 = b.const_i32(0)
        c_oob = b.const_i32(self.oob_sentinel)

        staged = []
        for e in range(self.vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), tid)
            row, col = self._decode_row_col(
                b, vec_idx, c_span=c_span, c_load_vec=c_load_vec
            )

            off_elems, valid = descriptor(b, row, col)

            if self.use_buffer_rsrc:
                off_bytes = b.mul(off_elems, c_elem_bytes)
                if valid is not None:
                    safe = b.select(valid, off_bytes, c_oob)
                else:
                    safe = off_bytes
                if self.load_vec == 1:
                    v = b.buffer_load(rsrc, safe, c0, dtype)
                else:
                    v = b.buffer_load_vN(rsrc, safe, c0, dtype, self.load_vec)
            else:
                if self.load_vec == 1:
                    v = b.global_load(ptr, off_elems, dtype)
                else:
                    v = b.global_load_vN(ptr, off_elems, dtype, self.load_vec)

            staged.append((row, col, v))
        return staged

    def store_lds(
        self,
        b: IRBuilder,
        *,
        smem_dst: Value,
        staged: list,
    ) -> None:
        """Emit the LDS writes for values previously loaded by :meth:`load_global`.

        ``staged`` must be the list returned by a prior :meth:`load_global` call
        on the same loader instance. Emits ``smem_store_vN`` for each entry
        (a transpose-on-store scatter in ``vector_axis="row"`` mode).
        """
        for row, col, v in staged:
            self._store_tile(b, smem_dst, row, col, v)

    # ---- address-prefetch split -------------------------------------------
    #
    # ``load`` and ``load_global`` derive every chunk's global address from the
    # K offset right before its read, so in a K loop the descriptor arithmetic
    # sits between the loop back-edge and the first ``buffer_load``. The three
    # methods below split that work so a caller can carry the byte offsets
    # across iterations instead: decode the per-thread (row, col) slots once
    # (``plan_slots``), compute the offsets for a K position
    # (``slot_offsets``), and later issue the reads from those offsets
    # (``issue_slots``). The emitted per-chunk ops are the ones ``load_global``
    # emits, just regrouped; nothing here changes an existing caller.

    def plan_slots(self, b: IRBuilder, *, tid: Value) -> List[Tuple[Value, Value]]:
        """Decode the tile-local ``(row, col)`` of every per-thread chunk.

        The decode depends only on ``tid``, so a K loop can emit it once ahead
        of the loop and reuse the slots in every iteration.
        """
        c_threads = b.const_i32(self.block_size)
        c_load_vec = b.const_i32(self.load_vec)
        c_span = b.const_i32(
            self.rows_per_vec if self.vector_axis == "row" else self.cols_per_vec
        )
        slots: List[Tuple[Value, Value]] = []
        for e in range(self.vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), tid)
            slots.append(
                self._decode_row_col(b, vec_idx, c_span=c_span, c_load_vec=c_load_vec)
            )
        return slots

    def slot_offsets(
        self,
        b: IRBuilder,
        *,
        slots: Sequence[Tuple[Value, Value]],
        descriptor: DescriptorFn,
    ) -> List[Value]:
        """Byte ``voffset`` of each slot, with invalid chunks sent to the sentinel.

        Buffer-resource loads only: the sentinel relies on the resource's range
        check to turn an out-of-bounds read into zero.
        """
        if not self.use_buffer_rsrc:
            raise ValueError(
                "CoalescedTileLoader.slot_offsets requires use_buffer_rsrc=True"
            )
        elem_bytes = _ELEM_BYTES.get(self.elem_dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"CoalescedTileLoader: unsupported elem_dtype {self.elem_dtype.name!r}"
            )
        c_elem_bytes = b.const_i32(elem_bytes)
        c_oob = b.const_i32(self.oob_sentinel)
        offsets: List[Value] = []
        for row, col in slots:
            off_elems, valid = descriptor(b, row, col)
            off_bytes = b.mul(off_elems, c_elem_bytes)
            offsets.append(
                off_bytes if valid is None else b.select(valid, off_bytes, c_oob)
            )
        return offsets

    def issue_slots(
        self,
        b: IRBuilder,
        *,
        rsrc: Value,
        slots: Sequence[Tuple[Value, Value]],
        offsets: Sequence[Value],
    ) -> list:
        """Issue one buffer read per slot from precomputed byte offsets.

        Returns ``(row, col, v)`` triples for :meth:`store_lds`.
        """
        if len(slots) != len(offsets):
            raise ValueError(
                f"CoalescedTileLoader.issue_slots: {len(slots)} slots but "
                f"{len(offsets)} offsets"
            )
        c0 = b.const_i32(0)
        staged = []
        for (row, col), off in zip(slots, offsets):
            if self.load_vec == 1:
                v = b.buffer_load(rsrc, off, c0, self.elem_dtype)
            else:
                v = b.buffer_load_vN(rsrc, off, c0, self.elem_dtype, self.load_vec)
            staged.append((row, col, v))
        return staged

    def load(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        smem_dst: Value,
        descriptor: DescriptorFn,
        rsrc: Optional[Value] = None,
        ptr: Optional[Value] = None,
    ) -> None:
        """Emit the per-thread load loop.

        `descriptor(b, row, col) -> (offset_in_elements, valid)` defines
        the tile -> global mapping. `valid` may be `None` for tiles that
        are fully in-bounds.

        If `use_buffer_rsrc`, `rsrc` must be provided (a buffer
        resource from `b.buffer_rsrc(ptr, num_bytes)`). Otherwise
        `ptr` must be provided (a `ptr<f16, global>`).
        """
        if self.use_buffer_rsrc and rsrc is None:
            raise ValueError("CoalescedTileLoader: use_buffer_rsrc=True requires rsrc")
        if not self.use_buffer_rsrc and ptr is None:
            raise ValueError("CoalescedTileLoader: use_buffer_rsrc=False requires ptr")

        dtype = self.elem_dtype
        elem_bytes = _ELEM_BYTES.get(dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"CoalescedTileLoader: unsupported elem_dtype {dtype.name!r}"
            )

        c_threads = b.const_i32(self.block_size)
        c_load_vec = b.const_i32(self.load_vec)
        c_span = b.const_i32(
            self.rows_per_vec if self.vector_axis == "row" else self.cols_per_vec
        )
        c_elem_bytes = b.const_i32(elem_bytes)
        c0 = b.const_i32(0)
        c_oob = b.const_i32(self.oob_sentinel)

        for e in range(self.vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), tid)
            row, col = self._decode_row_col(
                b, vec_idx, c_span=c_span, c_load_vec=c_load_vec
            )

            off_elems, valid = descriptor(b, row, col)

            if self.use_buffer_rsrc:
                off_bytes = b.mul(off_elems, c_elem_bytes)
                if valid is not None:
                    safe = b.select(valid, off_bytes, c_oob)
                else:
                    safe = off_bytes
                if self.load_vec == 1:
                    v = b.buffer_load(rsrc, safe, c0, dtype)
                    if self.col_xor is not None:
                        col = self._swizzle(b, row, col)
                    b.smem_store_vN(smem_dst, [row, col], v, 1)
                else:
                    v = b.buffer_load_vN(rsrc, safe, c0, dtype, self.load_vec)
                    self._store_tile(b, smem_dst, row, col, v)
            else:
                if self.load_vec == 1:
                    v = b.global_load(ptr, off_elems, dtype)
                    if self.col_xor is not None:
                        col = self._swizzle(b, row, col)
                    b.smem_store_vN(smem_dst, [row, col], v, 1)
                else:
                    v = b.global_load_vN(ptr, off_elems, dtype, self.load_vec)
                    self._store_tile(b, smem_dst, row, col, v)

    def load_async_to_lds(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        smem_dst: Value,
        descriptor: DescriptorFn,
        ptr: Value,
        num_bytes: Value,
        coherency: int = 0,
    ) -> None:
        """gfx1250 async variant of :meth:`load` (``global_load_async_to_lds``).

        Same slot partition and descriptor contract as :meth:`load` in
        ``vector_axis="col"`` mode, but each in-range chunk is one per-lane
        async global->LDS copy of ``load_vec`` elements to ``smem_dst[row, col]``
        instead of a register round trip; ``ptr`` and ``smem_dst`` must hold
        elements of ``elem_dtype``'s width. The copy reads through a plain global
        pointer with no buffer-resource range check, so the check the resource
        would make -- byte offset below ``num_bytes``, compared unsigned as the
        resource does, so an offset at or past 2 GiB (negative as i32) is out
        of range -- is ANDed into the descriptor's ``valid``. Descriptors lean on that check: a reduction
        tail past the tensor, or a free-axis overhang at its last element, is
        reported valid and only the resource turns it into zero. A chunk that
        fails either test is zero-filled with an ordinary LDS store. The caller
        drains the copies with ``s_wait_asynccnt`` (and the zero stores with an
        LDS barrier) before reading the tile.
        """
        if self.vector_axis != "col":
            raise ValueError(
                "CoalescedTileLoader.load_async_to_lds supports only vector_axis='col' "
                "(the copy cannot transpose on store)"
            )
        if self.col_xor is not None:
            raise ValueError(
                "CoalescedTileLoader.load_async_to_lds does not support col_xor"
            )
        elem_bytes = _ELEM_BYTES.get(self.elem_dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"CoalescedTileLoader: unsupported elem_dtype {self.elem_dtype.name!r}"
            )
        width = self.load_vec * elem_bytes
        if width not in (4, 8, 16):
            raise ValueError(
                f"global_load_async_to_lds moves 4, 8 or 16 bytes per lane; a "
                f"{self.load_vec} x {elem_bytes} B chunk is {width} B"
            )
        # The copy reads ptr[off_elems] and lands at smem_dst[row, col], each
        # addressed in its own element type, while the slot plan, the copy
        # width and the range check count elem_dtype elements: an operand of
        # another width would scatter the chunks.
        for role, operand_elem in (
            (
                "smem_dst",
                smem_dst.type.elem if isinstance(smem_dst.type, SmemType) else None,
            ),
            ("ptr", ptr.type.pointee if isinstance(ptr.type, PtrType) else None),
        ):
            if operand_elem is None or type_bits(operand_elem) != 8 * elem_bytes:
                held = "no element type" if operand_elem is None else operand_elem.name
                raise ValueError(
                    f"CoalescedTileLoader.load_async_to_lds: {role} must hold "
                    f"{elem_bytes}-byte elements to match elem_dtype "
                    f"{self.elem_dtype.name!r} (got {held})"
                )
        zero = b.zero_vec(self.elem_dtype, self.load_vec)
        c_elem_bytes = b.const_i32(elem_bytes)
        for row, col in self.plan_slots(b, tid=tid):
            off_elems, valid = descriptor(b, row, col)
            in_bounds = b.cmp_ult(b.mul(off_elems, c_elem_bytes), num_bytes)
            valid = in_bounds if valid is None else b.land(valid, in_bounds)
            with b.scf_if_else(valid) as (in_range, out_of_range):
                with in_range:
                    b.global_load_async_to_lds(
                        ptr,
                        off_elems,
                        smem_dst,
                        [row, col],
                        width_bytes=width,
                        coherency=coherency,
                    )
                with out_of_range:
                    b.smem_store_vN(smem_dst, [row, col], zero, self.load_vec)

    def fetch(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        descriptor: DescriptorFn,
        rsrc: Optional[Value] = None,
        ptr: Optional[Value] = None,
    ) -> list:
        """Fetch one tile from DRAM into registers; return opaque token list.

        The returned list is passed unchanged to :meth:`store_fetched` to
        write the registers into LDS.  Separating fetch from store lets the
        caller overlap the DRAM fetch with computation (e.g. MFMA) between
        the two calls — the CK Tile wavelet pattern.

        Only ``use_buffer_rsrc=True`` is supported (the wavelet path never
        uses the raw-ptr path).
        """
        if rsrc is None:
            raise ValueError("CoalescedTileLoader.fetch: rsrc is required")

        dtype = self.elem_dtype
        elem_bytes = _ELEM_BYTES.get(dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"CoalescedTileLoader: unsupported elem_dtype {dtype.name!r}"
            )

        c_threads = b.const_i32(self.block_size)
        c_load_vec = b.const_i32(self.load_vec)
        c_span = b.const_i32(
            self.rows_per_vec if self.vector_axis == "row" else self.cols_per_vec
        )
        c_elem_bytes = b.const_i32(elem_bytes)
        c0 = b.const_i32(0)
        c_oob = b.const_i32(self.oob_sentinel)

        # Each entry is (row, col, reg_value) so store_fetched can reconstruct
        # the LDS address without re-running the descriptor.
        fetched = []
        for e in range(self.vecs_per_thread):
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), tid)
            row, col = self._decode_row_col(
                b, vec_idx, c_span=c_span, c_load_vec=c_load_vec
            )

            off_elems, valid = descriptor(b, row, col)
            off_bytes = b.mul(off_elems, c_elem_bytes)
            safe = b.select(valid, off_bytes, c_oob) if valid is not None else off_bytes

            if self.load_vec == 1:
                v = b.buffer_load(rsrc, safe, c0, dtype)
            else:
                v = b.buffer_load_vN(rsrc, safe, c0, dtype, self.load_vec)
            fetched.append((row, col, v))
        return fetched

    def store_fetched(
        self,
        b: IRBuilder,
        *,
        smem_dst: Value,
        fetched: list,
    ) -> None:
        """Store a register tile (returned by :meth:`fetch`) into LDS."""
        for row, col, v in fetched:
            self._store_tile(b, smem_dst, row, col, v)


# ---------------------------------------------------------------------
# Register-transpose loader (free-axis global vectors -> K-contiguous LDS)
# ---------------------------------------------------------------------

# K elements of one register-transposed micro-tile: 16 bytes of 16-bit data,
# i.e. one ds_store_b128 per free-axis row.
REGT_K_RUN = 8
# Free-axis load widths the register transpose is written for, widest first.
REGT_VECS = (8, 4, 2, 1)
# Hard cap on micro-tiles per thread; mirrors C++ ROCKE_REGT_MAX_UNITS in
# helper_rocke.helpers.loads.h (the staged heap has exactly that many slots).
REGT_MAX_UNITS = 256


class _RegTransposeStaged(list):
    """``RegTransposeTileLoader.load_global`` result: the staged units plus
    the wave-uniform participation predicate (``None`` when every thread
    loads), so :meth:`RegTransposeTileLoader.store_lds` can guard the stores
    with the same signature as :meth:`CoalescedTileLoader.store_lds`."""

    active: Optional[Value] = None


@dataclass(frozen=True)
class RegTransposeTileLoader:
    """Sync global -> LDS load that transposes in registers, not on the store.

    Same authoring contract as :class:`CoalescedTileLoader` in
    ``vector_axis="row"`` mode: a ``(tile_rows, tile_cols)`` tile whose *rows*
    are the free (M/N) axis, contiguous in global memory, and whose *columns*
    are the reduction (K) axis, strided in global memory; it fills the same
    row-major ``LDS[row][col]`` tile, so the MMA consumer is unchanged.

    The difference is the unit of work. ``vector_axis="row"`` loads
    ``load_vec`` free-axis elements at one K column and scatters them with one
    16-bit LDS store each. This loader gives each thread a *micro-tile* of
    ``vec`` free-axis rows x ``REGT_K_RUN`` (8) K columns: it issues 8
    ``vec``-wide global loads (one per K column, each a contiguous free-axis
    run), regroups the 8 x ``vec`` elements in registers into ``vec`` vectors
    of 8 K-contiguous elements, and writes each with one 16-byte LDS store.
    Per 8 x ``vec`` elements that is ``vec`` ``ds_store_b128`` instead of
    ``8 * vec`` ``ds_store_b16``. The regrouping is plain element extracts and
    packs; the backend turns them into ``v_perm_b32`` / ``v_pack_b32_f16``
    (one per output dword).

    Thread mapping. The tile holds ``(tile_rows / vec) * (tile_cols / 8)``
    micro-tiles; micro-tile ``u`` is K chunk ``u % kc`` (``kc = tile_cols /
    8``) of row group ``u // kc``. Consecutive lanes therefore walk the K
    chunks of one row group first and then the row groups: a load instruction
    still reads ``32 / kc`` contiguous free-axis runs per K column, and the
    ``kc`` K chunks a lane group writes sit side by side in an LDS row, which
    spreads the 16-byte stores over the banks.

    Participation. When the micro-tiles divide evenly over ``block_size``
    threads every thread does ``micro_tiles / block_size`` of them. When there
    are fewer micro-tiles than threads (a large workgroup on a thin tile) and
    their count is a multiple of ``wave_size``, the first
    ``micro_tiles / wave_size`` waves do one each and the rest skip the load
    behind a wave-uniform branch: the K tile is simply too small to give every
    thread an 8-deep run. Any other count is rejected by :meth:`plan` (the
    caller narrows ``vec`` or rejects the configuration), never silently
    loaded some other way.

    Correctness. Each global load reads ``vec`` free-axis elements starting at
    a ``vec``-aligned row; the caller guarantees (as for
    ``vector_axis="row"``) that ``vec`` divides the stride-1 run the free axis
    lives in, so a vector never crosses it and the descriptor's validity at
    its first element holds for all ``vec``. Invalid vectors use the buffer
    resource's out-of-range sentinel and read zero.
    """

    tile_rows: int
    tile_cols: int
    block_size: int
    wave_size: int
    vec: int
    elem_dtype: Type = F16
    oob_sentinel: int = (1 << 31) - 1
    # Optional LDS column swizzle ``(b, row, col) -> col``: the K column a
    # 16-byte unit starting at (``row``, ``col``) is written to. ``None`` (the
    # default) writes it at ``col`` and emits exactly the unswizzled IR. The
    # consumer must read through the same map.
    col_swizzle: Optional[Callable] = None

    @staticmethod
    def plan(
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        wave_size: int,
        vec: int,
    ) -> Tuple[int, int, str]:
        """``(micro_tiles, active_threads, reason)`` for one width.

        ``reason`` is ``""`` when the width is usable, else why not.
        """
        if vec not in REGT_VECS:
            return 0, 0, f"vec {vec} not in {REGT_VECS}"
        if tile_cols % REGT_K_RUN:
            return (
                0,
                0,
                (f"tile K extent {tile_cols} is not a multiple of {REGT_K_RUN}"),
            )
        if tile_rows % vec:
            return 0, 0, f"tile free extent {tile_rows} not divisible by vec {vec}"
        units = (tile_rows // vec) * (tile_cols // REGT_K_RUN)
        if units % block_size == 0:
            per_thread = units // block_size
            if per_thread > REGT_MAX_UNITS:
                return (
                    0,
                    0,
                    f"RegTransposeTileLoader: {per_thread} micro-tiles per thread "
                    f"> REGT_MAX_UNITS {REGT_MAX_UNITS}",
                )
            return units, block_size, ""
        if units < block_size and units % wave_size == 0:
            # Active threads each handle exactly one micro-tile.
            return units, units, ""
        return (
            0,
            0,
            (
                f"{units} micro-tiles ({tile_rows}x{tile_cols} at {vec}x{REGT_K_RUN}) "
                f"neither divide over {block_size} threads nor fill whole waves of "
                f"{wave_size}"
            ),
        )

    @classmethod
    def choose_vec(
        cls,
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        wave_size: int,
        max_vec: int = 8,
    ) -> Optional[int]:
        """The widest usable width ``<= max_vec``, or ``None`` if there is none."""
        for v in REGT_VECS:
            if v > max_vec:
                continue
            _, _, why = cls.plan(
                tile_rows=tile_rows,
                tile_cols=tile_cols,
                block_size=block_size,
                wave_size=wave_size,
                vec=v,
            )
            if not why:
                return v
        return None

    def __post_init__(self) -> None:
        if _ELEM_BYTES.get(self.elem_dtype.name) != 2:
            raise ValueError(
                "RegTransposeTileLoader: 16-bit element types only (one 16-byte "
                f"LDS store is {REGT_K_RUN} elements); got {self.elem_dtype.name!r}"
            )
        _, _, why = self.plan(
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
            block_size=self.block_size,
            wave_size=self.wave_size,
            vec=self.vec,
        )
        if why:
            raise ValueError(f"RegTransposeTileLoader: {why}")

    @property
    def micro_tiles(self) -> int:
        return (self.tile_rows // self.vec) * (self.tile_cols // REGT_K_RUN)

    @property
    def active_threads(self) -> int:
        return self.plan(
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
            block_size=self.block_size,
            wave_size=self.wave_size,
            vec=self.vec,
        )[1]

    @property
    def partial(self) -> bool:
        """Whether only the first ``active_threads`` threads load."""
        return self.active_threads < self.block_size

    @property
    def units_per_thread(self) -> int:
        return self.micro_tiles // self.active_threads

    @property
    def guard_applies(self) -> bool:
        """Whether :meth:`load_global` can take ``guard=True``: partial
        participation and ``vec > 1`` (it also needs ``masked``)."""
        return self.partial and self.vec > 1

    def _unit_row_col(
        self, b: IRBuilder, tid: Value, e: int, c_kc, c_vec, c_k_run, *, clamp: bool
    ):
        """``(row, col)`` of this thread's ``e``-th unit, the decode both read
        paths share. ``clamp``: idle waves decode the last unit so every
        address they form stays inside the tile."""
        u = b.add(b.mul(b.const_i32(e), b.const_i32(self.active_threads)), tid)
        if clamp:
            u = b.select(
                b.cmp_lt(u, b.const_i32(self.micro_tiles)),
                u,
                b.const_i32(self.micro_tiles - 1),
            )
        return b.mul(b.div(u, c_kc), c_vec), b.mul(b.mod(u, c_kc), c_k_run)

    def _active(self, b: IRBuilder, tid: Value) -> Value:
        """Wave-uniform predicate: this thread's wave carries a micro-tile."""
        wave = b.to_sgpr_u32(b.div(tid, b.const_i32(self.wave_size)))
        return b.cmp_lt(wave, b.const_i32(self.active_threads // self.wave_size))

    def load_global(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        descriptor: DescriptorFn,
        rsrc: Value,
        masked: bool = True,
        run_descriptor: Optional[RunDescriptorFn] = None,
        guard: bool = False,
    ) -> list:
        """Emit the global reads; returns ``(row, col, [v_0 .. v_7])`` per unit.

        ``masked`` (partial participation only): send the reads of the idle
        waves to the out-of-range sentinel, for callers that issue the reads
        outside the :meth:`store_lds` guard (the returned list carries that
        guard). :meth:`load` puts both under one branch and passes ``False``.

        ``guard`` (partial participation, ``masked``, ``vec > 1`` only; a
        ``ValueError`` elsewhere, see :attr:`guard_applies`): issue the reads inside their own wave-uniform
        if/else on the same predicate, the idle waves yielding zeros, instead
        of masking them. For register-prefetch loops: with the reads in the
        loop body and their only use in the :meth:`store_lds` branch that
        immediately follows the MMAs, LLVM's IR sinking pass (run before
        instruction selection on AMDGPU) moves the reads into that branch,
        behind the MMAs they were meant to overlap; reads in a branch of their
        own stay where they are issued.

        ``run_descriptor(b, row, col)``, when given, returns the
        ``(offset, valid)`` pairs of all ``REGT_K_RUN`` K columns
        ``col .. col+7`` of a unit at once, so the caller can decode the run's
        first position once and step the rest instead of calling
        ``descriptor`` per column. It must return exactly what ``descriptor``
        would for each column.
        """
        elem_bytes = _ELEM_BYTES[self.elem_dtype.name]
        kc = self.tile_cols // REGT_K_RUN
        c_kc = b.const_i32(kc)
        c_vec = b.const_i32(self.vec)
        c_k_run = b.const_i32(REGT_K_RUN)
        c_elem_bytes = b.const_i32(elem_bytes)
        c_oob = b.const_i32(self.oob_sentinel)
        c0 = b.const_i32(0)
        if guard and not (self.guard_applies and masked):
            raise ValueError(
                "RegTransposeTileLoader.load_global: guard needs partial "
                f"participation, masked reads and vec > 1 (partial={self.partial}, "
                f"masked={masked}, vec={self.vec})"
            )
        active = None
        if self.partial and masked:
            active = self._active(b, tid)
        if active is not None and guard:
            return self._load_global_guarded(
                b,
                tid=tid,
                descriptor=descriptor,
                rsrc=rsrc,
                active=active,
                run_descriptor=run_descriptor,
            )
        staged = _RegTransposeStaged()
        staged.active = active
        for e in range(self.units_per_thread):
            # Idle waves decode a clamped unit so every address they form stays
            # inside the tile; their reads are masked or skipped.
            row, col = self._unit_row_col(
                b, tid, e, c_kc, c_vec, c_k_run, clamp=self.partial
            )
            vs = []
            run = run_descriptor(b, row, col) if run_descriptor is not None else None
            for j in range(REGT_K_RUN):
                if run is not None:
                    off_elems, valid = run[j]
                else:
                    cj = b.add(col, b.const_i32(j)) if j else col
                    off_elems, valid = descriptor(b, row, cj)
                off_bytes = b.mul(off_elems, c_elem_bytes)
                if active is not None:
                    valid = active if valid is None else b.land(valid, active)
                safe = off_bytes if valid is None else b.select(valid, off_bytes, c_oob)
                if self.vec == 1:
                    vs.append(b.buffer_load(rsrc, safe, c0, self.elem_dtype))
                else:
                    vs.append(
                        b.buffer_load_vN(rsrc, safe, c0, self.elem_dtype, self.vec)
                    )
            staged.append((row, col, vs))
        return staged

    def _load_global_guarded(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        descriptor: DescriptorFn,
        rsrc: Value,
        active: Value,
        run_descriptor: Optional[RunDescriptorFn],
    ) -> list:
        """:meth:`load_global` with ``guard``: the units' addresses in the
        enclosing block, only the reads in an if/else on ``active`` (the idle
        waves yield an undefined value, which :meth:`store_lds` never
        writes)."""
        elem_bytes = _ELEM_BYTES[self.elem_dtype.name]
        kc = self.tile_cols // REGT_K_RUN
        c_kc = b.const_i32(kc)
        c_vec = b.const_i32(self.vec)
        c_k_run = b.const_i32(REGT_K_RUN)
        c_elem_bytes = b.const_i32(elem_bytes)
        c_oob = b.const_i32(self.oob_sentinel)
        c0 = b.const_i32(0)
        units = []
        for e in range(self.units_per_thread):
            row, col = self._unit_row_col(b, tid, e, c_kc, c_vec, c_k_run, clamp=True)
            run = run_descriptor(b, row, col) if run_descriptor is not None else None
            offs = []
            for j in range(REGT_K_RUN):
                if run is not None:
                    off_elems, valid = run[j]
                else:
                    cj = b.add(col, b.const_i32(j)) if j else col
                    off_elems, valid = descriptor(b, row, cj)
                off_bytes = b.mul(off_elems, c_elem_bytes)
                offs.append(
                    off_bytes if valid is None else b.select(valid, off_bytes, c_oob)
                )
            units.append((row, col, offs))
        vt = VectorType(self.elem_dtype, self.vec)
        n = len(units) * REGT_K_RUN
        branch = b.scf_if_else(active, result_types=[vt] * n)
        with branch as (then_ctx, else_ctx):
            with then_ctx:
                b.scf_yield(
                    *[
                        b.buffer_load_vN(rsrc, off, c0, self.elem_dtype, self.vec)
                        for _, _, offs in units
                        for off in offs
                    ]
                )
            with else_ctx:
                idle = b.undef_vec(self.elem_dtype, self.vec)
                b.scf_yield(*([idle] * n))
        res = list(branch.results)
        staged = _RegTransposeStaged()
        staged.active = active
        for i, (row, col, _) in enumerate(units):
            staged.append((row, col, res[i * REGT_K_RUN : (i + 1) * REGT_K_RUN]))
        return staged

    def _store_unit(self, b: IRBuilder, smem_dst: Value, row, col, vs) -> None:
        """Regroup one unit's 8 x ``vec`` registers and write ``vec`` rows.

        ``vs[j]`` holds free-axis rows ``row .. row+vec-1`` of K column
        ``col + j``; LDS row ``row + i`` wants ``vs[0][i] .. vs[7][i]``. Each
        output dword pairs K columns ``2p`` and ``2p + 1``, which sit in the same
        16-bit half of dword ``i // 2`` of their two loads: one ``v_perm_b32``
        (low halves: selector 0x05040100, high halves: 0x07060302). A scalar
        unit (``vec == 1``) is already one element per load and is packed as is.
        """
        swz = self.col_swizzle
        if self.vec == 1:
            packed = b.vec_pack(list(vs), self.elem_dtype)
            c = col if swz is None else swz(b, row, col)
            b.smem_store_vN(smem_dst, [row, c], packed, REGT_K_RUN)
            return
        n_dw = self.vec // 2
        words = []
        for v in vs:
            if n_dw == 1:
                words.append([b.vec_bitcast(v, I32)])
            else:
                w = b.vec_bitcast(v, VectorType(I32, n_dw))
                words.append([b.vec_extract(w, d) for d in range(n_dw)])
        out_t = VectorType(self.elem_dtype, REGT_K_RUN)
        for i in range(self.vec):
            d = i // 2
            sel = 0x07060302 if i % 2 else 0x05040100
            dwords = [
                b.byte_perm(words[2 * p + 1][d], words[2 * p][d], sel)
                for p in range(REGT_K_RUN // 2)
            ]
            packed = b.vec_bitcast(b.vec_pack(dwords, I32), out_t)
            r = b.add(row, b.const_i32(i)) if i else row
            c = col if swz is None else swz(b, r, col)
            b.smem_store_vN(smem_dst, [r, c], packed, REGT_K_RUN)

    def store_lds(self, b: IRBuilder, *, smem_dst: Value, staged: list) -> None:
        """Transpose and write units returned by :meth:`load_global`.

        Under partial participation the idle waves skip the stores behind the
        wave-uniform predicate ``load_global`` recorded on ``staged``.
        """
        active = getattr(staged, "active", None)
        if self.partial:
            if active is None:
                raise ValueError(
                    "RegTransposeTileLoader.store_lds: partial participation "
                    "needs the staged list of a masked load_global"
                )
            with b.scf_if(active):
                for row, col, vs in staged:
                    self._store_unit(b, smem_dst, row, col, vs)
            return
        for row, col, vs in staged:
            self._store_unit(b, smem_dst, row, col, vs)

    def load(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        smem_dst: Value,
        descriptor: DescriptorFn,
        rsrc: Value,
        run_descriptor: Optional[RunDescriptorFn] = None,
    ) -> None:
        """Read, transpose and write one tile (the ``CoalescedTileLoader.load``
        counterpart). Idle waves skip the whole body."""
        if self.partial:
            with b.scf_if(self._active(b, tid)):
                staged = self.load_global(
                    b,
                    tid=tid,
                    descriptor=descriptor,
                    rsrc=rsrc,
                    masked=False,
                    run_descriptor=run_descriptor,
                )
                for row, col, vs in staged:
                    self._store_unit(b, smem_dst, row, col, vs)
            return
        staged = self.load_global(
            b,
            tid=tid,
            descriptor=descriptor,
            rsrc=rsrc,
            run_descriptor=run_descriptor,
        )
        self.store_lds(b, smem_dst=smem_dst, staged=staged)


# ---------------------------------------------------------------------
# Async DRAM -> LDS loader (runbook §6.3, the compv4 lever)
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class AsyncTileLoader:
    """Direct DRAM->LDS load via `raw_ptr_buffer_load_lds`.

    Per-lane semantics:
      The intrinsic writes ``dwords * 4`` bytes per lane, *lane
      contiguously* — lane `i` in a wave deposits its payload at
      ``lds_base + i * dwords * 4``. There is no register intermediate.

    Authoring contract (mirror of `CoalescedTileLoader`):
      `LDS[row, col] = global[tile_row_off + row, tile_col_off + col]`
      with `LDS[row, col]` stored as the canonical row-major byte
      layout. This loader picks `load_vec` such that the byte layout
      lane lane writes naturally land at the right place.

    Restrictions vs `CoalescedTileLoader`:
      * `dwords` must be 1, 3, or 4 (the intrinsic does not accept 2 on
        this LLVM target). The corresponding fp16 chunk widths are
        2, 6, and 8 halves per lane.
      * The LDS destination is computed per-wave-and-pass from
        `smem_addr_of(smem) + wave_id * wave_stride + pass_idx * pass_stride`
        and is *uniform within a wave*. The intrinsic does not accept
        an arbitrary per-lane LDS pointer; per-lane swizzles have to
        live in the *consumer*'s read address arithmetic (the MFMA
        helper), not here.
      * Consumers must call `b.s_waitcnt(vmcnt=0)` before reading the
        LDS (the intrinsic uses the VMEM counter, not the LGKM
        counter).

    The `descriptor` callback is the same as
    `CoalescedTileLoader.load`, with one extra constraint: the
    per-thread chunks must map to *contiguous LDS bytes per lane*. The
    default chunk layout already satisfies this: chunk_idx of lane
    `(w, l)` in pass `p` is `w * wave + l + p * threads`, which lands
    at LDS bytes `chunk_idx * dwords * 4` — exactly the lane-contiguous
    pattern the intrinsic writes.

    Usage:

        loader = AsyncTileLoader.from_tile(
            tile_rows=block_m, tile_cols=block_k,
            block_size=block_size, wave_size=64,
        )
        # bind once: computes the LDS base in SSA
        slot = loader.bind(b, smem_dst=A_smem, wave_id=wave_id)
        slot.issue(b, tid=tid, rsrc=a_rsrc, descriptor=a_desc_fn)
        # ... emit MFMAs that need NOT consume A yet ...
        b.s_waitcnt(vmcnt=0)
        b.sync()
        # now safe to read A_smem
    """

    tile_rows: int
    tile_cols: int
    block_size: int
    wave_size: int
    elem_dtype: Type = F16
    dwords: int = 1  # 1, 3, or 4
    chunks_total: int = 0  # tile_rows * tile_cols / elems_per_chunk
    # Length of the longest run of tile columns that is contiguous in global
    # memory. ``None`` means "the col axis is dense across the whole tile" (the
    # historical assumption). When the col axis is a composite index whose outer
    # part strides -- e.g. wgrad's N_wg = (y, x, c), where only ``c`` is
    # stride-1 -- a chunk that crosses one of those boundaries would fetch the
    # wrong elements, silently. Setting this makes ``choose_dwords`` pick a
    # width that always stays inside one run.
    contig_cols: Optional[int] = None
    chunks_per_pass: int = 0  # = block_size
    passes: int = 0  # ceil(chunks_total / block_size)

    @classmethod
    def choose_dwords(
        cls,
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        elem_bytes: int = 2,
        max_dwords: int = 4,
        contig_cols: Optional[int] = None,
    ) -> int:
        """Pick the widest `dwords` value that divides the tile evenly.

        `elem_bytes` is the byte width of each element (2 for f16/bf16,
        4 for f32/i32).  Each chunk carries ``dwords * 4 // elem_bytes``
        elements; ``tile_cols`` must be a multiple of that count and the
        tile must have at least ``block_size`` chunks.

        ``max_dwords`` is the caller's cap and must not exceed the target's
        ``ArchTarget.async_lds_max_dwords``: CDNA3 (gfx942) moves only a dword
        per lane to LDS, the b96/b128 forms (3 and 4) arrived with CDNA4
        (gfx950). Asking for a wider one than the arch has is not a compile
        error -- the AMDGPU backend aborts the process with ``LLVM ERROR: Do
        not know how to expand this operator's operand!``. ``max_dwords=0``
        (an arch with no DRAM->LDS DMA at all) raises, as no width fits.
        """
        if max_dwords > 4:
            max_dwords = 4
        for d in (4, 3, 1):
            if d > max_dwords:
                continue
            elems = (d * 4) // elem_bytes
            if tile_cols % elems != 0:
                continue
            # A chunk must lie entirely inside one contiguous run of columns.
            if contig_cols is not None and (
                elems > contig_cols or contig_cols % elems != 0
            ):
                continue
            chunks = (tile_rows * tile_cols) // elems
            if chunks < block_size:
                continue
            # Every pass fires block_size chunks. Chunks past chunks_total still
            # issue (with the OOB sentinel, which the hardware zero-fills), so a
            # partial last pass writes past this tile's allocation and into the
            # next smem_alloc. Require whole passes; a narrower width is tried
            # next and usually succeeds.
            if chunks % block_size != 0:
                continue
            return d
        raise ValueError(
            f"no usable dwords value for tile {tile_rows}x{tile_cols} "
            f"with block_size {block_size} elem_bytes={elem_bytes}"
        )

    @classmethod
    def from_tile(
        cls,
        *,
        tile_rows: int,
        tile_cols: int,
        block_size: int,
        wave_size: int = 64,
        elem_dtype: Type = F16,
        max_dwords: int = 4,
        contig_cols: Optional[int] = None,
    ) -> "AsyncTileLoader":
        eb = _ELEM_BYTES.get(elem_dtype.name)
        if eb is None:
            raise ValueError(
                f"AsyncTileLoader: unsupported elem_dtype {elem_dtype.name!r}"
            )
        d = cls.choose_dwords(
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            block_size=block_size,
            elem_bytes=eb,
            max_dwords=max_dwords,
            contig_cols=contig_cols,
        )
        elems = (d * 4) // eb
        chunks = (tile_rows * tile_cols) // elems
        passes = (chunks + block_size - 1) // block_size
        return cls(
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            block_size=block_size,
            wave_size=wave_size,
            elem_dtype=elem_dtype,
            contig_cols=contig_cols,
            dwords=d,
            chunks_total=chunks,
            chunks_per_pass=block_size,
            passes=passes,
        )

    @property
    def elems_per_chunk(self) -> int:
        """Elements per lane per pass (= dwords * 4 / elem_bytes)."""
        return (self.dwords * 4) // _ELEM_BYTES[self.elem_dtype.name]

    @property
    def halves_per_chunk(self) -> int:
        return self.elems_per_chunk

    @property
    def bytes_per_chunk(self) -> int:
        return self.dwords * 4

    @property
    def chunks_per_row(self) -> int:
        """Chunks needed to cover one tile row of ``tile_cols`` elements.

        This is the divisor that decodes a flat chunk index into a tile
        coordinate in :meth:`AsyncTileLoaderSlot.issue`::

            row = chunk_idx // chunks_per_row
            col = (chunk_idx % chunks_per_row) * elems_per_chunk

        It is *not* ``elems_per_chunk``. The two coincide only when
        ``tile_cols == elems_per_chunk ** 2`` (e.g. tile_cols=64 for a 2-byte
        dtype at dwords=4), which is why 64 used to be the only tile width the
        async path loaded correctly -- every other width silently decoded to
        the wrong row and to a column past the end of the tile.

        ``choose_dwords`` guarantees ``tile_cols % elems_per_chunk == 0``, so
        this division is exact.
        """
        return self.tile_cols // self.elems_per_chunk

    @property
    def wave_bytes(self) -> int:
        """Bytes one wave writes per pass."""
        return self.wave_size * self.bytes_per_chunk

    @property
    def pass_bytes(self) -> int:
        """Bytes the whole block writes per pass."""
        return self.block_size * self.bytes_per_chunk

    def bind(
        self,
        b: IRBuilder,
        *,
        smem_dst: Value,
        wave_id: Value,
    ) -> "AsyncTileLoaderSlot":
        """Materialise the SSA values needed by `issue`.

        The per-wave LDS base offset is hoisted into an SGPR via
        :meth:`IRBuilder.to_sgpr_u32` (``readfirstlane`` followed by an
        SGPR-class pin). Without the pin, the AMDGPU register
        allocator can re-materialise the ``wave_id * wave_bytes``
        offset into VGPRs at every iteration of an unrolled K-loop,
        paying a ``v_readfirstlane_b32`` plus an extra VGPR's worth
        of live-range every time.
        """
        lds_base = b.smem_addr_of(smem_dst)  # i64
        wave_byte_off_i32 = b.mul(wave_id, b.const_i32(self.wave_bytes))
        wave_byte_off_i32 = b.to_sgpr_u32(wave_byte_off_i32)
        wave_byte_off_i64 = b.zext(wave_byte_off_i32, I64)
        per_wave_lds = b.smem_ptr_add(lds_base, wave_byte_off_i64)
        return AsyncTileLoaderSlot(
            loader=self,
            smem_dst=smem_dst,
            per_wave_lds_base=per_wave_lds,
        )


@dataclass(frozen=True)
class AsyncTileLoaderSlot:
    """Bound `AsyncTileLoader`: ready to `issue` for a specific K-iter."""

    loader: AsyncTileLoader
    smem_dst: Value
    per_wave_lds_base: Value  # i64; lane 0 of the wave writes here

    def issue(
        self,
        b: IRBuilder,
        *,
        tid: Value,
        rsrc: Value,
        descriptor: DescriptorFn,
        oob_sentinel: int = (1 << 31) - 1,
        coherency: int = 0,
    ) -> None:
        """Fire all `passes * threads` async loads for this iteration.

        After `issue`, the LDS contents are *in flight*. Consumers must
        place an `s_waitcnt(vmcnt=0)` before reading the LDS.

        ``coherency`` selects the AUX-byte cache-coherence hint. For
        K-loop streaming tile loads in a software-pipelined kernel,
        :data:`rocke.core.ir.CACHE_STREAM` is the right choice — the
        tile is consumed in the next iter and never re-read.
        """
        L = self.loader
        elem_bytes = _ELEM_BYTES.get(L.elem_dtype.name)
        if elem_bytes is None:
            raise ValueError(
                f"AsyncTileLoader: unsupported elem_dtype {L.elem_dtype.name!r}"
            )
        c_elem_bytes = b.const_i32(elem_bytes)
        c_oob = b.const_i32(oob_sentinel)
        c0 = b.const_i32(0)
        c_chunks_per_row = b.const_i32(L.chunks_per_row)

        for p in range(L.passes):
            # Per-pass LDS base = per_wave_lds_base + p * pass_bytes.
            # Each lane in the wave writes at its own lane*bytes_per_chunk
            # offset *from that base*, which the intrinsic supplies.
            pass_byte_off = p * L.pass_bytes
            pass_base = (
                b.smem_ptr_add(
                    self.per_wave_lds_base,
                    b.zext(b.const_i32(pass_byte_off), I64),
                )
                if p > 0
                else self.per_wave_lds_base
            )

            # chunk_idx = tid + p * block_size
            chunk_idx = b.add(tid, b.const_i32(p * L.block_size))
            row = b.div(chunk_idx, c_chunks_per_row)
            col_v = b.mod(chunk_idx, c_chunks_per_row)
            col = b.mul(col_v, b.const_i32(L.elems_per_chunk))

            off_elems, valid = descriptor(b, row, col)
            off_bytes = b.mul(off_elems, c_elem_bytes)
            # Threads whose chunk_idx >= chunks_total still issue an
            # async load, but the descriptor *must* return valid=0 (or
            # an out-of-range offset) for them so the intrinsic writes
            # zeros to the corresponding LDS slot. The over-allocation
            # in the LDS allocation handles the slack region cleanly.
            in_pass = b.cmp_lt(chunk_idx, b.const_i32(L.chunks_total))
            valid_final = b.land(valid, in_pass) if valid is not None else in_pass
            safe = b.select(valid_final, off_bytes, c_oob)
            b.async_buffer_load_lds_addr(
                rsrc,
                pass_base,
                safe,
                c0,
                L.dwords,
                coherency=coherency,
            )

    def required_lds_bytes(self) -> int:
        """How many LDS bytes this loader's allocation needs to reserve.

        Each pass writes `block_size * dwords * 4` bytes, so
        `passes * block_size * dwords * 4` covers every chunk including
        the slack region for threads whose chunk_idx is OOB.
        """
        return self.loader.passes * self.loader.pass_bytes


def lane_contiguous_descriptor(
    *,
    cols_per_chunk: int,
    chunks_per_row: int,
    base_off_fn: Callable[[IRBuilder, Value, Value], Tuple[Value, Optional[Value]]],
) -> DescriptorFn:
    """Adapt a `(tile_row, tile_col_halves) -> (off, valid)` callback to
    the async loader's per-lane chunk-coordinate input.

    The async loader passes `(row, col_halves)` where `col_halves`
    increments by `halves_per_chunk` between adjacent lanes. This
    helper is mostly documentation: most kernels can pass their
    descriptor callback directly because it already takes
    `(row, col_halves)`.
    """
    return base_off_fn


@dataclass(frozen=True)
class AsyncPingPongLoader:
    """Two-buffer ping-pong wrapper over :class:`AsyncTileLoader`.

    P32 hoist: provides the ``async_K_loop`` wrapper that CK Tile's
    compv4 pipelines ship in ``block_fmha_pipeline_qr_ks_vs_async.hpp``.

    The kernel allocates two LDS buffers (the loader's
    ``required_lds_bytes()`` × 2). On iter ``k``, while consumers
    read buffer ``k & 1``, this wrapper issues the next async load
    into buffer ``(k + 1) & 1``. After the loop, one final consume
    of the last-issued buffer completes the pipeline.

    Reference: ``include/ck_tile/ops/fmha/pipeline/block_fmha_pipeline_qr_ks_vs_async.hpp``.
    """

    loader: AsyncTileLoader

    def emit_pipeline(
        self,
        b: IRBuilder,
        *,
        smem_a: Value,
        smem_b: Value,
        n_iters: int,
        wave_id: Value,
        tid: Value,
        rsrc_fn: Callable[[IRBuilder, int], Value],
        descriptor_fn: Callable[[IRBuilder, int], DescriptorFn],
        consume_fn: Callable[[IRBuilder, int, Value], None],
        coherency: int = 0,
    ) -> None:
        """Run the full ping-pong K-loop.

        ``rsrc_fn(b, kt) -> rsrc`` and ``descriptor_fn(b, kt) ->
        descriptor`` produce the per-iteration source and address
        translator. ``consume_fn(b, kt, smem_buf)`` is invoked on the
        already-loaded buffer (after the wave has waited for vmcnt=0).
        """
        if n_iters <= 0:
            return
        slots = (
            self.loader.bind(b, smem_dst=smem_a, wave_id=wave_id),
            self.loader.bind(b, smem_dst=smem_b, wave_id=wave_id),
        )
        smems = (smem_a, smem_b)

        # Prologue: issue iter 0 into buffer 0.
        slots[0].issue(
            b,
            tid=tid,
            rsrc=rsrc_fn(b, 0),
            descriptor=descriptor_fn(b, 0),
            coherency=coherency,
        )
        for k in range(1, n_iters):
            # Issue next iter into the OTHER buffer while consumer is
            # still scheduled on the current one (the consumer's
            # ``s_waitcnt vmcnt(0)`` happens inside ``consume_fn``).
            cur_buf = (k - 1) & 1
            nxt_buf = k & 1
            slots[nxt_buf].issue(
                b,
                tid=tid,
                rsrc=rsrc_fn(b, k),
                descriptor=descriptor_fn(b, k),
                coherency=coherency,
            )
            consume_fn(b, k - 1, smems[cur_buf])

        # Epilogue: drain the last-issued buffer.
        last_buf = (n_iters - 1) & 1
        consume_fn(b, n_iters - 1, smems[last_buf])
