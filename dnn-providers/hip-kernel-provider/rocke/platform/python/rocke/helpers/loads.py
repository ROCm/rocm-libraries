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
    I64,
    IRBuilder,
    PtrType,
    SmemType,
    Type,
    Value,
    type_bits,
)


# A descriptor callback maps (row, col) in the tile-local coordinate
# system to (element_offset_in_global_array, valid_predicate). The
# returned offset is in *elements*; the loader scales by the element
# size in bytes when feeding it to a buffer_load voffset. `valid` is an
# i1 Value (or `None` to mean "always in-bounds").
DescriptorFn = Callable[[IRBuilder, Value, Value], Tuple[Value, Optional[Value]]]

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


def lds_col_xor_key(b: IRBuilder, row: Value, col_xor) -> Value:
    """``(((row >> row_shift) & chunk_mask) ^ ((row >> flip_shift) & 1)) <<
    chunk_log2``: the column XOR mask (in elements) of tile row ``row``.
    ``col_xor`` is a :func:`lds_col_xor_params` tuple, or a hand-built
    ``(row_shift, chunk_mask, chunk_log2, flip_shift)`` whose ``flip_shift < 0``
    drops the flip term (a key on a wider bank line than
    :func:`lds_col_xor_params` picks, or on the row alone)."""
    row_shift, chunk_mask, chunk_log2, flip_shift = col_xor
    r = b.lshr(row, b.const_i32(row_shift)) if row_shift else row
    sel = b.land(r, b.const_i32(chunk_mask))
    if flip_shift >= 0:
        flip = b.land(b.lshr(row, b.const_i32(flip_shift)), b.const_i32(1))
        sel = b.xor(sel, flip)
    return b.shl(sel, b.const_i32(chunk_log2))


def swizzle_lds_col(b: IRBuilder, row: Value, col: Value, col_xor) -> Value:
    """``col ^ lds_col_xor_key(row)``: the physical LDS column of logical
    column ``col`` of tile row ``row`` (both i32). ``col_xor`` is a
    :func:`lds_col_xor_params` tuple (or see :func:`lds_col_xor_key`).
    Writers (:attr:`CoalescedTileLoader.col_xor`) and readers must use the same
    tuple."""
    return b.xor(col, lds_col_xor_key(b, row, col_xor))


# The two admissible ``vector_axis`` values.  Kept as a module constant so the
# validation in ``choose_vec`` (classmethod entry point) and ``__post_init__``
# (direct-construction entry point) can never drift.
_VALID_VECTOR_AXES = ("col", "row")


def xor8_params(tile_cols: int, elem_bytes: int = 2) -> Tuple[int, int, int]:
    """``(row_shift, key_mask, unit_shift)`` of :func:`xor8_swizzle_rc`."""
    epu = 8 // elem_bytes
    rpl = max(1, 128 // (elem_bytes * tile_cols))
    units = tile_cols // epu
    if units < 2 or units & (units - 1) or rpl & (rpl - 1):
        raise ValueError(f"xor8 swizzle: unsupported tile_cols={tile_cols}")
    return rpl.bit_length() - 1, units - 1, epu.bit_length() - 1


def xor8_key(b: IRBuilder, row: Value, *, tile_cols: int, elem_bytes: int = 2) -> Value:
    """Column XOR mask (in elements) of LDS row ``row``; see :func:`xor8_swizzle_rc`."""
    return lds_col_xor_key(b, row, (*xor8_params(tile_cols, elem_bytes), -1))


def xor8_swizzle_rc(
    b: IRBuilder, row: Value, col: Value, *, tile_cols: int, elem_bytes: int = 2
) -> Tuple[Value, Value]:
    """Physical ``(row, col)`` of element ``(row, col)`` in a pad-free,
    8-byte-granular XOR-swizzled ``(rows, tile_cols)`` LDS tile.

    The 8-byte unit of the column is XORed with ``(row / rpl) % units``
    (``rpl`` rows share one 128-byte bank line: 4/2/1 for 16-bit rows of
    16/32/64 elements), so the 16 consecutive rows a ds_read_b64 fragment
    read touches at one unit hit all 32 banks once -- the same spread the
    padded layout's odd row stride buys, without the pad. The XOR touches
    column bits >= log2(8 / elem_bytes) only: an element, and any aligned
    group of up to 8 bytes, stays inside its unit. The key is periodic in
    16 rows, so rows that differ by a multiple of 16 share it.
    """
    return row, b.xor(col, xor8_key(b, row, tile_cols=tile_cols, elem_bytes=elem_bytes))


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
    # ``"row"`` mode only: pack ``row_kpack`` adjacent columns (K steps) into
    # one LDS write. Each thread loads ``row_kpack`` free-axis vectors at
    # consecutive columns of the same rows and transposes them in registers,
    # so the transpose-on-store issues ``load_vec`` writes of ``row_kpack``
    # elements (``ds_write_b32`` / ``b64`` for 16-bit data) instead of
    # ``load_vec * row_kpack`` single-element writes. The chunk decode is
    # column-fastest across lanes (adjacent lanes take adjacent column
    # groups of one row run), which also spreads a wave's writes over the
    # LDS banks instead of stepping whole row runs. 1 (default) keeps the
    # historical decode and store, byte-identical.
    row_kpack: int = 1
    # Write the tile through :func:`xor8_swizzle_rc` (pad-free XOR-swizzled
    # LDS; the consumer must read it the same way). Off (default) keeps the
    # historical addressing, byte-identical.
    lds_xor8: bool = False
    # ``row_kpack > 1`` only: lane decode of the packed units. 0 (default):
    # column-group fastest -- adjacent lanes take adjacent column groups of one
    # row chunk, so one wave-wide read touches 16 free-axis lines, each only
    # half used (the other half comes with the next wave). N (8): line-major -- groups of 64 lanes cover N row chunks
    # (N * load_vec contiguous free-axis elements, a 128-byte line at 16 bytes
    # per chunk) x 64/N column groups, so a read touches 64/N whole lines.
    # Every thread keeps one column group across its chunks (the carried
    # addressing relies on it), which needs (block_size / 64) to be a multiple
    # of the column-group blocks. Byte-identical at 0.
    kp_line: int = 0

    def kp_col0(self, b: IRBuilder, tid: Value) -> Value:
        """First column of this thread's (fixed) column group, packed decode."""
        kp = self.row_kpack
        ncg = self.tile_cols // kp
        if not self.kp_line:
            return b.mul(b.mod(tid, b.const_i32(ncg)), b.const_i32(kp))
        cgl = 64 // self.kp_line
        nb = ncg // cgl
        colg = b.mod(tid, b.const_i32(cgl))
        if nb > 1:
            hi = b.mod(b.div(tid, b.const_i32(64)), b.const_i32(nb))
            colg = b.add(b.mul(hi, b.const_i32(cgl)), colg)
        return b.mul(colg, b.const_i32(kp))

    def _xor8_cols(self, b: IRBuilder, row: Value, col: Value) -> List[Value]:
        """Swizzled columns of rows ``row + i`` (i < load_vec) at ``col``.

        ``row`` is a multiple of ``load_vec`` (a power of two), so the key of
        ``row + i`` is the key of ``row`` XOR a build-time constant: one
        per-thread XOR, then constants -- the addresses stay a few VGPRs.
        """
        eb = _ELEM_BYTES.get(self.elem_dtype.name, 2)
        sh, mask, ush = xor8_params(self.tile_cols, eb)
        base = b.xor(col, xor8_key(b, row, tile_cols=self.tile_cols, elem_bytes=eb))
        cols: List[Value] = []
        for i in range(self.load_vec):
            k = ((i >> sh) & mask) << ush
            cols.append(b.xor(base, b.const_i32(k)) if k else base)
        return cols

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
        if self.kp_line:
            kp = self.row_kpack
            ok = kp > 1 and self.kp_line in (2, 4, 8, 16, 32)
            if ok:
                cgl = 64 // self.kp_line
                ncg = self.tile_cols // kp
                ok = (
                    ncg % cgl == 0
                    and (self.tile_rows // self.load_vec) % self.kp_line == 0
                    and self.block_size % 64 == 0
                    and (self.block_size // 64) % (ncg // cgl) == 0
                )
            if not ok:
                raise ValueError(
                    f"kp_line={self.kp_line}: needs row_kpack > 1, a power-of-two line "
                    f"of row chunks dividing the rows, and whole 64-lane groups "
                    f"(tile {self.tile_rows}x{self.tile_cols}, kp {kp}, "
                    f"block {self.block_size})"
                )
        if self.lds_xor8 and self.col_xor is not None:
            raise ValueError("lds_xor8 and col_xor are two LDS swizzles; set one")
        if self.lds_xor8 and (
            self.vector_axis != "row" or self.load_vec <= 1 or self.row_kpack > 4
        ):
            raise ValueError(
                "lds_xor8 needs the row-mode transpose store (load_vec > 1) with "
                "row_kpack <= 4 (a store must stay inside one 8-byte unit)"
            )
        if self.row_kpack != 1:
            kp = self.row_kpack
            if self.vector_axis != "row" or self.load_vec <= 1:
                raise ValueError(
                    "row_kpack > 1 needs vector_axis='row' and load_vec > 1"
                )
            if self.col_xor is not None:
                raise ValueError("row_kpack > 1 does not support col_xor")
            if kp not in (2, 4, 8) or self.tile_cols % kp:
                raise ValueError(
                    f"row_kpack={kp} must be 2/4/8 and divide tile_cols={self.tile_cols}"
                )
            if self.vecs_per_thread % kp:
                raise ValueError(
                    f"row_kpack={kp} must divide the per-thread chunk count "
                    f"{self.vecs_per_thread}"
                )

    @staticmethod
    def kpack_ok(
        *, tile_rows: int, tile_cols: int, block_size: int, load_vec: int, kpack: int
    ) -> bool:
        """Whether ``row_kpack=kpack`` is admissible for this row-mode tile."""
        if kpack == 1:
            return True
        if load_vec <= 1 or tile_cols % kpack or tile_rows % load_vec:
            return False
        chunks = tile_rows * tile_cols // load_vec
        if chunks % block_size:
            return False
        return (chunks // block_size) % kpack == 0

    def _chunk_row_col(
        self,
        b: IRBuilder,
        e: int,
        tid: Value,
        *,
        c_threads: Value,
        c_span: Value,
        c_load_vec: Value,
    ) -> Tuple[Value, Value]:
        """Tile-local ``(row, col)`` of per-thread chunk ``e``."""
        if self.row_kpack == 1:
            vec_idx = b.add(b.mul(b.const_i32(e), c_threads), tid)
            return self._decode_row_col(
                b, vec_idx, c_span=c_span, c_load_vec=c_load_vec
            )
        kp = self.row_kpack
        g, j = divmod(e, kp)
        unit = b.add(b.mul(b.const_i32(g), c_threads), tid)
        c_groups = b.const_i32(self.tile_cols // kp)
        if self.kp_line:
            cgl = 64 // self.kp_line
            nb = (self.tile_cols // kp) // cgl
            lane = b.mod(unit, b.const_i32(64))
            grp = b.div(unit, b.const_i32(64))
            colg = b.mod(lane, b.const_i32(cgl))
            rowc = b.div(lane, b.const_i32(cgl))
            if nb > 1:
                colg = b.add(b.mul(b.mod(grp, b.const_i32(nb)), b.const_i32(cgl)), colg)
                grp = b.div(grp, b.const_i32(nb))
            rowc = b.add(b.mul(grp, b.const_i32(self.kp_line)), rowc)
        else:
            colg = b.mod(unit, c_groups)
            rowc = b.div(unit, c_groups)
        row = b.mul(rowc, c_load_vec)
        col = b.mul(colg, b.const_i32(kp))
        if j:
            col = b.add(col, b.const_i32(j))
        return row, col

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
            cols = self._xor8_cols(b, row, col) if self.lds_xor8 else None
            for i in range(self.load_vec):
                r = b.add(row, b.const_i32(i)) if i else row
                # col_xor: each scattered element takes its own row's XOR.
                if cols:
                    c = cols[i]
                else:
                    c = col if self.col_xor is None else self._swizzle(b, r, col)
                b.smem_store_vN(smem_dst, [r, c], b.vec_extract(v, i), 1)
        else:
            if self.lds_xor8:
                raise ValueError("lds_xor8 supports the row-mode transpose store only")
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
        vec_range: Optional[Tuple[int, int]] = None,
    ) -> list:
        """Emit only the global memory reads (buffer_load_vN / global_load_vN).

        ``vec_range=(e0, e1)`` emits only the thread's vectors ``e0 <= e < e1``
        (default: all ``vecs_per_thread``), so a pipeline can spread one
        tile's reads over several phases.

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
        e0, e1 = vec_range if vec_range is not None else (0, self.vecs_per_thread)
        for e in range(e0, e1):
            row, col = self._chunk_row_col(
                b, e, tid, c_threads=c_threads, c_span=c_span, c_load_vec=c_load_vec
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
        self._store_staged(b, smem_dst, staged)

    def _store_staged(self, b: IRBuilder, smem_dst: Value, staged: list) -> None:
        if self.row_kpack == 1:
            for row, col, v in staged:
                self._store_tile(b, smem_dst, row, col, v)
            return
        kp = self.row_kpack
        for g in range(0, len(staged), kp):
            grp = staged[g : g + kp]
            row, col, _ = grp[0]
            cols = self._xor8_cols(b, row, col) if self.lds_xor8 else None
            for i in range(self.load_vec):
                r = b.add(row, b.const_i32(i)) if i else row
                parts = [b.vec_extract(v, i) for _r, _c, v in grp]
                c = cols[i] if cols else col
                b.smem_store_vN(
                    smem_dst, [r, c], b.vec_pack(parts, self.elem_dtype), kp
                )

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
            slots.append(
                self._chunk_row_col(
                    b, e, tid, c_threads=c_threads, c_span=c_span, c_load_vec=c_load_vec
                )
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
        if self.row_kpack != 1:
            staged = self.load_global(
                b, tid=tid, descriptor=descriptor, rsrc=rsrc, ptr=ptr
            )
            self.store_lds(b, smem_dst=smem_dst, staged=staged)
            return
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
            row, col = self._chunk_row_col(
                b, e, tid, c_threads=c_threads, c_span=c_span, c_load_vec=c_load_vec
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
            row, col = self._chunk_row_col(
                b, e, tid, c_threads=c_threads, c_span=c_span, c_load_vec=c_load_vec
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
        self._store_staged(b, smem_dst, fetched)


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
