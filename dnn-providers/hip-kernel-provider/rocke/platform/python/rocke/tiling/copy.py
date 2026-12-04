# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Copy atoms (A3) and the movers built from them (AICK-3607, WP3).

A copy atom moves one vector per lane between two memory spaces. It declares its width, its counter,
and the arch fact that allows it. `supported(target)` reads the fact and gives a reason on failure.

| Atom  | Instruction                 | Counter   | Arch fact                    |
|-------|-----------------------------|-----------|------------------------------|
| `G2R` | `buffer_load_dword{1,2,4}`  | `vmcnt`   | `buffer_load_max_dwords`     |
| `R2L` | `ds_write_b{32,64,128}`     | `lgkmcnt` | all                          |
| `L2R` | `ds_read_b{32,64,128}`      | `lgkmcnt` | all                          |
| `G2L` | `buffer_load ... lds`       | `vmcnt`   | `async_lds_max_dwords`       |

Movers:

- `RegStagedTileCopy` moves a K-contiguous `(rows, cols)` tile from global memory into an `LdsTile`
  through registers (`G2R` then `R2L`). It owns the lane layout, the address split (lane part once,
  K offset in the scalar offset, pass offset as a constant), the idle lanes of a partial last pass,
  and the swizzled LDS index.
- `MmaOperandReader` reads the operand pieces of a 16-row matrix atom from an `LdsTile` with `L2R`.
- `GlobalMatrix` is a K-contiguous global operand: it gives the buffer resource the movers read.
- `select_g2l_mover(target, bytes_per_lane)` names the mover a target supports: `async_lds` when the
  LDS-DMA instruction moves `bytes_per_lane` bytes, else `reg_staged`.

The movers return thunks (functions without arguments that emit one operation) so that a schedule can
place each operation. A thunk list is in issue order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .lds_tile import LdsTile
from .sync import Counter

__all__ = [
    "Support",
    "G2R",
    "R2L",
    "L2R",
    "G2L",
    "select_g2l_mover",
    "RegStagedTileCopy",
    "MmaOperandReader",
    "GlobalMatrix",
]

# The immediate byte offset of ds_read / ds_write is 16 bits.
DS_OFFSET_MAX = 0xFFFF

# A buffer offset past every buffer the GEMM kernels use: a load at it returns zeros.
OUT_OF_BOUNDS_OFFSET = 0x7FFFF000


@dataclass(frozen=True)
class Support:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok

    def require(self) -> None:
        if not self.ok:
            raise ValueError(self.reason)


def _target(target: Any):
    from ..core.arch import ArchTarget

    return ArchTarget.from_gfx(target) if isinstance(target, str) else target


def _elems(width: int, dtype: Any) -> int:
    from ..core.ir import type_bytes

    size = type_bytes(dtype)
    if width % size:
        raise ValueError(f"{width} bytes is not a whole number of {dtype.name}")
    return width // size


@dataclass(frozen=True)
class _CopyAtom:
    """A copy of `width` bytes per lane."""

    width: int

    counter = Counter.VM
    name = "copy"

    def __post_init__(self) -> None:
        if self.width not in (4, 8, 16):
            raise ValueError(
                f"{self.name} width must be 4, 8 or 16 bytes, got {self.width}"
            )

    def supported(self, target: Any) -> Support:
        return Support(True)


@dataclass(frozen=True)
class G2R(_CopyAtom):
    """Global (buffer) to registers: `buffer_load_dword{1,2,4}`."""

    name = "G2R"

    def supported(self, target: Any) -> Support:
        t = _target(target)
        most = t.memory.buffer_load_max_dwords * 4
        if self.width > most:
            return Support(
                False,
                f"G2R({self.width}): {t.gfx} buffer loads move at most {most} bytes per lane",
            )
        return Support(True)

    def emit(self, b: Any, rsrc: Any, voffset: Any, soffset: Any, dtype: Any) -> Any:
        return b.buffer_load_vN(
            rsrc, voffset, soffset, dtype, _elems(self.width, dtype)
        )


@dataclass(frozen=True)
class R2L(_CopyAtom):
    """Registers to LDS: `ds_write_b{32,64,128}`."""

    name = "R2L"
    counter = Counter.LGKM

    def emit(self, b: Any, lds: Any, index: Any, value: Any, dtype: Any) -> None:
        b.smem_store_vN(lds, [index], value, _elems(self.width, dtype))


@dataclass(frozen=True)
class L2R(_CopyAtom):
    """LDS to registers: `ds_read_b{32,64,128}`."""

    name = "L2R"
    counter = Counter.LGKM

    def emit(self, b: Any, lds: Any, index: Any, dtype: Any) -> Any:
        return b.smem_load_vN(lds, index, dtype=dtype, n=_elems(self.width, dtype))


@dataclass(frozen=True)
class G2L(_CopyAtom):
    """Global to LDS without registers: `buffer_load ... lds` (LDS-DMA)."""

    name = "G2L"

    def supported(self, target: Any) -> Support:
        t = _target(target)
        most = t.memory.async_lds_max_dwords * 4
        if not most:
            return Support(False, f"G2L: {t.gfx} has no buffer-to-LDS load")
        if self.width > most:
            return Support(
                False,
                f"G2L({self.width}): {t.gfx} LDS-DMA moves at most {most} bytes per lane",
            )
        return Support(True)

    def emit(
        self,
        b: Any,
        rsrc: Any,
        lds_ptr: Any,
        voffset: Any,
        soffset: Any,
        coherency: int = 0,
    ) -> None:
        """Each lane copies `width` bytes from the buffer to `lds_ptr + lane * width` (wave-uniform
        `lds_ptr`). The swizzle goes into the global address, not the LDS address."""
        b.async_buffer_load_lds(
            rsrc, lds_ptr, voffset, soffset, self.width // 4, coherency
        )


def select_g2l_mover(target: Any, bytes_per_lane: int = 16) -> str:
    """`"async_lds"` when `G2L(bytes_per_lane)` is supported on `target`, else `"reg_staged"`."""
    if G2L(bytes_per_lane).supported(target):
        return "async_lds"
    G2R(bytes_per_lane).supported(target).require()
    return "reg_staged"


# -- the global operand ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GlobalMatrix:
    """A `(rows, cols)` row-major global operand of `dtype` (K-contiguous: `cols` is K).

    `resource` gives the buffer resource of the whole matrix; the bound covers `rows * cols` elements,
    so a load past it returns zeros. The byte offsets of the buffer ops are 32-bit: the matrix must be
    smaller than 2 GiB.
    """

    rows: int
    cols: int
    dtype: Any

    @property
    def row_bytes(self) -> int:
        """The row stride in bytes (the movers take it)."""
        from ..core.ir import type_bytes

        return self.cols * type_bytes(self.dtype)

    @property
    def nbytes(self) -> int:
        return self.rows * self.row_bytes

    def __post_init__(self) -> None:
        if self.nbytes >= 2**31:
            raise ValueError(
                f"operand of {self.nbytes} bytes exceeds the 2 GiB buffer range"
            )

    def resource(self, b: Any, ptr: Any) -> Any:
        """The buffer resource of the matrix at `ptr`."""
        return b.buffer_rsrc(ptr, b.const_i32(self.nbytes))


# -- the register-staged mover --------------------------------------------------------------------
@dataclass(frozen=True)
class _Pass:
    voffset: Any  # lane part of the buffer offset, in bytes
    index: Any  # LDS element index (one slot); `None` for a mover with several slots
    row_offset: int = 0  # constant element offset of the pass (several slots)
    active: Any = None  # IR bool of a partial pass (several slots), else `None`
    scratch: Any = (
        None  # scratch LDS index of an idle lane (several slots), else `None`
    )


@dataclass
class _BoundCopy:
    """A `RegStagedTileCopy` bound to one operand: its buffer resource, rows, and LDS base."""

    mover: "RegStagedTileCopy"
    rsrc: Any
    passes: List[_Pass]
    lds: Any
    lds_base: int
    lane_index: Any = None  # swizzled LDS index of the lane in pass 0, slot 0
    lanes: Any = (
        None  # `(row, chunk)` of the lane: the lane index is emitted on first use
    )

    def emit_lane_index(self, b: Any, *others: "_BoundCopy") -> Any:
        """Emit the swizzled LDS index of the lane (pass 0, slot 0) now and share it with `others`
        (movers of the same tile shape). A mover with several slots defers the index from `bind` to
        this call, or to its first `store_ops`. The IR order decides the register assignment: the
        hand-written K32 kernel emits the index after the global addresses of both operands.
        """
        idx = self.mover.tile.index(b, *self.lanes)
        for bound in (self,) + others:
            bound.lane_index = idx
        return idx

    def load_ops(
        self, b: Any, k_elem: Any, out: List[Any], at: int = 0
    ) -> List[Callable[[], None]]:
        """Thunks that issue the `G2R` of every pass for the slab at K element `k_elem`. The thunk of
        pass `p` stores its value in `out[at + p]`; `out` grows to hold it."""
        m = self.mover
        soffset = b.mul(k_elem, b.const_i32(m.elem_bytes))
        if len(out) < at + len(self.passes):
            out.extend([None] * (at + len(self.passes) - len(out)))
        thunks = []
        for j, p in enumerate(self.passes):

            def run(j=j, p=p):
                out[at + j] = m.g2r.emit(
                    b, self.rsrc, p.voffset, soffset, m.tile.desc.dtype
                )

            thunks.append(run)
        return thunks

    def load(self, b: Any, k_elem: Any) -> List[Any]:
        """Issue the `G2R` of every pass now. Returns the values in pass order."""
        out: List[Any] = []
        for run in self.load_ops(b, k_elem, out):
            run()
        return out

    def store_ops(
        self, b: Any, values: List[Any], slot: Any = None
    ) -> List[Callable[[], None]]:
        """Thunks that write the values of `load_ops` (in pass order) into the LDS tile with `R2L`.

        **slot** is the IR index of the LDS slot. A mover with `slots > 1` needs it; the slot offset
        is emitted once, here, and the idle-lane select runs per write.
        """
        m = self.mover
        if len(values) != len(self.passes):
            raise ValueError(f"{len(values)} values for {len(self.passes)} passes")
        if (slot is None) != (m.slots == 1):
            raise ValueError(
                f"store_ops needs slot= exactly when the mover has several slots ({m.slots})"
            )
        thunks = []
        if slot is not None:
            if self.lane_index is None:
                self.emit_lane_index(b)
            slot_off = b.mul(slot, b.const_i32(m.tile.rows * m.tile.cols))
            for p, v in zip(self.passes, values):

                def run_slot(p=p, v=v):
                    index = b.add(
                        b.add(self.lane_index, slot_off), b.const_i32(p.row_offset)
                    )
                    if p.active is not None:
                        index = b.select(p.active, index, p.scratch)
                    if self.lds_base:
                        index = b.add(index, b.const_i32(self.lds_base))
                    m.r2l.emit(b, self.lds, index, v, m.tile.desc.dtype)

                thunks.append(run_slot)
            return thunks
        for p, v in zip(self.passes, values):

            def run(p=p, v=v):
                index = (
                    p.index
                    if not self.lds_base
                    else b.add(p.index, b.const_i32(self.lds_base))
                )
                m.r2l.emit(b, self.lds, index, v, m.tile.desc.dtype)

            thunks.append(run)
        return thunks


@dataclass(frozen=True)
class RegStagedTileCopy:
    """Copy a K-contiguous `(tile.rows, tile.cols)` tile into `tile` through registers.

    **tile** is the destination `LdsTile` (it carries the swizzle).
    **row_elems** is the row stride of the global tensor, in elements (the K extent).
    **threads** is the number of lanes of the workgroup that take part.
    **width** is the bytes per lane per pass (one 16-byte chunk by default).
    **slots** is the number of LDS slots of the tile (a ring of `slots` tiles, back to back). The
    scratch rows sit after the last slot; `store_ops` takes the slot as an IR value.

    Lane `t` copies chunk `t % chunks` of row `t // chunks` of every pass. A pass covers
    `threads / chunks` rows. When the last pass is partial, its idle lanes load from an out-of-bounds
    offset (the load returns zeros) and write to scratch rows after the tile, so every lane issues the
    same operations. `scratch_elems` is the LDS space the scratch rows take.
    """

    tile: LdsTile
    row_elems: int
    threads: int
    target: Any
    width: int = 16
    slots: int = 1

    def __post_init__(self) -> None:
        self.g2r.supported(self.target).require()
        if self.slots < 1:
            raise ValueError(f"slots must be >= 1, got {self.slots}")
        if self.width != self.tile.chunk_elems * self.elem_bytes:
            raise ValueError(
                f"RegStagedTileCopy moves one {self.tile.chunk_elems * self.elem_bytes}-byte chunk per lane, "
                f"width {self.width} differs"
            )
        if self.threads % self.chunks:
            raise ValueError(
                f"{self.threads} lanes do not cover whole rows of {self.chunks} chunks"
            )
        if self.rows_per_pass % self.tile.period_rows:
            raise ValueError(
                f"a pass of {self.rows_per_pass} rows moves the swizzle (period {self.tile.period_rows} rows)"
            )

    # -- shape --
    @property
    def g2r(self) -> G2R:
        return G2R(self.width)

    @property
    def r2l(self) -> R2L:
        return R2L(self.width)

    @property
    def elem_bytes(self) -> int:
        from ..core.ir import type_bytes

        return type_bytes(self.tile.desc.dtype)

    @property
    def chunks(self) -> int:
        return self.tile.swizzle.chunks

    @property
    def rows_per_pass(self) -> int:
        return self.threads // self.chunks

    @property
    def passes(self) -> int:
        return -(-self.tile.rows // self.rows_per_pass)

    @property
    def scratch_elems(self) -> int:
        return (self.passes * self.rows_per_pass - self.tile.rows) * self.tile.cols

    @property
    def lds_elems(self) -> int:
        """LDS elements of the tile slots and the scratch rows."""
        return self.slots * self.tile.rows * self.tile.cols + self.scratch_elems

    # -- IR --
    def lane_coords(self, b: Any, tid: Any) -> Tuple[Any, Any]:
        """`(row, chunk)` of lane `tid` in the first pass. Share them between movers of one shape."""
        return b.div(tid, b.const_i32(self.chunks)), b.mod(
            tid, b.const_i32(self.chunks)
        )

    def bind(
        self,
        b: Any,
        lanes: Tuple[Any, Any],
        rsrc: Any,
        row0: Any,
        lds: Any,
        lds_base: int = 0,
        lds_index: Optional[Any] = None,
    ) -> _BoundCopy:
        """Emit the lane part of the addresses for the rows `row0 ..` of the global tensor.

        `lds_index` is the swizzled LDS index of the lane in the first pass. Pass it to share it between
        operands; by default the mover computes it.
        """
        c = b.const_i32
        lrow, chunk = lanes
        row_bytes = self.row_elems * self.elem_bytes
        if lds_index is None and self.slots == 1:
            lds_index = self.tile.index(b, lrow, chunk)
        base = b.add(
            b.mul(b.add(row0, lrow), c(row_bytes)), b.mul(chunk, c(self.width))
        )
        out = []
        slot_elems = self.tile.rows * self.tile.cols
        for p in range(self.passes):
            first = p * self.rows_per_pass
            voff = b.add(base, c(first * row_bytes))
            rem = self.tile.rows - first
            if self.slots > 1:
                # The slot offset is known per write only: keep the parts, select in store_ops.
                active = scratch = None
                if rem < self.rows_per_pass:
                    active = b.cmp_lt(lrow, c(rem))
                    voff = b.select(active, voff, c(OUT_OF_BOUNDS_OFFSET))
                    scratch = b.add(
                        b.add(
                            b.mul(b.sub(lrow, c(rem)), c(self.tile.cols)),
                            b.mul(chunk, c(self.tile.chunk_elems)),
                        ),
                        c(self.slots * slot_elems),
                    )
                out.append(
                    _Pass(voff, None, self.tile.row_offset(first), active, scratch)
                )
                continue
            idx = b.add(lds_index, c(self.tile.row_offset(first)))
            if rem < self.rows_per_pass:
                active = b.cmp_lt(lrow, c(rem))
                voff = b.select(active, voff, c(OUT_OF_BOUNDS_OFFSET))
                scratch = b.add(
                    b.mul(b.sub(lrow, c(rem)), c(self.tile.cols)),
                    b.mul(chunk, c(self.tile.chunk_elems)),
                )
                idx = b.select(
                    active, idx, b.add(scratch, c(self.tile.rows * self.tile.cols))
                )
            out.append(_Pass(voff, idx))
        return _BoundCopy(self, rsrc, out, lds, lds_base, lds_index, lanes)


# -- the MMA operand reader -----------------------------------------------------------------------
@dataclass(frozen=True)
class MmaOperandReader:
    """Read the operand pieces of a 16-row matrix atom from an `LdsTile` with `L2R`.

    Lane `l` reads row `l % atom_rows` and chunk `l // atom_rows + groups * part` of every block of
    `atom_rows` rows. `groups = wave / atom_rows` lanes share a row. `part` selects which group of
    chunks of the row the read covers: a row of `chunks` chunks has `chunks / groups` parts.
    One read gives each lane one chunk. A `KPack` splits it into the pieces of several atoms.
    """

    tile: LdsTile
    atom_rows: int = 16
    wave: int = 64
    width: int = 16
    # Optional permutation of the row inside the atom, `(b, row) -> row`. The permlane epilogue
    # (`epilogue.PermlaneWideStore.row_permutation`) needs the A rows in another order.
    row_perm: Optional[Callable[[Any, Any], Any]] = None
    # Emitted form of the swizzled index (`LdsTile.index`). Same value; LLVM folds the two forms
    # differently. The kernel that the reader re-expresses decides.
    xor_on: str = "chunk"

    def __post_init__(self) -> None:
        if self.wave % self.atom_rows:
            raise ValueError(
                f"atom rows {self.atom_rows} do not divide the wave {self.wave}"
            )
        if self.tile.swizzle.chunks % self.groups:
            raise ValueError(
                f"{self.tile.swizzle.chunks} chunks per row do not split into {self.groups} groups"
            )
        self.tile.row_offset(
            self.atom_rows
        )  # a block of atom rows must keep the swizzle

    @property
    def groups(self) -> int:
        return self.wave // self.atom_rows

    @property
    def parts(self) -> int:
        return self.tile.swizzle.chunks // self.groups

    def lane_offsets(self, b: Any, lane: Any) -> List[Any]:
        """The swizzled element index of lane `lane` in block 0, one per part."""
        r = b.mod(lane, b.const_i32(self.atom_rows))
        if self.row_perm is not None:
            r = self.row_perm(b, r)
        g = b.div(lane, b.const_i32(self.atom_rows))
        return [
            self.tile.index(
                b, r, b.add(g, b.const_i32(self.groups * part)), self.xor_on
            )
            for part in range(self.parts)
        ]

    def base(self, b: Any, lane_offset: Any, row: Any, lds_base: int = 0) -> Any:
        """Add the first row `row` (an IR value, a multiple of the swizzle period) and the element
        offset `lds_base` of the tile in the LDS buffer to a lane offset. `lds_base` goes into the
        wave-uniform part, so it does not use the immediate offset field of the reads.
        """
        origin = b.mul(row, b.const_i32(self.tile.cols))
        if lds_base:
            origin = b.add(origin, b.const_i32(lds_base))
        return b.add(lane_offset, origin)

    def slot_row(self, b: Any, slot: Any) -> Any:
        """First row of ring slot `slot` (an IR value) of a ring of tiles stored back to back."""
        return b.mul(slot, b.const_i32(self.tile.rows))

    def at_slot(self, b: Any, base: Any, slot: Any) -> Any:
        """Move a base to LDS slot `slot` (an IR value) of a ring of tiles stored back to back."""
        return b.add(base, b.mul(slot, b.const_i32(self.tile.rows * self.tile.cols)))

    def read(self, b: Any, lds: Any, base: Any, block: int, lds_base: int = 0) -> Any:
        """`L2R` of atom block `block` (rows `block * atom_rows ..`) from a base of `base`.

        The constant part (`lds_base` + the block offset) must fit the 16-bit byte offset of
        `ds_read`: a larger constant costs one VALU add per read. Pass a large `lds_base` to `base`.
        """
        from ..core.ir import type_bytes

        offset = lds_base + self.tile.row_offset(block * self.atom_rows)
        if offset * type_bytes(self.tile.desc.dtype) > DS_OFFSET_MAX:
            raise ValueError(
                f"read offset {offset * type_bytes(self.tile.desc.dtype)} bytes exceeds the ds_read "
                f"offset field ({DS_OFFSET_MAX}); pass lds_base to base() instead"
            )
        return L2R(self.width).emit(
            b, lds, b.add(base, b.const_i32(offset)), self.tile.desc.dtype
        )


# -- the LDS-DMA ring mover -----------------------------------------------------------------------
@dataclass
class _BoundAsyncCopy:
    mover: "AsyncLdsTileCopy"
    rsrc: Any
    lds_base: Any  # LDS address (pointer) of slot 0 of this operand's ring
    plan: List[
        Tuple[Any, Any]
    ]  # (voffset, wave-uniform LDS byte offset in the slot) per op

    def ops(self, b: Any, slot: Any, k_elem: Any) -> List[Callable[[], None]]:
        """Thunks that issue this wave's `G2L` ops for the slab at K element `k_elem` into ring
        slot `slot` (IR values)."""
        from ..core.ir import I64

        m = self.mover
        soffset = b.mul(k_elem, b.const_i32(m.elem_bytes))

        def make(voff, lds_const):
            def issue():
                off = b.add(b.mul(slot, b.const_i32(m.slot_bytes)), lds_const)
                dst = b.smem_ptr_add(self.lds_base, b.sext(b.readfirstlane(off), I64))
                m.g2l.emit(b, self.rsrc, dst, voff, soffset, m.coherency)

            return issue

        return [make(voff, lds_const) for voff, lds_const in self.plan]


@dataclass(frozen=True)
class AsyncLdsTileCopy:
    """G2L mover `async_lds`: fill one ring slot of a K-contiguous tile with LDS-DMA loads.

    **tile** is one slot (`LdsTile`, rows x cols, with its swizzle). **row_bytes_global** is the
    row stride of the global tensor in bytes. **dma_waves** waves issue the ops; each takes
    `ops_per_wave` blocks of `rows_per_op` rows. A DMA op writes one wave's lanes contiguously into
    LDS, so lane `l` writes physical chunk `l % chunks` of row `l // chunks`. To keep the tile's
    swizzle, the lane reads the logical chunk that the swizzle stores there:
    `chunk ^ f(row)` (the XOR swizzle is its own inverse).
    """

    tile: LdsTile
    row_bytes_global: int
    dma_waves: int
    target: Any
    stages: int
    width: int = 16
    coherency: int = 0

    def __post_init__(self) -> None:
        self.g2l.supported(self.target).require()
        if self.row_bytes > 64 * self.width or (64 * self.width) % self.row_bytes:
            raise ValueError(
                f"one DMA op covers 64 lanes x {self.width} bytes; rows of {self.row_bytes} bytes "
                "must divide it"
            )
        if self.tile.chunk_elems * self.elem_bytes != self.width:
            raise ValueError(
                f"one {self.width}-byte chunk per lane, the tile has another chunk size"
            )
        if self.tile.rows % (self.rows_per_op * self.dma_waves):
            raise ValueError(
                f"{self.dma_waves} DMA waves of {self.rows_per_op} rows do not divide {self.tile.rows} rows"
            )
        self.tile.row_offset(self.rows_per_op)  # an op of rows must keep the swizzle

    @property
    def g2l(self) -> G2L:
        return G2L(self.width)

    @property
    def elem_bytes(self) -> int:
        from ..core.ir import type_bytes

        return type_bytes(self.tile.desc.dtype)

    @property
    def row_bytes(self) -> int:
        return self.tile.cols * self.elem_bytes

    @property
    def rows_per_op(self) -> int:
        return 64 * self.width // self.row_bytes

    @property
    def ops_per_wave(self) -> int:
        return self.tile.rows // self.rows_per_op // self.dma_waves

    @property
    def slot_bytes(self) -> int:
        return self.tile.rows * self.row_bytes

    @property
    def ring_bytes(self) -> int:
        return self.stages * self.slot_bytes

    @property
    def ring_elems(self) -> int:
        """The ring size in tile elements: the offset of a buffer placed after the ring."""
        return self.ring_bytes // self.elem_bytes

    def lane_coords(self, b: Any, lane: Any) -> Tuple[Any, Any]:
        """`(row in the op, logical chunk to read)` of lane `lane`."""
        chunks = self.tile.swizzle.chunks
        row = b.div(lane, b.const_i32(chunks))
        phys = b.mod(lane, b.const_i32(chunks))
        f = self.tile.xor_value(b, row)
        return row, (phys if f is None else b.xor(phys, f))

    def bind(
        self,
        b: Any,
        lanes: Tuple[Any, Any],
        rsrc: Any,
        row0: Any,
        wave: Any,
        lds_base: Any,
    ) -> _BoundAsyncCopy:
        """Emit the lane part of the addresses for global rows `row0 ..` (IR value) and wave `wave`."""
        c = b.const_i32
        lrow, lchunk = lanes
        n, rpo = self.ops_per_wave, self.rows_per_op
        op_bytes = rpo * self.row_bytes
        plan = []
        for j in range(n):
            first_row = b.add(b.mul(wave, c(n * rpo)), c(j * rpo))
            grow = b.add(b.add(row0, first_row), lrow)
            voff = b.add(
                b.mul(grow, c(self.row_bytes_global)), b.mul(lchunk, c(self.width))
            )
            lds_const = b.add(
                b.mul(b.readfirstlane(wave), c(n * op_bytes)), c(j * op_bytes)
            )
            plan.append((voff, lds_const))
        return _BoundAsyncCopy(self, rsrc, lds_base, plan)
