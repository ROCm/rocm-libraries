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
    "AsyncLdsTileCopy",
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

    def emit_global(
        self, b: Any, ptr: Any, index: Any, dtype: Any, align: int | None = None
    ) -> Any:
        """The flat form: `global_load_dwordx{1,2,4}` at element `index` of `ptr` (no buffer
        resource, no bounds clamp). The attention kernels load Q this way."""
        return b.global_load_vN(
            ptr, index, dtype, _elems(self.width, dtype), align=align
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

    def graph(self):
        """The lane map as a coordinate graph: `(lane, part) -> elem`, the element index that
        `lane_offsets` emits for part `part` (F12). Lane `l` reads row `l % atom_rows` and chunk
        `l // atom_rows + groups * part` of the tile graph (`LdsTile.graph` over `atom_rows` rows).
        Refused with a `row_perm`: the permutation is a function, not a graph."""
        from .tensor_transforms import (
            chain_graphs,
            inputs,
            make_transform_graph,
            merge,
            outputs,
            unmerge,
        )

        if self.row_perm is not None:
            raise ValueError(
                "graph: row_perm is a Python function; the graph has no node for it"
            )
        lanes = make_transform_graph(
            inputs(lane=self.wave, part=self.parts),
            unmerge("lane", ("g", "r"), (self.groups, self.atom_rows)),
            merge(("part", "g"), "chunk", (self.parts, self.groups)),
            outputs("r", "chunk"),
        )
        return chain_graphs(lanes, self.tile.graph(self.atom_rows))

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


# -- MN-contiguous operands (AICK-3607 WP8) -------------------------------------------------------
def k_swap23(b: Any, row: Any) -> Any:
    """`row` with bits 2 and 3 swapped (IR). The K-row order of an MN-major LDS tile with
    `k_swap=True`: K rows `8 g + j` and `8 (g + 1) + j` (`j < 4`) land in adjacent groups of 4 LDS
    rows, so the two 16-lane groups of a half-wave read 8 consecutive LDS rows."""
    c = b.const_i32
    b2 = b.mod(b.div(row, c(4)), c(2))
    b3 = b.mod(b.div(row, c(8)), c(2))
    return b.add(row, b.mul(b.sub(b2, b3), c(4)))


def _k_swap23_int(row: int) -> int:
    """Host-side `k_swap23`."""
    return row + 4 * (((row >> 2) & 1) - ((row >> 3) & 1))


@dataclass(frozen=True)
class L2RT(_CopyAtom):
    """LDS to registers with a 16-bit transpose: `ds_read_b64_tr_b16` (8 bytes per lane).

    Measured on gfx950 (`wp8/tr_probe.py`): in each group of 16 lanes, source lane `4j + q` names
    4 consecutive elements at its address; destination lane `4q + r` receives, for `j = 0..3`,
    element `r` of source lane `4j + q`. Four rows of 16 elements become 16 lanes of 4 elements.
    """

    width: int = 8
    name = "L2RT"
    counter = Counter.LGKM

    def __post_init__(self) -> None:
        if self.width != 8:
            raise ValueError(f"L2RT moves 8 bytes per lane, got {self.width}")

    def supported(self, target: Any) -> Support:
        t = _target(target)
        if not t.memory.has_ds_read_tr:
            return Support(False, f"L2RT: {t.gfx} has no LDS transpose read")
        return Support(True)

    def emit(self, b: Any, lds: Any, index: Any, dtype: Any) -> Any:
        from ..core.ir import type_bytes

        if type_bytes(dtype) != 2:
            raise ValueError(f"L2RT reads 16-bit elements, got {dtype.name}")
        return b.ds_read_tr16_b64(lds, index, dtype=dtype)

    def emit_nd(self, b: Any, lds: Any, indices: Any, dtype: Any) -> Any:
        """The same read at a multi-dimensional LDS index (`[slot, row, col]` of a `lds_tile_buffer`)."""
        from ..core.ir import type_bytes

        if type_bytes(dtype) != 2:
            raise ValueError(f"L2RT reads 16-bit elements, got {dtype.name}")
        return b.ds_read_tr16_b64(lds, *indices, dtype=dtype)


@dataclass
class _BoundKRowCopy:
    mover: "AsyncLdsKRowCopy"
    rsrc: Any
    lds_base: Any
    plan: List[Tuple[Any, Any]]

    def ops(self, b: Any, slot: Any, k_row: Any) -> List[Callable[[], None]]:
        """Thunks that issue this wave's `G2L` ops for the slab that starts at global K row `k_row`
        into ring slot `slot` (IR values)."""
        from ..core.ir import I64

        m = self.mover
        soffset = b.mul(k_row, b.const_i32(m.row_bytes_global))

        def make(voff, lds_const):
            def issue():
                off = b.add(b.mul(slot, b.const_i32(m.slot_bytes)), lds_const)
                dst = b.smem_ptr_add(self.lds_base, b.sext(b.readfirstlane(off), I64))
                m.g2l.emit(b, self.rsrc, dst, voff, soffset, m.coherency)

            return issue

        return [make(voff, lds_const) for voff, lds_const in self.plan]


@dataclass(frozen=True)
class AsyncLdsKRowCopy:
    """G2L mover `async_lds` for an MN-contiguous operand: global rows are K, the LDS tile is
    `(tile_k rows, tile_mn cols)` with its rows in K order.

    The lane plan follows `AsyncLdsTileCopy`: a DMA op writes 64 lanes contiguously (`rows_per_op`
    tile rows), so the swizzle goes into the global address. Unlike `AsyncLdsTileCopy`, an op may
    cover fewer rows than the swizzle period: the logical chunk of a lane is computed per op from
    the tile row the op starts at. A lane of tile row `r` reads global K row `k_row + r`, columns
    `col0 + chunk * chunk_elems ..`; the slab K offset goes into the scalar offset
    (`k_row * row_bytes_global`). Columns past the matrix read the next K row or, at the end, zeros:
    they feed only rows of C that the epilogue clips.

    **k_swap**: LDS row `L` holds K row `k_swap23(L)` (bits 2 and 3 swapped). `MmaOperandTrReader`
    with `k_swap=True` reads this order.
    """

    tile: LdsTile
    row_bytes_global: int
    dma_waves: int
    target: Any
    stages: int
    width: int = 16
    coherency: int = 0
    k_swap: bool = False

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
                f"{self.dma_waves} DMA waves of {self.rows_per_op} rows do not divide "
                f"{self.tile.rows} rows"
            )
        if self.k_swap and (self.rows_per_op > 4 or self.tile.rows % 16):
            raise ValueError(
                "k_swap needs ops of at most 4 rows and whole groups of 16 K rows"
            )
        # the first row of each wave's share must keep the swizzle
        self.tile.row_offset(self.ops_per_wave * self.rows_per_op)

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
        return self.ring_bytes // self.elem_bytes

    def lane_coords(self, b: Any, lane: Any) -> Tuple[Any, Any]:
        """`(row in the op, physical chunk)` of lane `lane`. `bind` applies the swizzle per op."""
        chunks = self.tile.swizzle.chunks
        return b.div(lane, b.const_i32(chunks)), b.mod(lane, b.const_i32(chunks))

    def bind(
        self,
        b: Any,
        lanes: Tuple[Any, Any],
        rsrc: Any,
        col0: Any,
        wave: Any,
        lds_base: Any,
    ) -> _BoundKRowCopy:
        """Emit the lane part of the addresses for the columns `col0 ..` (IR value) and wave `wave`."""
        c = b.const_i32
        lrow, phys = lanes
        n, rpo = self.ops_per_wave, self.rows_per_op
        op_bytes = rpo * self.row_bytes
        period = self.tile.period_rows
        col_base = b.mul(col0, c(self.elem_bytes))
        lchunks = {}
        plan = []
        for j in range(n):
            shift = (j * rpo) % period
            if shift not in lchunks:
                f = self.tile.xor_value(b, b.add(lrow, c(shift)) if shift else lrow)
                lchunk = phys if f is None else b.xor(phys, f)
                lchunks[shift] = b.add(col_base, b.mul(lchunk, c(self.width)))
            first_row = b.add(b.mul(wave, c(n * rpo)), c(j * rpo))
            # LDS row L holds K row k_swap23(L) (an involution); lrow < 4 keeps bits 2 and 3.
            g_row = k_swap23(b, first_row) if self.k_swap else first_row
            voff = b.add(
                b.mul(b.add(g_row, lrow), c(self.row_bytes_global)), lchunks[shift]
            )
            lds_const = b.add(
                b.mul(b.readfirstlane(wave), c(n * op_bytes)), c(j * op_bytes)
            )
            plan.append((voff, lds_const))
        return _BoundKRowCopy(self, rsrc, lds_base, plan)


@dataclass(frozen=True)
class MmaOperandTrReader:
    """Read the 16-byte operand of a 16 x 16 x 32 matrix atom from a K-row tile (rows K, columns
    M or N) with two `L2RT` reads, for 16-bit elements.

    Lane `l = 16 g + i` of the atom needs `M = i`, `K = 8 g .. 8 g + 7` (the K order of the K-major
    reader). Read `h` (0, 1) gives `K = 8 g + 4 h + j`, `j = 0..3`: source lane `l` points at K row
    `8 (l // 16) + 4 h + (l % 16) // 4` and the 4 columns `4 (l % 4) ..`. `KPack(8, 16).join` makes
    the operand. **row_perm** (`(b, r) -> r`, for example `PermlaneWideStore.row_permutation`) must
    keep the two low bits of the row: the reader applies it to the quad offset `4 (l % 4)`.

    The swizzle period must divide `h_rows` (the constant offsets `h_rows * h + 32 kk`). The column
    of a block goes into the lane offset, so `lane_offsets` returns one offset per atom block.
    **k_swap**: the tile holds K rows in `k_swap23` order (`AsyncLdsKRowCopy(k_swap=True)`). Then
    the two 16-lane groups of a half-wave read 8 consecutive LDS rows, and a swizzle over 8 rows
    spreads them over the 64 banks.
    """

    tile: LdsTile
    row_perm: Optional[Callable[[Any, Any], Any]] = None
    k_group: int = 32  # K of one atom
    k_swap: bool = False
    target: Any = None  # when given, the reader checks that the target has `L2RT`

    @property
    def h_rows(self) -> int:
        """LDS rows between read `h = 0` and `h = 1` (K rows `+4`, bit 2; with `k_swap` bit 3)."""
        return 8 if self.k_swap else 4

    def __post_init__(self) -> None:
        if self.target is not None:
            self.l2rt.supported(self.target).require()
        if self.h_rows % self.tile.period_rows:
            raise ValueError(
                f"the swizzle period ({self.tile.period_rows} rows) must divide {self.h_rows} rows"
            )
        if self.tile.rows % self.k_group:
            raise ValueError(f"{self.tile.rows} K rows are not whole K groups")

    @property
    def l2rt(self) -> L2RT:
        return L2RT()

    def lane_offsets(self, b: Any, lane: Any, col0: Any, blocks: int) -> List[Any]:
        """Element index of lane `lane` (read `h = 0`, K group 0, slot 0) for each atom block
        `0 .. blocks - 1`; block `i` covers columns `col0 + 16 i ..` (`col0`: IR value, a multiple
        of 16, for example the wave's first column)."""
        c = b.const_i32
        e = self.tile.chunk_elems
        krow = b.add(b.mul(b.div(lane, c(16)), c(8)), b.div(b.mod(lane, c(16)), c(4)))
        if self.k_swap:
            krow = k_swap23(b, krow)
        quad = b.mul(b.mod(lane, c(4)), c(4))
        if self.row_perm is not None:
            quad = self.row_perm(b, quad)
        out = []
        for i in range(blocks):
            col = b.add(b.add(col0, c(16 * i)), quad)
            chunk = b.div(col, c(e))
            sub = b.mod(col, c(e))
            out.append(b.add(self.tile.index(b, krow, chunk), sub))
        return out

    def slot_base(self, b: Any, lane_offset: Any, slot: Any) -> Any:
        """Move a lane offset to ring slot `slot` (IR value)."""
        return b.add(
            lane_offset, b.mul(slot, b.const_i32(self.tile.rows * self.tile.cols))
        )

    def read(
        self, b: Any, lds: Any, base: Any, kk: int, h: int, lds_base: int = 0
    ) -> Any:
        """`L2RT` of read `h` of K group `kk` from a lane base (`lane_offsets` + `slot_base`)."""
        from ..core.ir import type_bytes

        offset = lds_base + self.tile.row_offset(self.k_group * kk + self.h_rows * h)
        if offset * type_bytes(self.tile.desc.dtype) > DS_OFFSET_MAX:
            raise ValueError(
                f"read offset {offset * type_bytes(self.tile.desc.dtype)} bytes exceeds the "
                f"ds_read offset field ({DS_OFFSET_MAX})"
            )
        return self.l2rt.emit(
            b, lds, b.add(base, b.const_i32(offset)), self.tile.desc.dtype
        )


__all__ += ["L2RT", "AsyncLdsKRowCopy", "MmaOperandTrReader", "k_swap23"]


# -- attention-forward movers (AICK-3607 F8) ------------------------------------------------------
def _value(b: Any, x: Any) -> Any:
    """An int becomes a constant; a callable is called (it emits its value at the use); an IR value
    passes through."""
    if isinstance(x, int):
        return b.const_i32(x)
    return x() if callable(x) else x


@dataclass(frozen=True)
class AsyncLdsRowCopy:
    """G2L mover: one tile row per DMA op, `width` bytes per lane, the LDS address set per row.

    One op of 64 lanes moves `64 * width` bytes: one row of the tile. Wave `w` issues the rows
    `w * rows_per_wave ..`. The LDS row starts at `row * pitch` (the tile may have a row pad), so the
    op takes its LDS address per row (`async_buffer_load_lds_addr`). The gfx942 attention K tile:
    64 rows of 128 f16, pitch 136, 8 waves, 4 bytes per lane.

    **tile** is one slot (`LdsTile`). **waves** is the number of waves that issue rows.
    """

    tile: LdsTile
    waves: int
    target: Any
    width: int = 4

    def __post_init__(self) -> None:
        self.g2l.supported(self.target).require()
        if self.tile.cols * self.elem_bytes != 64 * self.width:
            raise ValueError(
                f"one op moves 64 lanes x {self.width} bytes; the tile row has "
                f"{self.tile.cols * self.elem_bytes} bytes"
            )
        if self.tile.rows % self.waves:
            raise ValueError(f"{self.waves} waves do not divide {self.tile.rows} rows")
        if self.width % self.elem_bytes:
            raise ValueError(f"a lane moves {self.width} bytes, not whole elements")

    @property
    def g2l(self) -> G2L:
        return G2L(self.width)

    @property
    def elem_bytes(self) -> int:
        from ..core.ir import type_bytes

        return type_bytes(self.tile.desc.dtype)

    @property
    def rows_per_wave(self) -> int:
        return self.tile.rows // self.waves

    @property
    def slot_bytes(self) -> int:
        return self.tile.rows * self.tile.pitch * self.elem_bytes

    def slot_offset(self, b: Any, slot: Any) -> Any:
        """The byte offset (an i64 IR value) of ring slot `slot`: pass it as `slot_off` of `ops`. Emit it
        once per tile, before the rows."""
        from ..core.ir import I64

        return b.mul(b.zext(slot, I64), b.const_i64(self.slot_bytes))

    def ops(
        self,
        b: Any,
        rsrc: Any,
        lds_base: Any,
        wave: Any,
        lane: Any,
        key0: Any,
        base: Any,
        stride: Any,
        soffset: Any,
        slot_off: Any = None,
    ) -> List[Callable[[], None]]:
        """Thunks, one per row of this wave. Global element offset of row `r`, lane `l`:
        `base + (key0 + r) * stride + l * width / elem_bytes`. `base`, `key0`: IR values. `stride`:
        int, IR value, or a callable that emits it at each use. **slot_off** (an i64 IR value, byte
        offset of a ring slot) is added to each row offset: `slot_off + row * pitch_bytes`.
        """
        from ..core.ir import I64

        c = b.const_i32
        eb = self.elem_bytes
        pitch_bytes = self.tile.pitch * eb

        def make(r: int):
            def issue():
                row = b.add(b.mul(wave, c(self.rows_per_wave)), c(r))
                off = b.zext(b.mul(row, c(pitch_bytes)), I64)
                if slot_off is not None:
                    off = b.add(slot_off, off)
                dst = b.smem_ptr_add(lds_base, off)
                gkey = b.add(key0, row)
                gcol = b.mul(lane, c(self.width // eb))
                voff = b.add(b.add(base, b.mul(gkey, _value(b, stride))), gcol)
                b.async_buffer_load_lds_addr(
                    rsrc, dst, b.mul(voff, c(eb)), soffset, self.width // 4
                )

            return issue

        return [make(r) for r in range(self.rows_per_wave)]

    def emit(self, b: Any, *args: Any) -> None:
        """Issue all rows of this wave now (`ops` arguments)."""
        for op in self.ops(b, *args):
            op()


@dataclass(frozen=True)
class RegTransposeTileCopy:
    """Mover: a `[token, dim]` global tile into a `[dim, token]` `LdsTile`, through registers.

    Each item is a 2 x 2 block of 16-bit elements: tokens `t0, t0 + 1`, dims `d0, d0 + 1`. A lane loads
    the two token rows (`G2R(4)` each), swaps the halves with two `perm_b32` (selectors `0x01000504`
    and `0x03020706`), and writes two dim rows (`ds_write_b32`). The items run over the CTA threads,
    dim pair fastest, so neighbor lanes load neighbor dims (coalesced). The gfx942 attention V tile.

    **tile** is the LDS tile `(dims, tokens)`; its `row_xor` swizzles the token column.
    **threads** is the CTA size.
    """

    tile: LdsTile
    threads: int
    target: Any

    SELECTORS = (0x01000504, 0x03020706)

    def __post_init__(self) -> None:
        from ..core.ir import type_bytes

        if type_bytes(self.tile.desc.dtype) != 2:
            raise ValueError("the perm_b32 2 x 2 transpose is for 16-bit elements")
        G2R(4).supported(self.target).require()
        if self.blocks % self.threads:
            raise ValueError(
                f"{self.blocks} 2 x 2 blocks are not a multiple of {self.threads} threads; a "
                "last partial item would need a guard"
            )

    @property
    def dim_pairs(self) -> int:
        return self.tile.rows // 2

    @property
    def blocks(self) -> int:
        return (self.tile.cols // 2) * self.dim_pairs

    @property
    def items(self) -> int:
        return self.blocks // self.threads

    def load(
        self,
        b: Any,
        rsrc: Any,
        tid: Any,
        key0: Any,
        base: Any,
        stride: Any,
        soffset: Any,
    ) -> List[Tuple[Any, Any, Any, Any]]:
        """Issue the loads. Returns per item `(d0, t0, x0, x1)`: `x0` and `x1` are the `i32` views
        of tokens `t0` and `t0 + 1` at dims `d0, d0 + 1`. Global element offset of `(token, dim)`:
        `base + (key0 + token) * stride + dim`."""
        from ..core.ir import I32

        c = b.const_i32
        dtype = self.tile.desc.dtype
        g2r = G2R(4)
        out = []
        for it in range(self.items):
            blk = b.add(b.mul(c(it), c(self.threads)), tid)
            tg = b.div(blk, c(self.dim_pairs))
            dg = b.mod(blk, c(self.dim_pairs))
            t0 = b.mul(tg, c(2))
            d0 = b.mul(dg, c(2))
            gk0 = b.add(key0, t0)
            gk1 = b.add(gk0, c(1))
            e0 = b.add(b.add(base, b.mul(gk0, _value(b, stride))), d0)
            e1 = b.add(b.add(base, b.mul(gk1, _value(b, stride))), d0)
            x0 = g2r.emit(b, rsrc, b.mul(e0, c(2)), soffset, dtype)
            x1 = g2r.emit(b, rsrc, b.mul(e1, c(2)), soffset, dtype)
            out.append((d0, t0, b.bitcast(x0, I32), b.bitcast(x1, I32)))
        return out

    def store(self, b: Any, buf: Any, payload: List[Tuple[Any, Any, Any, Any]]) -> None:
        """Transpose and write the payload of `load` into slot 0 of `buf` (`lds_tile_buffer`)."""
        from ..core.ir import VectorType

        c = b.const_i32
        vec = VectorType(self.tile.desc.dtype, 2)
        lo, hi = self.SELECTORS
        for d0, t0, x0, x1 in payload:
            row_d0 = b.perm_b32(x0, x1, c(lo))
            row_d1 = b.perm_b32(x0, x1, c(hi))
            d1 = b.add(d0, c(1))
            c0 = self.tile.column(b, d0, t0)
            c1 = self.tile.column(b, d1, t0)
            b.smem_store_vN(buf, [c(0), d0, c0], b.bitcast(row_d0, vec), 2)
            b.smem_store_vN(buf, [c(0), d1, c1], b.bitcast(row_d1, vec), 2)


__all__ += ["AsyncLdsRowCopy", "RegTransposeTileCopy"]


@dataclass(frozen=True)
class MmaOperandTrReader32:
    """The A operand of the transposed PV `O^T = V^T P` (32 x 32 x 16 atom), from a V tile in LDS (F8).

    The V tile is `[token, dim]` (rows are keys). Lane `l` (`h = l / 32`, `m = l % 32`) reads two 8-byte
    transpose reads (`ds_read_b64_tr_b16`) and joins them into one 16-byte operand. For dim tile `n` and
    key step `k` the reads are at

        row  = 16 k + 4 h + (m / 4) % 4   (+ 8 for the second read)
        col  = 32 n + 16 (m / 16) + 4 (m % 4)

    The keys that the lane holds are half of the keys of the step, the same half the score accumulators
    give the P operand (`AccToOperand` with `k_perm`). `tile` is the padded V tile.
    """

    tile: LdsTile
    target: Any

    def __post_init__(self) -> None:
        L2RT(8).supported(self.target).require()
        if (
            self.tile.row_xor is not None
            or self.tile.swizzle.span >> self.tile.swizzle.left > 1
        ):
            raise ValueError("the transpose read takes an unswizzled V tile")

    def read(
        self,
        b: Any,
        buf: Any,
        slot: Any,
        lane_h: Any,
        lane_m: Any,
        dim_tile: int,
        k_step: int,
    ) -> Any:
        """One operand for dim tile `dim_tile` and key step `k_step`, from ring slot `slot` (IR value)."""
        c = b.const_i32
        col_group = b.mul(b.div(lane_m, c(16)), c(16))
        tr_col = b.add(col_group, b.mul(b.mod(lane_m, c(4)), c(4)))
        tr_row = b.add(
            b.add(c(k_step * 16), b.mul(lane_h, c(4))), b.mod(b.div(lane_m, c(4)), c(4))
        )
        dtype = self.tile.desc.dtype
        tr = L2RT(8)
        r0 = tr.emit_nd(b, buf, (slot, tr_row, b.add(c(dim_tile * 32), tr_col)), dtype)
        r1 = tr.emit_nd(
            b, buf, (slot, b.add(tr_row, c(8)), b.add(c(dim_tile * 32), tr_col)), dtype
        )
        return b.vec_concat(r0, r1)


__all__ += ["MmaOperandTrReader32"]


@dataclass(frozen=True)
class MmaOperandLoad:
    """The B operand of every K step of a product, loaded once from global memory into registers (F8).

    Step `s` of `steps` covers `step_elems` elements of the row; the lane reads `lane_bytes` bytes at
    `row + s * step_elems + d_base` (`global_load`). The attention kernels load Q this way.
    """

    steps: int
    step_elems: int
    lane_bytes: int
    dtype: Any

    def load(self, b: Any, ptr: Any, row: Any, d_base: Any) -> List[Any]:
        c = b.const_i32
        load = G2R(self.lane_bytes)
        return [
            load.emit_global(
                b,
                ptr,
                b.add(row, b.add(c(s * self.step_elems), d_base)),
                self.dtype,
                align=self.lane_bytes,
            )
            for s in range(self.steps)
        ]


@dataclass(frozen=True)
class MmaOperandVReader:
    """The A operand of the transposed PV (K = 8, gfx942) from a `[dim, token]` V tile (F8).

    Lane `l` (`lane_m`, `d_base`) reads `width` consecutive tokens at dim `32 n + lane_m`, from token
    `step_elems * k + d_base`. The tile carries its own swizzle (`LdsTile.row_xor`).
    """

    tile: LdsTile
    step_elems: int
    width: int

    def read(
        self,
        b: Any,
        buf: Any,
        slot: Any,
        lane_m: Any,
        d_base: Any,
        dim_tile: int,
        k_step: int,
    ) -> Any:
        c = b.const_i32
        dim = b.add(c(dim_tile * 32), lane_m)
        key0 = b.add(c(k_step * self.step_elems), d_base)
        return self.tile.load(b, buf, slot, dim, key0, self.width)


__all__ += ["MmaOperandLoad", "MmaOperandVReader"]
