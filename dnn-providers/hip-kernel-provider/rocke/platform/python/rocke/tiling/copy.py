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
]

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


def select_g2l_mover(target: Any, bytes_per_lane: int = 16) -> str:
    """`"async_lds"` when `G2L(bytes_per_lane)` is supported on `target`, else `"reg_staged"`."""
    if G2L(bytes_per_lane).supported(target):
        return "async_lds"
    G2R(bytes_per_lane).supported(target).require()
    return "reg_staged"


# -- the register-staged mover --------------------------------------------------------------------
@dataclass(frozen=True)
class _Pass:
    voffset: Any  # lane part of the buffer offset, in bytes
    index: Any  # LDS element index


@dataclass
class _BoundCopy:
    """A `RegStagedTileCopy` bound to one operand: its buffer resource, rows, and LDS base."""

    mover: "RegStagedTileCopy"
    rsrc: Any
    passes: List[_Pass]
    lds: Any
    lds_base: int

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

    def store_ops(self, b: Any, values: List[Any]) -> List[Callable[[], None]]:
        """Thunks that write the values of `load_ops` (in pass order) into the LDS tile with `R2L`."""
        m = self.mover
        if len(values) != len(self.passes):
            raise ValueError(f"{len(values)} values for {len(self.passes)} passes")
        thunks = []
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

    def __post_init__(self) -> None:
        self.g2r.supported(self.target).require()
        if self.width * 8 // 8 != self.tile.chunk_elems * self.elem_bytes:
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
        """LDS elements of the tile and its scratch rows."""
        return self.tile.rows * self.tile.cols + self.scratch_elems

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
        if lds_index is None:
            lds_index = self.tile.index(b, lrow, chunk)
        base = b.add(
            b.mul(b.add(row0, lrow), c(row_bytes)), b.mul(chunk, c(self.width))
        )
        out = []
        for p in range(self.passes):
            first = p * self.rows_per_pass
            voff = b.add(base, c(first * row_bytes))
            idx = b.add(lds_index, c(self.tile.row_offset(first)))
            rem = self.tile.rows - first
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
        return _BoundCopy(self, rsrc, out, lds, lds_base)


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
        g = b.div(lane, b.const_i32(self.atom_rows))
        return [
            self.tile.index(b, r, b.add(g, b.const_i32(self.groups * part)))
            for part in range(self.parts)
        ]

    def base(self, b: Any, lane_offset: Any, row: Any, lds_base: int = 0) -> Any:
        """Add the first row `row` (an IR value, a multiple of the swizzle period) to a lane offset."""
        return b.add(lane_offset, b.mul(row, b.const_i32(self.tile.cols)))

    def read(self, b: Any, lds: Any, base: Any, block: int, lds_base: int = 0) -> Any:
        """`L2R` of atom block `block` (rows `block * atom_rows ..`) from a base of `base`."""
        offset = lds_base + self.tile.row_offset(block * self.atom_rows)
        return L2R(self.width).emit(
            b, lds, b.add(base, b.const_i32(offset)), self.tile.desc.dtype
        )
