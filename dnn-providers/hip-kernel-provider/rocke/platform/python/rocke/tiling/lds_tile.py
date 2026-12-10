# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""An LDS tile that carries its swizzle: the descriptor owns the index math (AICK-3607, WP2b).

A kernel that stages a K-contiguous tile through LDS needs the same index three times: the cooperative
write, the operand read, and the constant offset between two blocks of rows. Without this module each
kernel writes the XOR formula and the row arithmetic by hand, and the write and the read must agree.

`LdsTile` holds the tile shape, the element type, and the `XorSwizzle`. It answers one question,
"where is element `(row, chunk)`?", in three forms:

| Method          | Result                                                  | IR emitted            |
|-----------------|---------------------------------------------------------|-----------------------|
| `index`         | element index of chunk `chunk` of row `row`              | lane-dependent math   |
| `row_offset`    | constant element offset of `rows` more rows              | none (a Python int)   |
| `physical_chunk`| host-side value, for tests and the conflict model         | none                  |

`row_offset` is a constant only when the swizzle does not change between the two rows, that is, when
`rows` is a multiple of the swizzle period. It raises `ValueError` otherwise. The check replaces the
unwritten rule "the block offset is a multiple of 8 rows".

The emitted operations for one `index` call match the hand-written form: `div` (only when `shift > 0`),
`mod`, `shl` (only when `left > 0`), `xor`, `mul`, `add`. The tests compare the IR of a kernel written
with `LdsTile` against the hand-written kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .descriptors import TensorDesc, make_tensor_desc
from .swizzle import CHUNK_BYTES, XorSwizzle

__all__ = [
    "LdsTile",
    "RowXor",
    "make_lds_tile",
    "lds_buffer",
    "lds_addresses",
    "lds_tile_buffer",
]


@dataclass(frozen=True)
class RowXor:
    """An element-level XOR swizzle: column `col ^ ((row & mask) << left)`.

    The gfx942 attention V tile `[dim, token]` uses `mask = 15`, `left = 2`: 4-element units (8 bytes
    of f16), smaller than the 16-byte chunks of `XorSwizzle`. The emitted form is `and`, `shl`, `xor`
    (in this order, as the hand-written kernel).
    """

    mask: int
    left: int

    def __post_init__(self) -> None:
        if self.mask < 0 or self.mask & (self.mask + 1):
            raise ValueError(f"mask must be 2^n - 1, got {self.mask}")

    def apply(self, row: int, col: int) -> int:
        return col ^ ((row & self.mask) << self.left)

    def emit(self, b: Any, row: Any, col: Any) -> Any:
        m = b.land(row, b.const_i32(self.mask))
        s = b.shl(m, b.const_i32(self.left))
        return b.xor(col, s)


def _log2(n: int) -> int:
    return n.bit_length() - 1


@dataclass(frozen=True)
class LdsTile:
    """A `(rows, cols)` row-major LDS tile with an XOR swizzle on its 16-byte chunks.

    **desc** is the unswizzled layout: strides `(pitch, 1)`. `pitch` is `cols`, or `cols` plus a row
    pad (the attention K and V tiles). A padded tile takes the identity swizzle.
    **swizzle** is the `XorSwizzle`. Its `row_bytes` must equal the tile row size in bytes (without pad).
    **row_xor** is an element-level swizzle (`RowXor`) instead of the chunk swizzle.

    `load` and `store` access a buffer from `lds_tile_buffer` (`[slots, rows, pitch]`) at `(slot, row,
    col)`; they apply `row_xor` to the column.
    """

    desc: TensorDesc
    swizzle: XorSwizzle
    row_xor: Optional[RowXor] = None

    def __post_init__(self) -> None:
        from ..core.ir import type_bytes

        if self.row_xor is not None:
            if self.swizzle.span >> self.swizzle.left > 1:
                raise ValueError(
                    "row_xor replaces the chunk swizzle: take the identity swizzle"
                )
            pitch = self.desc.strides[0]
            if pitch & (pitch - 1) or (self.row_xor.mask << self.row_xor.left) >= pitch:
                raise ValueError(
                    f"row_xor needs a power-of-two pitch that holds mask << left; got {pitch} "
                    f"elements, {self.row_xor}"
                )

        if self.desc.rank != 2 or self.desc.strides[1] != 1:
            raise ValueError(
                f"LdsTile needs a rank-2 row-major descriptor, got strides {self.desc.strides}"
            )
        row_bytes = self.desc.lengths[1] * type_bytes(self.desc.dtype)
        if self.desc.strides[0] < self.desc.lengths[1]:
            raise ValueError(
                f"LdsTile rows overlap: stride {self.desc.strides[0]} < length {self.desc.lengths[1]}"
            )
        if (
            self.desc.strides[0] != self.desc.lengths[1]
            and self.swizzle.span >> self.swizzle.left > 1
        ):
            raise ValueError(
                "a padded LdsTile takes the identity swizzle only: the pad already moves the banks"
            )
        if row_bytes != self.swizzle.row_bytes:
            raise ValueError(
                f"the swizzle is for {self.swizzle.row_bytes}-byte rows, the tile has {row_bytes}-byte rows"
            )
        if CHUNK_BYTES % type_bytes(self.desc.dtype):
            raise ValueError(f"{self.desc.dtype.name} does not divide a 16-byte chunk")

    # -- shape ------------------------------------------------------------------------------------
    @property
    def rows(self) -> int:
        return self.desc.lengths[0]

    @property
    def cols(self) -> int:
        return self.desc.lengths[1]

    @property
    def pitch(self) -> int:
        """Elements from one row to the next: `cols` plus the row pad."""
        return self.desc.strides[0]

    @property
    def chunk_elems(self) -> int:
        from ..core.ir import type_bytes

        return CHUNK_BYTES // type_bytes(self.desc.dtype)

    @property
    def element_span(self) -> int:
        """Elements an LDS buffer for the tile must hold. The swizzle moves chunks inside a row."""
        return self.desc.element_span

    @property
    def period_rows(self) -> int:
        """Rows after which `f(row)` repeats."""
        used = self.swizzle.span >> self.swizzle.left
        return used << self.swizzle.shift if used > 1 else 1

    # -- host side --------------------------------------------------------------------------------
    def physical_chunk(self, row: int, chunk: int) -> int:
        self._chunk_form()
        return self.swizzle.physical_chunk(row, chunk)

    def element(self, row: int, chunk: int) -> int:
        """Element index of the first element of `(row, chunk)`, as a Python int."""
        self._chunk_form()
        return row * self.pitch + self.physical_chunk(row, chunk) * self.chunk_elems

    # -- IR side ----------------------------------------------------------------------------------
    def xor_value(self, b: Any, row: Any) -> Any | None:
        """The XOR value `f(row)` as an IR value, or `None` for the identity swizzle."""
        sw = self.swizzle
        used = sw.span >> sw.left
        if used <= 1:
            return None
        v = b.div(row, b.const_i32(1 << sw.shift)) if sw.shift else row
        v = b.mod(v, b.const_i32(used))
        return b.shl(v, b.const_i32(sw.left)) if sw.left else v

    def index(self, b: Any, row: Any, chunk: Any, xor_on: str = "chunk") -> Any:
        """Element index of chunk `chunk` of row `row`. `row` and `chunk` are IR values.

        **xor_on** selects the emitted form; the value is the same. `"chunk"`: `(chunk ^ f(row)) * e`
        (the gfx942 K64 kernel). `"element"`: `(chunk * e) ^ (f(row) * e)` (the gfx950 f16 DMA kernel),
        with `e` the chunk elements. LLVM proves other bits disjoint for the two forms, so it folds
        constant address parts differently. On the f16 DMA kernel with `schedule="plr2"`, the
        `"chunk"` form costs 8 VALU per trip: the B ring base is not folded into the loop-invariant
        address. On the K64 kernel the `"element"` form changes the hot loop.
        """
        self._chunk_form()
        if xor_on not in ("chunk", "element"):
            raise ValueError(f"xor_on must be 'chunk' or 'element', got {xor_on!r}")
        f = self.xor_value(b, row)
        e = self.chunk_elems
        if xor_on == "chunk":  # emit order of the parent commit: row term first
            phys = chunk if f is None else b.xor(chunk, f)
            return b.add(
                b.mul(row, b.const_i32(self.pitch)), b.mul(phys, b.const_i32(e))
            )
        elem = b.mul(chunk, b.const_i32(e))
        if f is not None:
            elem = b.xor(elem, b.shl(f, b.const_i32(_log2(e))) if e > 1 else f)
        return b.add(b.mul(row, b.const_i32(self.pitch)), elem)

    def graph(self, rows: Optional[int] = None):
        """The coordinate graph of the tile: `(row, chunk) -> elem` for the chunk swizzle, or
        `(row, col) -> elem` for a `row_xor` tile (F12). `elem` is the element index that `index`
        (or `row * pitch + column`) emits. `rows` (default: the tile rows) must be a multiple of the
        swizzle period.

        The graph is the specification: `test_f12_atom_graphs.py` checks the emitted index against
        `graph.evaluate` on every coordinate.
        """
        from .tensor_transforms import (
            chain_graphs,
            embed,
            inputs,
            make_transform_graph,
            outputs,
            unmerge,
            xor,
        )

        rows = self.rows if rows is None else rows
        if self.row_xor is None:
            place = make_transform_graph(
                inputs(r=rows, c=self.swizzle.chunks),
                embed(("r", "c"), "elem", (self.pitch, self.chunk_elems)),
                outputs("elem"),
            )
            return chain_graphs(self.swizzle.graph(rows), place)
        rx, cols = self.row_xor, self.cols
        period = rx.mask + 1
        if cols & (cols - 1) or (rx.mask << rx.left) >= cols:
            raise ValueError(
                f"graph: the xor node masks the column with cols - 1; {rx} needs a power-of-two "
                f"column count above mask << left, got {cols} columns"
            )
        if rows % period:
            raise ValueError(f"graph: {rows} rows are not a multiple of {period}")
        steps = [
            unmerge("row", ("row_hi", "row_m"), (rows // period, period)),
            embed(("row_m",), "sel", (1 << rx.left,)),
            xor(("sel", "col"), ("sel_x", "col_x")),
            embed(("row", "col_x"), "elem", (self.pitch, 1)),
        ]
        return make_transform_graph(inputs(row=rows, col=cols), *steps, outputs("elem"))

    def _chunk_form(self) -> None:
        if self.row_xor is not None:
            raise ValueError(
                "this tile has a row_xor swizzle: use column, load and store"
            )

    def column(self, b: Any, row: Any, col: Any) -> Any:
        """The physical column of `(row, col)`: `col`, or the `row_xor` form."""
        return col if self.row_xor is None else self.row_xor.emit(b, row, col)

    def load(self, b: Any, buf: Any, slot: Any, row: Any, col: Any, n: int) -> Any:
        """`n` elements from `(slot, row, col)` of `buf` (one `ds_read`). An int `slot` is emitted
        after the column math."""
        phys = self.column(b, row, col)
        if isinstance(slot, int):
            slot = b.const_i32(slot)
        return b.smem_load_vN(buf, slot, row, phys, dtype=self.desc.dtype, n=n)

    def store(
        self, b: Any, buf: Any, slot: Any, row: Any, col: Any, value: Any, n: int
    ) -> None:
        """Store `value` (`n` elements) at `(slot, row, col)` of `buf` (one `ds_write`)."""
        phys = self.column(b, row, col)
        if isinstance(slot, int):
            slot = b.const_i32(slot)
        b.smem_store_vN(buf, [slot, row, phys], value, n)

    def row_offset(self, rows: int) -> int:
        """Constant element offset of `rows` more rows. Valid for every `row` of the tile."""
        self._chunk_form()
        if rows % self.period_rows:
            raise ValueError(
                f"a block of {rows} rows moves the swizzle {self.swizzle.formula()}: the period is "
                f"{self.period_rows} rows"
            )
        return rows * self.pitch


def make_lds_tile(
    rows: int,
    cols: int,
    dtype: Any,
    swizzle: XorSwizzle | None = None,
    pad: int = 0,
    row_xor: RowXor | None = None,
) -> LdsTile:
    """A `(rows, cols)` LDS tile with `pad` extra elements per row. Without `swizzle` it takes the
    identity swizzle. `row_xor` sets an element-level swizzle."""
    from ..core.ir import type_bytes

    row_bytes = cols * type_bytes(dtype)
    if swizzle is None:
        swizzle = XorSwizzle(row_bytes, 0, _log2(row_bytes // CHUNK_BYTES))
    return LdsTile(
        make_tensor_desc((rows, cols), (cols + pad, 1), dtype), swizzle, row_xor
    )


# -- LDS buffers ----------------------------------------------------------------------------------
def lds_buffer(
    b: Any, dtype: Any, *, elems: int = 0, nbytes: int = 0, name: str = "lds"
) -> Any:
    """Allocate one LDS buffer of `elems` elements (or `nbytes` bytes) of `dtype`. The tiles and the
    movers say how much space they need (`lds_elems`, `ring_bytes`); the kernel adds them up.
    """
    from ..core.ir import type_bytes

    if bool(elems) == bool(nbytes):
        raise ValueError("pass exactly one of elems= and nbytes=")
    if nbytes:
        if nbytes % type_bytes(dtype):
            raise ValueError(f"{nbytes} bytes is not a whole number of {dtype.name}")
        elems = nbytes // type_bytes(dtype)
    return b.smem_alloc(dtype, [elems], name_hint=name)


def lds_addresses(b: Any, buf: Any, offsets: Any = (0,)) -> list:
    """LDS addresses of `buf` plus each byte offset in `offsets` (one address cast, then one pointer
    add per non-zero offset). The DMA movers take these as their slot bases."""
    from ..core.ir import I64

    base = b.smem_addr_of(buf)
    return [
        base if not off else b.smem_ptr_add(base, b.sext(b.const_i32(off), I64))
        for off in offsets
    ]


def lds_tile_buffer(b: Any, tile: LdsTile, slots: int = 1, name: str = "lds") -> Any:
    """Allocate `slots` copies of `tile` as one `[slots, rows, pitch]` LDS buffer (`LdsTile.load` and
    `LdsTile.store` address it)."""
    return b.smem_alloc(tile.desc.dtype, [slots, tile.rows, tile.pitch], name_hint=name)
