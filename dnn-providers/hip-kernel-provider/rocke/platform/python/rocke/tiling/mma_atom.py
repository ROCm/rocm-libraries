# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compute atoms (A4): `MmaAtom` and `KPack` (AICK-3607, WP3).

`MmaAtom` is one matrix instruction, resolved once through `TileMma`. A call emits one `mma` on raw
operand pieces. It does no layout work, so a hot loop pays nothing for it.

`KPack` joins or splits the operand pieces when the LDS read width and the atom operand width differ.
On gfx942 one 16-byte read feeds two 8-byte operands (f16 `16x16x16` and f8 `16x16x32`): the ratio is 2.
The K order that this split gives is `KPermutation.split_read`; `check_k_pack` (WP2) proves that A and B
use the same order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Tuple

__all__ = ["MmaAtom", "KPack"]


@dataclass
class MmaAtom:
    """One matrix instruction for `(a, b) -> c` on `target`, with atom shape `shape = (m, n, k)`.

    **warp** is the `(m, n)` tile of one wave. The atom repeats over it.
    """

    target: str
    a: Any
    b: Any
    c: Any
    shape: Tuple[int, int, int]
    warp: Tuple[int, int]
    tile_mma: Any = field(init=False, repr=False)
    op: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from . import TileMma, Tiling

        m, n, k = self.shape
        self.tile_mma = TileMma(
            (self.warp[0], self.warp[1], k),
            a=self.a,
            b=self.b,
            c=self.c,
            target=self.target,
            tiling=Tiling(atom_shape=self.shape),
        )
        self.op = self.tile_mma.emit_op()

    @property
    def operand_bytes(self) -> int:
        """Bytes of one A (or B) operand per lane."""
        from ..core.ir import type_bytes

        m, _n, k = self.shape
        return m * k * type_bytes(self.a) // 64

    def operand_type(self):
        """The IR type of one operand piece: a vector of `a`."""
        from ..core.ir import VectorType, type_bytes

        return VectorType(self.a, self.operand_bytes // type_bytes(self.a))

    def acc_elems(self) -> int:
        m, n, _k = self.shape
        return m * n // 64

    def zero(self, b: Any) -> Any:
        return b.zero_vec(self.c, self.acc_elems())

    def __call__(self, b: Any, a_piece: Any, b_piece: Any, acc: Any) -> Any:
        return b.mma(self.op, a_piece, b_piece, acc)


@dataclass(frozen=True)
class KPack:
    """Split one read of `read_bytes` per lane into `read_bytes / atom_bytes` operand pieces.

    Ratio 1 passes the value through. Ratio 2 splits a 16-byte read into two 8-byte pieces through a
    `2 x i64` view (two bitcasts and an extract per piece, no data movement).
    """

    read_bytes: int
    atom_bytes: int

    def __post_init__(self) -> None:
        ok = (self.read_bytes % self.atom_bytes == 0 and self.ratio in (1, 2)) or (
            self.atom_bytes == 2 * self.read_bytes
        )
        if not ok:
            raise ValueError(
                f"KPack supports 1 or 2 operands per read, or 2 reads per operand; got "
                f"{self.read_bytes} / {self.atom_bytes} bytes"
            )

    @property
    def reads_per_operand(self) -> int:
        return max(1, self.atom_bytes // self.read_bytes)

    def join(self, b: Any, pieces: List[Any]) -> Any:
        """Join `reads_per_operand` reads (in K order) into one operand."""
        if len(pieces) != self.reads_per_operand:
            raise ValueError(
                f"{len(pieces)} reads for an operand of {self.reads_per_operand}"
            )
        return pieces[0] if len(pieces) == 1 else b.vec_concat(pieces[0], pieces[1])

    @property
    def ratio(self) -> int:
        return self.read_bytes // self.atom_bytes

    def split(self, b: Any, value: Any, piece_type: Any) -> List[Any]:
        if self.reads_per_operand > 1:
            raise ValueError("this KPack joins reads into an operand; use join()")
        if self.ratio == 1:
            return [value]
        from ..core.ir import I64, VectorType

        wide = b.vec_bitcast(value, VectorType(I64, 2))
        return [b.vec_bitcast(b.vec_extract(wide, i), piece_type) for i in range(2)]

    def permutation(self, atom_k_per_lane: int, groups: int = 4):
        """The K order of the split: `KPermutation.split_read`."""
        if self.reads_per_operand > 1:
            raise ValueError("a join KPack keeps the K order: no permutation")
        from .kpack import KPermutation

        return KPermutation.split_read(groups, atom_k_per_lane, self.ratio)
